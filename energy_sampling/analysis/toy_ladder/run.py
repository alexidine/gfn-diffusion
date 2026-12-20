"""One arm of the toy convergence ladder (docs/design/toy_convergence_ladder.md): a conditional autoregressive spline
flow fitted to a target with an exact log Z(c), by MLE on noised anchors and then TB, in a thin loop (not train.py).

    python -u analysis/toy_ladder/run.py --name r0_box --battery rung0 [key=value ...]     (from energy_sampling/)

Real pieces (see START-UP below for how they are loaded): the flow (models/spline_flow.py::ConditionalLatentFlow with its _ContextMADE conditioner and
the level head), the losses (gflownet_losses.py::condition_grouped_empirical_z, ::pooled_condition_vargrad) and the LR
schedule shapes (controller.py::lr_schedule_value over {to, steps, kind} segments). The target is target.py.

Protocol. Anchors (owner's recipe): n_cond training conditions and n_held held-out ones; m_s exact draws per condition,
each kicked `kicks` times by N(0, noise^2) (wrapped / reflected); the kicked rows are the stored rows. MLE on the
training conditions' stored rows until the held-out conditions' stored-row NLL has not improved by mle_tol nats for
mle_patience evaluations (bounded by mle_max steps), then TB for tb_steps. MLE's LR ramps geometrically
from lr_from x mle_lr to mle_lr over mle_ramp steps and holds. The MLE -> TB switch (`switch`):
  fresh  (default) the loss changes abruptly, so TB starts afresh: a new Adam, its LR ramping geometrically from
         lr_from x tb_lr to tb_lr over tb_ramp steps (owner, 2026-11-30: with no tween, a fresh low LR)
  tween  no abrupt change: MLE's Adam carries on, its LR moving geometrically from MLE's last LR to tb_lr over
         tb_ramp steps, and the loss is (1 - a) x MLE NLL (mle_batch stored rows) + a x TB loss with a rising linearly
         from 0 to 1 over tween_steps
Either way TB then holds tb_lr and with tb_decay_steps ends on a cosine decay to tb_lr_end x tb_lr. The run also stops at
max_minutes of wall time (a bound, recorded as `stopped`).

TB losses (`loss`), each step on conds_per_step training conditions with fwd_per_cond draws of q and bwd_per_cond
stored rows each (log P_B = 0; log P_F = log q(x | c); log R exact):
  vargrad  condition-grouped VarGrad on the draws alone (condition_grouped_empirical_z, centre in the graph)
  pooled   pooled VarGrad over draws + stored rows (pooled_condition_vargrad, `center`, stored share set by the counts)
  tb       per-row TB against the level head, (head(c) + log q - log R) through a huber of knee `beta`
The level head is trained in every TB loss: in `tb` by the loss itself, otherwise regressed (huber) onto each
condition's log-mean-exp of the draws' log R - log q (detached).

Readouts, at every eval and at the end, on training and held-out conditions (eval_conds of each, eval_samples draws):
KL(p||q) (exact draws of p), KL(q||p), ESS share, log Z error of the importance estimate and of the head, each true
mode's mass under q against p (soft assignment by p's responsibilities), split by whether the anchors drew from that
mode. Written to <out>/metrics.jsonl (one line per eval) and <out>/summary.json; out defaults to
D:/crystal_datasets/local_runs/toy_ladder/<battery>/<name>/. No checkpoints."""
import argparse
import contextlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ES = os.path.dirname(os.path.dirname(HERE))
for p in (os.path.dirname(ES), ES, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import ast  # noqa: E402
import builtins  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from controller import lr_schedule_value  # noqa: E402
from protocol import HEAD_CENTERS, POOLED_CENTERS  # noqa: E402
from target import MixtureTarget  # noqa: E402

# START-UP. Importing the real modules the usual way costs ~25 s, none of it used here: models/__init__.py runs
# `from .gfn import *`, and gflownet_losses.py's top-level imports (buffer -> utils -> mxtaltools data classes) pull in
# fairchem, MACE, wandb and torch_geometric. So: (1) `models` is registered as a bare package over its directory, so
# `models.spline_flow` runs that file alone (its own imports, energies.*, are light); (2) the two losses are compiled
# verbatim from gflownet_losses.py's source (same file name and line numbers in tracebacks) into a namespace holding
# exactly the module-level names they read; a name they read that is not supplied raises here, not mid-run.
if 'models' not in sys.modules:
    _pkg = types.ModuleType('models')
    _pkg.__path__ = [os.path.join(ES, 'models')]
    sys.modules['models'] = _pkg
from models.spline_flow import ConditionalLatentFlow  # noqa: E402
import energies.prior_flow as _PF  # noqa: E402  (knot-jump penalty / readouts)


def _lift(path, names, env):
    tree = ast.parse(open(path, encoding='utf-8').read(), path)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise ImportError(f'{path}: missing {set(names) - {n.name for n in nodes}}')
    local = set(names)
    for n in nodes:
        for s in ast.walk(n):
            if isinstance(s, ast.arg):
                local.add(s.arg)
            elif isinstance(s, ast.Name) and not isinstance(s.ctx, ast.Load):
                local.add(s.id)
            elif isinstance(s, ast.FunctionDef):
                local.add(s.name)
    free = {s.id for n in nodes for s in ast.walk(n) if isinstance(s, ast.Name) and isinstance(s.ctx, ast.Load)}
    missing = free - local - set(env) - set(dir(builtins))
    if missing:
        raise ImportError(f'{path}: {sorted(names)} read module names not supplied: {sorted(missing)}')
    ns = dict(env)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, 'exec'), ns)
    return [ns[k] for k in names]


condition_grouped_empirical_z, pooled_condition_vargrad = _lift(
    os.path.join(ES, 'gflownet_losses.py'), ['condition_grouped_empirical_z', 'pooled_condition_vargrad'],
    dict(math=math, np=np, torch=torch, F=F, POOLED_CENTERS=POOLED_CENTERS, HEAD_CENTERS=HEAD_CENTERS))

REPLAY_AGE_EDGES = (32, 128, 512, 2048)   # replay sensor: row-age bins in TB steps (<32, 32-128, ..., >=2048)
FORGET_ANCHORS = 4096   # forget_probes: at most this many anchors judged (a fixed-seed subset)
FORGET_SETS = ('kick', 'exact', 'curv')   # forget_sets' probe sets (_forget_init)


def forget_sets(c):
    """forget_sets parsed: the probe sets in order (ValueError: empty, unknown or repeated)."""
    v = [x.strip() for x in str(c.get('forget_sets', 'kick')).split(',') if x.strip()]
    if not v or len(set(v)) != len(v) or any(x not in FORGET_SETS for x in v):
        raise ValueError(f"forget_sets {c.get('forget_sets')!r}: a comma list of distinct {', '.join(FORGET_SETS)}")
    return v


LINE_ANCHORS = 4096   # mle_watch / lineprobe: at most this many anchors read (a fixed-seed subset)
SD_STRIDE = 1 << 20   # store_diag / tb_copies_skew: a basin's key, condition x SD_STRIDE + basin
SD_ROWS = 32768   # store_diag: at most this many stored rows read per eval (a fixed-seed subset)
SD_MIN = 32   # store_diag: a basin's t_eq / t_true need at least this many of the model's draws in it
DRAINED_QP = 0.1   # mle_watch / lineprobe scores: a basin with q/p below this counts as drained (toy-only label)


def ray_kappa_force(s, e, e0, b):
    """Along rays from anchors with energy e0 [P] and slope b [P] (= -force . u): the curvature kappa [P] of
    E(s) = e0 + b s + kappa s^2 / 2 fitted by least squares to the energies e at signed distances s ([P, m], m >= 1;
    exact for m = 1)."""
    s2 = s * s
    return 2.0 * (s2 * (e - e0[:, None] - b[:, None] * s)).sum(1) / (s2 * s2).sum(1).clamp_min(1e-300)


def ray_fit_noforce(s1, e1, s2, e2, e0):
    """Along rays, no force: slope b and curvature kappa of E(s) = e0 + b s + kappa s^2 / 2 through the energies e1, e2
    at signed distances s1, s2 (exact; s1, s2 distinct and nonzero). s2 None: the anchor is taken as a minimum (b = 0),
    kappa = 2 (e1 - e0) / s1^2."""
    if s2 is None:
        return torch.zeros_like(s1), 2.0 * (e1 - e0) / (s1 * s1).clamp_min(1e-300)
    a1, a2 = e1 - e0, e2 - e0
    det = s1 * s2 * (s2 - s1) / 2.0
    det = torch.where(det.abs() > 1e-300, det, torch.full_like(det, 1e-300))
    return (a1 * s2 * s2 - a2 * s1 * s1) / (2.0 * det), (s1 * a2 - s2 * a1) / det


def lp_fractions(k, device=None):
    """lineprobe's probe positions as fractions of each pair's stored span: (i - 1/4) / k, i = 1..k. None is 0, 1/2
    or 1, so no probe sits on the span's ends (stored points) or, for a mirror pair's span [-r1, r1], on the anchor."""
    return (torch.arange(1, k + 1, device=device, dtype=torch.float64) - 0.25) / k


FORGET_MIN = 8   # forget_probes: a condition is judged only with at least this many anchors (a robust spread needs them)
OVF_IDLE_EDGES = (64, 256, 1024)   # ovf_idle_a<j>: stored-row idle bins in TB steps since last use (<64, ..., >=1024)
# keys removed from DEFAULTS, refused with their reason (a config naming one would otherwise be a different run)
RETIRED = {k: 'retired 2026-12-10 with the refresh controller (owner: a clear k x R map on a stable baseline first; '
              'its rp_memo / rp_stale readings were replaced by the age-binned rp_gap_a* / rp_drift_a*). Set replay_live_every and '
              'tb_reuse_cap directly; code before this change is in git history'
           for k in ('refresh_ctl', 'ctl_start', 'ctl_memo_max', 'ctl_stale_max', 'ctl_hold_max', 'ctl_window')}
RETIRED.update({k: 'retired 2026-12-13 (owner: Monte Carlo moves on the stored rows are obscenely expensive and defeat '
                   'the purpose); code before this change is in git history' for k in ('store_chain', 'store_chain_T')})
DEFAULTS = dict(
    seed=0,
    # target (target.py)
    N=1, kinds='b', d_c=1, M=1, sigma=0.15, smooth=1.0, mode_amp=0.6, weight_spread=0.0, level_amp=2.0, n_feat=16,
    target_seed=0, aniso=1.0, rot=0, skew=0.0,   # rot 1 (all rows circular): basins turned to random angles (target.py)
    width_mult='',   # comma-separated per-mode width factors (one per mode): mixed basin widths; '' = off
    hier='',   # JSON dict of target.hier_layout settings ('{}' = HIER_DEFAULTS): the rugged hierarchical landscape;
      # sets M itself (majors x metas x nests); needs d_c 0, every row circular; '' = off
      # aniso r > 1: stretched basins (target.py: stiff/soft width ratio r)
    # discrete conditions (target.py, 2026-12-11): n_disc K >= 2 one-hot conditions, each shifting the basin log-weights
    # by U(-disc_w, disc_w) per (condition, basin) and the level by N(0, disc_level^2) (centred over conditions); basin
    # positions shared. n_cond must be K (each condition once). n_disc 1 = the base target (no shift, no one-hot column)
    n_disc=0, disc_w=0.0, disc_level=0.0,
    # prior_holes (needs n_disc >= 2, anchor_mode equal): the prior (anchors, so the MLE and TB stored rows built from
    # them) misses a designed set of basins per discrete condition. 'holes': each condition misses holes_n basins, the
    # conditions' sets cut in turn from one random order of the basins (holes_seed), so each basin is missed in
    # ~K holes_n / M conditions and found in the rest; 'sys': the same 3 basins (one per tercile of the conditions' mean
    # basin mass, holes_seed) missed in every condition. '' = every basin found. Refused if a condition would find none
    prior_holes='', holes_seed=0, holes_n=6,
    # condition families (target.py module docstring, 2026-12-11; every default = the target above bit for bit).
    # Discrete: disc_op 'sperm' / 'sperm_t' maps condition k by a signed permutation of the rows (+ a half-period shift
    # per row: 'sperm_t'), so the conditions' surfaces are exact pushforwards of one another; disc_rho: the share of
    # metastable basins each condition replaces by an own basin (hier); cond_in: the flow's discrete condition input,
    # 'onehot', 'op' ([vec(P_k) | t_k]) or 'both'; holes_own: own basins per condition the prior misses
    disc_op='', disc_rho=0.0, cond_in='onehot', holes_own=0,
    # continuous molecule axis (hier with d_c >= 1; target.py cc): amplitudes and roughness (weight of the higher
    # octaves) of the position (whitened widths), log-weight (nats), width (log scale, shrink only) and level (nats)
    # fields; cc_gates sibling pairs that swap presence across the gate field (cc_off nats, sharpness cc_gate_sharp,
    # threshold cc_gate_thr); a harsh step on c_0 (cc_step_n basins appear / vanish, the others shift by cc_step_shift
    # widths and cc_step_w nats); field shape cc_freq (base frequency), cc_oct (octaves), cc_lac (frequency ratio per
    # octave), cc_feat (features per octave); cc_pos_major_amp / cc_pos_major_rough: one position field per major basin,
    # moving all of its basins together (rms cc_pos_major_amp x the layout's geometric-mean width)
    cc_pos_amp=0.0, cc_pos_rough=0.0, cc_w_amp=0.0, cc_w_rough=0.0, cc_width_amp=0.0, cc_width_rough=0.0,
    cc_level_amp=0.0, cc_level_rough=0.0, cc_gates=0, cc_gate_thr=0.0, cc_gate_sharp=4.0, cc_gate_rough=0.0,
    cc_off=12.0, cc_step_n=0, cc_step_shift=0.0, cc_step_w=0.0, cc_step_sharp=50.0, cc_freq=2.0, cc_oct=3, cc_lac=3.0,
    cc_feat=32, cc_pos_major_amp=0.0, cc_pos_major_rough=0.0,
    # real condition points of the training / held-out rows: 'uniform', 'grid' (d_c 1), 'sobol', 'mid' (held-out: the
    # midpoints of the training grid)
    cond_draw='uniform', held_draw='uniform',
    # mixed: n_mol molecules (cc points) x n_disc conditions, n_cond = n_mol x n_disc (row r = molecule r // K, k = r % K)
    n_mol=0,
    # which training rows the prior anchors (prior_conds): 'all'; 'every' (row / molecule i % prior_every == 0);
    # 'frac' (the first max(1, round(prior_frac n)) of a random order, holes_seed); 'side' (real column prior_axis < 0).
    # prior_p_min: a basin below this mass under p is not found (the search's energy window). prior_holes also 'sg'
    # (mixed: condition k's hole set in every molecule) and 'mol' (mixed: molecule i's set in every condition).
    # prior_sys_n: on top of the rest, prior_sys_n basins missed in every row (one per tercile of the mean mass, then
    # cycling; generator holes_seed + 818): a class no row's prior covers (miss_orph)
    prior_conds='all', prior_every=1, prior_frac=1.0, prior_axis=0, prior_p_min=0.0, prior_sys_n=0,
    # TB's conditions per step: 'all' training rows, or 'anchored' rows only (no TB exploration at unanchored rows)
    tb_conds='all',
    # anchors
    n_cond=64, n_held=32, m_s=32, kicks=4, noise=0.05,
    # anchor policy: 'p' = exact draws of p (counts per mode follow p's weights); 'equal' = m_s/M exact draws from
    # each mode (support everywhere, weights flat: what a search gives); 'subset' = each condition's draws come
    # equally from anchor_modes of its M modes picked at random (full support only across conditions)
    anchor_mode='p', anchor_modes=2,
    # MLE rows: 'draws' = the m_s exact draws each kicked `kicks` times (above); 'centres' = for each mode the anchors
    # found, mle_copies kicked copies of that mode's centre (one search minimum per found basin, equal rows per basin,
    # like the crystal's noised minima). The kick law (kick_law) for either: 'gauss' = N(0, noise^2) per row;
    # 'loguni' = a uniform direction in R^N at radius sigma x 10^U(log10 kick_lo, log10 kick_hi) (kick_lo/hi in units
    # of the target's sigma; the crystal kicks minima at radii 10^U(-2, -0.375) A, 1.625 decades)
    mle_rows='draws', mle_copies=32, kick_law='gauss', kick_lo=0.1, kick_hi=4.2,
    # approximate-Hessian kick laws (kick_law / tb_kick_law; owner 2026-12-19/20): 'hess_k' = the basin's frame and
    # widths on its hess_rank stiffest axes, every other axis one width with variance 1 / (mean curvature of those
    # axes) (a trace estimate); 'hess_est' = covariance H^-1 of H fitted by ridge regression (ridge hess_ridge x
    # tr(D^T D) / N) of the target's force minus its force at the minimum on hess_n offsets D (uniform directions,
    # radii sigma x 10^U(log10 kick_lo, log10 kick_hi), kept only within hess_window nats of the minimum's log R:
    # candidates drawn hess_n at a time, at most 50 rounds), eigen-widths capped at hess_cap (chart units). Either is
    # drawn at noise / sigma x that factor (noise = sigma: thermal); one factor per basin, also read by force_norm
    # 'anchor'. Every candidate + the minimum is one force call, counted in hess_calls (logged with each TB record).
    hess_rank=0, hess_n=0, hess_ridge=1e-3, hess_cap=0.2, hess_window=6.0,
    # the basin centres MLE 'centres' rows and TB's centres / centres_kicked store are built around (_centres):
    # 'minima' = each found basin's minimum; 'band' = band anchors (_band): band_starts uniform starts per condition,
    # band_steps Rprop steps on -log R, states recorded every band_every steps, those within band_kT nats of the
    # condition's best recorded log R kept, thinned greedily (highest log R first) to >= band_net x sigma apart
    # (minimum image); then only those in a found basin of the condition (resp argmax in cov)
    anchor_src='minima', band_starts=2048, band_steps=300, band_every=5, band_kT=10.0, band_net=0.5,
    # band descents' starts: 'uniform' = uniform in the box; 'kicked' = exact target draws (target.sample, basins by
    # mass) each kicked in a uniform direction at radius sigma x 10^U(log10 band_kick_lo, log10 band_kick_hi)
    band_from='uniform', band_kick_lo=3.0, band_kick_hi=100.0,
    # flow
    blocks=2, bins=8, hidden=64, depth=2, context_dim=32, context_hidden=64, level_hidden=64,
    # conditioner: 'made' (hidden x depth) or 'transformer' (the crystal NF's causal transformer: tf_width, tf_layers,
    # tf_heads, tf_norm, MLP tf_mlp_ratio x width; bf16 layers unless tf_fp32). min_bin_height > 0: floor on every
    # row's bin heights; tied > 0: knot derivatives tied to the neighbouring bin slopes (the crystal NF uses 1e-7 / 2.0)
    conditioner='made', tf_width=256, tf_layers=4, tf_heads=8, tf_norm='layer', tf_mlp_ratio=4, tf_fp32=0,
    min_bin_height=0.0, tied=0.0,
    # tf_dropout > 0: dropout on each transformer layer's MLP output while training (a toy-side hook; the crystal
    # conditioner has none). tf_ckpt 0: no layer recomputation in backward (speed only; same arithmetic)
    tf_dropout=0.0, tf_ckpt=1,
    # fourier_k > 0: conditioner features sin/cos(2^j pi x), j = 1..k, as the crystal NF's nf fourier_k (transformer
    # conditioner only; the added input weights start at zero). mle_ema in (0, 1): every MLE evaluation reads an
    # exponential moving average of the flow's weights (decay min(mle_ema, (1 + t) / (10 + t)) at step t); the
    # training loss in trace.jsonl stays the raw weights'. The raw weights carry on into TB.
    fourier_k=0, mle_ema=0.0,
    # tb_ema in (0, 1): the same weight averaging through TB (restarted from the weights TB starts from, same warm-up
    # rule): every TB evaluation reads the averaged flow; q's training draws stay on the raw weights (on-policy)
    tb_ema=0.0,
    # eval_iso 1: every evaluation draws from its own random streams (p's draws on a generator and q's draws on the
    # global RNG, both seeded by the step; the training streams saved before and restored after), so evaluations do not
    # perturb training and runs at the same step share their evaluation draws. 0: evaluations consume the training
    # streams (the old behaviour)
    eval_iso=0,
    # ema_extra: comma-separated extra TB weight-averaging decays (same warm-up rule as tb_ema); kl_raw 1: at each TB
    # evaluation also the raw weights. Each extra readout is KL(p||q) alone (q's density on eval_samples exact draws of
    # p per eval condition, one draw set per evaluation shared by all of them, and by kl_ema: tb_ema's average on the
    # same draws), in 'train' as kl_raw / kl_ema<decay> / kl_ema
    ema_extra='', kl_raw=0,
    # final_eval_samples > 0: after training, KL(p||q) on this many exact draws of p per eval condition (fixed seed,
    # chunked), for the evaluated weights (TB: tb_ema's average if on; MLE-only: mle_ema's) and the raw weights:
    # summary 'final_kl' {kl, kl_se, kl_raw, kl_raw_se, samples}
    final_eval_samples=0,
    # min_bin_width > 0: the spline bins' floor (fraction of the interval; the library's _MIN_BIN 1e-3), set in this
    # process only (energies/prior_flow._MIN_BIN); it floors the widths, and the heights where min_bin_height is 0
    min_bin_width=0.0,
    # eval_held 0: evaluations skip the held-out conditions (on an unconditional target, d_c 0, they are the same
    # target as the training conditions: a second readout with independent draws, ~half of every evaluation's cost)
    eval_held=1,
    # gpu_util_cap > 0 (percent; owner 2026-12-06: keep the laptop's card below ~80% so the machine does not stutter):
    # after every training step (and between evaluation chunks) the run sleeps; the step sleep follows the whole card's
    # utilisation (NVML, every process counted: gpu_load.py) averaged over ~20 s, up while the average is above the
    # cap, down while below it, within [0, 0.5] s (_pace). Speed only: the arithmetic is unchanged. 0 = off
    gpu_util_cap=0.0,
    # tb_from_ema 1 (with mle_ema > 0): TB starts from MLE's averaged weights (what MLE's evaluations read) instead of
    # its raw weights
    tb_from_ema=0,
    # tb_clip_rel > 0: adaptive TB grad-norm clip (a spike filter): the flow's grad norm is clipped to tb_clip_rel x a
    # running reference, the EMA (decay tb_clip_decay) of the clipped norms, after a tb_clip_warm-step warm-up (no
    # clip before it); the norm is traced ('gn')
    tb_clip_rel=0.0, tb_clip_decay=0.99, tb_clip_warm=50,
    # TB optimizer: 'adam' (betas (tb_b1, tb_b2); None = the library's 0.9 / 0.999) or 'soap' (soap.py: Adam in the
    # Shampoo eigenbasis, betas (soap_b1, soap_b2), its second-moment statistics also averaged at soap_b2; eigenbasis
    # refreshed every soap_freq steps); MLE always Adam. soap_1d 1: 1-D parameters (biases, norms) also
    # preconditioned (a full [n, n] statistic each; the original setting), 0: plain Adam on them (the reference's);
    # soap_refresh 'eigh' (full eigendecomposition each refresh) or 'qr' (one power-iteration step + QR, cheaper)
    tb_opt='adam', soap_freq=10, soap_1d=1, soap_refresh='eigh', tb_b1=None, tb_b2=None, soap_b1=0.95, soap_b2=0.95,
    # spline_init 'quantile' (transformer conditioner): the first block's splines start with knots at the quantiles
    # of each row's flattened marginal p^(1/8) + 5% uniform, read from 50,000 exact draws (the toy's stand-in for a
    # covering prior) and set as a per-row output bias (CausalTransformerConditioner.set_row_bias). 'even': the
    # identity start (even knots).
    spline_init='even',
    # spline family of every flow block in this process (owner 2026-12-18): 'rq' (rational-quadratic, the default) or
    # 'bspline' (energies/bspline.py: C2 cubic B-spline, closed-form inverse, density <= 3 x interval mean; `tied`
    # and the knot-jump penalty do not apply). Set as energies/prior_flow._SPLINE at Arm init; a start records it.
    spline='rq',
    # MLE optimizer: Adam (AdamW when weight_decay > 0) with betas (0.9, adam_b2); grad_clip > 0: global grad-norm clip
    adam_b2=0.999, weight_decay=0.0, grad_clip=0.0,
    # MLE
    mle_lr=1e-3, mle_batch=512, mle_max=4000, mle_min=200, mle_eval_every=100, mle_patience=5, mle_tol=1e-3,
    mle_ramp=200, lr_from=0.01,
    # mle_fresh=1: every MLE step trains on mle_batch FRESH exact draws of p at random training conditions, kicked
    # by the same law as the anchors (kick_law / noise; noise 0 = exact draws): unlimited data, so the MLE end
    # measures what the flow can express, not what it memorised. The anchors still feed held_nll and TB.
    # mle_decay_steps > 0: cosine decay of the MLE LR to mle_lr_end x over the last mle_decay_steps of mle_max, and
    # MLE runs exactly mle_max steps (no patience stop)
    mle_fresh=0, mle_decay_steps=0, mle_lr_end=0.1,
    # mle_live=1 (mle_rows 'centres'): every MLE step draws fresh kicks of the basin minima (the same law as the stored
    # MLE rows, equal draws per found basin) instead of sampling the fixed store: unlimited rows, nothing to memorise
    mle_live=0,
    # force (score) matching (owner 2026-12-03): + w x F on the flow's score against the target's, F = mean over
    # force_n rows of e(r), r = sigma x (grad_x log q - grad_x log R) (in basin widths; one extra backward per step).
    # force_w_mle / force_w_tb: the weight in MLE (on the MLE batch rows) / in TB (on force_rows: 'fresh' draws of q,
    # 'stored' rows, 'both'); force_norm: 'none' e = |r|^2 / N, 'rel' e = |r|^2 / (|sigma grad log R|^2 + N) (error
    # relative to the force), 'huber' e = Huber(|r| / sqrt N, knee 1) (each row's pull clipped); force_anneal: the
    # weight over its phase, 'const', 'down' (linear 1 -> 0) or 'up' (0 -> 1); 'metric' = each row's residual in its
    # responsible basin's frame times that basin's widths, then Huber (the true basin: an oracle); 'anchor' = the
    # residual times the covariance factor of the row's NEAREST stored minimum under tb_kick_law hess / hess_k /
    # hess_est (|L^T r|), then Huber (no oracle label; hess_k / hess_est: no oracle covariance)
    force_w_mle=0.0, force_w_tb=0.0, force_norm='none', force_anneal='const', force_rows='fresh', force_n=64,
    # knot-jump penalty (owner 2026-12-18): + jump_w x sigma^2 x the mean over rows of the per-dim mean squared jump of
    # the spline score d/dx log f' at the knots of every spline the rows evaluate (energies/prior_flow.py::knot_jump_sq,
    # closed form in the spline parameters; 0 where f is C2). MLE: on the MLE batch's own forward; TB: one extra forward
    # on jump_n of the step's fresh draws. Costs no energy calls.
    jump_w=0.0, jump_n=256,
    # force_probe_every (readout only, owner 2026-12-19): every this many TB steps with a TB force term, the TB-side and
    # force gradients on the flow are taken separately before the shared clip; logs fp_gn_tb, fp_gn_force (norms) and
    # fp_cos (their cosine). force_sat: share of force rows past the Huber knee (fixed-size pulls). 0 = off.
    force_probe_every=50,
    # TB
    loss='pooled', center='mean', beta=10.0, tb_steps=3000, tb_lr=3e-4, tb_ramp=500, tb_decay_steps=0,
    tb_lr_end=0.1, conds_per_step=16, fwd_per_cond=16, bwd_per_cond=4, head_lr=3e-3, switch='fresh', tween_steps=500,
    # TB variants (each off at its default)
    tb_seed=-1,        # >= 0: reseed the global torch RNG and the run's generator at TB entry (TB-phase seed)
    # reward tempering: every log R the TB loss reads (fresh, replayed and stored rows, the head's targets, the force
    # and pathwise terms' grad log R) is multiplied by beta(s) = tb_beta0 + (1 - tb_beta0) min(1, s / tb_beta_steps),
    # s = TB step; evaluations, sensors and readouts keep the true log R; replay stores the true log R (beta at use)
    tb_beta0=1.0, tb_beta_steps=3000,   # tb_beta0 1 = off
    tb_noise=-1.0,     # >= 0: TB's stored rows rebuilt from the pre-kick anchors at this noise (0 = exact anchors);
    #                    MLE's rows are unchanged. < 0: TB uses MLE's stored rows
    tb_rows='anchors',  # 'centres': TB's stored rows are instead the centre of each mode a condition's anchors drew
    #                    from (one row per found mode, like one search minimum per basin); overrides tb_noise.
    #                    'centres_kicked': tb_copies kicked copies of each found mode's centre (no centre itself), by
    #                    tb_kick_law: 'gauss' at width tb_noise, or 'loguni' at radii sigma x 10^U(tb_kick_lo, tb_kick_hi),
    #                    or 'curv' (curv_kick): copies in pairs on one ray, a 'loguni' trial then a second point at the
    #                    local thermal distance read from the trial's energy rise, the centre's slope taken out
    tb_copies=32, tb_kick_law='gauss', tb_kick_lo=0.1, tb_kick_hi=4.2,
    tb_copies_by='equal',   # centres_kicked: 'equal' copies per found basin, or 'mass' (in proportion to its mass)
    tb_copies_mult=1.0,   # centres_kicked: tb_copies x this (rounded, at least 1 per basin)
    tb_reach_mult=1.0,    # centres_kicked: the stored rows' kick size x this ('gauss' / 'hess': tb_noise; 'loguni': both
    #                       tb_kick_lo and tb_kick_hi, so the radius range keeps its decades)
    fkl_w=0.0,         # > 0: + fkl_w x the self-normalised importance-weighted forward KL on q's fresh draws, per condition
    #                    -sum_i (w_i - 1/n) log q(x_i), w = softmax over the condition's n draws of log R - log q
    #                    (detached; the -1/n is a zero-mean baseline); no extra energy calls
    pw_frac=0.0,       # > 0: the pathwise reverse-KL gradient on pw_rows of q's fresh draws (implicit draw: d/dtheta of
    #                    sum_i f_i . x_i, f = grad_x(log q - log R) at fixed weights) added to the TB gradient at
    #                    pw_frac x its norm, before the clip; each row's force counts as an energy call
    pw_rows=64,
    wide_frac=0.0,     # > 0: on a live TB step, the last round(wide_frac x fwd_per_cond) fresh draws per condition are
    #                    replaced by draws of q^wide_beta: wide_pool x that many draws of q per condition, resampled by
    #                    multinomial on weights q^(wide_beta - 1) (no energy calls); they then enter the loss and replay
    #                    as fresh draws. Logs wide_ess (mean normalised ESS of the resampling weights)
    wide_beta=0.5,
    wide_pool=8,
    wide_level_excl=0,  # with wide_frac and center mest: 1 = the level reads only the untempered fresh rows (they are not
    #                    draws of q; they still enter the loss); 0 = every fresh row, as fsm_dec12 ran
    # replay (owner 2026-12-07, "a naive replay recipe to build around"): every live draw of q (x, condition, log R, log q at
    # the draw) is stored; on all but every replay_live_every-th TB step the forward rows are drawn from the store instead
    # of from q (no energy calls; log q recomputed under the current weights, so replay rows enter the loss as forward
    # draws would). They never set the level (owner 2026-12-09, a rule: the level's forward part comes from fresh
    # draws only): a per-step level is computed on live steps and cached per condition, and a replay step uses the
    # cached one; a level computed inside the loss from its own rows (loss vargrad, center mean / mean_detached /
    # fwd_mean) is refused with replay. replay_live_every 1 = live draws every step (replay off in effect);
    # replay_cap: store size, oldest rows dropped first; replay_eval 1: evaluation draws of q on the training conditions
    # are stored too (and counted as energy calls). Draw rule replay_select: 'uniform'; 'recent' (weight exp(-age /
    # replay_tau) steps); 'resid' (|u - level|^kappa on a uniform candidate pool of replay_pool x the rows, u = log R -
    # log q now, level = the pool's median u), 'resid_pos' / 'resid_neg' (only rows above / below the level: q too low /
    # too high there), 'lowR' / 'highR' (high- / low-energy rows, weight exp(-/+ kappa x standardised log R)), 'lowq'
    # (rows rare under q now, weight exp(-kappa x standardised log q now): the regions q is abandoning); weights
    # floored at 0.1 x their median. replay_iw 1: rows drawn by a non-uniform rule carry w = 1/(pool x p) (self-normalised),
    # so the loss estimates the uniform-over-pool one; replay_stale 1: w x exp(clip(log q now - log q at the draw, +-2))
    # (towards the current policy). replay 0 = off
    replay=0, replay_live_every=4, replay_cap=65536, replay_eval=0, replay_select='uniform', replay_tau=1000.0,
    replay_kappa=1.0, replay_pool=4, replay_iw=0, replay_stale=0,
    replay_max_age=0,  # > 0 (replay): replay draws (training's and the sensor's) use only stored rows at most this many TB
    #                    steps old (s - birth); a drawn condition with fewer such rows than a batch makes the step live.
    #                    replay_cap's FIFO is unchanged (the ceiling filters draws, not the store). 0 = off
    rp_gap_floor=0.0,  # < 0 (replay): the replay-gap tether: an effective cadence k_eff in [1, replay_live_every] (live
    #                    when s % round(k_eff) == 0) moved at each TB eval by _tether_control on the interval's rp_gap
    #                    (nats; below the floor: more live steps). 0 = off (live every replay_live_every)
    rp_gap_floor_rel=0.0,  # > 0 (with rp_gap_floor): the floor at each eval is -max(|rp_gap_floor|,
    #                    rp_gap_floor_rel x m), m = the interval's mean fw_err (fresh misfit, nats), so the tolerated gap
    #                    widens while the losses are large; |rp_gap_floor| is its smallest size (logged: rp_floor)
    replay_cap_auto=0,  # 1 (replay, replay_max_age > 0): the replay store holds replay_max_age x the fresh rows of one
    #                    live step (fwd_per_cond x conds_per_step), every row the age ceiling can admit even when every
    #                    step is live (k_eff 1), instead of replay_cap
    grad_probe=0,     # 1 (replay, logging only): on each live step, Huber-TB gradients over the flow weights (no
    #                    energy calls, .grad untouched) of three thirds of the fresh draws, the replay sensor's rows and
    #                    the stored rows, at each condition's previous live level; their inner products, raw and in the
    #                    optimiser's metric, give the gw_* readings (see _grad_probe)
    dir_probe=0,       # 1 (replay, logging only): EMAs of each TB step's flow gradient (before the clip) by step kind and parity, each over dir_window TB steps; dir_* readings at evals (_dir_update, _dir_readings)
    dir_window=512,
    tb_live='off',     # TB's stored rows drawn afresh every step (owner 2026-12-07: is the fixed store too sparse to cover
    #                    the basins, or too easy to memorise?): 'kicks' = the store's own rows (same entries, so the same
    #                    equal copies per found basin) kicked anew from their minima by the store's law and width every
    #                    step (needs tb_rows centres_kicked; no fixed point to memorise, the same information);
    #                    'exact' = exact draws of p every step (an oracle store, the ceiling). Same rows per step and
    #                    energy calls as the fixed store; the fixed store stays for the readouts (st_*, overfit sensor).
    #                    'off' = the fixed store
    tb_reuse_cap=0,    # > 0 (with tb_rows centres_kicked, tb_live off): a stored row is replaced by a fresh kick from its
    #                    own minimum (same law and width) once TB has used it this many times; each new row costs one
    #                    energy call (counted in stored_calls). 0 = never (the fixed store). 1 = a new kick per use, as
    #                    tb_live kicks. The held-out kicks (ovf_tb_ho) and mirrors (ovf_tb) follow the store
    tb_refresh_n=0.0,  # > 0 (tb_rows centres_kicked, tb_live off, tb_reuse_cap 0): stored rows re-kicked from their own minima per live TB step (float, accumulated; most-used rows first; _store_refresh)
    tb_store_cap=0,    # with tb_refresh_n / ovf_target: store row limit; new rows are appended below it, replace the chosen rows at it. 0 = the initial size
    ovf_target=0.0,    # > 0: tau (nats) for ovf_tb_ho; at each eval the refresh count n is moved by _ovf_control. 0 = n fixed at tb_refresh_n
    ovf_n_max=0,       # upper bound on the controller's n; 0 = bwd_per_cond x conds_per_step x (replay_live_every with replay, else 1)
    ovf_target_rel=0.0,  # > 0 (with ovf_target, replay): the controller's target at each eval is
    #                    tau = max(ovf_target, ovf_target_rel x m), m = the interval's mean fw_err (the live steps'
    #                    median |u - level| of the fresh draws, nats, each clamped at 10), so tau falls with the losses
    #                    and ovf_target is its floor (logged: ovf_tau). 0 = tau fixed at ovf_target
    ovf_sensor_every=1,  # > 1 (with tb_refresh_n / ovf_target): ovf_tb_ho reads only the store slots whose index is a
    #                    multiple of it (at most 4,096), so only those slots' held-out twins need an energy call
    #                    (twin_calls counts only them). 1 = a fixed random subset of 4,096 rows, every new row's twin counted
    forget_probes=0,   # >= 2 (tb_rows centres_kicked; readout only, nothing acts on it): the forgetting readout
    #                    (_forget_stats). Per anchor (the store's unique minima, at most FORGET_ANCHORS), forget_probes
    #                    fixed probe points per probe set (forget_sets) chosen at TB start and never trained on. At each
    #                    TB eval, per set: each anchor's mean change in log q over
    #                    its probes since the reference (forget_window), minus its condition's median change (log Z
    #                    cancels: a fixed constant per condition), over the larger of its standard error and the
    #                    condition's robust spread of that difference (MAD); flagged below -3: an outlier against the
    #                    condition's other anchors
    forget_window=1000,  # forget_probes: the reference is log q at the latest TB eval at least this many steps back (TB
    #                    start until one is); 0 = TB start throughout
    forget_sets='kick',  # forget_probes: comma list of probe sets, each judged on its own (keys forget_<set>_*), all on the
    #                    same anchors. 'kick': the anchor and forget_probes - 1 kicks by the store's law ('curv': its
    #                    'loguni' trial); 'exact': forget_probes exact draws from the anchor's basin under the target
    #                    (toy only: probes spread over the basin's mass); 'curv': forget_probes held-out two-point
    #                    children (forget_probes / 2 pairs by curv_kick; even forget_probes), what a crystal store's
    #                    held-out twins would be (the toy's energy reads for them are not counted in calls)
    mle_watch=0,   # 1 (tb_rows centres_kicked; readout only, never acts): at every MLE eval, each anchor's residual
    #                    log q - log R averaged over the children the TB store will hold (the same rows: _store_build on
    #                    the store's own generator), minus its condition's median (log Z cancels). MLE never trains on
    #                    them (live draws), as the crystal's pre-built children are unseen until TB. Keys mlew_*;
    #                    per-anchor values in lineprobe.jsonl. Its mle_ prefix gives runs that set it their own MLE start
    lineprobe=0,   # k >= 1 (tb_rows centres_kicked, tb_kick_law curv or loguni; readout only): at every TB eval, per
    #                    stored pair (curv: anchor x0, trial x1, second x2 on one ray; loguni: x0 and one child) a 1-D
    #                    quadratic of the energy along the ray from the stored energies (with the anchor's force: 'f';
    #                    without: 'n', curv through the 3 energies, loguni taking the anchor as a minimum), and live
    #                    log q at k unseen points spread inside the stored span: probe residual log q + E_fit, beside
    #                    the stored rows' and the anchor's own residuals, per anchor minus its condition's median. Keys
    #                    lp_*; per-anchor values in lineprobe.jsonl
    store_diag=0,  # 1 (tb_rows centres_kicked; readout only, never acts): at every TB eval, per found basin, three
    #                    store-failure sensors built only from what a crystal run has (stored rows with energies and
    #                    forces, live log q, the model's own draws with energies, held-out twins), beside the toy's exact
    #                    truth for each (_sd_stats). Keys sd_*; per-basin values in store_diag.jsonl
    tb_copies_skew='',  # 'f,k' (tb_rows centres_kicked, tb_copies_by equal): a planted anchor mis-weighting. A share f
    #                    of the found basins (fixed seed 32,000 + seed) get k x the stored rows of the rest (copies
    #                    rounded, at least 1; curv then rounds up to whole pairs). '' = every basin alike
    fresh_sense=0,   # 1 (with the continuous refresh, tb_refresh_n / ovf_target): every new stored row is read once,
    #                    when it is made and before any training on it: d = log R - log q (the model's shortfall there,
    #                    nats). Per found basin (condition x anchor mode) an exponential average of d over its new rows
    #                    (weight fresh_rate per refresh event). The basin's deficit D = that average minus its
    #                    condition's median over basins read. Readout only unless fresh_boost; no RNG, no energy calls
    #                    beyond the row's own. Keys fs_*; per-basin D in store_diag.jsonl ('fresh_d') when store_diag
    fresh_boost=0.0,   # > 1 (needs fresh_sense): extra new rows toward basins in deficit, on top of the refresh. A basin
    #                    with D > fresh_gap asks for min(fresh_boost, exp(D - fresh_gap)) - 1 times its share of the
    #                    refresh count per live step (0 at D <= fresh_gap); each extra row is a fresh kick from a row of
    #                    a boosted basin (drawn by that weight) and replaces one of the store's most-used rows (pairs for
    #                    curv), so the store size is unchanged and weight moves to the basins in deficit. Bounded: at
    #                    most (fresh_boost - 1) x the refresh count per live step. 0 = off
    fresh_gap=1.0,   # nats: the deficit a basin must exceed before fresh_boost acts on it
    fresh_rate=0.2,  # fresh_sense: weight of each refresh event's mean d in a basin's average (0 < rate <= 1)
    fresh_probe_hi=0.0,  # > 0 (needs fresh_sense): the sensor reads probe rows instead of the new stored rows: one per
    #                    new row, from the same minimum by the store's kick law with tb_kick_hi replaced by this value,
    #                    on their own generator (training draws unchanged). Probes are never stored or trained on; one
    #                    energy call each (fs_probe_calls, in neither calls nor stored_calls, like twin_calls). 0 = off
    fresh_probe_ray2=0,  # 1 (needs fresh_sense; not with fresh_probe_hi): the sensor reads two-ray probes instead
    #                    (owner 2026-12-17): per new row (per new pair under tb_kick_law curv) one probe group from the
    #                    same minimum on the probe generator: a two-point ray along a uniform direction u (trial at
    #                    sigma x 10^U(log10 tb_kick_lo, log10 fresh_ray_hi), second at r2 = sqrt(2 eps / kappa), eps ~
    #                    chi2_N / 2, kappa the trial's curvature with the minimum's slope removed, cap fresh_ray_cap x
    #                    sigma x fresh_ray_hi), then a second ray along one dimer rotation of u, v = u - (u.Hu / |Hu|^2) Hu,
    #                    Hu from the trial's force difference. The sensor reads d = log R - log q at the two SECOND
    #                    points (thermal energy along each ray), and per ray the curvature ratio lambda = kappa_E /
    #                    kappa_q (kappa_q the same read on -log q; free model evals): per-basin average of ln lambda
    #                    ('fresh_lam' in store_diag.jsonl; < 0 = q narrower than the energy along the rays). Four energy
    #                    calls per group (fs_probe_calls); probes never stored or trained on
    fresh_ray_hi=7.746,  # fresh_probe_ray2: the trial range's top (sigma units); the store's own tb_kick_hi does not apply
    fresh_ray_cap=30.0,  # fresh_probe_ray2: the second point's cap in units of sigma x fresh_ray_hi (toy CURV_CAP is 3:
    #                    rays along soft directions need more; the toy flow_fill_dec17 battery)
    level_kappa=0.0,  # center 'exact': L(c) = exact log Z(c) + level_kappa (nats)
    head_nf=0,         # > 0: the level head's regression target uses only the first head_nf draws per condition
    knee_mad=0.0,      # > 0 (own-level pooled loss only): each side's knee = knee_mad x its residual scale this step,
    #                    1.4826 x median |u - L| over that side's rows (about the shared level L, so it includes the
    #                    side's offset from L), floored at 0.1 nat; replaces beta / beta_fwd. (Huber's 1.345 sigma is an
    #                    estimation-efficiency rule for the level; it does not justify clipping the stored side's pull.)
    knee_side='both',  # with knee_mad: 'both' sides MAD-scaled, or 'fresh' only (stored keeps beta)
    strat_samples=0,   # > 0: per-basin mass readout q_m / p_m = E over x ~ p(.|m) of q(x)/p(x), this many exact draws
    #                    per basin per eval condition (no energy calls); reports the worst |ln q_m/p_m| overall and on
    #                    basins under 5% of p, and basins with q_m < 0.1 p_m at any mass
    head_target='lme',  # the head's regression target per condition: 'lme' = log-mean-exp of the draws' log R - log q
    #                    (importance estimate of log Z); 'mean' = their plain mean (Jensen bound; the live emp_z target);
    #                    with the pooled loss's stored rows (owner 2026-12-09, level bracket): 'rlme' = the reverse
    #                    log-mean-exp over the condition's stored rows, -lme(log q - log R) (harmonic-mean estimate,
    #                    consistent for draws of p; ours are kicks); 'bridge' = the Meng-Wong bridge estimate from both
    #                    sides (bridge_log_z); 'mix' = head_bwd_w x rlme + (1 - head_bwd_w) x lme. A condition with no
    #                    stored row this step falls back to 'lme'
    head_bwd_w=0.7,    # head_target mix: the reverse estimate's weight
    tail_drop=0.0,     # > 0: q's draws whose log R - log q is more than this many nats below their condition's median
    #                    over the step's draws leave the TB loss (not the head's target)
    mle_mix=0.0,       # > 0: TB loss + mle_mix x NLL of mle_batch of TB's stored rows
    beta_fwd=0.0,      # > 0: pooled loss first-side knee (needs a detached centre, e.g. center=fwd_mean)
    ratio=0.0,         # in (0, 1): pooled loss stored-row share target (subsamples a side)
    adam_eps=1e-8,     # TB optimiser's Adam eps
    head_prefit=0,     # > 0: steps fitting the level head alone (on q's draws) before TB
    graph_draws=0,     # 1 (CUDA): q's draws of up to GRAPH_DRAW_MAX rows (TB's fresh draws; evaluation chunks when
    #                    gpu_util_cap > 0) replayed from a CUDA graph captured once per shape (speed only: the same kernels
    #                    and random stream, the same draws bit for bit; the decode is launch-bound, ~2,000 launches a draw)
    graph_density=0,   # 1 (CUDA): the TB step's two density passes (q's draws, the stored rows) and their backward replayed
    #                    from CUDA graphs captured once per shape (torch.cuda.make_graphed_callables; speed only, the same
    #                    kernels: ~4,500 launches a step fewer). Eager where the step subsamples the stored side (ratio)
    #                    or the loss reads no stored row (vargrad)
    graph_mest=0,      # 1 (center mest, CUDA): the M-estimate's bisection replayed from a captured CUDA graph (speed
    #                    only: the same kernels, the same level bit for bit; ~600 kernel launches a step fewer)
    # MLE start reuse: save_mle=<path.pt> writes the MLE-end state; init_from=<path.pt> loads it and skips MLE (target,
    # anchor and flow settings must match the saved ones)
    save_mle='', init_from='',
    save_tb='',   # <path.pt>: the TB-end flow (raw weights + the EMA weights evaluations read), readout only
    # eval / bounds
    eval_every=250, eval_conds=64, eval_samples=1024, kl_bar=0.001, kl_bar_loose=0.01, max_minutes=40.0, mem_frac=0.06, device='cuda',
    # starved-anchor readout (_anchor_sensor; reads q's eval draws only: no random draws, no energy calls, training
    # unchanged). Anchors: train = the TB store's unique minima (tb_rows centres_kicked, TB phase), else the MLE
    # pre-kick anchors; held = the held conditions' found basin centres. Logged per set: anchor_starved = share of
    # anchors with no q eval draw of their condition within r; anchor_nn_med = median nearest-draw distance / r;
    # anchor_r, anchor_n. r = anchor_r_mult x the stored rows' top kick radius: 'loguni' sigma x kick_hi;
    # 'gauss' / 'hess' noise x sqrt(chi2_N 95%); no kick: sigma x sqrt(chi2_N 95%). Circular rows: minimum image
    anchor_sensor=1, anchor_r_mult=1.0,
)
# settings a saved MLE start fixes (init_from refuses a mismatch)
START_KEYS = ('seed', 'N', 'kinds', 'd_c', 'M', 'sigma', 'smooth', 'mode_amp', 'weight_spread', 'level_amp', 'n_feat',
              'target_seed', 'aniso', 'rot', 'skew', 'hier', 'width_mult', 'n_disc', 'disc_w', 'disc_level', 'prior_holes',
              'holes_seed', 'holes_n', 'n_cond', 'n_held', 'm_s', 'kicks', 'noise', 'anchor_mode', 'anchor_modes', 'blocks', 'bins', 'hidden', 'depth',
              'context_dim', 'context_hidden', 'level_hidden', 'mle_rows', 'mle_copies', 'kick_law', 'kick_lo', 'kick_hi',
              'mle_fresh', 'mle_decay_steps', 'mle_lr_end', 'conditioner', 'tf_width', 'tf_layers', 'tf_heads', 'tf_norm',
              'tf_mlp_ratio', 'min_bin_height', 'tied', 'tf_dropout', 'tf_ckpt', 'fourier_k', 'spline_init',
              'disc_op', 'disc_rho', 'cond_in', 'holes_own', 'cond_draw', 'held_draw', 'n_mol', 'prior_conds',
              'prior_every', 'prior_frac', 'prior_axis', 'prior_p_min', 'prior_sys_n', 'hess_rank', 'hess_n',
              'hess_ridge', 'hess_cap', 'hess_window') + tuple(f'cc_{k}' for k in (
                  'pos_amp', 'pos_rough', 'w_amp', 'w_rough', 'width_amp', 'width_rough', 'level_amp', 'level_rough',
                  'gates', 'gate_thr', 'gate_sharp', 'gate_rough', 'off', 'step_n', 'step_shift', 'step_w',
                  'step_sharp', 'freq', 'oct', 'lac', 'feat', 'pos_major_amp', 'pos_major_rough'))
CC_KEYS = tuple(k for k in START_KEYS if k.startswith('cc_'))
# prior knobs: any one off its default restricts the prior (_prior_mask returns a per-row mask)
PRIOR_KEYS = ('prior_holes', 'prior_conds', 'prior_p_min', 'holes_own', 'prior_sys_n')
# cell classes (cell_classes): code -> readout tag; 0 = found (the 'found' split)
CELL_TAGS = {5: 'found_own', 1: 'miss_sg', 2: 'miss_mol', 3: 'miss_far', 4: 'miss_orph'}
# the loss centres this harness computes itself (detached level per condition; per-row TB against it, the pooled
# loss's detached-centre formula with knee beta on stored rows and beta_fwd on q's draws):
#   exact         L = exact log Z(c) + level_kappa
#   exact_nolift  L = exact log Z(c) + the condition's mean (log p - log q) over TB's stored rows at the last eval,
#                 so the stored rows' mean offset is ~0 (no systematic lift; residual fitting only)
#   fwd_median    L = median of log R - log q over the condition's draws this step
#   fwd_lme       L = log-mean-exp of the same (the per-step importance estimate of log Z)
#   fwd_mean_h    L = mean of the same: pooled center fwd_mean, recomputed here (a check on this path)
#   mid           L = (J_f + J_b) / 2: the midpoint of the fresh draws' and the stored rows' mean log R - log q,
#                 whatever their row counts (J_f alone for a condition with no stored row this step)
OWN_CENTERS = ('exact', 'exact_nolift', 'fwd_median', 'fwd_lme', 'fwd_mean_h', 'mest', 'mid')


def prior_restricted(c):
    """True when a prior knob is off its default (the prior finds less than every basin at every training row)."""
    return any(c.get(k, DEFAULTS[k]) != DEFAULTS[k] for k in PRIOR_KEYS)


def make_target(c, device='cpu'):
    """The config's MixtureTarget. On the cc path (hier with d_c >= 1) the separation guard and the mixed own-basin
    placement are checked at the training and held-out real points the run will draw."""
    hier = json.loads(c['hier']) if c['hier'] else None
    cc_on = hier is not None and int(c['d_c']) >= 1
    cc = {k[3:]: c.get(k, DEFAULTS[k]) for k in CC_KEYS} if cc_on else None
    check = None
    if cc_on:
        from target import real_conditions
        K = max(int(c.get('n_disc', 0)), 1)
        mol = int(c.get('n_mol', 0)) > 0
        nt, nh = (int(c['n_cond']) // K, int(c['n_held']) // K) if mol else (int(c['n_cond']), int(c['n_held']))
        check = torch.cat([real_conditions(nt, int(c['d_c']), 1000 + c['target_seed'], c.get('cond_draw', 'uniform')),
                           real_conditions(nh, int(c['d_c']), 2000 + c['target_seed'], c.get('held_draw', 'uniform'))])
    return MixtureTarget(N=c['N'], kinds=c['kinds'], d_c=c['d_c'], M=c['M'], sigma=c['sigma'], smooth=c['smooth'],
                         mode_amp=c['mode_amp'], weight_spread=c['weight_spread'], level_amp=c['level_amp'],
                         n_feat=c['n_feat'], seed=c['target_seed'], device=device, aniso=c.get('aniso') or 1.0,
                         rot=c.get('rot', 0), hier=hier,
                         width_mult=str(c['width_mult']).split(',') if c.get('width_mult') else None,
                         n_disc=c.get('n_disc', 0), disc_w=c.get('disc_w', 0.0), disc_level=c.get('disc_level', 0.0),
                         disc_op=c.get('disc_op', ''), disc_rho=c.get('disc_rho', 0.0),
                         cond_in=c.get('cond_in', 'onehot'), cc=cc, n_mol=c.get('n_mol', 0), check_c=check,
                         skew=c.get('skew', 0.0))


def cell_classes(found, own, mol, k, creal):
    """Each training cell's class (pure; no RNG). found / own [n, M] bool (the row's prior found the basin; the cell is
    an own basin), mol / k [n] long (each row's molecule and discrete condition), creal [n, d_c]. Codes: 0 found, 5
    found_own (found, own basin), 4 miss_orph (missed, and an own basin or no evidence), else by the nearest evidence
    1 miss_sg (the same molecule's cell found under another condition), 2 miss_mol (another molecule's, same condition),
    3 miss_far (another molecule under another condition). Evidence for cell (i, m): a found, non-own cell (i', m),
    i' != i. Returns (codes [n, M] long, ev_dist [n, M]: real-column distance to the nearest same-condition evidence
    row, inf if none)."""
    n, M = found.shape
    ev = found & ~own                                                        # [n, M] cells that are evidence
    other = ~torch.eye(n, dtype=torch.bool, device=found.device)
    same_mol = (mol[:, None] == mol[None]) & other                          # [n, n]
    same_k = (k[:, None] == k[None]) & other
    has = lambda rel: (rel.float() @ ev.float()) > 0                        # [n, M]: some related row has evidence
    sg, mo, far = has(same_mol & ~same_k), has(~same_mol & same_k), has(other & ~same_mol & ~same_k)
    code = torch.full((n, M), 4, dtype=torch.long, device=found.device)
    code[far] = 3
    code[mo] = 2
    code[sg] = 1
    code[own] = 4
    code[found] = 0
    code[found & own] = 5
    dist = torch.cdist(creal.double(), creal.double()) if creal.shape[1] else torch.zeros(n, n, dtype=torch.float64,
                                                                                         device=found.device)
    dd = torch.where(same_k[:, :, None] & ev[None, :, :], dist[:, :, None], torch.full_like(dist[:, :, None], math.inf))
    return code, dd.min(1).values


def lme(v, dim=-1):
    return torch.logsumexp(v, dim) - math.log(v.shape[dim])


def group_lme(v, g, n):
    """[n] log-mean-exp of v over the rows of each group (g[i] = row i's group, 0 <= g < n); -inf for an empty group."""
    m = torch.full((n,), -float('inf'), dtype=v.dtype, device=v.device).scatter_reduce(0, g, v, 'amax')
    mf = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    s = torch.zeros(n, dtype=v.dtype, device=v.device).index_add_(0, g, torch.exp(v - mf[g]))
    k = torch.zeros(n, dtype=v.dtype, device=v.device).index_add_(0, g, torch.ones_like(v))
    return torch.where(k > 0, mf + torch.log(s) - torch.log(k.clamp_min(1)), torch.full_like(mf, -float('inf')))


def bridge_log_z(lf, lb, gb, iters=40):
    """[B] Meng-Wong optimal bridge-sampling estimate of log Z per group, from log w = log R - log q on q's draws
    (lf [B, nf]) and on the stored rows (lb [n_b], group gb), the stored rows standing in for draws of p = R / Z.
    The fixed-point iteration r <- mean_q[w / (s_b w + s_f r)] / mean_p[1 / (s_b w + s_f r)], s = each side's share
    of the group's rows, in log space from the midpoint of the two one-sided estimates. Exact (= log Z) whenever
    w is constant; for exact p draws it lies between the forward log-mean-exp and the reverse one. A group with no
    stored row gets the forward log-mean-exp."""
    B, nf = lf.shape
    nb = torch.zeros(B, dtype=lf.dtype, device=lf.device).index_add_(0, gb, torch.ones_like(lb))
    fwd = lme(lf, 1)
    rev = -group_lme(-lb, gb, B)
    has = nb > 0
    ls_b = torch.log(nb.clamp_min(1) / (nb + nf))
    ls_f = torch.log(nf / (nb + nf))
    rho = torch.where(has, 0.5 * (fwd + rev), fwd)
    for _ in range(iters):
        num = lme(lf - torch.logaddexp(ls_b[:, None] + lf, (ls_f + rho)[:, None]), 1)
        den = group_lme(-torch.logaddexp(ls_b[gb] + lb, (ls_f + rho)[gb]), gb, B)
        rho = torch.where(has, num - den, fwd)
    return rho


def schedule(lr, ramp, lr_from, hold_steps=None, decay_steps=0, lr_end=1.0):
    """{to, steps, kind} segments (controller.py's shapes) as multipliers on lr: a geometric ramp from lr_from, a hold,
    and optionally a cosine decay to lr_end."""
    seg = [{'to': lr_from, 'steps': 0, 'kind': 'hold'}, {'to': 1.0, 'steps': int(ramp), 'kind': 'geometric'}]
    if decay_steps:
        seg += [{'to': 1.0, 'steps': int(hold_steps), 'kind': 'hold'},
                {'to': lr_end, 'steps': int(decay_steps), 'kind': 'cosine'}]
    else:
        seg += [{'to': 1.0, 'steps': None, 'kind': 'hold'}]
    return seg


def sensor_slot(idx, se, curv):
    """ovf_sensor_every se > 1: is store slot idx one the held-out overfit sensor reads? Slot k x se, or under kick law
    'curv' (slots 2j, 2j + 1 a pair on one ray) k x se + (k mod 2), so the sensor reads trial and second rows alike."""
    k = torch.div(idx, se, rounding_mode='floor')
    return idx == k * se + ((k % 2) if curv else 0)


CURV_CAP = 3.0   # kick law 'curv': the second point's distance is at most CURV_CAP x the trial law's top radius


def curv_kick(t, x, lo, hi, gen, conds, chunk=65536):
    """Kick law 'curv', the two-point kick (owner 2026-12-13). Rows x [n, N] (float64) are taken in consecutive pairs
    that share a centre and a condition (rows 2j, 2j + 1 of each run of identical (centre, condition) rows; a run of
    odd length ends in a lone row). Both rows of a pair lie on one ray from the centre x0:
      first: the trial, x0 + r1 u, u a uniform direction, r1 = sigma x 10^U(log10 lo, log10 hi) (the 'loguni' law);
      second: x0 + r2 u, r2 = sqrt(2 eps / kappa), eps ~ chi2_N / 2 (the energy of an N-row local thermal draw), from the
        curvature along u with the slope at x0 taken out: kappa = 2 (E1 - E0 - b r1) / r1^2, E = -log R (kT units),
        b = grad E(x0) . u (the centre's force: the descent that produced it computed it, so no energy call here);
        r2 capped at CURV_CAP x sigma x hi; kappa <= 0 (E bends down along u): the second is the mirror x0 - r1 u (that
        pair's trial and second are then each other's held-out mirror, so the mirror overfit readout sees no gap there).
    A lone row gets the trial only. Each row is one energy call, as for any kicked row: the second's placement reads
    the first's energy, which scoring the first row pays. Rows off the chart are folded back (t.fold) after the step;
    near a bounded row's wall the folded ray bends, and the curvature read along it is then approximate."""
    n, N = x.shape
    dev = x.device
    x = x.double()
    ar = torch.arange(n, device=dev)
    same = torch.zeros(n, dtype=torch.bool, device=dev)
    if n > 1:
        same[1:] = (x[1:] == x[:-1]).all(1) & (conds[1:] == conds[:-1]).reshape(n - 1, -1).all(1)
    start = torch.cummax(torch.where(same, torch.zeros_like(ar), ar), 0).values   # each row's run start
    second = (ar - start) % 2 == 1
    part = torch.where(second, ar - 1, ar)                                        # the pair's first row
    u = torch.randn(n, N, dtype=torch.float64, generator=gen, device=dev)
    u = (u / u.norm(dim=1, keepdim=True).clamp_min(1e-12))[part]
    a, b = math.log10(lo), math.log10(hi)
    r1 = (t.sigma * 10.0 ** (a + (b - a) * torch.rand(n, dtype=torch.float64, generator=gen, device=dev)))[part]
    eps = 0.5 * (torch.randn(n, N, dtype=torch.float64, generator=gen, device=dev) ** 2).sum(1)
    x1 = t.fold(x + r1[:, None] * u)
    out = x1.clone()
    s = second.nonzero().flatten()
    for i in range(0, s.numel(), chunk):
        j = s[i:i + chunk]
        cj = conds[j]
        with torch.enable_grad():
            x0 = x[j].clone().requires_grad_(True)
            lr0 = t.log_r(x0, cj)
            g = torch.autograd.grad(lr0.sum(), x0)[0]                              # grad log R = -grad E
        with torch.no_grad():
            e0, e1 = -lr0.detach(), -t.log_r(x1[j], cj)
            slope = -(g * u[j]).sum(1)                                             # b = grad E . u
            kap = 2.0 * (e1 - e0 - slope * r1[j]) / r1[j] ** 2
            r2 = torch.sqrt(2.0 * eps[j] / kap.clamp_min(1e-300)).clamp(max=CURV_CAP * t.sigma * hi)
            pt = torch.where((kap > 0)[:, None], x[j] + r2[:, None] * u[j], x[j] - r1[j, None] * u[j])
            out[j] = t.fold(pt)
    return out


def _swapped(params, ema, fn):
    """fn() with the averaged weights ema in place of params (None: plain fn()), then the raw weights back."""
    if ema is None:
        return fn()
    raw = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, e in zip(params, ema):
            p.copy_(e)
    try:
        return fn()
    finally:
        with torch.no_grad():
            for p, r in zip(params, raw):
                p.copy_(r)


class Arm:
    def __init__(self, cfg):
        self.cfg = c = cfg
        self._refuse_inert(c)
        if float(c['min_bin_width']) > 0:   # this process only: the spline functions read the module global at call time
            import energies.prior_flow as _pf
            _pf._MIN_BIN = float(c['min_bin_width'])
        _PF._SPLINE = c['spline']   # this process only: the spline functions read it at call time
        self.dev = torch.device(c['device'])
        if self.dev.type == 'cuda':
            torch.cuda.set_per_process_memory_fraction(float(c['mem_frac']), self.dev.index or 0)
        torch.manual_seed(c['seed'])
        self.gen = torch.Generator(device=self.dev).manual_seed(c['seed'] + 1)
        self.t = make_target(c, self.dev)
        n_rep = max(int(c['n_mol']), 1)
        if self.t.k_cols and int(c['n_cond']) != n_rep * self.t.n_disc:
            raise ValueError(f"n_disc {c['n_disc']}: n_cond must equal it (each discrete condition once"
                             f"{', per molecule: n_mol x n_disc' if int(c['n_mol']) else ''}), got {c['n_cond']}")
        if int(c['holes_own']) > (len(self.t.own_units[0]) if self.t.own is not None else 0):
            raise ValueError(f"holes_own {c['holes_own']}: at most the {len(self.t.own_units[0])} own basins per "
                             f"condition")
        if int(c['n_mol']) and int(c['n_held']) % self.t.n_disc:
            raise ValueError(f"n_mol: n_held {c['n_held']} must be a multiple of n_disc {self.t.n_disc} (molecules x "
                             f"conditions)")
        if c['hier']:
            c['M'] = self.t.M   # the layout sets the component count
            if abs(float(c['sigma']) - self.t.sigma) > 1e-12:   # the layout's w_min is the target's sigma: the kicks
                # ('hess' scales by noise / sigma) and the dashboard's widths (noise / config sigma) must read the same
                raise ValueError(f"hier: sigma {c['sigma']} must equal the layout's w_min {self.t.sigma} (the target's "
                                 f"width scale); set sigma (and noise / tb_noise, absolute) with w_min")
        self.C = self.t.sample_conditions(c['n_cond'], seed=1000 + c['target_seed'], draw=c['cond_draw'])
        self.Ch = self.t.sample_conditions(c['n_held'], seed=2000 + c['target_seed'], draw=c['held_draw'])
        # the prior: per training row, the basins it finds (None: every basin the anchors draw); held-out rows read
        # the union over their nearest same-condition training rows' (_prior_mask; sets self.anch, self.anch_h,
        # self.near_h, self.tie_h)
        self.prior_keep, self.prior_keep_h = self._prior_mask()
        if c['tb_conds'] == 'anchored' and (self.anch is None or bool(self.anch.all())):
            raise ValueError("tb_conds anchored: every training row is anchored (inert)")
        self.X, self.cid, self.cov, self.X0, self.cid0, self.ancnt = self._anchors(self.C)
        self.Xho_mle, self.cidho_mle = self._heldout_mle_rows()
        self.Xho_tb = self.cidho_tb = None
        self.Xh, self.cidh, self.covh, _, _, self.ancnth = self._anchors(self.Ch)
        self.cls = self.cls_h = None
        if self.prior_keep is not None or self.t.own is not None:
            self._cells()
        kinds = self.t.kinds
        if c['conditioner'] not in ('made', 'transformer'):
            raise ValueError(f"conditioner {c['conditioner']!r}: made or transformer")
        transformer = ((int(c['tf_width']), int(c['tf_layers']), int(c['tf_heads']), c['tf_norm'])
                       if c['conditioner'] == 'transformer' else None)
        self.flow = ConditionalLatentFlow(
            dim=c['N'], wrap_mask=[k == 'c' for k in kinds], dead_rows=(), cond_dim=self.t.cond_dim,
            context_dim=c['context_dim'], context_hidden=c['context_hidden'], n_blocks=c['blocks'], n_bins=c['bins'],
            hidden=(c['hidden'],) * c['depth'], bound=5.0, seed=c['seed'], transformer=transformer,
            mlp_ratio=int(c['tf_mlp_ratio']),
            bounded_rows=[i for i, k in enumerate(kinds) if k == 'b'], level_hidden=c['level_hidden']).to(self.dev)
        # the crystal NF's spline settings (models/nf_policy.py, read the same way): a floor on the bin heights of the
        # uniform-base rows (1e-3 on the others) and knot derivatives tied to the neighbouring bin slopes
        blks = self.flow.flow.blocks
        if c['min_bin_height'] > 0:
            h0 = float(c['min_bin_height'])
            if not h0 < 1.0 / c['bins']:
                raise ValueError(f"min_bin_height {h0:g} must lie below 1/bins")
            for blk in blks:
                floor = torch.where(torch.ones_like(blk.is_wrap), torch.full_like(blk.bound, h0),
                                    torch.full_like(blk.bound, 1e-3))
                if 'min_height' in blk.__dict__:
                    delattr(blk, 'min_height')
                blk.register_buffer('min_height', floor, persistent=False)
        if c['tied'] > 0:
            for blk in blks:
                blk.tied = float(c['tied'])
        if transformer is not None and c['tf_fp32']:
            self.flow.set_bf16(False)
        if int(c['fourier_k']) > 0:
            if transformer is None:
                raise ValueError("fourier_k needs conditioner transformer (the MADE cannot grow its inputs)")
            for blk in blks:
                blk.add_fourier(int(c['fourier_k']))
                blk.made.grow_features(blk.feat_dim.tolist(), init='zero')
        if c['spline_init'] == 'quantile':
            if transformer is None:
                raise ValueError("spline_init quantile needs conditioner transformer (a per-row output bias)")
            self._quantile_start(float(c['min_bin_height']) or None)
        elif c['spline_init'] != 'even':
            raise ValueError(f"spline_init {c['spline_init']!r}: 'even' or 'quantile'")
        if transformer is not None:
            for blk in blks:
                blk.made.checkpoint_layers = bool(c['tf_ckpt'])
                if c['tf_dropout'] > 0:
                    p = float(c['tf_dropout'])
                    for layer in blk.made.layers:
                        layer.mlp.register_forward_hook(lambda m, i, o, p=p: F.dropout(o, p, m.training))
        self.flow.flow.set_condition_scaler(self.C.float())
        self.head_params = list(self.flow.flow.level.parameters())
        hp = {id(p) for p in self.head_params}
        self.flow_params = [p for p in self.flow.parameters() if id(p) not in hp]
        self.step, self.phase, self.t0 = 0, 'mle', time.time()
        self.records, self.first_bar = [], {}
        self.start = None
        if c['init_from']:
            self._load_start(c['init_from'])

    def _rows(self, C):
        """Each row's discrete condition k and molecule [n] (mixed: r % K and r // K; discrete only: one molecule;
        otherwise every row its own molecule) and real columns [n, d_c]."""
        t, n = self.t, C.shape[0]
        k = t.cond_index(C)
        ar = torch.arange(n, device=C.device)
        mol = ar // t.n_disc if t.n_mol else (torch.zeros_like(ar) if t.k_cols else ar)
        return k, mol, C[:, t.k_cols:]

    def _prior_mask(self):
        """(keep [n_cond, M], keep_h [n_held, M]) bool: the basins each training row's prior finds, and each held-out
        row's (the union over its nearest same-condition training rows, by distance on the real columns (ties within
        1e-9: a midpoint reads both neighbours), & present); sets self.anch [n_cond] (the anchored training rows),
        self.near_h [n_held] (the first nearest row), self.tie_h [n_held, n_cond] (the nearest rows) and self.anch_h
        [n_held] (some nearest row anchored). (None, None) with every prior knob at its default (every basin the anchors
        draw is kept). keep = anchored & not a hole & present (p mass >= prior_p_min) & not an own-basin hole
        (holes_own) & not a prior_sys_n basin. Holes: 'holes' row i misses the next holes_n basins of one random order
        (cyclic, holes_seed); 'sg' / 'mol' the same by the row's condition / molecule; 'sys' one basin per tercile of the
        mean mass, missed everywhere."""
        c, t = self.cfg, self.t
        C, Ch = self.C, self.Ch
        k, mol, cr = self._rows(C)
        kh, _, crh = self._rows(Ch)
        d = torch.cdist(crh.double(), cr.double()) if cr.shape[1] else torch.zeros(Ch.shape[0], C.shape[0],
                                                                                   dtype=torch.float64, device=self.dev)
        dk = torch.where(kh[:, None] == k[None], d, torch.full_like(d, math.inf))
        self.near_h = dk.argmin(1)
        self.tie_h = dk <= dk.min(1, keepdim=True).values + 1e-9
        self.anch = self.anch_h = self.sys_basins = None
        if not prior_restricted(c):
            return None, None
        mode, n, M = c['prior_holes'], C.shape[0], t.M
        if mode not in ('', 'holes', 'sys', 'sg', 'mol'):
            raise ValueError(f"prior_holes {mode!r}: '', 'holes', 'sys', 'sg' or 'mol'")
        if mode and n < 2:
            raise ValueError('prior_holes designs holes per condition row: needs a conditional target (n_cond >= 2)')
        if ((mode or int(c['holes_own']) or float(c['prior_p_min']) > 0 or int(c['prior_sys_n']))
                and c['anchor_mode'] != 'equal'):
            raise ValueError("prior_holes / holes_own / prior_p_min / prior_sys_n remove basins from a prior that finds "
                             "every basin: needs anchor_mode 'equal'")
        unit = mol if t.n_mol else torch.arange(n, device=self.dev)   # what prior_conds selects: rows, or molecules
        pc = c['prior_conds']
        if pc == 'all':
            anch = torch.ones(n, dtype=torch.bool, device=self.dev)
        elif pc == 'every':
            anch = unit % int(c['prior_every']) == 0
        elif pc == 'frac':
            nu = int(unit.max()) + 1
            pick = torch.randperm(nu, generator=torch.Generator().manual_seed(int(c['holes_seed']) + 717))
            pick = pick[:max(1, int(round(float(c['prior_frac']) * nu)))].to(self.dev)
            anch = torch.isin(unit, pick)
        elif pc == 'side':
            anch = cr[:, int(c['prior_axis'])] < 0
        else:
            raise ValueError(f"prior_conds {pc!r}: all, every, frac or side")
        if not bool(anch.any()):
            raise ValueError(f'prior_conds {pc!r} anchors no training row')
        keep = torch.ones(n, M, dtype=torch.bool)
        g = torch.Generator().manual_seed(int(c['holes_seed']) + 515)
        if mode in ('holes', 'sg', 'mol'):
            h = int(c['holes_n'])
            if not 0 < h < M:
                raise ValueError(f'holes_n {h}: between 1 and M - 1 = {M - 1}')
            perm = torch.randperm(M, generator=g)
            sel = {'holes': torch.arange(n), 'sg': k.cpu(), 'mol': mol.cpu()}[mode]
            for i in range(n):   # row i misses the next h basins of one random order (cyclic) from its row / k / molecule
                keep[i, perm[(int(sel[i]) * h + torch.arange(h)) % M]] = False
            if not bool(keep.any(0).all()):
                raise ValueError(f'prior_holes {mode}: {n} rows x holes_n {h} leaves a basin missed in every condition')
        elif mode == 'sys':   # one basin per tercile of the mean mass over the training conditions, missed everywhere
            pm = t.mode_mass(C).mean(0).cpu()
            order = pm.argsort(descending=True)
            if M < 3:
                raise ValueError('prior_holes sys misses one basin per mass tercile: needs M >= 3')
            for part in order.tensor_split(3):
                keep[:, part[torch.randint(part.numel(), (1,), generator=g)]] = False
        keep = keep.to(self.dev)
        if int(c['holes_own']):   # own basins of condition k missed by every row of k (generator holes_seed + 616)
            go = torch.Generator().manual_seed(int(c['holes_seed']) + 616)
            for kk, units in enumerate(t.own_units):
                gone = [units[i] for i in torch.randperm(len(units), generator=go)[:int(c['holes_own'])].tolist()]
                cells = torch.isin(t.meta, torch.tensor(gone, device=self.dev)) & t.own[kk]
                keep[(k == kk)[:, None] & cells[None]] = False
        ns = int(c['prior_sys_n'])
        if ns:   # prior_sys_n basins missed in every row: terciles of the mean mass in turn, a random order within each
            if not 0 < ns < M:
                raise ValueError(f'prior_sys_n {ns}: between 1 and M - 1 = {M - 1}')
            gs = torch.Generator().manual_seed(int(c['holes_seed']) + 818)
            parts = [q[torch.randperm(q.numel(), generator=gs)]
                     for q in t.mode_mass(C).mean(0).cpu().argsort(descending=True).tensor_split(3)]
            picks = [int(q[i]) for i in range(max(q.numel() for q in parts)) for q in parts if i < q.numel()][:ns]
            keep[:, torch.tensor(picks, device=keep.device)] = False
            self.sys_basins = picks
        present = lambda X: t.mode_mass(X) >= float(c['prior_p_min'])
        keep = keep & anch[:, None] & present(C)
        if not bool(keep[anch].any(1).all()):
            raise ValueError('prior_holes leaves a condition with no found basin')
        self.anch = anch
        self.anch_h = (self.tie_h & anch[None]).any(1)
        keep_h = (self.tie_h[:, :, None] & keep[None]).any(1)
        return keep, keep_h & present(Ch)

    def _anchors(self, C):
        """Stored rows of the conditions C: m_s exact draws each, each kicked `kicks` times. (x [n, N] float32,
        condition index [n], covered [n_cond, M]: the modes the draws came from, the pre-kick draws [n_cond m_s, N]
        float32 and their condition index, anchor count per (condition, mode) [n_cond, M]). prior_holes: draws from a
        basin the condition's prior misses (self.prior_keep) are dropped, so nothing downstream finds that basin."""
        c = self.cfg
        rep = C.repeat_interleave(c['m_s'], 0)
        if c['anchor_mode'] == 'p':
            x, m = self.t.sample(rep, gen=self.gen)
        elif c['anchor_mode'] in ('equal', 'subset'):
            if c['anchor_mode'] == 'equal' and c['m_s'] < c['M']:   # anchor slots go round the modes once each:
                # with fewer slots than modes, M - m_s basins would get no anchor (no minimum, no MLE or TB rows)
                raise ValueError(f"anchor_mode 'equal' needs m_s >= M: m_s {c['m_s']} < M {c['M']} leaves "
                                 f"{c['M'] - c['m_s']} basins without an anchor")
            k = c['M'] if c['anchor_mode'] == 'equal' else int(c['anchor_modes'])
            allowed = torch.rand(C.shape[0], c['M'], generator=self.gen, device=self.dev).argsort(1)[:, :k]
            slot = torch.arange(c['m_s'], device=self.dev) % k                  # each allowed mode in turn
            x, m = self.t.sample(rep, gen=self.gen, modes=allowed[:, slot].flatten())
        else:
            raise ValueError(f"anchor_mode {c['anchor_mode']!r}: p, equal or subset")
        idx = torch.arange(C.shape[0], device=self.dev).repeat_interleave(c['m_s'])
        if self.prior_keep is not None:   # a restricted prior: drop the draws from basins this row's prior misses
            keep = self.prior_keep if C is self.C else self.prior_keep_h
            kr = keep[idx, m]
            x, m, idx = x[kr], m[kr], idx[kr]
        cov = torch.zeros(C.shape[0], c['M'], dtype=torch.bool, device=self.dev)
        cov[idx, m] = True
        # a condition with no found basin would have no MLE or TB stored rows: refused on the anchored training rows
        # (unanchored rows have none by design); a held-out set only when it is entirely empty
        if self.prior_keep is None:
            empty = not bool(cov.any(1).all())
        elif C is self.C:
            empty = not bool(cov[self.anch].any(1).all())
        else:
            empty = not bool(cov.any())
        if empty:
            raise ValueError('a condition has no found basin (no anchor): its prior is empty')
        if C is self.C:
            self.found_any = cov.any(0)
        cnt = torch.zeros(C.shape[0], c['M'], dtype=torch.long, device=self.dev)
        cnt.index_put_((idx, m), torch.ones_like(idx), accumulate=True)
        x0, idx0 = x.float(), idx
        if c['mle_rows'] == 'draws':
            x = x.repeat_interleave(c['kicks'], 0)
            idx = idx.repeat_interleave(c['kicks'], 0)
            mrow = m.repeat_interleave(c['kicks'], 0)
        elif c['mle_rows'] == 'centres':   # mle_copies copies of each found mode's centre
            cond, mode, xc = self._centres(C, cov)
            x = xc.repeat_interleave(c['mle_copies'], 0)
            idx = cond.repeat_interleave(c['mle_copies'], 0)
            mrow = mode.repeat_interleave(c['mle_copies'], 0)
        else:
            raise ValueError(f"mle_rows {c['mle_rows']!r}: draws or centres")
        x = self.kick_rows(x, c['kick_law'], c['noise'], c['kick_lo'], c['kick_hi'], self.gen, modes=mrow,
                           conds=C[idx])
        return x.float(), idx, cov, x0, idx0, cnt

    def _centres(self, C, cov):
        """The centres the MLE 'centres' rows and TB's centres / centres_kicked store are built around: (condition index
        [k], basin [k], x [k, N] float64). anchor_src 'minima': one per found basin, its minimum (the mode centre).
        'band': the band anchors of C (_band) whose basin (resp argmax) the condition's prior found (cov)."""
        if self.cfg['anchor_src'] == 'minima':
            cond, mode = cov.nonzero(as_tuple=True)
            return cond, mode, self.t.mu(C)[cond, mode]
        key = 'train' if C is self.C else 'held'
        cache = self.__dict__.setdefault('_band_cache', {})
        if key not in cache:
            k, x, best, calls = self._band(C)
            mode = self.t.resp(x, C[k]).argmax(-1) if x.shape[0] else k.clone()
            ok = cov[k, mode]
            k, mode, x = k[ok], mode[ok], x[ok]
            hit = torch.zeros_like(cov)
            hit[k, mode] = True
            if not bool(hit.any(1)[cov.any(1)].all()):
                raise ValueError(f'anchor_src band ({key} conditions): a condition with a found basin has no band anchor '
                                 f'in any of them (raise band_starts / band_steps / band_kT)')
            cache[key] = (k, mode, x)
            self.band_stats = {**getattr(self, 'band_stats', {}), f'band_anchors_{key}': int(k.shape[0]),
                               f'band_calls_{key}': calls, f'band_missed_{key}': int((cov & ~hit).sum())}
            self._band_best = {**getattr(self, '_band_best', {}), key: best}
        return cache[key]

    @torch.no_grad()
    def _band(self, C):
        """Band anchors of the conditions C (the crystal's anchor type): band_starts starts per condition (band_from
        'uniform': uniform in the box, circular rows in [-1, 1); 'kicked': exact target draws kicked at log-uniform
        radii sigma x [band_kick_lo, band_kick_hi]), band_steps Rprop steps on -log R (float64; after each step circular rows wrapped,
        bounded rows clamped), every band_every-th state and the last recorded with its log R; per condition the
        records within band_kT of the best, thinned greedily (highest log R first, keep if no kept state lies within
        band_net x sigma, minimum image). Own generator (seed + 50,000): self.gen untouched. Returns (condition index
        [k], x [k, N] float64, best recorded log R per condition [n], energy calls = n x band_starts x (band_steps + 1))."""
        c, t = self.cfg, self.t
        S, T, ev = int(c['band_starts']), int(c['band_steps']), int(c['band_every'])
        g = torch.Generator(device=self.dev).manual_seed(50_000 + int(c['seed']))
        net, kT = float(c['band_net']) * float(t.sigma), float(c['band_kT'])
        circ = t.circ
        onto = lambda y: torch.where(circ, y - 2.0 * torch.floor((y + 1.0) / 2.0), y.clamp(-1.0, 1.0))
        ks, xs, bests = [], [], []
        per = max(1, 16384 // S)   # conditions per descent batch
        for i0 in range(0, C.shape[0], per):
            Cc = C[i0:i0 + per]
            n = Cc.shape[0]
            cr = Cc.repeat_interleave(S, 0)
            if c['band_from'] == 'kicked':   # exact target draws (basins by mass), each kicked at a log-uniform radius
                x, _ = t.sample(cr, gen=g)
                a, b = math.log10(float(c['band_kick_lo'])), math.log10(float(c['band_kick_hi']))
                u = torch.rand(n * S, dtype=torch.float64, generator=g, device=self.dev)
                x = t.kick_radius(x.double(), t.sigma * 10.0 ** (a + (b - a) * u), gen=g)
            else:
                x = (2.0 * torch.rand(n * S, t.N, dtype=torch.float64, generator=g, device=self.dev) - 1.0)
            x = onto(x).requires_grad_(True)
            opt = torch.optim.Rprop([x], step_sizes=(1e-9, 0.25))
            rx, rl = [], []
            for s in range(T + 1):
                with torch.enable_grad():
                    lr_ = t.log_r(x, cr)
                    if s < T:
                        opt.zero_grad(set_to_none=True)
                        (-lr_.sum()).backward()
                if s % ev == 0 or s == T:
                    rx.append(x.detach().clone())
                    rl.append(lr_.detach().clone())
                if s < T:
                    opt.step()
                    x.copy_(onto(x))
            R = len(rx)
            X = torch.stack(rx).view(R, n, S, t.N).permute(1, 0, 2, 3).reshape(n, R * S, t.N)
            L = torch.stack(rl).view(R, n, S).permute(1, 0, 2).reshape(n, R * S)
            for j in range(n):
                b = L[j].max()
                sel = L[j] >= b - kT
                xj, lj = X[j][sel], L[j][sel]
                xj = xj[lj.argsort(descending=True)]
                alive = torch.ones(xj.shape[0], dtype=torch.bool, device=self.dev)
                kept = []
                while bool(alive.any()):
                    i = int(alive.nonzero()[0])
                    kept.append(i)
                    d = xj - xj[i]
                    d = torch.where(circ, d - 2.0 * torch.round(d / 2.0), d)
                    alive &= d.norm(dim=-1) >= net
                xs.append(xj[kept])
                ks.append(torch.full((len(kept),), i0 + j, dtype=torch.long, device=self.dev))
                bests.append(b)
        return torch.cat(ks), torch.cat(xs), torch.stack(bests), C.shape[0] * S * (T + 1)

    def _cells(self):
        """The training cells' classes (cell_classes) and the held-out rows' (over their nearest same-condition
        training rows tie_h: a found class if one of them found the cell, else the smallest miss code among them; then a
        cell the held-out row's own prior missed (covh false) and that reads found becomes missed: miss_orph if an own
        basin, else miss_mol (a training row of another molecule under the same condition found it)), with each held-out
        cell's own distance to its nearest same-condition evidence row; self.cells (written to cells.json by run) and
        self.prior_summary (summary 'prior'). No RNG."""
        t, C, Ch = self.t, self.C, self.Ch
        k, mol, cr = self._rows(C)
        kh, _, crh = self._rows(Ch)
        own = t.own[k] if t.own is not None else torch.zeros_like(self.cov)
        self.cls, ev = cell_classes(self.cov, own, mol, k, cr)
        tie = self.tie_h[:, :, None]                                            # [n_held, n_cond, 1]
        fnd = (self.cls == 0) | (self.cls == 5)
        miss_min = torch.where(tie & ~fnd[None], self.cls[None], torch.full_like(self.cls[None], 99)).min(1).values
        fnd_code = torch.where(tie & fnd[None], self.cls[None], torch.full_like(self.cls[None], -1)).max(1).values
        cls_h = torch.where(fnd_code >= 0, fnd_code, miss_min)
        cls_h = torch.where(~self.covh & (cls_h == 5), torch.full_like(cls_h, 4), cls_h)
        self.cls_h = torch.where(~self.covh & (cls_h == 0), torch.full_like(cls_h, 2), cls_h)
        evm = self.cov & ~own
        dh = torch.cdist(crh.double(), cr.double()) if cr.shape[1] else torch.zeros(Ch.shape[0], C.shape[0],
                                                                                    dtype=torch.float64, device=self.dev)
        same = kh[:, None] == k[None]
        inf = torch.full_like(dh, math.inf)
        ev_h = torch.where(same[:, :, None] & evm[None], dh[:, :, None], inf[:, :, None]).min(1).values
        anch = self.anch if self.anch is not None else torch.ones(C.shape[0], dtype=torch.bool, device=self.dev)
        d_anch = torch.where(same & anch[None], dh, inf).min(1).values
        fin = lambda v: [[None if not math.isfinite(x) else round(x, 6) for x in r] for r in v.tolist()]
        self.cells = {'codes': {str(k_): v for k_, v in {0: 'found', **CELL_TAGS}.items()},
                      'classes': self.cls.tolist(), 'own': own.tolist(), 'anch': anch.tolist(), 'ev_dist': fin(ev),
                      'near_h': self.near_h.tolist(), 'classes_h': self.cls_h.tolist(), 'ev_dist_h': fin(ev_h),
                      'anch_dist_h': [None if not math.isfinite(x) else round(x, 6) for x in d_anch.tolist()]}
        self.prior_summary = {'cells': {tag: int((self.cls == code).sum()) for code, tag in {0: 'found', **CELL_TAGS}.items()},
                              'n_found_any': int(self.found_any.sum()), 'n_anch': int(anch.sum()),
                              'cc_sep_min': t.cc_sep_min, 'sys_basins': self.sys_basins}

    def _store_build(self, cond, mode, xc):
        """tb_rows centres_kicked: the store's initial rows from the found centres (cond, mode, xc). Copies per centre
        by tb_copies_by (curv: rounded up to even, whole pairs), kicked by tb_kick_law on the store's own generator
        (seed 30,000 + tb_seed), so every call gives the same rows (mle_watch reads them before MLE). Returns reps [k],
        Xc (each row's centre, float64) and X (the rows, float32)."""
        c = self.cfg
        g = torch.Generator(device=self.dev).manual_seed(30_000 + max(c['tb_seed'], 0))
        if c['tb_copies_by'] == 'mass':   # copies of each found centre in proportion to its basin's mass (what a
            # harmonic estimate from the minimum's energy and Hessian gives on the crystal; exact here), the same
            # total as 'equal', at least 1 per found basin
            pm = self.t.mode_mass(self.C)[cond, mode]
            tot = pm.new_zeros(self.C.shape[0]).index_add_(0, cond, pm)
            nfound = torch.bincount(cond, minlength=self.C.shape[0]).double()
            reps = (c['tb_copies'] * float(c['tb_copies_mult']) * nfound[cond] * pm / tot[cond]).round().clamp_min(
                1).long()
        elif c['tb_copies_by'] == 'equal':
            reps = torch.full_like(cond, max(1, int(round(c['tb_copies'] * float(c['tb_copies_mult'])))))
        else:
            raise ValueError(f"tb_copies_by {c['tb_copies_by']!r}: equal or mass")
        sk = str(c.get('tb_copies_skew', '')).strip()
        self._skew_keys = None
        if sk:   # planted mis-weighting: a fixed-seed share of the found basins at k x the copies
            fr, fa = (float(v) for v in sk.split(','))
            key = cond * SD_STRIDE + mode
            ub, inv = torch.unique(key, return_inverse=True)
            gs = torch.Generator(device=self.dev).manual_seed(32_000 + max(c['seed'], 0))
            pick = torch.rand(ub.numel(), generator=gs, device=self.dev, dtype=torch.float64) < fr
            reps = torch.where(pick[inv], (reps.double() * fa).round().clamp_min(1).long(), reps)
            self._skew_keys = ub[pick]
        if c['tb_kick_law'] == 'curv':   # whole pairs per minimum: copies rounded up to even (curv_kick, _store_refresh)
            reps = (reps + 1) // 2 * 2
        Xc = xc.repeat_interleave(reps, 0)
        rm = float(c['tb_reach_mult'])
        X = self.kick_rows(Xc, c['tb_kick_law'], c['tb_noise'] * rm, c['tb_kick_lo'] * rm, c['tb_kick_hi'] * rm,
                           g, modes=mode.repeat_interleave(reps, 0),
                           conds=self.C[cond.repeat_interleave(reps, 0)]).float()
        return {'reps': reps, 'Xc': Xc, 'X': X}

    def _mirror(self, x, centre):
        """Each row x reflected through its basin centre (wrapped offset on circular rows, folded back onto the chart):
        for a Gaussian basin the mirror has the same target density, so it is a held-out row matched to x."""
        d = x.double() - centre.double()
        d = torch.where(self.t.circ, d - 2.0 * torch.round(d / 2.0), d)
        return self.t.fold(centre.double() - d).float()

    def _heldout_mle_rows(self):
        """Held-out MLE rows for the overfit sensor: each training row mirrored through its basin's centre (same
        target density by symmetry; a row the flow never trains on)."""
        c = self.cfg
        if c['mle_rows'] == 'centres':
            cond, _, ctr = self._centres(self.C, self.cov)
            ctr = ctr.repeat_interleave(c['mle_copies'], 0)
            idx = cond.repeat_interleave(c['mle_copies'], 0)
        else:
            idx = self.cid
            m = self.t.resp(self.X.double(), self.C[idx]).argmax(-1)
            ctr = self.t.mu(self.C)[idx, m]
        return self._mirror(self.X, ctr), idx

    @torch.no_grad()
    def _forget_init(self):
        """forget_probes (readout only): fix each probe set's probes per judged anchor and their log q at TB start (the
        first reference snapshot; _forget_stats adds one per TB eval). Anchors: the centres_kicked store's unique
        (condition, minimum) rows, at most FORGET_ANCHORS (a fixed-seed subset), the same for every set. Probes per
        anchor (forget_sets): 'kick' the anchor itself and forget_probes - 1 kicks by the store's law ('curv': its
        'loguni' trial); 'exact' forget_probes exact draws from the anchor's basin (target.sample with its mode);
        'curv' forget_probes / 2 two-point pairs (curv_kick). 'kick' on the anchor-subset generator, the others each on
        a generator seeded by its name; never stored, so never trained on. Energy reads: 'curv' only (toy: not counted)."""
        c = self.cfg
        k, rm = int(c['forget_probes']), float(c['tb_reach_mult'])
        ctr, cid, mode = self._tb_centres, self.cidtb, self._tb_modes
        n = ctr.shape[0]
        _, inv = torch.unique(torch.cat([cid[:, None].double(), ctr.double()], 1), dim=0, return_inverse=True)
        first = torch.full((int(inv.max()) + 1,), n, dtype=torch.long, device=self.dev).scatter_reduce(
            0, inv, torch.arange(n, device=self.dev), reduce='amin')                # each anchor's first store row
        g = torch.Generator(device=self.dev).manual_seed(60_000 + max(c['tb_seed'], 0))
        if first.numel() > FORGET_ANCHORS:
            first = first[torch.randperm(first.numel(), generator=g, device=self.dev)[:FORGET_ANCHORS]]
        a = first.numel()
        x0, ca, ma = ctr[first].double(), cid[first], mode[first]
        lo, hi, sd = c['tb_kick_lo'] * rm, c['tb_kick_hi'] * rm, c['tb_noise'] * rm
        self._fg = {}
        for name in forget_sets(c):   # 'kick' draws from g after the anchor subset (the earlier single-set readout's
            #                         probes); the others from a seed fixed by the set's name, not its place in the list
            gs = g if name == 'kick' else torch.Generator(device=self.dev).manual_seed(
                61_000 + 97 * FORGET_SETS.index(name) + max(c['tb_seed'], 0))
            if name == 'kick':
                law = 'loguni' if c['tb_kick_law'] == 'curv' else c['tb_kick_law']
                kicked = self.kick_rows(x0.repeat_interleave(k - 1, 0), law, sd, lo, hi, gs,
                                        modes=ma.repeat_interleave(k - 1, 0), conds=self.C[ca.repeat_interleave(k - 1, 0)])
                x = torch.cat([x0[:, None], kicked.view(a, k - 1, -1)], 1).reshape(a * k, -1)
            elif name == 'exact':
                x, _ = self.t.sample(self.C[ca.repeat_interleave(k, 0)], gen=gs, modes=ma.repeat_interleave(k, 0))
            else:   # 'curv': consecutive rows sharing an anchor pair up on one ray each (curv_kick)
                x = self.kick_rows(x0.repeat_interleave(k, 0), 'curv', sd, lo, hi, gs,
                                   modes=ma.repeat_interleave(k, 0), conds=self.C[ca.repeat_interleave(k, 0)])
            x = x.float()
            lq = self._log_q(x, self.C[ca.repeat_interleave(k, 0)].float()).double().view(a, k)
            self._fg[name] = {'x': x, 'cid': ca, 'mode': ma, 'a': a, 'k': k, 'snaps': [(self.step, lq)]}

    @torch.no_grad()
    def _forget_stats(self):
        """forget_probes (readout only; nothing acts on it): has the flow dropped density at particular anchors, relative
        to the others of their condition? Each probe set (forget_sets) separately, keys forget_<set>_<stat>. Per anchor
        a: m_a = mean over its probes of log q(now) - log q(ref) (log R and log Z cancel in the change); ref = the
        latest snapshot at least forget_window steps old (TB start until one is; forget_window 0: TB start throughout).
        A recent reference, because from TB start the anchors' changes differ by about 6 nats (robust sd) as MLE's
        uneven over-sharpness relaxes, which buries a basin's ~2-nat loss (curv_dec13: 0 flags while the loguni arm
        lost 10 H3-24 basins in its last 1,000 steps). With the recent reference ('kick' probes, fwin_dec13) the flags
        did not follow the basins losing mass (rank correlation 0.01-0.15): those probes sit in the trained core; the
        'exact' and 'curv' sets test probes spread over the basin's mass. se_a = their standard deviation / sqrt(k);
        per condition, med = median m_a. rel_a = m_a - med; z_a = rel_a / max(se_a, the condition's median se, the
        condition's robust spread of rel, 1.4826 x median |rel|): an anchor is flagged only as an outlier against the
        other anchors of its condition, not for an ordinary difference (probes about one anchor move together, so se_a
        alone is far below the spread between anchors: a 2026-12-13 H5 smoke flagged 40% of anchors with se alone).
        n: anchors with z_a < -3; frac: their share; rel_p05 / rel_min: the 5% quantile / minimum of rel (nats);
        drift: the mean over conditions of med (the whole-store change, nats); anchors: anchors judged (all probes
        finite, in conditions with at least FORGET_MIN judged anchors; none: every value None); ref_age: steps since
        the reference; modes: [condition, basin (the target's own mode of the anchor, a toy-only label), flagged
        anchors, judged anchors] for each basin with a flag, most flags first, at most 64."""
        fgs = getattr(self, '_fg', None)
        if fgs is None or self.phase != 'tb':
            return {}
        out = {}
        for name, fg in fgs.items():
            out.update({f'forget_{name}_{k}': v for k, v in self._forget_one(fg).items()})
        return out

    def _forget_one(self, fg):
        """_forget_stats for one probe set: its stats, unprefixed."""
        a, k, w, snaps = fg['a'], fg['k'], int(self.cfg['forget_window']), fg['snaps']
        lq = self._log_q(fg['x'], self.C[fg['cid'].repeat_interleave(k, 0)].float()).double().view(a, k)
        r = 0
        if w > 0:   # the latest snapshot at least w steps old (snaps[0], TB start, until one is)
            for j, (sj, _) in enumerate(snaps):
                if sj <= self.step - w:
                    r = j
        ref_step, ref = snaps[r]
        if w > 0:   # older snapshots can never be the reference again; this eval's joins (replacing one at this step)
            del snaps[:r]
            if snaps[-1][0] == self.step and len(snaps) > 1:
                snaps.pop()
            if snaps[-1][0] != self.step:
                snaps.append((self.step, lq))
        d = lq - ref
        none = {'n': None, 'frac': None, 'rel_p05': None, 'rel_min': None, 'drift': None,
                'ref_age': self.step - ref_step, 'modes': []}
        ok = torch.isfinite(d).all(1)
        if int(ok.sum()) < 2:
            return {**none, 'anchors': int(ok.sum())}
        d, cid, mo = d[ok], fg['cid'][ok], fg['mode'][ok]
        cnt = torch.bincount(cid)
        keep = cnt[cid] >= FORGET_MIN   # conditions with too few anchors for a spread are not judged
        if not bool(keep.any()):
            return {**none, 'anchors': 0}
        d, cid, mo = d[keep], cid[keep], mo[keep]
        m, se = d.mean(1), d.std(1) / math.sqrt(k)
        rel, z, drift = torch.zeros_like(m), torch.zeros_like(m), []
        for cc in torch.unique(cid):
            s = cid == cc
            med = m[s].median()
            rel[s] = m[s] - med
            spread = 1.4826 * rel[s].abs().median()   # the anchors' own spread about the median (robust sd, MAD)
            z[s] = rel[s] / torch.maximum(torch.maximum(se[s], se[s].median()), spread).clamp_min(1e-12)
            drift.append(float(med))
        flag = z < -3.0
        key = cid.long() * (int(mo.max()) + 1) + mo.long()
        judged = torch.bincount(key)
        hit = torch.bincount(key[flag], minlength=judged.numel())
        nz = hit.nonzero().flatten()
        nz = nz[torch.argsort(hit[nz], descending=True, stable=True)][:64]
        modes = [[int(i) // (int(mo.max()) + 1), int(i) % (int(mo.max()) + 1), int(hit[i]), int(judged[i])]
                 for i in nz]
        return {'n': int(flag.sum()), 'frac': float(flag.double().mean()),
                'rel_p05': float(torch.quantile(rel.float(), 0.05)), 'rel_min': float(rel.min()),
                'drift': sum(drift) / len(drift), 'anchors': int(m.numel()),
                'ref_age': self.step - ref_step, 'modes': modes}

    def _anchor_subset(self, k, seed):
        """Indices of at most LINE_ANCHORS of k anchors (a fixed-seed subset, sorted; all when k is no more)."""
        if k <= LINE_ANCHORS:
            return torch.arange(k, device=self.dev)
        g = torch.Generator(device=self.dev).manual_seed(seed)
        return torch.randperm(k, generator=g, device=self.dev)[:LINE_ANCHORS].sort().values

    @staticmethod
    def _rel_median(v, cid):
        """v [a] minus the median of its condition's finite values (the midpoint median; non-finite stays NaN)."""
        out = torch.full_like(v, float('nan'))
        for cc in torch.unique(cid):
            sel = cid == cc
            fin = sel & torch.isfinite(v)
            if bool(fin.any()):
                out[sel] = v[sel] - torch.quantile(v[fin].double(), 0.5).to(v.dtype)
        return out

    def _anchor_scores(self, rel, cid, mode):
        """Toy-only scores of a per-anchor readout rel [a] (low = the model short there): rho, the Spearman rank
        correlation with the anchor basin's log(q/p) from this eval's mode masses (_modes), over anchors with a finite
        value in evaluated conditions, both centred on their condition's median (the readout cannot see a shift shared
        by a condition's found basins); drained_n, those anchors whose basin has q/p < DRAINED_QP; drained_pct, their
        median percentile of rel (0 = the lowest; 50 = no signal). None without mode masses."""
        mo = getattr(self, '_modes', None)
        if mo is None:
            return {'rho': None, 'drained_n': None, 'drained_pct': None}
        q, p = mo['q'].double(), mo['p'].double()
        ok = torch.isfinite(rel) & (cid < q.shape[0])
        if int(ok.sum()) < 3:
            return {'rho': None, 'drained_n': 0, 'drained_pct': None}
        r, cc, mm = rel[ok].double(), cid[ok].long(), mode[ok].long()
        qp = q[cc, mm].clamp_min(1e-5) / p[cc, mm].clamp_min(1e-12)

        def rk(v):
            return torch.argsort(torch.argsort(v)).double()
        ra, rb = rk(r), rk(self._rel_median(qp.log(), cc))
        ra, rb = ra - ra.mean(), rb - rb.mean()
        den = (ra.pow(2).sum() * rb.pow(2).sum()).sqrt()
        dr = qp < DRAINED_QP
        pct = 100.0 * rk(r) / max(r.numel() - 1, 1)
        return {'rho': float((ra * rb).sum() / den) if float(den) > 0 else None, 'drained_n': int(dr.sum()),
                'drained_pct': float(pct[dr].median()) if bool(dr.any()) else None}

    def _lp_write(self, line):
        f = getattr(self, 'lp_file', None)
        if f is not None:
            f.write(json.dumps(line) + '\n')

    @staticmethod
    def _round_list(v):
        return [None if not math.isfinite(x) else round(x, 3) for x in v.tolist()]

    def _anchor_mean(self, aid, v, a):
        """The mean of v over each anchor's entries (aid [m] in 0..a-1), NaN for an anchor with none finite."""
        ok = torch.isfinite(v)
        sm = torch.zeros(a, dtype=torch.float64, device=self.dev).index_add_(0, aid[ok], v[ok].double())
        n = torch.zeros(a, dtype=torch.float64, device=self.dev).index_add_(0, aid[ok],
                                                                             torch.ones_like(v[ok], dtype=torch.float64))
        return torch.where(n > 0, sm / n.clamp_min(1), torch.full_like(sm, float('nan')))

    @torch.no_grad()
    def _mlew_init(self):
        """mle_watch (readout only): the children the TB store will hold (_store_build: the same rows), grouped by
        anchor, at most LINE_ANCHORS anchors (fixed seed 63,000 + seed), with their exact log R (free here; on the
        crystal paid when the children are built). No training random stream is touched."""
        c = self.cfg
        cond, mode, xc = self._centres(self.C, self.cov)
        sb = self._store_build(cond, mode, xc)
        aid = torch.arange(cond.shape[0], device=self.dev).repeat_interleave(sb['reps'], 0)
        keep = self._anchor_subset(cond.shape[0], 63_000 + max(c['seed'], 0))
        m = torch.full((cond.shape[0],), -1, dtype=torch.long, device=self.dev)
        m[keep] = torch.arange(keep.numel(), device=self.dev)
        rows = m[aid] >= 0
        x, ra = sb['X'][rows], m[aid][rows]
        ca, ma = cond[keep], mode[keep]
        self._mw = {'x': x, 'aid': ra, 'cid': ca, 'mode': ma, 'a': keep.numel(), 'crow': ca[ra],
                    'lr': self.t.log_r(x.double(), self.C[ca[ra]]).double()}
        self._lp_write({'kind': 'anchors', 'readout': 'mlew', 'cid': ca.tolist(), 'mode': ma.tolist(),
                        'children': torch.bincount(ra, minlength=keep.numel()).tolist()})

    @torch.no_grad()
    def _mlew_stats(self):
        """mle_watch (readout only; nothing acts on it): at an MLE eval, each anchor's mean residual log q - log R over
        the future store children (unseen by MLE), minus its condition's median. Keys mlew_rho / mlew_drained_n /
        mlew_drained_pct (_anchor_scores, toy only), mlew_rel_p05 (nats), mlew_anchors; per-anchor values in
        lineprobe.jsonl."""
        mw = getattr(self, '_mw', None)
        if mw is None or self.phase != 'mle':
            return {}
        res = self._log_q(mw['x'], self.C[mw['crow']].float()).double() - mw['lr']
        rel = self._rel_median(self._anchor_mean(mw['aid'], res, mw['a']), mw['cid'])
        sc = self._anchor_scores(rel, mw['cid'], mw['mode'])
        fin = rel[torch.isfinite(rel)]
        self._lp_write({'phase': self.phase, 'step': self.step, 'readout': 'mlew', 'rel': self._round_list(rel)})
        return {'mlew_rho': sc['rho'], 'mlew_drained_n': sc['drained_n'], 'mlew_drained_pct': sc['drained_pct'],
                'mlew_rel_p05': float(torch.quantile(fin.float(), 0.05)) if fin.numel() else None,
                'mlew_anchors': int(fin.numel())}

    @torch.no_grad()
    def _lp_init(self):
        """lineprobe (readout only): the anchor table at TB start, the store's unique (condition, centre), at most
        LINE_ANCHORS (fixed seed 64,000 + tb_seed). Rows are matched to it at each eval: refresh keeps each slot's
        centre, and growth adds rows from existing centres."""
        c = self.cfg
        ctr, cid, mode = self._tb_centres, self.cidtb, self._tb_modes
        n = ctr.shape[0]
        _, inv = torch.unique(torch.cat([cid[:, None].double(), ctr.double()], 1), dim=0, return_inverse=True)
        first = torch.full((int(inv.max()) + 1,), n, dtype=torch.long, device=self.dev).scatter_reduce(
            0, inv, torch.arange(n, device=self.dev), reduce='amin')
        first = first[self._anchor_subset(first.numel(), 64_000 + max(c['tb_seed'], 0))]
        x0, C0 = ctr[first].double(), self.C[cid[first]]
        with torch.enable_grad():   # each anchor's stored energy and force, once (anchors do not move)
            xg = x0.clone().requires_grad_(True)
            lr0 = self.t.log_r(xg, C0)
            gr = torch.autograd.grad(lr0.sum(), xg)[0]
        self._lp = {'key': torch.cat([cid[first][:, None].double(), x0], 1), 'x0': x0,
                    'cid': cid[first], 'mode': mode[first], 'a': first.numel(),
                    'lr0': lr0.detach().double(), 'grad': gr.double()}
        self._lp_write({'kind': 'anchors', 'readout': 'lp', 'cid': cid[first].tolist(), 'mode': mode[first].tolist()})

    def _lp_map(self, cid, ctr):
        """Each row's index in the lineprobe anchor table (-1: not a judged anchor)."""
        A = self._lp['key']
        key = torch.cat([cid[:, None].double(), ctr.double()], 1)
        _, inv = torch.unique(torch.cat([A, key]), dim=0, return_inverse=True)
        tab = torch.full((int(inv.max()) + 1,), -1, dtype=torch.long, device=self.dev)
        tab[inv[:A.shape[0]]] = torch.arange(A.shape[0], device=self.dev)
        return tab[inv[A.shape[0]:]]

    @torch.no_grad()
    def _lp_stats(self):
        """lineprobe (readout only; nothing acts on it; DEFAULTS lineprobe). Per stored pair, from its anchor x0 along
        u = (x1 - x0) / r1 (minimum image on circular axes); curv adds the second point at signed distance s2, and a
        pair is skipped when x2 is off that ray (a wall fold or wrap bent it). A loguni child folded at a wall is read
        along the straight line to it. Energies E = -log R at x0, x1 (x2) and the anchor's slope b = -force . u are
        the stored values (exact here; the anchor's taken once at TB start, _lp_init). Fits: 'f' (force) E0 + b s + kappa s^2 / 2, kappa by
        least squares over the stored points; 'n' (no force) the exact quadratic through the 3 energies (loguni: the
        anchor taken as a minimum, wrong for band anchors by design). Probes at fractions lp_fractions(k) of the
        stored span [min(0, r1, s2), max(0, r1, s2)]. Residuals log q - log R (log Z cancels in each condition's median): probes against each fit ('f', 'n')
        and against the exact log R ('x', toy only), the stored rows ('rows') and the anchor itself ('a'); each
        anchor's mean, minus its condition's median. Keys lp_<kind>_rho / _drained_n / _drained_pct (_anchor_scores,
        toy only), lp_fit_err_f / lp_fit_err_n (median |fitted - exact log R| at the probes, nats), lp_pairs (pairs
        read), lp_valid (their share of the judged anchors' pairs); per-anchor values in lineprobe.jsonl."""
        lp = getattr(self, '_lp', None)
        if lp is None or self.phase != 'tb':
            return {}
        c, t = self.cfg, self.t
        k = int(c['lineprobe'])
        curv = c['tb_kick_law'] == 'curv'
        X, ctr, cid = self.Xtb, self._tb_centres, self.cidtb
        i1 = torch.arange(0, X.shape[0] - (1 if curv else 0), 2 if curv else 1, device=self.dev)
        aid = self._lp_map(cid[i1], ctr[i1])
        i1, aid = i1[aid >= 0], aid[aid >= 0]
        x0, x1 = ctr[i1].double(), X[i1].double()

        def wrap(d):
            return torch.where(t.circ, d - 2.0 * torch.round(d / 2.0), d)
        d1 = wrap(x1 - x0)
        r1 = d1.norm(dim=1)
        u = d1 / r1.clamp_min(1e-300)[:, None]

        valid = r1 > 0
        if curv:
            x2 = X[i1 + 1].double()
            d2 = wrap(x2 - x0)
            s2 = (d2 * u).sum(1)
            valid &= (d2 - s2[:, None] * u).norm(dim=1) <= 1e-3 * torch.maximum(r1, s2.abs())
            valid &= (s2.abs() > 0) & ((s2 - r1).abs() > 1e-9 * (1.0 + r1))
        P = int(valid.sum())
        out = {'lp_pairs': P, 'lp_valid': float(valid.double().mean()) if valid.numel() else None}
        if P < 3:
            return out
        x0, x1, u, r1, aid = x0[valid], x1[valid], u[valid], r1[valid], aid[valid]
        C_ = self.C[cid[i1][valid]]
        e0, b = -lp['lr0'][aid], -(lp['grad'][aid] * u).sum(1)
        lr1 = t.log_r(x1, C_).double()
        if curv:
            s2, x2 = s2[valid], x2[valid]
            lr2 = t.log_r(x2, C_).double()
            S, E = torch.stack([r1, s2], 1), torch.stack([-lr1, -lr2], 1)
            bn, kn = ray_fit_noforce(r1, -lr1, s2, -lr2, e0)
            zero = torch.zeros_like(r1)
            lo, hi = torch.minimum(zero, torch.minimum(r1, s2)), torch.maximum(zero, torch.maximum(r1, s2))
        else:
            S, E = r1[:, None], -lr1[:, None]
            bn, kn = ray_fit_noforce(r1, -lr1, None, None, e0)
            lo, hi = torch.zeros_like(r1), r1
        kf = ray_kappa_force(S, E, e0, b)
        fr = lp_fractions(k, self.dev)
        sp = lo[:, None] + fr[None] * (hi - lo)[:, None]                                    # [P, k]
        lp['last'] = {'lo': lo, 'hi': hi, 'r1': r1, 's2': s2 if curv else None,   # this eval's rays (tests)
                      'frac': (sp - lo[:, None]) / (hi - lo).clamp_min(1e-300)[:, None]}
        xp = t.fold(x0[:, None] + sp[..., None] * u[:, None]).reshape(P * k, -1)
        Cp = C_.repeat_interleave(k, 0)
        lqp = self._log_q(xp.float(), Cp.float()).double().view(P, k)
        lrp = t.log_r(xp, Cp).double().view(P, k)
        ef = e0[:, None] + b[:, None] * sp + 0.5 * kf[:, None] * sp * sp
        en = e0[:, None] + bn[:, None] * sp + 0.5 * kn[:, None] * sp * sp
        rows = self._log_q(x1.float(), C_.float()).double() - lr1
        if curv:
            rows = 0.5 * (rows + self._log_q(x2.float(), C_.float()).double() - lr2)
        a = lp['a']
        ida = torch.arange(a, device=self.dev)
        per = {'f': ((lqp + ef).mean(1), aid), 'n': ((lqp + en).mean(1), aid), 'x': ((lqp - lrp).mean(1), aid),
               'rows': (rows, aid),
               'a': (self._log_q(lp['x0'].float(), self.C[lp['cid']].float()).double() - lp['lr0'], ida)}
        line = {'phase': self.phase, 'step': self.step, 'readout': 'lp',
                'pairs': torch.bincount(aid, minlength=a).tolist()}
        for nm, (v, ix) in per.items():
            rel = self._rel_median(self._anchor_mean(ix, v, a), lp['cid'])
            sc = self._anchor_scores(rel, lp['cid'], lp['mode'])
            out.update({f'lp_{nm}_rho': sc['rho'], f'lp_{nm}_drained_n': sc['drained_n'],
                        f'lp_{nm}_drained_pct': sc['drained_pct']})
            line[nm] = self._round_list(rel)
        out['lp_fit_err_f'] = float((-ef - lrp).abs().median())
        out['lp_fit_err_n'] = float((-en - lrp).abs().median())
        self._lp_write(line)
        return out

    @staticmethod
    def _spear(a, b):
        """Spearman rank correlation over the pairs where both are finite (None below 4 pairs or with no spread)."""
        ok = torch.isfinite(a) & torch.isfinite(b)
        if int(ok.sum()) < 4:
            return None
        ra = torch.argsort(torch.argsort(a[ok])).double()
        rb = torch.argsort(torch.argsort(b[ok])).double()
        ra, rb = ra - ra.mean(), rb - rb.mean()
        den = (ra.pow(2).sum() * rb.pow(2).sum()).sqrt()
        return float((ra * rb).sum() / den) if float(den) > 0 else None

    @torch.no_grad()
    def _sd_stats(self):
        """store_diag (readout only; nothing acts on it; DEFAULTS store_diag). At a TB eval, per found basin b of the
        evaluated training conditions (basin = the stored centres' basin label: the toy's stand-in for deduplicating
        a crystal store's minima into basins), three sensors from what a crystal run has, and the toy's exact truth:
          mass (anchor mis-weighting / drain): d_mass = ln(q_share_b) - ln(harm_share_b). q_share_b: the share of the
            model's eval draws whose NEAREST stored centre (same condition, minimum image) is in b; harm_share_b: the
            basin's harmonic mass over its condition's found basins, from each centre's energy E0, force g = grad log R
            and Hessian H of E (a crystal store has them at its minima): ln m = -E0 + g' H^-1 g / 2 + (N/2) ln 2 pi
            - ln det H / 2 (centres with H not positive definite left out), median over the basin's centres.
            d_mass_ray: the same with one curvature per centre, kbar = exp(mean ln kappa) over its stored rows' rays
            (ray_kappa_force), ln m = -E0 + |g|^2 / (2 kbar) + (N/2) ln(2 pi / kbar): no Hessian, wrong on stretched
            basins (review 2026-12-16), logged for comparison. Truth: ln(q_b / p_b), q_b from the draws' exact
            responsibilities (per component); lqp_vor = ln(q_share_b / p_share_b), p_share_b from p's exact eval draws
            under the same nearest-centre rule (the truth for the split the sensor uses; nested components overlap).
            t_eq_p: the equipartition reading on p's exact draws (what a thermal model reads under this rule).
          width (children / kernel too narrow): t_eq = median over b's draws (nearest-centre rule) of E(x) - E_min,b,
            over the median of Gamma(N/2) (equipartition: 1 for a Boltzmann basin, whatever its shape; < 1 = q too
            narrow / cold). E_min,b = the lowest stored energy in b (its centres and rows). Truth: t_true = median
            |k|^2 / median chi2_N over draws of b by drawn exact label, k = offsets / per-row widths.
          overfit (local): ovf = median over b's stored rows of r(x) - r(twin), r = log q - log R, twin = the row's
            held-out independent kick (Xho2_tb; on the crystal a held-back pre-built child). Truth: ovf_true, the same
            against the row's mirror through its centre (Xho_tb; same target density by symmetry).
        Also a_rel: median over b's centres of r(centre), minus the condition's median over centres. Basins with fewer
        than SD_MIN draws read None for t_eq / t_true. Keys sd_*: rank correlations sensor vs truth over basins, and
        drained basins (p_b >= 1e-3, q_b < 0.1 p_b) and their median percentile under d_mass and a_rel (0 lowest).
        Per-basin values in store_diag.jsonl. Reads evaluate()'s draws of this eval (no new draws, no RNG)."""
        ev = getattr(self, '_evq', None)
        self._evq = None
        if not int(self.cfg['store_diag']) or self.phase != 'tb' or ev is None:
            return {}
        t, c = self.t, self.cfg
        N = int(c['N'])
        xq, lrq, lqq, n, S, xp = ev
        st_n = self.Xtb.shape[0]
        sub = torch.randperm(st_n, device=self.dev, generator=torch.Generator(device=self.dev).manual_seed(51_000))
        sub = sub[:SD_ROWS]
        X, cid = self.Xtb[sub], self.cidtb[sub]
        keep = cid < n
        X, cid = X[keep], cid[keep]
        ctr, mode = self._tb_centres[sub][keep].double(), self._tb_modes[sub][keep]
        ho, ho2 = self.Xho_tb[sub][keep], self.Xho2_tb[sub][keep]
        if X.shape[0] == 0:
            return {}
        Cn = self.C[:n]
        wrap = lambda d: torch.where(t.circ, d - 2.0 * torch.round(d / 2.0), d)
        # centres: the store's unique (condition, centre) among the rows read
        uk, ainv = torch.unique(torch.cat([cid[:, None].double(), ctr], 1), dim=0, return_inverse=True)
        A, acid, ax = uk.shape[0], uk[:, 0].long(), uk[:, 1:]
        amode = torch.zeros(A, dtype=torch.long, device=self.dev).scatter_(0, ainv, mode)
        with torch.enable_grad():   # energy, force and Hessian at each centre (a crystal store has them at its minima)
            xg = ax.clone().requires_grad_(True)
            lr0 = t.log_r(xg, Cn[acid])
            g = torch.autograd.grad(lr0.sum(), xg, create_graph=True)[0]
            H = torch.stack([torch.autograd.grad(g[:, i].sum(), xg, retain_graph=i < N - 1)[0] for i in range(N)], 1)
        g, lr0 = g.detach().double(), lr0.detach().double()
        H = -0.5 * (H + H.transpose(1, 2)).detach().double()                   # Hessian of E = -log R
        L_, info = torch.linalg.cholesky_ex(H)
        pd = info == 0
        Ls = torch.where(pd[:, None, None], L_, torch.eye(N, dtype=H.dtype, device=self.dev).expand_as(L_))
        quad = (g[:, :, None] * torch.cholesky_solve(g[:, :, None], Ls)).sum((1, 2))
        ldet = 2.0 * torch.diagonal(Ls, dim1=1, dim2=2).log().sum(1)
        harm = torch.where(pd, lr0 + 0.5 * quad + 0.5 * N * math.log(2.0 * math.pi) - 0.5 * ldet,
                           torch.full_like(lr0, math.nan))                     # ln of the harmonic mass, [A]
        lrs = t.log_r(X.double(), Cn[cid]).double()
        d = wrap(X.double() - ctr)
        s = d.norm(dim=1)
        u = d / s.clamp_min(1e-300)[:, None]
        b = -(g[ainv] * u).sum(1)                                              # dE/ds, E = -log R
        kap = ray_kappa_force(s[:, None], -lrs[:, None], -lr0[ainv], b)
        okr = torch.isfinite(kap) & (kap > 0) & (s > 0)
        lk_sum = torch.zeros(A, dtype=torch.float64, device=self.dev).index_add_(
            0, ainv[okr], kap[okr].log())
        lk_n = torch.zeros(A, dtype=torch.float64, device=self.dev).index_add_(
            0, ainv[okr], torch.ones_like(kap[okr]))
        kbar = torch.where(lk_n > 0, (lk_sum / lk_n.clamp_min(1)).exp(), torch.full_like(lk_sum, math.nan))
        harm_ray = lr0 + (g * g).sum(1) / (2.0 * kbar) + 0.5 * N * torch.log(2.0 * math.pi / kbar)   # one curvature
        # basins (condition, label) among the centres read
        akey = acid * SD_STRIDE + amode
        bk, binv = torch.unique(akey, return_inverse=True)
        B = bk.shape[0]
        bcid, bmode = bk // SD_STRIDE, bk % SD_STRIDE
        rkey = cid * SD_STRIDE + mode
        rb = torch.searchsorted(bk, rkey)                                      # each row's basin index

        def bmed(v, idx):
            """Median of v per basin index idx (NaN for a basin with no finite value)."""
            out = torch.full((B,), math.nan, dtype=torch.float64, device=self.dev)
            ok = torch.isfinite(v)
            for j in torch.unique(idx[ok]).tolist():
                out[j] = v[ok & (idx == j)].double().median()
            return out
        h_b, hr_b = bmed(harm, binv), bmed(harm_ray, binv)
        e_min = torch.full((B,), math.inf, dtype=torch.float64, device=self.dev)
        e_min = e_min.scatter_reduce(0, binv, -lr0, reduce='amin').scatter_reduce(0, rb, -lrs, reduce='amin')
        # harmonic share within each condition (basins with a finite estimate)
        def share(hv):
            out = torch.full((B,), math.nan, dtype=torch.float64, device=self.dev)
            for ci in torch.unique(bcid).tolist():
                sel = (bcid == ci) & torch.isfinite(hv)
                if bool(sel.any()):
                    out[sel] = torch.softmax(hv[sel], 0)
            return out
        hs, hs_ray = share(h_b), share(hr_b)

        def nearest(x):
            """Each draw's basin index by its nearest stored centre of the same condition (minimum image), chunked;
            -1 where its condition has no centre read."""
            xs = x.double().view(n, S, -1)
            nb = torch.full((n, S), -1, dtype=torch.long, device=self.dev)
            for ci in range(n):
                ai = (acid == ci).nonzero(as_tuple=True)[0]
                if ai.numel() == 0:
                    continue
                axc = ax[ai].float()
                k = max(1, (1 << 24) // (ai.numel() * N))
                for i in range(0, S, k):
                    dd = wrap(xs[ci, i:i + k, None, :].float() - axc[None])
                    dist = torch.nan_to_num(dd.norm(dim=2), nan=math.inf)
                    nb[ci, i:i + k] = binv[ai[dist.argmin(1)]]
            return nb.flatten()
        gmed = self._chi2_quantiles(N, (0.5,))[0] / 2.0                       # median of Gamma(N/2, 1)

        def counts_teq(nbf, lr_):
            """Draws per basin and the equipartition reading t_eq per basin from draws with log R lr_ [n S]."""
            cnt_ = torch.zeros(B, dtype=torch.float64, device=self.dev).index_add_(
                0, nbf[nbf >= 0], torch.ones(int((nbf >= 0).sum()), dtype=torch.float64, device=self.dev))
            de = (-lr_.flatten()).double() - e_min[nbf.clamp_min(0)]
            de = torch.where((nbf >= 0) & torch.isfinite(de), de, torch.full_like(de, math.nan))
            te = bmed(de, nbf.clamp_min(0)) / gmed
            return cnt_, torch.where(cnt_ >= SD_MIN, te, torch.full_like(te, math.nan))
        nbf = nearest(xq)
        cnt, t_eq = counts_teq(nbf, lrq)
        q_share = cnt / S
        d_mass = torch.log(q_share + 0.5 / S) - torch.log(hs)
        d_mass_ray = torch.log(q_share + 0.5 / S) - torch.log(hs_ray)
        # the same rule on p's exact draws (toy only): p_share, the mass truth for the nearest-centre split, and t_eq_p,
        # the equipartition reading of a perfectly thermal model (its calibration under this rule)
        lrp = t.log_r(xp.double(), Cn.repeat_interleave(S, 0)).view(n, S)
        cnt_p, t_eq_p = counts_teq(nearest(xp), lrp)
        p_share = cnt_p / S
        lqp_vor = torch.log(q_share + 0.5 / S) - torch.log(p_share + 0.5 / S)
        # truth: masses by exact responsibility, in-basin temperature by drawn exact label
        rep = Cn.repeat_interleave(S, 0)
        xd = xq.double()
        resp = t.resp(xd, rep)                                                  # [nS, M]
        mq_all = resp.view(n, S, -1).mean(1)                                    # [n, M]
        mp_all = t.mode_mass(Cn)
        q_b, p_b = mq_all[bcid, bmode], mp_all[bcid, bmode]
        bad = ~torch.isfinite(resp).all(-1, keepdim=True)
        lab = torch.multinomial(torch.where(bad, torch.ones_like(resp), resp), 1,
                                generator=torch.Generator(device=self.dev).manual_seed(52_000)).squeeze(-1)
        k2 = ((t.offsets(xd, rep, lab) / t.sig_of(lab, rep)) ** 2).sum(1)
        cond = torch.arange(n, device=self.dev).repeat_interleave(S)
        tb_idx = torch.searchsorted(bk, cond * SD_STRIDE + lab).clamp_max(B - 1)
        inb = bk[tb_idx] == cond * SD_STRIDE + lab
        n_true = torch.zeros(B, dtype=torch.float64, device=self.dev).index_add_(
            0, tb_idx[inb], torch.ones(int(inb.sum()), dtype=torch.float64, device=self.dev))
        cmed = self._chi2_quantiles(N, (0.5,))[0]
        t_true = bmed(torch.where(inb, k2, torch.full_like(k2, math.nan)), tb_idx) / cmed
        t_true = torch.where(n_true >= SD_MIN, t_true, torch.full_like(t_true, math.nan))
        # overfit: stored rows against held-out twins (sensor) and mirrors (truth); r = log q - log R
        cf = Cn[cid].float()
        r_x = self._log_q(X, cf).double() - lrs
        r_h2 = self._log_q(ho2, cf).double() - t.log_r(ho2.double(), Cn[cid]).double()
        r_h = self._log_q(ho, cf).double() - t.log_r(ho.double(), Cn[cid]).double()
        ovf = bmed(r_x - r_h2, rb)
        ovf_true = bmed(r_x - r_h, rb)
        # anchor residual relative to its condition's median over centres
        r_a = self._log_q(ax.float(), Cn[acid].float()).double() - lr0
        a_rel = bmed(self._rel_median(r_a, acid), binv)
        n_anch = torch.bincount(binv, minlength=B)
        n_rows = torch.bincount(rb, minlength=B)
        skew = (torch.isin(bk, self._skew_keys) if getattr(self, '_skew_keys', None) is not None
                else torch.zeros(B, dtype=torch.bool, device=self.dev))
        lqp = q_b.clamp_min(1e-6).log() - p_b.clamp_min(1e-12).log()
        judged = p_b >= self.THERMAL_P_MIN
        # toy check on the reference energy: the lowest stored energy above the basin centre's exact energy (0 when a
        # stored centre is the minimum, as a crystal's search minima are; band anchors sit above it)
        e_gap = e_min + t.log_r(t.mu(Cn)[bcid, bmode].double(), Cn[bcid]).double()
        drained = judged & (q_b < DRAINED_QP * p_b)

        def pct(v):
            ok = torch.isfinite(v) & judged
            if not bool((ok & drained).any()):
                return None
            r = torch.argsort(torch.argsort(v[ok])).double() * 100.0 / max(int(ok.sum()) - 1, 1)
            return float(r[drained[ok]].median())
        jm = lambda v: torch.where(judged, v, torch.full_like(v, math.nan))
        out = {'sd_basins': int(B), 'sd_judged': int(judged.sum()), 'sd_drained_n': int(drained.sum()),
               'sd_rho_mass': self._spear(jm(d_mass), lqp), 'sd_rho_a_mass': self._spear(jm(a_rel), lqp),
               'sd_rho_mass_vor': self._spear(jm(d_mass), lqp_vor), 'sd_rho_mass_ray': self._spear(jm(d_mass_ray), lqp),
               'sd_rho_harm': self._spear(jm(hs), p_share),
               'sd_rho_width': self._spear(jm(t_eq.log()), t_true.log()),
               'sd_rho_ovf': self._spear(jm(ovf), ovf_true),
               'sd_drained_pct_mass': pct(d_mass), 'sd_drained_pct_a': pct(a_rel),
               'sd_teq_med': float(t_eq[torch.isfinite(t_eq)].median()) if bool(torch.isfinite(t_eq).any()) else None,
               'sd_ttrue_med': (float(t_true[torch.isfinite(t_true)].median())
                                if bool(torch.isfinite(t_true).any()) else None),
               'sd_ovf_med': float(ovf[torch.isfinite(ovf)].median()) if bool(torch.isfinite(ovf).any()) else None,
               'sd_ovf_true_med': (float(ovf_true[torch.isfinite(ovf_true)].median())
                                   if bool(torch.isfinite(ovf_true).any()) else None),
               'sd_harm_ok': float(torch.isfinite(h_b).double().mean()),
               'sd_emin_gap_med': float(e_gap[torch.isfinite(e_gap)].median()) if bool(torch.isfinite(e_gap).any()) else None,
               'sd_unassigned': float((nbf < 0).double().mean())}
        fresh_d = torch.full((B,), math.nan, dtype=torch.float64, device=self.dev)
        if getattr(self, '_fs', None) is not None:   # fresh_sense's per-basin deficit (high = shortfall), matched by key
            fk, D_ = self._fs['keys'], self._fs_deficit()
            j_ = torch.searchsorted(fk, bk).clamp_max(fk.numel() - 1)
            fresh_d = torch.where(fk[j_] == bk, D_[j_], fresh_d)
            out.update(sd_rho_fresh=self._spear(jm(-fresh_d), lqp), sd_drained_pct_fresh=pct(-fresh_d))
        fresh_lam = torch.full((B,), math.nan, dtype=torch.float64, device=self.dev)
        if getattr(self, '_fs', None) is not None and int(self.cfg.get('fresh_probe_ray2', 0)):
            fresh_lam = torch.where(fk[j_] == bk, self._fs['lam'][j_], fresh_lam)
            out.update(sd_rho_lam_ttrue=self._spear(jm(fresh_lam), t_true), sd_rho_lam_lqp=self._spear(jm(fresh_lam), lqp),
                       sd_lam_med=(float(fresh_lam[torch.isfinite(fresh_lam)].median())
                                   if bool(torch.isfinite(fresh_lam).any()) else None))
        f = getattr(self, 'sd_file', None)
        if f is not None:
            rl = lambda v: [None if not math.isfinite(x) else float(f'{x:.4g}') for x in v.double().tolist()]
            f.write(json.dumps({'phase': self.phase, 'step': self.step, 'cid': bcid.tolist(), 'mode': bmode.tolist(),
                                'n_anch': n_anch.tolist(), 'n_rows': n_rows.tolist(), 'skew': skew.int().tolist(),
                                'p': rl(p_b), 'q': rl(q_b), 't_true': rl(t_true), 'ovf_true': rl(ovf_true),
                                'q_share': rl(q_share), 'harm_share': rl(hs), 'd_mass': rl(d_mass), 't_eq': rl(t_eq),
                                'p_share': rl(p_share), 'lqp_vor': rl(lqp_vor), 'harm_share_ray': rl(hs_ray),
                                'd_mass_ray': rl(d_mass_ray), 't_eq_p': rl(t_eq_p), 'harm_pd': rl(bmed(pd.double(), binv)),
                                'ovf': rl(ovf), 'a_rel': rl(a_rel), 'n_draw': cnt.long().tolist(),
                                'e_gap': rl(e_gap), 'fresh_d': rl(fresh_d), 'fresh_lam': rl(fresh_lam)}) + '\n')
        return out

    @torch.no_grad()
    def overfit_stats(self):
        """Overfit sensors: residual u = log q - log p on each row of a store minus u on the row's mirror through its
        basin centre (held out, same target density), median over rows (ovf_mle: MLE's rows; ovf_tb: TB's stored rows). 0 = the flow treats its rows like any other
        draw of their law; > 0 = it holds extra mass exactly on the rows it trained on (memorisation; nats). Each reads
        a fixed-seed subset of at most 4,096 rows of the store as it is now (self.Xtb holds only the live rows of a
        growing store, tb_store_cap)."""
        t, C, out = self.t, self.C, {}
        log_z = t.log_z(C)

        def res(x, cs):
            lp = t.log_r(x.double(), C[cs]) - log_z[cs]
            return self._log_q(x, C[cs].float()).double() - lp
        for key, xs, cs, xh in (('ovf_mle', self.X, self.cid, self.Xho_mle),
                                ('ovf_tb', getattr(self, 'Xtb', None), getattr(self, 'cidtb', None), self.Xho_tb),
                                ('ovf_tb_ho', getattr(self, 'Xtb', None), getattr(self, 'cidtb', None),
                                 getattr(self, 'Xho2_tb', None))):
            if xs is None or xh is None:
                continue
            se = int(self.cfg['ovf_sensor_every'])
            if key == 'ovf_tb_ho' and se > 1:   # the sensor slots: every se-th store slot (rows keep their slot when
                k_ = torch.arange(0, -(-xs.shape[0] // se), device=self.dev)   # replaced, so their twins stay valid)
                sub = k_ * se + ((k_ % 2) if self.cfg['tb_kick_law'] == 'curv' else 0)   # sensor_slot
                sub = sub[sub < xs.shape[0]][:4096]
            else:
                sub = torch.randperm(xs.shape[0], device=self.dev,   # a fixed random subset (the store is grouped
                                     generator=torch.Generator(device=self.dev).manual_seed(50_000))[:4096]   # by condition)
            d = res(xs[sub], cs[sub]) - res(xh[sub], cs[sub])   # row i and its own mirror
            fin = torch.isfinite(d)
            last = getattr(self, '_tb_last', None)
            if key == 'ovf_tb_ho' and last is not None and last.shape[0] == xs.shape[0]:
                # by idle time (TB steps since the row's last use; bins OVF_IDLE_EDGES), on the same rows: does a row
                # trained on and then left alone drift back to its twin's misfit? Rows never used are left out.
                # ovf_idle_n<j>: rows in bin j; ovf_idle_a<j>: their median (>= 16 rows)
                ls = last[sub]
                used = fin & (ls >= 0)
                b = torch.bucketize(int(self._tb_s) - ls, torch.tensor(OVF_IDLE_EDGES, device=self.dev), right=True)
                for j in range(len(OVF_IDLE_EDGES) + 1):
                    dj = d[used & (b == j)]
                    out[f'ovf_idle_n{j}'] = int(dj.numel())
                    if dj.numel() >= 16:
                        out[f'ovf_idle_a{j}'] = float(dj.median())
            d = d[fin]
            out[key] = float(d.median()) if d.numel() >= 16 else None
        return out

    def _force_loss(self, x, cidx, n, iw=False, beta=1.0):
        """The force (score) matching term on up to n rows x [m, N] of conditions cidx: grad_x log q (in the graph,
        create_graph, so training moves it) against the exact grad_x log R, per force_norm. Also returns the rows'
        mean |r| (basin widths) for the trace."""
        c, t = self.cfg, self.t
        k = min(int(n), x.shape[0])
        xs = x[:k].detach().float().clone().requires_grad_(True)
        cc = self.C[cidx[:k]]
        # the plain-math attention path: the fused (flash / memory-efficient) kernels have no second derivative
        # and no layer recomputation (a checkpointed layer would be recomputed in backward outside this context)
        from torch.nn.attention import sdpa_kernel, SDPBackend
        mades = [b.made for b in self.flow.flow.blocks if hasattr(getattr(b, 'made', None), 'checkpoint_layers')]
        was = [m.checkpoint_layers for m in mades]
        try:
            for m in mades:
                m.checkpoint_layers = False
            with sdpa_kernel(SDPBackend.MATH):
                lq = self.flow.log_prob(xs, cc.float())
                gq = torch.autograd.grad(lq.sum(), xs, create_graph=True)[0]
        finally:
            for m, w in zip(mades, was):
                m.checkpoint_layers = w
        xd = x[:k].detach().double().clone().requires_grad_(True)
        with torch.enable_grad():
            gp = torch.autograd.grad(t.log_r(xd, cc).sum(), xd)[0].float()
        if beta != 1.0:   # tb_beta0: the tempered target beta x log R
            gp = gp * beta
        ok = torch.isfinite(gq).all(1) & torch.isfinite(gp).all(1)
        if not bool(ok.any()):
            return gq.sum() * 0.0, float('nan')
        wts = None
        if iw:   # self-normalised importance weights R / q (detached, per condition pooled): the term then estimates
            # the Fisher divergence under p, E_p |grad log q - grad log p|^2, from q's draws, instead of under q (whose
            # weight sits in q's tails, where a hot q's forces are largest)
            with torch.no_grad():
                lw = (beta * t.log_r(x[:k][ok].double(), cc[ok]) - lq[ok].detach().double())
                wts = torch.softmax(lw, 0).float()
        sg, N = float(t.sigma), x.shape[1]
        r = (gq[ok] - gp[ok]) * sg
        r2 = (r ** 2).sum(1)
        if c['force_norm'] == 'none':
            e = r2 / N
        elif c['force_norm'] == 'rel':
            e = r2 / (((gp[ok] * sg) ** 2).sum(1) + N)
        elif c['force_norm'] == 'huber':
            a = (r2 / N).clamp_min(1e-12).sqrt()
            e = torch.where(a < 1.0, 0.5 * a ** 2, a - 0.5)
            self._force_sat = float((a.detach() >= 1.0).float().mean())   # rows past the knee: fixed-size pulls
        elif c['force_norm'] == 'metric':   # in each row's basin frame, axis k scaled by that basin's own width on k
            # (the error in thermal units per axis: stiff and soft directions count alike), then Huber per row
            xv = x[:k][ok].detach().double()
            m = t.resp(xv, cc[ok]).argmax(-1)
            d = (gq[ok] - gp[ok]).double()
            if getattr(t, 'rot', False):
                d = torch.einsum('nd,nde->ne', d, t.R_of(cc[ok], m))
            rb = (d * t.sig_of(m, cc[ok])).float()
            a = ((rb ** 2).sum(1) / N).clamp_min(1e-12).sqrt()
            e = torch.where(a < 1.0, 0.5 * a ** 2, a - 0.5)
            self._force_sat = float((a.detach() >= 1.0).float().mean())
        elif c['force_norm'] == 'anchor':   # times the nearest stored minimum's covariance factor: |L^T r|, then Huber
            L = self._nearest_factor(x[:k][ok].detach().double(), cidx[:k][ok])
            rb = torch.einsum('nd,nde->ne', (gq[ok] - gp[ok]).double(), L).float()
            a = ((rb ** 2).sum(1) / N).clamp_min(1e-12).sqrt()
            e = torch.where(a < 1.0, 0.5 * a ** 2, a - 0.5)
            self._force_sat = float((a.detach() >= 1.0).float().mean())
        else:
            raise ValueError(f"force_norm {c['force_norm']!r}: none, rel, huber, metric or anchor")
        el = (e * wts).sum() if wts is not None else e.mean()
        return el, float((r2.detach() / N).sqrt().mean())

    def _jump_pen(self, jl):
        """jump_w's penalty from a collect_knot_jumps list (one [B] per spline call: sum over dims of the mean squared
        knot jump): sigma^2 x the mean over rows of the summed calls, per data dim."""
        if not jl:
            return torch.zeros((), device=self.dev)
        return float(self.t.sigma) ** 2 * torch.stack(jl).sum(0).mean() / self.t.N

    @torch.no_grad()
    def smooth_stats(self, n=1024):
        """Readouts on every run: jump_rms = sqrt(_jump_pen) on n exact draws of p (0 = the flow's score is continuous
        at every knot; the scale of score_err, basin widths); flat_frac = the share of n draws of q whose path meets a
        spline with log f' < -5 (a near-flat stretch: steep inverse map, heavy pathwise gradients); minlf_p01 = the 1%
        quantile of that per-draw minimum log f'."""
        t, C = self.t, self.C
        ci = torch.randint(0, C.shape[0], (n,), device=self.dev, generator=torch.Generator(device=self.dev).manual_seed(7))
        x, _ = t.sample(C[ci], gen=torch.Generator(device=self.dev).manual_seed(8))
        with _PF.collect_knot_jumps() as jl:
            self.flow.log_prob(x.float(), C[ci].float())
        out = {'jump_rms': float(self._jump_pen(jl).sqrt())}
        # q's draws use the global RNG: fork it, so this readout leaves every later training draw unchanged
        with torch.random.fork_rng(devices=[self.dev] if self.dev.type == 'cuda' else []):
            xq = self._sample_q(C[ci].float())
        with _PF.collect_min_logdet() as ml:
            self.flow.log_prob(xq.float(), C[ci].float())
        if ml:
            m = torch.stack(ml).amin(0)
            m = m[torch.isfinite(m)]
            if m.numel():
                out['flat_frac'] = float((m < -5.0).float().mean())
                out['minlf_p01'] = float(torch.quantile(m.double(), 0.01))
        return out

    def _force_axis_stats(self, n=512):
        """Readout on every TB eval (force term or not): on n stored rows (fixed draw), the force residual
        (grad log q - grad log R) in each row's basin frame, axis k scaled by that basin's width on k (thermal units),
        RMS over the stiffest, middle and softest thirds of the axes (fres_stiff / fres_mid / fres_soft), and the same
        residual in sigma_min units pooled (fres_huber, what the huber norm sees). Rotated hier targets only."""
        t = self.t
        X = getattr(self, 'Xtb', None)
        if X is None or self.phase != 'tb' or not getattr(t, 'rot', False):
            return {}
        k = min(int(n), X.shape[0])
        idx = torch.randperm(X.shape[0], generator=torch.Generator(device='cpu').manual_seed(11))[:k].to(X.device)
        x, ci = X[idx].detach().float(), self.cidtb[idx]
        cc = self.C[ci]
        with torch.enable_grad():
            from torch.nn.attention import sdpa_kernel, SDPBackend
            xs = x.clone().requires_grad_(True)
            with sdpa_kernel(SDPBackend.MATH):
                gq = torch.autograd.grad(self.flow.log_prob(xs, cc.float()).sum(), xs)[0].double()
            xd = x.double().clone().requires_grad_(True)
            gp = torch.autograd.grad(t.log_r(xd, cc).sum(), xd)[0].double()
        ok = torch.isfinite(gq).all(1) & torch.isfinite(gp).all(1)
        if not bool(ok.any()):
            return {}
        d = (gq - gp)[ok]
        m = t.resp(x[ok].double(), cc[ok]).argmax(-1)
        db = torch.einsum('nd,nde->ne', d, t.R_of(cc[ok], m).double())
        rb = db * t.sig_of(m, cc[ok]).double()
        N = rb.shape[1]
        th = max(N // 3, 1)
        rms = lambda v: float(v.pow(2).mean().sqrt())
        return {'fres_stiff': rms(rb[:, :th]), 'fres_mid': rms(rb[:, th:N - th]), 'fres_soft': rms(rb[:, N - th:]),
                'fres_huber': rms(d * float(t.sigma))}

    def score_err(self, n=1024):
        """Score error on exact draws of p: mean over n draws of sqrt(|sigma (grad log q - grad log p)|^2 / N), in basin
        widths per row (0 = q's forces equal the target's where p's mass is); a readout on every run, force term or not."""
        t, C = self.t, self.C
        ci = torch.randint(0, C.shape[0], (n,), device=self.dev, generator=torch.Generator(device=self.dev).manual_seed(7))
        x, _ = t.sample(C[ci], gen=torch.Generator(device=self.dev).manual_seed(8))
        with torch.enable_grad():
            from torch.nn.attention import sdpa_kernel, SDPBackend
            xs = x.float().clone().requires_grad_(True)
            with sdpa_kernel(SDPBackend.MATH):
                gq = torch.autograd.grad(self.flow.log_prob(xs, C[ci].float()).sum(), xs)[0]
            xd = x.double().clone().requires_grad_(True)
            gp = torch.autograd.grad(t.log_r(xd, C[ci]).sum(), xd)[0].float()
        r2 = (((gq - gp) * float(t.sigma)) ** 2).sum(1) / x.shape[1]
        r2 = r2[torch.isfinite(r2)]
        return float(r2.sqrt().mean()) if r2.numel() else None

    def _pathwise_add(self, xf, cf, frac, n, beta=1.0):
        """The pathwise reverse-KL gradient (the crystal trainer's flow-policy term, gflownet_losses.py::pathwise_term,
        on-policy, at unit entropy) added into the flow's .grad at frac x the norm of the gradient already there.
        On the first n of q's fresh draws x (held fixed): the force f = grad_x(log q - log R) at the current weights, and
        x as a function of the weights at its base point (models/spline_flow.py::ConditionalLatentFlow.implicit_draw);
        the gradient of mean_i f_i . x_i is the reparameterised gradient of E_q[log q - log R] with the score term (zero
        in expectation) dropped. Rows with a non-finite force carry none. Returns readouts (realised share, force
        size, bad rows)."""
        k = min(int(n), xf.shape[0])
        gp, f, ok = self._pathwise_grads(xf[:k].detach().float(), self.C[cf[:k]], beta=beta)
        gm = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in self.flow_params if p.grad is not None))
        gpn = math.sqrt(sum(float(g.pow(2).sum()) for g in gp if g is not None))
        scale = frac * gm / gpn if gpn > 0 and math.isfinite(gpn) and gm > 0 else 0.0
        if scale > 0:
            with torch.no_grad():
                for p, g in zip(self.flow_params, gp):
                    if g is None:
                        continue
                    if p.grad is None:
                        p.grad = (scale * g).to(p.dtype)
                    else:
                        p.grad.add_(g.to(p.grad.dtype), alpha=scale)
        return {'pw_share': scale * gpn / gm if gm > 0 else 0.0, 'pw_force': float(f[ok].norm(dim=1).median())
                if ok.any() else float('nan'), 'pw_bad': 1.0 - float(ok.float().mean())}

    def _pathwise_grads(self, x, cc, beta=1.0):
        """The parameter gradient of mean_i f_i . x_i(theta) over rows x (fixed values, conditions cc), f = grad_x(log q
        - log R) at the current weights, x_i(theta) the implicit draw; plus f and the finite-row mask."""
        from torch.nn.attention import sdpa_kernel, SDPBackend
        mades = [b.made for b in self.flow.flow.blocks if hasattr(getattr(b, 'made', None), 'checkpoint_layers')]
        was = [m.checkpoint_layers for m in mades]
        try:
            for m in mades:
                m.checkpoint_layers = False
            with sdpa_kernel(SDPBackend.MATH), torch.enable_grad():
                xs = x.clone().requires_grad_(True)
                gq = torch.autograd.grad(self.flow.log_prob(xs, cc.float()).sum(), xs)[0]
                xd = x.double().clone().requires_grad_(True)
                gr = torch.autograd.grad(self.t.log_r(xd, cc).sum(), xd)[0].float()
                if beta != 1.0:   # tb_beta0: the tempered target beta x log R
                    gr = gr * beta
                f = (gq - gr).detach()
                ok = torch.isfinite(f).all(1)
                f = torch.where(ok[:, None], f, torch.zeros_like(f))
                xi = self.flow.implicit_draw(x, cc.float())
                term = (f * xi).sum() / max(int(ok.sum()), 1)
                gp = torch.autograd.grad(term, self.flow_params, allow_unused=True)
        finally:
            for m, w in zip(mades, was):
                m.checkpoint_layers = w
        return gp, f, ok

    # ---------------------------------------------------------------- replay store (knob replay)
    def _rb_init(self, cap):
        c, N = self.cfg, self.t.N
        self._rb_cap_seen = cap   # kept after TB drops the store (tests read the size it was built at)
        self._rb = {'x': torch.zeros(cap, N, device=self.dev), 'c': torch.zeros(cap, dtype=torch.long, device=self.dev),
                    'lr': torch.zeros(cap, device=self.dev), 'lq0': torch.zeros(cap, device=self.dev),
                    'lv0': torch.zeros(cap, device=self.dev),   # the admitting step's level (median u, its condition)
                    'birth': torch.zeros(cap, dtype=torch.long, device=self.dev),
                    'n': torch.zeros(cap, dtype=torch.long, device=self.dev), 'size': 0, 'ptr': 0, 'cap': cap,
                    'admitted': 0}
        self._eval_calls = 0
        self._rp_age_max = None   # replay_max_age: the interval's oldest drawn replay row (_rb_seen)

    def _rb_admit(self, x, cid, lr, lq0, step, lv0=None):
        """Store rows (ring buffer: the oldest go first once full). Non-finite log R or log q is not stored. lv0: each
        row's level at admission (the admitting step's median u = log R - log q over its condition's draws; default the
        median over the rows passed), for the replay memorisation sensor."""
        rb = self._rb
        if lv0 is None:
            u0 = (lr - lq0).float()
            lv0 = u0[torch.isfinite(u0)].median().expand(lr.shape[0]) if bool(torch.isfinite(u0).any()) else u0
        ok = torch.isfinite(lr) & torch.isfinite(lq0)
        x, cid, lr, lq0, lv0 = x[ok], cid[ok], lr[ok], lq0[ok], lv0[ok]
        k = x.shape[0]
        if k == 0:
            return
        if k > rb['cap']:
            x, cid, lr, lq0, lv0 = x[-rb['cap']:], cid[-rb['cap']:], lr[-rb['cap']:], lq0[-rb['cap']:], lv0[-rb['cap']:]
            k = rb['cap']
        pos = (rb['ptr'] + torch.arange(k, device=self.dev)) % rb['cap']
        rb['x'][pos], rb['c'][pos], rb['lr'][pos], rb['lq0'][pos] = x.float(), cid, lr.float(), lq0.float()
        rb['lv0'][pos] = lv0.float()
        rb['birth'][pos], rb['n'][pos] = int(step), 0
        rb['ptr'] = int((rb['ptr'] + k) % rb['cap'])
        rb['size'] = min(rb['cap'], rb['size'] + k)
        rb['admitted'] += k

    def _rb_mask(self, i, step):
        """The stored rows of condition i a replay draw may use, as a mask over the live store: all of them, or with
        replay_max_age A > 0 (and a step given) only those at most A TB steps old (step - birth <= A). A mask over
        the store (one compare more than the condition's own, on the same rows) rather than a FIFO window: the ring
        interleaves conditions and wraps, and the condition mask is built here anyway. The store itself (replay_cap,
        oldest out first) is unchanged: the ceiling filters draws only."""
        rb = self._rb
        m = rb['c'][:rb['size']] == int(i)
        A = int(self.cfg['replay_max_age'])
        if A > 0 and step is not None:
            m = m & ((int(step) - rb['birth'][:rb['size']]) <= A)
        return m

    def _rb_seen(self, idx, step):
        """replay_max_age: the running maximum age (TB steps) of the replay rows drawn this eval interval (on the
        device; read and reset at the eval as rp_age_max_seen)."""
        if int(self.cfg['replay_max_age']) > 0 and step is not None and idx.numel():
            a = (int(step) - self._rb['birth'][idx]).max()
            self._rp_age_max = a if self._rp_age_max is None else torch.maximum(self._rp_age_max, a)

    def _rb_draw_uniform(self, ci, n, step=None):
        rb = self._rb
        out = []
        for i in ci:
            rows = self._rb_mask(i, step).nonzero(as_tuple=True)[0]
            out.append(rows[torch.randint(0, rows.shape[0], (n,), device=self.dev, generator=self.gen)])
        idx = torch.cat(out)
        self._rb_seen(idx, step)
        return idx

    def _rb_n(self, ci, step=None):
        """Fewest stored rows a replay draw may use over the conditions ci (0 when the store is empty or replay is off);
        with replay_max_age and a step, only rows young enough (_rb_mask)."""
        rb = getattr(self, '_rb', None)
        if rb is None or rb['size'] == 0:
            return 0
        return min(int(self._rb_mask(i, step).sum()) for i in ci)

    def _rb_draw(self, ci, n, step):
        """n stored rows per condition in ci (replay_select, with replacement) and their loss weights (None = all 1).
        With replay_max_age only rows at most that many steps old are candidates (_rb_mask)."""
        c, rb = self.cfg, self._rb
        sel, kap = c['replay_select'], float(c['replay_kappa'])
        idx_all, w_all = [], []
        for i in ci:
            rows = self._rb_mask(i, step).nonzero(as_tuple=True)[0]
            if sel == 'uniform':
                pick = rows[torch.randint(0, rows.shape[0], (n,), device=self.dev, generator=self.gen)]
                idx_all.append(pick)
                w_all.append(torch.ones(n, device=self.dev))
                continue
            if sel == 'recent':
                age = (step - rb['birth'][rows]).float()
                p = torch.exp(-age / max(float(c['replay_tau']), 1e-9))
                pool = rows
            else:
                K = max(n, int(c['replay_pool']) * n)
                pool = rows[torch.randint(0, rows.shape[0], (K,), device=self.dev, generator=self.gen)]
                if sel in ('resid', 'resid_pos', 'resid_neg'):
                    with torch.no_grad():
                        u = rb['lr'][pool] - self.flow.log_prob(rb['x'][pool], self.C[rb['c'][pool]].float())
                    dl = u - u.median()
                    p = {'resid': dl.abs(), 'resid_pos': dl.clamp_min(0), 'resid_neg': (-dl).clamp_min(0)}[sel] ** kap
                elif sel == 'lowq':   # rows q now finds rare (low log q): the regions q is about to abandon
                    with torch.no_grad():
                        z = self.flow.log_prob(rb['x'][pool], self.C[rb['c'][pool]].float())
                    z = (z - z.mean()) / z.std().clamp_min(1e-9)
                    p = torch.exp(-kap * z)
                elif sel in ('lowR', 'highR'):
                    z = rb['lr'][pool]
                    z = (z - z.mean()) / z.std().clamp_min(1e-9)
                    p = torch.exp((-kap if sel == 'lowR' else kap) * z)
                else:
                    raise ValueError(f"replay_select {sel!r}: uniform, recent, resid, resid_pos, resid_neg, lowR, highR, lowq")
            p = torch.nan_to_num(p, nan=0.0)
            pos = p[p > 0]   # the floor from the positive weights' median: the one-sided rules zero about half the pool,
            med = pos.median() if pos.numel() else p.new_zeros(())   # whose plain median was 0 (a silent uniform draw)
            p = torch.maximum(p, 0.1 * med) if med > 0 else torch.ones_like(p)
            p = p / p.sum()
            j = torch.multinomial(p, n, replacement=True, generator=self.gen)
            idx_all.append(pool[j])
            w = (1.0 / (pool.shape[0] * p[j])) if int(c['replay_iw']) else torch.ones(n, device=self.dev)
            w = torch.minimum(w, 10.0 * w.median())   # one rarely drawn row cannot carry the batch (truncated IS)
            w_all.append(w / w.mean())
        idx = torch.cat(idx_all)
        self._rb_seen(idx, step)
        w = torch.cat(w_all)
        if int(c['replay_stale']):
            with torch.no_grad():
                lq_now = self.flow.log_prob(rb['x'][idx], self.C[rb['c'][idx]].float())
            ws = torch.exp((lq_now - rb['lq0'][idx]).clamp(-2.0, 2.0))
            w = w * ws / (w * ws).mean()
        uniform = sel == 'uniform' and not int(c['replay_stale'])
        return idx, (None if uniform or not (int(c['replay_iw']) or int(c['replay_stale'])) else w.float())

    def _rb_stats(self, step):
        rb = getattr(self, '_rb', None)
        if rb is None or rb['size'] == 0:
            return {}
        k = rb['size']
        return {'replay_size': k, 'replay_age': round(float((step - rb['birth'][:k]).float().mean()), 1),
                'replay_draws_per_row': round(float(rb['n'][:k].float().mean()), 3)}

    @staticmethod
    def _anneal(kind, s, n):
        if kind == 'const':
            return 1.0
        f = min(max(s / max(n - 1, 1), 0.0), 1.0)
        if kind == 'down':
            return 1.0 - f
        if kind == 'up':
            return f
        raise ValueError(f'force_anneal {kind!r}: const, down or up')

    @staticmethod
    def _refuse_families(c):
        """The condition-family knobs' refusals (_refuse_inert): a knob outside its set, one that would be ignored, and
        a restricted prior with a path that trains on exact draws or log Z of p (the oracle would fill its holes)."""
        bad = []
        g = lambda k: c.get(k, DEFAULTS[k])
        K, dc, hier = int(g('n_disc')), int(g('d_c')), bool(g('hier'))
        rot_ok = hier or int(g('rot'))
        if g('disc_op') not in ('', 'sperm', 'sperm_t'):
            bad.append(f"disc_op {g('disc_op')!r}: '', 'sperm' or 'sperm_t'")
        elif g('disc_op') and (K < 2 or not rot_ok):
            bad.append('disc_op maps conditions by torus isometries: needs n_disc >= 2 and a rotated target (rot 1 or '
                       'hier)')
        rho = float(g('disc_rho'))
        if not 0.0 <= rho <= 1.0:
            bad.append(f'disc_rho {rho}: a share of the metastable basins, in [0, 1]')
        elif rho > 0 and not (hier and K >= 2):
            bad.append('disc_rho (own basins per condition) needs hier and n_disc >= 2')
        if g('cond_in') not in ('onehot', 'op', 'both'):
            bad.append(f"cond_in {g('cond_in')!r}: onehot, op or both")
        elif g('cond_in') != 'onehot' and not g('disc_op'):
            bad.append("cond_in 'op' / 'both' feeds the operations: needs disc_op")
        if int(g('holes_own')) < 0 or (int(g('holes_own')) > 0 and not rho > 0):
            bad.append('holes_own misses own basins: needs disc_rho > 0 (and holes_own >= 0)')
        n_mol = int(g('n_mol'))
        if n_mol < 0 or (n_mol > 0 and not (hier and dc >= 1 and K >= 2)):
            bad.append('n_mol (molecules x conditions) needs hier, d_c >= 1 and n_disc >= 2')
        if hier and dc >= 1 and K >= 2 and n_mol < 1:
            bad.append('hier with d_c >= 1 and n_disc >= 2 is the mixed family: needs n_mol >= 1')
        cc_set = [k for k in CC_KEYS if g(k) != DEFAULTS[k]]
        if cc_set and not (hier and dc >= 1):
            bad.append(f'{cc_set} shape the cc fields: need hier and d_c >= 1')
        for prop in ('pos', 'w', 'width', 'level', 'pos_major'):
            if float(g(f'cc_{prop}_rough')) != 0.0 and float(g(f'cc_{prop}_amp')) == 0.0:
                bad.append(f'cc_{prop}_rough acts only with cc_{prop}_amp != 0')
        if int(g('cc_oct')) < 2:   # roughness weights and the frequency ratio act on octaves l >= 1 only
            inert = [k for k in CC_KEYS if k.endswith('_rough') and float(g(k)) != 0.0]
            inert += ['cc_lac'] if float(g('cc_lac')) != DEFAULTS['cc_lac'] else []
            if inert:
                bad.append(f'{inert} act on the higher octaves: need cc_oct >= 2')
        if float(g('cc_width_amp')) < 0:
            bad.append('cc_width_amp >= 0 (the width field only shrinks basins)')
        if int(g('cc_gates')) == 0 and any(g(k) != DEFAULTS[k] for k in ('cc_gate_thr', 'cc_gate_sharp', 'cc_gate_rough')):
            bad.append('cc_gate_thr / cc_gate_sharp / cc_gate_rough act only with cc_gates > 0')
        if int(g('cc_step_n')) == 0 and any(g(k) != DEFAULTS[k] for k in ('cc_step_sharp', 'cc_step_shift', 'cc_step_w')):
            bad.append('cc_step_sharp / cc_step_shift / cc_step_w act only with cc_step_n > 0')
        if int(g('cc_gates')) == 0 and int(g('cc_step_n')) == 0 and float(g('cc_off')) != DEFAULTS['cc_off']:
            bad.append('cc_off acts only with cc_gates or cc_step_n > 0')
        amps = [float(g(f'cc_{p}_amp')) for p in ('pos', 'w', 'width', 'level', 'pos_major')]
        if (all(a == 0.0 for a in amps) and int(g('cc_gates')) == 0
                and any(g(k) != DEFAULTS[k] for k in ('cc_freq', 'cc_oct', 'cc_lac', 'cc_feat'))):
            bad.append('cc_freq / cc_oct / cc_lac / cc_feat shape the fields: act only with a cc amplitude or cc_gates')
        if min(int(g('cc_gates')), int(g('cc_step_n')), int(g('cc_oct')) - 1, int(g('cc_feat')) - 1) < 0:
            bad.append('cc_gates / cc_step_n >= 0, cc_oct / cc_feat >= 1')
        if hier and dc >= 1:   # the cc path reads its own fields: the phi-feature target knobs do nothing there
            inert = [k for k in ('smooth', 'mode_amp', 'weight_spread', 'level_amp', 'n_feat') if g(k) != DEFAULTS[k]]
            if inert:
                bad.append(f'{inert} shape the phi-feature target, which the cc path (hier, d_c >= 1) does not read')
        for key in ('cond_draw', 'held_draw'):
            v = g(key)
            if v not in ('uniform', 'grid', 'sobol', 'mid') or (key == 'cond_draw' and v == 'mid'):
                bad.append(f"{key} {v!r}: uniform, grid, sobol{' or mid' if key == 'held_draw' else ''}")
            elif v in ('grid', 'mid') and dc != 1:
                bad.append(f'{key} {v} needs d_c 1')
            elif v == 'sobol' and dc < 1:
                bad.append(f'{key} sobol needs d_c >= 1')
        if g('held_draw') == 'mid':
            want = (n_mol - 1) * K if n_mol else int(g('n_cond')) - 1
            if g('cond_draw') != 'grid' or int(g('n_held')) != want:
                bad.append(f"held_draw mid (the training grid's midpoints) needs cond_draw grid and n_held {want}")
        ph, pc = g('prior_holes'), g('prior_conds')
        if ph in ('sg', 'mol') and n_mol < 2:
            bad.append(f"prior_holes {ph} designs holes across molecules x conditions: needs n_mol >= 2")
        if pc not in ('all', 'every', 'frac', 'side'):
            bad.append(f"prior_conds {pc!r}: all, every, frac or side")
        if int(g('prior_every')) != 1 and pc != 'every':
            bad.append('prior_every acts only with prior_conds every')
        if int(g('prior_every')) < 1:
            bad.append('prior_every >= 1')
        elif pc == 'every' and int(g('prior_every')) == 1:
            bad.append("prior_conds every with prior_every 1 anchors every row: that is prior_conds all")
        if float(g('prior_frac')) != 1.0 and pc != 'frac':
            bad.append('prior_frac acts only with prior_conds frac')
        if not 0.0 < float(g('prior_frac')) <= 1.0:
            bad.append('prior_frac in (0, 1]')
        elif pc == 'frac' and float(g('prior_frac')) == 1.0:
            bad.append("prior_conds frac with prior_frac 1 anchors every row: that is prior_conds all")
        if int(g('prior_sys_n')) < 0:
            bad.append('prior_sys_n >= 0')
        if int(g('prior_axis')) != 0 and pc != 'side':
            bad.append('prior_axis acts only with prior_conds side')
        if pc == 'side' and dc <= int(g('prior_axis')):
            bad.append(f"prior_conds side reads real column prior_axis {g('prior_axis')}: needs d_c > it")
        if not 0.0 <= float(g('prior_p_min')) < 1.0:
            bad.append('prior_p_min in [0, 1)')
        if g('tb_conds') not in ('all', 'anchored'):
            bad.append(f"tb_conds {g('tb_conds')!r}: all or anchored")
        elif g('tb_conds') == 'anchored' and pc == 'all':
            bad.append("tb_conds anchored with prior_conds all: every row is anchored (inert)")
        if prior_restricted(c):
            leak = [k for k, on in (('mle_fresh 1', int(g('mle_fresh'))), ("tb_live 'exact'", g('tb_live') == 'exact'),
                                    ("spline_init 'quantile'", g('spline_init') == 'quantile'),
                                    (f"center {g('center')!r}", g('center') in ('exact', 'exact_nolift'))) if on]
            if leak:
                bad.append(f'{leak} with a restricted prior ({[k for k in PRIOR_KEYS if g(k) != DEFAULTS[k]]}): '
                           f'trains on exact draws or log Z of p, so a basin the prior misses would be found by the '
                           f'oracle')
        if (prior_restricted(c) or rho > 0) and int(g('eval_conds')) < int(g('n_cond')):
            bad.append(f"eval_conds {g('eval_conds')} < n_cond {g('n_cond')} with a restricted prior or own basins: the "
                       f"cell-class readouts would drop rows")
        return bad

    @staticmethod
    def _refuse_inert(c):
        """Refuse a config whose knob would be silently ignored (the run would train like one without it, under its
        label): optimiser betas for an optimiser the TB phase does not build, clip-reference knobs with the adaptive
        clip off, and a stored-row kick law on the path that does not read it."""
        bad = []
        if not float(c['jump_w']) >= 0 or int(c['jump_n']) < 1:
            bad.append(f"jump_w {c['jump_w']} must be >= 0 and jump_n {c['jump_n']} >= 1")
        if c['spline'] not in ('rq', 'bspline'):
            bad.append(f"spline {c['spline']!r}: rq or bspline")
        elif c['spline'] == 'bspline':
            if float(c['tied']) != 0 or float(c['jump_w']) > 0 or c['spline_init'] != 'even' \
                    or float(c['min_bin_width']) > 0:
                bad.append('spline bspline: tied, jump_w, spline_init and min_bin_width act only on the rq spline '
                           '(set tied 0, jump_w 0, spline_init even, min_bin_width 0)')
        band_keys = ('band_starts', 'band_steps', 'band_every', 'band_kT', 'band_net', 'band_from', 'band_kick_lo',
                     'band_kick_hi')
        if c['anchor_src'] not in ('minima', 'band'):
            bad.append(f"anchor_src {c['anchor_src']!r}: minima or band")
        elif c['anchor_src'] == 'minima':
            if any(c[k] != DEFAULTS[k] for k in band_keys):
                bad.append('band_starts / band_steps / band_every / band_kT / band_net / band_from / band_kick_lo / '
                           'band_kick_hi act only with anchor_src band')
        else:
            if int(c['band_starts']) < 1 or int(c['band_steps']) < 1:
                bad.append(f"anchor_src band: band_starts {c['band_starts']} and band_steps {c['band_steps']} must be >= 1")
            if not 1 <= int(c['band_every']) <= int(c['band_steps']):
                bad.append(f"anchor_src band: band_every {c['band_every']} must lie in [1, band_steps]")
            if not float(c['band_kT']) >= 0 or not float(c['band_net']) > 0:
                bad.append(f"anchor_src band: band_kT {c['band_kT']} must be >= 0 and band_net {c['band_net']} > 0")
            if c['band_from'] not in ('uniform', 'kicked'):
                bad.append(f"band_from {c['band_from']!r}: uniform or kicked")
            elif c['band_from'] == 'uniform':
                if float(c['band_kick_lo']) != DEFAULTS['band_kick_lo'] or float(c['band_kick_hi']) != DEFAULTS['band_kick_hi']:
                    bad.append('band_kick_lo / band_kick_hi act only with band_from kicked')
            elif not 0 < float(c['band_kick_lo']) <= float(c['band_kick_hi']) < math.inf:
                bad.append(f"band_from kicked: need 0 < band_kick_lo ({c['band_kick_lo']}) <= band_kick_hi "
                           f"({c['band_kick_hi']}), finite")
            if c['mle_rows'] != 'centres' and c['tb_rows'] not in ('centres', 'centres_kicked'):
                bad.append("anchor_src band replaces basin centres: needs mle_rows centres or tb_rows centres / "
                           "centres_kicked (nothing else reads them)")
            if c['tb_rows'] == 'centres_kicked' and c['tb_copies_by'] == 'mass':
                bad.append("anchor_src band with tb_copies_by mass: several band anchors share a basin's mass "
                           "(use tb_copies_by equal)")
            # (a saved MLE start does not record the band knobs in START_KEYS: zoo.start_path hashes them whenever
            # anchor_src is not 'minima', so band runs never share a minima run's start)
        if int(c['ovf_sensor_every']) < 1:
            bad.append(f"ovf_sensor_every {c['ovf_sensor_every']}: 1 (every row) or more (every k-th store slot)")
        if int(c['ovf_sensor_every']) > 1 and not (float(c['tb_refresh_n']) > 0 or float(c['ovf_target']) > 0):
            bad.append('ovf_sensor_every picks the overfit sensor slots of the continuous refresh: needs tb_refresh_n '
                       '> 0 or ovf_target > 0')
        if (float(c['disc_w']), float(c['disc_level'])) != (0.0, 0.0) and int(c['n_disc']) < 1:
            bad.append('disc_w / disc_level shift discrete conditions: need n_disc >= 1 (1 = the one-condition '
                       'reduction, where the centred shifts are zero by design)')
        b0_ = float(c['tb_beta0'])
        if not 0.0 < b0_ <= 1.0:
            bad.append(f'tb_beta0 {b0_}: in (0, 1] (1 = off)')
        if int(c['tb_beta_steps']) < 1:
            bad.append(f"tb_beta_steps {c['tb_beta_steps']}: >= 1")
        if b0_ < 1.0 and c['center'] in ('exact', 'exact_nolift'):
            bad.append('tb_beta0 < 1 with an exact center: the exact level is the untempered log Z')
        if b0_ < 1.0 and int(c.get('grad_probe', 0)):
            bad.append('tb_beta0 < 1 with grad_probe: the probe rescores replay rows with the untempered log R')
        bad += Arm._refuse_families(c)
        if not c['prior_holes'] and int(c['holes_n']) != 6:
            bad.append('holes_seed / holes_n act only with prior_holes')
        if int(c['holes_seed']) != 0 and not (c['prior_holes'] or c['prior_conds'] == 'frac' or int(c['holes_own'])
                                              or int(c.get('prior_sys_n', 0))):
            bad.append('holes_seed / holes_n act only with prior_holes (holes_seed also with prior_conds frac, '
                       'holes_own or prior_sys_n)')
        if c['prior_holes'] == 'sys' and int(c['holes_n']) != 6:
            bad.append('holes_n acts only with prior_holes holes (sys misses one basin per mass tercile)')
        if c['head_target'] not in ('lme', 'mean', 'rlme', 'bridge', 'mix'):
            bad.append(f"head_target {c['head_target']!r}: lme, mean, rlme, bridge or mix")
        if c['head_target'] in ('rlme', 'bridge', 'mix') and not (
                c['loss'] == 'zc' or (c['loss'] == 'pooled' and c['center'] in ('head', 'head_stored'))):
            bad.append(f"head_target {c['head_target']!r} reads the stored rows and acts only through the head: needs "
                       f"loss zc, or loss pooled with center head / head_stored")
        if int(c['replay']) and (c['loss'] == 'vargrad' or (
                c['loss'] == 'pooled' and c['center'] in ('mean', 'mean_detached', 'fwd_mean'))):
            bad.append(f"replay with loss {c['loss']!r} / center {c['center']!r}: that level is computed inside the loss "
                       f"from the step's own forward rows, so replayed rows would set it (owner rule 2026-12-09: the "
                       f"level's forward part from fresh draws only); use a center in {OWN_CENTERS} or head")
        if c['head_target'] == 'mix' and not 0.0 < float(c['head_bwd_w']) < 1.0:
            bad.append('head_target mix needs 0 < head_bwd_w < 1 (0 or 1 is lme or rlme)')
        if float(c['head_bwd_w']) != 0.7 and c['head_target'] != 'mix':
            bad.append('head_bwd_w acts only with head_target mix')
        if (c['tb_b1'] is not None or c['tb_b2'] is not None) and not (c['tb_opt'] == 'adam' and c['switch'] == 'fresh'):
            bad.append(f"tb_b1 / tb_b2 act only with tb_opt adam and switch fresh (got {c['tb_opt']}, {c['switch']})")
        if ((float(c['soap_b1']), float(c['soap_b2'])) != (0.95, 0.95)
                and not (c['tb_opt'] == 'soap' and c['switch'] == 'fresh')):
            bad.append(f"soap_b1 / soap_b2 act only with tb_opt soap and switch fresh (got {c['tb_opt']}, {c['switch']})")
        if (float(c['tb_clip_decay']), int(c['tb_clip_warm'])) != (0.99, 50) and not float(c['tb_clip_rel']) > 0:
            bad.append('tb_clip_decay / tb_clip_warm act only with tb_clip_rel > 0')
        if c['tb_rows'] == 'anchors' and float(c['tb_noise']) > 0 and c['tb_kick_law'] != 'gauss':
            bad.append(f"tb_rows anchors kicks its stored rows 'gauss' at tb_noise; tb_kick_law {c['tb_kick_law']!r} "
                       f"acts only with tb_rows centres_kicked")
        if c['tb_kick_law'] not in ('gauss', 'hess', 'loguni', 'curv', 'hess_k', 'hess_est'):
            bad.append(f"tb_kick_law {c['tb_kick_law']!r}: gauss, hess, loguni, curv, hess_k or hess_est")
        laws = (c['kick_law'], c['tb_kick_law'])
        if 'hess_k' in laws and not 1 <= int(c['hess_rank']) < int(c['N']):
            bad.append(f"hess_k needs 1 <= hess_rank < N, got {c['hess_rank']}")
        if 'hess_k' not in laws and int(c['hess_rank']) != 0:
            bad.append('hess_rank acts only with kick law hess_k')
        if 'hess_est' in laws and int(c['hess_n']) < 2:
            bad.append(f"hess_est needs hess_n >= 2, got {c['hess_n']}")
        if 'hess_est' not in laws and (int(c['hess_n']), float(c['hess_ridge']), float(c['hess_cap']),
                                       float(c['hess_window'])) != (0, 1e-3, 0.2, 6.0):
            bad.append('hess_n / hess_ridge / hess_cap / hess_window act only with kick law hess_est')
        if c['force_norm'] == 'anchor' and (c['tb_kick_law'] not in ('hess', 'hess_k', 'hess_est')
                                            or c['tb_rows'] != 'centres_kicked'):
            bad.append("force_norm anchor reads tb_kick_law's basin factor at the nearest stored minimum: needs "
                       "tb_kick_law hess / hess_k / hess_est and tb_rows centres_kicked")
        if c['kick_law'] == 'curv':
            bad.append("kick_law 'curv' (the two-point kick) is a stored-row law: set it as tb_kick_law")
        if c['tb_kick_law'] == 'curv' and (c['tb_rows'] != 'centres_kicked' or c['tb_live'] == 'kicks'
                                           or int(c['tb_reuse_cap']) > 0):
            bad.append("tb_kick_law curv kicks the centres_kicked store in pairs: needs tb_rows centres_kicked, and no "
                       "rule that re-kicks rows one at a time (tb_live kicks, tb_reuse_cap)")
        fp = int(c.get('forget_probes', 0))
        if fp < 0 or fp == 1:
            bad.append(f'forget_probes {fp}: 0 (off) or >= 2 (the readout needs a spread over each anchor\'s probes)')
        if fp and c['tb_rows'] != 'centres_kicked':
            bad.append('forget_probes reads the centres_kicked store\'s anchors: needs tb_rows centres_kicked')
        try:
            fs = forget_sets(c)
        except ValueError as e:
            bad.append(str(e))
            fs = []
        if not fp:
            for kk in ('forget_sets', 'forget_window'):
                if c.get(kk, DEFAULTS[kk]) != DEFAULTS[kk]:
                    bad.append(f'{kk} {c[kk]!r} sets the forgetting readout, which is off (forget_probes 0)')
        if fp and 'curv' in fs and fp % 2:
            bad.append(f'forget_sets curv places probes in two-point pairs: needs an even forget_probes, not {fp}')
        if int(c.get('mle_watch', 0)) not in (0, 1):
            bad.append(f"mle_watch {c['mle_watch']}: 0 or 1")
        if int(c.get('mle_watch', 0)) and c['tb_rows'] != 'centres_kicked':
            bad.append('mle_watch reads the children the centres_kicked store will hold: needs tb_rows centres_kicked')
        if int(c.get('mle_watch', 0)) and c.get('init_from'):
            bad.append('mle_watch reads MLE evaluations, and a run loading an MLE start (init_from) runs no MLE')
        lpk = int(c.get('lineprobe', 0))
        if lpk < 0:
            bad.append(f'lineprobe {lpk}: 0 (off) or the number of probe points per stored pair')
        if lpk and (c['tb_rows'] != 'centres_kicked' or c['tb_kick_law'] not in ('curv', 'loguni')):
            bad.append('lineprobe reads rays from stored anchors: needs tb_rows centres_kicked and tb_kick_law curv '
                       'or loguni (a direction from each anchor through its child)')
        if lpk and int(c['tb_steps']) <= 0:
            bad.append('lineprobe reads the TB store: needs tb_steps > 0')
        sdk = int(c.get('store_diag', 0))
        if sdk not in (0, 1):
            bad.append(f'store_diag {sdk}: 0 or 1')
        if sdk and (c['tb_rows'] != 'centres_kicked' or int(c['tb_steps']) <= 0):
            bad.append('store_diag reads the centres_kicked store in TB: needs tb_rows centres_kicked and tb_steps > 0')
        if sdk and int(c.get('tb_reuse_cap', 0)) > 0:
            bad.append('store_diag reads each stored row against its held-out twin, which tb_reuse_cap leaves stale')
        fsk, fbo = int(c.get('fresh_sense', 0)), float(c.get('fresh_boost', 0.0))
        if fsk not in (0, 1):
            bad.append(f'fresh_sense {fsk}: 0 or 1')
        if fsk and not (float(c.get('tb_refresh_n', 0.0)) > 0 or float(c.get('ovf_target', 0.0)) > 0):
            bad.append('fresh_sense reads the new rows of the continuous refresh: needs tb_refresh_n > 0 or ovf_target > 0')
        if fbo != 0.0 and not fbo > 1.0:
            bad.append(f'fresh_boost {fbo}: 0 (off) or > 1 (the largest multiple of a basin\'s refresh share)')
        if fbo > 1.0 and not fsk:
            bad.append('fresh_boost steers by the fresh-row deficit: needs fresh_sense 1')
        if not 0.0 < float(c.get('fresh_rate', 0.2)) <= 1.0:
            bad.append(f"fresh_rate {c.get('fresh_rate')}: in (0, 1]")
        if float(c.get('fresh_gap', 1.0)) < 0.0:
            bad.append(f"fresh_gap {c.get('fresh_gap')}: >= 0 nats")
        if not fsk and (fbo, float(c.get('fresh_gap', 1.0)), float(c.get('fresh_rate', 0.2))) != (0.0, 1.0, 0.2):
            bad.append('fresh_boost / fresh_gap / fresh_rate act only with fresh_sense 1')
        fph = float(c.get('fresh_probe_hi', 0.0))
        if fph < 0.0 or (fph > 0.0 and not fsk):
            bad.append(f'fresh_probe_hi {fph}: 0 (off) or > 0 with fresh_sense 1')
        if fph > 0.0 and not fph > float(c['tb_kick_lo']):
            bad.append(f"fresh_probe_hi {fph}: must exceed tb_kick_lo {c['tb_kick_lo']}")
        fr2 = int(c.get('fresh_probe_ray2', 0))
        if fr2 not in (0, 1) or (fr2 and not fsk) or (fr2 and fph > 0.0):
            bad.append(f'fresh_probe_ray2 {fr2}: 0 or 1, with fresh_sense 1 and without fresh_probe_hi')
        if fr2 and not (float(c.get('fresh_ray_hi', 7.746)) > float(c['tb_kick_lo']) and float(c.get('fresh_ray_cap', 30.0)) > 0):
            bad.append('fresh_probe_ray2: fresh_ray_hi must exceed tb_kick_lo and fresh_ray_cap be > 0')
        if not fr2 and (float(c.get('fresh_ray_hi', 7.746)), float(c.get('fresh_ray_cap', 30.0))) != (7.746, 30.0):
            bad.append('fresh_ray_hi / fresh_ray_cap act only with fresh_probe_ray2 1')
        skw = str(c.get('tb_copies_skew', '')).strip()
        if skw:
            try:
                fr_, fa_ = (float(v) for v in skw.split(','))
                if not (0.0 < fr_ <= 1.0 and fa_ > 0.0):
                    raise ValueError
            except ValueError:
                bad.append(f'tb_copies_skew {skw!r}: "f,k" with 0 < f <= 1 (share of basins) and k > 0 (copy factor)')
            if c['tb_rows'] != 'centres_kicked' or c['tb_copies_by'] != 'equal':
                bad.append('tb_copies_skew reweights the centres_kicked store: needs tb_rows centres_kicked and '
                           'tb_copies_by equal')
        if int(c.get('forget_window', 0)) < 0:
            bad.append(f"forget_window {c['forget_window']}: >= 0 (steps back to the reference; 0 = TB start)")
        if int(c['replay']) and (int(c['replay_iw']) or int(c['replay_stale'])) and not (
                c['loss'] == 'pooled' and c['center'] in OWN_CENTERS and float(c['tail_drop']) <= 0):
            bad.append('replay weights (replay_iw / replay_stale) act only in the own-level pooled loss without tail_drop')
        if not int(c['replay']) and (c['replay_select'] != 'uniform' or int(c['replay_iw']) or int(c['replay_stale'])
                                      or int(c['replay_eval'])):
            bad.append('replay_* knobs act only with replay 1')
        r_age, r_floor = int(c.get('replay_max_age', 0)), float(c.get('rp_gap_floor', 0.0))
        if r_age < 0:
            bad.append('replay_max_age must be >= 0 (0 = off)')
        elif r_age > 0 and not int(c['replay']):
            bad.append('replay_max_age filters replay draws: needs replay 1')
        if int(c['replay_cap_auto']) and not (int(c['replay']) and r_age > 0):
            bad.append('replay_cap_auto sizes the replay store from replay_max_age: needs replay 1 and replay_max_age > 0')
        if float(c['rp_gap_floor_rel']) < 0 or (float(c['rp_gap_floor_rel']) > 0 and not r_floor < 0):
            bad.append('rp_gap_floor_rel scales the replay-gap floor: needs rp_gap_floor < 0 (its smallest size) and '
                       'rp_gap_floor_rel >= 0')
        if float(c['ovf_target_rel']) < 0 or (float(c['ovf_target_rel']) > 0 and not (
                float(c['ovf_target']) > 0 and int(c['replay']))):
            bad.append('ovf_target_rel scales the store-overfit target by the fresh misfit (measured on replay runs\' live '
                       'steps): needs ovf_target > 0 (its floor), replay 1 and ovf_target_rel >= 0')
        if r_floor > 0 or not math.isfinite(r_floor):
            bad.append('rp_gap_floor must be < 0 (a tolerated replay gap, nats; 0 = off)')
        elif r_floor < 0:   # the replay-gap tether (_tether_control)
            if not int(c['replay']):
                bad.append('rp_gap_floor moves the replay cadence: needs replay 1')
            elif int(c['replay_live_every']) < 2:
                bad.append('rp_gap_floor with replay_live_every < 2: k_eff would be pinned at 1')
            if not 0 < int(c['eval_every']) < int(c['tb_steps']):
                bad.append('rp_gap_floor moves k_eff at evaluations: needs 0 < eval_every < tb_steps (an eval cadence '
                           'in TB)')
        if int(c['replay_iw']) and c['replay_select'] == 'uniform':
            bad.append('replay_iw corrects a non-uniform replay_select; with uniform it does nothing')
        if c['tb_live'] == 'kicks' and c['tb_rows'] != 'centres_kicked':
            bad.append('tb_live kicks re-kicks the centres_kicked store: needs tb_rows centres_kicked')
        bad += [f'{k}: {RETIRED[k]}' for k in RETIRED if k in c]
        if int(c['tb_reuse_cap']) > 0 and (c['tb_rows'] != 'centres_kicked' or c['tb_live'] != 'off'):
            bad.append('tb_reuse_cap refreshes the fixed centres_kicked store: needs tb_rows centres_kicked, tb_live off')
        rf_n, rf_cap = float(c.get('tb_refresh_n', 0.0)), int(c.get('tb_store_cap', 0))
        o_tau, o_max = float(c.get('ovf_target', 0.0)), int(c.get('ovf_n_max', 0))
        if min(rf_n, rf_cap, o_tau, o_max) < 0:
            bad.append('tb_refresh_n / tb_store_cap / ovf_target / ovf_n_max must be >= 0')
        if rf_n > 0 or rf_cap > 0 or o_tau > 0 or o_max > 0:   # the continuous stored-row refresh (_store_refresh)
            if c['tb_rows'] != 'centres_kicked' or c['tb_live'] != 'off':
                bad.append('tb_refresh_n / tb_store_cap / ovf_target / ovf_n_max refresh the centres_kicked store: '
                           'needs tb_rows centres_kicked, tb_live off')
            if (rf_n > 0 or o_tau > 0) and int(c['tb_reuse_cap']) > 0:
                bad.append('tb_refresh_n / ovf_target with tb_reuse_cap: two refresh rules on one store; use one')
            if rf_cap > 0 and not (rf_n > 0 or o_tau > 0):
                bad.append('tb_store_cap acts only with tb_refresh_n > 0 or ovf_target > 0')
            if o_max > 0 and not o_tau > 0:
                bad.append('ovf_n_max bounds the controller: acts only with ovf_target > 0')
            if o_tau > 0 and not 0 < int(c['eval_every']) < int(c['tb_steps']):
                bad.append('ovf_target moves n at evaluations: needs 0 < eval_every < tb_steps (an eval cadence in TB)')
        if (float(c['tb_copies_mult']), float(c['tb_reach_mult'])) != (1.0, 1.0) and c['tb_rows'] != 'centres_kicked':
            bad.append('tb_copies_mult / tb_reach_mult act only with tb_rows centres_kicked')
        if (c['ema_extra'] or int(c['kl_raw'])) and int(c['tb_steps']) <= 0:
            bad.append('ema_extra / kl_raw are TB readouts: no TB steps')
        if float(c['min_bin_width']) > 0 and not float(c['min_bin_width']) < 1.0 / int(c['bins']):
            bad.append(f"min_bin_width {c['min_bin_width']} must lie below 1/bins")
        if (int(c.get('graph_draws', 0)) or int(c.get('graph_density', 0))) and float(c['tf_dropout']) > 0:
            raise ValueError('graph_draws / graph_density with tf_dropout: the captured pass would fix dropout on or off')
        if int(c.get('graph_density', 0)) and int(c['tf_ckpt']) and c['conditioner'] == 'transformer':
            raise ValueError('graph_density needs tf_ckpt 0 (layer recomputation inside a captured backward is untested)')
        if int(c.get('grad_probe', 0)):   # the replay-worth gradient probe (_grad_probe)
            if not int(c['replay']):
                bad.append('grad_probe compares replay rows\' gradient with fresh draws\': needs replay 1')
            if int(c.get('graph_density', 0)):
                bad.append('grad_probe with graph_density: a second backward through the graphed density is untested')
            if not (c['loss'] == 'pooled' and c['center'] in OWN_CENTERS
                    and c['center'] not in ('exact', 'exact_nolift')):
                bad.append('grad_probe reads each condition\'s cached live level: needs loss pooled with a center in '
                           f'{tuple(k for k in OWN_CENTERS if k not in ("exact", "exact_nolift"))}')
            if float(c['knee_mad']) > 0:
                bad.append('grad_probe uses the fixed knees beta_fwd / beta: needs knee_mad 0')
            if float(c['tf_dropout']) > 0:
                bad.append('grad_probe with tf_dropout: its passes would draw dropout masks from the training stream')
            if int(c['fwd_per_cond']) < 3:
                bad.append('grad_probe splits each condition\'s fresh draws in thirds: needs fwd_per_cond >= 3')
        if int(c.get('dir_probe', 0)):   # the direction readout (_dir_update)
            if not int(c['replay']):
                bad.append('dir_probe compares replay steps\' gradients with live steps\': needs replay 1')
            elif int(c['replay_live_every']) < 2:
                bad.append('dir_probe with replay_live_every < 2: no replay steps to compare')
            if not float(c['dir_window']) > 0:
                bad.append('dir_window must be > 0')
        elif float(c.get('dir_window', 512)) != 512:
            bad.append('dir_window acts only with dir_probe 1')
        w_fr, w_be, w_po = float(c.get('wide_frac', 0.0)), float(c.get('wide_beta', 0.5)), int(c.get('wide_pool', 8))
        if not 0.0 <= w_fr <= 1.0:
            raise ValueError(f'wide_frac {w_fr}: must lie in [0, 1]')
        if not 0.0 < w_be <= 1.0:
            raise ValueError(f'wide_beta {w_be}: must lie in (0, 1]')
        if w_po < 2:
            raise ValueError(f'wide_pool {w_po}: must be >= 2')
        if w_fr > 0 and round(w_fr * int(c['fwd_per_cond'])) < 1:
            bad.append(f"wide_frac {w_fr} x fwd_per_cond {c['fwd_per_cond']} rounds to no replaced draw")
        if w_fr > 0 and int(c['tb_steps']) <= 0:
            bad.append('wide_frac acts on TB fresh draws: no TB steps')
        if int(c['wide_level_excl']) not in (0, 1):
            bad.append(f"wide_level_excl {c['wide_level_excl']}: 0 or 1")
        elif int(c['wide_level_excl']) and (w_fr <= 0 or c['center'] != 'mest'):
            bad.append('wide_level_excl acts only with wide_frac > 0 and center mest')
        if int(c['anchor_sensor']) not in (0, 1):
            bad.append(f"anchor_sensor {c['anchor_sensor']}: 0 or 1")
        if not (math.isfinite(float(c['anchor_r_mult'])) and float(c['anchor_r_mult']) > 0):
            bad.append(f"anchor_r_mult {c['anchor_r_mult']}: must be finite and > 0")
        elif float(c['anchor_r_mult']) != 1.0 and not int(c['anchor_sensor']):
            bad.append('anchor_r_mult acts only with anchor_sensor 1')
        if bad:
            raise ValueError('knobs that would do nothing: ' + '; '.join(bad))

    def kick_rows(self, x, law, noise, lo, hi, gen, modes=None, conds=None):
        """Rows x [n, N] (float64) kicked by `law`: 'gauss' N(0, noise^2) per row (none at noise 0); 'loguni' a uniform
        direction at radius sigma x 10^U(log10 lo, log10 hi); 'curv' the two-point kick (curv_kick: rows in pairs on one
        ray, the second placed from the curvature the first reads). conds [n]: each row's condition ('hess' reads the
        basin's frame and widths there, required when they depend on the condition; 'curv' reads the energy there)."""
        if law == 'gauss':
            return self.t.kick(x, noise, gen=gen) if noise > 0 else x
        if law == 'hess':   # Gaussian kicks shaped by each basin's own widths (the crystal's Hessian at the minimum):
            # per basin axis d, N(0, (noise / sigma x sig_md)^2), so noise = sigma is a thermal draw about the minimum.
            # A rotated basin (target rot): the kick is drawn in the basin's own frame and turned onto the chart's rows
            # by its rotation R_m, as the target's exact sampler does (target.sample); unrotated: no turn
            if modes is None:
                raise ValueError("kick law 'hess' needs each row's basin")
            sc = (noise / self.t.sigma) * self.t.sig_of(modes, conds).to(x.dtype)
            z = sc * torch.randn(x.shape, dtype=x.dtype, generator=gen, device=x.device)
            if getattr(self.t, 'rot', False):
                z = torch.einsum('nde,ne->nd', self.t.R_of(conds, modes).to(x.dtype), z)
            return self.t.fold(x + z)
        if law in ('hess_k', 'hess_est'):   # approximate-Hessian Gaussian kicks (DEFAULTS hess_rank / hess_n)
            if modes is None or conds is None:
                raise ValueError(f"kick law {law!r} needs each row's basin and condition")
            L = Arm._basin_factor(self, law, modes, conds).to(x.dtype)
            z = torch.randn(x.shape, dtype=x.dtype, generator=gen, device=x.device)
            return self.t.fold(x + (noise / self.t.sigma) * torch.einsum('nde,ne->nd', L, z))
        if law == 'loguni':
            a, b = math.log10(lo), math.log10(hi)
            u = torch.rand(x.shape[0], dtype=torch.float64, generator=gen, device=self.dev)
            return self.t.kick_radius(x, self.t.sigma * 10.0 ** (a + (b - a) * u), gen=gen)
        if law == 'curv':   # the two-point kick (curv_kick): consecutive rows sharing a centre come in pairs on one ray
            if conds is None:
                raise ValueError("kick law 'curv' needs each row's condition (it reads the energy there)")
            return curv_kick(self.t, x, lo, hi, gen, conds)
        raise ValueError(f'kick law {law!r}: gauss, hess, loguni, curv, hess_k or hess_est')

    def _basin_factor(self, law, modes, conds):
        """[n, N, N] float64: per row the factor L (L L^T = its basin's covariance at noise = sigma) of basin modes[i]
        at condition row conds[i] under kick law 'hess' (exact), 'hess_k' or 'hess_est' (DEFAULTS); cached per basin."""
        cache = self.__dict__.setdefault('_bfac', {})
        keys = torch.cat([conds.double(), modes.double()[:, None]], 1)
        uk, inv = torch.unique(keys, dim=0, return_inverse=True)
        out = []
        for j in range(uk.shape[0]):
            key = (law,) + tuple(round(float(v), 9) for v in uk[j])
            if key not in cache:
                cache[key] = Arm._factor_one(self, law, uk[j, :-1][None].to(conds.dtype), uk[j, -1:].long())
            out.append(cache[key])
        return torch.stack(out)[inv]

    def _factor_one(self, law, c1, m1):
        """[N, N] float64 factor of one basin (condition row c1 [1, K], basin m1 [1]); see _basin_factor."""
        t, c = self.t, self.cfg
        s = t.sig_of(m1, c1)[0].double()
        R = (t.R_of(c1, m1)[0].double() if getattr(t, 'rot', False)
             else torch.eye(s.numel(), dtype=torch.float64, device=s.device))
        if law == 'hess':
            return R * s[None, :]
        if law == 'hess_k':   # the hess_rank stiffest axes exact; the rest one width, variance 1 / their mean curvature
            k = int(c['hess_rank'])
            rest = torch.argsort(s)[k:]
            s2 = s.clone()
            s2[rest] = (1.0 / (1.0 / s[rest] ** 2).mean()).sqrt()
            return R * s2[None, :]
        if law == 'hess_est':   # H from forces at hess_n offsets of the minimum (ridge), covariance H^-1
            n, N = int(c['hess_n']), s.numel()
            x0 = t.mu(c1)[0, int(m1)].double()
            g = torch.Generator(device=x0.device).manual_seed(71_000 + 1009 * int(m1) + int(c['seed']))
            a, b = math.log10(float(c['kick_lo'])), math.log10(float(c['kick_hi']))

            def lr_grad(X):
                X = X.clone().requires_grad_(True)
                with torch.enable_grad():
                    lr = t.log_r(X, c1.expand(X.shape[0], -1))
                    gr, = torch.autograd.grad(lr.sum(), X)
                return lr.detach().double(), gr.double()
            lr0, g0 = lr_grad(x0[None])
            Ds, Gs, kept, calls = [], [], 0, 1
            for _ in range(50):   # bounded: at most 50 rounds of hess_n candidates
                r = t.sigma * 10.0 ** (a + (b - a) * torch.rand(n, dtype=torch.float64, generator=g, device=x0.device))
                u = torch.randn(n, N, dtype=torch.float64, generator=g, device=x0.device)
                D = r[:, None] * u / u.norm(dim=1, keepdim=True).clamp_min(1e-12)
                lr, gr = lr_grad(t.fold(x0[None] + D))
                calls += n
                ok = (lr0 - lr) <= float(c['hess_window'])
                Ds.append(D[ok]); Gs.append(gr[ok] - g0)
                kept += int(ok.sum())
                if kept >= n:
                    break
            D, G = torch.cat(Ds)[:n], torch.cat(Gs)[:n]          # G ~ -D H (H of -log R, symmetric)
            if D.shape[0] < 2:
                raise ValueError(f'hess_est: fewer than 2 points within hess_window of basin {int(m1)}')
            lam = float(c['hess_ridge']) * float((D * D).sum()) / N
            B = torch.linalg.solve(D.T @ D + lam * torch.eye(N, dtype=torch.float64, device=D.device), D.T @ G)
            ev, V = torch.linalg.eigh(-0.5 * (B + B.T))
            ev = ev.clamp_min(1.0 / float(c['hess_cap']) ** 2)
            self.__dict__['hess_calls'] = self.__dict__.get('hess_calls', 0) + calls
            return V * ev.rsqrt()[None, :]
        raise ValueError(f'_factor_one: law {law!r}')

    def _nearest_factor(self, x, cid):
        """[n, N, N]: tb_kick_law's basin factor (_basin_factor) at each row's NEAREST stored minimum (wrapped
        distance, among its condition's found basins in the centres_kicked store)."""
        if self.__dict__.get('_anc') is None:
            key = self.cidtb.long() * SD_STRIDE + self._tb_modes.long()
            uk, inv = torch.unique(key, return_inverse=True)
            first = torch.full((uk.numel(),), key.numel(), dtype=torch.long, device=key.device).scatter_reduce_(
                0, inv, torch.arange(key.numel(), device=key.device), 'amin')
            self._anc = (uk // SD_STRIDE, uk % SD_STRIDE, self._tb_centres[first].double())
        ac, am, ax = self._anc
        modes = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
        for cc in torch.unique(cid).tolist():
            sel, aa = cid == cc, ac == cc
            d = self.t.fold(x[sel][:, None, :].double() - ax[aa][None])
            modes[sel] = am[aa][(d * d).sum(-1).argmin(1)]
        return Arm._basin_factor(self, self.cfg['tb_kick_law'], modes, self.C[cid])

    # ---------------------------------------------------------------- continuous stored-row refresh (tb_refresh_n)
    def _store_alloc(self, cap):
        """The centres_kicked store moved into buffers of cap rows (allocated once: growth never reallocates), with a
        live row count; self.Xtb and every per-row array become views of the live rows (_store_views)."""
        n = self.Xtb.shape[0]

        def buf(v, fill=0):
            b = torch.full((cap,) + tuple(v.shape[1:]), fill, dtype=v.dtype, device=self.dev)
            b[:n] = v
            return b
        self._st = {'X': buf(self.Xtb), 'cid': buf(self.cidtb), 'ho': buf(self.Xho_tb), 'ho2': buf(self.Xho2_tb),
                    'ctr': buf(self._tb_centres), 'mode': buf(self._tb_modes),
                    'uses': torch.zeros(cap, dtype=torch.long, device=self.dev),   # uses since the row's last refresh
                    'last': torch.full((cap,), -1, dtype=torch.long, device=self.dev),   # TB step of last use; -1 never
                    'n': n, 'cap': cap}
        rm = float(self.cfg['tb_reach_mult'])
        self._st_law = (self.cfg['tb_kick_law'], self.cfg['tb_noise'] * rm, self.cfg['tb_kick_lo'] * rm,
                        self.cfg['tb_kick_hi'] * rm)   # the store's own kick law and width (as tb_reuse_cap's)
        self._twin_gen = torch.Generator(device=self.dev).manual_seed(41_000 + max(self.cfg['tb_seed'], 0))
        self._store_views()
        if int(self.cfg.get('fresh_sense', 0)):   # the fresh-row sensor's basins: fixed (a new row keeps an existing
            # row's minimum, so its condition and mode; the key set never changes)
            key = self._st['cid'][:n].long() * SD_STRIDE + self._st['mode'][:n].long()
            self._fs = {'keys': torch.unique(key), 'reads': 0, 'boost_calls': 0, 'probe_calls': 0}
            if float(self.cfg.get('fresh_probe_hi', 0.0)) > 0 or int(self.cfg.get('fresh_probe_ray2', 0)):   # probes on
                # their own generator: training unchanged
                self._fs['gen'] = torch.Generator(device=self.dev).manual_seed(43_000 + max(self.cfg['tb_seed'], 0))
            B = self._fs['keys'].numel()
            self._fs['avg'] = torch.full((B,), math.nan, dtype=torch.float64, device=self.dev)
            self._fs['n'] = torch.zeros(B, dtype=torch.long, device=self.dev)
            self._fs['bcid'] = (self._fs['keys'] // SD_STRIDE).long()
            self._fs['lam'] = torch.full((B,), math.nan, dtype=torch.float64, device=self.dev)   # fresh_probe_ray2

    def _fs_basin(self, cid, mode):
        """Index into the fresh sensor's basin table of rows with condition cid and mode."""
        return torch.searchsorted(self._fs['keys'], cid.long() * SD_STRIDE + mode.long())

    @torch.no_grad()
    def _fs_read(self, x, cid, mode):
        """fresh_sense: read new rows once, before any training on them: d = log R - log q per row; each basin's
        average moves toward the mean d of its rows here by fresh_rate (first read: set to it)."""
        fs = self._fs
        d = (self.t.log_r(x.double(), self.C[cid]).double() - self._log_q(x.float(), self.C[cid].float()).double())
        ok = torch.isfinite(d)
        if not bool(ok.any()):
            return
        b = self._fs_basin(cid[ok], mode[ok])
        B = fs['keys'].numel()
        cnt = torch.zeros(B, dtype=torch.float64, device=self.dev).index_add_(0, b, torch.ones_like(d[ok]))
        sm = torch.zeros(B, dtype=torch.float64, device=self.dev).index_add_(0, b, d[ok])
        hit = cnt > 0
        mean = sm / cnt.clamp_min(1.0)
        a = float(self.cfg['fresh_rate'])
        fs['avg'] = torch.where(hit, torch.where(torch.isnan(fs['avg']), mean, fs['avg'] + a * (mean - fs['avg'])),
                                fs['avg'])
        fs['n'] += cnt.long()
        fs['reads'] += int(ok.sum())

    def _ray2_probe(self, ctr, cid, gen):
        """fresh_probe_ray2: per minimum ctr [k, N] (float64) a two-ray probe group (DEFAULTS fresh_probe_ray2). Returns
        (second points [2k, N]: ray A's k then ray B's k, ln lambda [2k] (NaN where either curvature is not positive))."""
        t, c = self.t, self.cfg
        k, N = ctr.shape
        C = self.C[cid]
        lo, hi = math.log10(float(c['tb_kick_lo'])), math.log10(float(c['fresh_ray_hi']))
        cap = float(c['fresh_ray_cap']) * t.sigma * float(c['fresh_ray_hi'])

        def grads(x):
            xx = x.clone().requires_grad_(True)
            with torch.enable_grad():
                lr = t.log_r(xx, C).double()
                gr, = torch.autograd.grad(lr.sum(), xx)
                xf = x.float().clone().requires_grad_(True)
                lq = self.flow.log_prob(xf, C.float())
                gq, = torch.autograd.grad(lq.sum(), xf)
            return lr.detach(), gr.detach().double(), lq.detach().double(), gq.detach().double()

        lr0, gr0, lq0, gq0 = grads(ctr)

        def ray(u):
            r1 = t.sigma * 10.0 ** (lo + (hi - lo) * torch.rand(k, dtype=torch.float64, generator=gen, device=self.dev))
            x1 = t.fold(ctr + r1[:, None] * u)
            lr1, gr1, lq1, _ = grads(x1)
            kE = 2.0 * (-lr1 + lr0 + r1 * (gr0 * u).sum(1)) / r1 ** 2          # E = -log R; its slope = -gr0 . u
            kQ = 2.0 * (-lq1 + lq0 + r1 * (gq0 * u).sum(1)) / r1 ** 2
            eps = 0.5 * (torch.randn(k, N, dtype=torch.float64, generator=gen, device=self.dev) ** 2).sum(1)
            r2 = torch.sqrt(2.0 * eps / kE.clamp_min(1e-300)).clamp(max=cap)
            x2 = t.fold(torch.where((kE > 0)[:, None], ctr + r2[:, None] * u, ctr - r1[:, None] * u))
            lam = torch.where((kE > 0) & (kQ > 0), torch.log(kE.clamp_min(1e-300) / kQ.clamp_min(1e-300)),
                              torch.full_like(kE, math.nan))
            return x2, lam, -(gr1 - gr0) / r1[:, None]
        u = torch.randn(k, N, dtype=torch.float64, generator=gen, device=self.dev)
        u = u / u.norm(dim=1, keepdim=True)
        xa, la, Hu = ray(u)
        v = u - ((u * Hu).sum(1) / (Hu * Hu).sum(1).clamp_min(1e-300))[:, None] * Hu
        nv = v.norm(dim=1, keepdim=True)
        v = torch.where(torch.isfinite(v).all(1, keepdim=True) & (nv > 0), v / nv.clamp_min(1e-300), u)
        xb, lb, _ = ray(v)
        return torch.cat([xa, xb]), torch.cat([la, lb])

    @torch.no_grad()
    def _fs_lam(self, lam, cid, mode):
        """fresh_probe_ray2: each basin's average ln lambda moves toward the mean of its rays here by fresh_rate."""
        fs, ok = self._fs, torch.isfinite(lam)
        if not bool(ok.any()):
            return
        b = self._fs_basin(cid[ok], mode[ok])
        B = fs['keys'].numel()
        cnt = torch.zeros(B, dtype=torch.float64, device=self.dev).index_add_(0, b, torch.ones_like(lam[ok]))
        sm = torch.zeros(B, dtype=torch.float64, device=self.dev).index_add_(0, b, lam[ok])
        hit, mean, a = cnt > 0, sm / cnt.clamp_min(1.0), float(self.cfg['fresh_rate'])
        fs['lam'] = torch.where(hit, torch.where(torch.isnan(fs['lam']), mean, fs['lam'] + a * (mean - fs['lam'])),
                                fs['lam'])

    def _fs_deficit(self):
        """Per basin D = average fresh shortfall minus its condition's median over the basins read (NaN: unread)."""
        return self._rel_median(self._fs['avg'], self._fs['bcid'])

    def _fs_boost(self):
        """fresh_boost: per basin, the extra share asked for, min(fresh_boost, exp(D - gap)) - 1 where D > gap, else 0."""
        D = self._fs_deficit()
        k, gap = float(self.cfg['fresh_boost']), float(self.cfg['fresh_gap'])
        ex = torch.clamp(torch.exp(torch.nan_to_num(D, nan=-math.inf) - gap), max=k) - 1.0
        return ex.clamp_min(0.0)

    def _store_views(self):
        st, n = self._st, self._st['n']
        self.Xtb, self.cidtb = st['X'][:n], st['cid'][:n]
        self.cidho_tb = self.cidtb
        self.Xho_tb, self.Xho2_tb = st['ho'][:n], st['ho2'][:n]
        self._tb_centres, self._tb_modes = st['ctr'][:n], st['mode'][:n]
        self._tb_last = st['last'][:n]

    def _store_refresh(self, m, pw=None):
        """Make m new stored rows, each a fresh kick of a minimum by the store's law on the training generator (owner
        2026-12-10). Below the cap they are appended, each from the minimum of a row drawn uniformly from the store (so
        each basin keeps its share; no row's use count changes); at the cap each replaces one of the most-used rows
        (ties: lowest row index), kicked from that row's own minimum. Each new row gets uses 0, no last use, a held-out
        twin (an independent kick of the same minimum, on its own generator) and its mirror. Kick law 'curv' (curv_kick):
        store slots (2j, 2j + 1) are a pair on one ray from one minimum, built so and kept so: m and the appended count
        are whole pairs, an appended pair is kicked from one parent row's minimum, and at the cap the most-used PAIRS
        (summed uses; ties: lowest pair index) are replaced, each from its own minimum, so no slot changes its minimum,
        basin or condition. Returns (new rows, rows appended).
        pw (fresh_boost): per-row parent weights [n]; then all m rows replace the most-used rows (pairs) and are kicked
        from parents drawn by pw (curv: whole parent pairs, weight of the pair's first row), so the replaced slots take
        the parent's minimum, basin and condition (weight moves to the basins pw favours); nothing is appended.
        fresh_sense: every new row is read once here (_fs_read), before any training on it."""
        st = self._st
        n = st['n']
        m = min(int(m), n)
        if m <= 0:
            return 0, 0
        law, noise, lo, hi = self._st_law
        k_app = 0 if pw is not None else min(m, st['cap'] - n)
        if law == 'curv':   # whole pairs (slots 2j, 2j + 1 share a minimum; curv_kick reads consecutive equal centres)
            m -= m % 2
            k_app -= k_app % 2
            if m <= 0:
                return 0, 0
            par = torch.randint(0, n, (k_app // 2,), device=self.dev, generator=self.gen).repeat_interleave(2)
            npr = n // 2
            pu = st['uses'][:2 * npr].view(npr, 2).sum(1)
            key = pu * (2 * n + 1) + (npr - 1 - torch.arange(npr, device=self.dev))   # most-used pairs first
            rp = torch.topk(key, (m - k_app) // 2).indices
            rep = torch.stack([2 * rp, 2 * rp + 1], 1).flatten()                         # pairs replaced (at the cap)
        else:
            par = torch.randint(0, n, (k_app,), device=self.dev, generator=self.gen)   # parents of the appended rows
            key = st['uses'][:n] * n + (n - 1 - torch.arange(n, device=self.dev))   # most uses first, then lowest index
            rep = torch.topk(key, m - k_app).indices                                 # rows replaced (at the cap)
        e = torch.cat([par, rep])
        if pw is not None:   # fresh_boost: the replaced slots get new parents drawn by pw
            if law == 'curv':
                pp = torch.multinomial(pw[:2 * npr].view(npr, 2)[:, 0].double(), rep.numel() // 2, replacement=True,
                                       generator=self.gen)
                e = torch.stack([2 * pp, 2 * pp + 1], 1).flatten()
            else:
                e = torch.multinomial(pw[:n].double(), rep.numel(), replacement=True, generator=self.gen)
        ctr, mode, cid = st['ctr'][e], st['mode'][e], st['cid'][e]
        new = self.kick_rows(ctr.double(), law, noise, lo, hi, self.gen, modes=mode, conds=self.C[cid]).float()
        twin = self.kick_rows(ctr.double(), law, noise, lo, hi, self._twin_gen, modes=mode, conds=self.C[cid]).float()
        dst = torch.cat([torch.arange(n, n + k_app, device=self.dev), rep])
        st['X'][dst] = new
        st['ho'][dst] = self._mirror(new, ctr)
        st['ho2'][dst] = twin
        se = int(self.cfg['ovf_sensor_every'])   # twins the overfit sensor reads (one energy call each): sensor slots only
        if se > 1:   # 'curv': a sensor slot's twin that is a pair's second also needs its partner's twin trial (a call)
            sen = sensor_slot(dst, se, law == 'curv')
            tc = int(sen.sum()) + (int((sen & (dst % 2 == 1)).sum()) if law == 'curv' else 0)
        else:
            tc = m
        self._twin_calls = getattr(self, '_twin_calls', 0) + tc
        st['ctr'][dst], st['mode'][dst], st['cid'][dst] = ctr, mode, cid
        st['uses'][dst] = 0
        st['last'][dst] = -1
        if getattr(self, '_fs', None) is not None and int(self.cfg.get('fresh_probe_ray2', 0)):   # two-ray probes:
            # one group per new row (per new pair under curv), the sensor reads their second points
            sel = torch.arange(0, e.numel(), 2 if law == 'curv' else 1, device=self.dev)
            xs, lam = self._ray2_probe(ctr[sel].double(), cid[sel], self._fs['gen'])
            self._fs['probe_calls'] += 4 * sel.numel()
            cc, mm = cid[sel].repeat(2), mode[sel].repeat(2)
            self._fs_read(xs.float(), cc, mm)
            self._fs_lam(lam, cc, mm)
        elif getattr(self, '_fs', None) is not None:   # fresh_sense: each new row read once, before training on it
            if 'gen' in self._fs:   # fresh_probe_hi: read probe rows of the same minima at the probe width instead
                ph = float(self.cfg['fresh_probe_hi']) * float(self.cfg['tb_reach_mult'])
                new = self.kick_rows(ctr.double(), law, noise, lo, ph, self._fs['gen'], modes=mode,
                                     conds=self.C[cid]).float()
                self._fs['probe_calls'] += new.shape[0]
            self._fs_read(new, cid, mode)
        if k_app:
            st['n'] = n + k_app
            self._store_views()
        return m, k_app

    @staticmethod
    def _ovf_control(n, o, prev, tau, n_max):
        """One controller update of the per-live-step refresh count n from the latest ovf_tb_ho reading o (prev: the
        previous finite reading or None). Attack (+1): o > tau and o not below prev -> n = min(max(1.3 n, 1), n_max).
        Release (-1): o < tau / 2 -> n / 1.1. Otherwise, or o missing / non-finite, hold (0). Returns (n, action).
        Termination: it runs at evaluations, which come on a fixed TB-step clock and never wait on the reading. At
        n_max every stored row used since the last live step is re-kicked, so the trained-on rows cannot grow in
        number (n_max of the most-used go per live step, at most n_max are newly used) and o is driven toward 0: any
        tau > 0 is reachable. (Below a tb_store_cap no row leaves; the cap is reached after at most
        (cap - size) / n_max live steps, a finite count, and replacement holds from then on.) Attack reaches n_max from n = 1 in at most ceil(log(n_max) / log 1.3) readings
        (from 0: one more); release always moves n (n > 0). n stays in [0, n_max]."""
        if o is None or not math.isfinite(o):
            return n, 0
        if o > tau and (prev is None or o >= prev):
            return min(max(1.3 * n, 1.0), float(n_max)), 1
        if o < tau / 2:
            return n / 1.1, -1
        return n, 0

    @staticmethod
    def _tether_control(k_eff, g, floor, k):
        """One update of the replay-gap tether's effective cadence k_eff (a float; live when s % max(1, round(k_eff))
        == 0) from the interval's replay gap g (rp_gap, nats; < 0: q fits replayed rows better than fresh draws),
        floor < 0, k = replay_live_every (the upper bound). Tighten (+1): g < floor -> k_eff = max(k_eff / 1.3, 1)
        (more live steps). Release (-1): g > floor / 2 (also < 0: the gap back within half the allowed memorisation)
        -> k_eff = min(1.1 k_eff, k). Otherwise, or g missing / non-finite, hold (0). Returns (k_eff, action).
        Termination: it runs at TB evaluations, which come on a fixed TB-step clock and never wait on the reading;
        k_eff stays in [1, k]. At k_eff = 1 every step is live, so no replay row is trained on and the memorisation
        pressure is gone; the reading still arrives, since the sensor runs on live steps. Tighten reaches 1 from k in
        at most ceil(log(k) / log(1.3)) readings, release reaches k from 1 in at most ceil(log(k) / log(1.1))."""
        if g is None or not math.isfinite(g):
            return k_eff, 0
        if g < floor:
            return max(k_eff / 1.3, 1.0), 1
        if g > floor / 2:
            return min(k_eff * 1.1, float(k)), -1
        return k_eff, 0

    def _tether_reading(self, extra):
        """The tether's reading at a TB eval: the interval mean of rp_gap (None when no live step ran the sensor)."""
        return extra.get('rp_gap')

    # ---------------------------------------------------------------- MLE starts
    def _save_start(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({'cfg': {**{k: self.cfg[k] for k in START_KEYS}, 'spline': self.cfg['spline']},
                    'flow': self.flow.state_dict(),
                    'X': self.X, 'cid': self.cid, 'X0': self.X0, 'cid0': self.cid0, 'Xh': self.Xh, 'cidh': self.cidh,
                    'cov': self.cov, 'covh': self.covh, 'ancnt': self.ancnt, 'ancnth': self.ancnth,
                    'mle_steps': self.mle_steps, 'mle_lr_end': self.mle_lr_end, 'mle_trigger': self.mle_trigger,
                    'mle_records': self.records}, path + '.part')
        os.replace(path + '.part', path)   # appears whole: zoo.py ZOO_SHARE_MLE reads 'the file exists' as 'the start is ready'

    def _load_start(self, path):
        s = torch.load(path, map_location=self.dev, weights_only=False)
        saved = {k: s['cfg'].get(k, DEFAULTS[k]) for k in START_KEYS}   # (a start saved before a key existed: its default)
        bad = {k: (saved[k], self.cfg[k]) for k in START_KEYS if saved[k] != self.cfg[k]}
        if s['cfg'].get('spline', 'rq') != self.cfg['spline']:   # not a start key (zoo hashes start keys)
            bad['spline'] = (s['cfg'].get('spline', 'rq'), self.cfg['spline'])
        if bad:
            raise SystemExit(f'init_from {path}: settings differ from the saved start (saved, this run): {bad}')
        self.flow.load_state_dict(s['flow'])
        for k in ('X', 'cid', 'X0', 'cid0', 'Xh', 'cidh', 'cov', 'covh', 'ancnt', 'ancnth'):
            setattr(self, k, s[k])
        self.start = s

    # ---------------------------------------------------------------- readouts
    # chunk < 65,536 rows: on A100 the fused attention kernel puts the batch on a CUDA grid axis capped at 65,535,
    # so a 65,536-row call fails ('invalid configuration argument'; zoo11 U-Many64 / U-RotMany, eval_samples 65,536)
    @torch.no_grad()
    def _duty(self, fn):
        """fn() and, with gpu_util_cap, a sleep after it of its own compute time x (100 / cap - 1): an evaluation chunk
        then keeps the card busy at most cap% of the time (evaluations, not training steps, are the long full-card
        bursts: an H3-24 eval ran seconds at 100%)."""
        cap = float(self.cfg['gpu_util_cap'])
        if cap <= 0 or self.dev.type != 'cuda':
            return fn()
        t = time.time()
        out = fn()
        torch.cuda.synchronize(self.dev)
        time.sleep(min(2.0, (time.time() - t) * (100.0 / cap - 1.0)))
        return out

    def _eval_chunk(self, chunk):
        return 4096 if float(self.cfg['gpu_util_cap']) > 0 and self.dev.type == 'cuda' else chunk

    def _log_q(self, x, c, chunk=16384):
        k = self._eval_chunk(chunk)
        return torch.cat([self._duty(lambda i=i: self.flow.log_prob(x[i:i + k], c[i:i + k]))
                          for i in range(0, x.shape[0], k)])

    GRAPH_DRAW_MAX = 4096   # rows: larger draws stay eager (a graph keeps its own memory pool for the run's life)

    @torch.no_grad()
    def _draw(self, n, c):
        """q's n draws at conditions c (flow.sample). graph_draws (CUDA, n <= GRAPH_DRAW_MAX): replayed from a graph
        captured once per (n, condition shape); the weights are read in place, so optimiser steps and the evaluation's
        weight swaps reach it. The warm-up draws are taken back off the CUDA random stream, so the replayed draws are
        the ones flow.sample would have made."""
        if not int(self.cfg['graph_draws']) or not c.is_cuda or n > self.GRAPH_DRAW_MAX:
            return self.flow.sample(n, c)
        key = (n, tuple(c.shape))
        cache = self.__dict__.setdefault('_draw_graphs', {})
        if key not in cache:
            sc = c.clone()
            rng = torch.cuda.get_rng_state(self.dev)
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):   # warm-up off the capture, as torch.cuda.graph asks
                for _ in range(2):
                    self.flow.sample(n, sc)
            torch.cuda.current_stream().wait_stream(st)
            torch.cuda.set_rng_state(rng, self.dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = self.flow.sample(n, sc)
            torch.cuda.set_rng_state(rng, self.dev)   # capture draws nothing; each replay advances the stream itself
            cache[key] = (g, sc, out)
        g, sc, out = cache[key]
        sc.copy_(c)
        g.replay()
        return out.clone()

    @torch.no_grad()
    def _wide_draws(self, xf, ci, nf, k):
        """wide_frac: xf [B * nf, N] (nf fresh draws per condition ci, in blocks) with each block's last k rows replaced
        by draws of q^wide_beta, by sampling-importance-resampling from q: wide_pool x k draws of q per condition,
        weights q^(wide_beta - 1) normalised within the condition, k resampled with replacement (self.gen). No energy
        calls. Returns (xf, mean over conditions of the weights' normalised ESS (sum w)^2 / (n sum w^2))."""
        B, m = ci.shape[0], int(self.cfg['wide_pool']) * k
        cw = self.C[ci.repeat_interleave(m)].float()
        xc = self._draw(cw.shape[0], cw)
        lw = ((float(self.cfg['wide_beta']) - 1.0) * self.flow.log_prob(xc, cw)).view(B, m)
        w = torch.softmax(lw, 1)
        ess = (1.0 / (w * w).sum(1) / m).mean()
        idx = torch.multinomial(w, k, replacement=True, generator=self.gen) + m * torch.arange(B, device=w.device)[:, None]
        xf = xf.view(B, nf, -1).clone()
        xf[:, nf - k:] = xc[idx.flatten()].view(B, k, -1).to(xf.dtype)
        return xf.view(B * nf, -1), ess

    def _density(self, xf, cf, xb, cb):
        """(log q(xf | cf), log q(xb | cb)) with autograd, from a forward graph and a backward graph captured once per
        shape set (torch.cuda.make_graphed_callables); the weights are read in place. graph_density. The capture (the
        first TB step) needs no eager output of the flow with its autograd graph alive: one alive makes the capture
        fail (CUDA 'operation would make the legacy stream depend on a capturing blocking stream')."""
        key = (tuple(xf.shape), tuple(cf.shape), tuple(xb.shape), tuple(cb.shape))
        cache = self.__dict__.setdefault('_dens_graphs', {})
        if key not in cache:
            class _Pair(torch.nn.Module):
                def __init__(self_, flow):
                    super().__init__()
                    self_.flow = flow

                def forward(self_, a, b, x2, c2):
                    return self_.flow.log_prob(a, b), self_.flow.log_prob(x2, c2)
            cache[key] = torch.cuda.make_graphed_callables(
                _Pair(self.flow), (xf.detach().clone(), cf.clone(), xb.detach().clone(), cb.clone()),
                allow_unused_input=True)
        return cache[key](xf, cf, xb, cb)

    @torch.no_grad()
    def _sample_q(self, c, chunk=16384):
        k = self._eval_chunk(chunk)
        return torch.cat([self._duty(lambda i=i: self._draw(c[i:i + k].shape[0], c[i:i + k]))
                          for i in range(0, c.shape[0], k)])

    def _anchor_roots(self, train):
        """The anchors the starved-anchor readout judges (DEFAULTS anchor_sensor): (x [a, N], condition index [a]), or
        None with the readout off. train: the TB store's unique (condition, minimum) rows when it has minima
        (centres_kicked, TB phase), else the MLE pre-kick anchors; held: each held condition's found basin centres."""
        if not int(self.cfg['anchor_sensor']):
            return None
        if train:
            ctr = getattr(self, '_tb_centres', None)
            if self.phase == 'tb' and ctr is not None:
                u = torch.unique(torch.cat([self.cidtb[:, None].double(), ctr.double()], 1), dim=0)
                return u[:, 1:], u[:, 0].long()
            return self.X0, self.cid0
        cond, mode = self.covh.nonzero(as_tuple=True)
        return self.t.mu(self.Ch)[cond, mode], cond

    def _anchor_r(self):
        """The starved-anchor radius r (data units): anchor_r_mult x the top kick radius of the rows the phase trains
        on: 'loguni' sigma x hi; 'gauss' / 'hess' at noise s > 0: s x sqrt(chi2_N 95%) (the radius holding 95% of
        N-row Gaussian kicks; 'hess' read as if every basin width were sigma); unkicked rows: sigma x sqrt(chi2_N 95%)."""
        c, Nd = self.cfg, self.t.N
        if self.phase == 'tb' and c['tb_rows'] == 'centres_kicked':
            rm = float(c['tb_reach_mult'])
            law, s, hi = c['tb_kick_law'], c['tb_noise'] * rm, c['tb_kick_hi'] * rm
        elif self.phase == 'tb' and c['tb_rows'] == 'centres':
            law, s, hi = 'gauss', 0.0, 0.0
        elif self.phase == 'tb' and c['tb_noise'] >= 0:
            law, s, hi = 'gauss', c['tb_noise'], 0.0
        else:
            law, s, hi = c['kick_law'], c['noise'], c['kick_hi']
        chi = Nd * (1 - 2 / (9 * Nd) + 1.6449 * math.sqrt(2 / (9 * Nd))) ** 3   # chi2_N 95% (Wilson-Hilferty)
        if law in ('loguni', 'curv'):   # 'curv': the second point reaches up to CURV_CAP x the trial's top radius
            r = self.t.sigma * float(hi) * (CURV_CAP if law == 'curv' else 1.0)
        else:
            r = (float(s) if float(s) > 0 else self.t.sigma) * math.sqrt(chi)
        return float(c['anchor_r_mult']) * r

    @torch.no_grad()
    def _anchor_sensor(self, xq, n, S, roots):
        """anchor_starved, anchor_nn_med, anchor_r, anchor_n (DEFAULTS anchor_sensor) from q's eval draws xq [n S, N]
        (condition i's at rows i S .. i S + S - 1) and roots = (x [a, N], condition index [a]); anchors of conditions
        >= n are not judged. Distances on the chart, circular rows by minimum image; a non-finite draw is at infinity.
        Chunked over anchors: at most 2^24 (anchor, draw, row) differences in memory at a time."""
        ax, ac = roots
        keep = ac < n
        ax, ac = ax[keep].float(), ac[keep]
        r = self._anchor_r()
        if ax.shape[0] == 0:
            return {'anchor_starved': None, 'anchor_nn_med': None, 'anchor_r': r, 'anchor_n': 0}
        xs = xq.float().view(n, S, -1)
        k = max(1, (1 << 24) // (S * xs.shape[2]))
        nn = []
        for i in range(0, ax.shape[0], k):
            d = xs[ac[i:i + k]] - ax[i:i + k, None, :]                           # [k, S, N]
            d = torch.where(self.t.circ, d - 2.0 * torch.round(d / 2.0), d)
            nn.append(torch.nan_to_num(d.norm(dim=2), nan=math.inf).min(1).values)
        nn = torch.cat(nn)
        return {'anchor_starved': float((nn > r).float().mean()), 'anchor_nn_med': float(nn.median() / r),
                'anchor_r': r, 'anchor_n': int(ax.shape[0])}

    @torch.no_grad()
    def evaluate(self, C, cov, X=None, cid=None, cls=None, anch=None, roots=None):
        """Readouts on the first eval_conds conditions of C. cls [n_cond, M]: each cell's class (cell_classes; the
        found / missed split is then also given per class, CELL_TAGS), anch [n_cond]: the anchored rows (kl_max_anch /
        kl_max_unanch). With the set's stored rows (X, cid): parity statistics,
        each row scored by its residual log q(x) - log p(x) (log p = log R - log Z, exact; 0 everywhere iff q = p), for
        q's own draws ('q_') and for the stored rows ('st_'): quantiles of log p (where the rows sit in the target) and
        of the residual; and self._parity, a sample for the parity plot (log q against log p, by source)."""
        c, t = self.cfg, self.t
        n, S = min(C.shape[0], c['eval_conds']), c['eval_samples']
        C, cov = C[:n], cov[:n]
        rep = C.repeat_interleave(S, 0)
        repf = rep.float()
        log_z = t.log_z(C)                                                     # [n] exact
        xp, mp = t.sample(rep, gen=self.gen)
        log_p = (t.log_r(xp, rep) - log_z.repeat_interleave(S)).view(n, S)
        lq_p = self._log_q(xp.float(), repf).double().view(n, S)
        kl_pq = (log_p - lq_p).mean(1)
        xq = self._sample_q(repf)
        lq = self._log_q(xq, repf).double().view(n, S)
        lr = t.log_r(xq.double(), rep).view(n, S)
        if int(c['store_diag']) and self.phase == 'tb' and X is not None and X is getattr(self, 'X', None):
            self._evq = (xq, lr, lq, n, S, xp)   # store_diag reads this eval's draws, q's and p's (no new draws)
        if (int(c['replay_eval']) and self.phase == 'tb' and getattr(self, '_rb', None) is not None
                and C.shape == self.C[:n].shape and bool((C == self.C[:n]).all())):   # replay_eval: keep the training
            # conditions' evaluation draws (scored already) in the replay store, and count them as energy calls
            self._rb_admit(xq.float(), torch.arange(n, device=self.dev).repeat_interleave(S), lr.flatten().float(),
                           lq.flatten().float(), self.step - self.mle_steps)
            self._eval_calls = getattr(self, '_eval_calls', 0) + n * S
        logw = lr - lq
        fin = torch.isfinite(logw)
        logw = torch.where(fin, logw, torch.full_like(logw, -1e30))
        z_is = lme(logw, 1)
        kl_qp = torch.where(fin, lq - lr, torch.zeros_like(lq)).sum(1) / fin.sum(1).clamp_min(1) + log_z
        w = torch.softmax(logw, 1)
        ess = 1.0 / (w * w).sum(1) / S
        head = self.flow.level(C.float()).double()
        mass_q = t.resp(xq.double(), rep).view(n, S, -1).mean(1)              # [n, M]
        mass_p = t.mode_mass(C)
        err = (mass_q - mass_p).abs()
        unc = ~cov
        big = mass_p > 0.05
        lost = big & (mass_q < 0.1 * mass_p)
        width = self._width(xp, rep, mp, (lq_p - log_p).flatten(), n, mass_q < 0.1 * mass_p)
        # within-mode KL: KL(p||q) minus its between-mode part sum_m p_m log(p_m / q_m) (mean over conditions)
        width['within_kl'] = float(kl_pq.mean() - (mass_p * (mass_p.clamp_min(1e-12).log()
                                                             - mass_q.clamp_min(1e-12).log())).sum(1).mean())
        q = lambda v, a: float(torch.quantile(v.float(), a)) if v.numel() else math.nan   # no finite values: NaN
        # kl_mean_se: the standard error of kl_mean from the draws (the estimator's resolution)
        out = {'kl_med': q(kl_pq, 0.5), 'kl_mean': float(kl_pq.mean()),
               'kl_mean_se': float((log_p - lq_p).var(1).mean().sqrt() / math.sqrt(n * S)), 'kl_p90': q(kl_pq, 0.9),
               'kl_max': float(kl_pq.max()), 'rkl_med': q(kl_qp, 0.5), 'ess_med': q(ess, 0.5),
               'logz_is_err': float((z_is - log_z).abs().mean()),
               'logz_head_err': float((head - log_z).abs().mean()),
               'mass_err_cov': float(err[cov].mean()) if bool(cov.any()) else None,
               'mass_err_unc': float(err[unc].mean()) if bool(unc.any()) else None,
               'p_mass_unc': float(mass_p[unc].sum() / n), 'q_mass_unc': float(mass_q[unc].sum() / n),
               'lost_modes': int(lost.sum()), 'big_modes': int(big.sum()),
               'nonfinite_q': float(1 - fin.float().mean()), **width,
               # coverage: the share of p that q covers, E_p[min(1, q/p)] = 1 - TV(p, q) on exact draws of p (1 =
               # q everywhere p is, at least as dense), and the same on basin masses, sum_m min(p_m, q_m)
               'cover': float(torch.exp((lq_p - log_p).clamp(max=0.0)).mean()),
               'cover_basin': float(torch.minimum(mass_p, mass_q).sum(1).mean())}
        # per condition and split by the prior (conditional toy, 2026-12-11): KL(p||q) of each evaluated condition (the
        # worst is kl_max); the head's worst log Z error; and, for the (condition, basin) cells the condition's prior
        # FOUND (cov) and those it MISSED, separately: lost basins (p >= THERMAL_P_MIN, q < 0.1 p) and how many were
        # judged, also per condition; the worst |ln q_m / p_m| over cells with p >= HIER_POP_MIN (q floored at 1e-6;
        # masses from q's eval draws by p's responsibilities); the mean |q_m - p_m|. None where a set is empty. The
        # converged bar is applied in analysis, not here
        big3, big2 = mass_p >= self.THERMAL_P_MIN, mass_p >= self.HIER_POP_MIN
        lost3 = big3 & (mass_q < 0.1 * mass_p)
        lrat = (mass_q.clamp_min(1e-6).log() - mass_p.clamp_min(1e-12).log()).abs()
        out['kl_by_cond'] = [round(float(v), 5) for v in kl_pq]
        out['logz_head_err_max'] = float((head - log_z).abs().max())
        splits = [('found', cov), ('missed', ~cov)]
        if cls is not None:   # the cell classes (cell_classes): same readouts per class
            splits += [(tag, cls[:n] == code) for code, tag in CELL_TAGS.items()]
        if anch is not None:   # worst KL over the anchored / unanchored rows
            a_ = anch[:n]
            out['kl_max_anch'] = float(kl_pq[a_].max()) if bool(a_.any()) else None
            out['kl_max_unanch'] = float(kl_pq[~a_].max()) if bool((~a_).any()) else None
        for tag, sel in splits:
            out[f'cov_lost_{tag}'] = int((lost3 & sel).sum())
            out[f'cov_of_{tag}'] = int((big3 & sel).sum())
            out[f'cov_lost_{tag}_by_cond'] = (lost3 & sel).sum(1).tolist()
            out[f'pop_err_{tag}'] = float(lrat[big2 & sel].max()) if bool((big2 & sel).any()) else None
            out[f'mass_err_{tag}'] = float(err[sel].mean()) if bool(sel.any()) else None
        out.update(self._thermal(xq, rep, mass_q, mass_p, lr - log_z[:, None], log_p))
        if roots is not None:   # starved-anchor readout (anchor_sensor)
            out.update(self._anchor_sensor(xq, n, S, roots))
        if c['strat_samples'] > 0:   # per-basin q_m / p_m, defensive-mixture estimate (no energy calls)
            # q_m = int q(x) resp_m(x) dx, estimated from K of q's eval draws plus K exact draws of p(.|m) as a 50/50
            # mixture proposal: weight q(x) resp_m(x) / (q(x)/2 + p(x|m)/2), p(x|m) = p(x) resp_m(x) / p_m. Every weight
            # is <= 2 q/(q + p(.|m)) <= 2, so the variance is finite however wide or narrow q is (the plain
            # E_{p(.|m)}[q/p] it replaces is heavy-tailed when q is wider than p). SE from the per-draw weights.
            K, M = int(c['strat_samples']), mass_p.shape[1]
            K = min(K, S)
            lpm_all = mass_p.clamp_min(1e-300).log()                            # [n, M]
            xqk = xq.view(n, S, -1)[:, :K].reshape(n * K, -1).double()
            rk = C.repeat_interleave(K, 0)
            lq_q = lq[:, :K]
            lp_q = (lr - log_z[:, None])[:, :K]
            lres_q = t.resp(xqk, rk).clamp_min(1e-300).log().view(n, K, M)
            lr_m = torch.zeros(n, M, dtype=torch.float64, device=self.dev)
            se_m = torch.zeros(n, M, dtype=torch.float64, device=self.dev)
            # core readout: the same estimate restricted to each basin's core, offsets within CORE_R of its centre in
            # units of its own per-row widths (sum_d (off_d / sig_md)^2 < CORE_R^2), over p's core mass p_m f_m (f_m
            # from the exact p(.|m) draws). A q draw far from every basin (haze) then counts in no basin -- with plain
            # resp it lands in whichever basin owns that region and one draw reads +ln(1/(K p_m)) on a tiny basin --
            # and is reported as its own share (core_haze = q's draws in no core).
            lrc_m = torch.zeros(n, M, dtype=torch.float64, device=self.dev)
            sec_m = torch.zeros(n, M, dtype=torch.float64, device=self.dev)
            fc_m = torch.zeros(n, M, dtype=torch.float64, device=self.dev)
            incore = torch.zeros(n, K, dtype=torch.bool, device=self.dev)
            R2 = 25.0   # CORE_R = 5
            L2 = math.log(2.0)
            for m in range(M):
                xm, _ = t.sample(rk, gen=self.gen, modes=torch.full((n * K,), m, dtype=torch.long, device=self.dev))
                lp_m = (t.log_r(xm, rk) - log_z.repeat_interleave(K)).view(n, K)
                lq_m = self._log_q(xm.float(), rk.float()).double().view(n, K)
                lres_m = t.resp(xm, rk).clamp_min(1e-300).log()[:, m].view(n, K)
                pm = lpm_all[:, m:m + 1]
                lwq = lq_q + lres_q[..., m] - torch.logaddexp(lq_q, lp_q + lres_q[..., m] - pm) + L2
                lwp = lq_m + lres_m - torch.logaddexp(lq_m, lp_m + lres_m - pm) + L2
                lw = torch.nan_to_num(torch.cat([lwq, lwp], 1), nan=-1e30, neginf=-1e30)
                lqm = lme(lw, 1)
                lr_m[:, m] = lqm - pm[:, 0]
                w = torch.exp(lw - lqm[:, None])
                se_m[:, m] = w.std(1) / math.sqrt(2 * K)                          # ~ SE of ln(q_m_hat)
                mm = torch.full((n * K,), m, dtype=torch.long, device=self.dev)
                sg = t.sig_of(mm, rk)
                cq = ((t.offsets(xqk, rk, mm) / sg) ** 2).sum(1).view(n, K) < R2
                cp = ((t.offsets(xm, rk, mm) / sg) ** 2).sum(1).view(n, K) < R2
                incore |= cq
                fm = cp.double().mean(1).clamp_min(1.0 / K)
                lwc = torch.where(torch.cat([cq, cp], 1), lw, torch.full_like(lw, -1e30))
                lqc = lme(lwc, 1)
                lrc_m[:, m] = lqc - pm[:, 0] - fm.log()
                fc_m[:, m] = fm
                wc = torch.exp(lwc - lqc[:, None])
                sec_m[:, m] = wc.std(1) / math.sqrt(2 * K)
            sm5 = mass_p < 0.05
            band = math.log(1.2) + 2 * se_m
            out['strat_max_lr'] = float(lr_m.abs().max())
            out['strat_max_lr_small'] = float(lr_m[sm5].abs().max()) if bool(sm5.any()) else None
            out['strat_lost_any'] = int((lr_m + 2 * se_m < math.log(0.1)).sum())
            out['strat_out12'] = int((lr_m.abs() > band).sum())                 # outside 1.2x beyond 2 SE
            out['strat_se_max'] = float(se_m.max())
            out['strat_lr'] = [[round(float(v), 4) for v in row] for row in lr_m[:4]]
            big3 = mass_p >= 1e-3   # basins scored by the core readout (p_m >= 0.1%)
            bandc = math.log(1.2) + 2 * sec_m
            out['strat_core_max_lr'] = float(lrc_m[big3].abs().max()) if bool(big3.any()) else None
            out['strat_core_out12'] = int(((lrc_m.abs() > bandc) & big3).sum())
            out['strat_core_lost'] = int(((lrc_m + 2 * sec_m < math.log(0.1)) & big3).sum())
            out['strat_core_se_max'] = float(sec_m[big3].max()) if bool(big3.any()) else None
            for tag, sel in splits:   # the core readout split by the prior (see above):
                # worst |ln q_m / p_m| over cells with p >= HIER_POP_MIN, and lost cells (p >= 1e-3, beyond 2 SE)
                s2 = sel & (mass_p >= self.HIER_POP_MIN)
                out[f'strat_core_max_lr_{tag}'] = float(lrc_m[s2].abs().max()) if bool(s2.any()) else None
                out[f'strat_core_lost_{tag}'] = int(((lrc_m + 2 * sec_m < math.log(0.1)) & big3 & sel).sum())
            out['strat_core_fmin'] = float(fc_m.min())
            out['strat_core_haze'] = float((~incore).double().mean())
            out['strat_core_lr'] = [[round(float(v), 4) for v in row] for row in lrc_m[:4]]
        # small-basin allocation: q's mass over p's on the modes holding < 1% and < 5% of p's mass (pooled over the
        # conditions), and q's shortfall on each condition's top mode
        for tag, th in (('small1', 0.01), ('small5', 0.05)):
            sm = mass_p < th
            out[f'{tag}_ratio'] = float(mass_q[sm].sum() / mass_p[sm].sum()) if bool(sm.any()) else None
        # top-mode shortfall, on conditions whose top mode holds >= 1.5 x the second's mass (else the top is arbitrary)
        top2 = mass_p.topk(min(2, mass_p.shape[1]), 1).values
        clear = top2[:, 0] >= 1.5 * top2[:, -1] if mass_p.shape[1] > 1 else torch.ones_like(top2[:, 0], dtype=torch.bool)
        top = mass_p.argmax(1, keepdim=True)
        out['top_deficit'] = (float((mass_p.gather(1, top) - mass_q.gather(1, top))[clear].mean())
                              if bool(clear.any()) else None)
        # rKL without q's far-excess draws (log q - log p > 20 nats): the part of KL(q||p) that is not the ghost tail
        lpq = lq - lr + log_z[:, None]
        ok = fin & (lpq <= 20)
        out['rkl_trim_med'] = q(torch.where(ok, lpq, torch.zeros_like(lpq)).sum(1) / ok.sum(1).clamp_min(1), 0.5)
        out['ghost_frac'] = float(((lpq > 20) & fin).float().mean())
        if X is not None:
            keep = cid < n
            xs, cs = X[keep], cid[keep]
            lp_s = t.log_r(xs.double(), C[cs]) - log_z[cs]
            res_s = self._log_q(xs, C[cs].float()).double() - lp_s
            lp_q = (lr - log_z[:, None])[fin]
            res_q = (lq - lr + log_z[:, None])[fin]
            for tag, lp, rs in (('q', lp_q, res_q), ('st', lp_s, res_s)):
                ok = torch.isfinite(rs)
                for a in (0.1, 0.5, 0.9):
                    out[f'{tag}_logp_p{int(a * 100)}'] = q(lp[ok], a)
                    out[f'{tag}_res_p{int(a * 100)}'] = q(rs[ok], a)
                out[f'{tag}_res_absmed'] = q(rs[ok].abs(), 0.5)
            out['st_logp_below_m10'] = float((lp_s < -10).float().mean())     # stored rows deep in the flanks
            # deficit sensor: core stored rows (log p within 5 nats of their condition's highest stored log p) where q
            # is short by more than a factor 10; it moves with lost modes, which q's own draws cannot show
            top = torch.full((n,), -math.inf, dtype=lp_s.dtype, device=self.dev).scatter_reduce(
                0, cs, lp_s, reduce='amax')
            core = (lp_s > top[cs] - 5) & torch.isfinite(res_s)
            out['st_core_deficit'] = float((res_s[core] < -2.3).float().mean()) if bool(core.any()) else None
            self._modes = {'q': mass_q, 'p': mass_p}
            k, m = 8, 128                                                      # parity sample: 8 conditions
            sel = torch.arange(min(k, n), device=self.dev)
            self._parity = {'q_logp': (lr - log_z[:, None])[sel, :m].flatten().tolist(),
                            'q_logq': lq[sel, :m].flatten().tolist(),
                            'q_cond': sel.repeat_interleave(min(m, S)).tolist(),
                            'st_logp': lp_s[cs < k].tolist(), 'st_logq': (res_s + lp_s)[cs < k].tolist(),
                            'st_cond': cs[cs < k].tolist()}
        return out

    # the owner's 'solved' criterion (2026-12-02): q covers every low-energy basin, with roughly thermal populations
    # between basins and inside each. Basins counted: p mass >= 1e-3 (within ~7 kT of the free energy).
    # the core temperature is a median: its sampling noise is ~ sqrt(5.4 / n) relative, ~7% at the 1000 draws asked
    THERMAL_P_MIN, THERMAL_Q_COUNT = 1e-3, 1000
    HIER_POP_MIN = 1e-2   # hierarchical targets: smallest group mass whose population error is judged (_thermal)

    @torch.no_grad()
    def _thermal(self, xq, rep, mass_q, mass_p, lp_q=None, lp_p=None):
        """Readouts from q's own eval draws, per condition, worst over conditions:
        cov_lost: basins (p mass >= 1e-3) where q holds < 0.1 x p's mass; cov_of: how many such basins;
        pop_err_kt: max |ln(q_m / p_m)| over them (nats = kT), q_m floored at 1e-6;
        temp_lo / temp_hi: the core in-basin temperature T_m,d = median_q(k_d^2 | m) / median(chi2_1), k = (x - mu_m)_d
        / sigma_m,d, draws assigned to their most responsible basin; 1 for a thermal basin; a median, so a thin far
        tail of q cannot move it (that tail is hot_mass). Min and max over basins q holds >= 200 draws of and over
        rows (basins with >= 1000 draws; fewer are too noisy to judge); temp_err = max |ln T|.
        hot_mass (with lp_q, lp_p [n, S]: log p of q's and of p's eval draws): the share of q's draws above p's 99.9th
        energy percentile, i.e. log p below the 0.1% quantile of p's own draws (0.001 for a thermal q).
        Hierarchical target (target.hier): the same coverage and population readouts per major basin ('_major') and
        per metastable basin ('_meta') from the summed component masses (coverage over basins of mass >= THERMAL_P_MIN,
        population error over those >= HIER_POP_MIN: a basin of mass 1e-3 gets ~16 of 16k eval draws, so its ratio
        would be noise, ~0.25 kT per basin); and each draw's basin for the temperature is
        DRAWN from its responsibilities p(m | x) instead of taken as the most responsible one: nested components
        overlap, and the hardest assignment then cuts every basin's tails (exact draws would read cold), while a drawn
        label makes (x, m) an exact joint draw when x ~ p, so k_d is exactly standard normal and T reads 1. With many
        basins x many axes the min / max over every (basin, axis) cell is mostly noise (~7% per cell at 1000 draws), so
        the hierarchical readout pools: one T per basin (k^2 over all its axes) and one per stiffness rank (axis k is
        the k-th stiffest in every basin; k^2 over every basin's draws), temp_lo / temp_hi over both sets."""
        t, n = self.t, mass_q.shape[0]
        big = mass_p >= self.THERMAL_P_MIN
        lr = (mass_q.clamp_min(1e-6).log() - mass_p.clamp_min(1e-12).log()).abs()
        out = {'cov_lost': int((big & (mass_q < 0.1 * mass_p)).sum()), 'cov_of': int(big.sum()),
               'pop_err_kt': float(lr[big].max()) if bool(big.any()) else None}
        hier = getattr(t, 'hier', None) is not None
        if hier:
            gk = getattr(t, 'groups_k', None)   # own basins: each condition's own group ids
            for lvl, gid in t.groups.items():
                if gk is None:
                    oh = torch.nn.functional.one_hot(gid, int(gid.max()) + 1).to(mass_p.dtype)   # [M, G]
                    gq, gp = mass_q @ oh, mass_p @ oh
                else:
                    gn = gk[lvl][t.cond_index(rep[::rep.shape[0] // n])]                     # [n, M]
                    oh = torch.nn.functional.one_hot(gn, int(gk[lvl].max()) + 1).to(mass_p.dtype)   # [n, M, G]
                    gq, gp = torch.einsum('nm,nmg->ng', mass_q, oh), torch.einsum('nm,nmg->ng', mass_p, oh)
                bg = gp >= self.THERMAL_P_MIN
                bp = gp >= self.HIER_POP_MIN   # population judged where the eval draws can resolve it
                gl = (gq.clamp_min(1e-6).log() - gp.clamp_min(1e-12).log()).abs()
                out.update({f'cov_lost_{lvl}': int((bg & (gq < 0.1 * gp)).sum()), f'cov_of_{lvl}': int(bg.sum()),
                            f'pop_err_kt_{lvl}': float(gl[bp].max()) if bool(bp.any()) else None})
        S = xq.shape[0] // n
        cond = torch.arange(n, device=xq.device).repeat_interleave(S)

        x = xq.double()
        resp = t.resp(x, rep)
        if hier:   # drawn label (fixed seed: the readout is a deterministic function of the draws)
            bad = ~torch.isfinite(resp).all(-1, keepdim=True)                # a non-finite draw: any label (its k^2
            pr = torch.where(bad, torch.ones_like(resp), resp)                 # is non-finite, as on the argmax path)
            m = torch.multinomial(pr, 1, generator=torch.Generator(device=resp.device).manual_seed(0)).squeeze(-1)
        else:
            m = resp.argmax(-1)                                                # [nS] hardest basin
        k2 = (t.offsets(x, rep, m) / t.sig_of(m, rep)) ** 2                    # [nS, N] (wrapped)
        Ts = []
        if hier:
            for ci in range(n):
                rows = []
                for mi in range(mass_p.shape[1]):
                    sel = (cond == ci) & (m == mi)
                    if bool(big[ci, mi]) and int(sel.sum()) >= self.THERMAL_Q_COUNT:
                        Ts.append((k2[sel].flatten().median() / 0.454936423119573).view(1))   # per basin
                        rows.append(sel)
                if rows:
                    sel = torch.stack(rows).any(0)
                    Ts.append(k2[sel].median(0).values / 0.454936423119573)   # per stiffness rank
        for ci in (range(n) if not hier else ()):
            for mi in range(mass_p.shape[1]):
                if not bool(big[ci, mi]):
                    continue
                sel = (cond == ci) & (m == mi)
                if int(sel.sum()) >= self.THERMAL_Q_COUNT:
                    Ts.append(k2[sel].median(0).values / 0.454936423119573)   # median of chi2_1
        if Ts:
            Tk = torch.cat([v.flatten() for v in Ts])
            out.update({'temp_lo': float(Tk.min()), 'temp_hi': float(Tk.max()), 'temp_err': float(Tk.log().abs().max())})
        else:
            out.update({'temp_lo': None, 'temp_hi': None, 'temp_err': None})
        if lp_q is not None and lp_p is not None:
            thr = torch.quantile(lp_p.float(), 1e-3, dim=1, keepdim=True).double()   # [n, 1]
            lq = torch.where(torch.isfinite(lp_q), lp_q, torch.full_like(lp_q, -1e30))
            out['hot_mass'] = float((lq < thr).double().mean(1).max())
        else:
            out['hot_mass'] = None
        return out

    @torch.no_grad()
    def _width(self, x, c, m, r, n, lost):
        """q's within-mode width per row, read from exact draws of p: with q a Gaussian of width s_d on row d about the
        right centre, r = log q - log p = const - sum_d (k_d^2 / 2)(sigma^2 / s_d^2 - 1), k_d = (x - mu_m)_d / sigma.
        Regress r on k_d^2 within each (condition, generating mode) group (the group mean absorbs mass and level
        error), so s_d / sigma = (1 - 2 slope_d)^(-1/2). Groups whose mode q has lost (lost [n, M]: q mass < 0.1 x p's)
        or with < 8 draws are left out; r is clipped to +-30 nats after demeaning. A Gaussian is only a summary: a
        narrow core with heavy tails reads near 1, so width_r2 (the fit's R^2) and the residual by radius say whether
        it fits. width_kl is the width-implied KL(p||q), sum_d [ln t + 1/(2 t^2) - 1/2] (compare within_kl). Radius
        bins: k^2 = |k|^2 at the 0, 25, 50, 75, 95, 99% quantiles of chi2_N (exact draws fill them 25/25/25/20/4/1%)."""
        t, M, N = self.t, self.cfg['M'], self.cfg['N']
        none = {'width_t_med': None, 'width_t': None, 'width_kl': None, 'width_r2': None, 'width_res_bins': None,
                'width_kept': 0.0}
        k2 = (t.offsets(x, c, m) / t.sig_of(m, c)) ** 2                         # [nS, N] (per-mode, per-row widths)
        S = x.shape[0] // n
        cond = torch.arange(n, device=self.dev).repeat_interleave(S)
        g = cond * M + m
        G = n * M
        rr = r.to(torch.float64)
        keep = ~lost[cond, m] & torch.isfinite(rr)
        if int(keep.sum()) < 64:
            return none
        g, rr, k2 = g[keep], rr[keep], k2[keep]
        cnt = torch.zeros(G, dtype=torch.float64, device=self.dev).index_add_(0, g, torch.ones_like(rr))
        ok = cnt[g] >= 8
        g, rr, k2 = g[ok], rr[ok], k2[ok]
        if g.numel() < 64:
            return none
        cnt = cnt.clamp_min(1)
        y = rr - (torch.zeros(G, dtype=torch.float64, device=self.dev).index_add_(0, g, rr) / cnt)[g]
        y = y.clamp(-30.0, 30.0)
        aniso = getattr(t, 'aniso', 1.0) != 1.0
        if aniso:   # stretched basins: one width per class (each draw's basin's stiff rows, its soft rows), not per
            # row index (a row is stiff in some basins and soft in others)
            stiff = (t.sig_of(m, c) < t.sigma)[keep][ok]
            k2 = torch.stack([(k2 * stiff).sum(1), (k2 * ~stiff).sum(1)], 1)
        D = k2.shape[1]
        X = k2 - (torch.zeros(G, D, dtype=torch.float64, device=self.dev).index_add_(0, g, k2) / cnt[:, None])[g]
        slope = torch.linalg.lstsq(X, y[:, None]).solution.squeeze(-1)          # [D]
        r2 = float(1.0 - ((y - X @ slope) ** 2).sum() / (y ** 2).sum().clamp_min(1e-12))
        a = 1.0 - 2.0 * slope
        tt = torch.where(a > 0, a.clamp_min(1e-12) ** -0.5, torch.full_like(a, float('inf')))
        mult = (N / 2.0) if aniso else 1.0   # rows per class
        wkl = float(mult * (torch.log(tt) + 0.5 / tt ** 2 - 0.5).sum()) if bool(torch.isfinite(tt).all()) else None
        kk = k2.sum(1)
        edges = [0.0] + [float(v) for v in self._chi2_quantiles(N, (0.25, 0.5, 0.75, 0.95, 0.99))] + [float('inf')]
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (kk >= lo) & (kk < hi)
            bins.append(round(float(y[s].mean()), 3) if int(s.sum()) >= 16 else None)
        tmed = float(torch.exp(torch.log(tt).mean())) if aniso else float(tt.median())   # aniso: geometric mean
        return {'width_t_med': tmed, 'width_t': [round(float(v), 3) for v in tt], 'width_kl': wkl,
                'width_r2': r2, 'width_res_bins': bins, 'width_kept': float(g.numel() / max(r.numel(), 1))}

    @staticmethod
    def _chi2_quantiles(N, ps):
        """Quantiles of chi-square with N degrees of freedom (scipy-free: bisection on the regularised gamma CDF)."""
        out = []
        k = torch.tensor(N / 2.0, dtype=torch.float64)
        for p in ps:
            lo, hi = 0.0, 10.0 * N + 100.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if float(torch.special.gammainc(k, torch.tensor(mid / 2.0, dtype=torch.float64))) < p:
                    lo = mid
                else:
                    hi = mid
            out.append(0.5 * (lo + hi))
        return out

    @torch.no_grad()
    def stored_stats(self):
        """TB's own stored rows (self.Xtb) scored on the training conditions: residual log q - log p quantiles, where
        they sit in p, the core deficit (as st_core_deficit), and each condition's mean (log p - log q) over its rows
        (self._st_off, the offset center 'exact_nolift' adds to log Z)."""
        t, C = self.t, self.C
        xs, cs = self.Xtb, self.cidtb
        log_z = t.log_z(C)
        lp = t.log_r(xs.double(), C[cs]) - log_z[cs]
        res = self._log_q(xs, C[cs].float()).double() - lp
        ok = torch.isfinite(res)
        nC = C.shape[0]
        cnt = torch.zeros(nC, dtype=torch.float64, device=self.dev).index_add_(0, cs[ok], torch.ones_like(res[ok]))
        off = torch.zeros(nC, dtype=torch.float64, device=self.dev).index_add_(0, cs[ok], -res[ok].clamp(-50, 50))
        self._st_off = (off / cnt.clamp_min(1)).float()
        q = lambda v, a: float(torch.quantile(v.float(), a)) if v.numel() else math.nan   # no finite values: NaN
        top = torch.full((nC,), -math.inf, dtype=lp.dtype, device=self.dev).scatter_reduce(0, cs, lp, reduce='amax')
        core = (lp > top[cs] - 5) & ok
        return {'tst_res_p10': q(res[ok], 0.1), 'tst_res_p50': q(res[ok], 0.5), 'tst_res_p90': q(res[ok], 0.9),
                'tst_logp_p10': q(lp[ok], 0.1), 'tst_logp_p50': q(lp[ok], 0.5), 'tst_logp_p90': q(lp[ok], 0.9),
                'tst_core_deficit': float((res[core] < -2.3).float().mean()) if bool(core.any()) else None,
                'tst_off_mean': float(self._st_off.mean())}

    def record(self, extra):
        """One evaluation (_record). eval_iso: on its own random streams, seeded by the step (p's draws: a fresh
        generator in place of self.gen; q's draws and anything else on the global RNG: forked and restored), so the
        training streams come out exactly as they went in."""
        t_ = time.time()
        try:
            return self._record_iso(extra)
        finally:
            self._eval_s = getattr(self, '_eval_s', 0.0) + time.time() - t_

    def _record_iso(self, extra):
        if not int(self.cfg['eval_iso']):
            return self._record(extra)
        g_train = self.gen
        self.gen = torch.Generator(device=self.dev).manual_seed(900_000 + self.step)
        devs = [self.dev.index if self.dev.index is not None else torch.cuda.current_device()] \
            if self.dev.type == 'cuda' else []
        try:
            with torch.random.fork_rng(devices=devs):
                torch.manual_seed(800_000 + self.step)
                return self._record(extra)
        finally:
            self.gen = g_train

    @torch.no_grad()
    def _kl_p(self, S, seed, chunk=32768):
        """KL(p||q) = E_p[log p - log q] on S exact draws of p per eval condition (generator seeded `seed`, drawn in
        chunks), median over the eval conditions, with its standard error (the conditions' median of sd / sqrt S).
        Touches no training stream. Its time counts as evaluation time (summary time_split)."""
        t_ = time.time()
        try:
            return self._kl_p_inner(S, seed, chunk)
        finally:
            self._eval_s = getattr(self, '_eval_s', 0.0) + time.time() - t_

    @torch.no_grad()
    def _kl_p_inner(self, S, seed, chunk):
        c = self.cfg
        n = min(self.C.shape[0], c['eval_conds'])
        C = self.C[:n]
        log_z = self.t.log_z(C)
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        s1 = torch.zeros(n, dtype=torch.float64, device=self.dev)
        s2 = torch.zeros_like(s1)
        done = 0
        while done < S:
            k = min(chunk, S - done)
            rep = C.repeat_interleave(k, 0)
            xp, _ = self.t.sample(rep, gen=g)
            d = (self.t.log_r(xp, rep) - log_z.repeat_interleave(k)
                 - self._log_q(xp.float(), rep.float()).double()).view(n, k)
            s1 += d.sum(1)
            s2 += (d * d).sum(1)
            done += k
        m = s1 / S
        se = ((s2 / S - m * m).clamp_min(0) / S).sqrt()
        self._kl_p_by_cond = ([round(float(v), 6) for v in m], [round(float(v), 6) for v in se])   # per condition
        return float(m.median()), float(se.median())

    def _record(self, extra):
        c = self.cfg
        wall = time.time() - self.t0
        rec = {'phase': self.phase, 'step': self.step, 'wall_s': round(wall, 2), **extra}
        self.flow.eval()
        self._parity = None
        rec['train'] = self.evaluate(self.C, self.cov, self.X, self.cid, self.cls, self.anch,
                                     roots=self._anchor_roots(True))
        rec['train'].update(getattr(self, '_quick', None) or {})   # the extra KL readouts (run_tb, same eval step)
        self._quick = None
        if getattr(self, 'Xtb', None) is not None:
            rec['train'].update(self.stored_stats())
        rec['train'].update(self.overfit_stats())
        rec['train'].update(self._forget_stats())   # forget_probes: readout only
        rec['train'].update(self._mlew_stats())   # mle_watch: readout only
        rec['train'].update(self._lp_stats())   # lineprobe: readout only
        rec['train'].update(self._sd_stats())   # store_diag: readout only
        if getattr(self, '_eval_hook', None) is not None:   # ovf_target: the refresh controller reads this eval's ovf_tb_ho
            rec.update(self._eval_hook(rec['train']))
        rec['train']['score_err'] = self.score_err()
        rec['train'].update(self._force_axis_stats())
        rec['train'].update(self.smooth_stats())
        if self._parity is not None:     # parity.jsonl: one line per eval (training conditions)
            self.parity.write(json.dumps({'phase': self.phase, 'step': self.step, **{
                k: [round(v, 3) for v in vs] if 'cond' not in k else vs for k, vs in self._parity.items()}}) + '\n')
            # per_mode.jsonl: each training condition's mode masses under q and p [n_cond, M], and its anchor counts
            self.per_mode.write(json.dumps({'phase': self.phase, 'step': self.step,
                                            'q': [[round(v, 4) for v in r] for r in self._modes['q'].tolist()],
                                            'p': [[round(v, 4) for v in r] for r in self._modes['p'].tolist()],
                                            'anchors': self.ancnt[:self._modes['q'].shape[0]].tolist()}) + '\n')
        if int(c['eval_held']):
            rec['held'] = self.evaluate(self.Ch, self.covh, self.Xh, self.cidh, self.cls_h, self.anch_h,
                                        roots=self._anchor_roots(False))
        else:   # eval_held 0: no held-out evaluation; 'held' repeats 'train' so every reader keeps working
            rec['held'], rec['held_is_train'] = rec['train'], True
        self.flow.train()
        for k in ('train', 'held'):          # first eval with median KL(p||q) below each bar: '<set>' kl_bar, '<set>_loose'
            for key, bar in ((k, c['kl_bar']), (k + '_loose', c['kl_bar_loose'])):
                if key not in self.first_bar and rec[k]['kl_med'] < bar:
                    self.first_bar[key] = {'step': self.step, 'phase': self.phase, 'wall_s': round(wall, 2)}
        self.records.append(rec)
        with open(os.path.join(self.out, 'metrics.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + '\n')
        tr, he = rec['train'], rec['held']
        print(f"[{self.phase} {self.step:5d} {wall:6.1f}s] KL(p||q) med train {tr['kl_med']:.4f} held "
              f"{he['kl_med']:.4f} | logZ err IS {tr['logz_is_err']:.3f} head {tr['logz_head_err']:.3f} | "
              f"lost {tr['lost_modes']}/{tr['big_modes']} | {extra}", flush=True)

    def out_of_time(self):
        return time.time() - self.t0 > 60.0 * self.cfg['max_minutes']

    # ---------------------------------------------------------------- MLE
    @torch.no_grad()
    def held_nll(self):
        return float(-self._log_q(self.Xh, self.Ch[self.cidh].float()).mean())

    @torch.no_grad()
    def _quantile_start(self, h_min, n=50000, G=4096, b=0.125, a=0.05):
        """The first block's splines from data: per live row, knots at the quantiles of the row's marginal raised to b
        and mixed with a uniform share a (so each basin and each gap gets bins), heights = the data's mass between
        knots, the circular seam turned to the emptiest point; set as a per-row bias on the conditioner's output."""
        from energies.prior_flow import _MIN_BIN, _SOFTPLUS_ONE
        from models.spline_flow import _wrap
        f = self.flow.flow
        blk = f.blocks[0]
        K = int(blk.n_bins)
        ci = torch.randint(0, self.C.shape[0], (n,), device=self.dev, generator=self.gen)
        x, _ = self.t.sample(self.C[ci], gen=self.gen)
        x = x[:, self.flow.live_idx].to(f.mu.dtype)
        z = torch.where(f.is_wrap, _wrap(x), (x - f.mu) / f.sd).clamp(-1.0, 1.0).cpu().numpy()
        edges = np.linspace(-1.0, 1.0, G + 1)
        xg, dx = 0.5 * (edges[1:] + edges[:-1]), 2.0 / G
        kern = np.exp(-0.5 * (np.arange(-8, 9) / 2.0) ** 2)
        kern /= kern.sum()
        bias = torch.zeros(blk.made.d, blk.made.n_params, dtype=torch.float64)
        head = blk.made.head.bias.detach().double().cpu()
        for i in range(blk.made.d):
            circ = bool(f.is_wrap[i])
            if not (circ or bool(blk.is_bounded[i])):   # standardised linear rows have tails: left at identity
                continue
            p = np.histogram(z[:, i], bins=edges)[0].astype(np.float64)
            p = (np.convolve(np.concatenate([p[-8:], p, p[:8]]), kern, 'valid') if circ else
                 np.convolve(p, kern, 'same')) + 1e-12
            p /= p.sum() * dx
            s, zg, pz = 0.0, xg, p
            if circ:   # the seam (a fixed knot at +-1) moved to the emptiest point: z' = wrap(z + s)
                s = 1.0 - float(xg[np.argmin(p)])
                zg = xg + s - 2.0 * np.round((xg + s) / 2.0)
                o = np.argsort(zg)
                zg, pz = zg[o], pz[o]
            ze = np.concatenate([[-1.0], zg + dx / 2])
            cz = np.concatenate([[0.0], np.cumsum(pz * dx)])
            cz /= cz[-1]
            pb = pz ** b
            pb = (1 - a) * pb / (pb.sum() * dx) + a / 2.0
            cb = np.concatenate([[0.0], np.cumsum(pb * dx)])
            cb /= cb[-1]
            xk = np.interp(np.linspace(0, 1, K + 1), cb, ze)
            xk[0], xk[-1] = -1.0, 1.0
            xk = np.maximum.accumulate(xk)
            w, h = np.diff(xk) / 2.0, np.diff(np.interp(xk, ze, cz))
            lo_w, lo_h = _MIN_BIN, (_MIN_BIN if h_min is None else h_min)
            w, h = np.maximum(w, lo_w * 1.0001), np.maximum(h, lo_h * 1.5)
            w, h = w / w.sum(), h / h.sum()
            aw, ah = np.log(np.maximum(w - lo_w, 1e-300)), np.log(np.maximum(h - lo_h, 1e-300))
            aw, ah = np.maximum(aw - aw.max(), -700.0), np.maximum(ah - ah.max(), -700.0)
            th = np.concatenate([aw, ah, np.full(K, _SOFTPLUS_ONE), [s if circ else 0.0]])
            bias[i] = torch.tensor(th) - head
        blk.made.set_row_bias(bias)

    def run_mle(self):
        c = self.cfg
        okw = dict(lr=c['mle_lr'], betas=(0.9, float(c['adam_b2'])))
        opt = (torch.optim.AdamW(self.flow_params, weight_decay=float(c['weight_decay']), **okw) if c['weight_decay'] > 0
               else torch.optim.Adam(self.flow_params, **okw))
        dec = int(c['mle_decay_steps'])
        seg = (schedule(c['mle_lr'], c['mle_ramp'], c['lr_from'], hold_steps=max(c['mle_max'] - c['mle_ramp'] - dec, 0),
                        decay_steps=dec, lr_end=c['mle_lr_end']) if dec else schedule(c['mle_lr'], c['mle_ramp'], c['lr_from']))
        Cf = self.C.float()
        best, since, nll = math.inf, 0, None
        ema_b = float(c['mle_ema'])
        ema = [p.detach().clone() for p in self.flow_params] if ema_b > 0 else None
        self.mle_ema = ema

        def swapped(fn):   # run fn with the averaged weights in place, then put the raw ones back
            if ema is None:
                return fn()
            raw = [p.detach().clone() for p in self.flow_params]
            with torch.no_grad():
                for p, e in zip(self.flow_params, ema):
                    p.copy_(e)
            try:
                return fn()
            finally:
                with torch.no_grad():
                    for p, r in zip(self.flow_params, raw):
                        p.copy_(r)
        if c['mle_live']:
            if c['mle_rows'] != 'centres':
                raise ValueError("mle_live needs mle_rows 'centres' (fresh kicks of the basin minima)")
            live_c, live_m, live_x = self._centres(self.C, self.cov)   # one entry per centre: equal draws per centre
        for s in range(c['mle_max']):
            mult = lr_schedule_value(seg, s)[0]
            for g in opt.param_groups:
                g['lr'] = c['mle_lr'] * mult
            # jump_w: the batch's own forward also yields its splines' knot jumps (no extra pass)
            with (_PF.collect_knot_jumps() if float(c['jump_w']) > 0 else contextlib.nullcontext()) as jl:
                if c['mle_fresh']:   # unlimited data: fresh exact draws, kicked like the anchors
                    ci = torch.randint(0, self.C.shape[0], (c['mle_batch'],), device=self.dev, generator=self.gen)
                    x, mx = self.t.sample(self.C[ci], gen=self.gen)
                    x = self.kick_rows(x, c['kick_law'], c['noise'], c['kick_lo'], c['kick_hi'], self.gen, modes=mx,
                                       conds=self.C[ci])
                    loss = -self.flow.log_prob(x.float(), Cf[ci]).mean()
                    fx, fc = x, ci
                elif c['mle_live']:   # fresh kicks of the minima every step (no fixed store)
                    j = torch.randint(0, live_c.shape[0], (c['mle_batch'],), device=self.dev, generator=self.gen)
                    x = self.kick_rows(live_x[j], c['kick_law'], c['noise'], c['kick_lo'], c['kick_hi'], self.gen,
                                       modes=live_m[j], conds=self.C[live_c[j]])
                    loss = -self.flow.log_prob(x.float(), Cf[live_c[j]]).mean()
                    fx, fc = x, live_c[j]
                else:
                    i = torch.randint(0, self.X.shape[0], (c['mle_batch'],), device=self.dev, generator=self.gen)
                    loss = -self.flow.log_prob(self.X[i], Cf[self.cid[i]]).mean()
                    fx, fc = self.X[i], self.cid[i]
            if jl is not None:
                loss = loss + float(c['jump_w']) * self._jump_pen(jl)
            if c['force_w_mle'] > 0:
                fl, self._force_r = self._force_loss(fx, fc, c['force_n'])
                loss = loss + c['force_w_mle'] * self._anneal(c['force_anneal'], s, c['mle_max']) * fl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if c['grad_clip'] > 0:
                torch.nn.utils.clip_grad_norm_(self.flow_params, float(c['grad_clip']))
            opt.step()
            if ema is not None:
                b = min(ema_b, (1.0 + s) / (10.0 + s))
                with torch.no_grad():
                    for p, e in zip(self.flow_params, ema):
                        e.mul_(b).add_(p.detach(), alpha=1.0 - b)
            self.step += 1
            self.trace_line(loss, c['mle_lr'] * mult)
            if self.step % c['mle_eval_every'] == 0:
                nll = swapped(self.held_nll)
                if nll < best - c['mle_tol']:
                    best, since = nll, 0
                else:
                    since += 1
            if self.step % c['eval_every'] == 0:
                swapped(lambda: self.record({'loss': loss.item(), 'held_nll': nll, 'lr': c['mle_lr'] * mult,
                                             **({'force_r': self._force_r} if c['force_w_mle'] > 0 else {})}))
            if (not dec and self.step >= c['mle_min'] and since >= c['mle_patience']) or self.out_of_time():
                break
        self.mle_steps = self.step
        self.mle_opt = opt
        self.mle_lr_end = c['mle_lr'] * mult
        self.mle_trigger = ('patience' if not dec and since >= c['mle_patience'] else
                            ('time' if self.out_of_time() else 'mle_max'))
        swapped(lambda: self.record({'loss': loss.item(), 'held_nll': self.held_nll(), 'event': 'mle_end:' + self.mle_trigger}))

    # ---------------------------------------------------------------- TB
    @staticmethod
    def _count(idx, n):
        """torch.bincount(idx, minlength=n) for 0 <= idx < n, without its host sync (bincount reads idx's maximum)."""
        return torch.zeros(n, dtype=torch.long, device=idx.device).index_add_(0, idx, torch.ones_like(idx))

    @staticmethod
    def _host(v):
        """A list of per-step readouts (device scalars of one dtype, or host floats) as host floats, one sync."""
        if v and all(torch.is_tensor(x) for x in v):
            return torch.stack(v).tolist()
        return [float(x) for x in v]

    def _mest_graphed(self, uf, ub, gb, kf, kb):
        """_mest replayed from a CUDA graph captured once per (shapes, knees): the same kernels, so the same result
        bit for bit, at one launch instead of ~600 (60 bisection steps of ~10 small kernels each). CPU: _mest."""
        if uf.device.type != 'cuda':
            return self._mest(uf, ub, gb, kf, kb)
        key = (tuple(uf.shape), tuple(ub.shape), float(kf), float(kb))
        cache = self.__dict__.setdefault('_mest_graphs', {})
        if key not in cache:
            sx = (uf.clone(), ub.clone(), gb.clone())
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):   # warm-up off the capture (allocator, kernel load), as torch.cuda.graph asks
                for _ in range(2):
                    self._mest(*sx, kf, kb)
            torch.cuda.current_stream().wait_stream(st)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = self._mest(*sx, kf, kb)
            cache[key] = (g, sx, out)
        g, sx, out = cache[key]
        for s_, x_ in zip(sx, (uf, ub, gb)):
            s_.copy_(x_)
        g.replay()
        return out.clone()

    def _mest(self, uf, ub, gb, kf, kb, iters=60, wf=None):
        """[B] the Huber M-estimate per group: the root in L of sum_f clamp(uf - L, +-kf) + sum_b clamp(ub - L, +-kb),
        which is monotone decreasing in L; bisection on [min u - k, max u + k] (60 halvings). wf [B, nf]: weights on
        the forward rows (weighted replay draws: the level they imply is the one the uniform draw would give)."""
        B = uf.shape[0]
        z = torch.zeros(B, dtype=torch.float64, device=uf.device)
        k = max(kf, kb)
        lo = torch.minimum(uf.min(1).values, z.clone().fill_(float('inf')).scatter_reduce(0, gb, ub, 'amin')) - k
        hi = torch.maximum(uf.max(1).values, z.clone().fill_(-float('inf')).scatter_reduce(0, gb, ub, 'amax')) + k
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            cf_ = (uf - mid[:, None]).clamp(-kf, kf)
            psi = (cf_ if wf is None else wf * cf_).sum(1) + z.index_add(0, gb, (ub - mid[gb]).clamp(-kb, kb))
            lo, hi = torch.where(psi > 0, mid, lo), torch.where(psi > 0, hi, mid)
        return 0.5 * (lo + hi)

    def _fresh_level(self, L, ci, live):
        """The level's forward part from fresh draws only (owner rule 2026-12-09), for a per-step level under replay:
        a live step caches each condition's level L [B] and returns it; a replay step returns the cached level of
        conditions ci (one with no live level yet keeps this step's L; forced-live steps make that rare). On device,
        no host sync."""
        if live:
            self._lvl_cache[ci] = L
            return L
        Lc = self._lvl_cache[ci]
        return torch.where(torch.isfinite(Lc), Lc, L)

    def _knees(self, uf, ub, L, gb):
        """(fresh knee, stored knee) for the own-level pooled loss: beta_fwd (or beta) and beta, or with knee_mad > 0
        knee_mad x 1.4826 x median |u - L| per side (floored at 0.1 nat). uf [B, nf], ub [n_b], L [B]."""
        c = self.cfg
        if c['knee_mad'] <= 0:
            return (c['beta_fwd'] if c['beta_fwd'] > 0 else c['beta']), c['beta']
        sf = float((uf - L[:, None]).abs().median()) * 1.4826
        sb = float((ub - L[gb]).abs().median()) * 1.4826 if ub.numel() else sf
        kf = max(c['knee_mad'] * sf, 0.1)
        if c['knee_side'] == 'fresh':   # MAD knee on the fresh side only; the stored side keeps beta (its pull on
            return kf, c['beta']        # thinly held basins is the restoring force)
        return kf, max(c['knee_mad'] * sb, 0.1)

    # grad_probe accumulator columns (one row per metric: 0 raw Euclidean, 1 the optimiser's preconditioned metric)
    GP_COLS = ('n', 'c', 's_r', 's_c', 's_s', 'n_r', 'n_ab', 'n_a', 'n_b', 'c2', 's_r2', 's_c2', 's_rc', 's_cc', 'tr')

    @staticmethod
    def _gp_whiten(opt, grads, params):
        """grads (one tensor per parameter of params) in the optimiser's metric: rotated into SOAP's eigenbasis (Q_L^T
        G Q_R, its own _rot) and divided by sqrt(sqrt(v / bc2) + eps), v = its exp_avg_sq there, so a dot product of two
        whitened vectors is <x, y>_P = sum rot(x) rot(y) / (sqrt(v / bc2) + eps); with Adam, the same with no rotation.
        A flat float64 vector, or None before the optimiser's first update (no second moment yet). Read only."""
        g0 = opt.param_groups[0]
        b2, eps = g0['betas'][1], g0['eps']
        out = []
        if hasattr(opt, 'groups') and hasattr(opt, '_rot'):   # the batched SOAP (soap.py)
            if opt.groups is None or opt.t < 1:
                return None
            bc2 = 1.0 - b2 ** opt.t
            gi = {id(p): x for p, x in zip(params, grads)}
            for G in opt.groups:   # (a parameter in no group is never updated: it has no metric, left out)
                X = torch.stack([gi[id(p)].reshape(G['n'], G['m']).float() for p in G['params']])
                d = ((G['exp_avg_sq'] / bc2).sqrt() + eps).sqrt()
                out.append((opt._rot(G, X) / d).reshape(-1).double())
            return torch.cat(out)
        for p, x in zip(params, grads):   # Adam / AdamW
            st = opt.state.get(p)
            if not st or 'exp_avg_sq' not in st:
                return None
            t = float(st['step'])
            if t < 1:
                return None
            d = ((st['exp_avg_sq'] / (1.0 - b2 ** t)).sqrt() + eps).sqrt()
            out.append((x / d).reshape(-1).double())
        return torch.cat(out)

    def _grad_probe(self, opt, ci, xf, lr_f, ri, xb, cb, lr_b, gb, Lp):
        """grad_probe (logging only): what a replay step's gradient is worth against a fresh step's, at zero energy
        calls. Each vector is the Huber TB term's gradient over the flow weights, sum_i psi_i grad log q(x_i) / n with
        psi_i = clamp(L - u_i, +-knee), u = log R - log q, psi detached, taken with torch.autograd.grad in passes of
        their own under the current weights (.grad, the training streams and the step are untouched). L = Lp, each
        condition's level from its PREVIOUS live step (independent of this step's draws; a condition with none yet is
        left out). Fresh: each condition's draws split in thirds a, b, c (knee beta_fwd, or beta), each third's psi
        centred on the mean psi of the condition's other two thirds (a REINFORCE baseline: E_q[const grad log q] = 0, so
        the expectation is unchanged and the clipped constant's noise removed). Replay r: the replay sensor's uniform
        store rows (drawn before this step's draws were admitted), a third's worth per condition, stored log R and log q
        now, knee kf, NOT centred (on old draws the mean pull is real gradient). Stored s: this step's stored rows, knee
        beta, not centred. Per step it adds, raw and in the optimiser's metric (_gp_whiten), with g_ab = (g_a + g_b)/2:
        c = <g_a, g_b> (unbiased for |G|^2), s_r = <g_r, g_ab>, s_c = <g_c, g_ab> (the null test), s_s = <g_s, g_ab>,
        |g_r|^2, |g_ab|^2, |g_a|^2, |g_b|^2, the squares and cross products the standard errors need, and
        tr = n_part (|g_a|^2 + |g_b|^2)/2 - n_part c (the per-row gradient noise trace); device sums, no host sync."""
        c = self.cfg
        kf, kb = (c['beta_fwd'] if c['beta_fwd'] > 0 else c['beta']), c['beta']
        B, nf = ci.shape[0], c['fwd_per_cond']
        m = nf // 3
        ok = torch.isfinite(Lp)
        okf = ok.float()
        Lz = torch.where(ok, Lp, torch.zeros_like(Lp)).float()
        n_part = okf.sum() * m
        xv, lrv = xf.reshape(B, nf, -1), lr_f.reshape(B, nf)
        Cm = self.C[ci].float().repeat_interleave(m, 0)
        params = self.flow_params

        def grad_of(lq, w):
            gs = torch.autograd.grad(lq, params, grad_outputs=w.detach().to(lq.dtype), allow_unused=True)
            return [torch.zeros_like(p) if g is None else g for p, g in zip(params, gs)]

        lqs, psis = [], []
        for j in range(3):   # the three fresh thirds, each its own pass (graphs kept for their backward)
            x_ = xv[:, j * m:(j + 1) * m].reshape(B * m, -1)
            lq = self.flow.log_prob(x_, Cm)
            lqs.append(lq)
            psis.append((Lz[:, None] - (lrv[:, j * m:(j + 1) * m] - lq.detach().view(B, m))).clamp(-kf, kf))
        tot = sum(p.sum(1) for p in psis)   # [B]
        den = n_part.clamp_min(1)
        G = []
        for lq, psi in zip(lqs, psis):
            base = (tot - psi.sum(1)) / (2 * m)   # each condition's mean psi over its other two thirds
            G.append(grad_of(lq, ((psi - base[:, None]) * okf[:, None] / den).reshape(-1)))
        rb = self._rb
        rv = ri.reshape(B, nf)[:, :m].reshape(-1)
        lqr = self.flow.log_prob(rb['x'][rv], self.C[rb['c'][rv]].float())
        okr = okf.repeat_interleave(m)
        psr = (Lz.repeat_interleave(m) - (rb['lr'][rv] - lqr.detach())).clamp(-kf, kf)
        G.append(grad_of(lqr, psr * okr / den))
        lqb = self.flow.log_prob(xb, self.C[cb].float())
        okb = okf[gb]
        psb = (Lz[gb] - (lr_b.detach().float() - lqb.detach())).clamp(-kb, kb)
        G.append(grad_of(lqb, psb * okb / okb.sum().clamp_min(1)))
        nz = (okf.sum() > 0).double()
        for row, vecs in enumerate(([torch.cat([g.reshape(-1).double() for g in gl]) for gl in G],
                                    [self._gp_whiten(opt, gl, params) for gl in G])):
            if any(v is None for v in vecs):
                continue
            a, b, cc_, r, s_ = vecs
            ab = 0.5 * (a + b)
            cab, sr, sc, ss = a @ b, r @ ab, cc_ @ ab, s_ @ ab
            na, nb_ = a @ a, b @ b
            self._gp_acc[row] += torch.stack([nz, cab, sr, sc, ss, r @ r, ab @ ab, na, nb_, cab * cab, sr * sr,
                                              sc * sc, sr * cab, sc * cab, n_part.double() * (0.5 * (na + nb_) - cab)])

    def _gp_readings(self):
        """The interval's gw_* readings from the grad_probe sums (ratios of sums; standard errors by the delta method
        over probed steps, SE(sum x / sum c) = sqrt(sum (x_t - R c_t)^2 x n/(n-1)) / sum c), then zeroed. gw_rho =
        sum s_r / sum c (a replay gradient's projection on the fresh one per unit |G|^2: 1 = as useful as fresh rows),
        gw_null = sum s_c / sum c (a held-out fresh third: should read 1), gw_stored = sum s_s / sum c, gw_nu = sum
        |g_r|^2 / sum |g_ab|^2, gw_bsimple = sum tr / sum c (gradient noise scale, rows), gw_n (probed live steps);
        suffix _p: the same in the optimiser's metric."""
        A = self._gp_acc.cpu().tolist()
        self._gp_acc.zero_()
        out = {}
        for row, suf in ((0, ''), (1, '_p')):
            v = dict(zip(self.GP_COLS, A[row]))
            n = v['n']
            out[f'gw_n{suf}'] = int(n)
            if n < 1 or v['c'] == 0:
                continue
            C_ = v['c']

            def se(x, x2, xc):
                R = v[x] / C_
                var = v[x2] - 2 * R * v[xc] + R * R * v['c2']
                return round(math.sqrt(max(var, 0.0) * n / (n - 1)) / abs(C_), 4) if n > 1 else None
            out[f'gw_rho{suf}'] = round(v['s_r'] / C_, 4)
            out[f'gw_rho_se{suf}'] = se('s_r', 's_r2', 's_rc')
            out[f'gw_null{suf}'] = round(v['s_c'] / C_, 4)
            out[f'gw_null_se{suf}'] = se('s_c', 's_c2', 's_cc')
            out[f'gw_stored{suf}'] = round(v['s_s'] / C_, 4)
            out[f'gw_nu{suf}'] = round(v['n_r'] / v['n_ab'], 4) if v['n_ab'] > 0 else None
            out[f'gw_bsimple{suf}'] = round(v['tr'] / C_, 2)
        return out

    def _dir_init(self, k, window):
        """dir_probe: four float32 running averages of the flow's flat gradient on the device, rows L0, L1 (live steps
        of even / odd live-step count), R0, R1 (replay steps, the same by replay-step count), and each row's weight sum
        (its bias correction). Every row spans `window` TB steps: a row updated every p TB steps decays by exp(-p /
        window) per update, p = 2k for a live row (k = replay_live_every) and 2k / (k - 1) for a replay row."""
        P = sum(p.numel() for p in self.flow_params)
        self._dir = {'m': torch.zeros(4, P, dtype=torch.float32, device=self.dev), 'w': [0.0] * 4, 'n': [0, 0],
                     'beta': (math.exp(-2.0 * k / window), math.exp(-2.0 * k / ((k - 1) * window))), 'P': P}

    def _dir_update(self, live):
        """dir_probe (logging only): fold this step's flow gradient (p.grad after backward, before the clip; a parameter
        with no grad counts 0) into its kind's row of the current parity: m <- beta m + (1 - beta) g, w <- beta w + (1 -
        beta). Reads .grad; draws nothing. Cost: one flat copy of the gradient and two vector ops of P floats."""
        d = self._dir
        kind = 0 if live else 1
        i = 2 * kind + d['n'][kind] % 2
        d['n'][kind] += 1
        b = d['beta'][kind]
        g = torch.cat([p.grad.reshape(-1) if p.grad is not None else p.new_zeros(p.numel()) for p in self.flow_params])
        d['m'][i].mul_(b).add_(g.float(), alpha=1.0 - b)
        d['w'][i] = b * d['w'][i] + (1.0 - b)

    def _dir_readings(self, opt):
        """dir_probe's eval readings from the bias-corrected averages (not reset). L = (L0 + L1)/2, R = (R0 + R1)/2:
        dir_null_live = cos(L0, L1), dir_null_rp = cos(R0, R1) (each half's reliability: 1 when the averaging resolves
        the mean gradient), dir_cos = cos(L, R), dir_ratio = |R| / |L|, and dir_rel = dir_cos / sqrt(r_L r_R), r = 2 n /
        (1 + n) for each null n (the reliability of the two-half average, Spearman-Brown: with noise of equal size in
        each half, cos(L, R) = true cos x sqrt(r_L r_R)); None unless both nulls > 0. Suffix _p: the same in the
        optimiser's current metric (_gp_whiten), once it has a second moment."""
        d = self._dir
        if min(d['w']) <= 0:   # some row has no gradient yet
            return {}
        V = d['m'].double() / torch.tensor(d['w'], dtype=torch.double, device=self.dev)[:, None]
        sizes = [p.numel() for p in self.flow_params]
        rows = [('', list(V))]
        W = [self._gp_whiten(opt, [t.view_as(p) for t, p in zip(v.split(sizes), self.flow_params)], self.flow_params)
             for v in V]
        if all(w is not None for w in W):
            rows.append(('_p', W))

        def cos(a, b):
            na, nb = float(a.norm()), float(b.norm())
            return float(a @ b) / (na * nb) if na > 0 and nb > 0 else None
        out = {}
        for suf, (L0, L1, R0, R1) in rows:
            L, R = 0.5 * (L0 + L1), 0.5 * (R0 + R1)
            nl, nr, dc = cos(L0, L1), cos(R0, R1), cos(L, R)
            rel = None
            if None not in (nl, nr, dc) and nl > 0 and nr > 0:
                rel = round(dc / math.sqrt((2 * nl / (1 + nl)) * (2 * nr / (1 + nr))), 4)
            ln = float(L.norm())
            out.update({f'dir_null_live{suf}': None if nl is None else round(nl, 4),
                        f'dir_null_rp{suf}': None if nr is None else round(nr, 4),
                        f'dir_cos{suf}': None if dc is None else round(dc, 4), f'dir_rel{suf}': rel,
                        f'dir_ratio{suf}': round(float(R.norm()) / ln, 4) if ln > 0 else None})
        return out

    def run_tb(self):
        c = self.cfg
        self.phase = 'tb'
        if c['tb_seed'] >= 0:   # TB-phase seed: q's draws use the global RNG, the rest self.gen
            torch.manual_seed(c['tb_seed'])
            self.gen.manual_seed(10_000 + c['tb_seed'])
        if c['switch'] == 'fresh':
            if c['tb_opt'] == 'adam':   # betas passed only when set (None: the library's defaults, 0.9 / 0.999)
                bk = ({} if c['tb_b1'] is None and c['tb_b2'] is None else
                      {'betas': (0.9 if c['tb_b1'] is None else float(c['tb_b1']),
                                 0.999 if c['tb_b2'] is None else float(c['tb_b2']))})
                opt = torch.optim.Adam(self.flow_params, lr=c['tb_lr'], eps=c['adam_eps'], **bk)
            elif c['tb_opt'] == 'soap':
                from soap import SOAP
                opt = SOAP(self.flow_params, lr=c['tb_lr'], eps=c['adam_eps'], precondition_frequency=c['soap_freq'],
                           precondition_1d=bool(c['soap_1d']), refresh=c['soap_refresh'],
                           betas=(float(c['soap_b1']), float(c['soap_b2'])))
            else:
                raise ValueError(f"tb_opt {c['tb_opt']!r}: adam or soap")
            lr0 = c['lr_from']
        elif c['switch'] == 'tween':
            if c['tb_opt'] != 'adam':
                raise SystemExit('switch=tween keeps the MLE Adam optimiser: tb_opt must be adam')
            if c['init_from']:
                raise SystemExit('switch=tween needs the MLE optimiser: not available with init_from')
            opt, lr0 = self.mle_opt, self.mle_lr_end / c['tb_lr']
        else:
            raise ValueError(f"switch {c['switch']!r}: fresh or tween")
        Cf = self.C.float()
        hopt = torch.optim.Adam(self.head_params, lr=c['head_lr'])
        hold = max(c['tb_steps'] - c['tb_ramp'] - c['tb_decay_steps'], 0)
        seg = schedule(c['tb_lr'], c['tb_ramp'], lr0, hold, c['tb_decay_steps'], c['tb_lr_end'])
        # TB's stored rows: MLE's, or rebuilt from the pre-kick anchors at tb_noise
        if c['tb_noise'] >= 0:
            g = torch.Generator(device=self.dev).manual_seed(20_000 + max(c['tb_seed'], 0))
            Xtb = self.X0.double().repeat_interleave(c['kicks'], 0)
            if c['tb_noise'] > 0:
                Xtb = self.t.kick(Xtb, c['tb_noise'], gen=g)
            Xtb, cidtb = Xtb.float(), self.cid0.repeat_interleave(c['kicks'], 0)
        else:
            Xtb, cidtb = self.X, self.cid
        if c['tb_rows'] == 'centres':   # one row at the centre of each mode the condition's anchors found
            cond, _, xc = self._centres(self.C, self.cov)
            Xtb, cidtb = xc.float(), cond
        elif c['tb_rows'] == 'centres_kicked':   # tb_copies kicked copies of each found mode's centre
            cond, mode, xc = self._centres(self.C, self.cov)
            sb = self._store_build(cond, mode, xc)
            reps, Xc, Xtb = sb['reps'], sb['Xc'], sb['X']
            rm = float(c['tb_reach_mult'])
            self._tb_centres, self._tb_modes = Xc, mode.repeat_interleave(reps, 0)   # for tb_live 'kicks'
            cidtb = cond.repeat_interleave(reps, 0)
            self.Xho_tb = self._mirror(Xtb, Xc)   # overfit sensor: each stored row's mirror through its minimum
            self.cidho_tb = cidtb
            # held-out overfit sensor: an independent kick of each stored row's minimum by the same law, never trained
            # on (needs no symmetry of the basin or the kick law, unlike the mirror)
            gh = torch.Generator(device=self.dev).manual_seed(40_000 + max(c['tb_seed'], 0))
            self.Xho2_tb = self.kick_rows(Xc, c['tb_kick_law'], c['tb_noise'] * rm, c['tb_kick_lo'] * rm,
                                          c['tb_kick_hi'] * rm, gh, modes=self._tb_modes,
                                          conds=self.C[cond.repeat_interleave(reps, 0)]).float()
        elif c['tb_rows'] != 'anchors':
            raise ValueError(f"tb_rows {c['tb_rows']!r}: anchors, centres or centres_kicked")
        self.Xtb, self.cidtb = Xtb, cidtb
        if self.Xho_tb is None and c['tb_rows'] == 'anchors' and c['tb_noise'] < 0:   # TB reuses MLE's rows
            self.Xho_tb, self.cidho_tb = self.Xho_mle, self.cidho_mle
        # continuous refresh (tb_refresh_n / ovf_target; _refuse_inert ties it to centres_kicked, tb_live off): the
        # store moves into buffers of tb_store_cap rows, and Xtb / cidtb become views of its live rows
        st_on = float(c['tb_refresh_n']) > 0 or float(c['ovf_target']) > 0
        if st_on:
            cap_ = int(c['tb_store_cap']) or Xtb.shape[0]
            if cap_ < Xtb.shape[0]:
                raise ValueError(f"tb_store_cap {cap_} is below the initial store size {Xtb.shape[0]} (0 = that size)")
            self._store_alloc(cap_)
            Xtb, cidtb = self.Xtb, self.cidtb
            se_ = int(c['ovf_sensor_every'])
            if se_ > 1 and -(-Xtb.shape[0] // se_) < 16:   # the sensor reads none below 16 rows: the controller
                raise ValueError(f"ovf_sensor_every {se_}: the {Xtb.shape[0]}-row store has fewer than 16 sensor "
                                 "slots (its reading would always be missing and the controller would never act)")
        self._refresh_n = float(c['tb_refresh_n'])   # rows re-kicked per live step (the controller moves it)
        refresh_acc, refresh_calls = 0.0, 0   # the fractional carry; new rows made (one energy call each)
        fs_boost, boost_acc = st_on and float(c['fresh_boost']) > 1.0, 0.0   # fresh_boost's extra rows and their carry
        _B, _k = min(c['conds_per_step'], self.C.shape[0]), max(int(c['replay_live_every']), 1) if int(c['replay']) else 1
        n_max = int(c['ovf_n_max']) or c['bwd_per_cond'] * _B * _k   # every stored row used since the last live step
        self._eval_hook = None
        if st_on and float(c['ovf_target']) > 0:
            tau0, rel, ctl = float(c['ovf_target']), float(c['ovf_target_rel']), {'prev': None}
            self._refresh_n = min(self._refresh_n, float(n_max))
            self._fw_last = None   # the latest interval's fresh misfit (fw_err; set at each TB eval)

            def _ctl_hook(tr):   # at each TB eval (record): n from this eval's ovf_tb_ho (_ovf_control: the rule and
                # its termination proof). Logged: ovf_ctl_n (n from now on), ovf_ctl_act (+1 attack, -1 release, 0 hold)
                # ovf_target_rel: tau = max(ovf_target, rel x fresh misfit) (no misfit reading yet: ovf_target), ovf_tau
                o, m = tr.get('ovf_tb_ho'), self._fw_last
                tau = max(tau0, rel * m) if rel > 0 and m is not None and math.isfinite(m) else tau0
                self._refresh_n, act = self._ovf_control(self._refresh_n, o, ctl['prev'], tau, n_max)
                if o is not None and math.isfinite(o):
                    ctl['prev'] = o
                return {'ovf_ctl_n': round(self._refresh_n, 4), 'ovf_ctl_act': act,
                        **({'ovf_tau': round(tau, 4)} if rel > 0 else {})}
            self._eval_hook = _ctl_hook
        if int(c['lineprobe']):   # the line probe's anchor table (readout only)
            self._lp_init()
        if int(c['forget_probes']):   # the forgetting readout's probes and their log q at TB start (readout only)
            self.flow.eval()
            self._forget_init()
            self.flow.train()
        own = c['center'] in OWN_CENTERS
        if own and (c['loss'] != 'pooled' or c['tail_drop'] > 0):
            raise SystemExit(f"center {c['center']!r} (computed here) needs loss pooled and no tail_drop")
        if 0 < c['ratio'] < 1 and c['tail_drop'] > 0:
            raise SystemExit('ratio with tail_drop: not supported')
        if c['center'] == 'exact_nolift':
            self.flow.eval()
            self.stored_stats()
            self.flow.train()
        acc, calls = {}, 0   # per-step loss statistics averaged over each eval interval; energy calls on q's draws
        gn_ref, n_clip, n_nonfinite = None, 0, 0   # adaptive grad clip (tb_clip_rel): reference norm, steps clipped;
        # steps skipped because the flow's gradient norm was not finite
        tb_ema = float(c['tb_ema'])
        ema = [p.detach().clone() for p in self.flow_params] if tb_ema > 0 else None
        self._tb_ema_w = ema
        ema_x = [(float(d_), [p.detach().clone() for p in self.flow_params])
                 for d_ in str(c['ema_extra']).split(',') if d_.strip()]
        s_tb = 0
        self._rb = None
        if int(c['replay']):   # replay_cap_auto: room for every row the age ceiling admits at k_eff 1
            self._rb_init(int(c['replay_max_age']) * int(c['fwd_per_cond']) * min(c['conds_per_step'], self.C.shape[0])
                          if int(c['replay_cap_auto']) else int(c['replay_cap']))
        n_stored = int(torch.unique(Xtb, dim=0).shape[0])   # distinct stored rows (each one scored once)
        R_cap = int(c['tb_reuse_cap'])
        uses = torch.zeros(Xtb.shape[0], dtype=torch.long, device=self.dev) if R_cap > 0 else None
        # each stored row's last-use TB step (-1: never used), for the idle-binned overfit reading (ovf_idle_*);
        # bookkeeping only (no random draw), so tb_reuse_cap's training is unchanged by it
        last = torch.full((Xtb.shape[0],), -1, dtype=torch.long, device=self.dev) if R_cap > 0 else None
        if st_on:
            uses, last = self._st['uses'], self._st['last']   # the full buffers (indices < the live count)
        self._tb_last = last if not st_on else self._tb_last
        if int(c['replay']):   # the replay sensor's age-binned sums over each eval interval, on the device (rows: bins;
            # columns: count, sum of misfit, sum of drift, count of drift > 3 nats; the last row = the fresh draws' misfit)
            self._age_acc = torch.zeros(len(REPLAY_AGE_EDGES) + 2, 4, dtype=torch.double, device=self.dev)
        gp = int(c['grad_probe'])   # grad_probe: its sums over each eval interval, on the device (_grad_probe)
        if gp:
            self._gp_acc = torch.zeros(2, len(self.GP_COLS), dtype=torch.double, device=self.dev)
        dp = int(c['dir_probe'])   # dir_probe: running gradient averages by step kind and parity (_dir_update)
        if dp:
            self._dir_init(max(int(c['replay_live_every']), 1), float(c['dir_window']))
        # the replay-gap tether (rp_gap_floor < 0; _tether_control: the rule and its termination proof): k_eff starts
        # at the set cadence k, its upper bound; off, the cadence is k throughout (k_live below is then that integer)
        k_set = max(int(c['replay_live_every']), 1)
        tether = int(c['replay']) and float(c['rp_gap_floor']) < 0
        k_eff, k_live = float(k_set), k_set
        r_age = int(c['replay_max_age']) if int(c['replay']) else 0
        gp_seen = False   # a live step has cached each drawn condition's level (the probe needs the previous one)
        n_refresh = torch.zeros((), dtype=torch.long, device=self.dev)   # stored rows replaced (one call each), on device
        self._lvl_cache = torch.full((self.C.shape[0],), float('nan'), device=self.dev)   # each condition's last
        # live-step level (replay: the level's forward part from fresh draws only)
        # stored rows grouped by condition, for the aligned draw
        order = torch.argsort(cidtb)
        counts = torch.bincount(cidtb, minlength=self.C.shape[0])
        starts = torch.cumsum(counts, 0) - counts
        B, nf, nb = min(c['conds_per_step'], self.C.shape[0]), c['fwd_per_cond'], c['bwd_per_cond']
        # tb_conds 'anchored': each step's conditions drawn from the anchored training rows only (every one has stored
        # rows: _anchors refuses an empty anchored row), so no TB draw explores an unanchored row
        # (B = min(conds_per_step, the number of anchored rows))
        anch_rows = self.anch.nonzero().flatten() if c['tb_conds'] == 'anchored' else None
        if anch_rows is not None:
            B = min(B, anch_rows.numel())

        def draw_conds():
            if anch_rows is None:
                return torch.randperm(self.C.shape[0], device=self.dev, generator=self.gen)[:B]
            return anch_rows[torch.randperm(anch_rows.numel(), device=self.dev, generator=self.gen)[:B]]
        # a condition with no stored row (its prior found nothing) contributes none: the draw below drops its slots
        # (before 2026-12-10 it took the next condition's rows under its own label). A step must keep some stored row
        # (under tb_conds 'all' by this refusal: fewer than B empty rows leave every step at least one non-empty draw)
        empty_c = counts == 0
        if c['tb_live'] in ('kicks', 'off') and anch_rows is None and int(empty_c.sum()) >= B:
            raise ValueError(f'{int(empty_c.sum())} training conditions have no stored row and conds_per_step is {B}: '
                             f'a TB step could draw only those and have no stored row')
        drop_empty = c['tb_live'] in ('kicks', 'off') and bool(empty_c.any())
        n_kicked = 0   # stored rows kicked afresh by tb_live 'kicks' (one call each)
        wide_k = int(round(float(c['wide_frac']) * nf)) if float(c['wide_frac']) > 0 else 0
        tb_b0, tb_bs = float(c['tb_beta0']), int(c['tb_beta_steps'])   # reward tempering (1 = off)
        bt = tb_b0
        for s in range(c['head_prefit']):   # the level head alone, onto each condition's log-mean-exp of q's log w
            ci = draw_conds()
            cf = ci.repeat_interleave(nf)
            with torch.no_grad():
                xf = self.flow.sample(cf.shape[0], self.C[cf].float())
                lr_p = self.t.log_r(xf.double(), self.C[cf]).float()
                if tb_b0 < 1.0:   # the level the tempered loss reads at s = 0
                    lr_p = lr_p * tb_b0
                lw = (lr_p - self.flow.log_prob(xf, self.C[cf].float()))
            lw = lw.view(B, nf)[:, :c['head_nf']] if c['head_nf'] > 0 else lw.view(B, nf)
            hl = torch.nn.functional.smooth_l1_loss(self.flow.level(self.C[ci].float()), lme(lw, 1))
            hopt.zero_grad(set_to_none=True)
            hl.backward()
            hopt.step()
        for s in range(c['tb_steps']):
            if c['center'] == 'exact_nolift' and s % 25 == 0 and s > 0:   # keep its offset current between evals
                self.flow.eval()
                self.stored_stats()
                self.flow.train()
            mult = lr_schedule_value(seg, s)[0]
            for g in opt.param_groups:
                g['lr'] = c['tb_lr'] * mult
            if tb_b0 < 1.0:
                bt = tb_b0 + (1.0 - tb_b0) * min(1.0, s / tb_bs)
            ci = draw_conds()
            cf = ci.repeat_interleave(nf)
            # live: replay off, the cadence's step (k_live: replay_live_every, or round(k_eff) under the tether), or a
            # drawn condition with fewer stored rows a replay draw may use than a batch (with replay_max_age: rows at
            # most that old). Termination of the age ceiling: a live step admits this step's fresh rows (age 0) for
            # every drawn condition, so a short condition recovers the first time it is drawn; nothing waits on it
            live = not int(c['replay']) or s % k_live == 0 or self._rb_n(ci, s) < nf
            # grad_probe on this live step: a level cached by an earlier live step, a store of a fresh batch or more
            # per condition (counted before this step's draws are admitted); the level read before this step caches its
            gp_on = bool(gp and live and gp_seen and self._rb_n(ci, s) >= nf)
            gp_L, gp_ri = (self._lvl_cache[ci].clone() if gp_on else None), None
            gp_seen = gp_seen or live
            w_f = None
            lvl_wf = None   # level-only weights on the fresh rows (wide_frac: 0 on the tempered rows)
            if live:
                xf = self._draw(cf.shape[0], self.C[cf].float())
                if wide_k > 0:   # wide_frac: the last wide_k draws per condition become draws of q^wide_beta
                    xf, ess_ = self._wide_draws(xf, ci, nf, wide_k)
                    acc.setdefault('wide_ess', []).append(ess_)
                    if int(c['wide_level_excl']):   # the tempered rows are not draws of q: the level (an estimate
                        # over q's draws) reads only the untempered ones; they still enter the loss
                        lvl_wf = torch.ones(B, nf, dtype=torch.float64, device=self.dev)
                        lvl_wf[:, nf - wide_k:] = 0.0
            else:
                ridx, w_f = self._rb_draw(ci, nf, s)
                xf = self._rb['x'][ridx]
            cb = ci.repeat_interleave(nb)
            if drop_empty:
                cb = cb[~empty_c[cb]]
            if c['tb_live'] == 'kicks':
                n_kicked += cb.shape[0]
            j = starts[cb] + (torch.rand(cb.shape[0], device=self.dev, generator=self.gen) * counts[cb]).long()
            if c['tb_live'] == 'kicks':   # the same entries, kicked afresh from their minima
                e = order[j]
                rm_ = float(c['tb_reach_mult'])
                xb = self.kick_rows(self._tb_centres[e], c['tb_kick_law'], c['tb_noise'] * rm_, c['tb_kick_lo'] * rm_,
                                    c['tb_kick_hi'] * rm_, self.gen, modes=self._tb_modes[e],
                                    conds=self.C[cidtb[e]]).float()
            elif c['tb_live'] == 'exact':   # oracle: exact draws of p at the same rows' conditions
                xb = self.t.sample(self.C[cb], gen=self.gen)[0].float()
            elif c['tb_live'] == 'off':
                e = order[j]
                xb = Xtb[e]   # a copy: the refresh below does not touch this step's rows
                if uses is not None:
                    uses.index_add_(0, e, torch.ones_like(e))
                    last.index_fill_(0, e, s)
                if uses is not None and R_cap > 0:   # tb_reuse_cap: a row used R_cap times is re-kicked from its minimum
                    spent = uses[e] >= R_cap
                    rm_ = float(c['tb_reach_mult'])
                    new = self.kick_rows(self._tb_centres[e].double(), c['tb_kick_law'], c['tb_noise'] * rm_,
                                         c['tb_kick_lo'] * rm_, c['tb_kick_hi'] * rm_, self.gen,
                                         modes=self._tb_modes[e], conds=self.C[cidtb[e]]).float()
                    sp = spent[:, None]
                    Xtb.index_copy_(0, e, torch.where(sp, new, Xtb[e]))   # (a row drawn twice: either kick lands)
                    self.Xho_tb.index_copy_(0, e, torch.where(sp, self._mirror(new, self._tb_centres[e]), self.Xho_tb[e]))
                    uses.index_copy_(0, e, torch.where(spent, torch.zeros_like(e), uses[e]))
                    last.index_copy_(0, e, torch.where(spent, torch.full_like(e, -1), last[e]))
                    n_refresh += spent.sum()
                if st_on and live:   # tb_refresh_n: re-kick floor(carry + n) rows at every live step, keep the fraction
                    refresh_acc += self._refresh_n
                    m_ = int(refresh_acc)
                    if c['tb_kick_law'] == 'curv':   # whole pairs only (curv_kick); the odd row carries to the next step
                        m_ -= m_ % 2
                    refresh_acc -= m_
                    made_, grown_ = self._store_refresh(m_)
                    refresh_calls += made_
                    if fs_boost:   # fresh_boost: extra rows toward basins in deficit, (n x their asked share) per step
                        n_ = self._st['n']
                        bi = self._fs_basin(self._st['cid'][:n_], self._st['mode'][:n_])
                        pw_ = self._fs_boost()[bi]
                        boost_acc += self._refresh_n * float(pw_.mean())
                        mb_ = int(boost_acc)
                        if c['tb_kick_law'] == 'curv':
                            mb_ -= mb_ % 2
                        if mb_ > 0 and bool((pw_ > 0).any()):
                            boost_acc -= mb_
                            made_b, _ = self._store_refresh(mb_, pw=pw_)
                            self._fs['boost_calls'] += made_b
                            grown_ = grown_ or made_b   # boosted slots may change condition: regroup as for appends
                        elif not bool((pw_ > 0).any()):
                            boost_acc = 0.0
                    if grown_:   # appended rows: the aligned draw's grouping rebuilt over the live rows (appends change
                        # it, and fresh_boost's re-parented slots; a plainly replaced row keeps its minimum, so its condition)
                        Xtb, cidtb = self.Xtb, self.cidtb
                        order = torch.argsort(cidtb)
                        counts = torch.bincount(cidtb, minlength=self.C.shape[0])
                        starts = torch.cumsum(counts, 0) - counts
            else:
                raise ValueError(f"tb_live {c['tb_live']!r}: off, kicks or exact")
            pre_b = None   # graph_density: the stored rows' density computed with the draws', in one replayed pass
            if int(c['graph_density']) and xf.is_cuda and c['loss'] != 'vargrad' and not 0 < c['ratio'] < 1:
                lq_f, pre_b = self._density(xf, self.C[cf].float(), xb, self.C[cb].float())
            else:
                lq_f = self.flow.log_prob(xf, self.C[cf].float())
            if live:
                lr_f = self.t.log_r(xf.double(), self.C[cf]).float()
                if int(c['replay']):
                    if self._rb_n(ci, s) >= 1:   # replay overfit sensor: q's fit on stored replay rows against fresh
                        # draws (median |u - level|, level = the fresh draws' median u, same conditions); with
                        # replay_max_age, on the rows replay may draw
                        with torch.no_grad():
                            uf_ = (lr_f - lq_f.detach())
                            ri_ = self._rb_draw_uniform(ci, nf, s)
                            gp_ri = ri_   # (grad_probe's replay rows: no draw of its own)
                            lqr_ = self.flow.log_prob(self._rb['x'][ri_], self.C[self._rb['c'][ri_]].float())
                            ur_ = self._rb['lr'][ri_] - lqr_
                            lv_ = uf_.view(B, nf).median(1).values.repeat_interleave(nf)   # each condition's level
                            ef_, er_ = float((uf_ - lv_).abs().median()), float((ur_ - lv_).abs().median())
                            # by row age (s - birth, TB steps; bins REPLAY_AGE_EDGES), on the same rows, no extra
                            # passes (2026-12-10; replaces rp_memo / rp_stale): mean misfit min(|u - level|, 10) against
                            # the fresh draws' (rp_gap_a<j>, nats) and the drift mean(log q0 - log q_now) (rp_drift_a<j>,
                            # nats): rows were drawn from q0 (q at their live step, log q kept as lq0), so it estimates
                            # KL(q0 || q_now) at that age. Older rows were also replayed more (uniform draws): age and
                            # reuse are not separated here. rp_drift / rp_drift_tail: over every age (mean; share > 3 nats)
                            rb_ = self._rb
                            d_ = (rb_['lq0'][ri_] - lqr_).double()
                            m_ = (ur_ - lv_).abs().clamp_max(10.0).double()
                            ok_ = torch.isfinite(d_) & torch.isfinite(m_)
                            a_ = torch.bucketize(s - rb_['birth'][ri_], torch.tensor(REPLAY_AGE_EDGES, device=self.dev),
                                                 right=True)
                            okf = ok_.double()
                            vals = torch.stack([okf, m_.nan_to_num() * okf, d_.nan_to_num() * okf, (d_ > 3).double() * okf], 1)
                            self._age_acc[:len(REPLAY_AGE_EDGES) + 1].index_add_(0, a_, vals)
                            mf_ = (uf_ - lv_).abs().clamp_max(10.0).double()
                            self._age_acc[-1] += torch.stack([torch.isfinite(mf_).sum().double(), mf_.nan_to_num().sum(),
                                                              torch.zeros((), dtype=torch.double, device=self.dev),
                                                              torch.zeros((), dtype=torch.double, device=self.dev)])
                        acc.setdefault('fw_err', []).append(ef_)
                        acc.setdefault('rp_err', []).append(er_)
                        acc.setdefault('rp_gap', []).append(er_ - ef_)   # < 0: q fits replayed rows better than fresh
                        # draws: memorising the replay store
                    with torch.no_grad():
                        lvc_ = (lr_f - lq_f.detach()).view(B, nf).median(1).values   # each condition's level
                    self._rb_admit(xf, cf, lr_f, lq_f.detach(), s, lv0=lvc_.repeat_interleave(nf))
            else:
                lr_f = self._rb['lr'][ridx]
                self._rb['n'].index_add_(0, ridx, torch.ones_like(ridx))   # a row drawn twice counts twice
            if tb_b0 < 1.0:   # tempering at use: the sensor and the replay store above read the true log R
                lr_f = lr_f * bt
            stats = {}
            lq_fl, lr_fl, cf_l = lq_f, lr_f, cf   # the draws the loss sees (tail_drop removes the far-excess tail)
            if c['tail_drop'] > 0:
                u = (lr_f - lq_f).detach().view(B, nf)
                keep = (u >= u.median(1, keepdim=True).values - c['tail_drop']).flatten()
                lq_fl, lr_fl, cf_l = lq_f[keep], lr_f[keep], cf[keep]
                stats['tail_dropped'] = 1.0 - keep.float().mean()
            if c['loss'] == 'vargrad':
                _, _, vg = condition_grouped_empirical_z(torch.zeros_like(lq_fl), lq_fl, lr_fl, cf_l, beta=c['beta'])
                loss = vg.mean()
            else:
                if 0 < c['ratio'] < 1:   # the stored side subsampled to the target share HERE, by the same draw the
                    # pooled loss makes (torch.randperm on the global RNG, the next draw after q's samples), so the
                    # loss and the statistics below see the same rows; the pooled loss then gets no ratio
                    want_b = int(round(B * nf * c['ratio'] / (1.0 - c['ratio'])))
                    if want_b > xb.shape[0]:
                        raise SystemExit(f'ratio {c["ratio"]}: wants {want_b} stored rows of {xb.shape[0]}')
                    kb = torch.randperm(xb.shape[0], device=self.dev)[:max(want_b, 1)]
                    xb, cb = xb[kb], cb[kb]
                pos = torch.full((self.C.shape[0],), -1, dtype=torch.long, device=self.dev)
                pos[ci] = torch.arange(B, device=self.dev)
                gb = pos[cb]                                   # each stored row's group (its condition's slot in ci)
                lq_b = pre_b if pre_b is not None else self.flow.log_prob(xb, self.C[cb].float())
                lr_b = self.t.log_r(xb.double(), self.C[cb]).float()
                if tb_b0 < 1.0:
                    lr_b = lr_b * bt
                if c['loss'] == 'pooled' and own:   # the detached-centre formula against a level computed here
                    u_f, u_b = lr_fl - lq_fl, lr_b - lq_b
                    with torch.no_grad():
                        uf = u_f.detach().view(B, nf).double()
                        if c['center'] == 'exact':
                            L = self.t.log_z(self.C[ci]) + c['level_kappa']
                        elif c['center'] == 'exact_nolift':
                            L = self.t.log_z(self.C[ci]) + self._st_off[ci].double()
                        elif c['center'] == 'fwd_median':
                            L = uf.median(1).values
                        elif c['center'] == 'fwd_lme':
                            L = lme(uf, 1)
                        elif c['center'] == 'mid':
                            nbm = torch.bincount(gb, minlength=B).double()
                            jb_ = torch.zeros(B, dtype=torch.float64, device=self.dev).index_add_(
                                0, gb, u_b.detach().double()) / nbm.clamp_min(1)
                            L = torch.where(nbm > 0, 0.5 * (uf.mean(1) + jb_), uf.mean(1))
                        elif c['center'] == 'mest':   # Huber M-estimate of the level over BOTH sides: the L at
                            # which the clipped pulls of fresh (knee kf) and stored rows (knee beta) cancel, so it
                            # sits between J_f and J_b and no single row moves it by more than its knee
                            ubd = u_b.detach().double()
                            nbg_ = self._count(gb, B).double()
                            wf2 = None if w_f is None else w_f.detach().double().view(B, nf)   # weighted replay rows
                            if lvl_wf is not None:
                                wf2 = lvl_wf if wf2 is None else wf2 * lvl_wf
                            L = ((uf.sum(1) if wf2 is None else (wf2 * uf).sum(1))
                                 + torch.zeros(B, dtype=torch.float64, device=self.dev).index_add_(0, gb, ubd)) / (
                                (nf if wf2 is None else wf2.sum(1)) + nbg_)
                            for _rnd in range(2 if c['knee_mad'] > 0 else 1):
                                kf_, kb_ = self._knees(uf, ubd, L, gb)
                                L = (self._mest_graphed(uf, ubd, gb, kf_, kb_) if c['graph_mest'] and wf2 is None
                                     else self._mest(uf, ubd, gb, kf_, kb_, wf=wf2))
                            self._mest_knees = (kf_, kb_)
                        else:
                            L = uf.mean(1)
                        L = L.float()
                        if int(c['replay']) and c['center'] not in ('exact', 'exact_nolift'):
                            L = self._fresh_level(L, ci, live)
                            if not live and c['center'] == 'mest':   # the loss's knees around the level it uses
                                self._mest_knees = self._knees(uf, ubd, L.double(), gb)
                    if c['center'] == 'mest':
                        kf, kb = self._mest_knees
                    else:
                        kf, kb = self._knees(u_f.detach().view(B, nf).double(), u_b.detach().double(), L.double(), gb)
                    stats['knee_f'], stats['knee_b'] = kf, kb
                    self._step_knees = (kf, kb)
                    with torch.no_grad():   # where the level sits between J_f and J_b (0 = J_f, 1 = J_b); kept
                        # on the device (float64, the same arithmetic as on host floats): no host sync per step
                        jf, jb = u_f.detach().mean().double(), u_b.detach().mean().double()
                        dj = jb - jf
                        stats['lvl_pos'] = torch.where(dj.abs() > 1e-6, (L.mean().double() - jf) / dj,
                                                       torch.full_like(dj, float('nan')))
                    d = torch.cat([L.repeat_interleave(nf) - u_f, L[gb] - u_b])
                    knee = torch.cat([torch.full_like(u_f, kf), torch.full_like(u_b, kb)])
                    ad = d.abs()
                    hub = torch.where(ad < knee, 0.5 * d ** 2, knee * (ad - 0.5 * knee))
                    if w_f is not None:   # replay weights on the forward rows (stored rows weight 1)
                        wv = torch.cat([w_f, torch.ones(hub.shape[0] - w_f.shape[0], device=self.dev)])
                        loss = (wv * hub).sum() / wv.sum()
                    else:
                        loss = hub.mean()
                    stats['pooled_knee_frac'] = (ad.detach() > knee).float().mean()
                elif c['loss'] == 'pooled':
                    f = {'log_r': lr_fl, 'log_pb': torch.zeros_like(lr_fl), 'log_pf': lq_fl, 'condition_id': cf_l}
                    b = {'log_r': lr_b, 'log_pb': torch.zeros_like(lr_b), 'log_pf': lq_b, 'condition_id': cb}
                    if c['center'] in ('head', 'head_stored'):
                        f['log_z'] = self.flow.level(self.C[cf_l].float())
                        b['log_z'] = self.flow.level(self.C[cb].float())
                    kw = {}
                    if c['beta_fwd'] > 0:
                        kw['beta_fwd'] = c['beta_fwd']
                    vg, st = pooled_condition_vargrad(f, b, beta=c['beta'], center=c['center'], **kw)
                    stats.update(st)
                    loss = vg.mean()
                elif c['loss'] == 'zc':   # the live Z(c) route: per-row TB on the STORED rows only, against the
                    # detached level head; q's fresh draws train only the head (live freeze_policy), knee beta
                    d = self.flow.level(self.C[cb].float()).detach() + lq_b - lr_b
                    ad = d.abs()
                    loss = torch.where(ad < c['beta'], 0.5 * d ** 2, c['beta'] * (ad - 0.5 * c['beta'])).mean()
                elif c['loss'] == 'tb':
                    cc = torch.cat([cf_l, cb])
                    d = (self.flow.level(self.C[cc].float()) + torch.cat([lq_fl, lq_b]) - torch.cat([lr_fl, lr_b]))
                    loss = (c['beta'] * torch.nn.functional.smooth_l1_loss(
                        d, torch.zeros_like(d), reduction='none', beta=c['beta'])).mean()
                else:
                    raise ValueError(f"loss {c['loss']!r}: vargrad, pooled, zc or tb")
                if c['tail_drop'] <= 0:   # each row's offset d = L - u from the step's level, over the rows the
                    with torch.no_grad():  # loss sees (after the stored-side subsample); kept as device scalars
                        # until the eval reads them (no host sync per step)
                        uf, ub = (lr_fl - lq_fl).detach(), (lr_b - lq_b).detach()
                        nbg = self._count(gb, B)
                        if own:
                            Lc = L
                        elif c['loss'] in ('tb', 'zc') or c['center'] == 'head':
                            Lc = self.flow.level(self.C[ci].float()).detach()
                        elif c['center'] == 'head_stored':
                            h = self.flow.level(self.C[ci].float()).detach()
                            bm = torch.zeros(B, device=self.dev).index_add_(0, gb, ub) / nbg.clamp_min(1)
                            Lc = torch.where(nbg > 0, 0.5 * h + 0.5 * bm, h)
                        elif c['center'] == 'fwd_mean':
                            Lc = uf.view(B, nf).mean(1)
                        else:   # 'mean' / 'mean_detached': each group's mean over its present rows
                            Lc = (uf.view(B, nf).sum(1) + torch.zeros(B, device=self.dev).index_add_(0, gb, ub)) / (
                                nf + nbg)
                        sk = getattr(self, '_step_knees', None) if own else None
                        kf, kb_s = sk if sk else ((c['beta_fwd'] if c['beta_fwd'] > 0 else c['beta']), c['beta'])
                        self._step_knees = None
                        db, df = Lc[gb] - ub, Lc.repeat_interleave(nf) - uf
                        acc.setdefault('no_stored_frac', []).append((nbg == 0).float().mean())
                        for k, v in (('off_b_p10', torch.quantile(db, 0.1)), ('off_b_p50', db.median()),
                                     ('off_b_mean', db.mean()), ('sat_b', (db.abs() > kb_s).float().mean()),
                                     ('pull_b', db.clamp(-kb_s, kb_s).mean()),
                                     ('sat_f', (df.abs() > kf).float().mean()), ('coef_f', df.clamp(-kf, kf).mean()),
                                     ('lvl_err', (Lc.double() - self.t.log_z(self.C[ci])).mean())):
                            acc.setdefault(k, []).append(v)
                        if int(c['replay']):   # the forward rows' share past the knee and mean clipped pull, split by
                            # step kind (2026-12-10): what the gradient sees from fresh draws vs from replayed rows
                            tag = 'live' if live else 'rp'
                            acc.setdefault(f'sat_f_{tag}', []).append((df.abs() > kf).float().mean())
                            acc.setdefault(f'coef_f_{tag}', []).append(df.clamp(-kf, kf).mean())
            if c['switch'] == 'tween' and s < c['tween_steps']:   # (1 - a) MLE + a TB, a rising 0 -> 1
                a = (s + 1) / c['tween_steps']
                i = torch.randint(0, self.X.shape[0], (c['mle_batch'],), device=self.dev, generator=self.gen)
                loss = a * loss - (1 - a) * self.flow.log_prob(self.X[i], Cf[self.cid[i]]).mean()
            if c['force_w_tb'] > 0:   # force (score) matching on q's fresh draws and/or the stored rows
                fr = c['force_rows']
                if fr in ('fresh', 'fresh_iw'):
                    fx, fc = xf, cf
                elif fr == 'stored':
                    fx, fc = xb, cb
                elif fr == 'both':
                    h = max(int(c['force_n']) // 2, 1)
                    fx, fc = torch.cat([xf[:h], xb[:h]]), torch.cat([cf[:h], cb[:h]])
                else:
                    raise ValueError(f"force_rows {fr!r}: fresh, fresh_iw, stored or both")
                fl, self._force_r = self._force_loss(fx, fc, c['force_n'], iw=(fr == 'fresh_iw'), beta=bt)
                fterm = c['force_w_tb'] * self._anneal(c['force_anneal'], s, c['tb_steps']) * fl
                loss_rest = loss   # everything added before the force term (the TB loss and its companions)
                loss = loss + fterm
                acc.setdefault('force_r', []).append(self._force_r)
                if getattr(self, '_force_sat', None) is not None:
                    acc.setdefault('force_sat', []).append(self._force_sat)
            if float(c['jump_w']) > 0:   # knot-jump penalty: one extra forward on jump_n of the fresh draws
                k_ = min(int(c['jump_n']), xf.shape[0])
                with _PF.collect_knot_jumps() as jl:
                    self.flow.log_prob(xf[:k_].float(), self.C[cf[:k_]].float())
                jp = self._jump_pen(jl)
                loss = loss + float(c['jump_w']) * jp
                acc.setdefault('jump_pen', []).append(float(jp.detach()))
            if c['fkl_w'] > 0:   # self-normalised importance-weighted forward KL on q's fresh draws
                with torch.no_grad():
                    w_ = torch.softmax((lr_f - lq_f).detach().view(B, nf).double(), 1)
                    acc.setdefault('fkl_ess', []).append(float((1.0 / (w_ * w_).sum(1)).mean()) / nf)
                    w_ = (w_ - 1.0 / nf).float().flatten()
                loss = loss - c['fkl_w'] * (w_ * lq_f).sum() / B
            if c['mle_mix'] > 0:   # an MLE share on TB's stored rows
                i = torch.randint(0, Xtb.shape[0], (c['mle_batch'],), device=self.dev, generator=self.gen)
                loss = loss - c['mle_mix'] * self.flow.log_prob(Xtb[i], Cf[cidtb[i]]).mean()
            if c['loss'] != 'tb':   # the head regressed onto each condition's log-mean-exp of the draws' log w
                # The target is computed on steps whose forward rows are live draws of the current q only: a replayed
                # row is an old draw rescored under today's q, so an importance estimate over it is not one of log Z
                # (2026-12-09: a bridge head fed replayed rows sat 3-139 nats off log Z and the H2 run diverged).
                # Each condition's last live target is cached and the head regressed onto it on every step.
                hc = getattr(self, '_head_cache', None)
                if hc is None:
                    hc = self._head_cache = torch.full((self.C.shape[0],), float('nan'), device=self.dev)
                if live:
                    lw = (lr_f - lq_f).detach().view(B, nf)
                    lw = lw[:, :c['head_nf']] if c['head_nf'] > 0 else lw
                    ht = c['head_target']
                    if ht in ('rlme', 'bridge', 'mix'):   # the level bracket: stored rows enter the target
                        lwb = (lr_b - lq_b).detach()
                        fwd_t = lme(lw, 1)
                        nbg_t = self._count(gb, B)
                        if ht == 'bridge':
                            tgt = bridge_log_z(lw.double(), lwb.double(), gb).float()
                        else:
                            rev_t = -group_lme(-lwb, gb, B)
                            tgt = rev_t if ht == 'rlme' else c['head_bwd_w'] * rev_t + (1 - c['head_bwd_w']) * fwd_t
                        tgt = torch.where(nbg_t > 0, tgt, fwd_t)
                        lz_t = self.t.log_z(self.C[ci]).float()   # readouts only: each target's offset from log Z
                        acc.setdefault('head_tgt_fwd', []).append((fwd_t - lz_t).mean())
                        acc.setdefault('head_tgt_err', []).append((tgt - lz_t).mean())
                    else:
                        tgt = lme(lw, 1) if ht == 'lme' else lw.mean(1)
                    hc[ci] = tgt.float()
                tgt = hc[ci]
                ok = torch.isfinite(tgt)   # a condition with no live target yet adds nothing (no host sync)
                lv = self.flow.level(self.C[ci].float())
                hl = (torch.nn.functional.smooth_l1_loss(lv, torch.where(ok, tgt, lv.detach()), reduction='none')
                      * ok).sum() / ok.sum().clamp_min(1)
                loss = loss + hl
            if gp_on and gp_ri is not None:   # grad_probe: before the update, under the weights this step's loss saw
                self._grad_probe(opt, ci, xf, lr_f, gp_ri, xb, cb, lr_b, gb, gp_L)
            if c['force_w_tb'] > 0 and int(c['force_probe_every']) > 0 and s_tb % int(c['force_probe_every']) == 0:
                # force_probe_every (readout only): the TB-side and force gradients on the flow, separately, before the
                # shared clip: their norms and the cosine between them (conflict < 0, synergy > 0)
                fp_ = [p_ for p_ in self.flow_params if p_.requires_grad]
                g_r = torch.autograd.grad(loss_rest, fp_, retain_graph=True, allow_unused=True)
                g_f = torch.autograd.grad(fterm, fp_, retain_graph=True, allow_unused=True)
                nr = math.sqrt(sum(float((a_ * a_).sum()) for a_ in g_r if a_ is not None))
                nf_ = math.sqrt(sum(float((b_ * b_).sum()) for b_ in g_f if b_ is not None))
                dot = sum(float((a_ * b_).sum()) for a_, b_ in zip(g_r, g_f) if a_ is not None and b_ is not None)
                acc.setdefault('fp_gn_tb', []).append(nr)
                acc.setdefault('fp_gn_force', []).append(nf_)
                if nr > 0 and nf_ > 0:
                    acc.setdefault('fp_cos', []).append(dot / (nr * nf_))
                del g_r, g_f
            opt.zero_grad(set_to_none=True)
            hopt.zero_grad(set_to_none=True)
            loss.backward()
            if c['pw_frac'] > 0:   # the pathwise term joins the gradient before the norm and the clip read it
                for k_, v_ in self._pathwise_add(xf, cf, float(c['pw_frac']), int(c['pw_rows']), beta=bt).items():
                    acc.setdefault(k_, []).append(v_)
                calls += min(int(c['pw_rows']), xf.shape[0])   # one force per row
            gn = float(torch.nn.utils.clip_grad_norm_(self.flow_params, float('inf')))   # the norm, unclipped
            if dp and math.isfinite(gn):   # dir_probe: the training gradient as the loss left it, before the clip
                self._dir_update(live)
            gn_used, clipped = gn, False
            if c['tb_clip_rel'] > 0 and math.isfinite(gn):
                if gn_ref is not None and s_tb >= int(c['tb_clip_warm']) and gn > c['tb_clip_rel'] * gn_ref:
                    gn_used = c['tb_clip_rel'] * gn_ref
                    with torch.no_grad():
                        for p_ in self.flow_params:
                            if p_.grad is not None:
                                p_.grad.mul_(gn_used / gn)
                    n_clip += 1
                    clipped = True
                cd_ = float(c['tb_clip_decay'])
                cw_ = 0.01 if cd_ == 0.99 else 1.0 - cd_   # (1 - 0.99 is not 0.01 in floating point: the default
                gn_ref = gn_used if gn_ref is None else cd_ * gn_ref + cw_ * gn_used   # keeps its old arithmetic)
            if dp:   # per step kind over the eval interval: raw norm (finite steps) and share clipped (all steps)
                tag_ = 'live' if live else 'rp'
                if math.isfinite(gn):
                    acc.setdefault(f'gn_{tag_}', []).append(gn)
                acc.setdefault(f'clip_{tag_}', []).append(1.0 if clipped else 0.0)
            if math.isfinite(gn):
                opt.step()
                hopt.step()
            else:   # a non-finite gradient: no update (an optimiser step would make every weight NaN)
                n_nonfinite += 1
            if ema is not None:
                bt = min(tb_ema, (1.0 + s_tb) / (10.0 + s_tb))
                with torch.no_grad():
                    for e, p in zip(ema, self.flow_params):
                        e.mul_(bt).add_(p.detach(), alpha=1.0 - bt)
            for d_, ex in ema_x:
                bx = min(d_, (1.0 + s_tb) / (10.0 + s_tb))
                with torch.no_grad():
                    for e, p in zip(ex, self.flow_params):
                        e.mul_(bx).add_(p.detach(), alpha=1.0 - bx)
            s_tb += 1
            self.step += 1
            calls += B * nf if live else 0   # replay steps call no energy
            if int(c['replay']):
                acc.setdefault('replay_frac', []).append(0.0 if live else 1.0)
            self.trace_line(loss, c['tb_lr'] * mult, gn=gn)
            if self.step % c['eval_every'] == 0 or s == c['tb_steps'] - 1:
                extra = {'loss': loss.item(), 'lr': c['tb_lr'] * mult, 'calls': calls + getattr(self, '_eval_calls', 0),
                         **self._rb_stats(s), 'stored_rows': n_stored,
                         'stored_calls': n_stored + int(n_refresh) + n_kicked + refresh_calls + (
                             self._fs['boost_calls'] if getattr(self, '_fs', None) is not None else 0),
                         'clipped_steps': n_clip, 'nonfinite_steps': n_nonfinite}
                if tb_b0 < 1.0:   # this step's tempering
                    extra['tb_beta'] = round(bt, 6)
                if self.__dict__.get('hess_calls'):   # hess_est's force calls (in neither calls nor stored_calls)
                    extra['hess_calls'] = self.__dict__['hess_calls']
                if st_on:   # the continuous refresh: live store size, n over the interval just ended, rows made (one
                    # energy call each, in stored_calls); twin_calls: the held-out twins of those rows the overfit
                    # sensor reads (all of them, or the sensor slots' with ovf_sensor_every > 1), a sensor's cost like
                    # the initial twins' and the evaluations' draws, in neither calls nor stored_calls
                    extra.update(store_rows=self._st['n'], refresh_n=round(self._refresh_n, 4),
                                 refresh_calls=refresh_calls, twin_calls=getattr(self, '_twin_calls', 0))
                if getattr(self, '_fs', None) is not None:   # fresh_sense: rows read so far, extra rows made (one
                    # energy call each, in stored_calls), basins read, basins asking for extra rows now
                    D_ = self._fs_deficit()
                    extra.update(fs_reads=self._fs['reads'], fs_boost_calls=self._fs['boost_calls'],
                                 fs_probe_calls=self._fs['probe_calls'],
                                 fs_basins_read=int((self._fs['n'] > 0).sum()),
                                 fs_basins_boosted=int((self._fs_boost() > 0).sum()) if fs_boost else 0,
                                 fs_d_p90=(float(torch.quantile(D_[torch.isfinite(D_)], 0.9))
                                           if bool(torch.isfinite(D_).any()) else None))
                self._tb_s = s   # the eval's TB step (the idle-binned overfit reading)
                for k in ('pooled_lambda_b', 'pooled_knee_frac', 'tail_dropped', 'pooled_mixed_frac', 'knee_f', 'knee_b',
                          'lvl_pos'):
                    if k in stats:
                        extra[k] = float(stats[k])
                extra.update({k: round(sum(self._host(v)) / len(v), 4) for k, v in acc.items()})   # interval means
                acc = {}
                self._fw_last = extra.get('fw_err')   # the fresh misfit the relative thresholds scale with (or None)
                if int(c['replay']):   # the interval's age-binned replay readings (see the live-step sensor block)
                    A = self._age_acc.cpu().tolist()
                    self._age_acc.zero_()
                    nf_, mf_ = A[-1][0], A[-1][1]
                    tot = [sum(r[i] for r in A[:-1]) for i in range(4)]
                    if tot[0] > 0:
                        extra.update(rp_drift=round(tot[2] / tot[0], 4), rp_drift_tail=round(tot[3] / tot[0], 4))
                    for j, (n_, sm, sd, _) in enumerate(A[:-1]):
                        if n_ > 0:
                            extra[f'rp_n_a{j}'] = int(n_)
                            extra[f'rp_drift_a{j}'] = round(sd / n_, 4)
                            if nf_ > 0:
                                extra[f'rp_gap_a{j}'] = round(sm / n_ - mf_ / nf_, 4)
                if r_age > 0:   # replay_max_age: the interval's oldest drawn replay row (training and sensor draws;
                    # absent when none was drawn) and the share of the store young enough to draw now
                    if self._rp_age_max is not None:
                        extra['rp_age_max_seen'] = int(self._rp_age_max)
                    self._rp_age_max = None
                    sz_ = self._rb['size']
                    extra['rp_eligible_frac'] = (round(float(((s - self._rb['birth'][:sz_]) <= r_age).float().mean()),
                                                       4) if sz_ else 0.0)
                if tether:   # the replay-gap tether (_tether_control): k_eff from now on, and this eval's action
                    fl_, m_ = float(c['rp_gap_floor']), extra.get('fw_err')   # rp_gap_floor_rel: the floor widens
                    if float(c['rp_gap_floor_rel']) > 0 and m_ is not None and math.isfinite(m_):   # with the misfit
                        fl_ = -max(-fl_, float(c['rp_gap_floor_rel']) * m_)
                    k_eff, act_ = self._tether_control(k_eff, self._tether_reading(extra), fl_, k_set)
                    k_live = max(1, round(k_eff))   # the owner's choice: the nearest integer cadence
                    extra.update(k_eff=round(k_eff, 4), rp_tether_act=act_,
                                 **({'rp_floor': round(fl_, 4)} if float(c['rp_gap_floor_rel']) > 0 else {}))
                if gp:   # the interval's grad_probe readings (gw_*), sums zeroed
                    extra.update(self._gp_readings())
                if dp:   # the direction readout (dir_*), from running averages (not reset)
                    extra.update(self._dir_readings(opt))
                if int(c['kl_raw']) or ema_x:   # KL(p||q) of the raw weights and the extra averages, one shared draw set
                    self.flow.eval()
                    S_, sd_ = int(c['eval_samples']), 700_000 + self.step
                    q_ = {'kl_raw': self._kl_p(S_, sd_)[0]} if int(c['kl_raw']) else {}
                    if ema is not None:   # the evaluated average on the same draws, so all of these pair
                        q_['kl_ema'] = _swapped(self.flow_params, ema, lambda: self._kl_p(S_, sd_)[0])
                    for d_, ex in ema_x:
                        q_[f'kl_ema{d_:g}'] = _swapped(self.flow_params, ex, lambda: self._kl_p(S_, sd_)[0])
                    self.flow.train()
                    self._quick = q_
                _swapped(self.flow_params, ema, lambda: self.record(extra))
            if self.out_of_time():
                break
        self._eval_hook = None   # the controller acts on TB's evaluations only

    PACE_TAU = 20.0   # s: time constant of the smoothed card utilisation the pace follows

    def _pace(self, read=True):
        """gpu_util_cap: sleep the current pace. With read, the card's utilisation (NVML, every process) is read each
        call into an exponential average over ~PACE_TAU seconds of wall time, and every 5th call the pace moves by
        20 ms x (average - cap) / cap when that relative error exceeds 5%, within [0, 0.5] s (bounded both ways: no
        wait is unbounded). The average, not one reading: the card's reading swings 0-100% within seconds (other runs'
        evaluation bursts), and the earlier rule on single readings (x1.3 above the cap, x0.85 only 10 points below)
        ratcheted every run to its 0.5 s ceiling on a card averaging below the cap (zoo14, 2026-12-07: 40-60% of wall
        time asleep; replayed on a recorded 5 Hz card trace averaging 46% against cap 55: 59% asleep, this rule 0%)."""
        cap = float(self.cfg['gpu_util_cap'])
        if cap <= 0 or self.dev.type != 'cuda':
            return
        s = getattr(self, '_pace_s', 0.0)
        if read:
            import gpu_load
            u = gpu_load.util(self.dev.index or 0)
            if u is not None:
                now = time.time()
                last, ema = getattr(self, '_util_t', None), getattr(self, '_util_ema', None)
                a = 1.0 if last is None else 1.0 - math.exp(-(now - last) / self.PACE_TAU)
                self._util_ema = float(u) if ema is None else ema + a * (u - ema)
                self._util_t = now
                self._pace_n = getattr(self, '_pace_n', 0) + 1
                e = (self._util_ema - cap) / cap
                if self._pace_n % 5 == 0 and abs(e) > 0.05:
                    s = min(0.5, max(0.0, s + 0.02 * e))
                    self._pace_s = s
        if s > 0:
            time.sleep(s)
            self._step_sleep_s = getattr(self, '_step_sleep_s', 0.0) + s

    def _time_split(self):
        wall = time.time() - self.t0
        ev, sl = getattr(self, '_eval_s', 0.0), getattr(self, '_step_sleep_s', 0.0)
        n = getattr(self, '_gpu_n', 0)
        return {'wall_s': round(wall, 1), 'eval_s': round(ev, 1), 'step_sleep_s': round(sl, 1),
                'train_s': round(max(wall - ev - sl, 0.0), 1), 'train_share': round(max(wall - ev - sl, 0.0) / max(wall, 1e-9), 3),
                'gpu_busy': round(getattr(self, '_gpu_sum', 0.0) / n, 1) if n else None}

    def _gpu_sample(self):
        """Every 10th training step: the whole card's utilisation (NVML), for summary gpu_busy (None off CUDA)."""
        if self.dev.type != 'cuda' or self.step % 10:
            return
        import gpu_load
        u = gpu_load.util(self.dev.index or 0)
        if u is not None:
            self._gpu_n = getattr(self, '_gpu_n', 0) + 1
            self._gpu_sum = getattr(self, '_gpu_sum', 0.0) + u

    def trace_line(self, loss, lr, every=10, gn=None):
        """trace.jsonl: phase, step, LR and training loss every `every` steps (the evals are every eval_every); in TB
        also the flow's grad norm before any clip ('gn')."""
        self._pace()   # once per training step (gpu_util_cap)
        self._gpu_sample()
        if self.step % every == 0:
            rec = {'phase': self.phase, 'step': self.step, 'lr': lr, 'loss': loss.item()}
            if getattr(self, '_pace_s', 0.0) > 0:
                rec['pace_s'] = round(self._pace_s, 4)
            if getattr(self, '_util_ema', None) is not None:   # the smoothed card utilisation the pace follows
                rec['util_ema'] = round(self._util_ema, 1)
            if gn is not None:
                rec['gn'] = gn
            self.trace.write(json.dumps(rec) + '\n')

    def run(self, out):
        self.out = out
        os.makedirs(out, exist_ok=True)
        open(os.path.join(out, 'metrics.jsonl'), 'w').close()
        self.trace = open(os.path.join(out, 'trace.jsonl'), 'w', buffering=1)
        self.parity = open(os.path.join(out, 'parity.jsonl'), 'w', buffering=1)
        json.dump(self.cfg, open(os.path.join(out, 'config.json'), 'w'), indent=1)
        self.per_mode = open(os.path.join(out, 'per_mode.jsonl'), 'w', buffering=1)
        self.lp_file = (open(os.path.join(out, 'lineprobe.jsonl'), 'w', buffering=1)   # mle_watch / lineprobe values
                        if int(self.cfg['mle_watch']) or int(self.cfg['lineprobe']) else None)
        self.sd_file = (open(os.path.join(out, 'store_diag.jsonl'), 'w', buffering=1)   # store_diag per-basin values
                        if int(self.cfg['store_diag']) else None)
        if self.cls is not None:   # the cell classes, once (cell_classes; no RNG)
            json.dump(self.cells, open(os.path.join(out, 'cells.json'), 'w'))
        if self.start is not None:   # a saved MLE start: its MLE records, then one fresh eval of the loaded state
            s = self.start
            with open(os.path.join(out, 'metrics.jsonl'), 'a') as f:
                for r in s['mle_records'][:-1]:
                    f.write(json.dumps(r) + '\n')
            self.records = list(s['mle_records'][:-1])
            self.mle_steps, self.mle_lr_end, self.mle_trigger = s['mle_steps'], s['mle_lr_end'], s['mle_trigger']
            self.step = self.mle_steps
            self.record({'event': 'mle_end:loaded', 'from': self.cfg['init_from']})
        else:
            if int(self.cfg['mle_watch']):   # the future store children, read at every MLE eval (readout only)
                self._mlew_init()
            self.record({'event': 'init', **getattr(self, 'band_stats', {})})   # band_*: anchor_src band only
            self.run_mle()
            if self.cfg['save_mle']:   # with tb_from_ema the start saved is the averaged weights TB starts from (a run
                # loading it has no MLE average to copy, so it must find TB's starting weights in the start itself)
                ema_ = getattr(self, 'mle_ema', None) if self.cfg['tb_from_ema'] else None
                _swapped(self.flow_params, ema_, lambda: self._save_start(self.cfg['save_mle']))
        mle_end = self.records[-1]
        if self.cfg['tb_steps'] > 0 and not self.out_of_time():
            if self.cfg['tb_from_ema'] and getattr(self, 'mle_ema', None) is not None:
                with torch.no_grad():
                    for p_, e in zip(self.flow_params, self.mle_ema):
                        p_.copy_(e)
            self.run_tb()
            if self.cfg['save_tb']:   # save_tb (readout): the TB-end flow, raw weights and the evaluated EMA weights
                ema_w = getattr(self, '_tb_ema_w', None)
                os.makedirs(os.path.dirname(os.path.abspath(self.cfg['save_tb'])), exist_ok=True)
                torch.save({'cfg': dict(self.cfg), 'flow': self.flow.state_dict(),
                            'ema': [e.detach().cpu() for e in ema_w] if ema_w is not None else None,
                            'step': self.step}, self.cfg['save_tb'] + '.part')
                os.replace(self.cfg['save_tb'] + '.part', self.cfg['save_tb'])
        final_kl = None
        if int(self.cfg['final_eval_samples']) > 0:   # a large fixed-seed KL(p||q): evaluated weights and raw weights
            S_ = int(self.cfg['final_eval_samples'])
            ev_w = getattr(self, '_tb_ema_w', None) if self.phase == 'tb' else getattr(self, 'mle_ema', None)
            self.flow.eval()
            raw_ = self._kl_p(S_, 4242)
            raw_bc = self._kl_p_by_cond
            ev_ = _swapped(self.flow_params, ev_w, lambda: self._kl_p(S_, 4242)) if ev_w is not None else raw_
            ev_bc = self._kl_p_by_cond
            self.flow.train()
            # kl / kl_raw: the median over the eval conditions; per condition (evaluated weights) and its worst
            final_kl = {'samples': S_, 'kl': ev_[0], 'kl_se': ev_[1], 'kl_raw': raw_[0], 'kl_raw_se': raw_[1],
                        'weights': 'average' if ev_w is not None else 'raw',
                        'kl_by_cond': ev_bc[0], 'kl_se_by_cond': ev_bc[1], 'kl_max': max(ev_bc[0]),
                        'kl_raw_by_cond': raw_bc[0]}
        end = self.records[-1]
        tb = [r for r in self.records if r['phase'] == 'tb']
        if not tb:   # an MLE-only run (tb_steps 0): window4 = the last 4 MLE evals
            tb = [r for r in self.records if r['phase'] == 'mle' and 'train' in r]
        win, hold = {}, {}   # the last 4 TB evals' means (steadier than one eval); and the LR-hold evals' means
        c = self.cfg         # (TB LR at tb_lr, at least 500 steps past the ramp): the level before any decay
        hold_recs = [r for r in tb if abs(r.get('lr', 0) - c['tb_lr']) < 1e-12 * c['tb_lr'] + 1e-15
                     and r['step'] - self.mle_steps >= c['tb_ramp'] + 500]
        keys = ('kl_med', 'kl_mean', 'rkl_med', 'rkl_trim_med', 'lost_modes', 'mass_err_cov', 'mass_err_unc',
                'st_core_deficit', 'tst_core_deficit', 'width_t_med', 'width_kl', 'width_r2', 'within_kl',
                'small1_ratio', 'small5_ratio',
                'top_deficit', 'ghost_frac', 'logz_is_err', 'logz_head_err',
                # conditional toy (2026-12-11): worst condition and the prior's found / missed cells
                'kl_max', 'logz_head_err_max', 'cov_lost_found', 'cov_lost_missed', 'pop_err_found',
                'pop_err_missed', 'mass_err_found', 'mass_err_missed', 'strat_core_max_lr_found',
                'strat_core_max_lr_missed', 'strat_core_lost_found', 'strat_core_lost_missed',
                # condition families (2026-12-11): per cell class (cell_classes). Reading rule: a rescue class's held
                # rate (1 - cov_lost_miss_<c> / cov_of_miss_<c>) is read against miss_orph's in the same run (the
                # cells no evidence reaches: the TB-exploration floor), at MLE end and at TB end, with cov_of_<c>
                'kl_max_anch', 'kl_max_unanch') + tuple(f'{k}_{tag}' for tag in CELL_TAGS.values()
                                                       for k in ('cov_lost', 'cov_of', 'strat_core_max_lr'))
        for dst, recs in ((win, tb[-4:]), (hold, hold_recs)):
            for k in ('train', 'held'):
                for m in keys:
                    v = [r[k][m] for r in recs if r[k].get(m) is not None]
                    if v:
                        dst[f'{k}_{m}'] = sum(v) / len(v)
        for m in ('off_b_p50', 'off_b_mean', 'pull_b', 'sat_b', 'sat_f', 'coef_f', 'lvl_err', 'no_stored_frac'):
            for dst, recs in ((win, tb[-4:]), (hold, hold_recs)):
                v = [r[m] for r in recs if r.get(m) is not None]
                if v:
                    dst[m] = sum(v) / len(v)
        summ = {'config': self.cfg, 'mle_steps': self.mle_steps, 'mle_trigger': self.mle_trigger,
                # 'done' = every step ran (TB: all tb_steps; MLE-only: MLE not cut by the clock), whatever the clock
                # says after the final eval; 'time' = cut short by max_minutes
                'stopped': ('done' if (self.step - self.mle_steps >= c['tb_steps'] if c['tb_steps'] > 0
                                       else self.mle_trigger != 'time') else 'time'),
                'wall_s': round(time.time() - self.t0, 1),
                'steps': self.step, 'tb_steps_done': self.step - self.mle_steps, 'last_lr': end.get('lr'),
                'window4': win, 'hold': hold, 'hold_evals': len(hold_recs), 'first_below_kl_bar': self.first_bar, 'mle_end': mle_end, 'end': end,
                'final_kl': final_kl,
                **({'band': self.band_stats} if getattr(self, 'band_stats', None) else {}),   # anchor_src band: anchors, calls, found cells with no anchor
                # the prior's cell classes (cell_classes): cells per class, basins found at some row, anchored rows,
                # the cc separation guard's smallest barrier (kT); absent with the full prior and no own basins
                **({'prior': self.prior_summary} if self.cls is not None else {}),
                # where the wall time went (owner 2026-12-07: training share and GPU recruitment are topline speed
                # targets): evaluation (all readouts, the final KL and their pacing), the training steps' pacing
                # sleeps, and the rest (training: MLE + TB steps and host overhead); gpu_busy = the whole card's mean
                # utilisation (%, NVML, every 10th step; other processes counted), None off CUDA
                'time_split': self._time_split(),
                'params': sum(p.numel() for p in self.flow.parameters()),
                # peak GPU memory over the run (GB = 2^30 bytes; None on CPU): sizes the per-run memory caps
                'peak_mem_gb': (round(torch.cuda.max_memory_allocated(self.dev) / 2 ** 30, 3)
                                if self.dev.type == 'cuda' else None),
                'peak_mem_reserved_gb': (round(torch.cuda.max_memory_reserved(self.dev) / 2 ** 30, 3)
                                         if self.dev.type == 'cuda' else None)}
        with open(os.path.join(out, 'summary.json'), 'w') as f:
            json.dump(summ, f, indent=1)
        return summ


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--name', required=True)
    ap.add_argument('--battery', default='scratch')
    ap.add_argument('--out', default=None)
    ap.add_argument('kv', nargs='*', help='key=value overrides of DEFAULTS')
    a = ap.parse_args(argv)
    cfg = dict(DEFAULTS)
    for kv in a.kv:
        k, v = kv.split('=', 1)
        if k in RETIRED:
            raise SystemExit(f'{k}: {RETIRED[k]}')
        if k not in cfg:
            raise SystemExit(f'unknown key {k!r}; known: {sorted(cfg)}')
        if cfg[k] is None:   # an optional float (default None = off / library default): 'None' or '' keeps it off
            cfg[k] = None if v in ('None', 'none', '') else float(v)
            continue
        cfg[k] = type(cfg[k])(v) if not isinstance(cfg[k], bool) else v.lower() in ('1', 'true', 'yes')
    cfg['name'], cfg['battery'] = a.name, a.battery
    out = a.out or f"{os.environ.get('TOY_ROOT', 'D:/crystal_datasets/local_runs/toy_ladder')}/{a.battery}/{a.name}"
    return cfg, out


if __name__ == '__main__':
    cfg, out = parse(sys.argv[1:])
    print(json.dumps(cfg), flush=True)
    s = Arm(cfg).run(out)
    e = s['end']
    print(f"DONE {cfg['name']}: {s['steps']} steps ({s['mle_steps']} MLE, trigger {s['mle_trigger']}), "
          f"{s['wall_s']} s; end KL(p||q) median train {e['train']['kl_med']:.4f} held {e['held']['kl_med']:.4f}; "
          f"first below bar {s['first_below_kl_bar']}", flush=True)
