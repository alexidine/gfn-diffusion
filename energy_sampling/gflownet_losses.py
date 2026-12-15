import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from mxtaltools.dataset_utils.utils import collate_data_list
from buffer import N_FORCE_LEGS
from config_invariants import BWD_REWARD_TERMS
from protocol import POOLED_CENTERS, HEAD_CENTERS
from utils import compute_sample_overlap


def diagonal_gaussian_log_density(x, mu, sigma):
    """
    x     : (batch_size, d)
    mu    : (d,) or (batch_size, d)
    sigma : (d,) or (batch_size, d) — standard deviation (not variance!)

    Returns: (batch_size,) log-probability under diagonal Gaussian
    """
    var = sigma ** 2
    log_term = torch.log(2 * math.pi * var)
    sq_term = ((x - mu) ** 2) / var
    log_density = -0.5 * (log_term + sq_term)
    return log_density.sum(dim=1)  # sum over dimensions


def update_and_lookup_condition_log_z(condition_log_z, condition_id, log_r, log_pb, log_pf, device,
                                      step: int, log_Z_learned=None, do_update: bool = True,
                                      mode_level_stream: Optional[str] = None, rows=None):
    """
    Shared by get_gfn_forward_loss/get_gfn_backward_loss: whenever a
    ConditionLogZTracker is supplied, optionally feed it this step's
    empirical log importance weight (regardless of tb_z_source -- so the
    estimate keeps warming up even for loss groups still on the learned
    log_Z) and look up the current per-condition target for this batch.
    do_update=False skips the update but still performs the lookup, e.g.
    for backward trajectories outside phase 1/2, where log_Z_learned is
    detached from the backward TB loss (freeze_z) and the resulting
    importance weights are no longer trustworthy signal for the persistent
    estimate. Returns (None, None) when no tracker/condition_id is
    provided, so downstream code can pass these straight through to
    get_tb_loss unconditionally. step is the caller's current global
    training step (Modeller.step_ind), forwarded to
    ConditionLogZTracker.update() -- see its docstring for why the tracker's
    decay is keyed off elapsed training steps rather than elapsed calls.
    log_Z_learned, if given, also feeds ConditionLogZTracker.update_z_residual
    (same do_update gate -- an untrustworthy logw is untrustworthy for
    judging network calibration too), the per-condition monitoring signal
    behind rms_z_grad()/worst_tb_err(). Only get_gfn_forward_loss passes it -- the z-residual
    monitor is deliberately on-policy only: the Z model is trained and judged
    on forward rollouts, bwd/replay are off-policy and it's the policy
    model's job (mode retention/coverage) to fix those, not the Z model's.
    mode_level_stream ('fwd'/'bwd'/None) additionally feeds this batch's logw
    into the tracker's matching per-mode level EMA (the z_match delta gate's
    two sides) -- NOT gated by do_update, deliberately: do_update guards
    ema_logw (a gradient-feeding blend of whatever touches it), while the
    level streams are pure measurements of the CURRENT policy's mean log w on
    that stream, which is exactly what delta(c) = J_B(c) - J_F(c) compares.
    rows (bool [N], None = every row): only these rows feed the tracker (the
    level stream, ema_logw and the z residual), and none when it is all false;
    the lookup is of every row. A stage setting `temperatures` passes the rows
    drawn at the run's temperature, the tracker's one currency.
    """
    if condition_log_z is None or condition_id is None:
        return None, None

    logw = (log_r + log_pb - log_pf).detach()
    feed_cid, feed_logw, feed_z = condition_id, logw, log_Z_learned
    feed = True
    if rows is not None:
        rows = torch.as_tensor(rows, dtype=torch.bool).reshape(-1)
        feed = bool(rows.any())
        if feed:
            feed_cid = condition_id[rows.to(condition_id.device)]
            feed_logw = logw[rows.to(logw.device)]
            feed_z = None if log_Z_learned is None else log_Z_learned[rows.to(log_Z_learned.device)]
    if feed and mode_level_stream is not None:
        condition_log_z.update_mode_level(mode_level_stream, feed_cid, feed_logw, step=step)
    if feed and do_update:
        condition_log_z.update(feed_cid, feed_logw, step=step)
        if feed_z is not None:
            condition_log_z.update_z_residual(feed_cid, feed_logw, feed_z, step=step)
    log_z_target, target_mask = condition_log_z.lookup(condition_id)
    return log_z_target.to(device), target_mask.to(device)


def update_condition_best_energy(condition_log_z, condition_id, log_r, log_T_tensor,
                                 crystal_batch=None, anchor_energy_fn=None, rows=None):
    """
    Feed this step's implied energy back to ConditionLogZTracker's running
    per-condition minimum (see ConditionLogZTracker.update_best_energy).
    log_r is -E/T by construction (MolecularCrystal.energy() divides by
    temperature before base_set.py's log_reward() negates it, and
    prebuilt_sample_to_reward follows the identical convention), so the
    mixture's minimum is recovered as E = -log_r * T -- up to float32
    rounding of the round trip, which is the currency this minimum has
    always been kept in.

    The physical (anchor) minimum needs the scored batch: anchor_energy_fn
    (Modeller._anchor_energy_phys) reads E_anchor off `crystal_batch`, or
    returns None on a run with no prior_flow, where the tracker aliases the
    two minima. With a prior_flow and no batch (return_exp=False) it raises.
    anchor_energy_fn=None passes no physical leg at all, which the tracker
    refuses on a run with a prior_flow. No-op when no tracker/condition_id is
    provided. rows (bool [N], None = every row): only these rows are fed, and
    none when it is all false (update_and_lookup_condition_log_z).
    """
    if condition_log_z is None or condition_id is None:
        return

    temperature = 10 ** log_T_tensor.detach()
    energy = -log_r.detach() * temperature
    energy_phys = anchor_energy_fn(crystal_batch) if anchor_energy_fn is not None else None
    if rows is not None:
        rows = torch.as_tensor(rows, dtype=torch.bool).reshape(-1)
        if not bool(rows.any()):
            return
        condition_id = condition_id[rows.to(condition_id.device)]
        energy = energy.reshape(-1)[rows.to(energy.device)]
        if energy_phys is not None:
            energy_phys = torch.as_tensor(energy_phys).reshape(-1)[rows.to(torch.as_tensor(energy_phys).device)]
    condition_log_z.update_best_energy(condition_id, energy, energy_phys=energy_phys)


def get_loss_reward(log_T_tensor, log_reward_fn, mol_batch, return_exp, states, no_grad: bool = True):
    x_T = states[:, -1]  # terminal state
    if no_grad:
        x_T = x_T.detach()
        ctx = torch.no_grad()
    else:
        ctx = torch.enable_grad()

    with ctx:
        if return_exp:
            log_r, crystal_batch = log_reward_fn(x_T, mol_batch, log_T_tensor, return_exp, keep_grads=not no_grad)
            crystal_batch = crystal_batch.detach().to('cpu')
        else:
            log_r = log_reward_fn(states[:, -1], mol_batch, log_T_tensor, return_exp, keep_grads=not no_grad)
            crystal_batch = None

    if no_grad:
        log_r = log_r.detach()

    return crystal_batch, log_r


FORCE_LEG_NAMES = ('flow', 'phys', 'bound')   # = MolecularCrystal.REWARD_LEGS


def remix_force_legs(legs, lam: float):
    """[B, dim] d log R / d x_T at mixing weight `lam`, composed from stored
    force legs [B, N_FORCE_LEGS, dim] (flow, phys, bound; each the gradient of
    that leg's log-reward contribution, see terminal_force_legs). A NaN row
    stays NaN (the consumer masks it). Endpoints are taken EXACTLY, as
    generator_energy takes them: at lam = 0 the physical leg is never read
    (on a clashed row it is a zeroed non-finite gradient), at lam = 1 the
    flow leg is never read -- so a flow-free run (flow leg 0, lam 1) gets
    phys + bound, bitwise the single-column force it stored before."""
    if legs.dim() != 3 or legs.shape[1] != N_FORCE_LEGS:
        raise ValueError(f"force legs must be [B, {N_FORCE_LEGS}, dim], got {tuple(legs.shape)}")
    flow, phys, bound = legs[:, 0], legs[:, 1], legs[:, 2]
    lam = float(lam)
    if lam == 0.0:
        mixed = flow
    elif lam == 1.0:
        mixed = phys
    else:
        mixed = (1.0 - lam) * flow + lam * phys
    return mixed + bound


def terminal_force_legs(log_T_tensor, energy_function, mol_batch, states):
    """Per-leg d log R / d x_T at the rollout's terminal, [B, N_FORCE_LEGS, dim]
    in FORCE_LEG_NAMES order, for the replay buffer's force_legs column
    (replay_loss_coeffs.stored_force_k). One extra reward call with the
    terminal as a leaf; the legs are captured from generator_energy
    (energy_function.capture_reward_legs, energy units) and each leg's
    log-reward contribution -leg / T is differentiated on its own, so a stored
    row can be re-mixed at any later lambda (remix_force_legs) without an
    energy call. An energy without legs (the toys) yields (0, 0, total): the
    bounding slot carries weight 1 at EVERY lambda, so it remixes to the total
    everywhere (the physical slot would vanish at lambda = 0).

    Sanitised with nan_to_num PER LEG (a clashed ELJ row has a non-finite
    physical force and a finite flow force, and the flow leg must survive for
    the lambda = 0 endpoint) and the sanitised fraction reported per leg, so
    the filter is never invisible. The norm stats are of the force at the
    energy function's CURRENT lambda. Returns (legs detached, stats)."""
    x_T = (states[:, -1] if states.dim() == 3 else states).detach().clone().requires_grad_(True)
    capture = getattr(energy_function, 'capture_reward_legs', None)
    with torch.enable_grad():
        if capture is None:
            log_r = energy_function.log_reward(x_T, mol_batch, log_T_tensor, False, keep_grads=True)
            scalars = [None, None, log_r]
        else:
            with capture() as captured:
                energy_function.log_reward(x_T, mol_batch, log_T_tensor, False, keep_grads=True)
            if not captured:
                raise RuntimeError("terminal_force_legs: the reward call captured no legs "
                                   "(generator_energy did not run under capture_reward_legs)")
            legs_e = torch.cat(captured, dim=0)                       # [B, 3], energy units
            if legs_e.shape != (x_T.shape[0], N_FORCE_LEGS):
                raise RuntimeError(f"terminal_force_legs: captured legs {tuple(legs_e.shape)} do not "
                                   f"pair with the {x_T.shape[0]} terminals")
            # energy() divides the total by 10 ** log_T; the legs are captured
            # before that, so divide here -- the flow leg is flow.energy * T and
            # comes out temperature-free, the physical and bounding legs temper
            T = (10.0 ** log_T_tensor.to(legs_e.device).float()).reshape(-1)
            if T.shape[0] != legs_e.shape[0]:
                raise RuntimeError(f"terminal_force_legs: {T.shape[0]} temperatures for "
                                   f"{legs_e.shape[0]} rows")
            legs_logr = -legs_e / T.unsqueeze(-1)
            scalars = [legs_logr[:, i] for i in range(N_FORCE_LEGS)]
        grads = []
        for s in scalars:
            if s is None or not s.requires_grad:
                grads.append(torch.zeros_like(x_T))
                continue
            g = torch.autograd.grad(s.sum(), x_T, retain_graph=True, allow_unused=True)[0]
            grads.append(torch.zeros_like(x_T) if g is None else g)
    legs = torch.stack(grads, dim=1).detach()                        # [B, 3, dim]
    finite = torch.isfinite(legs).all(-1)                            # [B, 3]
    legs = torch.nan_to_num(legs, nan=0.0, posinf=0.0, neginf=0.0)
    lam = float(getattr(energy_function, 'lambda_mix', 1.0))
    norms = remix_force_legs(legs, lam).norm(dim=-1)
    stats = {'force/nonfinite_frac': (~finite.all(-1)).float().mean(),
             'force/norm_mean': norms.mean(), 'force/norm_max': norms.max()}
    for i, name in enumerate(FORCE_LEG_NAMES):
        stats[f'force/nonfinite_frac_{name}'] = (~finite[:, i]).float().mean()
    return legs, stats


def arm_reward_grad_hook(log_r, clip: float, prefix: str):
    """SANITISE d loss / d log R AT THE SOURCE, ALWAYS, and REPORT what was
    sanitised. The one arm that ever ran reward_grads (qm9c_lgp_fpg, 2026-08-28)
    aborted on 50 consecutive non-finite gradients from its first step: a
    clashed ELJ sample has a NaN d log R / d x_T and `clamp` passes NaN straight
    through. nan_to_num turns that row's reward gradient into zero (a dropped
    row, not a poisoned batch) and {prefix}/nonfinite_frac says how many rows
    were dropped, so the filter can never be invisible. The clip is optional
    (0 = off) and applies AFTER sanitising. Returns the stats dict the hook
    fills in during backward (detached scalars)."""
    stats = {}

    def _hook(g, _c=float(clip), _st=stats, _p=prefix):
        finite = torch.isfinite(g)
        _st[f'{_p}/nonfinite_frac'] = (~finite).float().mean()
        g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
        ga = g.abs()
        _st[f'{_p}/abs_mean'] = ga.mean()
        _st[f'{_p}/abs_max'] = ga.max()
        if _c > 0:
            _st[f'{_p}/clipped_frac'] = (ga > _c).float().mean()
            g = g.clamp(-_c, _c)
        return g

    log_r.register_hook(_hook)
    return stats


def soft_clip(x, cutoff):
    abs_x = x.abs()
    sign_x = x.sign()
    # Match value and slope at cutoff using a shifted log
    delta = abs_x - cutoff
    clipped = cutoff + torch.log1p(delta.clip(min=1e-3))  # log1p = log(1 + x), safer numerically
    return torch.where(abs_x <= cutoff, x, sign_x * clipped)


def combine_block_grads(g_c, g_o, rho: float = 1.0, pcgrad: bool = False):
    """The balanced MLE step's gradient (nf orient_grad_balance; train.py::Modeller.step_loss): rho g_O/|g_O| +
    g_C/|g_C| over one parameter list (None entries: no gradient), |.| the global norm over every entry. pcgrad: when
    the unit gradients conflict (cos < 0) each first loses its component along the other. A zero gradient stays zero.
    Returns (gradients, a list with None where both inputs are None; stats: norm_C, norm_O, cos)."""
    def flat_norm(gs):
        return torch.sqrt(sum((g.double() ** 2).sum() for g in gs if g is not None) + 0.0)

    n_c, n_o = flat_norm(g_c), flat_norm(g_o)
    dot = sum((a.double() * b.double()).sum() for a, b in zip(g_c, g_o) if a is not None and b is not None) + 0.0
    tiny = 1e-30
    cos = dot / torch.clamp(n_c * n_o, min=tiny)
    s_c, s_o = 1.0 / torch.clamp(n_c, min=tiny), 1.0 / torch.clamp(n_o, min=tiny)
    # unit gradients u_C = s_c g_C, u_O = s_o g_O; pcgrad: u_C - cos u_O and u_O - cos u_C (cos < 0 only)
    k = cos if (pcgrad and float(cos) < 0) else torch.zeros_like(cos)
    c_on_c, c_on_o = s_c - rho * k * s_c, rho * s_o - k * s_o   # coefficients of g_C and g_O in the result
    out = []
    for a, b in zip(g_c, g_o):
        if a is None and b is None:
            out.append(None)
            continue
        t = (torch.zeros_like(b) if a is None else a * c_on_c.to(a.dtype))
        if b is not None:
            t = t + b * c_on_o.to(b.dtype)
        out.append(t)
    return out, {'norm_C': float(n_c), 'norm_O': float(n_o), 'cos': float(cos)}


def combine_branch_terms(losses, loss_clip):
    """
    Combine a branch's per-row loss TERMS into one per-row loss.

    SUM, not mean. A coefficient therefore means what it says: a term's
    contribution to the branch is `coeff * term`, independent of how many OTHER
    terms happen to be active.

    IT USED TO BE A MEAN (changed 2026-08-26, owner call), and that made every
    coefficient secretly `coeff / n_active`. `losses` is assembled by
    coefficient-gated appends (`if loss_coeffs.emp_z > 0: losses.append(...)`),
    so its LENGTH is a function of which coefficients are nonzero -- and under a
    mean, setting ANY term to 0 silently AMPLIFIED every surviving term in that
    branch by n/(n-1). That is how a Z sidecar carrying exactly zero policy
    gradient (its target is detached and models/gfn.py _condition_flow detaches
    the conditioner) doubled the forward VarGrad policy gradient merely by being
    switched off: it acted through its PRESENCE in this list, not through its
    gradient. Adam does not absorb it either, because the fused step is a
    WEIGHTED SUM of branch losses, so rescaling one branch changes the fwd:bwd
    ratio rather than the global scale.

    ⚠ CONSEQUENCE FOR READING OLD RUNS: on a branch with n_active = 2 every
    coefficient was effectively HALVED before this change. Two-term-both-sides
    configs are uniformly 2x (Adam-absorbed, weight decay is off); a config whose
    branches differ in term count -- e.g. fwd {vg_lb, emp_z} against bwd {vg_lb}
    once level_gap is 0 -- shifts its fwd:bwd RATIO by 2x, which is real.
    Repo-wide audit at the time of the change: 203 branch-rows had n_active >= 2
    and every one of them was exactly 2, so 2.0x is the maximum factor.

    soft_clip is elementwise on the [n_terms, B] stack, i.e. it still bounds each
    TERM individually; the combined row is bounded by n_active x that cutoff.
    """
    stacked = torch.stack(losses)
    if loss_clip != -1:
        stacked = soft_clip(stacked, loss_clip)
    return stacked.sum(dim=0)


#: <branch>_loss_coeffs.score_force (bwd, replay): where a row's d log R / d x comes from. 'live': a grad-enabled reward
#: call on the rows this step; 'stored': recorded with the row (replay: the buffer's force column, written at admission
#: by train.py::Modeller._admission_force_legs; bwd: the prior row's force, not wired yet)
SCORE_FORCE_SOURCES = ('live', 'stored')


def aux_term_coeffs(loss_coeffs):
    """(score,): the score-matching weight of a branch's loss_coeffs (0.0 when absent). Trained OUTSIDE the
    frac-weighted branch mix (train.py::Modeller.fused_train_step adds gfn._aux_terms), like the pooled term. The
    pathwise term has its own settings (pathwise_settings) and returns parameter gradients (pathwise_term)."""
    return (float(getattr(loss_coeffs, 'score', 0.0) or 0.0),)


def live_reward_force(log_reward_fn, x, mol_batch, log_T_tensor):
    """(d log R / d x [N, dim], log R [N]), both detached, from one grad-enabled reward call with x as a leaf. A row
    whose reward or force is not finite keeps NaN (score_matching_rows counts it)."""
    x = x.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        log_r = log_reward_fn(x, mol_batch, log_T_tensor.to(x.device), False, keep_grads=True)
        g, = torch.autograd.grad(log_r.sum(), x, allow_unused=True)
    if g is None:
        g = torch.zeros_like(x)
    g = g.detach()
    bad = ~torch.isfinite(log_r.detach())
    if bad.any():
        g[bad] = float('nan')
    return g, log_r.detach()


def score_matching_rows(g_q, g_r, beta: float, live_idx=None):
    """Score matching per row: r = g_q - g_R on the live rows (live_idx; None = all), Huber of its norm with knee
    beta: 0.5 |r|^2 for |r| <= beta, beta (|r| - beta / 2) beyond (beta <= 0: no cap). g_R is a target (detached).
    A row whose g_R is not finite contributes 0. Returns (loss: the mean over the finite rows, stats)."""
    g_r = g_r.detach().to(g_q.dtype)
    ok = torch.isfinite(g_r).all(-1)
    g_r = torch.nan_to_num(g_r, nan=0.0, posinf=0.0, neginf=0.0)
    if live_idx is not None:
        g_q, g_r = g_q.index_select(-1, live_idx), g_r.index_select(-1, live_idx)
    r = g_q - g_r
    norm = r.norm(dim=-1)
    rows = (torch.where(norm <= beta, 0.5 * norm * norm, beta * (norm - 0.5 * beta)) if beta > 0
            else 0.5 * norm * norm)
    rows = torch.where(ok, rows, torch.zeros_like(rows))
    n_ok = int(ok.sum())
    loss = rows.sum() / max(n_ok, 1)
    with torch.no_grad():
        nq, nr = g_q.norm(dim=-1), g_r.norm(dim=-1)
        sel = ok & (nr > 0) & (nq > 0)
        stats = {'score_bad_frac': 1.0 - ok.float().mean(),
                 'score_capped_frac': ((norm > beta) & ok).float().mean() if beta > 0 else torch.zeros(()),
                 'score_gq_norm': nq[ok].mean() if n_ok else torch.zeros(()),
                 'score_gr_norm': nr[ok].mean() if n_ok else torch.zeros(()),
                 'score_resid_rel': (norm[sel] / nr[sel]).median() if sel.any() else torch.zeros(()),
                 'score_cos': ((g_q * g_r).sum(-1)[sel] / (nq * nr)[sel]).mean() if sel.any() else torch.zeros(())}
    return loss, stats


def branch_score_term(loss_coeffs, gfn, x, condition, mol_batch, g_r):
    """(coeff * score-matching loss, stats) of a branch's rows x (standard frame) against their g_R, or (None, {}) when
    the branch's `score` is 0. The score is the policy's (gfn.score, graph kept), on `score_rows` rows drawn uniformly
    without replacement (0 or absent: every row; the double backward costs about twice a log q pass per row)."""
    coeff = aux_term_coeffs(loss_coeffs)[0]
    if coeff <= 0:
        return None, {}
    k = int(getattr(loss_coeffs, 'score_rows', 0) or 0)
    if 0 < k < x.shape[0]:
        idx = torch.randperm(x.shape[0], device=x.device)[:k].sort().values
        x, condition, g_r = x[idx], condition[idx], g_r.to(x.device)[idx]
        if mol_batch is not None:
            mol_batch = mol_batch.subsample_new_batch(idx.to(mol_batch.pos.device) if hasattr(mol_batch, 'pos')
                                                      else idx)
    g_q = gfn.score(x, condition, mol_batch)
    loss, stats = score_matching_rows(g_q, g_r.to(g_q.device), float(getattr(loss_coeffs, 'score_beta', 10.0)),
                                      live_idx=getattr(gfn, 'live_idx', None))
    stats['score'] = loss.detach()
    return coeff * loss, stats


#: <branch>_loss_coeffs pathwise keys (fwd, bwd, replay) and their code defaults (pathwise_settings). pathwise: the
#: term's weight; pathwise_norm_frac: in its place, the term's policy-gradient norm as a fraction of the norm of the
#: step's other gradient on the same parameters (train.py::Modeller._apply_pathwise_grads); pathwise_entropy: the
#: weight of log q in the row loss (1 = reverse KL, 0 = energy descent); pathwise_grad_clip: cap on each row's
#: |d(row loss)/dx| (0 = off); pathwise_rows: rows per step (0 = every row of the branch's batch; fwd: batch_size);
#: pathwise_row_cap: cap on each row's parameter-gradient norm, in multiples of the rows' median (0 = off).
PATHWISE_DEFAULTS = dict(pathwise=0.0, pathwise_norm_frac=0.0, pathwise_entropy=1.0, pathwise_grad_clip=0.0,
                         pathwise_rows=0, pathwise_row_cap=0.0, pathwise_base_cap=0.0)


def pathwise_settings(loss_coeffs):
    """A branch's pathwise settings (PATHWISE_DEFAULTS under its loss_coeffs; None reads the default), or None when
    the term is off: pathwise and pathwise_norm_frac both 0. Both > 0 is refused (two doses)."""
    s = {}
    for k, d in PATHWISE_DEFAULTS.items():
        v = getattr(loss_coeffs, k, None)
        s[k] = type(d)(d if v is None else v)
    if s['pathwise'] <= 0 and s['pathwise_norm_frac'] <= 0:
        return None
    if s['pathwise'] > 0 and s['pathwise_norm_frac'] > 0:
        raise ValueError(f"pathwise {s['pathwise']:g} and pathwise_norm_frac {s['pathwise_norm_frac']:g}: one dose, "
                         f"not both")
    return s


def policy_parameters(gfn):
    """The policy's trainable parameters, the set the pathwise term's gradient and its dose are measured on: the
    forward_policy and conditions_embedding_model groups (an NF policy's flow blocks and condition encoders; not its
    level head, flow_model). Deduplicated, in module order."""
    seen, out = set(), []
    for name in ('forward_policy', 'conditions_embedding_model'):
        mod = getattr(gfn, name, None)
        if mod is None:
            continue
        for p in mod.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


def grad_sq_norm(grads):
    """sum of |g|^2 over a list of gradients (None skipped), float64 0-d."""
    total = torch.zeros((), dtype=torch.float64)
    for g in grads:
        if g is not None:
            total = total + (g.detach().double() ** 2).sum().cpu()
    return total


def pathwise_param_grads(x_live, g, ok, params, row_cap: float = 0.0):
    """The parameter gradient of the mean over the ok rows of g_i . x_i(theta): x_live [n, dim] carries its graph to
    params, g [n, dim] is each row's d(row loss)/dx (detached, 0 off ok), so this is the gradient of the mean row loss
    through x. row_cap > 0: each ok row's parameter-gradient norm |J_i^T g_i| is measured (one backward per row) and
    capped at row_cap times the rows' median, then one weighted backward forms the sum. Returns (grads [one per param,
    None where unreached], or None when no row is ok; stats: row_norm_median, row_top_share = the largest row's share
    of the summed squared row norms before the cap, row_capped_frac)."""
    n_ok = int(ok.sum())
    if n_ok == 0:
        return None, {}
    w = ok.to(g.dtype) / n_ok
    stats = {}
    if row_cap > 0:
        rows = ok.nonzero().flatten().tolist()
        norms = []
        for i in rows:
            gi = torch.autograd.grad((x_live[i] * g[i]).sum(), params, retain_graph=True, allow_unused=True)
            norms.append(grad_sq_norm(gi).sqrt())
        nu = torch.stack(norms)
        keep = torch.clamp(float(row_cap) * nu.median() / nu.clamp_min(1e-300), max=1.0)
        w = w.clone()
        w[rows] = w[rows] * keep.to(w.device, w.dtype)
        sq = nu * nu
        stats = {'row_norm_median': float(nu.median()),
                 'row_top_share': float(sq.max() / sq.sum().clamp_min(1e-300)),
                 'row_capped_frac': float((keep < 1.0).double().mean())}
    grads = torch.autograd.grad((x_live * (g * w.unsqueeze(-1))).sum(), params, allow_unused=True)
    return list(grads), stats


def pathwise_term(settings, gfn, log_reward_fn, condition, mol_batch, log_T_tensor, x=None):
    """THE PATHWISE REVERSE-KL TERM on one branch's rows, returned as parameter gradients (NF policy). Row loss
    l = entropy * log q(x | c) - log R(x) at a reparameterised x = T_theta(z | c), differentiated through x only (log
    q's parameters held fixed: sticking the landing), so d mean(l) / d theta = mean_i (entropy d log q/dx - d log R/dx)_i
    . dx_i/d theta, x's derivative at its base point z held fixed (NFPolicy.pathwise_draw, by the implicit function
    theorem). x None (on-policy): a fresh draw. x [n, dim] (off-policy, stored rows): the rows themselves.
    log R and its force come from one grad-enabled reward call at a detached copy of x (live_reward_force) at
    log_T_tensor [n] (log10 T per row). A row whose reward, density or force is not finite is dropped. settings
    (pathwise_settings): pathwise_rows draws that many rows uniformly without replacement (0: all); pathwise_grad_clip
    caps each row's |dl/dx|; pathwise_base_cap caps each row's force carried into base space, |J^-T dl/dx|, at that
    multiple of the rows' median inside the one backward (NFPolicy.pathwise_draw); pathwise_row_cap bounds each row's
    parameter gradient (pathwise_param_grads, one backward per row). Returns
    {'params' (policy_parameters), 'grads' (at unit weight; None when no row survived), 'settings', 'stats'}, stats
    (floats): loss (mean l), log_r, log_q, bad_frac, force_norm (mean |dl/dx| before the clip), x_clipped_frac, rows,
    grad_norm (|grads|), force_top_share (the largest ok row's share of the summed |dl/dx|^2 before the clip), under a
    base cap base_top_share (the same share of the base-space force) and base_capped_frac, and the row_* stats under a
    row cap."""
    n = int(condition.shape[0])
    k = int(settings['pathwise_rows'])
    if 0 < k < n:
        idx = torch.randperm(n, device=condition.device)[:k].sort().values
        condition = condition[idx]
        log_T_tensor = log_T_tensor.reshape(-1)[idx.to(log_T_tensor.device)]
        x = None if x is None else x[idx.to(x.device)]
        if mol_batch is not None:
            mol_batch = mol_batch.subsample_new_batch(idx.to(mol_batch.pos.device) if hasattr(mol_batch, 'pos')
                                                      else idx)
    base_stats = {}
    bcap = float(settings['pathwise_base_cap'])
    x_live, log_q, g_q = (gfn.pathwise_draw(condition, mol_batch, x, base_cap=bcap, base_stats=base_stats) if bcap > 0
                          else gfn.pathwise_draw(condition, mol_batch, x))
    g_r, log_r = live_reward_force(log_reward_fn, x_live.detach(), mol_batch, log_T_tensor.reshape(-1))
    ent = float(settings['pathwise_entropy'])
    log_r = log_r.reshape(-1).to(x_live.device, log_q.dtype)
    g = ent * g_q.to(x_live.dtype) - g_r.to(x_live.device, x_live.dtype)
    ok = torch.isfinite(log_r) & torch.isfinite(log_q) & torch.isfinite(g).all(-1)
    g = torch.where(ok.unsqueeze(-1), g, torch.zeros_like(g))
    gn = g.norm(dim=-1)
    clip = float(settings['pathwise_grad_clip'])
    clipped = torch.zeros_like(ok)
    if clip > 0:
        scale = torch.clamp(clip / gn.clamp_min(1e-30), max=1.0)
        clipped = ok & (scale < 1.0)
        g = g * scale.unsqueeze(-1)
    params = policy_parameters(gfn)
    grads, row_stats = pathwise_param_grads(x_live, g, ok, params, float(settings['pathwise_row_cap']))
    n_ok = int(ok.sum())
    with torch.no_grad():
        rows = ent * log_q - log_r

        def _mean(t):
            return float(t[ok].mean()) if n_ok else float('nan')
        stats = {'loss': _mean(rows), 'log_r': _mean(log_r), 'log_q': _mean(log_q), 'force_norm': _mean(gn),
                 'bad_frac': 1.0 - float(ok.float().mean()), 'rows': float(ok.numel()),
                 'x_clipped_frac': float(clipped.float().mean()),
                 'force_top_share': float((gn[ok] ** 2).max() / (gn[ok] ** 2).sum().clamp_min(1e-30)) if n_ok else 0.0,
                 **base_stats,
                 'grad_norm': float(grad_sq_norm(grads).sqrt()) if grads is not None else 0.0, **row_stats}
    return {'params': params, 'grads': grads, 'settings': settings, 'stats': stats}


def get_gfn_forward_loss(loss_coeffs,
                         initial_state,
                         gfn,
                         log_reward_fn,
                         discretizer,
                         mol_batch,
                         log_T_tensor,
                         exploration_std=None,
                         return_exp=False,
                         condition=None,
                         repeats=1,
                         report_losses: bool = False,
                         condition_log_z=None,
                         condition_id=None,
                         tb_z_source: str = 'learned',
                         step: int = 0,
                         anchor_energy_fn=None,
                         tracker_rows=None,
                         group_by_temperature: bool = False,
                         ):
    """
    anchor_energy_fn: reads the per-row anchor currency off the scored batch for
    condition_log_z's physical minimum -- see update_condition_best_energy. Needs
    return_exp=True whenever the energy function carries a prior_flow.

    tracker_rows (bool [N], None = every row): the rows that feed condition_log_z
    (update_and_lookup_condition_log_z, update_condition_best_energy).
    group_by_temperature: the condition-grouped emp_z / VarGrad estimate, z_level
    and the group stats group rows by (condition_id, log_T_tensor)
    (condition_temperature_groups) instead of condition_id; with one temperature
    the groups and their order are condition_id's.

    freeze_policy/freeze_z (read from loss_coeffs, the single source of
    truth -- scheduled per phase like every other coefficient): forcibly
    detach log_pf/log_pb (all downstream loss terms) or log_Z_learned/
    log_flow, applied uniformly right after they're computed. They replace
    the old tb_z (0/1/2) flag entirely: freeze_z == old tb_z 0 (train the
    policy, Z detached), freeze_policy == old tb_z 2 (train Z only), neither
    == old tb_z 1 (train both). Because the detach happens once, at the
    source, the freeze holds regardless of which other loss terms (vg_lb,
    db, subtb, emp_z, mle...) happen to be active, rather than relying on
    every term individually respecting it. freeze_policy is additionally
    threaded into get_traj_fwd so the conditioner->flow path is detached
    too (gfn._update_log_flow), leaving only flow_model's own parameters to
    receive gradient.
    """
    freeze_policy = getattr(loss_coeffs, 'freeze_policy', 0) > 0.5
    freeze_z = getattr(loss_coeffs, 'freeze_z', 0) > 0.5

    condition = condition.to(gfn.device)
    log_T_tensor = log_T_tensor.to(gfn.device)
    _path_k = int(getattr(loss_coeffs, 'path_grad_last_k', 0) or 0)
    _path_live = loss_coeffs.traj_grads != 0 or _path_k > 0
    # RESHAPED REWARD PATH (fwd_loss_coeffs.reward_grad_gate / reward_grad_force_clip).
    # The plain reward path lets d log R / d x_T reach the live terminal through
    # the energy graph, weighted per row by d loss / d log R. Measured on the
    # frozen mip checkpoint (2026-09-18): that push is set by ~1% of rows (clash
    # forces 100x the median) and 30% of it moves UNDER-dense samples away from
    # states that should gain probability. The reshaped path scores the reward
    # on a DETACHED copy of the terminal, takes the per-row force by autograd,
    # clips its norm per row (reward_grad_force_clip, 0 = off), zeroes it on rows
    # whose TB residual is at or below reward_grad_gate (null = off), and injects
    # the result onto the live terminal through a surrogate term of zero value.
    # The loss's own d loss / d log R (Huber knee, IW weights, whatever the loss
    # did) is taken by autograd too, so nothing about the weighting is assumed.
    _rg_on = float(getattr(loss_coeffs, 'reward_grads', 0) or 0) != 0
    _rg_gate = getattr(loss_coeffs, 'reward_grad_gate', None)
    _rg_gate = None if _rg_gate is None else float(_rg_gate)
    _rg_fclip = float(getattr(loss_coeffs, 'reward_grad_force_clip', 0) or 0)
    _rg_reshape = _rg_on and (_rg_gate is not None or _rg_fclip > 0)
    if _rg_reshape and not _path_live:
        raise ValueError("fwd_loss_coeffs.reward_grad_gate / reward_grad_force_clip reshape the "
                         "reward path onto the LIVE terminal: set path_grad_last_k > 0 (or traj_grads)")
    if _rg_reshape and freeze_policy:
        raise ValueError("fwd_loss_coeffs.reward_grad_gate / reward_grad_force_clip need a trained "
                         "policy on this branch: freeze_policy must be 0")
    # SCORE MATCHING on the fresh draws (fwd_loss_coeffs.score; NF policy). It trains the policy whatever
    # freeze_policy says (freeze_policy detaches this branch's TB terms only) and lands in gfn._aux_terms, which
    # fused_train_step adds OUTSIDE the frac mix. One grad-enabled reward call at the draw serves the TB reward
    # (detached) and the rows' force; no call when it is off, or under no_grad (a readout). The forward pathwise term
    # is not made here: train.py::Modeller._pathwise_fresh_step draws its own rows every fused step (pathwise_term).
    _sm_coeff = aux_term_coeffs(loss_coeffs)[0]
    _aux_on = _sm_coeff > 0 and torch.is_grad_enabled()
    _aux_stats = {}
    if _aux_on and (_rg_on or _path_live):
        raise ValueError("fwd_loss_coeffs.score with reward_grads, traj_grads or path_grad_last_k: the score term "
                         "owns the reward's gradient on this branch")
    # PATH-GRADIENT DIAGNOSTIC. When any rollout step is live, record the
    # per-step ||dL/dx_{i+1}|| (batch mean) as it flows back through the
    # reparameterised chain. Consumed by train.py's ten-step report as
    # pathgrad/state_grad_step{i}; a growing norm toward EARLIER steps is the
    # Jacobian product doing what the old 'very destabilizing' verdict only
    # inferred. Stashed on the model, the same pattern as _live_fwd: the hook
    # fires in backward, after loss_dict is built.
    if _path_live and report_losses:
        _stats = {}

        def _state_grad_hook(i, g, _stats=_stats):
            gn = torch.linalg.vector_norm(g.detach(), dim=-1)
            _stats[f'pathgrad/state_grad_step{i}'] = gn.mean()
            _stats[f'pathgrad/state_grad_max_step{i}'] = gn.max()

        gfn._path_grad_stats = _stats
    else:
        _state_grad_hook = None
    gfn.path_grad_scale_live = float(getattr(loss_coeffs, 'path_grad_scale', 1) if getattr(loss_coeffs, 'path_grad_scale', 1) is not None else 1) != 0
    try:
        (states, log_pfs, log_pbs, log_flow) = gfn.get_traj_fwd(initial_state,
                                                                discretizer,
                                                                exploration_std,
                                                                condition,
                                                                mol_batch,
                                                                detach_traj=loss_coeffs.traj_grads == 0,
                                                                return_gauss_params=False,
                                                                freeze_policy=freeze_policy,
                                                                path_grad_last_k=_path_k,
                                                                state_grad_hook=_state_grad_hook,
                                                                )
    finally:
        gfn.path_grad_scale_live = True
    log_Z_learned = log_flow[:, 0]

    if _aux_on:
        _x_src = states[:, -1].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            if return_exp:
                _log_r_live, crystal_batch = log_reward_fn(_x_src, mol_batch, log_T_tensor, return_exp,
                                                           keep_grads=True)
                crystal_batch = crystal_batch.detach().to('cpu')
            else:
                _log_r_live = log_reward_fn(_x_src, mol_batch, log_T_tensor, return_exp, keep_grads=True)
                crystal_batch = None
        log_r = _log_r_live.detach()
        _aux = {}
        _g_r = torch.autograd.grad(_log_r_live.sum(), _x_src, allow_unused=True)[0]
        _g_r = torch.zeros_like(_x_src) if _g_r is None else _g_r.detach().clone()
        _g_r[~torch.isfinite(log_r)] = float('nan')
        _aux['fwd_score'], _st = branch_score_term(loss_coeffs, gfn, _x_src.detach(), condition, mol_batch, _g_r)
        _aux_stats.update(_st)
        gfn._aux_terms = {**(getattr(gfn, '_aux_terms', None) or {}), **_aux}
    elif _rg_reshape:
        # the reward is scored on a LEAF copy of the terminal: its graph ends
        # there, so the plain reward path cannot reach the policy. The force is
        # read off that graph once; the loss sees a second leaf (log_r) whose
        # d loss / d log R is read by autograd; the two are recombined below.
        _x_leaf = states[:, -1].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            if return_exp:
                _log_r_force, crystal_batch = log_reward_fn(_x_leaf, mol_batch, log_T_tensor, return_exp, keep_grads=True)
                crystal_batch = crystal_batch.detach().to('cpu')
            else:
                _log_r_force = log_reward_fn(_x_leaf, mol_batch, log_T_tensor, return_exp, keep_grads=True)
                crystal_batch = None
        log_r = _log_r_force.detach().clone().requires_grad_(True)
    else:
        crystal_batch, log_r = get_loss_reward(log_T_tensor,
                                               log_reward_fn,
                                               mol_batch,
                                               return_exp,
                                               states,
                                               no_grad=loss_coeffs.reward_grads == 0
                                               )
    # OPTIONAL per-sample clip on the REWARD's own gradient path, separate from
    # the global grad clip. Defaults to 0 = off, so this is inert unless asked
    # for. Rationale: with reward_grads on, d log R / d x_T for an LJ-type
    # energy is near-singular whenever atoms clash, so a handful of overlapping
    # samples can dominate the whole batch gradient. That is a DIFFERENT
    # destabilizer from the BPTT-Jacobian one path_grad_last_k addresses, and
    # the global clip cannot separate them -- by the time gradients are summed
    # at the parameters the reward path is indistinguishable from the density
    # path. Clipping at the source keeps a clashed sample's contribution
    # bounded without silencing the rest of the batch.
    _rg_clip = float(getattr(loss_coeffs, 'reward_grad_clip', 0) or 0)
    if log_r.requires_grad:
        _rg_stats = arm_reward_grad_hook(log_r, _rg_clip, 'rewardgrad')
        if report_losses:
            gfn._reward_grad_stats = _rg_stats
    log_flow[:, -1] = log_r

    log_pf = log_pfs.sum(-1)
    log_pb = log_pbs.sum(-1)

    if freeze_policy:
        log_pf = log_pf.detach()
        log_pb = log_pb.detach()
        log_pfs = log_pfs.detach()
        log_pbs = log_pbs.detach()
    if freeze_z:
        log_Z_learned = log_Z_learned.detach()
        log_flow = log_flow.detach()

    beta = loss_coeffs.beta

    # mode_level_stream='fwd': forward-loss trajectories are always fresh
    # on-policy rollouts (no replay path through here), so this is the J_F
    # side of the z_match delta gate
    log_z_target, log_z_target_mask = update_and_lookup_condition_log_z(
        condition_log_z, condition_id, log_r, log_pb, log_pf, gfn.device, step=step,
        log_Z_learned=log_Z_learned, mode_level_stream='fwd', rows=tracker_rows)
    update_condition_best_energy(condition_log_z, condition_id, log_r, log_T_tensor,
                                 crystal_batch=crystal_batch, anchor_energy_fn=anchor_energy_fn, rows=tracker_rows)
    group_id = (condition_temperature_groups(condition_id, log_T_tensor)
                if group_by_temperature and condition_id is not None else condition_id)
    z_alpha_shift = None   # set by the condition-grouped emp_z when fwd z_level_alpha shifts its target

    # LIVE tensors for the cross-branch pooled VarGrad term, which needs both
    # branches' log-weights in one scope. Stashed on the model rather than
    # returned because loss_dict is built only under report_losses and its
    # copies are detached; consumed and CLEARED by fused_train_step each step,
    # so a stale pair can never be read (pooled_condition_vargrad). This is one
    # of three slots (_live_fwd here; _live_bwd / _live_replay are written by
    # get_gfn_backward_loss); fwd_loss_coeffs.pooled_source picks which of
    # fwd and replay pairs with bwd.
    # OFF unless the cross-branch term is actually armed -- see the gate in
    # init_train_constants. These tensors carry grad_fn and the model is an
    # nn.Module, so while they are parked here anything that walks the module
    # (deepcopy) hits a non-leaf tensor and
    # raises. Not worth carrying that on every run for a term that is off.
    if getattr(gfn, '_stash_live_branches', False):
        gfn._live_fwd = {'log_r': log_r, 'log_pb': log_pb, 'log_pf': log_pf,
                         'condition_id': condition_id, 'log_z': log_Z_learned.detach()}

    losses = []
    """VarGrad losses + empirical-Z regression"""
    vg_by_condition = getattr(loss_coeffs, 'vg_by_condition', 0) > 0.5
    # Form B when set: the huber'd VarGrad term treats its group centre as a
    # constant, so beta bounds influence WITHOUT the tail-skew MLE leftover the
    # un-detached form carries. See condition_grouped_empirical_z's docstring.
    vg_detach_center = getattr(loss_coeffs, 'vg_detach_center', 0) > 0.5
    if vg_by_condition and condition_id is not None and (
            loss_coeffs.vg_lb > 0 or loss_coeffs.vg_lme > 0 or loss_coeffs.emp_z > 0):
        # condition-grouped estimation (see condition_grouped_empirical_z): every
        # batch row sharing a condition_id pools into one large-sample per-batch
        # estimate, instead of one estimate per K-repeats tile -- so with a small
        # condition library, fwd repeats stays 1 (fwd tiling, unlike bwd, pays the
        # full energy cost per extra rollout). emp_z here does NOT require a VG
        # loss to be active, unlike the repeats-grouped branch below.
        assert not (loss_coeffs.vg_lb > 0 and loss_coeffs.vg_lme > 0), \
            "Cannot use both vg_lb and vg_lme simultaneously"

        """VarGrad - lower bound loss (condition-grouped): center = group MEAN of log w"""
        if loss_coeffs.vg_lb > 0:
            log_Z_emp_rows, emp_mask, vg_loss = condition_grouped_empirical_z(
                log_pb, log_pf, log_r, group_id, lme=False, beta=beta,
                detach_center=vg_detach_center)
            losses.append(vg_loss * loss_coeffs.vg_lb)

            """VarGrad - log mean exp loss (condition-grouped): center = group LOGMEANEXP of log w"""
        elif loss_coeffs.vg_lme > 0:
            log_Z_emp_rows, emp_mask, vg_loss = condition_grouped_empirical_z(
                log_pb, log_pf, log_r, group_id, lme=True, beta=beta,
                detach_center=vg_detach_center)
            losses.append(vg_loss * loss_coeffs.vg_lme)

        else:  # emp_z standalone: Jensen-mean target (the vargrad-Z experiment -- drive Z exactly at the empirical lower bound)
            # With the policy frozen (the forward Z sidecar) a singleton group's own log w is a
            # per-row target for Z(c) alone. Inside the Huber knee (|log w - Z| < beta) it has the
            # group mean's fixed point (the mean of log w over the condition's draws) at twice the
            # variance per draw; past the knee Z(c) settles at the Huber location of single rows,
            # not of pair means, so on a wide skewed log w the two differ. So forward repeats 1
            # still pins Z(c) there; at repeats >= 2 every forward group already has >= 2 rows and
            # nothing changes. With the policy live, singletons stay masked as before.
            log_Z_emp_rows, emp_mask, _ = condition_grouped_empirical_z(
                log_pb, log_pf, log_r, group_id, lme=False, beta=beta,
                min_group_count=1 if freeze_policy else 2,
                detach_center=vg_detach_center)

        if loss_coeffs.emp_z > 0:
            # regress Z(c) onto this batch's per-condition estimate; the target's
            # flavor follows the active VG branch (mean under vg_lb, lme under
            # vg_lme), same inheritance as the repeats-grouped path below.
            # z_level_alpha moves it that share of the way toward the backward level
            target, z_alpha_shift = z_level_target(log_Z_emp_rows, condition_log_z, condition_id,
                                                   getattr(loss_coeffs, 'z_level_alpha', 0))
            emp_z_loss = beta * F.smooth_l1_loss(target, log_Z_learned,
                                                 reduction='none', beta=beta) * emp_mask.float()
            losses.append(emp_z_loss * loss_coeffs.emp_z)
        else:
            emp_z_loss = None
    else:
        """VarGrad - lower bound loss (repeats-grouped)"""
        if loss_coeffs.vg_lb > 0:
            log_Z, vg_loss = vg_lb(gfn, log_pb, log_pf, log_r, loss_coeffs, repeats,
                                   beta=beta, detach_center=vg_detach_center)
            losses.append(vg_loss * loss_coeffs.vg_lb)

            """VarGrad - log mean exp loss"""
        elif loss_coeffs.vg_lme > 0:
            log_Z, vg_loss = vg_lme(gfn, log_pb, log_pf, log_r, repeats,
                                    beta=beta, detach_center=vg_detach_center)
            losses.append(vg_loss * loss_coeffs.vg_lme)

        if loss_coeffs.emp_z > 0:  # train the flow model to match the empirical log Z distribution
            emp_z_loss = emp_Z(gfn, log_Z, log_Z_learned, repeats,
                               beta=beta)
            losses.append(emp_z_loss * loss_coeffs.emp_z)
        else:
            emp_z_loss = None

    if loss_coeffs.db > 0:
        db_loss = get_db_loss(log_pfs, log_pbs, log_flow, beta=beta)
        losses.append(db_loss * loss_coeffs.db)

    if loss_coeffs.subtb > 0:
        subtb_loss = get_subtb_loss(log_pfs, log_pbs, log_flow, loss_coeffs.coeff_matrix, beta=beta)
        losses.append(subtb_loss * loss_coeffs.subtb)

    """TB loss"""
    if loss_coeffs.tb > 0:
        use_persistent_z = tb_z_source == 'persistent'
        z_for_tb = log_Z_learned
        if getattr(loss_coeffs, 'tb_detach_z', 0) > 0.5:
            # TB against a detached head, as bwd and replay read it under freeze_z, while the branch's other terms
            # (emp_z) keep the live head: freeze_z detaches it for every term of the branch
            z_for_tb = log_Z_learned.detach()
        if tb_z_source == 'batch_root':
            z_for_tb = batch_root_z(log_Z_learned, log_pb, log_pf, log_r, beta)
        untrusted_log_Z = untrusted_z_for(condition_log_z, use_persistent_z)
        tb_loss = get_tb_loss(z_for_tb, log_pb, log_pf, log_r,
                              beta=beta,
                              log_Z_target=log_z_target if use_persistent_z else None,
                              target_mask=log_z_target_mask if use_persistent_z else None,
                              untrusted_log_Z=untrusted_log_Z)
        losses.append(tb_loss * loss_coeffs.tb)

    """sidecar regression of the learned flow onto the per_z_errsistent per-condition target"""
    emp_z_persistent_coeff = getattr(loss_coeffs, 'emp_z_persistent', 0)
    if emp_z_persistent_coeff > 0 and log_z_target_mask is not None:
        emp_z_persistent_loss = beta * F.smooth_l1_loss(
            log_z_target, log_Z_learned, reduction='none', beta=beta) * log_z_target_mask.float()
        losses.append(emp_z_persistent_loss * emp_z_persistent_coeff)
    else:
        emp_z_persistent_loss = None

    # Z-only condition-grouped level regression (see z_level_loss). Rides the
    # fwd rollout that ALREADY EXISTS -- no extra sampling, no extra reward
    # call -- and detaches log w, so it adds Z gradient WITHOUT adding
    # on-policy policy gradient. That separation is the point: it isolates
    # "Z tracks each condition" from "the policy samples itself", which are
    # otherwise confounded in any change to fwd's share. Scalar, so expand to
    # per-row for the shared stack/sum below (the final row mean recovers it exactly).
    z_level_coeff = getattr(loss_coeffs, 'z_level', 0)
    if z_level_coeff > 0 and condition_id is not None:
        z_lvl = z_level_loss(log_pf, log_pb, log_r, log_Z_learned, group_id)
        losses.append(z_lvl.expand(log_pf.shape[0]) * z_level_coeff)

    # A branch may legitimately carry NO terms of its own -- e.g. under a
    # cross-branch pooled objective, where the branch exists only to supply
    # rows and every within-branch coefficient is 0. torch.stack cannot
    # reduce an empty list, so hand back an explicit zero row-vector rather
    # than requiring a token term nobody wants in the loss.
    combined_losses = (combine_branch_terms(losses, loss_coeffs.loss_clip)
                       if losses else torch.zeros_like(log_pf))

    # No finiteness assert here (there never was one on the backward path, and
    # the asymmetry meant forward NaNs crashed the process while backward NaNs
    # were contained). Non-finite losses are handled where they can be handled
    # gracefully: step_loss clips and checks the GRADIENT norm, skips the
    # optimizer step on a non-finite reading, and feeds a consecutive-streak
    # counter to _frozen_training_state -- so weights are never stepped on a
    # NaN, and the LR controller's reset tier sees the loss on its own clock.
    loss = combined_losses.mean()

    if _rg_reshape:
        # d loss / d log R per row, exactly as the loss weights it (autograd
        # through the Huber knee / any IW weighting; the log_r leaf ends there)
        _dl = torch.autograd.grad(loss, log_r, retain_graph=True, allow_unused=True)[0]
        _dl = torch.zeros_like(log_r) if _dl is None else torch.nan_to_num(_dl.detach())
        # d log R / d x_T per row, ONE backward through the energy graph
        _F = torch.autograd.grad(_log_r_force.sum(), _x_leaf, allow_unused=True)[0]
        _F = torch.zeros_like(_x_leaf) if _F is None else _F.detach()
        _finite = torch.isfinite(_F).all(-1)
        _F = torch.nan_to_num(_F, nan=0.0, posinf=0.0, neginf=0.0)
        _fn = torch.linalg.vector_norm(_F, dim=-1)
        _rs = {'rewardgrad/force_nonfinite_frac': (~_finite).float().mean(),
               'rewardgrad/force_norm_mean': _fn.mean(), 'rewardgrad/force_norm_max': _fn.max()}
        if _rg_fclip > 0:
            _rs['rewardgrad/force_clipped_frac'] = (_fn > _rg_fclip).float().mean()
            _F = _F * torch.clamp(_rg_fclip / _fn.clamp_min(1e-12), max=1.0).unsqueeze(-1)
        if _rg_gate is not None:
            # the row's TB residual; > gate = the sampler over-weights this row and
            # sliding it downhill is the right correction; <= gate = leave it to
            # the density route
            _resid = (log_Z_learned + log_pf - log_r - log_pb).detach()
            _gate = (_resid > _rg_gate).float()
            _rs['rewardgrad/gate_frac'] = _gate.mean()
            _dl = _dl * _gate
        _c = _dl.unsqueeze(-1) * _F                       # reshaped d loss / d x_T through the reward
        _rs['rewardgrad/push_norm_mean'] = torch.linalg.vector_norm(_c, dim=-1).mean()
        _surrogate = (states[:, -1] * _c).sum()
        loss = loss + (_surrogate - _surrogate.detach())  # zero value, gradient _c on the live terminal
        if report_losses:
            _slot = getattr(gfn, '_reward_grad_stats', None)
            if isinstance(_slot, dict):
                _slot.update({k: v.detach() for k, v in _rs.items()})
            else:
                gfn._reward_grad_stats = {k: v.detach() for k, v in _rs.items()}

    if report_losses:
        loss_dict = {'log_pf': log_pf.detach(),
                     'log_pb': log_pb.detach(),
                     'log_Z': log_Z_learned.detach(),
                     'log_r': log_r.detach(),
                     'flow_states': states.detach(),
                     # the drawn temperatures, so replay admission can score the
                     # terminal force of exactly the rows it admits
                     'log_T_tensor': log_T_tensor.detach()}
        # log w = log_r + log_pb - log_pf, logged component-wise so the fwd/bwd
        # LEVEL GAP can be attributed. Without the split, a gap that closes
        # because log_pb moved (the P_B trajectory-KL channel, which moves no
        # terminal mass) is indistinguishable from one that closes because
        # log_pf moved on the buffer, which is the only channel that does.
        loss_dict['logr_mean'] = log_r.detach().mean()
        loss_dict['logpb_mean'] = log_pb.detach().mean()
        loss_dict['logpf_mean'] = log_pf.detach().mean()
        if condition_id is not None:
            loss_dict['condition_id'] = condition_id.detach()
            loss_dict.update(condition_group_stats(group_id))
        if loss_coeffs.tb > 0:
            loss_dict['tb'] = tb_loss.mean().detach()
        if loss_coeffs.vg_lb > 0:
            loss_dict['vg_lb'] = vg_loss.mean().detach()
        if loss_coeffs.vg_lme > 0:
            loss_dict['vg_lme'] = vg_loss.mean().detach()
        if loss_coeffs.emp_z > 0:
            loss_dict['emp_z'] = emp_z_loss.mean().detach()
            if z_alpha_shift is not None:
                loss_dict['z_level_alpha_shift'] = z_alpha_shift.mean()
        if loss_coeffs.db > 0:
            loss_dict['db'] = db_loss.mean().detach()
        if loss_coeffs.subtb > 0:
            loss_dict['subtb'] = subtb_loss.mean().detach()
        if emp_z_persistent_loss is not None:
            loss_dict['emp_z_persistent'] = emp_z_persistent_loss.mean().detach()
        if log_z_target_mask is not None:
            loss_dict['condition_log_z_visited_frac'] = log_z_target_mask.float().mean().detach()
        # tb > 0 FIRST: use_persistent_z is bound only when the TB term ran, so a tb=0
        # step (every phase-1 MLE step) would otherwise raise UnboundLocalError here
        if loss_coeffs.tb > 0 and use_persistent_z and log_z_target is not None:
            # THE CENTRE THE LOSS ACTUALLY USES, carried out so the TB diagnostics can be
            # computed against it. quick_tb_stats is otherwise handed log_Z_learned, which
            # under tb_z_source 'persistent' no branch trains -- on a conditional run its
            # scalarMLP still drifts because the conditioner it reads is training, so every
            # published residual moves for a reason unrelated to the objective. Measured
            # 2026-09-25 on ctb25_tb_f: fwd/tb_resid_clipped tracked log_Z_learned minus
            # jensen_z exactly and had no reason to converge, while the residual the loss
            # minimises was not published at all.
            # the per-row Z the residual used: the tracker where trusted, elsewhere the
            # all-condition level (untrusted_z 'global') or the head (tb_z_per_traj)
            loss_dict['log_z_target'] = tb_z_per_traj(z_for_tb, log_z_target, log_z_target_mask,
                                                      untrusted_log_Z).detach()
            if untrusted_log_Z is not None:
                loss_dict['log_z_global'] = torch.tensor(float(untrusted_log_Z))

    else:
        loss_dict = None
    if loss_dict is not None and _aux_stats:
        loss_dict.update(_aux_stats)

    if return_exp:
        return loss, crystal_batch.cpu().detach(), loss_dict
    else:
        return loss, loss_dict


def bwd_loss_reads_reward(loss_coeffs) -> bool:
    """Whether a backward/replay coefficient block weights any term that reads log R (BWD_REWARD_TERMS)."""
    return any(float(getattr(loss_coeffs, k, 0) or 0) > 0 for k in BWD_REWARD_TERMS)


def get_gfn_backward_loss(loss_coeffs,
                          samples,
                          gfn,
                          log_r,
                          discretizer,
                          mol_batch,
                          condition=None,
                          repeats=10,
                          report_losses: bool = False,
                          trajectories: Optional[torch.Tensor] = None,
                          condition_log_z=None,
                          condition_id=None,
                          tb_z_source: str = 'learned',
                          update_log_z: bool = True,
                          step: int = 0,
                          scramble_condition_tiles: int = 0,
                          mode_level_stream: Optional[str] = None,
                          sample_weights: Optional[torch.Tensor] = None,
                          live_stash: Optional[str] = 'bwd',
                          log_reward_fn=None,
                          log_T_tensor=None,
                          tracker_rows=None,
                          ):
    """
    tracker_rows (bool [N], None = every row): the rows that feed condition_log_z
    (update_and_lookup_condition_log_z).

    freeze_policy/freeze_z (read from loss_coeffs): see get_gfn_forward_loss's
    docstring -- same contract, applied here right after log_pf/log_pb/
    log_Z_learned are computed, and freeze_policy threaded into the traj
    sampler so the conditioner->flow path is detached too.

    live_stash: which slot on the model this call's live tensors go into when
    the stash is armed -- 'bwd' (gfn._live_bwd), 'replay' (gfn._live_replay),
    or None for a call that must not be seen by the pooled term at all (the
    held-out probe, z_calibration's replay mode, the ray probe's re-score).
    The bwd and replay branches both come through here, so one slot shared
    between them is overwritten by whichever ran last.

    scramble_condition_tiles: passed straight through to the traj sampler --
    unconditional-prior phase-1 MLE detaches and tile-permutes the condition
    embedding INSIDE the model, at the conditioner->trunk seam; `condition`
    itself stays correctly paired everywhere in this function (see
    GFN._maybe_scramble_condition_embedding). 0 = off.

    log_r None: a reward-free call (an MLE-only stage's draw, which never scores its rows). Refused unless no term
    reads log R (bwd_loss_reads_reward), the call replays no stored trajectory and the pooled stash is not armed; the
    condition log Z tracker and the level stream are not fed, and loss_dict carries no log_r, resid or logr_mean.
    """
    no_reward = log_r is None
    if no_reward and (bwd_loss_reads_reward(loss_coeffs) or trajectories is not None
                      or (live_stash is not None and getattr(gfn, '_stash_live_branches', False))):
        raise ValueError("get_gfn_backward_loss: log_r None (a reward-free draw) needs every reward-reading term "
                         f"{BWD_REWARD_TERMS} at 0, no stored trajectory and no pooled stash")
    freeze_policy = getattr(loss_coeffs, 'freeze_policy', 0) > 0.5
    freeze_z = getattr(loss_coeffs, 'freeze_z', 0) > 0.5
    # an NF policy's orientation split of the MLE term (nf orient_loss_weight / orient_grad_balance), read before the
    # trajectory call it arms; None on every other policy and at the defaults
    mle_split = (gfn.mle_orient_split() if loss_coeffs.mle > 0 and hasattr(gfn, 'mle_orient_split') else None)

    replay_force_stats = None
    if trajectories is not None:
        # replay a fixed trajectory (e.g. from a buffer) instead of resampling one
        _rk = int(getattr(loss_coeffs, 'resample_last_k', 0) or 0)
        _sk = int(getattr(loss_coeffs, 'stored_force_k', 0) or 0)
        if _rk > 0 and _sk > 0:
            raise ValueError("replay_loss_coeffs.resample_last_k and stored_force_k are mutually exclusive")
        _sf_mode = str(getattr(loss_coeffs, 'stored_force_mode', 'implied') or 'implied')
        if _sf_mode not in ('implied', 'mean'):
            raise ValueError(f"replay_loss_coeffs.stored_force_mode must be 'implied' or 'mean', got {_sf_mode!r}")
        if _sf_mode == 'mean' and _sk > 1:
            raise ValueError("stored_force_mode 'mean' is a last-step-only surrogate: stored_force_k must be 1")
        _implied_k = _sk if _sf_mode == 'implied' else 0
        _hook = None
        _prefix = 'replayforce' if _rk > 0 else 'storedforce'
        if (_rk > 0 or _sk > 0) and report_losses and live_stash == 'replay':
            replay_force_stats = {}

            def _hook(i, g, _st=replay_force_stats, _p=_prefix):
                gn = torch.linalg.vector_norm(g.detach(), dim=-1)
                _st[f'{_p}/state_grad_step{i}'] = gn.mean()
                _st[f'{_p}/state_grad_max_step{i}'] = gn.max()

        states, log_pfs, log_pbs, log_flow = gfn.get_traj_replay(
            trajectories, discretizer, condition, mol_batch,
            return_gauss_params=False, freeze_policy=freeze_policy,
            scramble_condition_tiles=scramble_condition_tiles,
            resample_last_k=_rk, state_grad_hook=_hook, implied_noise_last_k=_implied_k)
        if _sk > 0:
            # THE STORED-FORCE PATH GRADIENT (replay_loss_coeffs.stored_force_k).
            # The last k stored steps were re-propagated through their implied
            # noise, so states[:, -1] EQUALS the stored terminal and carries
            # d x_T / d theta. The residual keeps the STORED log R exactly; the
            # zero-valued surrogate below adds F . d x_T/d theta to its gradient,
            # F being d log R / d x_T at the CURRENT lambda, re-mixed by the draw
            # from the legs recorded at admission (buffer force_legs column,
            # NaN = none recorded -> that row gets no path term). No energy call.
            # log_r carries the surrogate from here on, so the live stash below
            # hands it to the pooled VarGrad term as well.
            _F = getattr(mol_batch, 'replay_force', None)
            if _F is None:
                raise ValueError("stored_force_k > 0 needs mol_batch.replay_force from the replay "
                                 "draw (train.py _finish_replay_draw re-mixes the buffer's "
                                 "force_legs column; admissions record it whenever "
                                 "stored_force_k > 0)")
            _F = _F.to(gfn.device)
            _mask = torch.isfinite(_F).all(-1)
            _F = torch.nan_to_num(_F) * _mask.unsqueeze(-1).float()
            _xT = states[:, -1]
            if _sf_mode == 'mean':
                # MEAN-ONLY: fixed replay (no implied tail), the force acts on
                # dt * mu_theta(x_{T-1}) alone. No eps* anywhere, so nothing is
                # weighted by an off-distribution noise; the density terms are
                # untouched (pure density route, as on a stock replay row).
                _shift = gfn.last_step_mean_shift(trajectories, discretizer, condition, mol_batch,
                                                  freeze_policy=freeze_policy)
                log_r = log_r + (_F.detach() * (_shift - _shift.detach())).sum(-1)
            else:
                log_r = log_r + (_F.detach() * (_xT - _xT.detach())).sum(-1)
            if replay_force_stats is not None:
                with torch.no_grad():
                    replay_force_stats['storedforce/covered_frac'] = _mask.float().mean()
                    replay_force_stats['storedforce/recon_err_max'] = gfn._wrap_ang(
                        _xT.detach() - trajectories[:, -1]).abs().max()
                    replay_force_stats['storedforce/force_norm_mean'] = _F.norm(dim=-1).mean()
                    # implied-noise magnitude on the LAST step: 1.0 = on-distribution,
                    # rising = the stored tail is stale under the current policy
                    _e2 = getattr(gfn, '_last_implied_eps_sq', None)
                    if _e2 is not None:
                        replay_force_stats['storedforce/implied_eps_rms'] = _e2.mean().sqrt()
                        replay_force_stats['storedforce/implied_eps_rms_max'] = _e2.max().sqrt()
        if _rk > 0:
            # THE OFF-POLICY LAST-STEP REWARD GRADIENT (replay_loss_coeffs
            # .resample_last_k + reward_grads). The stored reward belongs to the
            # stored terminal; the tail was re-sampled live, so the reward is
            # re-scored on the fresh terminal with the energy function -- an
            # energy call per replay step, which is the LIVE form of the term.
            # (The production form on an MLIP route stores d log R / d x_T at
            # admission and linearises; replayforce/lin_err below measures how
            # good that linearisation would have been, using the gradient at
            # the fresh terminal.) With reward_grads the sanitised
            # d loss / d log R flows into the policy through the live tail.
            if log_reward_fn is None or log_T_tensor is None:
                raise ValueError("replay_loss_coeffs.resample_last_k > 0 needs the caller to "
                                 "pass log_reward_fn and log_T_tensor (replay_train_step)")
            _rg = float(getattr(loss_coeffs, 'reward_grads', 0) or 0) != 0
            log_r_stored = log_r
            _, log_r = get_loss_reward(log_T_tensor.to(gfn.device), log_reward_fn, mol_batch,
                                       False, states, no_grad=not _rg)
            if log_r.requires_grad:
                _st = arm_reward_grad_hook(
                    log_r, float(getattr(loss_coeffs, 'reward_grad_clip', 0) or 0),
                    'replayforce/rewardgrad')
                if replay_force_stats is not None:
                    replay_force_stats.update(_st)
            if replay_force_stats is not None:
                with torch.no_grad():
                    dl = (log_r.detach() - log_r_stored.detach())
                    replay_force_stats['replayforce/dlogr_mean'] = dl.mean()
                    replay_force_stats['replayforce/dlogr_abs_mean'] = dl.abs().mean()
                    delta = gfn._wrap_ang(states[:, -1].detach() - trajectories[:, -1].detach())
                    replay_force_stats['replayforce/terminal_move_rms'] = \
                        delta.pow(2).sum(-1).sqrt().mean()
                if log_r.requires_grad:
                    # first-order check of the stored-force design: |dlogR - g'.delta|
                    # with g' the gradient at the FRESH terminal
                    g_new = torch.autograd.grad(log_r.sum(), states, retain_graph=True,
                                                allow_unused=True)[0]
                    if g_new is not None:
                        g_t = torch.nan_to_num(g_new[:, -1].detach())
                        lin = (g_t * delta).sum(-1)
                        replay_force_stats['replayforce/lin_err_abs_mean'] = (dl - lin).abs().mean()
                        replay_force_stats['replayforce/grad_norm_mean'] = g_t.norm(dim=-1).mean()
        if replay_force_stats is not None:
            gfn._replay_force_stats = replay_force_stats
    else:
        states, log_pfs, log_pbs, log_flow = gfn.get_traj_bwd(
            samples, discretizer, condition, mol_batch,
            return_gauss_params=False,
            detach_traj=loss_coeffs.traj_grads == 0, freeze_policy=freeze_policy,
            scramble_condition_tiles=scramble_condition_tiles)
    log_Z_learned = log_flow[:, 0]
    if no_reward:   # a placeholder no weighted term reads (checked above); never fed to the tracker or a stream
        log_r = torch.full_like(log_flow[:, -1].detach(), float('nan'))
    log_flow[:, -1] = log_r

    # SCORE MATCHING on this branch's rows (bwd/replay_loss_coeffs.score; NF policy): trained call only (live_stash
    # set, grad enabled), into gfn._aux_terms for fused_train_step (outside the frac mix). g_R per score_force:
    # 'live' = a grad-enabled reward call on the rows now; 'stored' = the replay row's force recorded at admission.
    _aux_stats = {}
    if aux_term_coeffs(loss_coeffs)[0] > 0 and live_stash is not None and torch.is_grad_enabled():
        _src = getattr(loss_coeffs, 'score_force', 'live') or 'live'
        if _src not in SCORE_FORCE_SOURCES:
            raise ValueError(f"{live_stash}_loss_coeffs.score_force = {_src!r}: one of {SCORE_FORCE_SOURCES}")
        _x_t = states[:, -1].detach()
        if _src == 'stored':
            _g_r = getattr(mol_batch, 'replay_force', None) if live_stash == 'replay' else None
            if _g_r is None:
                raise NotImplementedError(f"{live_stash}_loss_coeffs.score_force 'stored': no stored force on these "
                                          f"rows (replay: the buffer records it at admission when the replay "
                                          f"score is on; bwd: the prior's force column is not wired yet)")
        else:
            if log_reward_fn is None or log_T_tensor is None:
                raise ValueError(f"{live_stash}_loss_coeffs.score_force 'live' needs the caller to pass "
                                 f"log_reward_fn and log_T_tensor")
            _g_r, _ = live_reward_force(log_reward_fn, _x_t, mol_batch, log_T_tensor)
        _t, _aux_stats = branch_score_term(loss_coeffs, gfn, _x_t, condition, mol_batch, _g_r)
        gfn._aux_terms = {**(getattr(gfn, '_aux_terms', None) or {}), f'{live_stash}_score': _t}

    # OFF-POLICY PATHWISE REVERSE KL on this branch's stored rows (bwd/replay_loss_coeffs.pathwise or
    # pathwise_norm_frac; NF policy): each stored row x, carrying dx/dtheta at its base point held fixed, is pushed
    # along -d(entropy log q - log R)/dx (pathwise_term), log R from a grad-enabled reward call at x at the row's
    # own temperature (the draw's `draw_log_T` when it carries one, else log_T_tensor). Trained call only, as the
    # score; the parameter gradients go to gfn._pathwise_grads, which train.py::Modeller.step_loss adds after the
    # fused backward at the term's dose.
    _pw = pathwise_settings(loss_coeffs)
    if _pw is not None and live_stash is not None and torch.is_grad_enabled():
        _lt = getattr(mol_batch, 'draw_log_T', None)
        _lt = log_T_tensor if _lt is None else _lt
        if log_reward_fn is None or _lt is None:
            raise ValueError(f"{live_stash}_loss_coeffs pathwise needs the caller to pass log_reward_fn and each "
                             f"row's temperature (mol_batch.draw_log_T or log_T_tensor)")
        _out = pathwise_term(_pw, gfn, log_reward_fn, condition, mol_batch, _lt, x=states[:, -1].detach())
        gfn._pathwise_grads = {**(getattr(gfn, '_pathwise_grads', None) or {}), live_stash: _out}

    log_pf = log_pfs.sum(-1)
    log_pb = log_pbs.sum(-1)

    if freeze_policy:
        log_pf = log_pf.detach()
        log_pb = log_pb.detach()
        log_pfs = log_pfs.detach()
        log_pbs = log_pbs.detach()
    if freeze_z:
        log_Z_learned = log_Z_learned.detach()
        log_flow = log_flow.detach()

    beta = loss_coeffs.beta

    # log_Z_learned deliberately omitted (unlike the forward call site): the
    # z-residual monitor is on-policy only -- bwd/replay are off-policy, and
    # it's the policy model's job to fix those (mode retention/coverage), not
    # the Z model's, which is trained and judged on forward rollouts only.
    log_z_target, log_z_target_mask = update_and_lookup_condition_log_z(
        condition_log_z, condition_id, log_r, log_pb, log_pf, gfn.device, step=step,
        do_update=update_log_z and not no_reward, mode_level_stream=None if no_reward else mode_level_stream,
        rows=tracker_rows)

    # LIVE tensors for the cross-branch pooled VarGrad term, which needs both
    # branches' log-weights in one scope. Stashed on the model rather than
    # returned because loss_dict is built only under report_losses and its
    # copies are detached; consumed and CLEARED by fused_train_step each step,
    # so a stale pair can never be read (pooled_condition_vargrad).
    # Same gate as the forward site, and it MUST be the same flag rather than a
    # local read of this branch's coefficients: `pooled_vg` lives on
    # fwd_loss_coeffs and arms BOTH branches, so a backward-local test would
    # read 0 on a pooled-only arm and silently leave the term half-fed. That
    # exact omission has shipped twice (see _runs_grouped_vargrad).
    # ONE SLOT PER CALLER, named by `live_stash`: replay_train_step runs after
    # bwd_train_step in the fused step and comes through this same function, so
    # a single `_live_bwd` slot was silently overwritten by the replay rows.
    if live_stash not in (None, 'bwd', 'replay'):
        raise ValueError(f"live_stash must be None, 'bwd' or 'replay', got {live_stash!r}")
    if live_stash is not None and getattr(gfn, '_stash_live_branches', False):
        setattr(gfn, f'_live_{live_stash}',
                {'log_r': log_r, 'log_pb': log_pb, 'log_pf': log_pf,
                 'condition_id': condition_id, 'log_z': log_Z_learned.detach()})

    losses = []
    """VarGrad losses"""
    vg_by_condition = getattr(loss_coeffs, 'vg_by_condition', 0) > 0.5
    vg_detach_center = getattr(loss_coeffs, 'vg_detach_center', 0) > 0.5
    if vg_by_condition and condition_id is not None and (
            loss_coeffs.vg_lb > 0 or loss_coeffs.vg_lme > 0):
        # condition-grouped BACKWARD VarGrad: cross-terminal, pooling every row
        # sharing a condition (buffer draws AND their K repeats). Safe off-policy
        # because zero variance is a measure-independent fixed point -- log w
        # constant on the buffer's support forces P_F prop. to R*P_B there, the
        # same optimum as TB/forward VarGrad -- and doubles as mode retention: a
        # terminal P_F has dropped shows up as an extreme positive log w outlier,
        # i.e. the variance's loudest gradient. Only the group CENTER (the
        # off-policy mean of log w) is biased as a log Z estimate, which is why
        # it must never feed a Z regression (assert below); as the variance's
        # centering constant it's harmless. NB the repeats-grouped legacy branch
        # below groups per K-tile, which for same-terminal tiles is TBC in
        # disguise (reward cancels) -- cross-terminal pressure requires this
        # condition grouping.
        assert not (loss_coeffs.vg_lb > 0 and loss_coeffs.vg_lme > 0), \
            "Cannot use both vg_lb and vg_lme simultaneously"
        assert getattr(loss_coeffs, 'emp_z', 0) <= 0, \
            "bwd emp_z with vg_by_condition is unsupported: the off-policy group center is a biased log Z target"
        if loss_coeffs.vg_lb > 0:
            _, _, vg_loss = condition_grouped_empirical_z(
                log_pb, log_pf, log_r, condition_id, lme=False, beta=beta,
                detach_center=vg_detach_center)
            losses.append(vg_loss * loss_coeffs.vg_lb)
        else:
            _, _, vg_loss = condition_grouped_empirical_z(
                log_pb, log_pf, log_r, condition_id, lme=True, beta=beta,
                detach_center=vg_detach_center)
            losses.append(vg_loss * loss_coeffs.vg_lme)

        """VarGrad - lower bound loss (legacy repeats-grouped)"""
    elif loss_coeffs.vg_lb > 0:
        log_Z_emp, vg_loss = vg_lb(gfn, log_pb, log_pf, log_r, loss_coeffs, repeats,
                                   beta=beta, detach_center=vg_detach_center)

        losses.append(vg_loss * loss_coeffs.vg_lb)

        """VarGrad - log mean exp loss"""
    elif loss_coeffs.vg_lme > 0:
        log_Z_emp, vg_loss = vg_lme(gfn, log_pb, log_pf, log_r, repeats,
                                    beta=beta, detach_center=vg_detach_center)
        losses.append(vg_loss * loss_coeffs.vg_lme)

    """Level-gap term: the z_match delta as a training signal, not only a gate"""
    # Pulls J_B(c) down onto J_F(c) using the tracker's EMA gap as a DETACHED
    # per-row coefficient: sign and magnitude come from the well-averaged level
    # stream, only the gradient direction comes from this batch, so a noisy
    # per-step gap estimate is never squared. Descending raises E_q[log P_F] on
    # the buffer's support. Deliberately ONE-SIDED -- the matching forward half
    # (-coeff * gap * log w, which would raise J_F) is not added to the forward
    # loss, so the on-policy level is a target, never a follower. No log_Z term
    # appears, so this cannot move Z.
    #
    # Reaches BOTH policies, by different routes. P_F explicitly: the rows come
    # from the buffer x P_B, neither of which depends on the forward params, so
    # -gap * d log_pf is a straight gradient (this is the half that raises P_F
    # on stored terminals). P_B only through the REPARAMETERISED path -- the
    # backward trajectory is sampled from P_B, so the explicit d log_pb term is
    # a score and averages to zero. bwd_loss_coeffs.traj_grads is therefore
    # load-bearing here, not just a stability knob: at 0, bwd_propagate detaches
    # back_mean/back_var (gfn.bwd_propagate) and the P_B channel silently
    # degrades to variance with no drift. Via P_B the term lowers J_B by
    # shrinking KL(P_B||P_F) per terminal -- a different mechanism from the P_F
    # half, and one that distorts nothing.
    #
    # Self-limiting: gap is re-read each step, so the coefficient -- and the
    # term -- vanish once the levels match. Structurally this is a PROPORTIONAL
    # CONTROLLER on J_B with gain level_gap and lag = the level stream's
    # half_life_visits, so the failure mode is limit-cycling at high gain, not
    # divergence. level_gap_clamp bounds the per-row force to |gap| nats.
    # The term's VALUE is g*log w, not a distance -- either sign, dominated by
    # |log w|, and not a convergence signal. level_gap_coeff_rms (= rms |gap|,
    # reported below) is the one that goes to zero on success.
    level_gap_coeff = getattr(loss_coeffs, 'level_gap', 0)
    if level_gap_coeff > 0 and condition_log_z is not None and condition_id is not None:
        level_gap_clamp = getattr(loss_coeffs, 'level_gap_clamp', 10.0)
        gap, gap_mask = condition_log_z.lookup_delta(condition_id)
        gap = gap.to(gfn.device).clamp(-level_gap_clamp, level_gap_clamp) \
              * gap_mask.to(gfn.device).float()
        # PF-ONLY (default). The term multiplies -log_pf alone, which makes it a
        # gap-weighted ELBO on the buffer's terminals: maximising it raises
        # E_q[log p_F(x)], the terminal-MASS component of the gap, with slack
        # E_q KL(P_B||P_F|x). Dropping the other two factors costs no expected
        # force -- log_r carries no gradient at all here (buffer terminals are
        # stored, not sampled), and the explicit log_pb factor is a score under
        # tau ~ P_B weighted by a DETACHED per-condition gap, so its expectation
        # is exactly zero -- while removing their variance. NB it does not make
        # the term P_F-only in the parameters: with traj_grads 1 the sampled tau
        # is reparameterised, so P_B still reaches this term through log_pf(tau).
        # Set 0 to recover the whole log w.
        pf_only = getattr(loss_coeffs, 'level_gap_pf_only', 1.0) > 0.5
        level_gap_loss = gap * (-log_pf if pf_only else (log_r + log_pb - log_pf))
        losses.append(level_gap_loss * level_gap_coeff)
    else:
        level_gap_loss = None

    if loss_coeffs.pf_boost > 0:
        pf_boost_loss = get_pf_retention_loss(log_Z_learned, log_pb, log_pf, log_r, beta=beta)
        losses.append(pf_boost_loss * loss_coeffs.pf_boost)

    if loss_coeffs.db > 0:
        db_loss = get_db_loss(log_pfs, log_pbs, log_flow, beta=beta)
        losses.append(db_loss * loss_coeffs.db)

    if loss_coeffs.subtb > 0:
        subtb_loss = get_subtb_loss(log_pfs, log_pbs, log_flow, loss_coeffs.coeff_matrix, beta=beta)
        losses.append(subtb_loss * loss_coeffs.subtb)

    if loss_coeffs.emp_z > 0:  # train the flow model to match the empirical log Z distribution
        emp_z_loss = emp_Z(gfn, log_Z_emp, log_Z_learned, repeats,
                           beta=beta)
        losses.append(emp_z_loss * loss_coeffs.emp_z)
    else:
        emp_z_loss = None

    """TB loss"""
    if loss_coeffs.tb > 0:
        use_persistent_z = tb_z_source == 'persistent'
        untrusted_log_Z = untrusted_z_for(condition_log_z, use_persistent_z)
        tb_loss = get_tb_loss(log_Z_learned, log_pb, log_pf, log_r,
                              beta=beta,
                              log_Z_target=log_z_target if use_persistent_z else None,
                              target_mask=log_z_target_mask if use_persistent_z else None,
                              untrusted_log_Z=untrusted_log_Z)
        losses.append(tb_loss * loss_coeffs.tb)

    """sidecar regression of the learned flow onto the persistent per-condition target"""
    emp_z_persistent_coeff = getattr(loss_coeffs, 'emp_z_persistent', 0)
    if emp_z_persistent_coeff > 0 and log_z_target_mask is not None:
        emp_z_persistent_loss = beta * F.smooth_l1_loss(
            log_z_target, log_Z_learned, reduction='none', beta=beta) * log_z_target_mask.float()
        losses.append(emp_z_persistent_loss * emp_z_persistent_coeff)
    else:
        emp_z_persistent_loss = None

    mle_row_stats, mle_parts = None, None
    if loss_coeffs.mle > 0:
        mle_loss = terminal_mle(
            log_pf, log_pb,
            repeats,
            repeats > 1,
            estimator='exact' if repeats > 1 else 'bound',
            dreg=True
        )
        mle_nll = mle_loss   # -log q per row, unweighted: what loss_dict['mle'] (bwd/mle: sensors, gates) reports
        if mle_split is not None:
            if repeats > 1:
                raise NotImplementedError("the MLE orientation split with repeats > 1 (a one-step flow's backward "
                                          "copies are identical: K = 1)")
            orient_w, balance, rho = mle_split
            lq_o = gfn.take_orient_log_q(log_pf.shape[0]).to(mle_nll.dtype)
            if freeze_policy:
                lq_o = lq_o.detach()
            # -(log q(x_C | c) + w log q(x_O | x_C, c)) = -log q - (w - 1) log q(x_O | x_C, c)
            if orient_w != 1.0:
                mle_loss = mle_nll - (orient_w - 1.0) * lq_o
            if balance != 'off':   # the two blocks' batch-mean losses, for train.py::Modeller.step_loss
                mle_parts = ((mle_nll + lq_o).mean() * loss_coeffs.mle, (-lq_o).mean() * loss_coeffs.mle, rho,
                             balance == 'pcgrad')
            mle_row_stats = {'mle_orient': -lq_o.detach().mean(), 'mle_rest': (mle_nll + lq_o).detach().mean()}
        losses.append(mle_loss * loss_coeffs.mle)

    tbc_coeff = getattr(loss_coeffs, 'tbc', 0)
    if tbc_coeff > 0:
        tbc_loss = get_tbc_loss(log_pf, log_pb, repeats, beta=beta)
        losses.append(tbc_loss * tbc_coeff)
    else:
        tbc_loss = None

    # A branch may legitimately carry NO terms of its own -- e.g. under a
    # cross-branch pooled objective, where the branch exists only to supply
    # rows and every within-branch coefficient is 0. torch.stack cannot
    # reduce an empty list, so hand back an explicit zero row-vector rather
    # than requiring a token term nobody wants in the loss.
    combined_losses = (combine_branch_terms(losses, loss_coeffs.loss_clip)
                       if losses else torch.zeros_like(log_pf))

    if sample_weights is None:
        loss = combined_losses.mean()
    else:
        # Self-normalised importance weighting for a prioritised draw
        # (docs/to_do_rebuild.md B5). Applied at the FINAL reduction so it
        # covers every active term at once, and self-normalised so the overall
        # loss scale -- and therefore the LR the run is tuned at -- is unchanged
        # by turning prioritisation on.
        #
        # The weights restore, up to the self-normalisation, the uniform-draw
        # objective of whichever branch loss is active, Huber included: a row
        # drawn p-times as often carries weight 1/p, so past the Huber knee its
        # per-draw push is ~beta/(p delta) and its expected push is unchanged
        # (docs/wiki/row-store.md). This holds for weights 1/p; the row store's
        # buffers.store.is_exponent a < 1 passes (1/p)^a, which leaves the
        # objective between the drawn measure (a = 0) and the uniform one (a = 1).
        w = sample_weights.to(combined_losses.device, combined_losses.dtype).flatten()
        if w.numel() != combined_losses.numel():
            # K repeats are tiled over the batch: broadcast one weight per row
            # across its tile rather than silently mis-pairing.
            reps = combined_losses.numel() // max(w.numel(), 1)
            assert reps * w.numel() == combined_losses.numel(), (
                f"sample_weights length {w.numel()} does not tile into "
                f"{combined_losses.numel()} losses")
            w = w.repeat_interleave(reps) if reps > 1 else w
        w = torch.clamp(w, min=0.0)
        denom = w.sum()
        loss = (combined_losses.flatten() * w).sum() / torch.clamp(denom, min=1e-12)

    if mle_parts is not None:
        # the balanced step replaces this loss's gradient by the blocks' unit gradients: exact only when the MLE term
        # is the branch's one term, unclipped and unweighted
        if len(losses) != 1 or sample_weights is not None or loss_coeffs.loss_clip != -1 and float(
                combined_losses.detach().abs().max()) >= 0.01 * float(loss_coeffs.loss_clip):
            raise NotImplementedError("orient_grad_balance: the MLE term must be the branch's only term, with no "
                                      "sample weights and no binding loss_clip")
        gfn._mle_parts = (loss,) + mle_parts if torch.is_grad_enabled() and loss.requires_grad else None

    if report_losses:
        loss_dict = {'losses': combined_losses.detach(),
                     'log_pf': log_pf.detach(), 'log_pb': log_pb.detach(),
                     'log_Z': log_Z_learned.detach(), 'log_r': log_r.detach(),
                     'flow_states': states.detach(),
                     'resid': ((log_pf - log_pb) - (log_r - log_Z_learned)).detach()}
        # cfg:grad_noise_probe (train.py::Modeller._grad_noise_probe): on a step the probe is due, the per-row losses
        # WITH their graph and the reduction's weights, so the probe can take half-batch gradients of exactly this
        # branch's loss. Popped by the probe in the same step.
        if getattr(gfn, '_grad_probe_due', False) and combined_losses.requires_grad:
            loss_dict['_probe_rows'] = combined_losses.flatten()
            loss_dict['_probe_w'] = None if sample_weights is None else w
        # component split of log w -- see the note on the forward branch. The
        # backward means are the load-bearing pair: bwd logpb_mean rising while
        # logpf_mean holds is the P_B-widening degenerate route.
        loss_dict['logr_mean'] = log_r.detach().mean()
        loss_dict['logpb_mean'] = log_pb.detach().mean()
        loss_dict['logpf_mean'] = log_pf.detach().mean()
        if no_reward:
            for k in ('log_r', 'resid', 'logr_mean'):
                del loss_dict[k]
        if condition_id is not None:
            loss_dict['condition_id'] = condition_id.detach()
            loss_dict.update(condition_group_stats(condition_id))
        if loss_coeffs.tb > 0:
            loss_dict['tb'] = tb_loss.mean().detach()
        if loss_coeffs.vg_lb > 0:
            loss_dict['vg_lb'] = vg_loss.mean().detach()
        if loss_coeffs.vg_lme > 0:
            loss_dict['vg_lme'] = vg_loss.mean().detach()
        if loss_coeffs.emp_z > 0:
            loss_dict['emp_z'] = emp_z_loss.mean().detach()
        if loss_coeffs.mle > 0:
            loss_dict['mle'] = mle_nll.mean().detach()
            # per terminal row, for the per-space-group split (eval/sg_readouts.py::branch_group_stats); one entry
            # per distinct terminal, so under repeats > 1 it is the first of each K-tile of condition_id
            loss_dict['mle_rows'] = mle_nll.detach()
            if mle_row_stats is not None:
                loss_dict.update(mle_row_stats)
        if tbc_loss is not None:
            loss_dict['tbc'] = tbc_loss.mean().detach()
        if loss_coeffs.db > 0:
            loss_dict['db'] = db_loss.mean().detach()
        if loss_coeffs.subtb > 0:
            loss_dict['subtb'] = subtb_loss.mean().detach()
        if loss_coeffs.pf_boost > 0:
            loss_dict['pf_boost'] = pf_boost_loss.mean().detach()
        if level_gap_loss is not None:
            loss_dict['level_gap'] = level_gap_loss.mean().detach()
            # the clamped+masked coefficient actually applied, so a level_gap
            # reading ~0 can be told apart from an untrusted-mask no-op
            loss_dict['level_gap_coeff_rms'] = gap.pow(2).mean().sqrt().detach()
        if emp_z_persistent_loss is not None:
            loss_dict['emp_z_persistent'] = emp_z_persistent_loss.mean().detach()
        if log_z_target_mask is not None:
            loss_dict['condition_log_z_visited_frac'] = log_z_target_mask.float().mean().detach()
        # tb > 0 FIRST: use_persistent_z is bound only when the TB term ran, so a tb=0
        # step (every phase-1 MLE step) would otherwise raise UnboundLocalError here
        if loss_coeffs.tb > 0 and use_persistent_z and log_z_target is not None:
            # THE CENTRE THE LOSS ACTUALLY USES, carried out so the TB diagnostics can be
            # computed against it. quick_tb_stats is otherwise handed log_Z_learned, which
            # under tb_z_source 'persistent' no branch trains -- on a conditional run its
            # scalarMLP still drifts because the conditioner it reads is training, so every
            # published residual moves for a reason unrelated to the objective. Measured
            # 2026-09-25 on ctb25_tb_f: fwd/tb_resid_clipped tracked log_Z_learned minus
            # jensen_z exactly and had no reason to converge, while the residual the loss
            # minimises was not published at all.
            # the per-row Z the residual used: the tracker where trusted, elsewhere the
            # all-condition level (untrusted_z 'global') or the head (tb_z_per_traj)
            loss_dict['log_z_target'] = tb_z_per_traj(log_Z_learned, log_z_target, log_z_target_mask,
                                                      untrusted_log_Z).detach()
            if untrusted_log_Z is not None:
                loss_dict['log_z_global'] = torch.tensor(float(untrusted_log_Z))

    else:
        loss_dict = None
    if loss_dict is not None and _aux_stats:
        loss_dict.update(_aux_stats)

    return loss, loss_dict


def log_pf_estimate(log_pf, log_pb, repeats: int):
    """
    IWAE-style (eq. 27) estimate of log p_f(x), the forward policy's marginal
    probability of reaching terminal x, from K = repeats independent backward
    rollouts x -> ... -> x_0 with teacher-forced forward log-probs:

        log p_hat_f(x) = logsumexp_k(log_pf_k - log_pb_k) - log K

    log_pf/log_pb: [B * repeats] (K-tiled terminal-major layout, i.e. each
    terminal's K rollouts are contiguous -- see CrystalBuffer's `repeats`
    tiling convention). Returns log_w [B, K] (per-rollout log importance
    weight, for confidence/spread diagnostics) and log_p_hat [B].

    Reused by both terminal_mle's "exact" estimator (a training loss) and
    train.py's anchor-buffer confirmation step (a no_grad novelty check) --
    same math, different callers.
    """
    if log_pf.numel() % repeats != 0:
        raise ValueError(f"log_pf size {log_pf.numel()} not divisible by repeats={repeats}")
    B = log_pf.numel() // repeats
    log_w = (log_pf - log_pb).view(B, repeats)
    log_p_hat = torch.logsumexp(log_w, dim=1) - math.log(repeats)
    return log_w, log_p_hat


def terminal_mle(
        log_pf, log_pb,
        reps: int = None,
        do_repeats: bool = False,
        estimator: str = "bound",  # "bound" (Jensen, eq. 28) or "exact" (IWAE, eq. 27)
        dreg: bool = True,  # use detached responsibilities for "exact"
):
    """
    Returns:
        loss: scalar tensor
        stats: dict with diagnostics
    """
    if not do_repeats:
        repeats = 1
    else:
        repeats = 1 * reps

    # reshape into [B, K] where B = number of distinct terminals (before repeating)
    if log_pf.numel() % repeats != 0:
        raise ValueError(f"log_pf size {log_pf.numel()} not divisible by repeats={repeats}")

    B = log_pf.numel() // repeats
    log_pf = log_pf.view(B, repeats)
    log_pb = log_pb.view(B, repeats)

    logw = log_pf - log_pb  # [B, K]  ; log importance weights for each path

    if estimator == "bound":
        # Eq. (28): E_{τ~Pb}[ log Pf(τ) - log Pb(τ|x) ]  (sample mean over paths)
        # No importance weights needed; just average over the K samples.
        loss = -logw.mean(dim=1)  # [B]

        return loss

    elif estimator == "exact":
        assert do_repeats, "Exact MLE estimator requires minibatch repeats > 1"
        # Eq. (27): log E_{τ~Pb}[ exp(logw) ] ≈ logsumexp(logw, dim=1) - log K
        if dreg:
            # DReG-style gradient: responsibilities detached to tame variance
            with torch.no_grad():
                alpha = torch.softmax(logw, dim=1)  # [B, K]
            # Equivalent gradient to IWAE objective under DReG; stable
            loss = -((alpha * logw).sum(dim=1))  # [B]
        else:
            # Plain IWAE objective (can be higher variance) -- same reduction as log_pf_estimate
            _, log_p_hat = log_pf_estimate(log_pf.reshape(-1), log_pb.reshape(-1), repeats)
            loss = -log_p_hat

        return loss.repeat(repeats)

    else:
        raise ValueError("estimator must be 'bound' or 'exact'")


def get_tbc_loss(log_pf, log_pb, repeats: int, beta: float = 10.0):
    """
    Trajectory balance consistency (TBC) -- the data-driven, reward-free
    VarGrad of "Unifying Generative Models with GFlowNets and Beyond"
    (arXiv:2209.02606, eq. 33): at the TB fixed point, log(Pf(tau)/Pb(tau|x))
    is the SAME value (log R(x) - log Z) for every trajectory tau terminating
    in the same state x, so for K backward rollouts per terminal the reward
    cancels and consistency can be trained with no reward signal at all.
    Penalizes each rollout's deviation of logw = log_pf - log_pb from its
    terminal group's mean -- i.e. the intra-terminal variance of logw, exactly
    the trajectory-marginalization component of Var(log w) that MLE (a bound
    on the K-sample average, not on its spread) leaves unconstrained.

    log_pf/log_pb: [B*K] trajectory-summed log-probs in the terminal-major
    K-tiled layout (each terminal's K rollouts contiguous -- the same
    CrystalBuffer `repeats` convention terminal_mle/log_pf_estimate rely on).

    Mean-centered rather than pairwise (eq. 33): the two differ only by a
    constant factor, and in the quadratic (|resid| < beta) regime the attached
    group mean contributes exactly zero gradient (residuals sum to zero per
    group), so no explicit center-detach is needed.

    Returns per-rollout losses [B*K], in input order.
    """
    assert repeats > 1, "tbc needs repeats > 1: the consistency residual is defined over K same-terminal backward rollouts"
    if log_pf.numel() % repeats != 0:
        raise ValueError(f"log_pf size {log_pf.numel()} not divisible by repeats={repeats}")
    logw = (log_pf - log_pb).view(-1, repeats)
    center = logw.mean(dim=1, keepdim=True)
    loss = beta * F.smooth_l1_loss(logw, center.expand_as(logw), reduction='none', beta=beta)
    return loss.view(-1)


def get_db_loss(log_pfs, log_pbs, log_flow, beta: float = 10.0):
    residual = log_pfs + log_flow[:, :-1] - log_pbs - log_flow[:, 1:]

    loss = beta * F.smooth_l1_loss(
        residual,
        torch.zeros_like(residual),
        reduction='none',
        beta=beta,
    ).sum(-1)
    return loss


def get_subtb_loss(log_pfs, log_pbs, log_flow, coeff_matrix, beta: float = 10.0):
    diff_logp = log_pfs - log_pbs
    diff_logp_padded = torch.cat(
        (torch.zeros((diff_logp.shape[0], 1)).to(diff_logp),
         diff_logp.cumsum(dim=-1)),
        dim=1)
    A1 = diff_logp_padded.unsqueeze(1) - diff_logp_padded.unsqueeze(2)
    A2 = log_flow[:, :, None] - log_flow[:, None, :] + A1
    A2 = beta * F.smooth_l1_loss(
        A2,
        torch.zeros_like(A2),
        reduction='none',
        beta=beta,
    )
    mask = torch.triu(torch.ones_like(coeff_matrix), diagonal=1)
    w = coeff_matrix * mask  # precompute once, ideally outside
    loss = (A2 * w).sum(dim=(-2, -1))  # or .mean() over batch
    return loss


def tb_z_per_traj(log_Z_learned, log_Z_target: Optional[torch.Tensor] = None,
                  target_mask: Optional[torch.Tensor] = None,
                  untrusted_log_Z: Optional[float] = None):
    """The Z each trajectory's TB residual is measured against. No mask: log_Z_learned.
    With a mask: the persistent target (detached) where it is True; elsewhere
    untrusted_log_Z as a constant when given, else log_Z_learned (live)."""
    if target_mask is None:
        return log_Z_learned
    other = log_Z_learned if untrusted_log_Z is None else torch.full_like(log_Z_learned, float(untrusted_log_Z))
    return torch.where(target_mask, log_Z_target.detach(), other)


def untrusted_z_for(condition_log_z, use_persistent_z: bool):
    """The tracker's fallback Z for conditions below min_visits, or None (keep the head):
    only under a persistent TB target, and only as ConditionLogZTracker.untrusted_fallback
    decides (untrusted_z 'global', level initialised)."""
    if not use_persistent_z or condition_log_z is None:
        return None
    return condition_log_z.untrusted_fallback()


def get_tb_loss(log_Z_learned, log_pb, log_pf, log_r,
                beta: float = 10,
                log_Z_target: Optional[torch.Tensor] = None,
                target_mask: Optional[torch.Tensor] = None,
                untrusted_log_Z: Optional[float] = None,
                ):
    """
    Policy/Z freezing is handled upstream by get_gfn_forward_loss /
    get_gfn_backward_loss before this is called: freeze_policy detaches
    log_pf/log_pb and freeze_z detaches log_Z_learned (and the whole
    conditioner->flow path, see gfn._update_log_flow). The TB residual just
    consumes whatever gradient state the inputs already carry, so there are
    no per-term detach_z/z_only flags here anymore.

    log_Z_target/target_mask (from ConditionLogZTracker.lookup): where
    target_mask is True, the persistent per-condition empirical log Z
    estimate is substituted for log_Z_learned in the TB residual --
    log_Z_target is always detached (a running statistic, never a network
    output), so the flow model gets no TB gradient for those trajectories
    (see emp_z_persistent for its sidecar regression target instead). Where
    target_mask is False, untrusted_log_Z is used when given (the tracker's
    all-condition level, condition_log_z.untrusted_z 'global'), else
    log_Z_learned -- see tb_z_per_traj.
    """
    log_Z_per_traj = tb_z_per_traj(log_Z_learned, log_Z_target, target_mask, untrusted_log_Z)

    tb = (log_pf + log_Z_per_traj - log_pb - log_r)

    # tb_loss = F.mse_loss(tb, torch.zeros_like(tb), reduction='none')
    tb_loss = beta * F.smooth_l1_loss(tb, torch.zeros_like(tb), reduction='none', beta=beta)
    return tb_loss


def batch_root_z(log_Z_learned, log_pb, log_pf, log_r, beta: float):
    """The level the forward TB loss is measured against when the forward
    branch trains the POLICY under rarer rollouts (fwd tb_z_source
    'batch_root'): this batch's own Huber fixed point, detached.

    With the learned scalar in the loss, a level error (the head lagging the
    policy between fills) pushes every log p_F the same way -- a bias the
    policy cannot fix and the fill removes anyway. The batch root makes the
    winsorized mean residual zero by construction, so what remains is the
    within-batch spread: a level-blind, Huber-VarGrad-like objective. The
    learned head is not in the loss and is set by z_level_fill as before.

    Falls back to the learned scalar when no row is inside the Huber knee (the
    root is undefined there), so that batch carries the level term rather
    than nothing.
    """
    with torch.no_grad():
        logw = (log_pb + log_r - log_pf).detach().flatten()
        try:
            root, _, _ = winsorized_z_root(logw, beta)
        except ValueError:
            return log_Z_learned
    return torch.full_like(log_Z_learned, float(root))


def winsorized_z_root(logw, beta: float = 10.0, iters: int = 60):
    """
    The log_Z at which THIS batch's Huber TB loss has zero Z-gradient, plus the
    standard error of that estimate. Pure function of a stored `logw` vector: no
    rollout, no energy call, no optimizer.

    get_tb_loss's residual is `log_pf + log_Z - log_pb - log_r`, i.e. `z - logw`
    for `logw = log_pb + log_r - log_pf`. The outer `beta` factor cancels
    smooth_l1's inner `1/beta`, so the Z-gradient is exactly

        dL/dz = mean_i clip(z - logw_i, +-beta)

    -- the residual itself inside the knee, saturating at +-beta outside it.
    That is nondecreasing in z and runs from -beta to +beta, so it is bracketed
    by [min(logw) - beta, max(logw) + beta]: every row clips negative at the low
    end and positive at the high end. Bisection over a FIXED iteration count
    (no data-dependent stopping, so a rerun on the same batch gives the same
    bits) lands on the root.

    THE ROOT IS A LOCATION ESTIMATOR, AND WHICH ONE DEPENDS ON beta. It is
    Huber's, winsorized at beta: rows further off than beta contribute a bounded
    +-beta rather than their true distance. Sending beta to infinity recovers the
    plain mean of logw. That is the whole reason beta is not a free knob -- on a
    left-skewed logw (a clash gives catastrophic log_r, hence a large POSITIVE
    residual) the clipped rows pull the root down, and raising beta lets them
    pull harder. Callers wanting the TB fixed point must pass the SAME beta the
    loss uses.

    The standard error is the M-estimator sandwich, and both halves are
    quantities named elsewhere in the codebase:

        se = rms(clip(resid, +-beta)) / (sqrt(B) * frac_unclipped)

    The numerator is the ruler ConditionLogZTracker.rms_z_grad reads. The
    denominator's `frac_unclipped` IS d2L/dz2, the loss's curvature in z, which
    is bounded above by exactly 1 -- so plain gradient descent on this scalar is
    stable for any step size below 2, and a step of 1 is a damped Newton step.

    se is +inf when frac_unclipped is 0. A batch whose every row is saturated
    carries no scale information about z, only a sign, so the root is not
    identified; a caller gating on se must decline to act rather than treat the
    returned root as measured.

    Returns (root, se, frac_unclipped) as plain floats.
    """
    w = torch.as_tensor(logw).detach().reshape(-1).to(torch.float64)
    if w.numel() == 0:
        raise ValueError('winsorized_z_root: empty logw')
    if not torch.isfinite(w).all():
        # One inf drags the bracket to +-inf and every bisection midpoint to nan,
        # which returns a nan root rather than raising -- and a nan filled into
        # log_Z is unrecoverable. Refuse at the door.
        raise ValueError('winsorized_z_root: logw holds non-finite entries')
    if not beta > 0:
        raise ValueError(f'winsorized_z_root: beta must be positive, got {beta}')

    lo = w.min() - beta
    hi = w.max() + beta
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = (mid - w).clamp(-beta, beta).mean() < 0
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    root = 0.5 * (lo + hi)

    signed = root - w
    resid = signed.clamp(-beta, beta)
    frac = (signed.abs() < beta).to(torch.float64).mean()
    rms = resid.pow(2).mean().sqrt()
    se = (rms / (math.sqrt(w.numel()) * frac)) if float(frac) > 0 else torch.tensor(float('inf'))
    return float(root), float(se), float(frac)


def emp_Z(gfn, log_Z, log_Z_learned, repeats, beta: float = 10):
    """Regress the flow head onto an empirical per-group log Z.

    log_Z arrives DETACHED from vg_lb/vg_lme/condition_grouped_empirical_z -- it
    is the target, so only log_Z_learned may carry gradient here. That is what
    keeps this a Z sidecar rather than a second policy loss; see the invariant
    in condition_grouped_empirical_z's docstring.
    """
    if gfn.conditional:
        # log_Z is one empirical estimate per condition group [B]; broadcast each
        # group's value back out over its `repeats` trajectories (x-repeated-K-times
        # layout, matching how mol_batch/condition were tiled) to compare row-wise.
        emp_z_loss = beta * F.smooth_l1_loss(log_Z.repeat_interleave(repeats), log_Z_learned, reduction='none',
                                             beta=beta)
    else:
        emp_z_loss = beta * F.smooth_l1_loss(log_Z.repeat(len(log_Z_learned)), log_Z_learned, reduction='none',
                                             beta=beta)
    return emp_z_loss


def z_level_loss(log_pf, log_pb, log_r, log_Z_learned, condition_id):
    """
    Condition-grouped regression of log_Z(c) onto the LIVE per-condition mean
    importance weight:

        L = mean_c ( log_Z(c) - mean_{i in c} log w_i )^2

    Z-ONLY: log w is detached, so this never touches the policy. Rides an
    existing forward rollout, so it costs no extra sampling and no extra
    reward call -- and Z must be regressed on capital-F FRESH on-policy log w,
    which is why it piggybacks rather than sampling its own.

    MAGNITUDE, NOT DISPERSION (corrected 2026-07-27). An earlier version
    mean-centered this into Var_c(e_c), on the reasoning that a uniform offset
    is "just a global Z shift TB already owns". That was wrong twice over.
    First, a uniform offset is NOT harmless: if every condition sits at
    e_c = +4 then every sample's TB residual is +4, so log_pf is pushed down
    EVERYWHERE, and since P_F is normalized the only way to comply is to move
    mass off-support -- the policy inflates at every condition at once, which
    is the same uphill mechanism as the dispersion case, just global. Second,
    TB is empirically NOT driving that mean to zero: the per-condition z_bias
    histogram sits centered near -4, not 0. Centering therefore discarded the
    single largest component of the level error. The target is every condition
    on its OWN right level, i.e. z_bias_rms / z_bias_worst -> 0, so the loss
    is the plain squared magnitude.

    WHAT IT STILL ADDS OVER TB's Z GRADIENT. It overlaps TB rather than being
    orthogonal to it (both pull log_Z toward log w), so part of its effect is
    simply a Z learning-rate multiplier. The parts that are NOT redundant:
    (a) it is QUADRATIC where TB's Huber has gone LINEAR -- past |resid| >
    beta the Huber caps magnitude but not sign, and Adam normalizes a
    persistent sign-consistent gradient to a full step, so a condition 30 nats
    off pushes exactly as hard as one 10 nats off, forever, without tripping a
    grad-norm wire. Here it pulls ~3x harder, in proportion to how wrong it
    actually is. (b) it groups by condition BEFORE squaring, so within-
    condition sampling noise averages out instead of being fitted.

    Bias note: with ~1 sample per condition per batch the group means are
    noisy, so the LOSS VALUE is biased upward by within-condition variance.
    The GRADIENT w.r.t. log_Z(c) is unbiased, which is what is used. No
    internal clip -- the tail's pull is the point -- so gradient_norm_clip is
    the backstop.

    Returns a scalar; callers expand it to per-row for the usual stack/mean.
    """
    logw = (log_r + log_pb - log_pf).detach()
    err = log_Z_learned - logw
    uniq, inverse = torch.unique(condition_id.to(err.device), return_inverse=True)
    k = uniq.numel()
    counts = torch.zeros(k, device=err.device, dtype=err.dtype).scatter_add_(
        0, inverse, torch.ones_like(err))
    group_mean = torch.zeros(k, device=err.device, dtype=err.dtype).scatter_add_(
        0, inverse, err) / counts.clamp(min=1)
    return (group_mean ** 2).mean()


def z_level_target(log_Z_emp_rows, condition_log_z, condition_id, alpha):
    """(target [N], shift [N] or None) for the condition-grouped emp_z regression of Z(c): the batch's per-condition
    level log_Z_emp_rows (the forward level J_F(c) on forward rows), plus alpha x the tracker's detached
    delta(c) = J_B(c) - J_F(c) (ConditionLogZTracker.lookup_delta), on rows whose condition has both levels trusted and
    0 on the rest. alpha 0 (or no tracker) returns the rows unchanged and shift None: Z(c) at the forward level, as
    before; alpha 1 targets the backward level."""
    alpha = float(alpha or 0.0)
    if alpha == 0.0 or condition_log_z is None or condition_id is None:
        return log_Z_emp_rows, None
    delta, mask = condition_log_z.lookup_delta(condition_id)
    shift = (alpha * delta * mask.to(delta.dtype)).to(device=log_Z_emp_rows.device, dtype=log_Z_emp_rows.dtype)
    return log_Z_emp_rows + shift, shift.detach()


def condition_temperature_groups(condition_id, log_T_tensor):
    """[N] long group id of each row over (condition_id, log10 T): the inverse of a lexicographic unique, so the groups
    are numbered in (condition, temperature) order. Rows of one repeats tile share one temperature value, so float
    equality groups them. With a single temperature the partition and its order are condition_id's."""
    cid = torch.as_tensor(condition_id).reshape(-1)
    key = torch.stack([cid.double(), torch.as_tensor(log_T_tensor).to(cid.device).reshape(-1).double()], 1)
    return torch.unique(key, dim=0, return_inverse=True)[1]


def condition_group_stats(condition_id, min_group_count: int = 2):
    """
    Draw-composition readout for condition-grouped VarGrad: how a batch's rows
    actually distribute over conditions. Measures the DRAW rather than a
    downstream mask, so it reports identically whichever estimator branch ran,
    and both knobs that move group occupancy land in it -- `repeats` tiling and
    the branch's `condition_block_m`.

    Row-weighted deliberately. 'The average ROW sits in a group of size g' is
    what the estimator's variance depends on; an unweighted mean over groups is
    dominated by the singletons, which contribute no gradient at all (vg_loss is
    identically zero there, see condition_grouped_empirical_z).

    vg_live_frac is the load-bearing one: it is the fraction of the batch that
    carries any VarGrad gradient. A configuration that looks well-tuned but runs
    at live_frac 0.3 is training on a third of what it paid to roll out.
    """
    uniq, inverse, counts = torch.unique(condition_id, return_inverse=True,
                                         return_counts=True)
    per_row = counts[inverse].float()
    return {'vg_n_groups': per_row.new_tensor(float(uniq.numel())),
            'vg_group_size_mean': per_row.mean().detach(),
            'vg_live_frac': (per_row >= min_group_count).float().mean().detach()}


def pooled_condition_vargrad(live_fwd, live_bwd, beta: float = 40.0,
                             min_group_count: int = 2, ratio=None,
                             bridge_only: bool = False, thin_by_condition: bool = True,
                             center: str = 'mean', beta_fwd=None):
    """
    CROSS-BRANCH VarGrad: one per-condition group spanning BOTH the forward
    rollouts and the backward/buffer draws.

    WHY IT EXISTS. Each branch's own condition-grouped term centres on its own
    rows, so a uniform shift of log w across one branch's support is exactly a
    flat direction of that term and the fwd/bwd LEVEL OFFSET goes unpenalised.
    Every level term that acts on the backward branch alone is then a pure LIFT
    with no negative half, and the policy satisfies a lift by raising log P_F
    everywhere -- measured 2026-08-28 across four gains: bwd and fwd logpf_mean
    climb in lockstep and the differential settles at zero, while the gap grows.
    Pooling supplies the negative half STRUCTURALLY: the per-row coefficients
    psi_bar - psi(d_j) sum to EXACTLY zero over the pooled group, so every nat
    raised on a buffer row is paid for by the forward rows. A mass TRANSFER, not
    a lift.

    BETA IS ITS OWN KNEE and must not inherit a branch's. With buffer row
    fraction lambda_b and gap Delta, forward rows sit lambda_b*Delta from the
    pooled centre and buffer rows (1-lambda_b)*Delta the other side. Keeping the
    forward SHAPE signal needs beta >~ lambda_b*Delta; leaving buffer rows
    saturated needs beta << (1-lambda_b)*Delta -- and saturated is what we want
    for them, because they are here to supply a constant raise, not shape (their
    own branch term already carries their shape). At the measured Delta ~ 63 and
    lambda_b ~ 1/3 the usable window is roughly 21 < beta < 42.

    THE CENTRE (`center`, fwd_loss_coeffs.pooled_center). 'mean' is the term
    above: each group's rows against the group's own row mean, kept in the graph,
    so the coefficients sum to zero. One row D nats below its group moves that
    mean by D/n with no limit, and past the knee it adds up to beta/2 to every
    partner's coefficient. The two DETACHED centres score each row against a
    level L(c) that no row's residual can move, so a row's influence is its own
    psi(u_j - L), at most beta, and the term is per-row TB against L:
      'head'         L(c) = the Z(c) head at the group's condition (the stashes'
                     `log_z`, detached)
      'head_stored'  L(c) = 1/2 head(c) + 1/2 the mean u of the group's stored
                     (bwd) rows; a group with no stored row falls back to head(c)
      'mean_detached'  L(c) = the group's own row mean, detached: 'mean''s level
                     without its zero-sum coupling
      'fwd_mean'     L(c) = the mean u of the group's FIRST-side rows only,
                     detached. The first side's rows then sum to zero about it
                     (VarGrad on the policy's own samples: ranking, no level push),
                     and the stored rows are scored against the policy's own
                     level, saturated at their knee while far above it. A group
                     with no first-side row has no level and its rows carry no
                     loss that step.
    Same rows, same min_group_count gate and same knee as 'mean', so the five
    differ only in L. 'head' and 'head_stored' need the stashes' `log_z` and raise
    without it.

    A SEPARATE FIRST-SIDE KNEE (`beta_fwd`, fwd_loss_coeffs.pooled_beta_fwd; None =
    `beta`): the first side's rows (the replayed or forward draws, the policy's own
    samples) are scored at knee beta_fwd and the stored rows at beta, so a row's
    influence is at most its side's knee. Detached centres only: with 'mean' in the
    graph every row's coefficient carries the shared psi_bar, and the sides' pulls
    still balance whatever one side's knee (2 + 2 rows 40 nats either side of the
    centre, knees 5 and 40: each own sample is pushed at 22.5, not 5), so 'mean'
    refuses it. Its use: while the stored rows sit far above the policy's samples
    (the J_B - J_F gap after MLE, ~85 nats on norbornane), a mid-gap level pushes the
    policy's own samples down hard and the flow vacates what it samples; a small
    first-side knee keeps that push bounded while the stored rows' saturated pull
    (beta) still lifts the minima, and once the gap closes inside both knees the term
    is TB against the group mean.

    Returns (loss_rows, stats). `pooled_mixed_frac` is the load-bearing health
    check: a condition present in only one branch's batch forms a single-source
    group, where this term degenerates to that branch's own and its whole point
    is silently absent. Without aligned draws that fraction is ~0.19.
    """
    if center not in POOLED_CENTERS:
        raise ValueError(f"pooled_condition_vargrad: center={center!r}; must be one of {POOLED_CENTERS}")
    if beta_fwd is not None and center == 'mean':
        raise ValueError("pooled_condition_vargrad: beta_fwd (a separate first-side knee) needs a detached centre: "
                         "with 'mean' in the graph the sides' pulls balance whatever one side's knee; use "
                         "'mean_detached'")
    need = ('log_r', 'log_pb', 'log_pf', 'condition_id')
    if not live_fwd or not live_bwd:
        return None, {}
    if any(live_fwd.get(k) is None or live_bwd.get(k) is None for k in need):
        return None, {}

    dev = live_fwd['log_pf'].device

    # ADMIXTURE. lambda_b is set here rather than left to fall out of the two
    # batch sizes, because it is the knob the design turns on and the batch
    # sizes are chosen for other reasons entirely. Whichever side is
    # over-represented for the target is subsampled (rows, not weights -- the
    # weighted spelling preserves the same zero-sum property but needs a
    # weighted centre, which is a change to a shared estimator).
    n_f_all = live_fwd['log_pf'].shape[0]
    n_b_all = live_bwd['log_pf'].shape[0]

    # BRIDGE-ONLY DRAW. Uniform row subsampling is what strands the buffer rows:
    # a kept row whose condition is absent from the forward batch forms a
    # SINGLE-SOURCE group, where this term degenerates to the backward branch's
    # own and contributes no bridge. The signature is mixed_frac <= lambda_b,
    # which is impossible when every buffer row pairs (measured 0.042 at
    # lambda_b=0.05, 0.128 at 0.15). Restricting the draw to rows the forward
    # batch can actually pair with makes lambda_b buy bridge instead of dilution.
    # `pooled_pairable_frac` reports the ceiling: buffer rows are only pairable
    # where the buffer HOLDS the forward batch's conditions, which the aligned
    # draw can order first but cannot conjure.
    fc_u = torch.unique(live_fwd['condition_id'].to(dev).ravel())
    pairable = torch.isin(live_bwd['condition_id'].to(dev).ravel(), fc_u)
    n_pairable = int(pairable.sum())
    cand_b = (torch.nonzero(pairable, as_tuple=False).ravel()
              if (bridge_only and n_pairable > 0)
              else torch.arange(n_b_all, device=dev))
    n_b_pool = cand_b.numel()

    keep_f, keep_b = None, None
    if bridge_only:
        keep_b = cand_b
    if ratio is not None and 0.0 < ratio < 1.0:
        # want n_b / (n_f + n_b) == ratio, keeping as many rows as possible
        want_b = int(round(n_f_all * ratio / (1.0 - ratio)))
        if want_b <= n_b_pool:
            keep_b = cand_b[torch.randperm(n_b_pool, device=dev)[:max(want_b, 1)]]
        else:
            # not enough admissible buffer rows for the target: take them all and
            # thin the forward side instead, so the RATIO is honoured rather than
            # silently under-delivered. Achieved value is logged as
            # `pooled_lambda_b` -- read it, do not assume the request was met.
            keep_b = cand_b
            want_f = int(round(n_b_pool * (1.0 - ratio) / ratio))
            if want_f < n_f_all:
                # CONDITION-AWARE thinning. A blind randperm splits a condition's
                # forward pair and strands rows whose condition the buffer side
                # holds, so mixed groups were ~0.62 of rows by construction
                # (2000 fwd rows over 1000 conditions vs 1000 bwd rows over 500).
                # Rank forward rows with a buffer partner first, random within
                # each class, and take the head: at these sizes that is exactly
                # the paired conditions, whole.
                if thin_by_condition:
                    bc_u = torch.unique(live_bwd['condition_id'].to(dev).ravel()[cand_b])
                    f_pair = torch.isin(live_fwd['condition_id'].to(dev).ravel(), bc_u).float()
                    rank = f_pair + torch.rand(n_f_all, device=dev) * 0.5
                    keep_f = torch.argsort(rank, descending=True)[:max(want_f, 1)]
                else:  # the pre-2026-09-12 condition-blind draw, kept for the A/B
                    keep_f = torch.randperm(n_f_all, device=dev)[:max(want_f, 1)]

    def take(d, idx):
        return {k: (v if idx is None else v[idx]) for k, v in d.items()}
    lf, lb = take(live_fwd, keep_f), take(live_bwd, keep_b)

    cat = lambda k: torch.cat([lf[k].to(dev), lb[k].to(dev)])
    log_r, log_pb, log_pf, cid = (cat(k) for k in need)
    n_f = lf['log_pf'].shape[0]

    if center == 'mean':
        _, _, vg = condition_grouped_empirical_z(
            log_pb, log_pf, log_r, cid, lme=False, beta=beta,
            min_group_count=min_group_count, detach_center=False)
    if 'log_z' in lf and 'log_z' in lb:
        head = cat('log_z').detach()
    elif center in HEAD_CENTERS:
        raise ValueError(f"pooled_condition_vargrad: center={center!r} needs the stashes' "
                         f"'log_z' (the Z(c) head at each row); a stash without it was "
                         f"written by a caller that predates the detached centres")
    else:
        head = None

    counts_all = None  # set below
    is_bwd = torch.zeros(cid.shape[0], dtype=torch.float32, device=dev)
    is_bwd[n_f:] = 1.0
    uniq, inv = torch.unique(cid, return_inverse=True)
    k = uniq.numel()
    nb = torch.zeros(k, device=dev).scatter_add_(0, inv, is_bwd)
    nf = torch.zeros(k, device=dev).scatter_add_(0, inv, 1.0 - is_bwd)
    counts_all = nf + nb
    mixed = ((nb > 0) & (nf > 0)).float()[inv]

    # DECOMPOSITION. By the law of total variance the pooled objective is
    #     Var_pool = (1-lam_b) V_f + lam_b V_b + lam_b(1-lam_b) Delta^2
    # and only the third term is new -- the first two duplicate what the branch
    # VarGrad terms compute. Reported separately because the branch `vg_lb`
    # readouts are coefficient-gated and therefore VANISH the moment those terms
    # are switched off, which is exactly when the pooled term is carrying the
    # load.
    #
    # ⚠ UNITS AND SCOPE, because the obvious misreading is expensive. All three
    # components are MEAN SQUARES in nats^2 and `pooled_bridge_frac` is their
    # dimensionless ratio, so this is an exact law-of-total-variance split of the
    # pooled group's SPREAD -- a property of the distribution. It is NOT the
    # bridge's share of the LOSS, and must not be read as one: the loss is
    # `beta * smooth_l1(center, u, beta=beta)`, which equals the quadratic only
    # INSIDE the knee and saturates the influence weight at +-beta outside it.
    # The two agree while |u - center| << beta and come apart as the fwd/bwd gap
    # approaches beta -- measured 2026-08-28, this ratio read a CONSTANT 0.1371
    # across three betas while the true loss share moved, which is the signature:
    # a statistic computed without the huber cannot respond to beta at all.
    # At the 2026-08-31 operating point (gap ~1.3 against pooled_beta 40) every
    # row is far inside the knee, so the split is faithful; it stops being so if
    # beta is left fixed while lambda_mix advances and the gap grows.
    # A loss-share readout would be a SEPARATE key computed on psi_beta(d), not a
    # correction to this one -- they answer different questions.
    with torch.no_grad():
        u = log_ratio_detached = (log_r + log_pb - log_pf).detach()
        gsum = torch.zeros(k, device=dev).scatter_add_(0, inv, u)
        gmean = gsum / counts_all.clamp(min=1)
        fsum = torch.zeros(k, device=dev).scatter_add_(0, inv, u * (1 - is_bwd))
        bsum = torch.zeros(k, device=dev).scatter_add_(0, inv, u * is_bwd)
        fmean = fsum / nf.clamp(min=1)
        bmean = bsum / nb.clamp(min=1)
        both = (nb > 0) & (nf > 0)
        # within: mean squared deviation from each source's OWN group mean
        wf = torch.zeros(k, device=dev).scatter_add_(
            0, inv, ((u - fmean[inv]) ** 2) * (1 - is_bwd)) / nf.clamp(min=1)
        wb = torch.zeros(k, device=dev).scatter_add_(
            0, inv, ((u - bmean[inv]) ** 2) * is_bwd) / nb.clamp(min=1)
        lam = (nb / counts_all.clamp(min=1))
        bridge = lam * (1 - lam) * (fmean - bmean) ** 2
        m = both.float()
        denom = m.sum().clamp(min=1)
        within_f = ((1 - lam) * wf * m).sum() / denom
        within_b = (lam * wb * m).sum() / denom
        bridge_m = (bridge * m).sum() / denom
        total = (within_f + within_b + bridge_m).clamp(min=1e-9)
        # signed: stored side minus the first side, mean over mixed groups
        gap_signed = ((bmean - fmean) * m).sum() / denom
        if head is not None:
            hmean = torch.zeros(k, device=dev).scatter_add_(0, inv, head) / counts_all.clamp(min=1)
        if center in ('mean', 'mean_detached'):
            level = gmean
        elif center == 'fwd_mean':
            level = fmean
        elif center == 'head':
            level = hmean
        else:
            level = torch.where(nb > 0, 0.5 * hmean + 0.5 * bmean, hmean)

    live_m = (counts_all >= min_group_count).float()[inv]
    if center == 'fwd_mean':   # a group with no first-side row has no level: its rows sit out this step
        live_m = live_m * (nf > 0).float()[inv]
    # each row's knee: beta, or beta_fwd on the first side's rows
    knee = torch.full_like(u, float(beta))
    if beta_fwd is not None:
        knee[:n_f] = float(beta_fwd)
    if center == 'mean':
        # exactly 0 already on a singleton (smooth_l1(x, x)); the mask makes min_group_count > 2 mean the same here
        vg = vg * live_m
    else:
        # per-row TB against the detached level, on the rows 'mean' scores: knee * smooth_l1(L, u, knee), i.e. d^2/2
        # inside the knee and knee * (|d| - knee/2) past it, so a row's slope is capped at its own knee
        d = level[inv] - (log_r + log_pb - log_pf)
        ad = d.abs()
        vg = torch.where(ad < knee, 0.5 * d ** 2, knee * (ad - 0.5 * knee)) * live_m
    with torch.no_grad():
        n_live = live_m.sum()
        knee_frac = (((u - level[inv]).abs() > knee).float() * live_m).sum() / n_live
        center_minus_head = ((level[inv] - head) * live_m).sum() / n_live if head is not None else None

    # THE POOLED ANALOGUE OF `vg_live_frac`. A group below min_group_count
    # yields exactly zero through smooth_l1(x, x), so rows in one are paid for
    # and contribute nothing. The branch terms have had this readout for a
    # while; the pooled path shipped without it, which is why singleton backward
    # groups went unnoticed (bwd/vg_group_size_mean 1.30 against the control's
    # 1.99, 2026-08-28).
    live = (counts_all >= min_group_count).float()[inv]
    stats = {'pooled_live_frac': live.mean().detach(),
             'pooled_group_size_mean': counts_all.mean().detach(),
             'pooled_mixed_frac': mixed.mean().detach(),
             'pooled_pairable_frac': torch.tensor(
                 n_pairable / max(n_b_all, 1), device=dev),
             'pooled_n_groups': torch.tensor(float(k), device=dev),
             'pooled_lambda_b': (is_bwd.sum() / is_bwd.numel()).detach(),
             'pooled_within_f': within_f,
             'pooled_within_b': within_b,
             'pooled_bridge': bridge_m,
             'pooled_bridge_frac': bridge_m / total}
    # rows past the knee, the signed stored-minus-first gap and the centre's offset from the Z(c) head; each is left
    # out where it is undefined (no live row, no mixed group, no stashed log_z), never written as 0
    if float(n_live) > 0:
        stats['pooled_knee_frac'] = knee_frac
        if center_minus_head is not None:
            stats['pooled_center_minus_head'] = center_minus_head
    if float(m.sum()) > 0:
        stats['pooled_gap_signed'] = gap_signed
    return vg, stats


def condition_grouped_empirical_z(log_pb, log_pf, log_r, condition_id,
                                  lme: bool = False, beta: float = 10.0,
                                  min_group_count: int = 2,
                                  detach_center: bool = False):
    """
    Condition-grouped VarGrad / empirical-Z estimation for the forward loss.

    The repeats-grouped vg_lb/vg_lme assume each K-tiled block of rows is one
    estimation group -- the right shape when every condition appears once per
    batch, but wasteful for small condition libraries, where many independent
    draws share a condition. Scatter-grouping by condition_id pools BOTH the
    K repeats of a draw and every other same-condition draw in the batch into
    one estimate, so the two mechanisms compose: a 2-condition library gets
    ~B/2-sample estimates with fwd repeats = 1 (fwd tiling, unlike bwd, pays
    the full energy cost per extra rollout), while a large library where each
    condition lands ~once per batch still needs repeats > 1 to give every
    group >= K samples. No row-ordering/contiguity is assumed.

    Returns (log_Z_emp_rows, mask_rows, vg_loss), all [N] and row-aligned:
    - log_Z_emp_rows: each row's condition-group empirical log Z -- Jensen
      flavor (group mean of log_ratio, a lower bound) when lme=False,
      logmeanexp flavor when lme=True. DETACHED; see the contract note below.
    - mask_rows (bool): rows whose group had >= min_group_count samples. A
      singleton group's "estimate" is the row's own ratio -- regressing Z
      onto it degenerates to per-trajectory TB -- so by default (2) those rows
      carry no emp_z gradient. The forward Z sidecar (policy frozen) passes 1:
      there the per-row target trains Z(c) alone, with the group mean's fixed
      point inside the Huber knee (the Huber location of single rows past it),
      which is what lets forward repeats 1 still pin Z(c).
    - vg_loss: per-row huber deviation of log_ratio from its group estimate
      (the classic VarGrad policy loss; identically zero on singleton groups).

    detach_center controls WHICH gradient the huber'd VarGrad term carries.

    Un-detached (the default, and the only behaviour before 2026-08-14) the
    group centre is itself a function of theta, so autograd differentiates
    through it too -- and that differentiation is what RECENTRES the influence
    weights. With influence function psi_beta(d_i) = clip(d_i, +-beta) and
    psi_bar the group mean of those, each row's coefficient is psi_bar -
    psi(d_j), so the coefficients sum to zero EXACTLY, at any beta and whatever
    the group's residual tails do. The huber does not break that cancellation:
    in the quadratic regime psi is the identity and the coefficients are the
    centred residuals, and past the knee the centre's own term subtracts psi_bar
    instead. The gradient is a pure contrast, with no component along the
    batch-mean score.

    Detached, the centre is a constant, so the coefficients are the raw
    -psi(d_j) and they sum to -g*psi_bar over a group of size g -- nonzero as
    soon as the residual tails are asymmetric, the normal state of an
    under-covered buffer. What survives is a leftover along the batch-mean
    score, i.e. an MLE-on-buffer force whose weight is set by TAIL SKEW rather
    than by any coefficient (same shape as the saturated-backward-TB -> MLE*beta
    collapse in module_losses.md L8a). It is inert in the QUADRATIC regime,
    where psi is linear and psi_bar is zero by construction: the two forms then
    agree to precision at any group size, so the flag does nothing until the
    knee bites.

    The two coincide identically at group size 2, where d_2 = -d_1 and clip is
    odd, so sum psi_beta = 0 whatever beta is. They diverge only on groups of 3+,
    which this estimator produces whenever a condition lands in a batch more
    times than `repeats` -- so the flag is inert on some batches and live on
    others in the same run.

    THE RETURNED log_Z_emp_rows IS DETACHED (2026-08-17; it was live before, and
    that was a defect, not a design). It is a regression TARGET -- emp_z pulls
    the flow head onto it -- and a target must not push back. Left live,
    smooth_l1(log_Z_emp_rows, log_Z_learned) has BOTH arguments in the graph, so
    under freeze_policy 0 the Z sidecar hands the policy a gradient of the same
    magnitude as the one it hands Z: the policy is driven to move its own
    group-mean log w onto the flow head. Since every residual in a condition
    shares one sign and beta saturates the magnitude, that arrives as a
    constant-size per-condition force on the policy -- near-zero expectation
    on-policy (the score identity in L9) but variance comparable to VarGrad's
    own, i.e. pure noise injection at whatever weight emp_z carries.

    The invariant: the policy never differentiates through an empirical Z except
    in the TB-family terms, where the Z residual IS the objective (get_tb_loss).
    The VarGrad term is not an exception to it -- there the group centre is the
    estimator rather than a target, and detach_center is the knob that governs
    it.

    Detaching here does NOT touch vg_loss: vg_center is taken above, before the
    return, so the VarGrad term is bit-identical either way.
    """
    log_ratio = log_r + log_pb - log_pf
    uniq, inverse = torch.unique(condition_id.to(log_ratio.device), return_inverse=True)
    k = uniq.numel()

    counts = torch.zeros(k, device=log_ratio.device, dtype=log_ratio.dtype).scatter_add_(
        0, inverse, torch.ones_like(log_ratio))

    if lme:
        # detached max-shift: the standard logsumexp trick -- the shift cancels
        # exactly in the value and the gradient still flows through exp/sum
        group_max = torch.full((k,), float('-inf'), device=log_ratio.device,
                               dtype=log_ratio.dtype).scatter_reduce_(
            0, inverse, log_ratio.detach(), reduce='amax', include_self=True)
        shifted = (log_ratio - group_max[inverse]).exp()
        sum_exp = torch.zeros(k, device=log_ratio.device, dtype=log_ratio.dtype).scatter_add_(
            0, inverse, shifted)
        group_z = group_max + sum_exp.log() - counts.log()
    else:
        group_z = torch.zeros(k, device=log_ratio.device, dtype=log_ratio.dtype).scatter_add_(
            0, inverse, log_ratio) / counts.clamp(min=1)

    log_Z_emp_rows = group_z[inverse]
    mask_rows = counts[inverse] >= min_group_count
    vg_center = log_Z_emp_rows.detach() if detach_center else log_Z_emp_rows
    vg_loss = beta * F.smooth_l1_loss(vg_center, log_ratio, reduction='none', beta=beta)
    # detached AFTER vg_center is taken, so vg_loss is unchanged; see the
    # regression-target contract in the docstring
    return log_Z_emp_rows.detach(), mask_rows, vg_loss


def vg_lme(gfn, log_pb, log_pf, log_r, repeats, beta: float = 10,
           detach_center: bool = False):
    """Repeats-grouped VarGrad, logmeanexp centre. detach_center as in vg_lb, and
    the returned log_Z is DETACHED for the same reason."""
    log_ratio = log_r + log_pb - log_pf
    if gfn.conditional:
        # [B*repeats] -> [B, repeats]; each row is one condition's K trajectories
        log_ratio_grouped = log_ratio.view(-1, repeats)
        log_Z = torch.logsumexp(log_ratio_grouped, dim=1, keepdim=True) - math.log(repeats)  # [B, 1]
        center = log_Z.detach() if detach_center else log_Z
        vg_loss = beta * F.smooth_l1_loss(center.expand_as(log_ratio_grouped), log_ratio_grouped, reduction='none',
                                          beta=beta).view(-1)
        log_Z = log_Z.view(-1)  # [B]
    else:
        # the group here is the WHOLE batch, so log-mean-exp normalizes by the
        # batch size -- NOT by `repeats`, which is the conditional branch's
        # group size and was copied down here. Subtracting log(repeats) left the
        # centre high by log(N/repeats) = log(B) nats (~5.7 at a 300-row batch
        # with repeats 1); since the shift is constant it survives into the
        # gradient, pushing every log_ratio up, i.e. log_pf DOWN everywhere --
        # and a normalized P_F can only comply by moving mass off-support (the
        # uphill mechanism in z_level_loss's docstring). vg_lb's unconditional
        # branch takes a plain mean over the same group and was always correct.
        log_Z = torch.logsumexp(log_ratio, dim=0, keepdim=True) - math.log(log_ratio.shape[0])
        center = log_Z.detach() if detach_center else log_Z
        # vg_loss = 0.5 * (log_Z - log_ratio) ** 2
        vg_loss = beta * F.smooth_l1_loss(center.repeat(len(log_ratio)), log_ratio, reduction='none', beta=beta)
    return log_Z.detach(), vg_loss


def vg_lb(gfn, log_pb, log_pf, log_r, loss_coeffs, repeats, beta: float = 10,
          detach_center: bool = False):
    """Repeats-grouped VarGrad, Jensen (group-mean) centre.

    detach_center has the same meaning as in condition_grouped_empirical_z: it
    selects whether the huber'd term also differentiates through the centre. The
    returned log_Z is DETACHED either way -- emp_Z consumes it as a regression
    TARGET, and a target must not push back on the policy (the invariant is
    stated in condition_grouped_empirical_z). vg_loss is unaffected: its centre
    is taken before the return."""
    assert not (loss_coeffs.vg_lb > 0 and loss_coeffs.vg_lme > 0), \
        "Cannot use both vg_lb and vg_lme simultaneously"
    log_ratio = log_r + log_pb - log_pf
    if gfn.conditional:
        # [B*repeats] -> [B, repeats]; each row is one condition's K trajectories
        log_ratio_grouped = log_ratio.view(-1, repeats)
        log_Z = log_ratio_grouped.mean(dim=1, keepdim=True)  # [B, 1]
        center = log_Z.detach() if detach_center else log_Z
        vg_loss = beta * F.smooth_l1_loss(center.expand_as(log_ratio_grouped), log_ratio_grouped, reduction='none',
                                          beta=beta).view(-1)
        log_Z = log_Z.view(-1)  # [B]

    else:
        log_Z = log_ratio.mean(dim=0, keepdim=True)
        center = log_Z.detach() if detach_center else log_Z
        # vg_loss = 0.5 * (log_Z - log_ratio) ** 2
        vg_loss = beta * F.smooth_l1_loss(center.repeat(len(log_ratio)), log_ratio, reduction='none', beta=beta)
    return log_Z.detach(), vg_loss


def get_pf_retention_loss(log_Z_learned, log_pb, log_pf, log_r, beta: float = 10):
    # detached target: what log_pf "should" be at this terminal under DB.
    C = (log_Z_learned.detach() - log_pb.detach() - log_r.detach())
    delta = log_pf + C  # TB residual; grad flows ONLY via log_pf

    neg = delta.clamp(max=0.0)  # = delta where forgotten (delta<0), else 0
    # half-wave Huber: only the up-push; the mode-sharpening branch is gone
    loss = beta * F.smooth_l1_loss(neg, torch.zeros_like(neg),
                                   reduction='none', beta=beta)
    return loss
