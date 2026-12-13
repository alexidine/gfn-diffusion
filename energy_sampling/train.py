import contextlib
import copy
import gc
import math
import os
import threading
from collections import defaultdict, deque
from copy import deepcopy
from typing import Optional

# ---------------------------------------------------------------------------
# CUDA ALLOCATOR CONFIG. Two things about these lines are load-bearing.
#
# ORDER: this must precede every import that pulls in torch, and the eval
# imports below do (eval/evaluations.py imports torch). It used to sit AFTER
# them, leaving the setting's effect dependent on when torch happens to
# initialise its allocator -- a silent, version-dependent coin flip on the one
# knob that governs fragmentation.
#
# setdefault, NOT assignment: it was `os.environ[...] = ...`, which CLOBBERS
# whatever the operator exported before launch, so a sbatch setting a different
# allocator policy was silently overridden by the process it was configuring.
# As a default, the environment wins and the code supplies a floor.
#
# WHY THE FLOOR IS expandable_segments: reserved memory otherwise runs far ahead
# of live -- measured on a MACE arm, 890 MiB live against 57.7 GB reserved, 98.5%
# of it cached-but-held -- and cuda_memory_fraction is a HARD cap that counts
# those unusable blocks, so an allocation can fail with the card nearly empty.
# `garbage_collection_threshold` and `max_split_size_mb` target the same problem
# and are deliberately NOT defaulted: they change allocation for every route and
# have not been measured. Set them per run through the environment, which works
# now that this is a setdefault.
# ---------------------------------------------------------------------------
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
# os.environ["TORCH_USE_CUDA_DSA"] = "1"

from energy_sampling.eval.evaluations import to_loggable, sliced_wasserstein, adjust_fig_filesize, eval_figs, \
    log_ess_frac, condition_tracker_figs, fig_guard
from energy_sampling.eval.traj_reporting import traj_overlap_report, to_scalars

from time import time, sleep

import numpy as np
import torch

import profiling
import wandb
from tqdm import trange

from energies.molecular_crystal import MolecularCrystal, OOM_RECOVERY_KEEP_CACHE, resolve_energy_reference, merge_batches
from energy_sampling.buffer import CrystalBuffer, AnchorBuffer, ConditionLogZTracker, _per_condition_min, \
    _per_condition_max, strip_lazy_sg_caches, DEFAULT_HALF_LIFE_VISITS, toy_latent_params, FDChartState, \
    DEFAULT_GLOBAL_HALF_LIFE_UPDATES, UNTRUSTED_Z_MODES, Z_FEED_MODES, DEFAULT_EVAL_HALF_LIFE_VISITS, \
    ANCHOR_ENERGY_CURRENCY, BufferCurrencyError, \
    ORIGIN_ROLLOUT, ORIGIN_EVAL, ORIGIN_BOOTSTRAP, ORIGIN_NAMES
from energy_sampling.checkpointing import Checkpointer, MODELLER_STATE_DEFAULTS, own_store_refusal
from energy_sampling.controller import LRController
from energy_sampling import prior_scan_cache
from energy_sampling import noised_prior
from energy_sampling import physical_kick
from energy_sampling import crystal_store
from energy_sampling import store_file
from energy_sampling.crystal_store import CrystalStore
from energy_sampling.grad_clip_guard import GradClipGuard
from energy_sampling.protocol import StageProtocol, TRAIN_MODES, POOLED_SOURCES, \
    ROLLOUT_CONDITION_DRAWS, TB_Z_SOURCES
from energy_sampling import publish_names
from energy_sampling import eval_panels
from energy_sampling.ray_calibration import RayCalibration
from energy_sampling.lr_larder import Harvested, Larder, LarderScorer, to_host
from energy_sampling.eval.utils import sample_eval_fwd_trajs
from energy_sampling.eval.sg_readouts import (branch_group_stats, buffer_group_share, condition_groups,
                                               head_panel_stats, panel_line)
from energy_sampling.utils import is_cuda_oom, \
    dict2namespace, \
    get_discretizer, drain_elapsed_times, MetricTracker, quick_tb_stats, logmeanexp, \
    cal_subtb_coef_matrix, per_condition_fraction, trajectory_T
from gflownet_losses import (get_gfn_forward_loss, get_gfn_backward_loss, log_pf_estimate, combine_block_grads,
                             winsorized_z_root, pooled_condition_vargrad, tb_z_per_traj, untrusted_z_for,
                             bwd_loss_reads_reward, pathwise_settings, pathwise_term)
from progress_metrics import parse_heldout_gate, resolve_heldout_source, heldout_plateau, HELDOUT_AUTO_SOURCES
from models import GFN
from models.nf_policy import build_policy, resolve_policy_entry
from models.crystal_force import CrystalDriftForce, TrunkForce
from energy_sampling.models.aunit_periodicity import sg_periodic_centroid_axes, describe
from energy_sampling.models.dead_latent_rows import (
    resolve_dead_rows, verify_dead_rows, describe as describe_dead_rows)
from mxtaltools.common.training_utils import flatten_wandb_params
from mxtaltools.dataset_utils.utils import collate_data_list
from utils import get_train_args, get_gfn_init_state, set_seed, \
    update_ema, keeps_ema_copy, get_problem_definition, problem_hash, problem_slug, quantile_any_size, \
    weight_average_decay, WeightAverage

# bulky per-sample analysis artifacts (fingerprints, RDFs -- huge tensors) that
# can ride in on loaded datasets or analyzed batches; never read off any buffer
# draw, so stripped from EVERY buffer's storage just in case they are present
BULKY_ATTR_EXCLUDE_KEYS = ('fingerprint', 'rdf')
#: model.nf rotate_frames / mirror_frames: density_readouts also scores the first FRAME_SPREAD_ROWS fixed rows of each
#: set in FRAME_SPREAD_K frames (fixed per eval by the seed; random rotations under rotate_frames, else the identity;
#: under mirror_frames every second frame reflected) and logs <set>_frame_spread, the mean over rows of the std of
#: -log q across the frames, <set>_frame_shift, the mean over rows of (mean over frames - standard frame), and
#: <set>_frame_mean / <set>_frame_p90, the mean / 90th percentile over rows of the row's mean over frames, nats (frame_readouts);
#: under mirror_frames also <set>_mirror_shift, the mean over rows of (-log q with the molecule reflected, no
#: rotation - standard frame). All are 0 for a flow whose density does not depend on the frame (or the mirror image)
#: the molecule is presented in.
FRAME_SPREAD_K, FRAME_SPREAD_ROWS = 4, 1024

#: WALL-CLOCK SECONDS a set of occupancy readings must span before their mean is
#: allowed to stand for anything -- the metric windows and the sizer's per-rung
#: calibration both.
#:
#: WHY A SPAN AND NOT A COUNT. GPU occupancy is not white noise. A 1 Hz trace
#: taken on this project's local card measured sd 19.2 over a 2..83 range with an
#: integrated autocorrelation time of ~24 s, so readings closer together than that
#: are one observation reported several times. Every guard here used to be written
#: as a sample COUNT, which silently encodes the sampling period: at 60 s, three
#: samples span 180 s and are three near-independent looks at the card; at 2 s they
#: span 6 s and are a quarter of one. Lowering the period to buy resolution would
#: therefore have LOOSENED the very gates that exist to refuse a coin flip -- a
#: better metric and a more credulous controller in the same change.
#:
#: 60 s is ~2.5x the one autocorrelation time we have measured, on one card. It is
#: a floor chosen to be clearly past that scale, not a calibration; a route whose
#: occupancy varies on a slower cycle than this (a long eval block, a periodic
#: host stall) is not made safe by it.
_UTIL_MIN_SPAN_S = 60.0

# --- batch sizer (select_batch_size) -----------------------------------------
#: Fewer raw occupancy samples than this is a coin flip, not a rung reading. The
#: same domain boundary _gpu_util_mean draws at 5 for its windowed mean; smaller
#: here because a calibration rung reads a dedicated dwell rather than a trailing
#: window that may straddle rungs.
#:
#: A COUNT ALONE MEANS NOTHING -- see _UTIL_MIN_SPAN_S. Three samples is three
#: independent observations at a 60 s period and one observation read three times
#: at 2 s, so this bound is paired with a time span everywhere it is used.
_BS_MIN_UTIL_SAMPLES = 3
#: Dwell multiplier after which a rung still short of _BS_MIN_UTIL_SAMPLES is
#: declared starved and the walk concludes -- a sensor that answers nothing
#: removes nothing and grows nothing (S3), and waiting forever on it would leave
#: the batch parked mid-ladder with no conclusion recorded.
_BS_RUNG_TIMEOUT_INTERVALS = 20
#: Series encodings for the sizer's state, so wandb carries the account of what
#: it concluded (prints do not survive a hard-killed run).
_BS_PHASE_CODES = {None: 0, 'calibrating': 1, 'hold': 2}
_BS_REASON_CODES = {None: 0, 'no_target': 1, 'target_met': 2, 'infeasible': 3,
                    'sensor_off': 4, 'no_headroom': 5, 'stood_down': 6,
                    'wallclock_cut': 7}

# stripped from churned-buffer STORAGE at admission (draws already drop them):
# string/list attrs are never read off a buffer draw, and python-list keys make
# every subsample pay a per-element copy plus -- on GPU-resident buffers -- an
# idx.tolist() device sync. mol_dataset/prior_dataset keep them (init_identifiers
# reads .identifier); the anchor buffer keeps them (eval-cadence only).
CHURNED_BUFFER_EXCLUDE_KEYS = ('symmetry_operators', 'smiles', 'identifier') + BULKY_ATTR_EXCLUDE_KEYS


class FrozenTrainingState(RuntimeError):
    """Raised when a run is unrecoverable and should release the GPU. Emitting
    identical numbers, so its remaining wall clock is waste. Named distinctly
    so a log sweep can tell it apart from a KeyboardInterrupt (a manual kill,
    not a crash -- the replay_july26 postmortem lesson) and from an ordinary
    exception."""


class EvalDrawFloor(RuntimeError):
    """An eval loop ran out of memory at an eval draw of 1 (Modeller._cut_eval_draw): it cannot shrink further. Fatal
    for the evaluation itself; an optional readout (bwd_heldout_readouts) catches it and drops its set instead."""


def _runs_grouped_vargrad(args, branch_coeffs) -> bool:
    """Does a grouped-variance objective read THIS branch's condition groups?

    Delegates to config_invariants.runs_grouped_vargrad so the coefficient names
    live in exactly ONE place. Do NOT re-open the name list here: this gate read
    `vg_lb` alone until 2026-08-26 and `vg_lb or vg_lme` until 2026-08-28, and
    both omissions silently disabled condition-blocked draws -- groups collapsed
    to singletons and the term became a near-no-op with no error.

    `pooled_vg` is read off fwd_loss_coeffs deliberately: the cross-branch term
    pools BOTH branches' rows into one set of condition groups, so it arms the
    BACKWARD draw from a FORWARD coefficient. Widening this test on
    `branch_coeffs` alone would still read 0 on a pooled-only arm.
    """
    from config_invariants import runs_grouped_vargrad
    fwd = getattr(args, 'fwd_loss_coeffs', None)
    return runs_grouped_vargrad(
        lambda k: float(getattr(branch_coeffs, k, 0) or 0),
        lambda k: float(getattr(fwd, k, 0) or 0))


def frame_readouts(key, f_std, f_all) -> dict:
    """The frame statistics of density_readouts for one readout set: f_std [rows] is each row's -log q in its standard
    frame, f_all [rows, K] the same rows in K random frames (FRAME_SPREAD_K), nats. Rows with any non-finite value are
    left out; no finite row, no keys.
      <key>_frame_spread  mean over rows of the std of -log q across the K frames
      <key>_frame_shift   mean over rows of (mean over the K frames - standard frame)
      <key>_frame_mean    mean over rows of the row's mean -log q across the K frames: the random-frame -log q
      <key>_frame_p90    90th percentile over rows of the row's mean -log q across the K frames: the random-frame
                          tail, the frame-averaged counterpart of <key>_p90 (which is the standard frame, over all the
                          set's readout rows rather than the first FRAME_SPREAD_ROWS)"""
    okf = torch.isfinite(f_all).all(1) & torch.isfinite(f_std)
    if not bool(okf.any()):
        return {}
    rows = f_all[okf]
    return {f'{key}_frame_spread': float(rows.std(1).mean()),
            f'{key}_frame_shift': float((rows.mean(1) - f_std[okf]).mean()),
            f'{key}_frame_mean': float(rows.mean(1).mean()),
            f'{key}_frame_p90': float(torch.quantile(rows.mean(1).double(), 0.9))}


def generalisation_gaps(out, trained=None) -> dict:
    """The generalisation gaps of Modeller.density_readouts' readouts `out` (nats; one chart, so no reference term),
    each readout minus its reference, where both are present:
      eval_test/mle_gap               held-out molecules against the training molecules' crystals: on the crystal
                                      trainer's frozen lists (Modeller._eval_panels) the training list, cut by the
                                      same rule; otherwise a pre-noised prior's clean training anchors
                                      (eval_bwd/mle_anchors) where it has them, else the molecules_path crystals
      eval_bwd/mle_heldout_gap        held-out anchor groups against the training rows
      eval_bwd/mle_kernel_heldout_gap held-out basins' kernel draws against the training basins'
      eval_bwd/mle_fresh_gap          fresh kernel draws against the points trained on (`trained`, only where those
                                      are draws of the readout kernel itself: Modeller._fresh_gap_source)"""
    test_ref = next((k for k in ('eval_bwd/mle_anchors', 'eval_bwd/mle_mol_crystals', 'eval_bwd/mle') if k in out),
                    'eval_bwd/mle')
    gaps = {'eval_test/mle_gap': ('eval_test/mle', test_ref),
            'eval_bwd/mle_heldout_gap': ('eval_bwd/mle_heldout_rows', 'eval_bwd/mle'),
            'eval_bwd/mle_kernel_heldout_gap': ('eval_bwd/mle_kernel_heldout', 'eval_bwd/mle_kernel')}
    if trained is not None:
        gaps['eval_bwd/mle_fresh_gap'] = ('eval_bwd/mle_kernel', trained)
    return {gap: out[a] - out[b] for gap, (a, b) in gaps.items() if a in out and b in out}


def eval_cadence_fires(step_ind, every_n_evals, eval_period) -> bool:
    """An eval-relative cadence: True when `step_ind` is a multiple of
    `every_n_evals * eval_period`. Read on the step grid rather than by counting
    evaluations, so the phase survives a resume and the step-50, request_eval and
    other off-grid evaluations do not advance it. `every_n_evals` null or 0, or
    `eval_period` null or 0, is off."""
    n, period = int(every_n_evals or 0), int(eval_period or 0)
    return n > 0 and period > 0 and int(step_ind) % (n * period) == 0


def safe_histogram(data, num_bins=32):
    """
    wandb.Histogram that tolerates degenerate input. numpy's histogram raises
    "Too many bins for data range" not only on constant data but on any tiny
    float32 range -- the reported crash was a log-temperature array with amax
    3.1659272 / amin 3.165927 (range ~2e-7), which overflows float32 bin-edge
    math even though it is nominally non-constant. Casting to float64 gives
    enough headroom to bin such data; empty/all-nonfinite and exactly-constant
    inputs (e.g. a Jensen gap that is all-zeros before conditions diverge) get an
    explicit single-bin histogram; and a try/except catches any residual
    degenerate case so logging never crashes.
    """
    a = np.asarray(data, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return wandb.Histogram(np_histogram=([0], [0.0, 1.0]))
    lo, hi = float(a.min()), float(a.max())
    if hi > lo:
        try:
            return wandb.Histogram(a, num_bins=num_bins)
        except ValueError:
            pass
    return wandb.Histogram(np_histogram=([int(a.size)], [lo - 0.5, lo + 0.5]))


def loggable_array(a, num_bins=32):
    """
    Prep an array-valued metric for wandb.log. wandb auto-compresses any raw
    array (>32 elements) into a 32-bin histogram via the same fragile
    numpy.histogram path safe_histogram guards -- so build the histogram
    ourselves instead of handing wandb a raw array. Size<=1 (incl. 0-d) reduces
    to a plain scalar.
    """
    a = np.nan_to_num(np.asarray(a, dtype=np.float64)).ravel()
    if a.size <= 1:
        return float(a[0]) if a.size else 0.0
    return safe_histogram(a, num_bins=num_bins)


def _uniform_draw(n: int, k: int) -> torch.Tensor:
    """
    Draw up to k positions from range(n), uniformly, without replacement.
    NOT the caller's original indices -- callers index their own index
    tensor by the result (e.g. `elig[_uniform_draw(elig.numel(), k)]`).

    Used for replay-buffer admission/purge (see manage_replay_buffer):
    selection lives at the draw (prioritise/kappa), not at intake, so both
    sides of buffer churn are residual-independent by construction.
    """
    k = min(k, n)
    if k <= 0:
        return torch.zeros(0, dtype=torch.long)
    return torch.randperm(n)[:k]


def _dataset_row_batches(source, limit: Optional[int] = None):
    """The rows of a prior-dataset-like `source` (anything with a `.batch`) as full graph
    batches, randomly subsampled to `limit` rows when there are more.

    One batch, a clone of the resident one, unless the source offers `row_batches` and it
    returns chunks: a compact conformer store (buffer.py::ConformerGraphHooks.row_batches)
    hands its rows out a chunk at a time, so no caller holds every row in full at once.
    """
    chunks = getattr(source, 'row_batches', None)
    chunks = chunks(limit) if chunks is not None else None
    if chunks is not None:
        return chunks
    batch = source.batch.clone()
    if limit is not None and batch.num_graphs > limit:
        keep = torch.randperm(batch.num_graphs)[:limit]
        batch = batch.subsample_new_batch(keep)
    return [batch]


#: Rows per chunk when buffers.anchor_buffer.seed_floors_only reads the prior dataset (Modeller.init_anchor_buffer_seed)
ANCHOR_FLOOR_CHUNK_ROWS = 1_000_000


def _dataset_row_chunks(source, chunk_rows: int):
    """Every row of a prior-dataset-like `source`, as consecutive graph batches of at most `chunk_rows` rows, sliced
    from the resident batch without first cloning it whole (_dataset_row_batches clones it, a second full copy on the
    source's device). A source offering `row_batches` (a compact conformer store) hands out its own chunks."""
    chunks = getattr(source, 'row_batches', None)
    chunks = chunks(None) if chunks is not None else None
    if chunks is not None:
        yield from chunks
        return
    batch = source.batch
    n = int(batch.num_graphs)
    for start in range(0, n, int(chunk_rows)):
        yield batch.subsample_new_batch(torch.arange(start, min(start + int(chunk_rows), n), device=batch.ptr.device))


#: Wall time when train.py was imported: Modeller.vram_ledger stamps each init milestone with the seconds since
PROCESS_T0 = time()

#: pooled_condition_vargrad readouts that log_metrics also publishes as means over the steps since the last log
POOLED_RUNNING_KEYS =('pooled_knee_frac', 'pooled_gap_signed', 'pooled_center_minus_head')

#: The conversion Modeller._refuse_mirrored_rows names for a refused file. It lives in a
#: build script, which the trainer does not import, so it is named here and not called.
TRAINER_CHART_CONVERSION = 'build_qm9_full_prior.py::to_trainer_chart'


def mirrored_rows(batch):
    """Rows of a stored crystal batch with an ACTIVE asymmetric unit whose
    `aunit_handedness` is not +1, as (Z'=1 row indices, Z'>1 row indices).

    Active means column < the row's z_prime: collate zero-pads the columns past a
    row's own Z', and those pads are not a handedness. A batch without the column
    (a conformer graph, a latents-only file) has no such rows; a batch without
    z_prime is read as Z'=1 throughout.
    """
    h = getattr(batch, 'aunit_handedness', None)
    empty = torch.zeros(0, dtype=torch.long)
    if h is None:
        return empty, empty
    n = int(batch.num_graphs)
    h = torch.as_tensor(h).detach().cpu().reshape(n, -1)
    zp = getattr(batch, 'z_prime', None)
    zp = (torch.ones(n, dtype=torch.long) if zp is None
          else torch.as_tensor(zp).detach().cpu().reshape(-1).long().clamp(min=1))
    active = torch.arange(h.shape[1])[None, :] < zp[:, None]
    off = ((h != 1) & active).any(dim=1)
    return (torch.nonzero(off & (zp == 1)).flatten(),
            torch.nonzero(off & (zp > 1)).flatten())


def _val_flags(k: int, val_frac: float):
    """Per-row held-out flags for an admission batch of k rows, Bernoulli(val_frac).

    None (rather than an all-False tensor) when the split is off, so the buffer
    takes its own default and a val_frac of 0 costs nothing. Held-out rows are
    flagged at ADMISSION and never re-flagged, and they take eviction exactly
    like any other row -- which is what keeps the held-out pool a refreshing
    uniform sample of admissions rather than a frozen cohort.
    """
    if k <= 0 or not (val_frac > 0):
        return None
    return torch.rand(int(k)) < float(val_frac)


def _origin_fracs(origin, prefix: str):
    """Composition by admission origin, one `{prefix}/{name}` share per code.

    EMPTY when the column is absent or the population is, so a store written
    before `origin` existed emits no key at all rather than a fabricated
    all-rollout composition. Every name in ORIGIN_NAMES is emitted when it is
    emitted at all -- a share that drops to zero is a reading, and a key that
    vanishes when its cohort empties would render that as a gap in the plot.
    """
    if origin is None or not len(origin):
        return {}
    codes = origin.cpu()
    n = float(codes.numel())
    return {f'{prefix}/{name}': float((codes == code).sum()) / n
            for code, name in ORIGIN_NAMES.items()}


#: (k, p) -> the Gamma(k/2, 1) quantile at 1 - p; see equipartition_bar
_EQUIPARTITION_QUANTILES = {}


def equipartition_bar(k, p: float, window: float) -> torch.Tensor:
    """
    Per-row excess-energy bar for `Nonthermal Fraction (equipartition)`, in kT:

        u*_i = Q_{Gamma(k_i/2, 1)}(1 - p) + W

    MECHANISM. Near a minimum each quadratic degree of freedom holds about
    kT/2, so under the Boltzmann target the excess over the basin minimum, in
    kT, is distributed as the sum of k_i halved chi-square(1) variables,
    Gamma(k_i/2, 1). A row above its bar is one that target puts at tail
    probability <= p from its own basin floor, after the basin floor itself is
    allowed to sit up to W above the condition's best-known energy (higher
    accepted basins). For torsions, which are bounded and hold LESS than kT/2,
    the Gamma tail is an over-estimate, so the bar is conservative there.

    WORKING ASSUMPTIONS (scoped to this metric, revisable): p =
    `nonthermal_equipartition_p` and W = `nonthermal_basin_window_kT` (the
    conformer database keeps basins within a 10 kT window).

    `k` is the row's REAL degree-of-freedom count (a tensor or int per row);
    k <= 0 has no excess to hold and gets a quantile of 0. The quantile is
    computed with scipy.stats.gamma.ppf once per distinct (k, p) and cached.
    """
    p = float(p)
    if not 0.0 < p < 1.0:
        raise ValueError(f'nonthermal_equipartition_p must be in (0, 1), got {p}')
    k = torch.as_tensor(k).detach().cpu().flatten().long()
    out = torch.zeros(k.shape, dtype=torch.float64)
    for kk in torch.unique(k).tolist():
        q = _EQUIPARTITION_QUANTILES.get((kk, p))
        if q is None:
            if kk <= 0:
                q = 0.0
            else:
                from scipy.stats import gamma
                q = float(gamma.ppf(1.0 - p, kk / 2.0))
            _EQUIPARTITION_QUANTILES[(kk, p)] = q
        out[k == kk] = q
    return out + float(window)


def group_split_means(key, values, sg, ok, args, stat='mean'):
    """{'sg<g>/<key>': the mean (stat 'median': the interpolated median, as torch.quantile) of `values` over the rows of space group g where `ok` (None:
    the finite rows), for each group the rows hold}, on a run over more than one space group (cfg:space_groups); {}
    otherwise. The space-group view of a pooled readout: one group lagging another does not show in the pooled number."""
    if len([int(g) for g in getattr(args, 'space_groups', None) or []]) < 2:
        return {}
    v = torch.as_tensor(values).detach().reshape(-1).cpu().double()
    s = torch.as_tensor(sg).detach().reshape(-1).long().cpu()
    m = torch.isfinite(v) if ok is None else torch.as_tensor(ok).reshape(-1).bool().cpu() & torch.isfinite(v)
    out = {}
    for g in sorted(set(s.tolist())):
        sel = (s == g) & m
        if bool(sel.any()):
            out[f'sg{g}/{key}'] = float(torch.quantile(v[sel], 0.5) if stat == 'median' else v[sel].mean())
    return out


def row_dof_count(sample_batch, n_rows: int, n_dof) -> torch.Tensor:
    """
    Per-row real degree-of-freedom count, [n_rows] long.

    A batch carrying `state_mask` (the conformer CARRIER, energies/
    conformer_carrier.py::carrier_pad_condition) owns only the True columns
    of each row; the rest are pads pinned to 0 (ConformerGFN._pin_dead), so a
    row's count is its mask's row sum. Every other batch gives each row
    `n_dof`, the count log_nonthermal_tail already uses (gfn_model.live_dim,
    else data_ndim). A mask that does not tile the rows raises.
    """
    mask = getattr(sample_batch, 'state_mask', None) if sample_batch is not None else None
    if mask is None:
        return torch.full((int(n_rows),), int(n_dof), dtype=torch.long)
    mask = torch.as_tensor(mask).detach().cpu()
    if n_rows <= 0 or mask.numel() % n_rows:
        raise RuntimeError(f'state_mask has {mask.numel()} entries, which does not tile '
                           f'{n_rows} rows; the eval batch and the scored rows disagree')
    return mask.reshape(int(n_rows), -1).bool().sum(-1).long()


def energy_function_kwargs(args, device):
    """MolecularCrystal's constructor arguments for a run config: the trainer's, and an offline builder's that must
    score rows exactly as the trainer would (data_processing/build_noised_prior.py)."""
    energy_config = {
        'device': device,
        'energy_function': args.energy_function,
        'mlip_path': args.mlip_path,
        'space_groups': args.space_groups,
        'z_primes': args.z_primes,
        'sg_conditioning': args.sg_conditioning,
        'temperature_conditioning': args.temperature_conditioning,
        'zp_conditioning': args.zp_conditioning,
        'vector_conditioning': getattr(args, 'vector_conditioning', False),
        'vector_conditioning_dim': getattr(args, 'vector_conditioning_dim', None),
        'embedding_conditioning': getattr(args, 'embedding_conditioning', False),
        'embedding_conditioning_dim': getattr(args, 'embedding_conditioning_dim', None),
    }
    energy_config.update(args.energy_config.__dict__)
    return energy_config


class Modeller:
    def __init__(self, args=None):
        self.step_ind = None
        # Guaranteed to exist before any path can reach the training loop, so
        # the per-step call needs no None check and no getattr. Replaced by the
        # configured window in init_energy_function; a disabled one here means a
        # trainer built without that step still runs rather than raising.
        self._trace_window = profiling.TraceWindow(enabled=False)
        self.args = get_train_args() if args is None else args
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(self.args.cuda_memory_fraction, device=0)
            torch.cuda.init()  # create context with the cap already in place
        else:
            # CPU-only construction has to be possible: without this guard both
            # calls raise, so Modeller could not be built at all on a machine
            # with no visible GPU -- a CI box, a login node, or any local probe
            # run under CUDA_VISIBLE_DEVICES="". The memory cap is meaningless
            # there; nothing else in __init__ needs a device.
            print("cuda unavailable -- skipping memory-fraction cap and context init")

        set_seed(self.args.seed)
        if 'SLURM_PROCID' in os.environ:
            self.args.seed += int(os.environ["SLURM_PROCID"])

        config = self.args.__dict__
        config["Experiment"] = "{args.energy}"
        self.run_name = str(self.args.tag) + '_' + str(self.args.run_name)

        # fingerprint of the energy function + prior this run is training against,
        # as opposed to training hyperparameters - see checkpointer.save / checkpointer.path_for
        self.problem_def = get_problem_definition(self.args)
        self.problem_hash = problem_hash(self.problem_def)
        self.problem_slug = problem_slug(self.args, self.problem_def)

        self.times = {}
        # replay churn tallied across every manage_replay_buffer call (train
        # steps and eval alike), drained and logged once per eval in log_metrics
        self.replay_churn = {'admitted': 0, 'evicted': 0, 'reward_rejected': 0}
        # eviction-cause tallies (see manage_replay_buffer's eviction split):
        # drained and logged once per eval alongside replay_churn. 'expired*'
        # keys carry the HAZARD (random-eviction) cohort -- the unbiased
        # readout of the live population -- while 'backstop' counts the one
        # remaining age-targeted cause.
        self.replay_cohort = {'backstop': 0,
                              'expired': 0, 'expired_undrawn': 0,
                              'expired_drawn': 0, 'expired_draws_sum': 0,
                              'expired_delta_sum': 0.0, 'expired_delta_n': 0}
        # last answer from replay_in_play(), for the transition print only (None
        # = never asked). Deliberately NOT checkpointed: it drives nothing.
        self._replay_managed = None
        # prior_buffer churn decomposed by admission SOURCE, tallied across every
        # manage_prior_buffer/top_up_prior_from_anchors/grow_prior_buffer call and
        # drained once per eval in log_buffer_stats. The point is the source mix:
        # from_anchors dominating from_prior_model means the prior has stopped
        # discovering admissible samples on its own and the buffer is living off
        # replayed archive material (see manage_prior_buffer's reach trigger)
        # 'budget' is the churn quota the prior-model draw was asked for, so the
        # admitted counts can be read as an admission RATE, not just a raw count
        self.prior_churn = {'from_prior_model': 0, 'from_anchors': 0, 'from_seed': 0,
                            'evicted': 0, 'budget': 0, 'expired': 0, 'anchor_floor': 0}
        self.device = self.args.device
        self.checkpointer = Checkpointer(self)
        self.lr_controller = LRController(self)  # fixed-peak ramp/hold/decay; tripwires always on
        # Adaptive clip bar. Built HERE and not in init_schedulers_optimizers
        # (where ray_cal is) precisely because that runs again at every stage
        # transition: the guard's tracker is state we want to survive a
        # boundary, and what the boundary should do to it is the softer
        # refresh() -- recalibrate while the old bar stays live. Absent config
        # block => disabled => threshold() is args.gradient_norm_clip, so this is
        # inert for every existing config.
        self.grad_guard = GradClipGuard.from_config(
            self.args.gradient_norm_clip, getattr(self.args, 'grad_clip_guard', None))
        self.grad_guard.announce()
        self.protocol = StageProtocol(self)  # the declarative stage engine: coeffs, balance, exits, transitions
        # cfg heldout_gate merged over progress_metrics._HELDOUT_GATE; raises here on a malformed block
        self.heldout_gate_spec = parse_heldout_gate(getattr(self.args, 'heldout_gate', None))
        # cfg zsg_panel merged over config_invariants.ZSG_PANEL_DEFAULTS (off); raises here on a malformed block
        from config_invariants import parse_zsg_panel
        self.zsg_panel_spec = parse_zsg_panel(getattr(self.args, 'zsg_panel', None))
        self.init_train_constants()

    #: Consecutive telemetry failures tolerated before the run is torn down. A
    #: logging backend that is down for a few publishes is a nuisance; one that
    #: is gone for hundreds of them means nothing about this run is being
    #: recorded, and a training run nobody can read is not worth the GPU.
    _MAX_LOG_FAILURES = 200

    def _log_metrics(self, metrics):
        """Publish to wandb, but NEVER let telemetry kill training.

        MEASURED, three times in one morning: `wandb.log` raised
        ConnectionResetError from inside the training loop -- the local socket to
        wandb's own service process, not the network, which pings clean -- and
        took a run down at step 1550, another at step 190, and a third before it
        started. The service writes nothing to its log when it goes, so there is
        nothing to diagnose from its side.

        Metrics are DIAGNOSTICS. Losing a publish is bad; losing hours of
        training because a sidecar process died is worse, and the asymmetry is
        not close. So a failure is counted, announced once, and stepped over.

        NOT SILENT, and not unbounded. The first failure prints, the count is
        published as `run/log_failures` so a run with holes in its telemetry is
        distinguishable from one without, and a backend that stays down for
        `_MAX_LOG_FAILURES` consecutive publishes re-raises -- at that point the
        run is unreadable and continuing would burn the card for nothing.
        """
        metrics['global_step'] = int(self.step_ind) + int(getattr(self, 'step_offset', 0) or 0)
        if type(self) is Modeller:
            # the crystal trainer's published names (publish_names.RULES); the INN and
            # conformer trainers share this method and keep their writers' names
            metrics = publish_names.publish(
                metrics, detail=bool(getattr(self.args, 'log_detail', False)))
        try:
            wandb.log(metrics, step=self.step_ind, commit=True)
        except Exception as e:  # noqa: BLE001 - telemetry only
            self._log_failures = getattr(self, '_log_failures', 0) + 1
            self._log_failures_total = getattr(self, '_log_failures_total', 0) + 1
            if self._log_failures == 1:
                print(f"wandb.log failed at step {self.step_ind} "
                      f"({type(e).__name__}: {e}). Training continues -- metrics "
                      f"are diagnostics, and a dead logging sidecar must not end "
                      f"a run. Further failures are counted in "
                      f"run/log_failures, not printed.")
            if self._log_failures >= self._MAX_LOG_FAILURES:
                raise RuntimeError(
                    f"wandb.log has failed {self._log_failures} times in a row "
                    f"(last: {type(e).__name__}: {e}). Nothing about this run is "
                    f"being recorded, so it is not worth continuing.") from e
            return
        # a publish that lands clears the CONSECUTIVE count, not the total
        self._log_failures = 0

    def _ray_probe_armed(self) -> bool:
        """Arm the ray probe iff THIS stage asked for it (lr_sensor kind 'ray').

        A stage with NO lr_sensor block used to arm it anyway, governed by the
        global ray_calibration.enabled. That default is retired: omitting the
        block now means NO LR sensor, which is what it reads like. `_ray_askers`
        is the whole switch, and its docstring carries why no startup check
        stands beside it.

        arm() is called ONLY on the armed path: it clones every policy parameter,
        which is not something to spend on a stage that will not measure. So the
        three ways a calibration can fail are separated BEFORE the clone, and
        they are not the same failure:

          refuse  the controller would discard the reading (warmup, historically)
                  -- CONSUMES the period, so the first applied calibration lands
                  on the step it always did (RayCalibration.refuse).
          refuse  an ACTIVE branch of this stage cannot be replay-scored, so the
                  composite the optimizer step descends cannot be formed. Also
                  consumes the period: nothing about it changes with time.
          defer   the larder has not yet accumulated n_sub batches of every
                  active branch that this step did not train on. KEEPS the
                  period latched -- it will be ready shortly, and a stage entry
                  is exactly when the harvest is thinnest.

        THE PRE-DRAW GATE IS NO LONGER ABOUT RNG. It used to be: `measure` drew
        n_sub sub-batches from the replay buffer, and those draws consume RNG
        that nothing restores, so a calibration whose reading the controller
        then discarded still changed every subsequent training step (F-039). The
        larder draw is deterministic and consumes none, so that cost is gone --
        the gate now buys the parameter clone and the forward passes, which is a
        smaller but still real saving. `test_lr_larder.py` pins the RNG-neutrality
        so it cannot be lost silently.
        """
        sensor = self.protocol.stage.lr_sensor
        if sensor is None or sensor['kind'] != 'ray':
            return False
        if not self.ray_cal.due(self.step_ind):
            return False
        refusal = self.lr_controller.calibration_refusal() or self._probe_refusal()
        if refusal is not None:
            self.ray_cal.refuse(refusal, self.step_ind)
            return False
        if not self.larder.have(tuple(self._probe_weights),
                                self.ray_cal.n_sub, self._probe_exclude_from):
            self.ray_cal.defer('larder_filling', self.step_ind)
            return False
        return self.ray_cal.arm(self.step_ind)

    def _probe_refusal(self):
        """Why this stage's composite cannot be formed at all, or None.

        Structural, so it consumes the period rather than deferring. Two cases,
        and the second is the one section 6A of the 2026-08-21 handoff says to
        assert rather than assume: a branch whose bank carries a term the
        backward (replay) evaluator has no counterpart for cannot be scored, and
        a composite missing an active branch is the optimum for a direction
        nobody took. `var_conditioning` is a live example -- its fwd bank runs
        `emp_z: 1.0` through the condition-grouped path -- so this refuses
        rather than silently dropping the branch.
        """
        if self.larder is None:
            return 'no_larder'
        if not self._probe_weights:
            return 'no_active_branch'
        for branch in self._probe_weights:
            reason = self.larder_scorer.refusal(branch)
            if reason is not None:
                if reason not in self._probe_refusals_seen:
                    self._probe_refusals_seen.add(reason)
                    print(f"raycal: refusing -- branch '{branch}' cannot be "
                          f"replay-scored ({reason}); the fused composite this "
                          f"stage descends cannot be formed")
                return 'branch_refused'
        return None

    def _ray_askers(self):
        """Stages declaring `lr_sensor: {kind: ray}`. This IS the probe's switch.

        THE ONLY ONE, and that is why there is no startup coherence check beside
        it. The probe used to arm by OMISSION -- any stage with no lr_sensor
        block ran it whenever a separate `ray_calibration.enabled` flag was true
        -- which is backwards for a probe that has to be coherent with what a
        stage trains. A stage could then ask for `ray` while the flag said
        false, and train at its seed LR with the config claiming a sensor.

        That flag is GONE (utils._RETIRED_KEYS carries all three spellings) and
        `enabled` is DERIVED from this list, so the disagreement is
        unrepresentable rather than caught: `_check_ray_wiring` used to raise on
        that pair, then survived the retirement as a NOTE saying the block was
        inert, and was deleted 2026-09-10. Nothing acted on the NOTE, and a
        `ray_calibration` block with no asker is a legitimate configuration --
        the parameters are shared storage that any stage opting in still reads.

        Whether a config may declare `ray` at all is decided upstream, at
        protocol.LR_SENSOR_KINDS: drop it from that tuple and `_parse_lr_sensor`
        refuses the stage by name at load."""
        return [s.name for s in self.protocol.stages
                if s.lr_sensor is not None and s.lr_sensor['kind'] == 'ray']

    def _larder_harvest(self, branch, loss_dict, condition, condition_id,
                        mol_batch, traj, repeats, scramble_tiles=0,
                        sample_weights=None):
        """Tee one live batch into the larder, if one is being kept.

        `traj` is the draw's stored path where there is one (replay), and
        otherwise the path the step ACTUALLY sampled, which only ever surfaces
        as `loss_dict['flow_states']` -- which is why this is a tee inside the
        branch step functions rather than a wrapper around them: the loss dict
        alone carries neither `condition` nor `mol_batch`.

        Everything is parked on the HOST. See lr_larder.to_host for why the
        shallow copy in front of `.cpu()` is not optional.
        """
        if self.larder is None or not loss_dict:
            return
        t = traj if traj is not None else loss_dict.get('flow_states')
        log_r = loss_dict.get('log_r')
        if t is None or log_r is None:
            return
        self.larder.record(Harvested(
            branch=branch,
            step=int(self.step_ind),
            condition=to_host(condition),
            condition_id=to_host(condition_id),
            log_r=to_host(log_r),
            mol_batch=to_host(mol_batch),
            traj=to_host(t),
            repeats=int(repeats),
            scramble_tiles=int(scramble_tiles or 0),
            sample_weights=to_host(sample_weights)))

    def init_train_constants(self):
        for k, v in MODELLER_STATE_DEFAULTS.items():
            if k in self.args.__dict__:
                setattr(self, k, self.args.__dict__[k])
            else:
                setattr(self, k, deepcopy(v))

        self.metric_tracker = MetricTracker(period=100)
        # latest RAW per-branch loss stats (pre-EMA), refreshed by _update_rolling.
        # Deliberately not checkpointed: it's a one-step cache (the MLE slope gate
        # samples it every 10 steps into its own checkpointed window).
        self._last_stats = {}
        # last-logged value of every energy_func/ and loss_coeffs/ setting, so
        # dump_numeric can emit only the ones a stage transition actually moved.
        # Not checkpointed: an empty cache on resume just re-logs the full set
        # once, which is the right baseline for a fresh wandb run anyway.
        self._settings_log_cache = {}
        # per-submodel grad norms from the most recent reporting step, and the
        # count of non-finite-gradient steps since the last report
        self._last_grad_norms = {}
        self._grad_nonfinite = 0
        # samples and seconds accumulated since the last report, so throughput
        # is a true window ratio rather than batch_size / one sampled step time
        # (batch_size moves by 3-4x over a run, so the two are not the same)
        self._throughput = {'samples': 0, 'seconds': 0.0, 'energy_seconds': 0.0}

    # position in the protocol, derived -- checkpoints store the stage NAME; the
    # int only feeds wandb continuity and the LR controller's stage-change marker
    @property
    def phase(self):
        return self.protocol.stage.index + 1

    #: THE BUFFER CLASS EVERY CHURNED STORE IS BUILT FROM. A class attribute rather than
    #: a hardcoded name so a non-crystal Modeller can supply its own without this file
    #: growing an energy-function branch at six construction sites. Crystal behaviour is
    #: unchanged: same class, same kwargs.
    buffer_cls = CrystalBuffer

    #: the crystal store (crystal_store.py), built by init_row_store when buffers.store is enabled; None otherwise
    row_store = None

    #: the anchor store. A SEPARATE hook because AnchorBuffer is not buffer_cls: it carries
    #: its own reward/energy/surprise state and is constructed with a different signature,
    #: so it cannot be swapped by the same name. Same rationale otherwise.
    anchor_buffer_cls = AnchorBuffer

    def _buffer_kwargs(self):
        """Construction kwargs specific to the buffer's DATA MODEL, not to its policy.

        Split out for the same reason as buffer_cls: ``max_z_prime`` is meaningless on a
        conformer graph and does not merely go unused there -- MXtalBase defers unknown
        attributes to the PyG store, which raises. Sizes, devices and exclude-key sets stay
        at the call sites because they are the caller's business.

        ``x_fn`` lives here because it IS the data model: how the GFN state is
        read off a stored graph. None = latent_params() with its crystal
        gauge-fix; toy routes read gauge-FREE (every latent dim is real there --
        the fix for P1's delta-pinned u,v,w targets, 2026-08-24). On
        crystal_coordinates 'fd' it is the row's FD chart point (buffer.py::FDChartState, picklable: x_fn rides
        into the buffer sidecar), so every buffer's x -- wass, the eval figures, anchor distances and the anchor
        refresh -- is in the policy's chart.
        """
        fd = getattr(self.energy_function, 'crystal_coordinates', 'latent') == 'fd'
        return dict(max_z_prime=max(self.args.z_primes),
                    x_fn=(FDChartState(self.energy_function.data_ndim, self.energy_function.fd_layout.groups) if fd
                          else None if self.energy_function.is_crystal else toy_latent_params))

    def _eval_extra_stats(self, mol_batch):
        """Per-sample columns the eval accumulator should carry beyond the TB family.

        Crystal adds the packing coefficient. A conformer has no cell and therefore no
        packing coefficient at all -- this is a genuinely absent quantity, not one that
        defaults to zero, so the conformer override returns nothing rather than inventing
        a column of NaNs that would then be averaged into a metric.
        """
        return {'packing_coeff': mol_batch.packing_coeff,
                # the rows' space group: the backward parity plots colour by it on a run over several groups
                'sg_ind': mol_batch.sg_ind.reshape(-1)}

    def log_physical_properties(self, metrics, sample_batch, val, arr):
        """The domain's own physical-plausibility metrics.

        Split out for the same reason as _eval_extra_stats: packing coefficient and
        reduction energy are properties of a periodic cell. Overriding this is how a
        non-crystal route publishes its OWN physical metrics rather than suppressing the
        block -- an empty override would be a silent loss of the eval's physical reading.
        """
        metrics['Mean Packing Coeff'] = val(sample_batch.packing_coeff.mean())
        metrics['Packing Coeff'] = arr(sample_batch.packing_coeff.clip(max=2))
        if 'Reduction Energy' not in self._unbuilt_figures():
            metrics['Reduction Energy'] = arr((1e-3 + sample_batch.reduction_en).log10())
        metrics['Reduced Valid Fraction'] = np.mean(arr(sample_batch.reduction_en) < 1e-1)

    def _has_prior_sampler(self):
        """Is there anything to draw prior samples FROM?

        Not on the crystal route: it has no prior model, and its prior buffer fills from
        anchors (buffers.prior_buffer.source 'anchors', enforced by
        config_invariants.crystal_prior_model_is_retired). A route with a prior sampler
        -- ConformerModeller's fitted InternalPrior -- overrides this and
        sample_from_prior; grow_prior_buffer and _prior_churn_cycle's draw are reached
        only there.
        """
        return False

    def _noise_and_condition(self, batch, noise_log_range, anchor_inds=None):
        """Jitter a stored batch's state, then condition it. IN PLACE on `batch`.

        The two anchor paths (refresh_anchor_buffer_surprise, top_up_prior_from_anchors)
        ran the identical three-line crystal preamble -- log_noise_latent_parameters,
        condition_samples with sg_ind/z_prime, orient_molecule -- so it is one seam, hooked
        once. Noising happens BEFORE conditioning so the noised state is what gets
        conditioned and scored.

        `anchor_inds` names each row's position in the anchor buffer. It is unread on
        the default `tile: iso` branch (which is byte-identical to the version before
        the tile existed). Under `tile: shaped` it is the KEY into the per-anchor tile
        sidecar, so a call site that cannot supply it raises rather than falling back
        to the isotropic draw.
        """
        tile = getattr(self.args.buffers.anchor_buffer, 'tile', 'iso')
        if tile == 'shaped':
            self._shaped_anchor_tile(batch, anchor_inds)
        elif tile == 'metric':
            # the iso draw in the FD identity metric: radius 10^U(metric_noise_log_range) Angstrom
            noised_prior.metric_kick(batch, *self._metric_noise_log_range())
        elif tile == 'iso':
            batch.log_noise_latent_parameters(*noise_log_range)
        else:
            raise ValueError(f"buffers.anchor_buffer.tile must be 'iso', 'metric' or 'shaped', got {tile!r}")
        batch, log_T_tensor, condition, condition_id = self.energy_function.condition_samples(
            batch, sg_inds=batch.sg_ind, z_primes=batch.z_prime)
        batch.orient_molecule(mode='std')
        return batch, log_T_tensor, condition, condition_id

    def _metric_noise_log_range(self):
        """(lo, hi) of buffers.anchor_buffer.metric_noise_log_range, the log10 Angstrom radius range of the 'metric'
        tile; null or a malformed pair raises (no fallback to the latent noise_log_range, whose unit differs)."""
        r = getattr(self.args.buffers.anchor_buffer, 'metric_noise_log_range', None)
        if (r is None or len(r) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in r)
                or not float(r[0]) <= float(r[1])):
            raise ValueError("buffers.anchor_buffer.tile 'metric' needs metric_noise_log_range [lo, hi] (log10 "
                             f"Angstrom, lo <= hi), got {r!r}")
        return float(r[0]), float(r[1])

    @torch.no_grad()
    def _shaped_anchor_tile(self, batch, anchor_inds):
        """Replace the isotropic jitter with the per-anchor Gaussian from the sidecar.

        Draws N(x_min, V) per row, where x_min is that anchor's stored RELAXED minimum
        (not the stored anchor) and V = sum_i w_i^2 v_i v_i^T over the stored
        eigenvectors, w_i = sqrt(tile_temperature / lambda_i). A direction with
        lambda <= 0 takes tile_width_cap outright, and every w_i is capped there.

        Post-processing is the primitive's: clip into the open box, latent_to_cell_params,
        clean_cell_parameters(mode='hard'), so every consumer downstream of the seam
        (condition_samples, orient_molecule, scoring, admission) sees the same thing it
        sees on the iso branch.
        """
        tile = getattr(self, '_anchor_tile', None)
        if tile is None:
            raise RuntimeError(
                "buffers.anchor_buffer.tile is 'shaped' but no tile sidecar is loaded. "
                "It is read once by apply_anchor_buffer_policy, i.e. whenever the anchor "
                "buffer is seeded or restored -- a draw reaching here without one means "
                "the buffer was built by a path that does not call that hook.")
        if anchor_inds is None:
            raise ValueError(
                "buffers.anchor_buffer.tile is 'shaped' but this _noise_and_condition "
                "call supplied no anchor_inds, so the drawn rows cannot be matched to "
                "their tiles. Pass the anchor-buffer indices at this call site; the "
                "isotropic draw is NOT a legal substitute here.")
        inds = torch.as_tensor(anchor_inds, device=tile['x_min'].device,
                               dtype=torch.long).flatten()
        if int(inds.numel()) != int(batch.num_graphs):
            raise ValueError(
                f"shaped anchor tile: {inds.numel()} anchor indices against "
                f"{batch.num_graphs} drawn rows -- they must be 1:1 and in order.")

        cap = float(tile['width_cap'])
        evals = tile['evals'][inds]
        w = torch.where(evals > 0,
                        (tile['temperature'] / evals.clamp(min=1e-12)).sqrt(),
                        torch.full_like(evals, cap)).clamp(max=cap)
        z = torch.randn_like(w)
        delta = torch.einsum('nij,nj->ni', tile['evecs'][inds], w * z)
        x_min = tile['x_min'][inds]
        noised = (x_min + delta).clip(min=-1 + 1e-6, max=1 - 1e-6)
        batch.latent_to_cell_params(noised)
        batch.clean_cell_parameters(mode='hard')

        # displacement AFTER the box clip, so it is the move actually made
        disp = (noised - x_min).norm(dim=-1).detach().float().cpu()
        p50 = float(disp.median()) if disp.numel() else float('nan')
        p90 = float(torch.quantile(disp, 0.9)) if disp.numel() else float('nan')
        print(f"anchor tile: shaped draw, rows={int(disp.numel())}, "
              f"|x - x_min| p50={p50:.4f} p90={p90:.4f}")
        # picked up by log_buffer_stats at the next eval and drained there
        self._anchor_tile_disp = (p50, p90)

    _domain_figs = None  #: None = eval_figs uses its own crystal block, unchanged

    def _batch_latents(self, batch):
        """The GFN state carried by a STORED graph batch.

        The crystal state is the cell/pose latent, read off the graph by
        ``latent_params()``; the conformer state is the stored ``torsion_state``. Same
        rationale as buffer_cls -- ``MXtalBase.__getattr__`` defers to the PyG store, so
        ``latent_params`` does not go unused on a conformer graph, it raises. Crystal
        behaviour is unchanged: the same call, at the same sites.

        Gauge-fixing follows the route: crystals fix the free centroid axes (pure
        translation gauge, held dead in the SDE); toys must NOT (every dim is
        real there -- the P1 delta-target fix, 2026-08-24).
        """
        if getattr(self.energy_function, 'crystal_coordinates', 'latent') == 'fd':
            # energy_config.crystal_coordinates 'fd': the state is crystal_fd's chart row s, not the latent; a stored
            # row carries it once computed (_attach_fd_reference), a fresh one is canonicalised here
            state = getattr(batch, 'fd_state', None)
            if state is not None:
                return state.reshape(int(batch.num_graphs), -1).to(batch.cell_lengths.device)
            return self.energy_function.fd_rows_of(batch).to(batch.cell_lengths.device)
        return batch.latent_params(
            gauge_fix_free_axes=self.energy_function.is_crystal)

    def _live_kernel_table(self):
        """noised_prior.live_kernel: per row of the prior dataset, the factor L (live rows x live rows) of the Gaussian
        the MLE draw adds to that row in the run's chart (energy_config.crystal_coordinates), built once.

        'hessian': L = V diag(w) from the eigenpairs (lambda_i, v_i) of the Hessian of -log R -- the trainer's own
        reward in its own chart -- at the row, w_i = min(sqrt(live_tau / |lambda_i|), live_width_cap): an excess of
        live_tau / 2 nats per mode in the quadratic model; a saddle keeps its unstable directions, at the width of
        |lambda|. 'iso': L = sigma I for every row, sigma^2 = live_tau * d / mean over rows of tr|H|, the same mean
        excess spread evenly over directions. Rows are scored here once; the draws are never scored."""
        s = self._noised_prior_settings
        ds = self.prior_dataset
        if s['live_kernel'] == 'basin':
            return self._basin_kernel_table()
        if s['live_kernel'] == 'metric':
            return self._metric_kernel_table()
        if s['live_kernel'] == 'chart':
            return self._chart_kernel_table()
        if s['live_kernel'] == 'physical':
            return self._physical_kernel_table()
        live = self.gfn_model.live_idx.to(self.device)
        d, n = int(live.numel()), len(ds)
        T = float(self.energy_function.temperature)
        H = torch.zeros(n, d, d, device=self.device, dtype=torch.float64)
        with torch.enable_grad():   # the MLE draw that builds this runs under no_grad
            for lo in range(0, n, 256):
                idx = torch.arange(lo, min(lo + 256, n))
                mol = ds.batch.subsample_new_batch(idx).to(self.device)
                x0 = self._batch_latents(mol).to(self.device, torch.float32).detach()
                z = x0[:, live].clone().requires_grad_(True)
                x = x0.index_copy(1, live, z)
                temps = T * torch.ones(len(idx), device=self.device)
                e, _ = self.energy_function.analyze_crystal_batch(x, mol, temps, keep_grads=True)
                g = torch.autograd.grad((e / T).sum(), z, create_graph=True)[0]
                for j in range(d):
                    H[lo:lo + len(idx), j] = torch.autograd.grad(g[:, j].sum(), z, retain_graph=j < d - 1)[0].double()
        H = 0.5 * (H + H.transpose(1, 2))
        # on the CPU: cuSOLVER's batched eigh refuses a batch of ~80k 12x12 matrices (CUSOLVER_STATUS_INVALID_VALUE at
        # its buffer-size call, 2026-10-31); the CPU takes well under a second for it
        lam, V = (t.to(H.device) for t in torch.linalg.eigh(H.cpu()))
        cap, tau = float(s['live_width_cap']), float(s['live_tau'])
        if s['live_kernel'] == 'hessian':
            w = torch.sqrt(tau / lam.abs().clamp_min(tau / cap ** 2)).clamp(max=cap)
            L = V * w[:, None, :]
        else:
            sigma = min(math.sqrt(tau * d / float(lam.abs().sum(-1).mean())), cap)
            L = sigma * torch.eye(d, device=self.device, dtype=torch.float64).expand(n, d, d).clone()
        n_neg = int((lam < 0).any(-1).sum())
        print(f"live kernel '{s['live_kernel']}' (tau {tau:g}, width cap {cap:g}) over {n} prior rows, {d} live "
              f"chart rows: |lambda| median {float(lam.abs().median()):.3g}, rows with a negative mode {n_neg}, "
              f"widths median {float(torch.linalg.norm(L, dim=1).median()):.3g}", flush=True)
        return L.float()

    def _basin_rows(self, b, what):
        """The basin tags of the rows of batch b as CPU tensors (p [n, 12], hand [n], H [n, 12, 12], live [n, 12],
        sg [n], radius [n]); raises naming `what` when b is not a basin-set build's."""
        missing = [k for k in ('basin_p', 'basin_hand', 'basin_H', 'basin_live') if not hasattr(b, k)]
        if missing:
            raise ValueError(f"{what} needs a basin-set build (build_noised_prior --basins); the prior rows lack "
                             f"{missing}")
        return dict(p=torch.as_tensor(b.basin_p, dtype=torch.float64).reshape(-1, 12).cpu(),
                    hand=torch.as_tensor(b.basin_hand, dtype=torch.float64).reshape(-1).cpu(),
                    H=torch.as_tensor(b.basin_H, dtype=torch.float64).reshape(-1, 12, 12).cpu(),
                    live=torch.as_tensor(b.basin_live).reshape(-1, 12).bool().cpu(),
                    sg=b.sg_ind.reshape(-1).cpu(), radius=b.radius.reshape(-1).detach().cpu().double())

    def _basin_kernel_table(self):
        """noised_prior.live_kernel 'basin': per prior row, its basin's draw centre p [12] and handedness, and the
        factor L [12, 12] of the draw x = p + L z in p's own cell parameters (docs/design/basin_set.md section 4), from
        the basin's stored Hessian of the physical energy in run units (basin_H, written by build_noised_prior
        --basins), shaped by noised_prior.live_shape (noised_prior.basin_factors: 'hessian' L L^T = live_tau kT
        (H on basin_live)^-1, 'iso' the same expected excess spread evenly; modes held at width 1 in coordinates
        scaled by noised_prior.live_caps). No energy call."""
        s = self._noised_prior_settings
        b = self.prior_dataset.batch
        B = self._basin_rows(b, "noised_prior.live_kernel 'basin'")
        kT, tau = float(self.energy_function.temperature), float(s['live_tau'])
        L = noised_prior.basin_factors(B['H'], B['live'], s['live_caps'], kT, tau, s['live_shape'])
        self._basin = dict(p=B['p'], hand=B['hand'], L=L, sg=B['sg'], radius=B['radius'],
                           s0=self._batch_latents(b).detach().cpu().float(), draws=0, misses=0)
        widths = torch.linalg.norm(L, dim=2)   # per coordinate: the std of (L z)_i
        k = int(s['live_bank'])
        if k > 0:
            # the bank: k chart points per prior row, refreshed live_fresh_frac of each batch at a time
            rows = torch.arange(L.shape[0]).repeat_interleave(k)
            self._basin['bank'] = self._basin_fresh(rows).reshape(L.shape[0], k, -1)
        print(f"live kernel 'basin' (shape {s['live_shape']}, tau {tau:g}, caps {list(s['live_caps'])}) over "
              f"{L.shape[0]} prior rows: width medians per block (A, rad, frac, rad) "
              f"{[round(float(widths[:, 3 * k:3 * k + 3].median()), 4) for k in range(4)]}; bank {k} per row, "
              f"misses {self._basin['misses']} of {self._basin['draws']} draws", flush=True)
        return L

    def _basin_fresh(self, rows):
        """[len(rows), data_ndim] chart points of fresh draws around the prior rows' basin centres
        (_basin_kernel_table) in the run's chart (noised_prior.basin_draw). A draw with no chart point is redrawn up
        to noised_prior.live_redraws times; a row still without one gets its stored chart point, counted in
        self._basin['misses']."""
        B = self._basin
        rows = torch.as_tensor(rows).long().flatten().cpu()
        chart = 'fd' if getattr(self.energy_function, 'crystal_coordinates', 'latent') == 'fd' else 'latent'
        pts, ok = noised_prior.basin_draw(B['p'], B['hand'], B['L'], B['sg'], B['radius'], rows, chart,
                                          fd_coordinates=getattr(self.energy_function, 'fd_coordinates_rows', None),
                                          redraws=int(self._noised_prior_settings['live_redraws']),
                                          width=B['s0'].shape[1],
                                          pack=self.energy_function.fd_layout.pack if chart == 'fd' else None)
        out = torch.where(ok[:, None], pts, B['s0'][rows])
        B['draws'] += len(rows)
        B['misses'] += int((~ok).sum())
        return out

    def _metric_kernel_table(self):
        """noised_prior.live_kernel 'metric': the prior's own build kick, redrawn live. Each draw is
        noised_prior.metric_kick of the drawn row's stored crystal, an isotropic step in the FD identity metric (every
        coordinate in Angstrom) of length 10^U(log_lo, log_hi) at the build manifest's range, charted in the run's
        chart; unscored, so draws outside the build's energy window are kept. Shares the basin kernel's bank
        (noised_prior.live_bank points per row, live_fresh_frac of each batch redrawn; _basin_kernel_draw). Refused
        unless the prior was built with child_kernel 'metric'."""
        s = self._noised_prior_settings
        m = getattr(self, '_noised_prior_manifest', None) or {}
        if m.get('child_kernel') != 'metric':
            raise ValueError(f"noised_prior.live_kernel 'metric' redraws the prior's own metric kick: this prior was "
                             f"built with child_kernel {m.get('child_kernel', 'iso')!r} (build_noised_prior "
                             f"--child_kernel metric)")
        b = self.prior_dataset.batch
        n = int(b.num_graphs)
        self._basin = dict(kind='metric', lo=float(m['log_lo']), hi=float(m['log_hi']),
                           s0=self._batch_latents(b).detach().cpu().float(), draws=0, misses=0)
        k = int(s['live_bank'])
        source = ''
        if k > 0:
            # the bank's sidecar cache (noised_prior.cache_path 'metricbank'): FD route only, keyed on the prior file,
            # the MLE rows' own chart points (which rows, in which order), the kick, the bank size, the redraw count,
            # the seed and the chart cache's check digest (so a chart-code change redraws the bank)
            path = getattr(self.args, 'prior_path', None) if hasattr(self, 'args') else None
            chart = getattr(self, '_fd_chart_digest', None)
            key = side = hit = None
            if path and chart and os.path.exists(path):
                key = dict(file=noised_prior.file_identity(path), rows=noised_prior.digest(self._basin['s0']),
                           k=k, lo=self._basin['lo'], hi=self._basin['hi'],
                           redraws=int(s['live_redraws']), seed=int(self.args.seed), chart=chart)
                side = noised_prior.cache_path(path, 'metricbank', key)
                hit = noised_prior.load_cache(side, key)
                if hit is not None and not (tuple(hit['bank'].shape) == (n, k, self._basin['s0'].shape[-1])
                                            and bool(torch.isfinite(hit['bank']).all())):
                    print(f"fd cache {side}: bank of the wrong shape or not finite; redrawing", flush=True)
                    hit = None
            if hit is not None:
                self._basin['bank'] = hit['bank'].float()
                self._basin['draws'], self._basin['misses'] = int(hit['draws']), int(hit['misses'])
                source = f" (read from {side})"
            else:
                t0 = time()
                rows = torch.arange(n).repeat_interleave(k)
                self._basin['bank'] = self._metric_fresh(rows).reshape(n, k, -1)
                source = f" (drawn in {time() - t0:.0f} s)"
                if key is not None and noised_prior.save_cache(side, key, bank=self._basin['bank'],
                                                               draws=self._basin['draws'],
                                                               misses=self._basin['misses']):
                    source = source[:-1] + f", written to {side})"
        print(f"live kernel 'metric' (kick 10^U({self._basin['lo']:g}, {self._basin['hi']:g}) Angstrom, the build's) "
              f"over {n} prior rows; bank {k} per row{source}, fresh share {float(s['live_fresh_frac']):g}; misses "
              f"{self._basin['misses']} of {self._basin['draws']} draws", flush=True)
        return True   # the draw reads self._basin; _live_L only marks the table built

    def _metric_fresh(self, rows, chunk: int = 4096):
        """[len(rows), data_ndim] chart points of fresh metric kicks of the prior rows `rows` (_metric_kernel_table).
        A kick with no chart point (it leaves the length box, or does not canonicalise) is redrawn up to
        noised_prior.live_redraws times; a row still without one gets its stored chart point, counted in
        self._basin['misses']."""
        B, ef = self._basin, self.energy_function
        rows = torch.as_tensor(rows).long().flatten().cpu()
        prior = self.prior_dataset.batch
        out = B['s0'][rows].clone()
        done = torch.zeros(len(rows), dtype=torch.bool)
        fd = getattr(ef, 'crystal_coordinates', 'latent') == 'fd'
        for _ in range(1 + int(self._noised_prior_settings['live_redraws'])):
            pending = torch.nonzero(~done).flatten()
            if not pending.numel():
                break
            for lo in range(0, int(pending.numel()), chunk):
                part = pending[lo:lo + chunk]
                sub = prior.subsample_new_batch(rows[part].to(prior.ptr.device))
                if 'fd_state' in sub.keys():
                    delattr(sub, 'fd_state')   # the stored row's chart point, not the kicked crystal's
                noised_prior.metric_kick(sub, B['lo'], B['hi'])
                if fd:
                    params = sub.full_cell_parameters().detach().cpu()
                    hand = sub.aunit_handedness.reshape(-1).detach().cpu()
                    sg = sub.sg_ind.reshape(-1).cpu()
                    radius = sub.radius.reshape(-1).detach().cpu().double()
                    for g in sorted(set(sg.tolist())):
                        at = torch.nonzero(sg == g).flatten()
                        r = ef.fd_coordinates_rows(int(g), radius[at]).from_params(params[at], hand[at])
                        ok = r.ok.bool()
                        idx = part[at[ok]]
                        out[idx] = ef.fd_layout.pack(int(g), r.s[ok].float())
                        done[idx] = True
                else:
                    out[part] = self._batch_latents(sub).detach().cpu().float()
                    done[part] = True
        B['draws'] += len(rows)
        B['misses'] += int((~done).sum())
        return out

    #: noised_prior.live_kernel 'chart': rows per space group whose median sets the chart units per Angstrom
    CHART_KERNEL_SCALE_ROWS = 4096

    def _chart_kernel_table(self):
        """noised_prior.live_kernel 'chart': each MLE draw is a fresh kick of the drawn row's PARENT ANCHOR (of the row
        itself, for a child across a chart wall from its parent), by arithmetic on the stored chart point
        (noised_prior.chart_kick), unscored. The radius law is noised_prior.live_log_range, or
        the prior's own build range. Per space group, one scale per chart coordinate (Angstrom per unit s, the median over
        up to CHART_KERNEL_SCALE_ROWS rows) makes the step isotropic in the FD identity metric to first order."""
        s, m = self._noised_prior_settings, getattr(self, '_noised_prior_manifest', None) or {}
        center = getattr(self, '_chart_center', None)
        if center is None:
            raise ValueError("noised_prior.live_kernel 'chart' needs a pre-noised prior on the FD chart")
        b, ef = self.prior_dataset.batch, self.energy_function
        if len(center) != int(b.num_graphs) or noised_prior.digest(b.fd_state.float()) != self._chart_center_rows:
            raise ValueError("noised_prior.live_kernel 'chart': the parent table is not aligned with prior_dataset")
        rng = s['live_log_range']
        if rng is None:
            if m.get('child_kernel') != 'metric':
                raise ValueError("noised_prior.live_kernel 'chart' reads the radius law of a metric-kick build; set "
                                 f"noised_prior.live_log_range for this prior (child_kernel {m.get('child_kernel')!r})")
            rng = (float(m['log_lo']), float(m['log_hi']))
        layout = ef.fd_layout
        sg = b.sg_ind.reshape(-1).long().cpu()
        per_angstrom = torch.zeros_like(layout.live, dtype=torch.float32)
        gen = torch.Generator().manual_seed(int(self.args.seed))
        scales = {}
        for g in torch.unique(sg).tolist():
            rows = torch.nonzero(sg == g).flatten()
            rows = rows[torch.randperm(len(rows), generator=gen)[:self.CHART_KERNEL_SCALE_ROWS]].sort().values
            sub = b.subsample_new_batch(rows.to(b.ptr.device)).to('cpu')
            fc = ef.fd_coordinates_rows(int(g), sub.radius.reshape(-1).double())
            steps = noised_prior.chart_step_lengths(fc, layout.unpack(int(g), center[rows].cpu()),
                                                    noised_prior.radius_of_gyration(sub).reshape(-1), int(g))
            med = steps.median(0).values.clamp_min(1e-3)
            scales[int(g)] = [round(float(v), 3) for v in med]
            per_angstrom[layout.group_index(torch.tensor([g]))[0]] = layout.pack(int(g), (1 / med).float()[None])[0]
        # a stored child whose canonical image lies across a chart wall from its parent is an ordinary small kick that
        # sits far away in the chart: its own point centres its kick, so the mass across the wall stays in the target
        far_share = 0.0
        if m.get('log_hi') is not None:
            limit = 2.0 * 10 ** float(m['log_hi'])
            own = b.fd_state.float().cpu()
            wrap = self.gfn_model.ang_mask.bool().cpu()
            group = layout.group_index(sg)
            angstrom = torch.where(per_angstrom > 0, 1 / per_angstrom.clamp_min(1e-12), torch.zeros_like(per_angstrom))
            far = torch.zeros(len(own), dtype=torch.bool)
            for lo in range(0, len(own), 1 << 20):
                d = own[lo:lo + (1 << 20)] - center[lo:lo + (1 << 20)]
                d = torch.where(wrap, torch.remainder(d + 1, 2) - 1, d)
                far[lo:lo + (1 << 20)] = (d * angstrom[group[lo:lo + (1 << 20)]]).norm(dim=1) > limit
            center = torch.where(far[:, None], own, center)
            far_share = float(far.float().mean())
        dev = self.buffer_device
        self._chart = dict(center=center.to(dev), per_angstrom=per_angstrom.to(self.device),
                           live=layout.live.to(self.device), wrap=self.gfn_model.ang_mask.bool().to(self.device),
                           lo=float(rng[0]), hi=float(rng[1]), draws=0, out=0.0, kept=0.0)
        self._chart_center = None
        print(f"live kernel 'chart': a fresh kick of each row's parent anchor, 10^U({rng[0]:g}, {rng[1]:g}) Angstrom, "
              f"over {len(center)} rows ({far_share:.1%} across a chart wall from their parent, centred on their own "
              f"point); Angstrom per unit s by space group {scales}", flush=True)
        return True

    def _chart_kernel_draw(self, latents, inds, mol_batch):
        """noised_prior.live_kernel 'chart' on the rows `inds` (_chart_kernel_table). MLE only: the row's stored energy
        is not the kicked point's, so a draw that reads log R raises."""
        if not self._bwd_draw_is_reward_free():
            raise ValueError("noised_prior.live_kernel 'chart' draws unscored points: it needs a reward-free MLE stage")
        K, dev = self._chart, latents.device
        rows = torch.as_tensor(inds, device=K['center'].device).long().flatten()
        group = self.energy_function.fd_layout.group_index(mol_batch.sg_ind.reshape(-1).long().cpu()).to(dev)
        x, out, kept = noised_prior.chart_kick(K['center'][rows].to(dev), K['per_angstrom'][group], K['live'][group],
                                               K['wrap'], K['lo'], K['hi'], int(self._noised_prior_settings['live_redraws']))
        n = len(rows)
        K['draws'] += n
        K['out'] += out * n
        K['kept'] += kept * n
        return x.to(latents)

    @staticmethod
    def _physical_rows_digest(state):
        """A digest of every (len / 4096)-th row of chart rows `state`: what ties the parent table to prior_dataset."""
        return noised_prior.digest(state[::max(1, len(state) // 4096)].float())

    def _physical_kernel_parents(self, prior, manifest, kinds, fd_ok, keep):
        """noised_prior.live_kernel 'physical', at load: the table of the kept rows' parent anchors (self._physical).
        Returns `keep` without the rows whose parent anchor has no usable chart point: such a row has no kick to draw
        and is left out of the MLE draw, counted and printed. The prior buffer's seed is selected apart and keeps it.

        Refuses a run off the FD chart, a space group with no basis table (physical_kick.group_kit), a radius law it
        cannot read, and a kept row whose noised_parent is not an anchor of the same space group and molecule radius
        (a harvested row has none)."""
        s = self._noised_prior_settings
        if fd_ok is None:
            raise ValueError("noised_prior.live_kernel 'physical' needs energy_config.crystal_coordinates 'fd'")
        if not bool(keep.any()):   # no parent to judge: _load_noised_prior raises, naming the selection
            return keep
        rng = self._physical_log_range(s, manifest)
        kits = physical_kick.group_kits(self.energy_function.fd_layout)
        kept = torch.nonzero(keep).flatten()
        parents = noised_prior.tag(prior, 'noised_parent')[kept]
        if bool((parents < 0).any()) or bool((parents >= len(kinds)).any()) \
                or bool((kinds[parents] != noised_prior.KIND_ANCHOR).any()):
            raise ValueError("noised_prior.live_kernel 'physical': a kept row's noised_parent is not an anchor (a "
                             "harvested row has none: remove 'harvested' from noised_prior.train_kinds)")
        sg = prior.sg_ind.reshape(-1).long().cpu()
        radius = prior.radius.reshape(-1).detach().cpu()
        if bool((sg[parents] != sg[kept]).any()) or bool(((radius[parents] - radius[kept]).abs() > 1e-3).any()):
            raise ValueError("noised_prior.live_kernel 'physical': a kept row's noised_parent is another space group "
                             "or molecule radius")
        state = torch.as_tensor(prior.fd_state).float().cpu()
        uniq, pos = torch.unique(parents, return_inverse=True)
        usable = (fd_ok[uniq] & torch.isfinite(state[uniq]).all(1))[pos]
        n_lost = int((~usable).sum())
        if n_lost == len(kept):
            raise ValueError("noised_prior.live_kernel 'physical': no kept row has a parent anchor with a chart point")
        if n_lost:
            keep = keep.clone()
            keep[kept[~usable]] = False
            kept = kept[usable]
            uniq, pos = torch.unique(parents[usable], return_inverse=True)
        self._physical = dict(kits=kits, parent=pos.to(torch.int32), centre=state[uniq], sg=sg[uniq], radius=radius[uniq],
                              rg=physical_kick.radius_of_gyration_rows(prior, uniq), lo=float(rng[0]), hi=float(rng[1]),
                              n_rows=len(kept), rows_digest=self._physical_rows_digest(state[kept]), no_parent=n_lost,
                              rows=0, full_route=0, redrawn=0, kept=0)
        print(f"live kernel 'physical': a fresh metric kick of each row's parent anchor, 10^U({rng[0]:g}, {rng[1]:g}) "
              f"Angstrom, at most {1 + int(s['live_redraws'])} draws per row and then the anchor's own point; "
              f"{len(kept)} rows over {len(uniq)} parent anchors in space groups {sorted(kits)}; {n_lost} kept rows "
              f"({n_lost / (len(kept) + n_lost):.2%}) left out of the MLE draw, their parent anchor having no chart "
              f"point", flush=True)
        unread = noised_prior.physical_unread_settings(s)
        if unread:
            print(f"live kernel 'physical': these noised_prior settings are not read by this kernel: {unread}",
                  flush=True)
        return keep

    @staticmethod
    def _physical_log_range(s, manifest):
        """(lo, hi) of the kick radius 10^U(lo, hi) Angstrom: noised_prior.live_log_range, else a metric-kick build's
        manifest range; any other build without the key raises."""
        rng = s['live_log_range']
        if rng is None:
            if manifest.get('child_kernel') != 'metric':
                raise ValueError("noised_prior.live_kernel 'physical' reads the radius law of a metric-kick build; set "
                                 f"noised_prior.live_log_range for this prior (child_kernel "
                                 f"{manifest.get('child_kernel')!r})")
            rng = (float(manifest['log_lo']), float(manifest['log_hi']))
        return rng

    @staticmethod
    def _physical_warn_full_route(K):
        """Prints once when the share of kicked rows that took the full canonicaliser passes its bound."""
        if (not K.get('warned') and K['rows'] >= physical_kick.FULL_ROUTE_WARN_ROWS
                and K['full_route'] > physical_kick.FULL_ROUTE_WARN_SHARE * K['rows']):
            K['warned'] = True
            print(f"WARNING: live kernel 'physical': {K['full_route'] / K['rows']:.1%} of the {K['rows']} rows drawn so "
                  f"far took the full canonicaliser (bound {physical_kick.FULL_ROUTE_WARN_SHARE:.0%}). The draws stay "
                  f"correct but each costs far more: check physical_kick.BASIS_TABLES against the reduction walls",
                  flush=True)

    def _physical_kernel_table(self):
        """noised_prior.live_kernel 'physical' at the first draw: checks that the parent table built at load
        (_physical_kernel_parents) is aligned with prior_dataset."""
        K = getattr(self, '_physical', None)
        if K is None:
            raise ValueError("noised_prior.live_kernel 'physical' needs a pre-noised prior on the FD chart")
        b = self.prior_dataset.batch
        if K['n_rows'] != int(b.num_graphs) or self._physical_rows_digest(b.fd_state) != K['rows_digest']:
            raise ValueError("noised_prior.live_kernel 'physical': the parent table is not aligned with prior_dataset")
        return True

    def _physical_kernel_draw(self, latents, inds, mol_batch=None, repeats=1):
        """noised_prior.live_kernel 'physical' on the rows `inds`: a fresh kick of each row's parent anchor
        (physical_kick.kick, on the CPU), returned on the latents' device and dtype. MLE only: the row's stored energy
        is not the kicked point's, so a draw that reads log R raises. `inds` holds each terminal `repeats` times in a
        row (buffer.py::_sample_indices): it takes one kick, copied to its tiles, because terminal_mle's 'exact'
        estimator reads the tiles as backward paths to one terminal."""
        if not self._bwd_draw_is_reward_free():
            raise ValueError("noised_prior.live_kernel 'physical' draws unscored points: it needs a reward-free MLE "
                             "stage")
        K = self._physical
        rows = torch.as_tensor(inds).long().flatten().cpu()
        tiles = max(1, int(repeats))
        terminals = rows[::tiles]
        if not torch.equal(terminals.repeat_interleave(tiles), rows):
            raise ValueError(f"noised_prior.live_kernel 'physical': the drawn rows are not {tiles} tiles per terminal")
        p = K['parent'][terminals]
        x, counts = physical_kick.kick(K['kits'], K['centre'][p], K['sg'][p], K['radius'][p], K['rg'][p], K['lo'], K['hi'],
                                       1 + int(self._noised_prior_settings['live_redraws']))
        for name, v in counts.items():
            K[name] += v
        self._physical_warn_full_route(K)
        return x.repeat_interleave(tiles, 0).to(latents)

    def _basin_kernel_draw(self, latents, inds, mol_batch):
        """noised_prior.live_kernel 'basin': each drawn row's chart point replaced by a draw around its basin centre.
        With noised_prior.live_bank > 0, a uniformly chosen point of the row's bank, a share live_fresh_frac of the
        batch drawn fresh (_basin_fresh) and written into the slots it used; with 0, every draw fresh. The
        canonicalisation, not an energy call, is the cost: about 0.55 s per 1000 fresh MIPCAS draws on CPU
        (2026-10-30, crystal_fd's triclinic reduction)."""
        B = self._basin
        fresh_of = self._metric_fresh if B.get('kind') == 'metric' else self._basin_fresh
        rows = torch.as_tensor(inds).long().flatten().cpu()
        if 'bank' not in B:
            return fresh_of(rows).to(latents)
        k = B['bank'].shape[1]
        slot = torch.randint(k, (len(rows),))
        out = B['bank'][rows, slot].clone()
        n_fresh = int(math.ceil(float(self._noised_prior_settings['live_fresh_frac']) * len(rows)))
        if n_fresh:
            pick = torch.randperm(len(rows))[:n_fresh]
            fresh = fresh_of(rows[pick])
            out[pick] = fresh
            B['bank'][rows[pick], slot[pick]] = fresh
        return out.to(latents)

    def _live_kernel_draw(self, latents, inds, mol_batch=None, repeats=1):
        """noised_prior.live_kernel: each drawn row moved by L z in its live chart rows, z standard normal; wrapped
        rows folded onto their period, every other live row reflected into [-1, 1] (a stand-in for re-canonicalising
        across a face); dead rows untouched. 'basin' draws in cell parameters instead (_basin_kernel_draw)."""
        if getattr(self, '_live_L', None) is None:
            self._live_L = self._live_kernel_table()
        if (getattr(self, '_noised_prior_settings', None) or {}).get('live_kernel') == 'chart':
            return self._chart_kernel_draw(latents, inds, mol_batch)
        if (getattr(self, '_noised_prior_settings', None) or {}).get('live_kernel') == 'physical':
            return self._physical_kernel_draw(latents, inds, mol_batch, repeats)
        if (getattr(self, '_noised_prior_settings', None) or {}).get('live_kernel') in ('basin', 'metric'):
            return self._basin_kernel_draw(latents, inds, mol_batch)
        live = self.gfn_model.live_idx.to(latents.device)
        rows = torch.as_tensor(inds, device=latents.device).long().flatten()
        L = self._live_L.to(latents.device)[rows]
        delta = torch.einsum('nij,nj->ni', L, torch.randn(L.shape[0], L.shape[1], device=latents.device))
        z = latents[:, live] + delta
        wrap = self.gfn_model.ang_mask.to(latents.device)[live].bool()
        folded = torch.remainder(z + 1.0, 2.0) - 1.0
        refl = torch.remainder(z + 1.0, 4.0)
        refl = torch.where(refl > 2.0, 4.0 - refl, refl) - 1.0
        z = torch.where(wrap, folded, refl.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
        return latents.index_copy(1, live, z)

    def _prior_row_energy(self):
        """Per-row energy of the prior buffer AT THE CURRENT LAMBDA.

        ⚠ USE THIS, NOT `prior_buffer.y`, ANYWHERE A ROW IS COMPARED AGAINST
        Emin(c). They are not the same quantity and never have been. `y` comes
        from `_buffer_y_fn`, which returns the energy_function's name, so on the
        crystal route it is `batch.elj` -- the RAW lattice sum, with no lj_coeff,
        no /z_prime, and none of the density, pressure, reduction or jacobian
        terms. `_condition_energy_floor` returns `condition_log_z.best_energy`,
        fed `-log_r * T`, i.e. the full composite total. Subtracting one from the
        other was measured on qm9c_lam003 at -416.0 against -65.5: an offset of
        ~385 energy units against a `ramp_floor` of 100, so the expiry channel
        could essentially never fire and the reach trigger never tripped. This
        predates lambda entirely.

        Composed LIVE from the two stored legs rather than read from a frozen
        scalar, so a row admitted at one lambda is judged at today's:

            (1 - lam) * flow_energy + lam * physical_energy

        Bounding is deliberately absent from both legs and is NOT re-added: a
        stored row re-scored through prebuilt_sample_to_reward passes no
        raw_latents, so its live training energy carries none either. This is
        therefore the row's actual current training energy, which is exactly what
        "would this row still be admitted today" has to ask.

        ⚠ ONE EXCEPTION, on the energy_clip branch. There the clip brackets
        bounding, so it cannot be pulled back out and `physical_energy` carries
        the row's ADMISSION-TIME bounding penalty permanently -- the exact defect
        the paragraph above avoids everywhere else. It is tolerated because that
        branch also zeroes `bounding_total`, making `total_energy` identically
        `physical_energy`, so this function returns the composite total EXACTLY
        rather than approximately, and Emin(c) (= -log_r * T) is that same total.
        The residue is confined to rows admitted while touching the latent wall,
        which read hotter here than they now score. Those are rows the expiry
        channel wants gone, so the sign of the error is benign -- but a row can
        never shed the mark, which is why this is written down.
        """
        batch = self.prior_buffer.batch
        phys = getattr(batch, 'physical_energy', None)
        if phys is None:
            raise AttributeError(
                "prior_buffer rows carry no `physical_energy`. Every batch scored "
                "through analyze_crystal_batch gets one, so this is a buffer "
                "restored from a checkpoint written before the leg split -- its "
                "rows hold energies in an older currency and cannot be re-mixed. "
                "Rebuild the buffer rather than reading it.")
        phys = phys.detach().cpu().flatten()
        flow = getattr(batch, 'flow_energy', None)
        if flow is None:
            return phys  # lambda-free run: no leg to mix in
        lam = float(getattr(self.energy_function, 'lambda_mix', 1.0))
        return (1.0 - lam) * flow.detach().cpu().flatten() + lam * phys

    def _anchor_energy_phys(self, batch):
        """Per-row ANCHOR CURRENCY E_anchor on a run with a prior_flow; None without one.

        E_anchor is the training total at lambda = 1: the physical leg plus
        bounding, the composition generator_energy returns as `total_energy` at
        lambda=1,

            physical_energy + bounding_energy * bounding_coeff

        read off a batch scored through analyze_crystal_batch (which copies every
        ens_dict key onto it). Neither term depends on lambda, so a row's E_anchor
        frozen at admission stays valid as lambda moves.

        ⚠ NOT `_prior_row_energy` at lambda=1: that one leaves bounding out (a
        stored prior row re-scores with none), so it is the physical leg alone.

        ⚠ None WITHOUT A FLOW, rather than the same formula, for two reasons:
          1. the lambda-free anchor currency has always been the site's
             -log_r * T, and the round trip through log_r = -E/T rounds, so the
             leg sum is NOT bit-identical to it (7 of 64 rows differed, T=2.5);
          2. on the energy_clip branch bounding is sealed inside physical_energy
             while `bounding_energy` is still published, so the formula would
             count it twice. The clip cannot co-occur with a flow
             (generator_energy raises), so the formula is exact wherever it runs.
        Callers use the site's own energy instead -- see _anchor_energy.

        Raises when a flow exists and the rows cannot supply the legs, the same
        shape as _prior_row_energy: a row without them is not silently scored.
        """
        ef = self.energy_function
        if getattr(ef, 'prior_flow', None) is None:
            return None
        if batch is None:
            raise ValueError(
                "the anchor currency needs the scored batch on a run with a prior_flow, "
                "and none was materialised (return_exp=False). The mixture's -log_r * T "
                "is a different quantity there and cannot stand in for it.")
        phys = getattr(batch, 'physical_energy', None)
        bounding = getattr(batch, 'bounding_energy', None)
        if phys is None or bounding is None:
            raise AttributeError(
                "rows carry no `physical_energy`/`bounding_energy`, so their anchor "
                "currency (the total at lambda=1) cannot be formed. Every batch scored "
                "through analyze_crystal_batch carries both; these rows were built some "
                "other way. Score them before comparing them against best_energy_phys.")
        return (phys.detach().cpu().flatten()
                + bounding.detach().cpu().flatten() * ef.bounding_coeff)

    def _anchor_energy(self, batch, energy):
        """(E_anchor, energy_phys) for a scored batch whose per-row total is `energy`.

        E_anchor is the number every anchor decision compares against
        condition_log_z.best_energy_phys, and the one AnchorBuffer.energy stores;
        energy_phys is what update_best_energy takes.

          no prior_flow  E_anchor IS `energy` (the same tensor, so every anchor
                         site is bit-identical to a run without this helper) and
                         energy_phys is None (the tracker keeps its alias).
          prior_flow     both are _anchor_energy_phys(batch); E_anchor is moved
                         onto `energy`'s device and shape.
        """
        energy_phys = self._anchor_energy_phys(batch)
        if energy_phys is None:
            return energy, None
        energy = torch.as_tensor(energy)
        if energy_phys.numel() != energy.numel():
            raise ValueError(
                f"the batch carries {energy_phys.numel()} rows of legs but the site's "
                f"energy has {energy.numel()}; they must be the same rows")
        return energy_phys.to(energy.device).reshape(energy.shape), energy_phys

    def _buffer_y_fn(self):
        """The batch KEY a churned buffer reads its scalar `y` from.

        ⚠ NOT an energy comparable with Emin(c) -- see `_prior_row_energy`. This
        feeds buffer logging and the progress gate's energy marginal, both of
        which only need a consistent per-row scalar, not a calibrated total.

        ``energy_function`` doubles as that key on the crystal route -- the analysis
        attaches the term under its own name, so 'elj' is both the backend and the
        attribute. That coincidence does not survive a different energy: the conformer
        bakes its scalar as ``conformer_energy`` while its energy_function is
        ``conformer_torsions``, and passing the latter raises KeyError at buffer
        construction. Naming the key separately is what lets the two differ.
        """
        return self.args.energy_function

    @property
    def buffer_device(self):
        """
        Where the sample stores live ('cpu' default, 'cuda' opt-in): the
        churned prior/replay buffers, the static mol/prior datasets, AND the
        anchor buffer. GPU residency turns every per-step buffer op -- draws,
        admits, and purge_by_index's full-store rebuild -- into async device
        gathers instead of serial CPU work + host<->device round trips; for
        the anchor buffer specifically it keeps the every-5th-eval full-sweep
        maintenance (refresh/thin) on-device, which is what the tall
        eval_step_time blocks are made of. Measured footprint is ~1 KB/graph
        (250k graphs ~ 250 MB), so VRAM cost is a rounding error next to
        activations.
        """
        return getattr(self.args, 'buffer_device', 'cpu')

    @property
    def bwd_sampling_mode(self):
        return self.protocol.stage.bwd_sampling_mode

    def train_logic(self, it):
        return self.protocol.stage.train_mode

    def _now(self):
        """
        Wall clock for the time-windowed sensors, as a method so bench/ can drive
        them on a VIRTUAL clock. The bench runs thousands of steps in about a second,
        so real timestamps would put every sample inside every window and the
        averaging logic -- which is the part worth testing -- would never be
        exercised. One seam here beats reimplementing the windowing in the fake.
        """
        return time()

    def _sample_gpu_util(self):
        """
        One NVML utilization reading, appended with its timestamp. Cheap and
        time-gated, so the caller may invoke it every step.

        THIS IS THE JOB-SURVIVAL NUMBER: the cluster cancels a job whose GPU
        utilization averages under a threshold for a couple of hours -- prod0810's
        uma arm (4r351oqm) died that way at 5.2 h with hourly means
        75/62/54/49/48/48%. In-process it feeds select_batch_size's per-rung
        calibration readings and its S2 audit; the deleted gpu_util_floor rule --
        which grew on the windowed mean directly -- stays deleted
        (utils._RETIRED_KEYS holds the record). The batch-dependent, sign-flipping
        disagreement with the out-of-process samplers (handoff §2) was diagnosed as
        PHASE, not source, and the sampler thread is the fix; until a run has been
        compared against `system.gpu.0.gpu` again the out-of-process number remains
        the one the scheduler judges and the one to quote.

        SAMPLED ON A TIME CADENCE, NOT A STEP CADENCE, AND OFF THE TRAINING THREAD.
        It used to be sampled once per ten_step_reporting, which is fine at 2 s/step
        and useless at 200 s/step: two readings 2000 s apart cannot populate a 900 s
        window, so `_gpu_util_mean` returned None and the metric was simply absent --
        on exactly the slow MLIP arms whose utilization we most needed to watch. A
        wall-clock period fixed the RATE; it did not fix the PHASE, because the call
        still sat at one fixed position in the step body. `_start_gpu_util_thread`
        carries that argument and is where the reading is now taken from.

        TWO SOURCES, because the obvious one is not always there.
        `torch.cuda.utilization()` needs the pynvml bindings, which are NOT installed
        in this project's venv -- the first local run printed "gpu util sensor
        unavailable (ModuleNotFoundError)" and logged no occupancy at all for the
        whole run. So it falls back to nvidia-smi via gpu_guard, which is already a
        train.py dependency and demonstrably works on this box. Only after BOTH fail
        does it go inert, and then loudly: a missing sensor must never stop training,
        but a run with no occupancy trace is a run we cannot defend to the scheduler.
        """
        if getattr(self, '_gpu_util_off', False):
            return
        now = self._now()
        period = float(getattr(self.args, 'gpu_util_sample_period_s', 60) or 0)
        last = getattr(self, '_gpu_util_last_sample', None)
        if period > 0 and last is not None and now - last < period:
            return
        self._gpu_util_last_sample = now
        reading = self._read_gpu_util()
        if reading is None:
            self._gpu_util_off = True
            print("gpu util sensor unavailable (no pynvml AND no nvidia-smi) -- "
                  "no gpu/util_* metrics for this run. Nothing depends on it to train, "
                  "but on a usage-policed cluster this is the number the scheduler "
                  "cancels on and we will have no record of it.")
            return
        if not hasattr(self, '_gpu_util'):
            self._gpu_util = deque(maxlen=self._gpu_util_capacity())
        lock = getattr(self, '_gpu_util_lock', None)
        if lock is None:
            self._gpu_util.append((now, reading))
        else:
            with lock:
                self._gpu_util.append((now, reading))

    def _gpu_util_capacity(self):
        """
        How many readings to retain: the WIDEST window this run will ask for, at
        this run's sampling period, plus headroom.

        A FIXED 4096 WAS SAFE ONLY AT A SLOW PERIOD, and silently so. At 60 s it
        held 68 hours -- far past the 7200 s policy window, so eviction never
        touched anything a window wanted. At 2 s it holds 8192 s, which clears the
        same window by 14%; below ~1.8 s it holds LESS than the window, and at that
        point `_gpu_util_mean(7200)` averages whatever survived eviction and returns
        a confident number for a span it no longer has. Nothing downstream can tell
        that from a real reading -- the sizer's S2 audit would compare a grown rung
        against a window that had quietly become a shorter one.

        So the capacity follows the period rather than the period having to respect
        the capacity. 25% headroom covers a sampler running slightly behind its
        nominal cadence (the period gate enforces a minimum spacing, never a
        maximum, so a slow nvidia-smi stretches the span a reading covers).
        """
        period = max(1e-3, float(getattr(self.args, 'gpu_util_sample_period_s', 60) or 60))
        widest = max(float(getattr(self.args, 'gpu_util_window_s', 900) or 900),
                     float(getattr(self.args, 'gpu_util_policy_window_s', 7200) or 7200))
        return max(512, int(math.ceil(widest / period * 1.25)))

    def _gpu_util_samples(self):
        """
        A stable snapshot of the reading deque. EVERY reader must go through this.

        The sampler runs on its own thread (see `_start_gpu_util_thread`), so a bare
        iteration over `_gpu_util` races an append -- and once the deque is at its
        maxlen an append also POPS, which raises 'deque mutated during iteration' in
        whichever consumer happened to be reading. That would surface as an
        intermittent crash inside select_batch_size's calibration, i.e. the least
        debuggable place available.
        """
        samples = getattr(self, '_gpu_util', None)
        if not samples:
            return ()
        lock = getattr(self, '_gpu_util_lock', None)
        if lock is None:
            return tuple(samples)
        with lock:
            return tuple(samples)

    def _start_gpu_util_thread(self):
        """
        Move occupancy sampling OFF the training loop, onto a daemon thread.

        WHY. Called from the loop, the sensor fired at one fixed position in the step
        body -- always just after the step was timed, always before
        select_batch_size. A GPU step is not uniformly busy (the MLIP call saturates
        the card, the host-side buffer work does not), so reading the same intra-step
        phase every time samples a biased slice of the duty cycle, and the size of
        that slice moves with the batch. That is the batch-dependent, SIGN-FLIPPING
        error handoff §2 measured between `gpu/util_policy` and the out-of-process
        streams -- and it is why the scheduler's number and ours disagree in level
        while correlating in shape.

        The two out-of-process samplers -- wandb's `system.gpu.0.gpu` and the
        `joblogs/*_smi.csv` sidecar -- were cross-checked 2026-08-19 and AGREE. They
        do not use a better sensor than we do (the sidecar is `nvidia-smi`, which is
        also our fallback leaf); they sample on a wall clock that knows nothing about
        our loop. So the fix is the cadence, not the source.

        NOT STARTED IN bench/. The sandbox drives `_sample_gpu_util` itself on a
        virtual clock -- thousands of steps in a second -- and a real-time thread
        there would sample the synthetic device at a rate unrelated to the simulated
        one. Only `train()` starts it.
        """
        if getattr(self, '_gpu_util_thread', None) is not None:
            return
        if getattr(self, '_gpu_util_off', False):
            return
        self._announce_gpu_util_source()
        self._gpu_util_lock = threading.Lock()
        period = float(getattr(self.args, 'gpu_util_sample_period_s', 60) or 0)
        if period <= 0:
            return

        def _loop():
            while not getattr(self, '_gpu_util_off', False):
                try:
                    self._sample_gpu_util()
                except Exception as e:      # a dead sensor must never kill training
                    print(f"gpu util sampler thread error ({e!r}) -- sensor going inert")
                    self._gpu_util_off = True
                    return
                # the period gate inside _sample_gpu_util is still authoritative;
                # ticking at a fraction of it keeps the sample times from drifting
                # into a fixed offset as the read cost varies.
                sleep(period / 4.0)

        t = threading.Thread(target=_loop, name='gpu-util-sampler', daemon=True)
        self._gpu_util_thread = t
        t.start()

    def _announce_gpu_util_source(self):
        """
        Say once, into the joblog, WHICH sensor answered and WHICH card it read.

        WHY THIS IS NOT DECORATION. A compute node here holds four GPUs running
        four unrelated jobs -- NYU HPC's own example output shows one node at
        97 / 5 / 100 / 88 percent simultaneously. Reading the wrong row does not
        fail; it silently reports a stranger's job, and the number that comes back
        is a plausible occupancy that no amount of downstream statistics can
        identify as someone else's. `gpu_guard._visible_index` exists because that
        was a live bug (it read row 0 unconditionally until 2026-08-14, which is
        inside the window handoff §2's measurements were taken in -- so whether
        those numbers were ever OURS is not now decidable from the logs, and this
        line is what makes it decidable next time).

        The two sensors do not select a card the same way, which is the other half
        of why the source has to be named. `torch.cuda.utilization()` reads the
        CURRENT CUDA DEVICE, which CUDA_VISIBLE_DEVICES has already remapped, so it
        is right by construction. The nvidia-smi fallback reads a ROW of a table
        listing every card on the node, and has to do the remap itself. A run whose
        joblog does not say which of those it used cannot be reconciled against the
        `*_smi.csv` sidecar beside it.
        """
        source, detail = 'none', ''
        try:
            import torch as _t
            _t.cuda.utilization()
            source = 'pynvml/torch.cuda.utilization'
            detail = f'current cuda device {_t.cuda.current_device()}'
        except Exception:
            try:
                import gpu_guard
                if gpu_guard.gpu_memory() is not None:
                    source = 'nvidia-smi (gpu_guard)'
                    detail = (f'row {gpu_guard._visible_index()} of nvidia-smi, '
                              f'CUDA_VISIBLE_DEVICES='
                              f'{os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")!r}')
            except Exception:
                pass
        period = float(getattr(self.args, 'gpu_util_sample_period_s', 60) or 0)
        print(f'gpu util sensor: {source}' + (f' -- {detail}' if detail else '') +
              f' | every {period:g}s on its own thread | windows '
              f'{getattr(self.args, "gpu_util_window_s", 900):g}s (util_recent) / '
              f'{getattr(self.args, "gpu_util_policy_window_s", 7200):g}s (util_policy). '
              f'Reconcile against the *_smi.csv sidecar beside this log, which reads '
              f'the same instrument out of process.')

    def _read_gpu_util(self):
        """
        One raw utilization percent, or None if no sensor answers. Split out from
        the sampling cadence above purely as a SEAM: bench/ substitutes a synthetic
        GPU here and then runs the real `_sample_gpu_util` on top of it, so the
        cadence logic under test is the shipping one rather than a copy of it. The
        harness used to reimplement the cadence, which is how it kept passing while
        the real sampler could not populate its own window on slow steps.
        """
        try:
            return float(torch.cuda.utilization())
        except Exception:
            pass
        try:
            import gpu_guard
            mem = gpu_guard.gpu_memory()  # (used, free, total, util%)
            if mem is not None:
                return float(mem[3])
        except Exception:
            pass
        return None

    def _gpu_util_mean(self, window_s: float):
        """Mean utilization over the trailing `window_s` seconds, or None if the
        sensor is off or the window is not yet populated. None means 'no reading',
        never 'fine'."""
        samples = self._gpu_util_samples()
        if not samples:
            return None
        cutoff = self._now() - window_s
        recent = [(ts, u) for ts, u in samples if ts >= cutoff]
        # a couple of readings inside a 15-minute window is not a mean, it is a coin
        # flip. With time-cadence sampling this is reachable at any step time; on the
        # old step-cadence it was what made the metric vanish on slow MLIP arms.
        #
        # BOTH BOUNDS, because either alone is defeated by a sampling period. Five
        # readings span 300 s at a 60 s period and 10 s at 2 s, and 10 s of a signal
        # whose autocorrelation time is ~24 s is one look at the card -- so a count
        # alone would let a faster sampler publish a 900 s mean built from ten
        # seconds. The span bound does NOT hold the metric back to the full window:
        # a trailing mean legitimately reports what exists early in a run, and both
        # out-of-process references are compared over that same span.
        if len(recent) < 5 or recent[-1][0] - recent[0][0] < _UTIL_MIN_SPAN_S:
            return None
        return sum(u for _, u in recent) / len(recent)

    def _batch_floor(self) -> int:
        """
        The domain's lower bound: the configured `batch_size`, which is the base the
        run was designed around (and what protocol.advance re-enters each stage at).

        Under select_batch_size nothing ever walks downward -- the base rung IS the
        selection unless occupancy evidence lifts it -- so this floor is no longer
        what stops a descent; it bounds the domain. It is kept (rather than folded
        into the selection) because two cut paths can still land BELOW it, on
        purpose: an OOM cut, and max_step_seconds -- a hard wall-clock ceiling
        outranks a batch-size preference.
        """
        return max(1, min(int(self.args.batch_size), int(self.args.max_batch_size)))

    def select_batch_size(self):
        """
        Batch selection under the phase-6 replacement
        (docs/design/phase6_batch_sizer.md). Two objectives in strict priority:
        satisfy the cluster occupancy requirement, then maximize optimizer-step
        throughput subject to it.

        THE THROUGHPUT HALF IS A CONSTANT, NOT A SEARCH. With the effective
        update size held at A = fused_grad_accum_min_samples, updates/sec =
        samples_per_sec / A for any B <= A and samples/sec rises in B, so
        priority 2's answer is B = A exactly -- the configured batch_size, which
        the canonical config already sets equal to A. There is no throughput
        walk. Growth above the base exists ONLY to buy occupancy, must be
        minimal, and stops the moment the constraint is met.

        THREE STRUCTURAL RULES:
          S1  occupancy evidence may only VETO candidate sizes; the selection
              rule itself is fixed (the smallest measured rung that clears the
              target). No occupancy reading ever orders the batch on its own --
              the deleted gpu_util_floor was an actuator, and it drove four
              growths a throughput gate had refused (utils._RETIRED_KEYS holds
              the record).
          S2  a growth justified by "occupancy rises with batch" must produce
              that rise: after a full policy window at the selected rung, the
              lived occupancy is compared against the base rung's calibration
              reading, and if the growth did not deliver, the batch STANDS DOWN
              to the base rung. The max_step_seconds guard below carries the
              same rule for cuts (its unresponsiveness stand-down).
          S3  UNKNOWN never removes and never grows: no target configured, no
              sensor, or no reading -> hold the base. That is the shipping
              default (batch_util_target unset), under which this method holds
              B = batch_size and only the safety bounds ever move it.

        CALIBRATION IS FEED-FORWARD, OVER REAL TRAIN STEPS, ONCE PER STAGE.
        With a target set, the walk climbs the ladder from the base rung,
        dwelling at each rung until it has a step-time median and a few RAW
        occupancy samples taken at that rung -- never the trailing windowed
        mean, whose window straddles rungs and is what makes closed-loop
        control on this sensor unworkable. It then holds the smallest rung
        whose measured occupancy clears the target. If no rung clears, it holds
        the argmax-occupancy rung and says INFEASIBLE loudly, naming the
        binding bound: batch is not the lever then -- work per kernel launch,
        host stalls, or an energy-pinned memory ceiling are
        (docs/design/phase6_handoff.md §4.4).

        EVERY SAFETY MECHANISM IS A BOUND ON THE DOMAIN, NEVER A SELECTOR: the
        OOM ceiling (which expires), max_batch_size, the max_step_seconds
        runaway guard, and the post-cut cooldown all shrink what may be
        selected; none of them picks a size. protocol.advance clears the
        conclusion, the ceiling and the timing window at every stage
        transition, because stages have different step-cost profiles.
        """
        stage_name = getattr(getattr(self.protocol, 'stage', None), 'name', None)
        times = getattr(self, '_recent_step_times', None)
        med = float(np.median(list(times)[-20:])) if times and len(times) >= 10 else None

        # OCCUPANCY IS READ HERE AGAIN, but not the way gpu_util_floor read it. That
        # rule was an ACTUATOR -- "utilization low, grow" -- and on the route it was
        # written for the premise was measured false; the retirement record
        # (`utils._RETIRED_KEYS['gpu_util_floor']`) holds the numbers once. The
        # calibration below differs in every load-bearing respect: it MEASURES
        # occupancy per rung from raw samples taken at that rung (not a trailing
        # window straddling rungs), it can only conclude "this rung clears / does not
        # clear the target" (S1: veto plus a fixed selection rule, never an ordering),
        # it terminates on a finite ladder, and a growth it keeps must later survive
        # the S2 audit or stand down. Where occupancy genuinely does not rise with
        # batch, the walk finds nothing, says INFEASIBLE, and returns to the best
        # measured rung -- which is the behaviour the old rule lacked.

        # RUNAWAY GUARD. An absolute wall-clock ceiling on one train step, checked
        # before the growth walk because a step already over the ceiling must never be
        # grown. Set it far above the operating point -- it exists for the 181-262 s
        # pathology, not for tuning.
        max_step_s = float(getattr(self.args, 'max_step_seconds', 0) or 0)
        if max_step_s > 0 and med is not None and med > max_step_s:
            if self.step_ind < getattr(self, 'batch_size_cooldown_until', -1):
                return
            # ...unless cutting has already been shown not to help. The guard's whole
            # model is "step time scales with batch"; when the overrun is FIXED cost
            # (an MLIP hiccup, a z_cal transition at ~12x, a slow host) that model is
            # wrong and the proportional cut below ratchets forever -- 1000 -> 538 ->
            # 290 -> ... -> 1, training at batch 1 without ever raising an error, one
            # torch.compile recompile per rung. So MEASURE the previous cut: if the
            # batch fell materially and the median step time did not, stop cutting.
            if getattr(self, '_runaway_unresponsive_stage', None) == stage_name:
                return
            last = getattr(self, '_runaway_last_cut', None)
            if last is not None:
                prev_b, prev_med = last
                if self.batch_size <= prev_b / 1.4 and med >= 0.9 * prev_med:
                    self._runaway_unresponsive_stage = stage_name
                    print(f"batch: step time {med:.1f}s still over max_step_seconds "
                          f"{max_step_s:.1f}s after cutting {prev_b} -> {self.batch_size} "
                          f"({prev_med:.1f}s -> {med:.1f}s). The overrun is NOT batch-driven, "
                          f"so cutting further only shrinks the gradient -- standing down for "
                          f"stage '{stage_name}'. Look at fixed per-step cost (z_calibration "
                          f"rollouts at a transition, MLIP call overhead, host stalls).")
                    return
            f = float(getattr(self.args, 'batch_growth_factor', 2.0))
            # PROPORTIONAL, not one rung: step cost is close enough to linear in batch
            # that the overshoot ratio estimates the target directly, and a fixed /f
            # ladder converges far too slowly in exactly the case that matters -- a
            # 181 s step needs 4 cuts at oom_cooldown_steps apart, i.e. ~40 h of
            # 181 s steps to reach a size it should have taken in one. Never cut less
            # than one rung, and keep 10% margin so the next measurement lands under
            # the ceiling rather than on it.
            shrunk = max(1, min(int(round(self.batch_size / f)),
                                int(self.batch_size * (max_step_s / med) * 0.9)))
            # ...but not into the grad-accumulation regime. Below
            # fused_grad_accum_min_samples a fused step is a MICRO-step: cutting the
            # batch buys proportionally more micro-steps for the same samples, so
            # time per OPTIMIZER UPDATE does not fall at all -- only the per-iteration
            # number this ceiling happens to measure. Cutting 1000->400 against a
            # 1000-sample target turns one 25 s update into three 10 s micro-steps:
            # ceiling satisfied, update rate slightly worse. Memory pressure is the
            # OOM path's job, not this one's.
            accum = int(getattr(self.args, 'fused_grad_accum_min_samples', 0) or 0)
            if accum > 0 and getattr(self.protocol.stage, 'train_mode', None) == 'fused':
                shrunk = max(shrunk, min(accum, self.batch_size))
            if shrunk >= self.batch_size:
                # ONCE PER STAGE. select_batch_size runs every step, so an
                # unconditional print here is ~10k copies of the same paragraph on a
                # 7-day run -- and it holds whenever batch_size <= accum_target, which
                # is mk_dev's shipped 1000/1000 pair at the base batch of any fused
                # stage. Freezing the controller is right (growing a step that is
                # already over the ceiling would make it worse); shouting is not.
                if getattr(self, '_accum_floor_warned_stage', None) != stage_name:
                    self._accum_floor_warned_stage = stage_name
                    print(f"batch: step time {med:.1f}s over max_step_seconds {max_step_s:.1f}s "
                          f"at batch {self.batch_size}, which is already the smallest size that "
                          f"still makes one optimizer update ({accum} samples). Cutting further "
                          f"cannot speed the update up -- lower fused_grad_accum_min_samples, "
                          f"raise max_step_seconds, or accept the step cost. Growth is frozen "
                          f"for stage '{stage_name}' while this holds (said once).")
            if shrunk < self.batch_size:
                print(f"batch: step time {med:.1f}s over max_step_seconds {max_step_s:.1f}s "
                      f"-- cutting {self.batch_size} -> {shrunk}")
                # remembered so the NEXT firing can ask whether that cut did anything;
                # see the unresponsiveness check above
                self._runaway_last_cut = (self.batch_size, med)
                self.batch_size = shrunk
                # the wallclock bound outranks the occupancy ladder: whatever the walk
                # had measured or concluded is void at this size, and regrowing for
                # occupancy would re-trip the guard -- hold here.
                self.batch_sizer = dict(phase='hold', reason='wallclock_cut',
                                        selected=int(shrunk), table=[])
                self.batch_size_last_grow = self.step_ind
                self.batch_size_cooldown_until = self.step_ind + int(
                    getattr(self.args, 'oom_cooldown_steps', 200) or 0)
                times.clear()
                self._recent_step_work.clear()
            return
        # THE OOM CEILING EXPIRES. It is a permanent conclusion about VRAM drawn from
        # ONE failed allocation -- and the recovery for that failure (gc +
        # empty_cache, in handle_train_epoch_error) is itself what can make the
        # conclusion stale. An OOM caused by fragmentation left over from init, where
        # the mace/uma prior re-analysis reserves supercell-shaped blocks that a T-step
        # MLP rollout can never reuse, is CLEARED by the very cut that records it.
        #
        # Latched forever, that was catastrophic rather than merely conservative.
        # prod0810's acridine/mace arms: one OOM at the BASE batch of 1000 latched a
        # ceiling of 1000, under which the previous controller ran the whole of
        # train_prior at 0.825x its configured batch, on a stage that makes no energy
        # calls at all and is judged by the scheduler on GPU occupancy. All three died.
        #
        # So the ceiling decays like any other AIMD limit: after a quiet spell with no
        # further OOM, drop it and let the ladder re-probe. Re-probing costs one step
        # and a cooldown when the ceiling was right; NOT re-probing costs the whole
        # stage when it was wrong.
        ceiling = getattr(self, 'batch_size_oom_ceiling', None)
        # default matches the shipping value in configs/mk_dev.yaml and prod0810;
        # a code default that disagrees with every config is a trap for the one
        # config that forgets the key
        retest = int(getattr(self.args, 'batch_oom_ceiling_retest_steps', 1000) or 0)
        if ceiling is not None:
            stamped = getattr(self, 'batch_size_oom_ceiling_at', None)
            if stamped is None:
                # A RESTORED CEILING STARTS ITS CLOCK HERE. A resume brings back the
                # ceiling but not necessarily the stamp, and step_ind is already large
                # -- measured against an absent (0) clock the ceiling would expire on
                # the first post-resume step, which is precisely the OOM the resumed
                # run was checkpointed to avoid re-discovering.
                self.batch_size_oom_ceiling_at = stamped = self.step_ind
            if retest > 0 and self.step_ind - int(stamped) >= retest:
                print(f"batch: OOM ceiling {ceiling} has stood {retest}+ steps without "
                      f"another OOM -- clearing it and re-probing upward from "
                      f"{self.batch_size}")
                self.batch_size_oom_ceiling = None
                self.batch_size_oom_ceiling_at = None
                self.batch_ceiling_expiries = getattr(self, 'batch_ceiling_expiries', 0) + 1
                sizer = getattr(self, 'batch_sizer', None)
                if sizer is not None and sizer.get('reason') not in ('wallclock_cut',
                                                                     'stood_down'):
                    # the ceiling may have been what bounded the conclusion -- an
                    # INFEASIBLE verdict, or a base batch held below the configured
                    # one -- so with it gone, re-derive: restore the base and re-run
                    # any ladder. The two exceptions are conclusions the ceiling did
                    # not produce: a wallclock cut (max_step_seconds outranks this)
                    # and an S2 stand-down (growth already failed its audit once;
                    # re-climbing on a timer would oscillate).
                    self.batch_sizer = None

        # ------------------------------------------- target_met is not forever
        # A SATISFIED LADDER MUST RE-MEASURE ON A TIMER, because `target_met` is a
        # verdict about the occupancy at one moment and the occupancy moves: the
        # model grows, the buffers fill, compile settles, and the stage's work per
        # step changes underneath a conclusion reached hundreds of steps ago.
        #
        # Until this existed the ONLY thing that re-armed the ladder was an OOM
        # ceiling expiring -- so a run that never took a TRAIN OOM never re-probed
        # at all. p4_mace_mle concluded target_met at step 190 from two rungs and
        # held batch 1600 unexamined to step 2620, while the card sat at 41%
        # against a sensor reading 68%.
        #
        # It used to re-probe by accident: an eval OOM cut the batch and cleared
        # batch_sizer as a side effect. Decoupling eval OOMs from the train batch
        # was right and removed that, which is what made this gap visible.
        #
        # ONLY `target_met` is re-probed. `infeasible` is the ceiling's business
        # and has its own expiry; `stood_down` failed an audit already and
        # re-climbing it on a timer is the oscillation the audit exists to stop;
        # `wallclock_cut` is outranked by max_step_seconds.
        sizer = getattr(self, 'batch_sizer', None)
        resize = int(getattr(self.args, 'batch_sizer_retest_steps', 0) or 0)
        if resize > 0 and sizer is not None and sizer.get('reason') == 'target_met':
            stamp = getattr(self, 'batch_sizer_at', None)
            if stamp is None:
                self.batch_sizer_at = stamp = self.step_ind
            if self.step_ind - int(stamp) >= resize:
                # STEP ONE RUNG DOWN BEFORE RE-WALKING. Re-measuring from the
                # CURRENT size makes the ladder a one-way ratchet: the walk starts
                # where the last one ended, the configured base is never re-measured
                # after the first walk, and -- because `grew = len(table) > 1` -- a
                # rung that clears immediately leaves a one-row table, so `audit_at`
                # is never armed and the S2 stand-down, the only slow downward path,
                # never runs. OOM and a wallclock overrun are then the sole ways down.
                #
                # One rung down forces the question either way, for one rung of
                # measurement rather than a full walk from base: if the lower rung
                # clears, the batch genuinely descends; if it does not, the walk
                # climbs back and the two-row table ARMS the audit. Floored at the
                # configured base -- this is a re-measurement, not a cut, and the
                # base-restore branch above owns everything below it.
                f_down = float(getattr(self.args, 'batch_growth_factor', 2.0)) or 2.0
                stepped = max(int(self._batch_floor()),
                              int(round(self.batch_size / f_down)))
                if stepped < self.batch_size:
                    print(f"batch: ladder has stood at {self.batch_size} for {resize}+ "
                          f"steps on a target_met verdict -- re-measuring from one rung "
                          f"down ({stepped}), so a rung that still clears leaves a "
                          f"two-row table and arms the audit")
                    self.batch_size = stepped
                    # the new rung must be judged on its OWN samples, exactly as the
                    # base-restore branch does
                    self._recent_step_times.clear()
                    self._recent_step_work.clear()
                else:
                    print(f"batch: ladder has stood at {self.batch_size} for {resize}+ "
                          f"steps on a target_met verdict -- re-measuring (already at "
                          f"the base rung)")
                self.batch_sizer = None
                self.batch_sizer_at = self.step_ind
                self.batch_sizer_retests = getattr(self, 'batch_sizer_retests', 0) + 1
        elif sizer is None:
            # a fresh ladder starts its clock when it CONCLUDES, not here; clearing
            # the stamp keeps a stale one from expiring the next verdict instantly
            self.batch_sizer_at = None

        # ----------------------------------------------------------- the ladder law
        # THE CONFIG UNIT IS A FRACTION, THE SENSOR'S IS PERCENT, and this is the
        # one place they meet. `batch_util_target: 0.6` means 60% of the card;
        # every comparison and message below is in the sensor's percent, so the
        # conversion happens once, here, rather than at each use. Written as a
        # fraction in the config because that is how a target on a [0,1] quantity
        # reads, and because a bare 0.6 meant as "60%" would otherwise be a legal
        # 0.6% target that any rung clears -- an inert constraint reporting
        # itself as served.
        target = 100.0 * float(getattr(self.args, 'batch_util_target', 0) or 0)
        hi = int(self.args.max_batch_size)
        ceiling = getattr(self, 'batch_size_oom_ceiling', None)
        ceiling_binds = ceiling is not None and int(ceiling) <= hi
        if ceiling is not None:
            # a size that OOM'd in this stage is a measurement, not noise: the domain
            # stops strictly below it. A BOUND, never a pin -- it shrinks what may be
            # selected and selects nothing itself.
            hi = min(hi, int(ceiling) - 1)

        s = getattr(self, 'batch_sizer', None)
        if s is None:
            # RESTORE THE BASE before concluding anything. An OOM or wallclock cut
            # can leave the batch BELOW the configured base, and with no growth walk
            # nothing else would ever bring it back -- the prod0810 failure (a stage
            # judged on occupancy running under-sized for its life) rebuilt by
            # omission. Restore only when the base is not itself the size that
            # OOM'd (base < ceiling, or no ceiling stands) and the cooldown is over;
            # otherwise hold the cut size and let the ceiling's expiry re-open this.
            base = self._batch_floor()
            if self.batch_size < base and (ceiling is None or base < int(ceiling)):
                if self.step_ind < self.batch_size_cooldown_until:
                    return  # the cut is settling; restore on a later call
                print(f"batch: restoring {self.batch_size} -> {base} (the configured "
                      f"base"
                      + ("" if ceiling is None
                         else f"; the OOM ceiling {ceiling} sits above it") + ")")
                self.batch_size = int(base)
                self._recent_step_times.clear()
                self._recent_step_work.clear()
            # first call since a stage transition / OOM / ceiling expiry cleared the
            # conclusion: decide whether there is anything to measure at all
            if target <= 0:
                # S3, and the shipping default: no constraint configured, so the
                # answer is the base batch, held. No walk, no probe, no print.
                self.batch_sizer = dict(phase='hold', reason='no_target',
                                        selected=int(self.batch_size), table=[])
            elif getattr(self, '_gpu_util_off', False):
                self.batch_sizer = dict(phase='hold', reason='sensor_off',
                                        selected=int(self.batch_size), table=[])
                print("batch: batch_util_target is set but the occupancy sensor is "
                      "off -- holding the base batch. UNKNOWN never grows (S3).")
            elif hi <= self.batch_size:
                self.batch_sizer = dict(phase='hold', reason='no_headroom',
                                        selected=int(self.batch_size), table=[])
            else:
                self.batch_sizer = dict(
                    phase='calibrating', reason=None, selected=int(self.batch_size),
                    table=[], rung_start_step=int(self.step_ind),
                    rung_start_time=float(self._now()), audit_at=None)
            return

        if s.get('phase') == 'hold':
            # S2 AUDIT, one shot per selection, armed only when the hold is a growth
            # above the base rung. The calibration predicted this rung's occupancy
            # from a short dwell; a full policy window of lived occupancy is the
            # falsification test. If growing did not deliver more occupancy than the
            # base rung measured, the constraint's own model is wrong here and the
            # removal of the small rungs is withdrawn.
            audit_at = s.get('audit_at')
            if audit_at is not None and self._now() >= float(audit_at):
                s['audit_at'] = None
                table = s.get('table') or []
                base = table[0] if table else None
                lived = self._gpu_util_mean(float(getattr(
                    self.args, 'gpu_util_policy_window_s', 7200) or 7200))
                if (base is not None and base.get('util') is not None
                        and lived is not None and lived <= float(base['util'])):
                    print(f"batch: occupancy audit FAILED -- a full policy window at "
                          f"{self.batch_size} reads {lived:.1f}%, not above the base "
                          f"rung {base['batch']}'s calibration {base['util']:.1f}%. "
                          f"The growth did not deliver the effect that justified it, "
                          f"so it stands down (S2): {self.batch_size} -> {base['batch']}.")
                    self.batch_size = int(base['batch'])
                    s.update(phase='hold', reason='stood_down',
                             selected=int(base['batch']))
                    self._recent_step_times.clear()
                    self._recent_step_work.clear()
            return

        # phase == 'calibrating': dwell at the current rung until it is MEASURED --
        # a step-time median from this rung's own timings plus a few raw occupancy
        # samples taken while it ran -- then act on the reading. The walk visits
        # each rung once, ascending (geometric below the cap, linear at it), so it
        # terminates by construction.
        if self.step_ind < self.batch_size_cooldown_until:
            return  # an OOM cut is settling; measure after it
        if int(self.batch_size) != int(s.get('selected', -1)):
            # something outside the walk moved the batch (an OOM cut): the rungs it
            # was climbing are now bounded away, so conclude from what is measured
            self._conclude_batch_calibration(
                target, hi, ceiling_binds, stage_name,
                note='the walk was interrupted by a cut')
            return
        interval = max(1, int(getattr(self.args, 'batch_growth_interval', 0) or 50))
        rung_steps = self.step_ind - int(s.get('rung_start_step', 0))
        rung_samples = [(ts, u) for ts, u in self._gpu_util_samples()
                        if ts >= float(s.get('rung_start_time', 0.0))]
        samples = [u for _, u in rung_samples]
        # THE RUNG MUST BE MEASURED OVER TIME, not merely often. Three readings
        # 2 s apart are one look at a card whose occupancy decorrelates over ~24 s,
        # and a rung verdict decides whether a batch size is held or refused --
        # the place where a coin flip is most expensive. Both bounds, for the
        # reason _UTIL_MIN_SPAN_S gives.
        span = (rung_samples[-1][0] - rung_samples[0][0]) if len(rung_samples) > 1 else 0.0
        thin = len(samples) < _BS_MIN_UTIL_SAMPLES or span < _UTIL_MIN_SPAN_S
        if med is None or rung_steps < interval or thin:
            if rung_steps >= _BS_RUNG_TIMEOUT_INTERVALS * interval and thin:
                # the sensor is not producing on this cadence. S3: a sensor that
                # answers nothing removes nothing, and it grows nothing either.
                self._conclude_batch_calibration(
                    target, hi, ceiling_binds, stage_name,
                    note=(f'the occupancy sensor starved a rung '
                          f'({len(samples)} readings spanning {span:.0f}s)'))
            return
        util = float(sum(samples) / len(samples))
        s['table'].append(dict(batch=int(self.batch_size), med_s=float(med),
                               util=util, n_util=len(samples)))
        if util >= target:
            # the smallest measured rung clearing the target, because the walk
            # ascends: growth was minimal and stops the moment the constraint is met
            grew = len(s['table']) > 1
            policy_s = float(getattr(self.args, 'gpu_util_policy_window_s', 7200) or 7200)
            s.update(phase='hold', reason='target_met', selected=int(self.batch_size),
                     audit_at=(self._now() + policy_s) if grew else None)
            print(f"batch: occupancy calibration -- {util:.1f}% at {self.batch_size} "
                  f"clears the {target:.0f}% target"
                  + (f" (base rung {s['table'][0]['batch']} read "
                     f"{s['table'][0]['util']:.1f}%); holding, audit in one policy "
                     f"window" if grew else "; holding the base batch"))
            return
        # CAPPED-GEOMETRIC RUNG STEP: multiply by batch_growth_factor while the
        # increment stays under batch_growth_cap, then climb linearly at the cap.
        # The cap bounds the selection's ABSOLUTE overshoot -- the held rung can
        # exceed the true crossing by at most one cap's worth of samples, and the
        # relative update-rate cost of that shrinks as B grows, exactly where the
        # pure-geometric worst case (a factor-f overshoot) hurts most. The price
        # is more rungs on a high climb, and the currency there is COMPILE
        # SHAPES, not dwell time: every distinct size is a recompile, and dynamo
        # falls back to eager past its cache limit. 0 = uncapped geometric, the
        # escape hatch if the shape budget ever becomes the binding problem.
        f = float(getattr(self.args, 'batch_growth_factor', 2.0))
        cap = int(getattr(self.args, 'batch_growth_cap', 1000) or 0)
        step = int(round(self.batch_size * (f - 1.0)))
        if cap > 0:
            step = min(step, cap)
        nxt = min(hi, max(self.batch_size + 1, self.batch_size + step))
        if nxt <= self.batch_size:
            self._conclude_batch_calibration(target, hi, ceiling_binds, stage_name)
            return
        self.batch_size = int(nxt)
        s['selected'] = int(nxt)
        s['rung_start_step'] = int(self.step_ind)
        s['rung_start_time'] = float(self._now())
        # timings from the previous rung would contaminate this rung's median
        self._recent_step_times.clear()
        self._recent_step_work.clear()

    def _conclude_batch_calibration(self, target, hi, ceiling_binds, stage_name,
                                    note=None):
        """
        End the ladder walk with no rung having cleared the occupancy target.

        The selection rule stays fixed (S1): hold the argmax-occupancy rung among
        those measured and still inside the domain, and say INFEASIBLE loudly --
        naming the binding bound, because "which bound bit" is the diagnosis. An
        OOM ceiling binding here usually means the ENERGY call's memory is pinned
        to the rollout batch (docs/design/phase6_handoff.md §4.4): the fix is
        decoupling the energy batch, not any batch this controller can pick.
        """
        s = self.batch_sizer
        eligible = [r for r in (s.get('table') or [])
                    if r.get('util') is not None and r['batch'] <= hi]
        if not eligible:
            # nothing measured inside the domain -> hold whatever is running; it is
            # the only size with evidence it runs at all (S3)
            s.update(phase='hold', reason='sensor_off' if note else 'infeasible',
                     selected=int(self.batch_size))
            print(f"batch: occupancy calibration ended with no usable rung"
                  + (f" ({note})" if note else "")
                  + f" -- holding {self.batch_size}")
            return
        best = max(eligible, key=lambda r: (r['util'], -r['batch']))
        base = eligible[0]
        if ceiling_binds:
            bound = ("an OOM ceiling -- on an MLIP route that is usually the ENERGY "
                     "call's memory, pinned to the rollout batch "
                     "(docs/design/phase6_handoff.md §4.4); the lever is decoupling "
                     "the energy batch, not growing this one")
        else:
            bound = "max_batch_size"
        print(f"batch: occupancy INFEASIBLE for stage '{stage_name}' -- no batch in "
              f"[{base['batch']}..{eligible[-1]['batch']}] reached the {target:.0f}% "
              f"target (best {best['util']:.1f}% at {best['batch']}). Batch is not "
              f"the lever here; the binding bound is {bound}. Holding {best['batch']}"
              + (f" ({note})" if note else "") + ".")
        grew = int(best['batch']) != int(base['batch'])
        policy_s = float(getattr(self.args, 'gpu_util_policy_window_s', 7200) or 7200)
        if int(best['batch']) != int(self.batch_size):
            self.batch_size = int(best['batch'])
            self._recent_step_times.clear()
            self._recent_step_work.clear()
        s.update(phase='hold', reason='infeasible', selected=int(self.batch_size),
                 audit_at=(self._now() + policy_s) if grew else None)

    def step_lr_schedule(self):
        # the LRController owns the LRs unconditionally (v7): warmup envelope x
        # a peak the alpha* servo owns on any group whose config key was written
        # `auto`. There is no separate legacy scheduler path to fall back to.
        return self.lr_controller.step()

    def _lambda_metrics(self):
        """energy/lambda_mix: the lambda the energy function is USING, read back
        off it rather than off the controller's stored target
        (protocol/coeff_lambda_mix), and written on every run that carries a
        prior flow -- including one that holds lambda fixed, where no stage names
        it in anneal_coeffs and the controller logs nothing. Empty without a
        flow, where there is no mixture and lambda_mix does nothing."""
        ef = self.energy_function
        if getattr(ef, 'prior_flow', None) is None:
            return {}
        return {'energy/lambda_mix': float(ef.lambda_mix)}

    def ten_step_reporting(self):
        metrics = {}
        metrics.update(self.metric_tracker.snapshot(changed_only=True))

        for opt_type in ['fwd', 'bwd', 'replay', 'fused', 'flow']:
            if opt_type in self.optimizers:
                metrics.update({f'lr_{opt_type}': self.optimizers[opt_type].param_groups[0]['lr']})
        if 'fused' in self.optimizers:
            # the Z head's REAL LR under fused mode: the fused optimizer's trailing
            # flow group. The standalone-optimizer 'lr_flow' above is unused (and
            # anneals) on fused steps, so it reads misleadingly low there
            metrics['lr_fused_flow'] = self.optimizers['fused'].param_groups[-1]['lr']
        # THE rate: the policy group of the one optimizer this stage steps (train_mode 'bwd' -> optimizers['bwd'],
        # 'fused' -> optimizers['fused']). The Z head's group is unscheduled, so its rate is the config's.
        _stepped = self.optimizers.get(getattr(getattr(self.protocol, 'stage', None), 'train_mode', None))
        if _stepped is not None:
            metrics['opt/lr'] = _stepped.param_groups[0]['lr']

        metrics['phase'] = self.phase
        # live batch size at step-time resolution: paired with train_step_time
        # this makes every run a samples/sec-vs-batch knee scan for free
        metrics['Batch Size'] = self.batch_size
        # Ray-calibration readings. Empty dict unless a stage declares
        # `lr_sensor: {kind: ray}` -- that declaration IS the switch; the old
        # `ray_calibration.enabled` flag is retired precisely because a second
        # flag could disagree with it.
        #
        # Read `raycal/alpha_star` against `raycal/status`, and `raycal/refused`
        # + `raycal/refused_reason` before either: a refusal means nothing was
        # measured, so a stale alpha_star must not be read as this period's
        # answer. Per-branch disagreement is under `raycal/branch/`. The
        # per-alpha bracket the reading is built from is NOT logged -- see
        # RayCalibration.report for what that costs.
        #
        # (This comment used to direct the reader to `probe/alpha_median`,
        # `probe/alpha_iqr` and `probe/fit_*_rate`. Those were `step_probe.py`'s
        # parabola-fit outputs; that module and its keys are gone, and `probe/`
        # is now the churn/allocator window below.)
        metrics.update(self.ray_cal.report())
        # Holes in the telemetry must be visible IN the telemetry -- a run that
        # lost publishes and one that did not are otherwise identical from it.
        if getattr(self, '_log_failures_total', 0):
            metrics['run/log_failures'] = float(self._log_failures_total)
        # The larder publishes nothing (owner decision, 2026-08-23). It is a
        # buffer like any other; its occupancy was reported only because
        # `eligible_min` separated "the ray never fired" from "the larder never
        # filled", and `raycal/deferred` with reason 'larder_filling' answers
        # that from the sensor's side, where a reader is already looking.
        metrics.update(getattr(self, '_replay_is_stats', {}) or {})
        # The aligned per-condition draw (stage.condition_draw): the last step's
        # decision, plus the steps it skipped for want of an eligible condition
        # since the last report (drained on read). ABSENT on a stage without it.
        # no_grad_steps: those of the skipped steps that were left with no
        # gradient at all and so took no optimizer step (train_step).
        metrics.update(getattr(self, '_sg_draw_stats', {}) or {})   # rollout_group_draw 'level' only
        if getattr(self.protocol.stage, 'condition_draw', None):
            metrics.update(getattr(self, '_cond_draw_stats', {}) or {})
            metrics['cond_draw/skipped_steps'] = float(getattr(self, '_cond_draw_skips', 0))
            self._cond_draw_skips = 0
            metrics['cond_draw/no_grad_steps'] = float(getattr(self, '_gradless_fused_steps', 0))
            self._gradless_fused_steps = 0
        # Extra rollouts bought by the policy-drift trigger since the last
        # report -- a window rate, drained on read, and ABSENT while the
        # trigger is off (which is how it ships). Raw rather than tracked: an
        # EMA of a count is not a count.
        # one series per trigger REASON, not one total: 'the cadence was cut
        # short' and 'why' are different questions, and a single counter answers
        # neither ("was that Z going stale, or the buffer draining?")
        counts = getattr(self, '_rollout_trigger_counts', None)
        if counts:
            for key, n in counts.items():
                metrics[f'rollout/trigger_{key}'] = float(n)
            metrics['rollout/trigger_fires'] = float(sum(counts.values()))
            self._rollout_trigger_counts = {}
        # EFFECTIVE CADENCE, from a COUNT over the reporting window -- not from
        # rollout/steps_since below, which is 'age since the last event' sampled
        # on a fixed grid and so reads about HALF the interval (3.0 against a true
        # 7 on rr07_rr_n7_v2) and aliases outright when the grid and the cadence
        # share factors (N=50 on a 10-step grid samples 0,10,20,30,40 and reads
        # 20). That estimator gets worse exactly where the cadence is emergent,
        # which is the case this controller creates.
        n_roll = getattr(self, '_rollout_count', 0)
        last_report = getattr(self, '_rollout_report_step', None)
        if last_report is not None and self.step_ind > last_report:
            metrics['rollout/n'] = float(n_roll)     # raw count this window
            # the z-pin share of those calls, so the extra energy this knob buys
            # is read rather than inferred from the configured cadences
            metrics['rollout/n_z_pin'] = float(getattr(self, '_z_pin_count', 0))
            # ABSENT on a stage without the key, like the trigger counts above.
            # warmup = rollouts replay_warmup_rows ADDED (a cadence step inside
            # the warm-up is not one); n_sidecar = rollouts whose forward loss
            # entered the fused loss as the Z sidecar.
            _st = self.protocol.stage
            if int(getattr(_st, 'replay_warmup_rows', 0) or 0) > 0:
                metrics['rollout/warmup'] = float(getattr(self, '_warmup_count', 0))
            if getattr(_st, 'fwd_z_sidecar', False):
                metrics['rollout/n_sidecar'] = float(getattr(self, '_sidecar_count', 0))
        self._rollout_report_step = self.step_ind
        self._rollout_count = 0
        self._z_pin_count = 0
        self._warmup_count = 0
        self._sidecar_count = 0
        # CUMULATIVE SINCE STAGE ENTRY, not per window. A per-window figure
        # cannot measure an interval longer than the window: at N=20 against a
        # 10-step report cadence, every window holds 0 or 1 rollouts, and
        # `span / n_roll` skips the zero-windows and reads `span` -- i.e. the
        # window length, 10, for any N > 10. Measured that way on rr_hc_n20 and
        # it read a flat 10.0 against a true cadence of 20.
        #
        # The two keys are RECIPROCALS of one number, kept because each is the
        # natural unit for a different question: `rate` is energy calls per
        # training step (the cost), `every_eff` is steps per rollout (the
        # cadence). Under a trigger the cadence is emergent, so both are OUTPUTS
        # -- `fwd_rollout_every` is only the backstop.
        total = getattr(self, '_rollout_total', 0)
        since = self.step_ind - getattr(self, '_rollout_total_from', 0)
        if total > 0 and since > 0:
            metrics['rollout/rate'] = total / since
            metrics['rollout/every_eff'] = since / total
        last = getattr(self, '_last_rollout_step', None)
        if last is not None:
            # kept as a freshness reading -- 'how stale is log Z RIGHT NOW' -- not
            # as a cadence estimate; see above for why it cannot serve as one
            metrics['rollout/steps_since'] = float(self.step_ind - last)
        # Memorisation sensor. replay/resid_vs_intake is the servo's input:
        # 1.0 = delay line, 1/e = 0.368 = the lambda*tau = 1 boundary, below
        # that the buffer is being fitted at its own trajectories.
        if getattr(self, 'replay_buffer', None) is not None and len(self.replay_buffer) > 0:
            metrics.update(self.replay_buffer.absorption_stats())
        if hasattr(self, 'last_grad_norm_pre_clip'):
            metrics['grad_norm_pre_clip'] = self.last_grad_norm_pre_clip
        # Adaptive clip bar, per branch. gradclip/*_fire_rate is the one that
        # says WHICH ALGORITHM is running: near 1-p is a guard, 0 is a guard that
        # has gone absent, 1 is normalized gradient descent wearing a clip's name.
        # grad_norm_pre_clip above cannot answer that -- it is a single scalar
        # holding whichever branch stepped last.
        metrics.update(self.grad_guard.report())
        # per-submodel grad norms (see _submodel_grad_norms) + how many steps
        # since the last report had a non-finite gradient and were skipped
        metrics.update(self._last_grad_norms)
        metrics['gradnorm/nonfinite_steps'] = self._grad_nonfinite
        self._grad_nonfinite = 0
        # path-gradient / reward-gradient hook stats (gflownet_losses
        # get_gfn_forward_loss). Written by backward hooks on the LAST reporting
        # forward step, consume-on-read so a stale reading never repeats; absent
        # entirely (no keys) unless the forward branch has a live path or reward
        # gradient, which is what makes their presence a config check too.
        for _slot in ('_path_grad_stats', '_reward_grad_stats', '_replay_force_stats',
                      '_force_stats'):
            _st = getattr(self.gfn_model, _slot, None)
            if _st:
                metrics.update({k: float(v) for k, v in _st.items()})
                setattr(self.gfn_model, _slot, None)
        # interspersed z-calibration telemetry, drained each report
        # (z_cal/steps is a count SINCE the last report, not a rate)
        if getattr(self, '_z_cal_report', None):
            # SAME DENOMINATOR AS energy/frac_of_step, so the two read against
            # each other directly. z-calibration is permitted max_steps_per_step
            # rollouts per TRAIN step and every one is a full T-step policy
            # rollout, so it can outweigh the MLIP call several times over while
            # energy/frac_of_step -- correctly -- reports the MLIP as a small
            # share. On p4_mace_mle's phase 2 that read 0.045 against a 7.4 s
            # step and there was nothing to compare it to.
            zsec = float(self._z_cal_report.get('z_cal/seconds', 0.0) or 0.0)
            if self._throughput['seconds'] > 0:
                self._z_cal_report['z_cal/frac_of_step'] = (
                        zsec / self._throughput['seconds'])
            zn = float(self._z_cal_report.get('z_cal/steps', 0) or 0)
            if zn > 0:
                self._z_cal_report['z_cal/seconds_per_rollout'] = zsec / zn
            metrics.update(self._z_cal_report)
            self._z_cal_report = {}
        # true throughput over the window: total samples / total seconds. Step
        # time alone can't answer 'did that change make it faster' while
        # batch_size is a moving denominator (982-3000 on dev, 1650-7410 on
        # cluster runs), which is exactly the regime the grow/OOM cycle creates
        if self._throughput['seconds'] > 0:
            metrics['samples_per_sec'] = (
                    self._throughput['samples'] / self._throughput['seconds'])
            # OPTIMIZER-STEP throughput, which is a DIFFERENT objective from
            # samples/sec and has a different argmax. Below
            # fused_grad_accum_min_samples a fused step is a micro-step, so N
            # batches accumulate into one update and updates/sec =
            # samples_per_sec / accum_target; at or above it every step is one
            # update. The identity "maximising samples/sec maximises opt-steps/sec"
            # is asserted in several places and holds only in the second regime --
            # so on any arm running below the crossover (every MLIP arm at batch
            # 50-500) samples/sec is NOT the quantity to maximise, and without
            # this line nothing logs the one that is.
            _accum = int(getattr(self.args, 'fused_grad_accum_min_samples', 0) or 0)
            _target = max(_accum, int(self.batch_size)) if _accum else int(self.batch_size)
            if _target > 0:
                metrics['updates_per_sec'] = metrics['samples_per_sec'] / _target
                metrics['batch/accum_target'] = _target
        # THE STATISTIC THE BATCH CONTROLLER ACTUALLY ACTS ON, which until now was
        # computed and thrown away (select_batch_size medians the last 20 step
        # times and decides on that). Every other cost metric here is a mean over
        # the 10-step report window, so a ladder built from them describes a curve
        # no in-process controller can be shown to reproduce -- and nothing
        # anywhere measures whether 20 samples is enough or what that median's own
        # dispersion is. Logging it makes every measured operating point a
        # measurement of the controller's own estimator.
        _times = getattr(self, '_recent_step_times', None)
        if _times and len(_times) >= 10:
            _med = float(np.median(list(_times)[-20:]))
            metrics['batch/med_step_s'] = _med
            if _med > 0:
                metrics['batch/sps_rung'] = float(self.batch_size) / _med
        # THE STEP TIME AS LOGGED. drain_elapsed_times() below turns the timed
        # 'train_step' pair into train_step_time = the duration of ONE step, the
        # reporting step. Under rare rollouts a step is one of two costs -- a
        # rollout step carrying the energy call, or a replay/backward step without
        # it -- and with rollouts every 5 on a 10-step report grid, which one lands
        # on the report is fixed by the step count the leg started at: p20_acr_n5
        # read 3.2 s on its first leg and 8.8 s on a restart from a step archive at
        # identical throughput (2026-09-23). So the key is OVERWRITTEN after the
        # drain with the mean over the sizer's 64-step window (both kinds in their
        # true proportion) and the two costs are logged beside it.
        _step_time_window = {}
        _rolled = getattr(self, '_recent_step_rolled', None)
        if _times and _rolled and len(_rolled) == len(_times) and len(_times) >= 10:
            _t = np.asarray(list(_times), dtype=float)
            _r = np.asarray(list(_rolled), dtype=bool)
            _step_time_window['train_step_time'] = float(_t.mean())
            if _r.any():
                _step_time_window['train_step_time_rollout'] = float(np.median(_t[_r]))
            if (~_r).any():
                _step_time_window['train_step_time_replay'] = float(np.median(_t[~_r]))
        # WHERE THE STEP'S SECONDS GO. energy/frac_of_step is the load-bearing one:
        # paired with GPU utilization it separates 'the MLIP call is expensive' from
        # 'the MLIP call is idle waiting on the host'. Denominator is the same window
        # the throughput numbers use, so the fraction is directly comparable to them.
        # Empty dict on stages that never evaluate the energy (bwd/dataset MLE), so
        # nothing misleading gets logged there.
        energy_timing = self.energy_function.drain_energy_timing()
        if energy_timing:
            # energy/seconds is EVERY call in the window -- training steps, eval
            # sampling, anchor screening, prior churn. Only the in-step share can be
            # divided by the step window; using the raw total gave 1.48 on the first
            # real run. Both are logged: in_step for "is the MLIP the thing to
            # optimise", total for "how much MLIP is this run doing at all".
            in_step = self._throughput.get('energy_seconds', 0.0)
            energy_timing['energy/seconds_in_step'] = in_step
            if self._throughput['seconds'] > 0:
                energy_timing['energy/frac_of_step'] = in_step / self._throughput['seconds']
                energy_timing['energy/frac_outside_step'] = max(
                    0.0, energy_timing['energy/seconds'] - in_step) / self._throughput['seconds']
        metrics.update(energy_timing)
        metrics.update(self._lambda_metrics())
        # GPU occupancy. Two consumers now: these metrics, and select_batch_size --
        # which reads RAW per-rung samples during calibration and the policy-window
        # mean once for its S2 audit, never these windows as a control input. The
        # in-process/out-of-process disagreement handoff §2 measured came from
        # sampling at a fixed intra-step phase; the sampler now runs on its own
        # thread, and whether that closes the gap is an open MEASUREMENT -- until it
        # is made, the number the scheduler judges is still the OUT-OF-PROCESS one
        # (wandb `system.gpu.0.gpu` / the nvidia-smi sidecar).
        # Sampling happens on the sampler thread; this only reads.
        util_recent = self._gpu_util_mean(
            float(getattr(self.args, 'gpu_util_window_s', 900) or 900))
        if util_recent is not None:
            metrics['gpu/util_recent'] = util_recent
        policy_s = float(getattr(self.args, 'gpu_util_policy_window_s', 7200) or 7200)
        policy = self._gpu_util_mean(policy_s)
        if policy is not None:
            metrics['gpu/util_policy'] = policy
        self._throughput = {'samples': 0, 'seconds': 0.0, 'energy_seconds': 0.0}
        # VRAM, on the same cadence as occupancy. Read vram/cached_mb against
        # 'Batch Size': a batch that falls while cached_mb stays high is the caching
        # allocator holding ground the run cannot use, which is the difference between
        # "this job needs a smaller batch" and "this job needs its memory back".
        metrics.update(self.vram_metrics())
        # BATCH CONTROLLER STATE AS SERIES. Everything this controller concludes it
        # otherwise says only in prints, and prints do not survive the runs that most
        # need a postmortem: wandb uploads no console log at all for a run left in
        # state 'crashed' (a hard kill / node loss, where the exit handler never runs),
        # so a scancelled job loses its whole account of itself. History streams
        # continuously and survives that. Counters are CUMULATIVE rather than per-step
        # flags so an event landing between two ten-step reports still shows up as a
        # step change instead of being missed entirely.
        #
        # Read `batch/oom_events` against 'Batch Size' to place every cut, and
        # `batch/oom_ceiling` against `vram/cached_mb` to tell a real memory limit from
        # a stale one -- a ceiling standing while cached_mb stays high is the caching
        # allocator holding ground the run cannot use, not a batch that genuinely does
        # not fit. 0 = no ceiling currently standing (the state is None).
        metrics['batch/oom_events'] = float(getattr(self, 'batch_oom_events', 0))
        metrics['batch/ceiling_expiries'] = float(getattr(self, 'batch_ceiling_expiries', 0))
        # how many times a satisfied ladder was made to look again. 0 across a
        # long run with batch_sizer_retest_steps set means the verdict was never
        # target_met -- a different conclusion is holding the batch.
        metrics['batch/sizer_retests'] = float(getattr(self, 'batch_sizer_retests', 0))
        metrics['batch/oom_ceiling'] = float(getattr(self, 'batch_size_oom_ceiling', None) or 0)
        metrics['batch/oom_min'] = float(getattr(self, 'batch_size_oom_min', None) or 0)
        # the sizer's conclusion as series, encoded by _BS_PHASE_CODES /
        # _BS_REASON_CODES (train.py module constants). reason 3 = INFEASIBLE is the
        # one to alarm on: it means no batch reaches the occupancy target and the
        # binding bound is named in the console print.
        _sizer = getattr(self, 'batch_sizer', None) or {}
        metrics['batch/sizer_phase'] = float(_BS_PHASE_CODES.get(_sizer.get('phase'), 0))
        metrics['batch/sizer_reason'] = float(_BS_REASON_CODES.get(_sizer.get('reason'), 0))
        # rungs measured this stage: the compile-shape budget's own account. A long
        # climb under the capped-linear tail is what would threaten dynamo's
        # recompile cache, and it should announce itself here rather than as a
        # silent fallback to eager.
        metrics['batch/sizer_rungs'] = float(len(_sizer.get('table') or ()))
        metrics['Fwd Frac'] = self.fwd_frac
        metrics['Bwd Frac'] = self.bwd_frac
        metrics['Replay Frac'] = self.replay_frac
        # boost state, per-rule live (annealed) thresholds/elevations, exit streaks
        metrics.update(self.protocol.report())
        metrics.update(drain_elapsed_times(self.times))
        metrics.update(_step_time_window)   # the window statistics replace the single-step sample (see above)
        # PERSISTENT (cross-visit) views of the same quantities the rolling
        # fwd|bwd|replay channels carry per batch. Namespaced 'tracker/' on
        # purpose: only the rolling channels reach metric_tracker, so only THEY
        # are resolvable by protocol rules/exit terms ('dir/name'). Anything
        # published here is a dashboard reading, never a control variable --
        # which also matters because these reductions fail OPEN (0.0) whenever
        # no condition has enough evidence yet.
        cwq = self.args.conditional_worst_quantile
        metrics['tracker/tb_err_rms'] = self.condition_log_z.rms_tb_err()  # quality of fit, nats
        metrics['tracker/tb_err_worst'] = self.condition_log_z.worst_tb_err(quantile=cwq)
        metrics['tracker/z_grad_rms'] = self.condition_log_z.rms_z_grad()  # dL/dZ ruler, level-only
        metrics['tracker/z_grad_worst'] = self.condition_log_z.worst_z_grad(quantile=cwq)
        metrics['tracker/z_bias_rms'] = self.condition_log_z.rms_z_bias()  # unclipped level (diagnostic)
        # UNCLIPPED tail + dispersion. z_grad_worst above reads the CLIPPED
        # stream, so it saturates at clip_beta and goes blind exactly where the
        # damage is: a condition mis-levelled by 30 nats reads the same as one
        # off by 10, while the policy's only way to comply with a too-high Z is
        # to spread mass off-support (P_F is normalized), which inflates
        # variance, worsens samples, and grows the residual that caused it.
        # 'z_bias narrow and light-tailed' is the health condition -- rms gives
        # the width, worst gives the tail, var gives the dispersion. Note var is
        # unpenalized: it named a z_var loss term until 2026-08-31 and no such
        # term exists (see ConditionLogZTracker.var_z_bias).
        metrics['tracker/z_bias_worst'] = self.condition_log_z.worst_z_bias(quantile=cwq)
        metrics['tracker/z_bias_var'] = self.condition_log_z.var_z_bias()
        metrics['tracker/logw_std_rms'] = self.condition_log_z.rms_logw_std()  # spread; +inf until warmed
        # z_match level-matching gap: worst-condition |bwd_level - fwd_level|
        # over the two single-mode streams (+inf until enough conditions are
        # characterized, so the gates/delta_worst exit term can never pass on
        # ignorance -- protocol's _resolve drops non-finite values). 'worst' is
        # the conditional_worst_quantile upper-tail quantile across conditions,
        # the same worst-case-tolerance knob tb_err_worst uses -- so a handful of
        # stale/outlier conditions can't hold the gate hostage the way the strict
        # max did on a large condition library (cw02).
        delta = self.condition_log_z.delta_stats(quantile=cwq)
        metrics['zmatch/delta_worst'] = delta['worst']
        metrics['zmatch/delta_mean'] = delta['mean']
        metrics['zmatch/delta_n_trusted'] = delta['n']
        self.protocol.publish_gate('delta_worst', delta['worst'])
        self.protocol.publish_gate('delta_mean', delta['mean'])
        # the two sides of the gap on the gate's own fast clock -- the
        # bwd/fwd jensen_z panels are longer-horizon metric_tracker EMAs and
        # lag the true levels by nats during a fast z_match walkdown
        levels = self.condition_log_z.pooled_levels()
        metrics['zmatch/fwd_level'] = levels['fwd']
        metrics['zmatch/bwd_level'] = levels['bwd']

        # always logged, including on arms with no scale-managed LR: a flat
        # scale is itself the reading, and lr_bracket/phase says which leg of
        # the schedule it is on.
        metrics.update(self.lr_controller.report())

        if hasattr(self, 'condition_log_z'):
            if self.condition_log_z.library_size == 2:
                for cid, val in enumerate(self.condition_log_z.ema_logw.tolist()):
                    metrics[f'condition_log_z_ema_logw/{cid}'] = val
                for cid, val in enumerate(self.condition_log_z.ema_log_z_emp.tolist()):
                    metrics[f'condition_log_z_ema_log_z_emp/{cid}'] = val
                for cid, val in enumerate(self.condition_log_z.fwd_level_ema.tolist()):
                    metrics[f'condition_fwd_level/{cid}'] = val
                for cid, val in enumerate(self.condition_log_z.bwd_level_ema.tolist()):
                    metrics[f'condition_bwd_level/{cid}'] = val

        # The `probe/` family -- a 10-step window-max of step time and the four
        # buffer-churn costs, plus the CUDA allocator's alloc/free deltas -- was
        # retired 2026-08-23 (owner decision). Seven keys whose only consumer was
        # the dashboard: they existed to triage a step-time spike by correlation
        # (spike + churn cohort = avalanche, spike + alloc burst = allocator
        # expansion, spike with neither = look elsewhere). Nothing actuated on
        # them, and `_recent_step_times` -- which the batch sizer DOES act on --
        # is unaffected and still fed at the same site.

        return metrics

    def set_loss_coeffs(self):
        """Live loss coefficients are a pure function of (base config defaults,
        current stage): the protocol overlays the stage's non-default overrides
        on the base fwd/bwd/replay_loss_coeffs blocks. No schedules, no
        mutation across steps -- the namespaces are rebuilt each call, so a
        stage transition takes effect the moment this runs."""
        for mode in ('fwd', 'bwd', 'replay'):
            setattr(self.args, f'{mode}_loss_coeffs', dict2namespace(self.protocol.coeffs(mode)))

        # THE STORED-FORCE / RESAMPLED-TAIL REPLAY TERMS: refused here rather than
        # at the first replay step, which on a rare-rollout stage is hundreds of
        # steps in. stored_force_k needs the forward branch to RECORD forces at
        # admission (terminal_force_legs), and the two tails are mutually exclusive.
        _rc = self.args.replay_loss_coeffs
        _fc = self.args.fwd_loss_coeffs
        _sk = int(getattr(_rc, 'stored_force_k', 0) or 0)
        _rk = int(getattr(_rc, 'resample_last_k', 0) or 0)
        if _sk > 0 and _rk > 0:
            raise ValueError("replay_loss_coeffs.stored_force_k and resample_last_k are mutually "
                             "exclusive (two different last-step tails)")
        if hasattr(_fc, 'terminal_force'):
            raise ValueError("fwd_loss_coeffs.terminal_force is retired (2026-09-15): forces are scored "
                             "at replay ADMISSION for the admitted rows whenever replay_loss_coeffs"
                             ".stored_force_k > 0, on every admission path. Delete the key.")
        if _sk > 0 and bool(getattr(self.energy_function, 'temperature_conditioning', False)):
            raise ValueError("replay_loss_coeffs.stored_force_k > 0 with temperature_conditioning: the "
                             "stored force legs are taken at the row's ADMISSION temperature and "
                             "replay re-draws it. The physical leg's temperature dependence is not a "
                             "single scale (the jacobian and reduction terms are pre-multiplied by "
                             "T), so a per-draw rescale would be wrong. Store the legs at a "
                             "reference T and rebuild them per draw before enabling this.")

        # ARMS THE LIVE-BRANCH STASH, and nothing else should.
        # get_gfn_forward_loss/get_gfn_backward_loss park their live log-weights
        # on the model (`gfn._live_fwd` / `_live_bwd` / `_live_replay`) so the
        # cross-branch pooled VarGrad term can see two branches in one scope
        # (fwd_loss_coeffs.pooled_source picks fwd or replay). Those tensors carry
        # grad_fn, and the model is an nn.Module, so they sit in __dict__ beside
        # _parameters and _buffers -- where anything that walks the module finds
        # them. Any deepcopy of the model then dies with "Only Tensors created
        # explicitly by the user (graph leaves) support the deepcopy protocol".
        #
        # The stash is only ever CONSUMED when pooled_vg > 0 (fused_train_step),
        # so off that path it is pure liability. Gated here, once, rather than at
        # the two stash sites: the backward site would have to read a FORWARD
        # coefficient, and open-coding that relationship is the bug that shipped
        # twice already (see _runs_grouped_vargrad).
        from config_invariants import CROSS_BRANCH_VARGRAD_COEFF
        _fwd = getattr(self.args, 'fwd_loss_coeffs', None)
        self.gfn_model._stash_live_branches = float(
            getattr(_fwd, CROSS_BRANCH_VARGRAD_COEFF, 0) or 0) > 0

        # THE REPLAY-SEAT KEYS ON THE RESOLVED CONFIG (pooled_source,
        # fwd_z_sidecar, replay_warmup_rows), for EVERY stage of the live
        # protocol, so a bad later stage fails at step 0 rather than at its
        # transition. Stage parsing refuses what a stage declares; what rides on
        # the base coefficient blocks and the global keys is refused here,
        # because config_invariants only REPORTS at load.
        # The aligned per-condition draw (stage.condition_draw) and the rollout
        # condition draw (condition_log_z.rollout_condition_draw) are refused the
        # same way, on the same resolved config.
        from config_invariants import (replay_seat_problems, condition_draw_problems, physical_kernel_problems,
                                       rollout_condition_draw_problems, _member)

        def _glob(dotted):
            node = self.args
            for part in dotted.split('.'):
                node = _member(node, part)
            return node
        problems = rollout_condition_draw_problems(_glob)
        if problems:
            raise ValueError(' '.join(problems))
        if (getattr(getattr(self.args, 'condition_log_z', None), 'rollout_group_draw', 'uniform')
                or 'uniform') == 'level':
            Modeller._check_level_group_draw(self)
        for _st in self.protocol.stages:
            _coeff = (lambda mode, key, _st=_st: _st.loss_coeffs.get(mode, {}).get(
                key, self.protocol.base_coeffs(mode).get(key)))
            problems = (replay_seat_problems(_st, _coeff, _glob)
                        + condition_draw_problems(_st, _coeff, _glob)
                        + physical_kernel_problems(_st, _coeff, _glob))
            if problems:
                raise ValueError(f"stage '{_st.name}': " + ' '.join(problems))

        # SubTB coefficient matrix: a pure function of (subtb_lambda, T), both
        # static for the run, so build each distinct one once and hand out the
        # same tensor. Only materialised if some branch actually runs subtb.
        if any(getattr(self.args, f'{m}_loss_coeffs').subtb > 0 for m in ('fwd', 'bwd', 'replay')):
            cache = getattr(self, '_subtb_coeff_cache', None)
            if cache is None:
                cache = self._subtb_coeff_cache = {}
            for mode in ('fwd', 'bwd', 'replay'):
                coeffs = getattr(self.args, f'{mode}_loss_coeffs')
                key = (coeffs.subtb_lambda, trajectory_T(self.args))
                if key not in cache:
                    cache[key] = cal_subtb_coef_matrix(*key).to(self.gfn_model.device)
                coeffs.coeff_matrix = cache[key]

        self._warn_if_z_untrained()

    def _warn_if_z_untrained(self):
        """Warn when the live coefficients leave the flow (Z) head with no
        trainer at all. The silent combination is tb_z_source: 'persistent' with
        no sidecar: get_tb_loss substitutes a DETACHED per-condition target
        wherever the tracker is warmed, so those rows give the flow model no TB
        gradient, and emp_z_persistent is the term that is supposed to take over
        (see gflownet_losses.get_tb_loss). Config-level mistake rather than a
        code path, so this reports rather than raises."""
        trainers = []
        for mode in ('fwd', 'bwd', 'replay'):
            c = getattr(self.args, f'{mode}_loss_coeffs', None)
            if c is None or getattr(c, 'freeze_z', 0) > 0.5:
                continue
            tb_trains_z = (getattr(c, 'tb', 0) > 0
                           and self.tb_z_source(mode) != 'persistent')
            if tb_trains_z or any(getattr(c, k, 0) > 0 for k in
                                  ('emp_z', 'emp_z_persistent', 'z_level', 'db', 'subtb')):
                trainers.append(mode)
        stage_name = self.protocol.stage.name
        if not trainers:
            if getattr(self, '_z_untrained_warned_stage', None) != stage_name:
                self._z_untrained_warned_stage = stage_name
                print(f"WARNING [stage '{stage_name}']: no mode trains the flow "
                      f"(Z) head -- every branch is freeze_z, or its TB reads a detached "
                      f"persistent target with no emp_z/emp_z_persistent/z_level sidecar. "
                      f"log_Z will not move for this stage.")
        else:
            self._z_untrained_warned_stage = None

    def set_energy_coeffs(self):
        """Live energy-function coefficients (e.g. bounding_coeff,
        reduction_coeff): mirrors set_loss_coeffs, but unlike loss_coeffs
        these CAN mutate step-to-step within a stage. The base energy_config
        value is the SOFT one -- self.energy_function is constructed with
        it, so it's already in effect from run start; a stage's
        balance.anneal_coeffs only ramps its named coefficients UP toward
        their own `target` once that stage's balance rules run clean
        (protocol.py StageProtocol.energy_coeffs)."""
        for name, value in self.protocol.energy_coeffs().items():
            if hasattr(self.energy_function, name):
                setattr(self.energy_function, name, value)

    def get_conditioning_dim(self):
        conditions_dim = 0
        if self.args.temperature_conditioning:
            conditions_dim += 1
        if self.args.sg_conditioning:
            conditions_dim += 237
        if self.args.zp_conditioning:
            conditions_dim += 1
        if getattr(self.args, 'vector_conditioning', False):
            conditions_dim += self.args.vector_conditioning_dim
        if getattr(self.args, 'embedding_conditioning', False):
            # pre-embedded molecule conditions: the FLATTENED encoder latent baked onto
            # each molecules_path entry (3 * bottleneck). conditions_type stays 'vector',
            # so this rides the same scalarMLP conditioner as `c` does
            conditions_dim += self.args.embedding_conditioning_dim
        return conditions_dim

    def init_energy_function(self):
        self.energy_function = MolecularCrystal(**energy_function_kwargs(self.args, self.device))
        # ONE ATTACHMENT POINT, and nothing else in the trainer changes. The
        # region timer lives on the energy function because log_reward is the
        # single funnel every energy evaluation goes through, so instrumenting
        # it needs no edit to train_step -- the hottest code here, and the one
        # place a profiling feature has no business touching. Disabled by
        # default: `from_config` reads args.profiling, and an absent block is
        # off, so an unprofiled run allocates nothing per call.
        import profiling
        prof = profiling.from_config(self.args, cuda=str(self.device).startswith('cuda'))
        if prof.enabled:
            self.energy_function._region_profiler = prof
            print(f'profiling: region timer ON (cuda={prof.cuda}) -- '
                  f'energy/seconds_gpu will accompany energy/seconds')
        # Built unconditionally so the hot-loop call never needs a None check;
        # disabled is the default and its `step()` returns on the first line.
        self._trace_window = profiling.trace_from_config(
            self.args, cuda=str(self.device).startswith('cuda'),
            tag=str(getattr(self.args, 'run_name', 'run')))

    def tb_z_source(self, group: str) -> str:
        """
        Per-branch Z source, read from {group}_loss_coeffs.tb_z_source.

        It lives with the loss coefficients, not in condition_log_z, because it
        is a property of what a branch's loss DOES -- get_tb_loss substitutes a
        detached per-condition target under 'persistent' -- and because that is
        the one place a protocol stage can override per branch. The conditional
        route needs 'persistent' where the unconditional route needs 'learned',
        and as a global it was a hand-edit every mode switch silently required.

        Falls back to 'learned', which is the unconditional behaviour. Any value
        outside TB_Z_SOURCES raises: get_gfn_*_loss tests for 'persistent' and
        'batch_root' only, so an unknown string would train as 'learned' silently.
        """
        c = getattr(self.args, f'{group}_loss_coeffs', None)
        if c is None:
            return 'learned'
        source = getattr(c, 'tb_z_source', 'learned')
        if source not in TB_Z_SOURCES:
            raise ValueError(f"{group}_loss_coeffs.tb_z_source={source!r}; must be one of {TB_Z_SOURCES}")
        return source

    def mode_repeats(self, mode: str) -> int:
        """
        Per-mode K-tiling factor, read from {mode}_loss_coeffs.repeats so it
        can be phase-scheduled like any other coefficient (e.g. bwd repeats
        > 1 only during the MLE/TBC warm-start stage, where K same-terminal
        rollouts define the exact-MLE and consistency objectives, and 1
        everywhere else so no mode pays the K-times batch tiling for losses
        that don't need it). Falls back to the legacy global top-level
        `repeats` (exactly the old behavior) for configs that predate the
        per-mode key, then to 1. Schedules interpolate as floats, so round
        and floor at 1 here.
        """
        coeffs = getattr(self.args, f'{mode}_loss_coeffs', None)
        r = getattr(coeffs, 'repeats', None) if coeffs is not None else None
        if r is None:
            r = getattr(self.args, 'repeats', 1)
        return max(1, int(round(float(r))))

    def init_condition_log_z(self):
        """
        Persistent per-condition empirical log Z tracker (buffer.py's
        ConditionLogZTracker) -- decoupled from prior/replay/anchor buffers
        entirely, keyed by the immutable condition_id computed in
        energy_function.condition_samples(). init_gfn() (called before this,
        in train()) may already have reloaded one from a checkpoint via
        checkpointer.load_full() -- don't clobber it with a fresh table sized
        off this run's (possibly different) mol_dataset. condition_log_z
        config section is optional -- missing fields (or the whole section)
        fall back to ConditionLogZTracker's own defaults.
        """
        cfg = getattr(self.args, 'condition_log_z', None)
        untrusted_z = getattr(cfg, 'untrusted_z', 'head') if cfg is not None else 'head'
        global_half_life_updates = (getattr(cfg, 'global_half_life_updates', DEFAULT_GLOBAL_HALF_LIFE_UPDATES)
                                    if cfg is not None else DEFAULT_GLOBAL_HALF_LIFE_UPDATES)
        if untrusted_z == 'global' and getattr(self.energy_function, 'energy_reference', None) is None:
            raise ValueError(
                "condition_log_z.untrusted_z 'global' needs energy_config.energy_reference: without a "
                "per-condition reference the conditions' log Z differ by their depth, and one "
                "all-condition level is no stand-in for any of them")
        # which rows write ema_logw (buffer.Z_FEED_MODES); read on a resume too, the config owns behaviour
        z_feed = getattr(cfg, 'z_feed', 'mixed') if cfg is not None else 'mixed'
        eval_half_life = (getattr(cfg, 'eval_half_life_visits', DEFAULT_EVAL_HALF_LIFE_VISITS)
                          if cfg is not None else DEFAULT_EVAL_HALF_LIFE_VISITS)
        if z_feed not in Z_FEED_MODES:
            raise ValueError(f"condition_log_z.z_feed must be one of {Z_FEED_MODES}, got {z_feed!r}")
        if (isinstance(eval_half_life, bool) or not isinstance(eval_half_life, (int, float))
                or not math.isfinite(eval_half_life) or eval_half_life <= 0):
            raise ValueError(f"condition_log_z.eval_half_life_visits must be a finite number > 0, "
                             f"got {eval_half_life!r}")
        self.z_feed, self.eval_half_life_visits = z_feed, float(eval_half_life)
        if hasattr(self, 'condition_log_z'):
            # restored by load_full, whose from_state_dict rebuilds the tracker
            # with the guard OFF -- so a full resume must re-arm it here too
            self._arm_phys_energy_guard()
            # the config owns behaviour: the fallback choice is re-read, not restored
            if untrusted_z not in UNTRUSTED_Z_MODES:
                raise ValueError(f"condition_log_z.untrusted_z must be one of {UNTRUSTED_Z_MODES}, "
                                 f"got {untrusted_z!r}")
            self.condition_log_z.untrusted_z = untrusted_z
            self.condition_log_z.global_half_life_updates = float(global_half_life_updates)
            self._set_tracker_trainable()
            return
        min_visits = getattr(cfg, 'min_visits', 20) if cfg is not None else 20
        # ONE definition of the default, in buffer.py -- a second literal here is
        # how a fresh run and a resumed run come to disagree about the decay.
        half_life_visits = (getattr(cfg, 'half_life_visits', DEFAULT_HALF_LIFE_VISITS)
                            if cfg is not None else DEFAULT_HALF_LIFE_VISITS)
        trim_frac = getattr(cfg, 'trim_frac', 0.1) if cfg is not None else 0.1
        max_batch_weight = getattr(cfg, 'max_batch_weight', 200.0) if cfg is not None else 200.0
        discovery_half_life_steps = getattr(cfg, 'discovery_half_life_steps', 200.0) if cfg is not None else 200.0
        self.condition_log_z = ConditionLogZTracker(
            library_size=self.energy_function.condition_library_size,
            min_visits=min_visits,
            half_life_visits=half_life_visits,
            trim_frac=trim_frac,
            max_batch_weight=max_batch_weight,
            discovery_half_life_steps=discovery_half_life_steps,
            # FIXED reference beta for the tracker's z_grad ruler: the BASE fwd
            # coefficient, never a stage override, so the ruler reads the same in
            # every stage (see ConditionLogZTracker.clip_beta)
            clip_beta=getattr(self.args.fwd_loss_coeffs, 'beta', 10.0),
            untrusted_z=untrusted_z,
            global_half_life_updates=global_half_life_updates,
        )
        self._arm_phys_energy_guard()
        self._set_tracker_trainable()

    def _offpolicy_feeds_log_z(self) -> bool:
        """Whether this step's backward and replay rows write the tracker's ema_logw: the stage flag update_log_z
        under condition_log_z.z_feed 'mixed', never under 'forward'. Their level streams are fed either way."""
        return bool(self.protocol.flag('update_log_z')) and getattr(self, 'z_feed', 'mixed') == 'mixed'

    def _eval_feed_log_z(self, condition_id, log_weight) -> bool:
        """Under condition_log_z.z_feed 'forward', in a stage with no forward branch (train_mode 'bwd') that sets
        update_log_z, the eval's forward draws write ema_logw: one update() call, at half-life
        condition_log_z.eval_half_life_visits calls. Non-finite rows are left out. Returns whether it wrote."""
        if (getattr(self, 'z_feed', 'mixed') != 'forward' or not self.protocol.flag('update_log_z')
                or self.protocol.stage.train_mode != 'bwd'):
            return False
        ok = torch.isfinite(log_weight)
        if not bool(ok.any()):
            return False
        self.condition_log_z.update(condition_id[ok], log_weight[ok], step=self.step_ind,
                                    half_life_visits=self.eval_half_life_visits)
        return True

    def _set_tracker_trainable(self):
        """Hand condition_log_z the conditions this run trains on
        (ConditionLogZTracker.set_trainable): every space-group/Z' member of each
        mol_id on BOTH mol_dataset's and prior_dataset's batches (the intersection;
        one batch's mol_ids when only it carries them), since training draws redraw
        SG/Z' per batch. fwd rollouts draw conditions from mol_dataset and bwd from
        the prior, and delta_stats counts a condition only once both level streams
        are fed, so a molecule in one source alone is left out of the denominator,
        as are test_mol_dataset's molecules. MolecularCrystal route only (not the
        conformer route). Left unset, i.e. the whole-library quorum, when neither
        batch carries mol_id, the intersection is empty, or the tracker's
        library_size differs from the energy function's condition_library_size."""
        ef = self.energy_function
        tracker = getattr(self, 'condition_log_z', None)
        if tracker is None or not isinstance(ef, MolecularCrystal):
            return
        lib = int(ef.condition_library_size)
        if int(tracker.library_size) != lib:
            print(f"condition_log_z: table holds {int(tracker.library_size)} conditions, the energy "
                  f"function {lib}; trainable mask left unset (whole-library quorum)", flush=True)
            return
        mol_ids = [torch.as_tensor(m).detach().cpu().long().flatten()
                   for m in (getattr(getattr(getattr(self, 'mol_dataset', None), 'batch', None), 'mol_id', None),
                             getattr(Modeller._prior_molecule_batch(self), 'mol_id', None))
                   if m is not None]
        if not mol_ids:
            return
        mols = torch.unique(mol_ids[0])
        for m in mol_ids[1:]:
            mols = mols[torch.isin(mols, m)]
        if mols.numel() == 0:
            print("condition_log_z: mol_dataset and prior_dataset share no molecule; trainable mask "
                  "left unset (whole-library quorum)", flush=True)
            return
        n_combos = ef.n_sg * ef.n_zp
        block = (mols[:, None] * n_combos + torch.arange(n_combos, dtype=torch.long)[None, :]).flatten()
        tracker.set_trainable(block)
        print(f"condition_log_z: {block.numel()} of {lib} conditions trainable "
              f"(delta_stats quorum denominator)", flush=True)

    def _arm_restored_tracker(self):
        """The guard on a full resume, run straight after load_full and so BEFORE
        any tracker write. train() calls grow_prior_buffer ahead of
        init_condition_log_z, and that pass's update_best_energy(energy_phys=...)
        clears phys_is_alias -- a legacy alias restored with finite minima would
        then pass the refusal below with its minima kept. A checkpoint without a
        tracker has nothing to judge; init_condition_log_z builds and arms one."""
        if hasattr(self, 'condition_log_z'):
            self._arm_phys_energy_guard()

    def _arm_phys_energy_guard(self):
        """Tell condition_log_z whether this run's physical leg is a distinct
        quantity, and refuse a tracker whose physical minimum nothing vouches for.
        Run after EVERY construction or restore of the tracker: init_gfn right after
        load_full (_arm_restored_tracker), init_condition_log_z (fresh, weights-only,
        and full resume, where it is a no-op repeat) and the rewind path.

        THE TRACKER CANNOT SEE LAMBDA. Without this, `phys_is_alias` would mean "no
        caller passed energy_phys" while claiming to mean "this run was
        lambda-free" -- and those diverge for exactly the runs the flag exists to
        protect, since a mixing run with an unwired caller would stamp
        `alias=True` into its checkpoint over MIXED energies.

        REFUSED: a run with a prior_flow whose tracker holds finite minima under
        phys_is_alias=True. Every update on such a run passes energy_phys (see
        _anchor_energy), which clears the alias at its first call, so those minima
        were written without one -- by a lambda-free run, or by a mixing run before
        the anchor currency was wired, when they are MIXED. The tracker cannot tell
        which, and best_energy_phys gates the irreversible anchor trim.
        """
        tracker = self.condition_log_z
        has_flow = getattr(self.energy_function, 'prior_flow', None) is not None
        if (has_flow and tracker.phys_is_alias
                and bool(torch.isfinite(tracker.best_energy_phys).any())):
            n = int(torch.isfinite(tracker.best_energy_phys).sum())
            raise ValueError(
                f"condition_log_z carries {n} finite per-condition minima under "
                f"phys_is_alias=True into a run whose energy function carries a "
                f"prior_flow. Nothing passed the physical leg when they were written, "
                f"so best_energy_phys may be the lambda-MIXED minimum, and it gates the "
                f"irreversible anchor trim. Start this run from a weights-only load, "
                f"which builds a fresh tracker.")
        tracker.requires_phys_energy = has_flow

    def bootstrap_log_z(self, max_steps: int = 1000, lr_ramp_steps: int = 200,
                        holdout_frac: float = 0.1, min_conditions_for_holdout: int = 50,
                        lr: Optional[float] = None, target_rms: float = 0.5,
                        max_attempts: int = 10, lr_restart_factor: float = 0.3,
                        coverage_quantile: float = 0.99, coverage_tol: float = 2.0,
                        n_eval_batches: Optional[int] = None, seed: int = 0,
                        train_conditioner: bool = False):
        """
        Supervised fit of the flow head's Z(c) onto condition_log_z's ema_logw:

            min_theta  sum_c  trust_c * MSE(Z(c; theta), ema_logw(c))

        No rollouts and no reward calls -- draws conditions like fwd_train_step
        but only needs get_condition_embedding() + flow_model(), so it converges
        in seconds. Trains flow_model through a FRESH local Adam, not
        self.optimizers['flow'], so it starts from clean moments.

        Runs once at the warm-start stage's exit, to put the flow head somewhere
        reasonable before rollout-driven training resumes.

        trust_c = eff_c / (eff_c + min_visits), from the tracker's time-decayed,
        ESS-capped effective_count. Normalised to mean 1 over the trustworthy
        set, so target_rms and the coverage gate keep an unweighted calibration.

        ⚠ Regresses onto ema_logw, NEVER ema_log_z_emp: this runs in exactly the
        cold-start regime where ema_log_z_emp can reach billions of nats.
        ema_logw is rank-trimmed and evidence-capped.

        Structure -- one simple run, wrapped in a restart loop gated on a
        per-condition test rather than a batch mean:

          run         LR decays linearly lr -> lr/100 over lr_ramp_steps, flat
                      after. Early stop at target_rms (0.5 nats). best_state
                      snapshots the trough and is restored at the end; a
                      non-finite loss breaks straight to that restore.
          holdout     with >= min_conditions_for_holdout (50) trustworthy
                      conditions, holdout_frac (0.1) are drawn but never
                      backpropped and the early stop watches THEIR error.
          acceptance  coverage_quantile (0.99) of per-condition abs error must
                      be within coverage_tol (2.0 nats). This is the real gate.
          restart     on failure, re-seed and re-init at lr * lr_restart_factor
                      ** attempt, up to max_attempts (10). Best-by-coverage
                      attempt is kept either way.

        train_conditioner also fits conditions_embedding_model. ⚠ Only valid
        when the preceding stage ran scramble_conditions -- the trunk was then
        trained to ignore the embedding, so reshaping it cannot move the policy.
        After a stage that DID train the conditioner, use plain 'bootstrap_z'.
        """
        if not hasattr(self, 'condition_log_z'):
            return

        conditioner = self.gfn_model.conditions_embedding_model if train_conditioner else None
        cond_entry_state = deepcopy(conditioner.state_dict()) if conditioner is not None else None

        def _snapshot():
            state = {'flow': deepcopy(self.gfn_model.flow_model.state_dict())}
            if conditioner is not None:
                state['cond'] = deepcopy(conditioner.state_dict())
            return state

        def _restore(state):
            self.gfn_model.flow_model.load_state_dict(state['flow'])
            if conditioner is not None and 'cond' in state:
                conditioner.load_state_dict(state['cond'])

        lr = 0.05 if lr is None else lr
        tracker = self.condition_log_z
        valid_mask = (tracker.count >= tracker.min_visits) & (~torch.isnan(tracker.ema_logw))
        valid_ids = torch.nonzero(valid_mask, as_tuple=True)[0]
        target_mse = target_rms ** 2

        # evidence-confidence weights (see docstring). Fallback to uniform when the
        # tracker's evidence is entirely stale (all-decayed effective_count) rather
        # than silently zeroing the fit's gradient.
        eff = tracker.effective_count.float().clamp(min=0.0)
        trust = eff / (eff + float(tracker.min_visits))
        mean_trust = trust[valid_mask].mean() if valid_ids.numel() > 0 else torch.tensor(0.0)
        if mean_trust.item() > 1e-6:
            trust_norm = trust / mean_trust
        else:
            trust = torch.ones_like(trust)
            trust_norm = torch.ones_like(trust)

        # holdout split drawn ONCE, up front, so every attempt trains and is judged
        # on the same partition -- keeps best-by-coverage an apples-to-apples choice
        # across attempts rather than each getting a different lucky/unlucky split
        is_val = None
        if valid_ids.numel() >= min_conditions_for_holdout:
            n_val = max(1, int(round(valid_ids.numel() * holdout_frac)))
            perm = valid_ids[torch.randperm(valid_ids.numel())]
            val_ids = perm[:n_val]
            is_val = torch.zeros(tracker.library_size, dtype=torch.bool)
            is_val[val_ids] = True

        # cover the trustworthy set a few times over on average; discrete-condition
        # draws hit each id stochastically, so a handful of passes keeps the tail of
        # the coverage quantile honest without a full deterministic enumeration
        if n_eval_batches is None:
            n_eval_batches = max(20, math.ceil(3 * max(valid_ids.numel(), 1) / int(self.batch_size)))

        def _draw_batch():
            mol_batch = next(self.mol_dataset.loader(int(self.batch_size), mode='graphs'))
            mol_batch = mol_batch.to(self.device)
            mol_batch.orient_molecule(mode='std')
            # FOUR values, like every other `condition_samples` call site in this file.
            # This one unpacked SIX, so it raised on ANY route that reached it -- the
            # crystal one included, whose production configs call
            # `bootstrap_z:train_conditioner` on the equilibration stage's on_enter.
            # The six-value form was the old crystal-shaped signature;
            # `MolecularCrystal.condition_samples` dropped `sg_ind` and `z_prime` from
            # its return precisely so a non-crystal energy could implement it without
            # padding, and this caller was not moved with it. The action stayed listed in
            # ACTIONS and documented as THE way to anchor log Z at a stage boundary the
            # whole time, which is worse than being absent: a config that asks for it
            # reads as protected and dies inside the transition.
            mol_batch, _, condition, condition_id = \
                self.energy_function.condition_samples(mol_batch)
            return mol_batch, condition.to(self.device), condition_id

        def _reinit_flow():
            for m in self.gfn_model.flow_model.modules():
                if hasattr(m, 'reset_parameters'):
                    m.reset_parameters()

        def _run_attempt(attempt_lr):
            """One simple fit; returns (best_state, best_monitored_mse, steps)."""
            fit_params = list(self.gfn_model.flow_model.parameters())
            if conditioner is not None:
                fit_params += list(conditioner.parameters())
            optimizer = torch.optim.Adam(fit_params, lr=attempt_lr)
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1.0, end_factor=0.01, total_iters=lr_ramp_steps)
            best_loss, best_state, steps_run = float('inf'), None, 0
            for steps_run in range(1, max_steps + 1):
                mol_batch, condition, condition_id = _draw_batch()
                target, mask = tracker.lookup(condition_id)
                target, mask = target.to(self.device), mask.to(self.device)
                if mask.sum() == 0:
                    continue
                w_rows = trust_norm[condition_id.detach().cpu().flatten().long()].to(self.device)

                if is_val is not None:
                    batch_is_val = is_val[condition_id.cpu()].to(self.device)
                    train_mask = mask & ~batch_is_val
                    val_mask = mask & batch_is_val
                else:
                    train_mask = mask
                    val_mask = torch.zeros_like(mask)

                if conditioner is None:
                    # no_grad on the embedding: only flow_model trains here, so backprop
                    # through the (frozen-for-this-purpose) conditioner is wasted compute
                    with torch.no_grad():
                        condition_embedding = self.gfn_model.get_condition_embedding(condition, mol_batch)
                else:  # train_conditioner: the embedding IS part of the fit
                    condition_embedding = self.gfn_model.get_condition_embedding(condition, mol_batch)
                z_pred = self.gfn_model.flow_model(condition_embedding).flatten()

                monitored_loss = None
                if train_mask.sum() > 0:
                    train_loss = (w_rows[train_mask]
                                  * (z_pred[train_mask] - target[train_mask]).pow(2)).mean()
                    optimizer.zero_grad(set_to_none=True)
                    train_loss.backward()
                    optimizer.step()
                    scheduler.step()  # linear decay, fixed schedule
                    if is_val is None:  # no holdout -- fall back to training loss
                        monitored_loss = train_loss.item()

                if val_mask.sum() > 0:
                    with torch.no_grad():
                        # same weighting as the train objective, so early stop /
                        # best_state selection optimize the quantity being trained
                        monitored_loss = (w_rows[val_mask]
                                          * (z_pred[val_mask] - target[val_mask]).pow(2)).mean().item()

                if monitored_loss is None:
                    continue

                # explosion tripwire: only a non-finite loss (not a mere increase)
                # bails, straight to the best_state restore
                if not math.isfinite(monitored_loss):
                    break
                if monitored_loss < best_loss:
                    best_loss = monitored_loss
                    best_state = _snapshot()
                if monitored_loss <= target_mse:
                    break

            if best_state is not None:
                _restore(best_state)
            return best_state, best_loss, steps_run

        @torch.no_grad()
        def _coverage_eval():
            """
            Per-condition acceptance test on the current flow weights: sweep the
            deployment draw, accumulate mean abs error per trustworthy condition_id
            seen, return (quantile error, #conditions covered). Runs in eval mode
            so the number is deterministic (no dropout) -- this is a quality gate,
            not a training signal.
            """
            was_training = self.gfn_model.flow_model.training
            self.gfn_model.flow_model.eval()
            cond_was_training = conditioner is not None and conditioner.training
            if cond_was_training:  # the conditioner is part of the fit -- gate it deterministically too
                conditioner.eval()
            lib = tracker.library_size
            err_sum = torch.zeros(lib)
            err_cnt = torch.zeros(lib)
            for _ in range(n_eval_batches):
                mol_batch, condition, condition_id = _draw_batch()
                target, mask = tracker.lookup(condition_id)
                target = target.to(self.device)
                mask = mask.to(self.device)
                if mask.sum() == 0:
                    continue
                condition_embedding = self.gfn_model.get_condition_embedding(condition, mol_batch)
                z_pred = self.gfn_model.flow_model(condition_embedding).flatten()
                abs_err = (z_pred - target).abs().cpu()
                cid = condition_id.cpu().flatten().long()
                keep = mask.cpu()
                err_sum.index_add_(0, cid[keep], abs_err[keep])
                err_cnt.index_add_(0, cid[keep], torch.ones(int(keep.sum())))
            if was_training:
                self.gfn_model.flow_model.train()
            if cond_was_training:
                conditioner.train()
            seen = err_cnt > 0
            if seen.sum() == 0:
                return float('inf'), 0
            per_id = err_sum[seen] / err_cnt[seen]
            # trust-weighted quantile, consistent with the weighted fit: a condition
            # the regression was told to down-weight must not fail the acceptance
            # gate for missing that same target. Weight-scale invariant, so the
            # unnormalized trust is used; plain quantile fallback if every seen
            # condition carries ~zero trust (nothing meaningful to weight by).
            w_id = trust[seen]
            if w_id.sum() > 1e-6:
                order = torch.argsort(per_id)
                cum = torch.cumsum(w_id[order], dim=0)
                q_idx = int(torch.searchsorted(cum, coverage_quantile * cum[-1]).clamp(max=order.numel() - 1))
                q = per_id[order[q_idx]].item()
            else:
                q = torch.quantile(per_id, coverage_quantile).item()
            return q, int(seen.sum())

        # snapshot global RNG state: the per-attempt seeding below makes restarts
        # reproducible, but must not leak into the outer run's stochastic stream --
        # restore whatever the main training loop was about to draw next
        torch_rng_state = torch.get_rng_state()
        numpy_rng_state = np.random.get_state()

        if train_conditioner:
            print("Z(c) bootstrap: conditioner unfrozen (direct 1->3 route under unconditional prior)")

        best_cov, best_overall_state, best_meta = float('inf'), None, None
        for attempt in range(max_attempts):
            torch.manual_seed(seed + attempt)
            np.random.seed(seed + attempt)
            _reinit_flow()  # genuine fresh start, not the same basin re-drawn
            if conditioner is not None:  # conditioner analog: back to its at-entry weights
                conditioner.load_state_dict(cond_entry_state)
            attempt_lr = lr * (lr_restart_factor ** attempt)

            best_state, best_loss, steps_run = _run_attempt(attempt_lr)
            cov_q, n_cov = _coverage_eval()

            print(f"Z(c) bootstrap attempt {attempt + 1}/{max_attempts}: "
                  f"{steps_run} steps, lr {attempt_lr:.3g}, best monitored MSE {best_loss:.4g}, "
                  f"P{coverage_quantile * 100:.0f} abs err {cov_q:.3g} over {n_cov} conditions "
                  f"(accept <= {coverage_tol:.3g})")

            if cov_q < best_cov:
                best_cov, best_overall_state = cov_q, best_state
                best_meta = (attempt + 1, steps_run, n_cov)
            if cov_q <= coverage_tol:
                break

        torch.set_rng_state(torch_rng_state)
        np.random.set_state(numpy_rng_state)

        # keep the best-by-coverage attempt regardless of whether any run passed --
        # a marginal fit is still better to hand the next stage than a fresh random head
        if best_overall_state is not None:
            _restore(best_overall_state)

        passed = best_cov <= coverage_tol
        holdout_msg = f", {int(is_val.sum())} held out" if is_val is not None \
            else f", no holdout ({valid_ids.numel()} conditions)"
        attempt_msg = f" on attempt {best_meta[0]}" if best_meta is not None else ""
        print(f"Z(c) bootstrap: {'ACCEPTED' if passed else 'FAILED'}{attempt_msg} -- "
              f"P{coverage_quantile * 100:.0f} abs err {best_cov:.3g} nats "
              f"(accept <= {coverage_tol:.3g}){holdout_msg}")
        if not passed:
            print("  WARNING: Z(c) bootstrap did not reach the coverage bar; the next stage "
                  "training may be unreliable. Consider more attempts or a lower lr.")

    def weighted_condition_sampling(self, temperature: float = 1.0,
                                    clip_quantile: Optional[float] = None) -> Optional[np.ndarray]:
        """
        Per-row sampling distribution over self.mol_dataset, weighting each
        molecule toward its tracked per-condition QUALITY OF FIT instead of
        sampling uniformly, so badly-fit conditions get drawn more often.
        Mirrors CrystalBuffer._loss_weights (same softmax-over-temperature
        shape, same moderate-fill treatment for not-yet-visited entries), just
        sourced from condition_log_z instead of ema_loss.

        This is the FORWARD half of the sampling-weight pair: forward draws
        pick CONDITIONS, so they weight on a per-condition statistic (each
        condition is judged by how well it is fit); backward draws pick stored
        terminal STATES, so they weight on each row's own ema_loss (each state
        is its own keeper). The signals are deliberately different because the
        unit of choice is different.

        A molecule's tracked statistics are spread over its whole SG/Z' BLOCK
        (condition_id is mixed-radix: mol_id * n_sg*n_zp + sg_local*n_zp +
        zp_local), and training draws sample SG/Z' per batch -- so the block is
        averaged over its VISITED members here. Reading only local index 0, as
        this used to, addressed a condition that need never have been visited
        on a multi-SG/Z' run, leaving the weighting to fall back to the
        unvisited-fill for every molecule. Single-SG/Z' problems (all toys)
        have a one-member block, so their behavior is unchanged.

        Returns None (falls back to uniform sampling) if condition_log_z
        isn't initialized yet, mol_dataset's resident batch has no mol_id
        (predates init_identifiers()), or nothing has been visited yet.
        """
        tracker = getattr(self, 'condition_log_z', None)
        mol_id = getattr(self.mol_dataset.batch, 'mol_id', None)
        if tracker is None or mol_id is None:
            return None

        n_combos = self.energy_function.n_sg * self.energy_function.n_zp
        block = (mol_id.detach().cpu().long().flatten()[:, None] * n_combos
                 + torch.arange(n_combos, dtype=torch.long)[None, :])
        # signal = z_bias_ema^2 + Var(log w), the per-condition mean SQUARED TB
        # residual (level + spread) -- left unrooted because a sampling weight
        # only needs a monotone priority.
        err, mask = tracker.lookup_fit_error(block.flatten())
        err = err.reshape(block.shape)
        mask = mask.reshape(block.shape)
        # per-molecule mean over VISITED block members; molecules with no visited
        # member anywhere in their block fall through to the unvisited-fill below
        n_seen = mask.sum(dim=1)
        err = torch.where(mask, err, torch.zeros_like(err)).sum(dim=1) / n_seen.clamp(min=1)
        mask = n_seen > 0

        if not mask.any():
            return None

        # unvisited conditions take the visited MEAN, never zero: a zero priority
        # is self-reinforcing (never sampled -> never warms -> never sampled)
        fill = err[mask].mean()
        err = torch.where(mask, err, fill)

        # Robust, SCALE-FREE priority. The absolute range is problem- and
        # time-dependent (hundreds-to-thousands of nats here, and it shrinks as
        # training converges + differs per energy function), so a raw softmax
        # over err/temperature would need the temperature retuned constantly,
        # and a single blowup condition -- z_bias_ema can be sent enormous by one
        # degenerate off-policy log_pf (see ConditionLogZTracker.lookup) -- would
        # take all the mass. Instead: take a high quantile as the scale (also
        # excludes blowups from setting it), clip to it, and NORMALIZE by it ->
        # priority in [0, 1]. temperature then acts on [0, 1], so ~0.3-1.0 is
        # sensible on ANY problem and never needs rescaling. If that scale is ~0
        # (no meaningful tail -- everything converged), there's nothing to steer
        # toward, so fall back to uniform. clip_quantile=None keeps the legacy
        # raw-err behavior (temperature then in nats, scale-dependent).
        if clip_quantile is not None:
            cap = torch.quantile(err, clip_quantile)
            if cap <= 1e-6:
                return None
            err = err.clamp(min=0.0, max=cap) / cap

        logits = err / max(temperature, 1e-8)
        logits = logits - logits.max()
        p = torch.softmax(logits, dim=0).double().numpy()
        p = np.clip(p, 1e-8, None)
        p /= p.sum()
        return p

    # ------------------------------------------------------------------
    # The forward rollout's condition draw (condition_log_z.rollout_condition_draw)
    # ------------------------------------------------------------------

    def _rollout_condition_mode(self) -> str:
        """condition_log_z.rollout_condition_draw: 'iid' (absent = today's draw),
        'cycle' or 'under_drawn'."""
        cfg = getattr(self.args, 'condition_log_z', None)
        mode = getattr(cfg, 'rollout_condition_draw', 'iid') or 'iid'
        if mode not in ROLLOUT_CONDITION_DRAWS:
            raise ValueError(f"condition_log_z.rollout_condition_draw={mode!r}; must be "
                             f"one of {ROLLOUT_CONDITION_DRAWS}")
        return mode

    def _rollout_draw_is_weighted(self) -> bool:
        """This stage's forward rollouts draw conditions by weighted_condition_sampling's fit-error measure: the stage
        flag and condition_log_z.weighted_condition_sampling are both on."""
        return bool(self.protocol.flag('weighted_condition_sampling')
                    and getattr(getattr(self.args, 'condition_log_z', None), 'weighted_condition_sampling', False))

    def _rollout_mol_batch(self, repeats):
        """The forward rollout's mol_dataset rows: self.batch_size rows (one
        condition each on a single-SG/Z' route), each tiled `repeats` times.
        Every fwd_train_step draws here -- cadenced, warm-up, trigger, z-pin and
        z_calibration rollouts alike.

          iid          today's draw: uniform without replacement (while the batch
                       fits the dataset), or the weighted_condition_sampling
                       measure on a stage declaring that flag
          cycle        uniform WITHOUT replacement ACROSS rollouts: a shuffled pass
                       over every mol_dataset row, consumed batch_size rows per
                       rollout and reshuffled when spent (_cycle_rows)
          under_drawn  p(row) ~ (1 + n)^-power, n = the trainable replay rows its
                       conditions hold now (_under_drawn_probs)
        """
        cfg = getattr(self.args, 'condition_log_z', None)
        # weighted condition sampling is a stage flag (weighted_condition_sampling):
        # it belongs to stages where forward trains the POLICY, so steering at
        # badly-fit conditions reduces their Var(log w) -- it fixes the root
        # cause. In a Z-only forward stage (policy frozen), high fit-error is
        # exactly where per-trajectory TB gives Z the WORST gradient, and
        # forward can't lower that variance anyway -- weighting there aims the
        # weak lever at its worst conditions while starving the clean-gradient
        # bulk. Declare the flag per-stage to A/B it.
        weighted = self._rollout_draw_is_weighted()
        mode = self._rollout_condition_mode()
        if mode != 'iid':
            if weighted:
                raise ValueError(
                    f"condition_log_z.rollout_condition_draw={mode!r} on stage "
                    f"'{self.protocol.stage.name}', which declares "
                    f"flags.weighted_condition_sampling: both set the rollout's "
                    f"condition draw. Drop the flag or set the draw to 'iid'.")
            if not getattr(self, '_rollout_draw_announced', False):
                self._rollout_draw_announced = True
                print(f"forward rollout condition draw: {mode} over "
                      f"{len(self.mol_dataset)} mol_dataset rows", flush=True)
            rows = self._rollout_condition_rows(int(self.batch_size), mode)
            return self.mol_dataset.sample_graphs_at(rows, repeats=repeats)
        p = None
        if weighted:
            p = self.weighted_condition_sampling(
                temperature=getattr(cfg, 'weighted_condition_sampling_temperature', 0.5),
                clip_quantile=getattr(cfg, 'weighted_condition_sampling_clip_quantile', 0.99))
        return next(self.mol_dataset.loader(
            self.batch_size, mode='graphs', repeats=repeats, p=p,
            beta=getattr(cfg, 'weighted_condition_sampling_uniform_beta', 0.0) if p is not None else None))

    def _rollout_group_mode(self) -> str:
        """condition_log_z.rollout_group_draw: 'uniform' (absent) or 'level'."""
        from protocol import ROLLOUT_GROUP_DRAWS
        mode = getattr(getattr(self.args, 'condition_log_z', None), 'rollout_group_draw', 'uniform') or 'uniform'
        if mode not in ROLLOUT_GROUP_DRAWS:
            raise ValueError(f"condition_log_z.rollout_group_draw={mode!r}; must be one of {ROLLOUT_GROUP_DRAWS}")
        return mode

    def _check_level_group_draw(self):
        """rollout_group_draw 'level' reads the level of each candidate group: it needs a conditional flow policy
        whose level reads g (model.nf.sym_ops pooled or tokens, or sg_conditioning) and more than one space group."""
        groups = list(getattr(self.args, 'space_groups', []) or [])
        pol = getattr(self.args, 'policy', None)     # model.kind / model.nf, as the loader resolves them
        kind = getattr(pol, 'kind', 'sde') if pol is not None else 'sde'
        nf = getattr(pol, 'nf', None) if pol is not None else None
        nf = dict(vars(nf)) if nf is not None and not isinstance(nf, dict) else dict(nf or {})
        policy = getattr(self, 'gfn_model', None)
        if kind != 'nf' or (policy is not None and not getattr(policy, 'conditional', True)):
            raise ValueError("condition_log_z.rollout_group_draw 'level' draws g from the flow policy's level: it "
                             "needs model.kind nf on a conditional route")
        if len(set(int(g) for g in groups)) < 2:
            raise ValueError(f"condition_log_z.rollout_group_draw 'level' over space groups {groups}: one group "
                             f"leaves nothing to draw (set it to 'uniform')")
        if nf.get('sym_ops', 'none') not in ('pooled', 'tokens') and not self.args.sg_conditioning:
            raise ValueError("condition_log_z.rollout_group_draw 'level': the level must read g (model.nf.sym_ops "
                             "pooled or tokens, or sg_conditioning), else every group has one level")

    def _level_group_draw(self, mol_batch, log_T_tensor, repeats):
        """rollout_group_draw 'level': redraw each molecule's space group from (1 - eps) p(g | m) + eps Uniform,
        p = softmax over the run's groups of the policy's level L(m, g) (models/group_draw.py), keeping the
        temperatures and Z' the rollout already drew. Returns condition_samples' outputs; writes sg_draw/* stats."""
        from models.group_draw import draw_groups, level_group_logits
        from protocol import ROLLOUT_GROUP_UNIFORM_FRAC
        ef = self.energy_function
        groups = [int(g) for g in ef.space_groups]
        temp = (torch.pow(10.0, log_T_tensor.reshape(-1)) if ef.temperature_conditioning else None)
        zp = mol_batch.z_prime.reshape(-1).long().clone()

        def condition_of(g):
            mb, _, cond, _ = ef.condition_samples(mol_batch.clone(), temperature=temp,
                                                  sg_inds=torch.full_like(zp, g), z_primes=zp, repeats=repeats)
            return mb, cond
        logits = level_group_logits(self.gfn_model, condition_of, mol_batch, groups)[::repeats]
        frac = float(getattr(self.args.condition_log_z, 'rollout_group_draw_uniform_frac',
                             ROLLOUT_GROUP_UNIFORM_FRAC))
        g, _, p = draw_groups(logits, groups, uniform_frac=frac)
        ent = -(p * torch.log(p.clamp_min(1e-300))).sum(-1)
        self._sg_draw_stats = {'sg_draw/entropy_nats': float(ent.mean()),
                               'sg_draw/max_p': float(p.max(-1).values.mean()),
                               'sg_draw/uniform_entropy_nats': float(np.log(len(groups)))}
        return ef.condition_samples(mol_batch, temperature=temp, sg_inds=g.repeat_interleave(repeats).to(zp.device),
                                    z_primes=zp, repeats=repeats)

    def _rollout_condition_rows(self, n: int, mode: str) -> np.ndarray:
        """`n` mol_dataset row indices for one rollout under a non-iid `mode`."""
        n_rows = len(self.mol_dataset)
        if n_rows == 0:
            raise ValueError("mol_dataset is empty; there is no condition to roll out.")
        if mode == 'cycle':
            return self._cycle_rows(n, n_rows)
        if mode == 'under_drawn':
            cfg = getattr(self.args, 'condition_log_z', None)
            power = float(getattr(cfg, 'rollout_under_drawn_power', 1.0))
            p = self._under_drawn_probs(power)
            # WITHOUT replacement while the batch fits, like the iid draw; handing
            # p to the buffer's loader would flip it to with-replacement
            return np.random.choice(n_rows, size=n, replace=n > n_rows, p=p).astype(np.int64)
        raise ValueError(f"no row draw for rollout_condition_draw={mode!r}")

    def _cycle_rows(self, n: int, n_rows: int) -> np.ndarray:
        """The next `n` rows of a shuffled pass over all `n_rows` mol_dataset
        rows; a spent pass is reshuffled. Every row is drawn once per pass.

        A batch that runs past the end of a pass takes its remainder from the
        head of a fresh one, with the rows this batch already holds moved to
        the END of the new permutation -- so a batch no larger than the dataset
        never repeats a row, and the new pass still holds every row once.

        NOT CHECKPOINTED: a resume starts a fresh pass."""
        out, need = [], int(n)
        while need > 0:
            perm = getattr(self, '_rollout_cycle', None)
            pos = int(getattr(self, '_rollout_cycle_pos', 0))
            if perm is None or perm.size != n_rows or pos >= perm.size:
                perm = np.random.permutation(n_rows)
                if out:
                    held = np.isin(perm, np.concatenate(out))
                    perm = np.concatenate([perm[~held], perm[held]])
                self._rollout_cycle, pos = perm, 0
            take = min(need, perm.size - pos)
            out.append(perm[pos:pos + take])
            pos += take
            need -= take
            self._rollout_cycle_pos = pos
        return np.concatenate(out).astype(np.int64)

    def _under_drawn_probs(self, power: float) -> np.ndarray:
        """p over mol_dataset rows, proportional to (1 + n)^-power, where n is
        the number of TRAINABLE replay rows (held-out excluded) the row's
        conditions hold right now. A row's conditions are its whole SG/Z' block
        (condition_id = mol_id * n_sg*n_zp + ...; one member on a single-SG/Z'
        route), because the space group and Z' are drawn after the row. No
        replay buffer yet = every n is 0 = uniform."""
        mol_id = getattr(self.mol_dataset.batch, 'mol_id', None)
        if mol_id is None:
            raise ValueError(
                "rollout_condition_draw 'under_drawn' needs mol_id on mol_dataset's "
                "stored batch to map a row to its conditions; this one has none.")
        n_combos = int(self.energy_function.n_sg * self.energy_function.n_zp)
        block = (mol_id.detach().cpu().long().numpy().ravel()[:, None] * n_combos
                 + np.arange(n_combos)[None, :])
        rb = getattr(self, 'replay_buffer', None)
        if rb is None or len(rb) == 0:
            n_c = np.zeros(block.shape[0])
        else:
            n_c = rb.condition_row_counts(minlength=int(block.max()) + 1)[block].sum(axis=1)
        w = (1.0 + n_c.astype(np.float64)) ** (-float(power))
        return w / w.sum()

    # ------------------------------------------------------------------
    # The aligned per-condition draw (stage.condition_draw)
    # ------------------------------------------------------------------

    def _choose_draw_conditions(self, spec) -> np.ndarray:
        """The condition set one fused step draws bwd and replay on
        (stage.condition_draw = {conditions C, replay_rows X, prior_rows Y, pick}).

        ELIGIBLE = conditions holding >= X TRAINABLE replay rows (held-out
        excluded) AND >= Y prior-buffer rows. C = `conditions`, or, at 0,
        batch_size // max(X, Y); a fixed C is also capped there, so an OOM cut to
        batch_size still shrinks both branch batches (C*X and C*Y). `pick`
        'uniform' takes min(C, eligible) conditions uniformly without
        replacement; 'weighted' takes them by _weighted_draw_conditions.

        Returns the chosen condition ids -- EMPTY when nothing is eligible, which
        the caller turns into a skipped replay branch. Writes the step's
        cond_draw/* stats and counts a skipped step."""
        ef = self.energy_function
        n_combos = int(getattr(ef, 'n_sg', 1) * getattr(ef, 'n_zp', 1))
        if n_combos > 1 and not self._stored_groups(None, probe=True):
            # draw_bwd_sample and _finish_replay_draw re-run condition_samples,
            # which redraws the space group and Z' -- the stored condition_id
            # would no longer be the one the rows are trained under. An FD run over
            # several groups keeps each stored row's own (_stored_groups)
            raise ValueError(
                f"condition_draw on a route with {n_combos} space-group/Z' combinations "
                f"per molecule: every draw redraws them, so the rows it groups by "
                f"stored condition_id are trained under different conditions (an FD run over several "
                f"space groups keeps them).")
        x, y = int(spec['replay_rows']), int(spec['prior_rows'])
        lib = int(getattr(ef, 'condition_library_size', 0) or 0)
        rb = getattr(self, 'replay_buffer', None)
        n_rep = (rb.condition_row_counts(lib) if rb is not None and len(rb) > 0
                 else np.zeros(lib, dtype=np.int64))
        pb = getattr(self, 'prior_buffer', None)
        n_pri = (pb.condition_row_counts(lib) if pb is not None and len(pb) > 0
                 else np.zeros(lib, dtype=np.int64))
        size = max(n_rep.size, n_pri.size)
        n_rep = np.pad(n_rep, (0, size - n_rep.size))
        n_pri = np.pad(n_pri, (0, size - n_pri.size))
        ok_rep = n_rep >= x
        eligible = np.flatnonzero(ok_rep & (n_pri >= y))

        cap = max(1, int(self.batch_size) // max(x, y))
        c = int(spec['conditions']) or cap
        c = min(c, cap)
        k = min(c, int(eligible.size))
        stats = {}
        if k == 0:
            chosen = np.empty(0, dtype=np.int64)
            self._cond_draw_skips = getattr(self, '_cond_draw_skips', 0) + 1
        elif spec.get('pick', 'uniform') == 'weighted':
            chosen, fell_back = self._weighted_draw_conditions(eligible, k)
            stats['cond_draw/weighted_fallback'] = float(fell_back)
        else:
            chosen = np.random.choice(eligible, size=k, replace=False).astype(np.int64)
        stats.update({
            'cond_draw/n_conditions': float(chosen.size),
            'cond_draw/target_conditions': float(c),
            'cond_draw/eligible_replay': float(ok_rep.sum()),
            'cond_draw/eligible_both': float(eligible.size),
            # the share of the C conditions asked for that could not be served
            'cond_draw/short_frac': 1.0 - float(chosen.size) / float(c),
        })
        self._cond_draw_stats = stats
        return chosen

    def _weighted_draw_conditions(self, eligible, k):
        """(k eligible conditions without replacement, fell_back) for pick
        'weighted'. The weight is weighted_condition_sampling's per-row fit-error
        measure, at condition_log_z's weighted_condition_sampling_temperature and
        _clip_quantile, per molecule (mol_dataset's rows, by mol_id), each condition taking its molecule's weight:
        condition_id = mol_id x (space groups x Z') + its group and Z' (MolecularCrystal.condition_samples), so a
        molecule's conditions over several space groups share its weight.
        weighted_condition_sampling_uniform_beta keeps its meaning as the
        fraction of the draw taken UNIFORMLY: that many of the k conditions are
        picked uniformly from the eligible ones the weighted part left. With no
        measure yet (weighted_condition_sampling returns None) the pick is
        uniform, and fell_back is True."""
        cfg = getattr(self.args, 'condition_log_z', None)
        p_row = self.weighted_condition_sampling(
            temperature=getattr(cfg, 'weighted_condition_sampling_temperature', 0.5),
            clip_quantile=getattr(cfg, 'weighted_condition_sampling_clip_quantile', 0.99))
        if p_row is None:
            return np.random.choice(eligible, size=k, replace=False).astype(np.int64), True
        mol_id = self.mol_dataset.batch.mol_id.detach().cpu().long().numpy().ravel()
        ef = self.energy_function
        per = int(getattr(ef, 'n_sg', 1) * getattr(ef, 'n_zp', 1))   # conditions per molecule
        mol_of = eligible // per
        w = np.zeros(max(int(mol_of.max()), int(mol_id.max())) + 1)
        w[mol_id] = np.asarray(p_row, dtype=np.float64)
        w_el = w[mol_of]
        # an eligible condition with no mol_dataset row takes the mean weight,
        # the tracker's own fill for an unvisited condition, never zero
        w_el = np.where(w_el > 0, w_el, w_el[w_el > 0].mean() if (w_el > 0).any() else 1.0)
        beta = float(getattr(cfg, 'weighted_condition_sampling_uniform_beta', 0.0) or 0.0)
        n_uniform = min(k, max(1, int(k * beta))) if beta > 0 else 0
        first = np.random.choice(eligible.size, size=k - n_uniform, replace=False,
                                 p=w_el / w_el.sum())
        rest = np.setdiff1d(np.arange(eligible.size), first)
        second = np.random.choice(rest, size=n_uniform, replace=False)
        return eligible[np.concatenate([first, second])].astype(np.int64), False

    def _resolve_periodic_centroid_axes(self):
        """
        Which aunit centroid axes may be wrapped. Returns None when the feature is off.

        Which axes are periodic is a property of the space group, so this makes the model
        space-group specific: we require exactly one. Intersecting over several would
        "work", but it would quietly hand back a weaker (possibly empty) wrap instead of
        surfacing that the config asked for something this feature doesn't cover.
        """
        if not getattr(self.args.model, 'periodic_centroids', False):
            return None
        if not self.energy_function.is_crystal:
            raise ValueError("model.periodic_centroids is a molecular-crystal feature, but "
                             f"energy_function={self.args.energy_function!r} is not a crystal")
        if len(self.args.space_groups) != 1:
            raise ValueError(
                "model.periodic_centroids makes the model space-group specific, so it needs "
                f"exactly one entry in space_groups; got {list(self.args.space_groups)}")
        sg = int(self.args.space_groups[0])
        axes = sg_periodic_centroid_axes(sg)
        print(describe(sg))
        if not axes:
            print(f"WARNING: model.periodic_centroids is on but SG{sg} has no full-width "
                  "(auv == 1) aunit axis -- no centroid dim will be wrapped")
        return axes

    def _resolve_dead_latent_rows(self, quiet: bool = False):
        """
        Which latent rows are structurally dead and so held out of the SDE. Always
        on for a crystal (the model.hold_dead_latent_rows opt-out is retired); returns
        None off a crystal. See decisions.md D33.

        Crystal-only. Toy energies carry `space_groups: [1]` as a PLACEHOLDER, and P1
        has all three aunit centroid axes free, so keying off the space group without
        the is_crystal gate would eventually freeze three dims a toy genuinely uses --
        silently, as lost coverage rather than an error. `resolve_dead_rows` enforces
        the gate; this method also skips the probe, which is crystal machinery.

        Like periodic_centroids this makes the model space-group specific, so the space
        groups present must agree on their dead rows, and the check below compares the
        RESOLVED SETS rather than the crystal systems.

        That distinction is load-bearing, and an earlier version of this comment claimed
        the opposite ("they always agree within a crystal system"), which is FALSE.
        Monoclinic alone carries three different sets, because free aunit axes do not
        follow the crystal system:
            sg 3, 4, 5      -> (3, 5, 7)      2-fold along b: free translation along b
            sg 6, 7, 8, 9   -> (3, 5, 6, 8)   mirror perp b: free translation in a-c
            sg 10 - 15      -> (3, 5)         centrosymmetric: no free axis
        So `space_groups: [4, 14]` is same-system and still ambiguous. Do NOT "simplify"
        this into a crystal-system comparison -- that would silently serve one index set
        to space groups that need different ones.
        """
        if not self.energy_function.is_crystal:
            if not quiet:
                print(describe_dead_rows(1, max(self.args.z_primes), is_crystal=False))
            return None
        if not len(self.args.space_groups):
            raise ValueError(
                "holding dead latent rows needs at least one entry in space_groups to know "
                "which latent rows are dead; got an empty list")

        zp = max(self.args.z_primes)
        per_sg = {int(sg): resolve_dead_rows(int(sg), is_crystal=True, max_z_prime=zp)
                  for sg in self.args.space_groups}
        distinct = set(per_sg.values())
        if len(distinct) > 1:
            raise ValueError(
                "holding dead latent rows makes the model space-group specific, but the "
                f"configured space_groups disagree about which latent rows are dead: "
                f"{per_sg}. One index set cannot serve them; split the run by the "
                f"resolved dead-row set.")
        rows = distinct.pop() if distinct else ()
        if not quiet:
            print(describe_dead_rows(int(self.args.space_groups[0]), max(self.args.z_primes)))
        return rows

    def _verify_dead_latent_rows(self, crystal_batch, n_probe: int = 8):
        """
        Assert the tabulated dead rows still match what the crystal build actually
        ignores. This is the guard against the exact failure that motivated D33: a
        table drifting away from enforce_crystal_system, unnoticed because nothing
        crashes. Cheap -- one small clone, a dozen forward transforms.

        Probes a CLONE: probe_dead_rows drives latent_to_cell_params repeatedly and
        must not perturb the live prior batch.
        """
        if not self.energy_function.is_crystal:
            return
        sg = int(self.args.space_groups[0])
        try:
            # rows of the probed group only: a batch over several groups (a store file's panel) may lead with another
            # group's rows, whose own dead rows would be read as this group's
            own = torch.nonzero(torch.as_tensor(crystal_batch.sg_ind).reshape(-1).cpu() == sg).flatten()
            if not own.numel():
                self._dead_rows_verified = False
                print(f"dead-row probe: no SG{sg} row in the batch; the tabulated rows are UNVERIFIED this run")
                return
            n = min(n_probe, own.numel())
            probe_batch = crystal_batch.subsample_new_batch(own[:n].to(crystal_batch.device)).clone()
            # NO pose_aunit()/build_unit_cell() here. The probe only drives
            # latent_to_cell_params -> latent_params, which needs cell parameters and
            # nothing built from them. Those two calls were dead weight AND they broke
            # the probe at Z'>1: aunit2ucell assumes a 3-wide centroid, but at Z'=2
            # aunit_centroid is stored FLATTENED as (n, 6), so appending the affine 1
            # gives a 7-vector against a 4x4 operator --
            #   "einsum(): subscript j has size 7 ... previously seen size 4".
            # That raised, was swallowed by the except below, and every Z'>1 run printed
            # "the tabulated rows are UNVERIFIED this run" -- so the ONE runtime guard on
            # the dead-row table was silently absent for exactly the layout with the
            # least other coverage. Found by the sg 9 Z'=2 smoke run, 2026-08-12.
            found = verify_dead_rows(probe_batch, sg, max(self.args.z_primes))
            self._dead_rows_verified = True
            print(f"dead-row probe: latent_to_cell_params confirms rows {found} "
                  f"are ignored for SG{sg} (n={n})")
            # The value the SDE pins these rows to must equal the value latent_params()
            # writes into them, or bwd terminals drawn from the buffer would disagree
            # with fwd terminals. Zero holds for every space group reachable today
            # (pi/2 -> latent 0.0); hexagonal gamma = 2pi/3 does not, and must surface
            # here rather than be silently pinned to the wrong constant.
            if found:
                lat = probe_batch.latent_params()[:, list(found)]
                worst = float(lat.abs().max().item())
                if worst > 1e-6:
                    raise AssertionError(
                        f"SG{sg} dead rows {found} round-trip to a NONZERO canonical "
                        f"latent value (max |v| = {worst:.6g}), but the SDE pins them to "
                        f"0. Resolve dead_latent_values alongside dead_latent_rows and "
                        f"pass it through _build_gfn_config before running this space "
                        f"group -- see decisions.md D33.")
        except AssertionError:
            raise
        except Exception as e:
            # a probe that cannot run is not evidence the table is wrong; say so loudly
            # rather than either crashing the run or implying the check passed
            # Record it as well as printing it. A startup WARNING is exactly what went
            # unread when the probe was broken at Z'>1 for every run of that layout, so
            # the unverified state is now a logged series and can be queried after the
            # fact instead of relying on someone having scrolled the log.
            self._dead_rows_verified = False
            print(f"WARNING: dead-row probe could not run ({type(e).__name__}: {e}); "
                  f"the tabulated rows for SG{sg} are UNVERIFIED this run")

    def _state_features_dim(self):
        """Width of the per-state features the sampler reads (GFN's state_features_dim): with
        model.state_atoms > 0, that many atoms of what the drift_force.checkpoint trunk describes
        an atom by, plus its element and a flag. 0 without."""
        atoms = int(getattr(self.args.model, 'state_atoms', 0) or 0)
        if atoms <= 0:
            return 0
        cfg = getattr(self.args, 'drift_force', None)
        checkpoint = None if cfg is None else vars(cfg).get('checkpoint')
        if checkpoint is None:
            raise ValueError("model.state_atoms asks for per-atom state features, and drift_force.checkpoint "
                             "names no trunk to compute them")
        return atoms * (TrunkForce.atom_feature_dim(checkpoint) + 2)

    def _build_gfn_config(self):
        fd = getattr(self.energy_function, 'fd_layout', None)
        if fd is not None:  # energy_config.crystal_coordinates 'fd': the chart's width and circle rows, no dead rows
            print(f"crystal_coordinates 'fd': the FD chart wraps its own circle rows "
                  f"{[n for n, w in zip(fd.names, fd.wrap_mask) if w]}; model.periodic_centroids is not read")
            cfg = dict(self._build_latent_gfn_config(periodic_centroids=False, latent_rows=False), dim=fd.dim,
                       angular_mask=list(fd.wrap_mask), periodic_centroid_axes=None, dead_latent_rows=None)
            if getattr(fd, 'sg', None) is None:   # several groups: the slot layout (energies/fd_coordinates.py)
                pol = cfg.get('policy') or {}
                nf = pol.get('nf') or {}
                if pol.get('kind') != 'nf' or not cfg.get('conditional'):
                    raise NotImplementedError(f"an FD run over space groups {list(fd.groups)} needs model.kind nf on a "
                                              f"conditional route: the policy pins each row's pad slots")
                if nf.get('sym_ops', 'none') in (None, False, 'none', 'off') and not self.args.sg_conditioning:
                    raise ValueError(f"an FD run over space groups {list(fd.groups)}: the policy must read each row's "
                                     f"group (model.nf.sym_ops pooled, or sg_conditioning)")
            if cfg.get('policy'):
                cfg['policy'] = dict(cfg['policy'], **self._fd_policy_fields(cfg['policy']))
        else:
            cfg = self._build_latent_gfn_config()
        if 'policy' in cfg:   # the nf settings resolved on this config's route and rows, as the policy builds them
            cfg['policy'] = resolve_policy_entry(cfg['policy'], cfg)
        return cfg

    def _fd_policy_fields(self, entry):
        """The FD chart's group fields a policy entry carries (_build_gfn_config; compared by
        checkpointing.py::Checkpointer._gfn_config_from): fd_space_groups and fd_group_in_condition on a run over
        several groups, fd_space_group on a one-group run with typed or prefix rows, else none. None off the FD route
        or before the energy function exists (the conformer route at load)."""
        fd = getattr(getattr(self, 'energy_function', None), 'fd_layout', None)
        if fd is None or not entry:
            return {}
        if getattr(fd, 'sg', None) is None:
            return dict(fd_space_groups=[int(g) for g in fd.groups],
                        fd_group_in_condition=bool(self.args.sg_conditioning))
        if (entry.get('nf') or {}).get('row_tokens', 'plain') != 'plain':
            return dict(fd_space_group=int(fd.sg))
        return {}

    def _build_latent_gfn_config(self, periodic_centroids: bool = True, latent_rows: bool = True):
        """gfn_config on the latent chart. periodic_centroids False skips _resolve_periodic_centroid_axes (its checks
        and its printout of the latent aunit axes) and passes periodic_centroid_axes None; latent_rows False skips
        _resolve_dead_latent_rows (the latent's dead rows, which several space groups may disagree on) and passes
        dead_latent_rows None (the FD route: its chart has no dead rows). model.T (the trajectory
        length, read through utils.trajectory_T) is not a GFN argument and is left out."""
        model = {k: v for k, v in vars(self.args.model).items() if k != 'T'}
        return dict(
            state_features_dim=self._state_features_dim(),
            dim=self.energy_function.data_ndim,
            conditions_dim=self.get_conditioning_dim(),
            conditions_type='molecule' if self.args.molecule_conditioning else 'vector',
            periodic_centroid_axes=self._resolve_periodic_centroid_axes() if periodic_centroids else None,
            dead_latent_rows=self._resolve_dead_latent_rows() if latent_rows else None,
            conditional=any([
                self.args.temperature_conditioning,
                self.args.molecule_conditioning,
                self.args.sg_conditioning,
                self.args.zp_conditioning,
                getattr(self.args, 'vector_conditioning', False),
                getattr(self.args, 'embedding_conditioning', False),
            ]),
            device=self.device,
            max_z_prime=max(self.args.z_primes),
            do_periodic_angles=self.energy_function.is_crystal,
            **model,
        ) | self._policy_entry()

    def _policy_entry(self):
        """gfn_config's `policy` entry: {} for the SDE policy (model.kind sde, or no kind), so its gfn_config,
        checkpoints and problem hashes are unchanged; else the kind, the NF's settings (model.nf, resolved to
        args.policy.nf by the loader) and the run's seed, which models/nf_policy.py::build_policy reads. The settings
        are as configured here; _build_gfn_config replaces them with their resolution on the finished config's route
        and rows (models/nf_policy.py::resolve_policy_entry), which is what gfn_config and checkpoints store."""
        pol = getattr(self.args, 'policy', None)
        kind = getattr(pol, 'kind', 'sde') if pol is not None else 'sde'
        if kind == 'sde':
            return {}
        nf = getattr(pol, 'nf', None)
        nf = dict(vars(nf)) if nf is not None and not isinstance(nf, dict) else dict(nf or {})
        return {'policy': {'kind': kind, 'nf': nf, 'seed': int(self.args.seed)}}

    def gfn_from_config(self, config):
        """The policy a gfn_config describes (Checkpointer._build_gfn's seam): models/nf_policy.py::build_policy."""
        return build_policy(config)

    @torch.no_grad()
    def fit_policy_data_scalers(self, chunk: int = 65536):
        """A policy fitted to data before training (models/nf_policy.py::NFPolicy.fit_data_scalers: the flow's
        standardisers) gets the prior's latents and, on a conditional route, the conditions files' condition vectors;
        Skipped for a policy without the hook (the SDE policy) and for one restored already fitted from a
        checkpoint."""
        fit = getattr(self.gfn_model, 'fit_data_scalers', None)
        if fit is None or bool(getattr(self.gfn_model, 'scalers_fitted', False)):
            return
        batch = self.prior_dataset.batch
        lat = []
        for i in range(0, batch.num_graphs, chunk):
            sub = batch.subsample_new_batch(torch.arange(i, min(i + chunk, batch.num_graphs), device=batch.ptr.device))
            lat.append(self._batch_latents(sub).float().cpu())
        lat = torch.cat(lat)
        conds = None
        if self.gfn_model.conditional:   # molecule mode standardises the columns that pass through beside the molecule
            mb = self.mol_dataset.batch
            cs = []
            ef = self.energy_function
            for i in range(0, mb.num_graphs, chunk):
                sub = mb.subsample_new_batch(torch.arange(i, min(i + chunk, mb.num_graphs), device=mb.ptr.device))
                temperature = None
                if getattr(ef, 'temperature_conditioning', False):   # the temperature column over its declared range
                    lo, hi = (float(v) for v in ef.log_temperature_range)
                    temperature = 10 ** (lo + (hi - lo) * torch.rand(sub.num_graphs))
                cs.append(ef.condition_samples(sub, temperature=temperature)[2].float().cpu())
            conds = torch.cat(cs)
        self.gfn_model.fit_data_scalers(lat, conds)
        print(f"policy data scalers fitted on {lat.shape[0]} prior rows"
              + (f" and {conds.shape[0]} condition vectors" if conds is not None else ""), flush=True)

    def set_pb_freeze(self, mode, source_state=None):
        """
        Switch P_B's freeze. Runtime-only (not in gfn_config, so checkpoints
        and problem hashes are unaffected); the snapshot itself IS persisted
        by the checkpointer ('pb_frozen') so a resumed leg keeps the same P_B.
        `learn_pb: false` is the construction-time cousin (identity bridge, no
        network); this keeps the learned correction and stops moving it.

          None / False   trainable: lift any snapshot, head requires_grad on.
          'head'         requires_grad off on backward_policy only -- the cheap
                         "zero that param group" freeze. NOT a freeze of P_B:
                         the head reads the shared s_model/t_model trunk, which
                         P_F keeps training, and P_B's loss terms keep pushing
                         that trunk. Measured worst of the three
                         (configs/local_pb_freeze); kept for comparison runs.
          'full' / True  P_B evaluated on a snapshot of t_model+s_model+
                         backward_policy, ONE object shared by gfn_model and a
                         separate EMA copy if one is kept (_policies). P_B
                         carries no gradient at all;
                         gradnorm/backward_policy reads exactly 0.

        source_state: the snapshot a checkpoint carried (full mode only).
        Without it, 'full' snapshots the live weights -- unless a snapshot is
        already installed, which is kept: re-snapshotting on a resumed leg
        would put phase-1's head on a phase-2 trunk.
        """
        mode = {True: 'full', False: None}.get(mode, mode)
        if mode not in (None, 'head', 'full'):
            raise ValueError(f"freeze_backward_policy must be false, 'head' or 'full'/true, got {mode!r}")
        if not any(True for _ in self.gfn_model.backward_policy.parameters()):
            # a policy whose P_B is fixed by construction (models/nf_policy.py: log P_B = 0) has nothing to freeze
            print(f"freeze_backward_policy={mode}: this policy has no learned P_B -- nothing to freeze")
            return
        models = self._policies()
        if mode is None:
            for model in models:
                model.unfreeze_backward_policy()
            for p in self.gfn_model.backward_policy.parameters():
                p.requires_grad_(True)
            print("freeze_backward_policy: lifted -- P_B trainable")
            return
        for p in self.gfn_model.backward_policy.parameters():
            p.requires_grad_(False)
        if mode == 'head':
            for model in models:
                model.unfreeze_backward_policy()
            n = sum(p.numel() for p in self.gfn_model.backward_policy.parameters())
            print(f"freeze_backward_policy=head: {n} backward_policy parameters held fixed "
                  f"(trunk still trains -- P_B is NOT fixed)")
            return
        if source_state is None and self.gfn_model.pb_frozen:
            print("freeze_backward_policy=full: snapshot already installed (restored from the "
                  "checkpoint) -- kept, not re-taken from the drifted live trunk")
            frozen = self.gfn_model._pb_frozen
        else:
            frozen = self.gfn_model.freeze_backward_policy(source_state=source_state)
            src = 'checkpoint' if source_state is not None else 'live weights'
            n = sum(p.numel() for p in frozen.parameters())
            print(f"freeze_backward_policy=full: P_B evaluated on a {n}-parameter snapshot "
                  f"of t_model+s_model+backward_policy ({src}); the live trunk trains P_F only")
        for model in models[1:]:
            model.install_pb_snapshot(frozen)

    def _policies(self):
        """The policy modules a runtime setting is installed on: (gfn_model,), plus the
        separate EMA copy the conformer route keeps (utils.keeps_ema_copy) while ema_model
        is not gfn_model. On every other route ema_model IS gfn_model."""
        ema = getattr(self, 'ema_model', None)
        if ema is None or ema is self.gfn_model:
            return (self.gfn_model,)
        return (self.gfn_model, ema)

    DRIFT_FORCE_KEYS = ('checkpoint', 'chunk', 'max_images', 'max_pairs', 'max_pairs_per_call', 'partial')

    def _build_drift_force(self):
        """The provider behind the model's force terms (model.force_drift_fwd / force_drift_bwd)
        and its state features (model.state_atoms): the trunk named by drift_force.checkpoint,
        with this run's energy function building the crystals it reads. None when the model has
        neither.

        Refused: a force term or state features without a checkpoint; a route the trunk does not
        cover (not eLJ, Z' > 1, a conditioned temperature); in TrunkForce.check_energy, a run whose
        temperature or lj_coeff is not the one the trunk was fitted at; a trunk whose fitting run
        has not finished, unless drift_force.partial; and state features of another width than
        the model was built for.
        """
        cfg = getattr(self.args, 'drift_force', None)
        cfg = {} if cfg is None else dict(vars(cfg))
        unknown = sorted(set(cfg) - set(self.DRIFT_FORCE_KEYS))
        if unknown:
            raise ValueError(f"drift_force: unknown keys {unknown}; it reads {list(self.DRIFT_FORCE_KEYS)}")
        checkpoint = cfg.get('checkpoint')
        if not (self.gfn_model.force_on or self.gfn_model.features_on):
            if checkpoint is not None:
                print(f"drift_force.checkpoint is set ({checkpoint}) but the model has no force term "
                      f"(model.force_drift_fwd and model.force_drift_bwd are null) and reads no state "
                      f"features (model.state_atoms): the trunk is not loaded")
            return None
        if checkpoint is None:
            raise ValueError("model.force_drift_fwd / model.force_drift_bwd / model.state_atoms ask for a trunk, "
                             "and drift_force.checkpoint names none")
        if self.args.energy_function != 'elj' or max(self.args.z_primes) != 1 or self.args.temperature_conditioning:
            raise ValueError(
                f"the force term reads a trunk fitted to the eLJ energy of Z' = 1 crystals at one temperature; "
                f"this run has energy_function {self.args.energy_function!r}, z_primes {list(self.args.z_primes)}, "
                f"temperature_conditioning {self.args.temperature_conditioning}")
        # an absent key takes TrunkForce's own default: the bound is on whether or not a config names it
        m = self.gfn_model
        trunk = TrunkForce(checkpoint, self.device, max_atoms=m.state_atoms,
                           **{k: int(cfg[k]) for k in self.DRIFT_FORCE_KEYS[1:-1] if cfg.get(k) is not None})
        trunk.check_energy(self.energy_function.temperature, self.energy_function.lj_coeff)
        if not trunk.finished and not cfg.get('partial'):
            # the fitting script writes its checkpoint at every evaluation: the file exists from the first one
            raise ValueError(f"the trunk {checkpoint} is at step {trunk.step} of {trunk.planned_steps}: its fitting "
                             f"run has not finished (drift_force.partial: true reads it anyway)")
        if m.force_input_on:
            print(f"force input: the state encoder is given the force on the state from the trunk {checkpoint} "
                  f"(over the trunk's per-row scale, bounded, with its log magnitude: {m.force_input_dim} numbers), "
                  f"for states from t = {m.force_drift_t_min:g} on; the trunk is frozen")
        if m.features_on and trunk.features_dim != m.state_features_dim:
            raise ValueError(f"the model was built for state features of width {m.state_features_dim}; the "
                             f"trunk {checkpoint} hands out {trunk.features_dim} "
                             f"({m.state_atoms} atoms of {trunk.atom_dim} + 2)")
        if m.state_features_dim > 0:
            print(f"state features: {m.state_atoms} atoms of {trunk.atom_dim} features from the "
                  f"{'stacked ' if trunk.stacked else ''}trunk {checkpoint}, read by the state encoder at every "
                  f"state of every trajectory; the trunk is frozen"
                  + (f"; a state before t = {m.state_crystal_t_min:g} is described by its molecule alone "
                     f"({trunk.crystal_dim} trunk-state columns and the energy zero, no crystal built)"
                     if m.state_crystal_t_min > 0 else "")
                  + (f"; a state before t = {m.state_atoms_t_min:g} is given no atoms and the trunk is not "
                     f"called for it" if m.state_atoms_t_min > 0 else ""))
        if not m.force_on:
            return CrystalDriftForce(trunk, self.energy_function)
        print(f"force term: trunk {checkpoint} (step {trunk.step}, {trunk.cutoff:g} A features, fitted at kT = "
              f"{trunk.temperature:g}, lj_coeff {trunk.lj_coeff:g}); P_F gate starts at {m.force_drift_fwd}, "
              f"P_B gate at {m.force_drift_bwd}, {'learned' if m.force_drift_learned else 'held fixed'}; cap "
              f"{m.force_drift_max_sigma} noise std per step; acting from t = {m.force_drift_t_min:g}; at most "
              f"{trunk.max_images} images and {trunk.max_pairs} pairs a crystal, {trunk.max_pairs_per_call} pairs a "
              f"trunk call")
        return CrystalDriftForce(trunk, self.energy_function)

    @torch.no_grad()
    def provider_counts(self, model):
        """The trunk provider's running totals since start-up, for the eval log: states it was called
        on, of those the states described by the molecule alone (model.state_crystal_t_min), states
        whose image or pair list hit a cap, trunk calls split for memory, and rows whose force or
        features came back non-finite. Logged for a force term and for state features alike."""
        trunk = self.drift_force.trunk_force
        return {'force/nonfinite_rows': float(model.force_nonfinite_rows()),
                'force/trunk_states': float(trunk.rows),
                'force/molecule_only_states': float(trunk.molecule_rows),
                'force/capped_states': float(trunk.capped_rows),
                'force/extra_trunk_calls': float(trunk.extra_calls)}

    def force_agreement_stats(self, model, states, mol_batch, discretizer, max_rows: int = 256):
        """The force model against its own target on rollout states, for the eval log.

        `states` [B, T + 1, dim] are one eval batch's forward trajectories and `mol_batch` the
        molecules they were rolled out for. At three times inside the force window (its first
        state, its middle one and the last state a step leaves from), on up to `max_rows` rows:
        the cosine between the trunk's force and its exact target (TrunkForce.target_force), the
        target and the trunk's error as the displacement of one full-strength force step in that
        step's noise standard deviations (TrunkForce.agreement), and the mean gate at that time.
        'force/agreement_failed' is 0 when this ran and 1 when it raised, so a missing
        measurement is never read as a good one.
        """
        stats = {'force/agreement_failed': 1.0}
        try:
            trunk = self.drift_force.trunk_force
            rows = min(int(max_rows), mol_batch.num_graphs)
            sub = mol_batch.subsample_new_batch(torch.arange(rows, device=mol_batch.device))
            ctx = self.drift_force.context(sub)
            ts = discretizer(1).to(self.device)[0]
            T = ts.numel() - 1
            window = [j for j in range(T) if float(ts[j]) >= model.force_drift_t_min]
            picks = sorted({window[0], window[len(window) // 2], T - 1})
            gate_f, gate_b = model.force_gate_values(ts[picks])
            for n, j in enumerate(picks):
                step_variance = float(model.accum_var(ts[j + 1:j + 2]) - model.accum_var(ts[j:j + 1]))
                res = trunk.agreement(states[:rows, j].to(self.device), ctx, step_variance)
                tag = f't{float(ts[j]):.2f}'
                for k, v in res.items():
                    stats[f'force/{k}_{tag}'] = v
                if gate_f is not None:
                    stats[f'force/gate_fwd_mean_{tag}'] = float(model._mean_over_live(gate_f[n:n + 1]))
                    stats[f'force/gate_fwd_absmax_{tag}'] = float(gate_f[n].abs().max())
                if gate_b is not None:
                    stats[f'force/gate_bwd_mean_{tag}'] = float(model._mean_over_live(gate_b[n:n + 1]))
            stats.update(self.provider_counts(model))
            stats['force/agreement_failed'] = 0.0
            tags = [f't{float(ts[j]):.2f}' for j in picks]
            print(f"force model on {rows} rollout states per time (cosine with its target | error and target step, "
                  f"noise std" + (" | mean P_F gate" if gate_f is not None else "") + "): " + "; ".join(
                      f"{tag[1:]}: {stats[f'force/cosine_{tag}']:.4f} | {stats[f'force/err_sigma_{tag}']:.3f} of "
                      f"{stats[f'force/target_sigma_{tag}']:.2f}"
                      + (f" | {stats[f'force/gate_fwd_mean_{tag}']:+.5f}" if gate_f is not None else "")
                      for tag in tags)
                  + f". Capped so far: {trunk.capped_rows} of {trunk.rows} states; left out of this check for a cap: "
                  + ", ".join(str(int(stats[f'force/capped_{tag}'])) for tag in tags))
        except Exception as e:  # a diagnostic must not end a run; the flag above says it did not report
            print(f"force_agreement_stats failed ({type(e).__name__}: {e}); logged as force/agreement_failed = 1")
        return stats

    def init_gfn(self):
        reload = False
        decay = getattr(self.args, 'ema_decay', None)
        if decay is not None and not keeps_ema_copy(self) and weight_average_decay(self) is None:
            raise ValueError(
                f"ema_decay={decay!r}: {type(self).__name__} on the SDE policy has no EMA model (ema_model is "
                f"gfn_model; ConformerModeller keeps an EMA copy, utils.keeps_ema_copy, and model.kind nf a "
                f"weight average, utils.WeightAverage). Remove the key.")
        if weight_average_decay(self) is not None and not 0.0 < weight_average_decay(self) < 1.0:
            raise ValueError(f"ema_decay={decay!r}: the weight average's decay must lie in (0, 1)")
        from config_invariants import STEP_CADENCE_KEYS, retired_step_cadence_keys
        stray = retired_step_cadence_keys(self.args)
        if stray:
            raise ValueError(
                "retired step-unit cadence keys: " + ', '.join(
                    f"{k} (use {STEP_CADENCE_KEYS[k]}, a count of eval periods; null or 0 is off)"
                    for k in stray) + ". Remove them.")
        from config_invariants import trajectory_length_problems
        problems = trajectory_length_problems(self.args)
        if problems:
            raise ValueError("trajectory length: " + " ".join(problems))

        if self.args.checkpoint_name is not None:
            reload = True
            reload_path = f'{self.args.checkpoints_dir}/{self.args.checkpoint_name}'
            if getattr(self.args, 'load_weights_only', False):
                print(f"Loading model weights only from checkpoint {reload_path} - "
                      f"optimizers, buffers, and training state start fresh")
                self.checkpointer.load_weights_only(reload_path)
                self.init_schedulers_optimizers()
            else:
                print(f"Loading model from checkpoint {reload_path}")
                self.checkpointer.load_full(reload_path)
                self._arm_restored_tracker()

        elif self.args.continue_from_checkpoint:
            reload_path = self.checkpointer.find_matching('running')
            if reload_path is not None:
                print(f"Reloading automatically from prior checkpoint {reload_path}")
                reload = True
                self.checkpointer.load_full(reload_path)
                self._arm_restored_tracker()

        if not reload:
            self.gfn_config = self._build_gfn_config()
            self.gfn_model = build_policy(self.gfn_config).to(self.device)
            # a separate EMA copy on the conformer route only; elsewhere ema_model IS gfn_model
            self.ema_model = deepcopy(self.gfn_model) if keeps_ema_copy(self) else self.gfn_model
            # model.kind nf with ema_decay: the weight average (the load paths install it from the checkpoint)
            d = weight_average_decay(self)
            self.weight_avg = WeightAverage(self.gfn_model, d) if d is not None else None
            self.init_schedulers_optimizers()
        self._announce_weight_average()

        # the force provider of the kernels' force terms (None without one): runtime state
        # like the flags below, installed on every policy module on every build and reload path
        self.drift_force = self._build_drift_force()

        # runtime flag like compile_policy, set on both fresh-build and reload
        # paths; deliberately not part of gfn_config (checkpoints/problem
        # hashing unaffected)
        for model in self._policies():
            model.install_drift_force(self.drift_force)
            model.traj_checkpoint = bool(getattr(self.args, 'traj_checkpoint', False))
            # WHICH BRANCHES checkpoint. Absent/empty = all of them, unchanged.
            # Only fwd shares a step with the energy function's footprint, and it
            # runs 1 step in N, so the bwd/replay steps pay recompute on headroom
            # nothing is using. See GFN._use_traj_checkpoint for the fragmentation
            # caveat this does not remove.
            tcm = getattr(self.args, 'traj_checkpoint_modes', None)
            model.traj_checkpoint_modes = tuple(tcm) if tcm else None

        # freeze_backward_policy (config key): freeze from step 0 of THIS
        # process. The stage action freeze_pb / unfreeze_pb (protocol.py) is
        # the way to switch it at a stage boundary. A checkpoint that carried
        # a snapshot has already restored it by now (checkpointer -> set_pb_freeze
        # with source_state), and set_pb_freeze never re-snapshots over one.
        mode = getattr(self.args, 'freeze_backward_policy', False)
        mode = {True: 'full', False: None}.get(mode, mode)
        if mode is not None:
            self.set_pb_freeze(mode)

        # A kNN reference is a set of coordinates in one particular latent geometry.
        # Change the space group, flip periodic_centroids, or move to another Z' and
        # every distance it computes is wrong by a fixed, invisible amount -- no NaN,
        # no error, just a plausible energy landscape belonging to no distribution.
        # The reference stores the geometry it was built under; check it against the
        # policy that will actually be scored, on both the fresh and reload paths.
        prior_knn = getattr(self.energy_function, 'prior_knn', None)
        if prior_knn is not None:
            prior_knn.verify_against_policy(self.gfn_model.ang_mask,
                                            dead_rows=self.gfn_model.dead_rows)

        # The flow proxy additionally depends on the TRAJECTORY LENGTH it was
        # fitted at: the policy's terminal distribution changes with T, and T is
        # absent from problem_def, so a config that moved it would leave the flow
        # describing a distribution that no longer exists -- silently, since the
        # flow would keep returning finite log-densities.
        prior_flow = getattr(self.energy_function, 'prior_flow', None)
        if prior_flow is not None:
            prior_flow.verify_against_policy(self.gfn_model.ang_mask,
                                             dead_rows=self.gfn_model.dead_rows,
                                             traj_T=trajectory_T(self.args))

        self.maybe_compile_policy()

    def maybe_compile_policy(self):
        """
        torch.compile the dense per-step trunk of the policy. The trajectory
        loop launches many tiny kernels (T steps x several small MLPs x 3
        fused branches), so launch overhead caps GPU utilization even at large
        batch; inductor's kernel fusion (MLP + layernorm + gelu collapse to a
        few kernels) recovers most of the launch-count reduction.

        Deliberately DEFAULT mode, not 'reduce-overhead': CUDA-graph capture
        gives each compiled module STATIC output buffers that every
        re-invocation overwrites, and the trajectory loop re-invokes the same
        modules T times per rollout while earlier outputs are still referenced
        (and autograd retains all T iterations' activations until backward) --
        crashes at best ("accessing tensor output of CUDAGraphs that has been
        overwritten"), silent corruption at worst. Revisit cudagraphs only
        with cudagraph_mark_step_begin/cloning discipline around the loop.

        compile_policy: false (default) | true | 'auto'. 'auto' enables only on
        Linux+CUDA -- inductor does not support CUDA on native Windows, so dev
        boxes stay eager while cluster runs pick it up. The conditioner is
        deliberately NOT compiled (the molecule-GNN variant has dynamic node
        counts). Compilation happens lazily at first forward, so backend
        failures surface there -- suppress_errors degrades those to eager with
        a warning instead of killing the run. NB every distinct batch size is a
        recompile: run this with a static batch OR grow_batch_size + jump-mode
        growth (batch_growth_interval > 0 -- ~8 shapes total, within the raised
        recompile limit below); legacy continuous 1.01x growth blows the limit
        immediately and silently reverts to eager. Uses in-place
        nn.Module.compile(), so state_dict keys (and therefore checkpoints) are
        unaffected.
        """
        setting = getattr(self.args, 'compile_policy', False)
        step_mode = (setting == 'step')
        if setting in ('auto', 'step'):
            import platform
            enable = platform.system() == 'Linux' and torch.cuda.is_available()
        else:
            enable = bool(setting)
        if not enable:
            return

        # 'step' COMPILES THE WHOLE PER-TIMESTEP BODY INSTEAD OF THE SUBMODULES.
        # Measured 2026-09-07 (bench/compile_rollout.py, A100, both routes): the
        # submodule compile removes almost no kernel launches (116,510 -> 110,098
        # per rollout) and is SLOWER than eager (0.96x ELJ, 0.87x UMA). The MLPs are
        # a few big GEMMs; the launches are in the elementwise SDE math around them
        # -- ~388 kernels per step execution -- which no compiled region ever
        # contained. compile_step_kernels compiles `_fwd_step`/`_replay_step` whole
        # so that math is inside one graph. Nothing is listed in `trunk` for this
        # mode on purpose: every submodule is called from inside those bodies, and
        # nesting a compiled module inside a compiled region is not a behaviour to
        # assume while measuring something else.
        # Measure with `python -m bench.compile_rollout`, and read the LAUNCH COUNT:
        # suppress_errors makes a failed compile fall back to eager silently.
        trunk = (() if step_mode
                 else ('t_model', 's_model', 'forward_policy', 'backward_policy', 'flow_model'))
        try:
            # NB "as _dynamo": a bare `import torch._dynamo` would bind `torch`
            # as a LOCAL for this whole function, making the module-level torch
            # unreachable at the is_available() call above (UnboundLocalError
            # -- and only on Linux, since the `and` short-circuits elsewhere)
            import torch._dynamo as _dynamo
            _dynamo.config.suppress_errors = True
            # jump-mode batch growth is ~8 shapes end to end, exactly at
            # dynamo's default recompile limit of 8 -- give it headroom so the
            # top rungs don't silently fall back to eager
            _dynamo.config.cache_size_limit = 24
            # DONATED BUFFERS OFF, so a second backward through the compiled trunk
            # is legal. AOTAutograd donates (frees-and-reuses) intermediate
            # buffers on the assumption each compiled backward runs exactly once,
            # and then HARD-RAISES on any backward with retain_graph=True or
            # create_graph=True through that graph:
            #   "This backward function was compiled with non-empty donated
            #    buffers which requires create_graph=False and retain_graph=False"
            # The choice is baked in when AOTAutograd traces, so it is set here,
            # before first forward. compile_policy 'auto' resolves OFF on native
            # Windows, so this path only runs on the cluster. Costs some
            # activation-memory reuse.
            import torch._functorch.config as _functorch_config
            _functorch_config.donated_buffer = False
            for name in trunk:
                mod = getattr(self.gfn_model, name, None)
                if isinstance(mod, torch.nn.Module):
                    mod.compile()  # default mode -- see docstring for why not reduce-overhead
            if step_mode:
                self.gfn_model.compile_step_kernels()
        except Exception as e:
            print(f"compile_policy: torch.compile unavailable here ({e}); continuing eager")
            return
        print(f"compile_policy: trunk {trunk} compiled (default mode, lazy on first forward)"
              + ("; fused _forward_kernel + _pb_net compiled as units (step mode) -- "
                 "verify it TOOK by the profiler's CompiledFunction count per step, "
                 "not by step time alone: suppress_errors makes a failed compile fall "
                 "back to eager silently" if step_mode else ""))

    def init_schedulers_optimizers(self):
        """
        (Re)build every optimizer from scratch. Called at startup and again
        at each stage transition (protocol.StageProtocol.advance): each stage
        optimizes a different loss surface, so Adam moments must not carry
        across the boundary.

        No LR scheduler objects here any more -- LRController (controller.py)
        sets every param group's LR directly, every tick (step_lr_schedule ->
        lr_controller.step -> _apply_lrs), so there is nothing left to build or
        step. init_policy_lrs/init_flow_lr below still matter for exactly the
        first train_step of a (re)build: it runs before step_lr_schedule's first
        call fires, so the optimizer needs a safe initial value to construct
        with, and the schedule's entry value is exactly that value.
        """
        # THE SCHEDULE'S ENTRY VALUE (segment 0's `to`, LRController.entry_scale),
        # not a warmup ratio. These values matter for exactly the first
        # train_step of a (re)build -- it runs before the controller's first
        # `step()` fires. 1.0 with no `lr_control` block.
        _ctrl = getattr(self, 'lr_controller', None)
        _burn = (float(_ctrl.entry_scale())
                 if _ctrl is not None and getattr(self.args, 'lr_control', None) is not None
                 else 1.0)
        init_flow_lr = self.args.lr_flow
        init_policy_lrs = {'fwd': self.args.lr_policy * _burn,
                           'bwd': self.args.lr_back * _burn,
                           'replay': self.args.lr_replay * _burn,
                           'fused': self.args.lr_fused * _burn}

        """
        Initialize Optimizers
        """

        def get_policy_params(gfn_model):
            plist = [{'params': gfn_model.t_model.parameters()},
                     {'params': gfn_model.s_model.parameters()},
                     {'params': gfn_model.forward_policy.parameters()},
                     {'params': gfn_model.backward_policy.parameters()},
                     ]
            if gfn_model.conditional:
                plist += [{'params': gfn_model.conditions_embedding_model.parameters()}]
                # flow_model gets its own optimizer (below) unconditionally now, so it's
                # deliberately NOT folded in here -- Z-head training needs to run at its
                # own LR/momentum, decoupled from whatever the policy optimizers are doing.

            return plist

        self.optimizers = {}
        weight_decay = self.args.weight_decay if self.args.use_weight_decay else 0
        # weight_decay_kind: 'l2' adds weight_decay x w to the gradient inside Adam (torch Adam), so its strength is
        # relative to the loss gradient and it reaches the Z head; 'decoupled' shrinks every policy weight by
        # lr x weight_decay per optimizer step (torch AdamW), and the Z head (flow_model) gets none: its level must
        # not be pulled toward zero.
        wd_kind = getattr(self.args, 'weight_decay_kind', 'l2')
        if wd_kind not in ('l2', 'decoupled'):
            raise ValueError(f"weight_decay_kind must be 'l2' or 'decoupled', got {wd_kind!r}")
        PolicyAdam = torch.optim.AdamW if wd_kind == 'decoupled' else torch.optim.Adam
        flow_weight_decay = 0.0 if wd_kind == 'decoupled' else weight_decay
        # FUSED ADAM ON CUDA. The default (foreach) path computes its bias
        # corrections in Python -- `1 - beta1 ** _get_value(step)` per parameter
        # tensor, and `_get_value` is `.item()` -- so it performs TWO
        # device->host synchronisations per parameter tensor per optimizer step
        # (~154 here), each one blocking the host until the device drains.
        # Measured 2026-08-19 by patching Tensor.item around a real run:
        # adam.py:755/758 was 70% of the Python-visible syncs. Keep the scale
        # honest, though -- that is ~1.3% of the ~11.6k aten::item calls the
        # torch.profiler window counted per step, so this removes a real
        # mechanism, not most of the cost.
        # NOT bit-identical to the foreach path, and adopted on that
        # understanding (user, 2026-08-19). CUDA only: `fused=True` raises on
        # CPU params, so a CPU run silently keeps the default path.
        # MXT_FUSED_ADAM=0 forces the old foreach path. Present so the change
        # is A/B-able end to end: an isolated timing of optimizer.step() cannot
        # show what removing a host sync buys, because it synchronises anyway --
        # the cost of a sync is the NEXT step's work not being queued yet.
        fused_ok = (str(getattr(self, 'device', 'cpu')).startswith('cuda')
                    and os.environ.get('MXT_FUSED_ADAM', '1') != '0')
        adam_kw = {'fused': True} if fused_ok else {}
        # optimizer (config_invariants.OPTIMIZER_KINDS): 'adam' (absent) is the path above; 'soap' puts the policy
        # groups of fwd / bwd / replay / fused on soap_optim.SOAP at the `soap` block's settings
        # (config_invariants.soap_settings, defaults = the toy ladder's recipe). The fused optimizer's Z head group
        # stays torch Adam inside it (precondition False: same group, same state, the LR controller's last-group
        # pin unchanged), and optimizers['flow'] stays torch Adam.
        from config_invariants import OPTIMIZER_KINDS, soap_settings
        opt_kind = getattr(self.args, 'optimizer', 'adam')
        if opt_kind not in OPTIMIZER_KINDS:
            raise ValueError(f"optimizer must be one of {OPTIMIZER_KINDS}, got {opt_kind!r}")
        soap_kw = soap_settings(getattr(self.args, 'soap', None))
        head_group = {}
        if opt_kind == 'adam':
            if soap_kw != soap_settings(None):
                raise ValueError('a soap block set away from its defaults under optimizer adam is read by nothing')
            print(f'optimizers: {PolicyAdam.__name__} fused={fused_ok} weight_decay={weight_decay} ({wd_kind})')
        else:
            if keeps_ema_copy(self):
                raise ValueError('optimizer soap is not ported to the conformer route')
            if self.args.use_weight_decay and wd_kind == 'l2':
                raise ValueError("optimizer soap has no L2 weight decay: use weight_decay_kind decoupled or "
                                 "use_weight_decay false")
            from soap_optim import SOAP

            def PolicyAdam(groups, lr, weight_decay=0.0, **_):
                return SOAP(groups, lr=lr, weight_decay=weight_decay, adam_kwargs=adam_kw, **soap_kw)
            head_group = {'precondition': False}
            print(f"optimizers: SOAP on the policy groups of fwd/bwd/replay/fused ("
                  + ', '.join(f'{k}={v}' for k, v in soap_kw.items())
                  + f", weight_decay={weight_decay} ({wd_kind})); torch Adam on the Z head (fused's last group "
                    f"and flow) fused={fused_ok}")
        # the turn-taking policy optimizers are identical up to their LR
        for mode in ('fwd', 'bwd', 'replay'):
            self.optimizers[mode] = PolicyAdam(get_policy_params(self.gfn_model), init_policy_lrs[mode],
                                               weight_decay=weight_decay, **adam_kw)
        # a fused stage fires fwd/bwd/replay in one backward(), so -- unlike the
        # turn-taking fwd/bwd/replay optimizers, which piggyback on optimizers['flow']
        # via step_loss's non-fused branch -- the flow (Z head) params must ride the
        # fused optimizer directly or they'd never get stepped on a fused step. They go
        # in as their OWN param group at init_flow_lr (not the policy's fused init LR),
        # and the fused schedulers below leave that group's LR flat, so Z keeps its
        # dedicated, decoupled learning rate rather than inheriting the policy warmup/
        # anneal. On a fused step where the fwd sub-loss (the only Z-training branch) is
        # skipped, these params simply get grad=None and Adam skips them -- no spurious
        # update.
        self.optimizers['fused'] = PolicyAdam(
            get_policy_params(self.gfn_model) + [{'params': self.gfn_model.flow_model.parameters(),
                                                  'lr': init_flow_lr, 'weight_decay': flow_weight_decay,
                                                  **head_group}],
            init_policy_lrs['fused'], weight_decay=weight_decay, **adam_kw)
        flow_params = self.gfn_model.flow_model.parameters()
        self.optimizers['flow'] = torch.optim.Adam(flow_params, init_flow_lr,
                                                   weight_decay=flow_weight_decay, **adam_kw)

        # The ray probe -- DIAGNOSTIC ONLY, and off unless a stage declares
        # `lr_sensor: {kind: ray}`. It reaches no learning rate: alpha* was
        # measured uncorrelated with the rate it steered (utils._RETIRED_KEYS
        # 'adaptive_lr'). It is retained so a future claim about it
        # can be measured, and it is not free -- about 4.8% of step time at
        # period 500 on `train_prior` -- so declaring it is a purchase.
        # Built over the same param list the fused optimizer's policy groups
        # cover and NOT the flow head (decision D26b): the Z head is LR-pinned
        # separately.
        sp_cfg = getattr(getattr(self.args, 'lr_control', None),
                         'ray_calibration', None)
        # ONE list, built once. `get_policy_params` is a local of this method,
        # so the probe cannot rebuild it later -- it snapshots policy params
        # only (decision D26b), which is what the probe is defined to measure.
        self._ray_param_cache = [
            p for g in get_policy_params(self.gfn_model) for p in g['params']]
        # ENABLED IS DERIVED, not configured. A stage declaring
        # `lr_sensor: {kind: ray}` IS the switch; a separate `ray_calibration.
        # enabled` was a second mechanism for the same decision, and the two could
        # disagree.
        #
        # Defaulting this to False on a missing key would silently kill the probe,
        # so it is computed from the protocol rather than read.
        # PERIOD AND n_sub MAY BE OVERRIDDEN PER STAGE, and the reason is a
        # measurement rather than a preference. The probe's ABSOLUTE cost is set
        # by n_sub x len(alphas) forward passes over one batch; its OVERHEAD is
        # that divided by the stage's step cost, and stages differ by more than
        # an order of magnitude. Measured on elj/mipcas: a calibration costs ~24
        # training steps on `train_prior`, whose bwd/dataset step runs no rollout
        # and no energy call (median 0.158 s) -- 4.8% at period 500, against the
        # 1.2% recorded for the same probe on the fused stage, whose steps are
        # ~20x more expensive. One global period cannot serve both.
        #
        # This method runs again at every stage transition, so `protocol.stage`
        # is the incoming stage and the override lands on the right one.
        stage_sensor = self.protocol.stage.lr_sensor or {}
        if stage_sensor.get('kind') != 'ray':
            stage_sensor = {}
        self.ray_cal = RayCalibration(
            self._ray_param_cache,
            alphas=tuple(getattr(sp_cfg, 'alphas', (0.0, 1.0, 2.0, 4.0, 8.0))),
            n_sub=int(stage_sensor.get('n_sub', getattr(sp_cfg, 'n_sub', 8))),
            period=int(stage_sensor.get('period', getattr(sp_cfg, 'period', 500))),
            enabled=bool(self._ray_askers()),
            log_grid=bool(getattr(sp_cfg, 'log_grid', False)),
            dual_score=bool(getattr(sp_cfg, 'dual_score', False)),
        )
        # THE LARDER -- what ray scores, replacing the replay draw. Rebuilt here
        # rather than once at init because this method is also what a stage
        # transition calls: the outgoing stage's batches were drawn under a
        # different branch set and loss mixture, so scoring a ray on them would
        # rate an objective the run has already left. Rebuilding drops them.
        #
        # Kept iff some stage asks for `ray`, so a sensorless run pays neither
        # the tee nor the host memory.
        #
        # DEPTH IS n_sub PLUS A SMALL MARGIN, not a multiple of it. It was
        # `4 * n_sub`, on the reasoning that headroom above n_sub "only buys
        # older data" -- which is true about the BENEFIT and says nothing about
        # the PRICE. The price is per ACTIVE BRANCH: phase 1 has one, a fused
        # crystal stage has three, each holding full trajectories and PyG graphs
        # for a batch of 1000. The margin exists only to cover records excluded
        # by the held-out rule (this step's own, and under gradient accumulation
        # the whole accumulation window), so a handful is enough and a multiple
        # is waste measured in gigabytes of host RAM.
        if self._ray_askers():
            n_sub = int(getattr(sp_cfg, 'n_sub', 8))
            depth = (int(getattr(sp_cfg, 'larder_depth', 0) or 0)
                     or n_sub + max(4, n_sub // 2))
            self.larder = Larder(depth=depth)
            self.larder_scorer = LarderScorer(self)
        else:
            self.larder = None
            self.larder_scorer = None
        # Weights of the composite the last optimizer step actually descended,
        # stashed by the step that formed them (fused_train_step, or the
        # single-branch dispatch in train_step). READ, never recomputed: the
        # fused loss folds an unavailable replay branch's share into bwd and
        # zeroes a force-refresh-only branch, and a reconstruction that missed
        # either would rate a direction nobody took.
        self._probe_weights = {}
        # Lowest step_ind whose batches fed the pending optimizer step -- the
        # current gradient-accumulation window, which is one step when nothing
        # is accumulating. Records at or after it are the step's OWN training
        # data and are held out of the ray.
        self._probe_exclude_from = int(getattr(self, 'step_ind', 0))
        self._probe_refusals_seen = set()
        # Announced HERE and not in LRController.__init__: the controller is built
        # before the calibrator exists, so it cannot describe its own sensor there.
        self.lr_controller.announce()

    def _refuse_mirrored_rows(self, batch, path, key):
        """Refuse a stored file whose Z'=1 rows the trainer would read as a different crystal.

        THE TRAINER NEVER READS `aunit_handedness`. Every crystal route scores with
        analyze(..., std_orientation=False) (MolecularCrystal.analyze_crystal_batch), and
        MolCrystalBuilding.pose_aunit applies the flag only under std_orientation=True;
        on the cluster routes init_blank_crystal_batch also overwrites it with +1. A row
        is therefore built from its stored molecule at +1. The crystal search scores with
        std_orientation=True, which mirrors the aligned molecule at -1, so a search row
        at -1 is a different crystal to the trainer: finite, plausible, wrong. Measured
        2026-09-30, trainer-read eLJ against the stored value on the -1 rows: a median
        ~280 raw units higher on 99% of the qm9_full_sep29 search rows, 820 to 1,020
        higher on every sampled -1 row of 14_1_elj.pt (sg 14).

        Z'>1 rows carrying -1 on some unit are counted and printed, NOT refused. Every
        Z'=2 prior on disk is acridine (sg 9 and 14), with -1 on ~74% of rows, and there
        the trainer's read sat a median 0.25 to 0.46 raw eLJ units from the search
        convention's (at most 3.4; 200 rows per sign pattern, 2026-09-30): for acridine
        the reflection the flag applies is nearly one of the molecule's own symmetries.
        That is the molecule's doing, not the trainer's, so a Z'>1 file of a molecule
        without such a symmetry is misread and passes here.

        Physical crystal energies only. The toy routes (is_crystal False) and the
        latent-scored ones (latent_energy) never place the molecule, and the toy priors
        on disk carry -1 on about half their rows.

        Called by each load site BEFORE anything scores the file, so a refused prior
        costs a torch.load rather than a whole-prior re-analysis.
        """
        ef = self.energy_function
        if not (getattr(ef, 'is_crystal', False) and not getattr(ef, 'latent_energy', False)):
            return
        zp1, zpn = mirrored_rows(batch)
        if len(zp1):
            n_zp1 = int((torch.as_tensor(batch.z_prime).detach().cpu().reshape(-1) <= 1).sum()) \
                if getattr(batch, 'z_prime', None) is not None else int(batch.num_graphs)
            raise ValueError(
                f"{key} {path}: {len(zp1)} of {n_zp1} Z'=1 rows carry aunit_handedness != +1 "
                f"(first: row {int(zp1[0])}). The trainer builds every crystal from the stored "
                f"molecule at handedness +1 and never reads the flag (analyze runs with "
                f"std_orientation=False), while the crystal search applies it, so each of these "
                f"rows would train as a different crystal from the one the file describes "
                f"(measured on search rows: trainer-read eLJ a median ~280 raw units above the "
                f"stored value). Re-describe the rows in the trainer's chart first: "
                f"{TRAINER_CHART_CONVERSION} refits the source molecule onto each row's "
                f"asymmetric unit by a proper rotation and sets handedness +1 (P-1, Z'=1). "
                f"Setting the flag to +1 is not a conversion: the search stores the molecule "
                f"mirrored on about a quarter of its rows.")
        if len(zpn):
            print(f"{key} {path}: {len(zpn)} of {int(batch.num_graphs)} rows are Z'>1 with "
                  f"aunit_handedness -1 on some asymmetric unit. NOT refused: the build ignores "
                  f"the flag there too, so each such unit is read as its +1 description of the "
                  f"stored atoms (see _refuse_mirrored_rows).", flush=True)

    def _score_prior_rows(self, prior, announce=True):
        """(energy [n], analysed batch) of a prior batch through the run's energy function: the init-time pass
        over prior_path, and (announce False) the row check of a cached pass (cfg:prior_scan_cache)."""
        if announce:
            print("Re-analyzing prior energies")
        prior = prior.to(self.device)
        # NO_GRAD, explicitly. keep_grads defaults False but that only DETACHES
        # the output -- it does not stop the graph being built, and fairchem's
        # _run_inference uses nullcontext (not no_grad) whenever direct_forces is
        # False, which is what this predictor sets. So without this the whole
        # ~176k-row scoring pass built an autograd graph nothing ever
        # differentiates, holding activations for the entire scan. That is the
        # pass whose MLIP chunk size collapsed to 144 on the uma arm.
        with torch.no_grad():
            energy, prior = self.energy_function.batched_analyze_crystal_batch(
                self._batch_latents(prior),
                prior,
                self.args.energy_config.temperature * torch.ones((prior.num_graphs), dtype=torch.float32,
                                                                 device=self.device),
                return_batch=True,
                internal_oom_recovery=True,
                # one-off pass over the whole prior dataset at init -- prefer the adaptive, self-healing chunked path over a hard crash, regardless of the training-time flag
            )
        return energy, prior

    def _prior_scan_from_cache(self, prior):
        """(energy, analysed batch) from the scan cache of prior_path, or None when there is none, its identity
        differs, or a re-score of prior_scan_cache.CHECK_ROWS rows of `prior` disagrees with it (the caller then
        scores every row and rewrites the cache). `prior` is the batch as loaded, before any scoring."""
        identity = prior_scan_cache.scan_identity(self.args, prior.num_graphs,
                                                  getattr(self.energy_function, 'lj_coeff', None))
        path = prior_scan_cache.cache_path(self.args.prior_path, identity)
        hit = prior_scan_cache.load(path, identity)
        if hit is None:
            return None
        energy, batch = hit
        if int(batch.num_graphs) != int(prior.num_graphs) or int(energy.numel()) != int(prior.num_graphs):
            print(f"prior scan cache: {path} holds {int(batch.num_graphs)} rows, the prior {int(prior.num_graphs)}; "
                  f"scoring the prior again")
            return None
        idx = prior_scan_cache.check_rows(prior.num_graphs)
        fresh, _ = self._score_prior_rows(prior.subsample_new_batch(idx), announce=False)
        ok, frac, med, mx = prior_scan_cache.agrees(energy.flatten()[idx], fresh)
        print(f"prior scan cache: {path}: {len(idx)} rows re-scored, {100 * frac:.2f}% differ by more than "
              f"{prior_scan_cache.ENERGY_TOL} (median |d| {med:.4g}, max {mx:.4g}) -> "
              f"{'using the cache' if ok else 'STALE, scoring the prior again'}")
        if not ok:
            return None
        # energy_config.implausible_energy_below is not in the cache identity (prior_scan_cache.SCREEN_KEYS): the
        # cached pass and a screened one give the same rows unless a row's physical energy is under the floor, which
        # the cached batch itself answers. A cache that cannot answer (no mol_energy on its rows) is not used.
        floor = getattr(self.energy_function, 'implausible_energy_below', None)
        if floor is not None:
            mol_energy = getattr(batch, 'mol_energy', None)
            n_under = None if mol_energy is None else int((torch.as_tensor(mol_energy).flatten() < floor).sum())
            if n_under is None or n_under > 0:
                print(f"prior scan cache: {path}: "
                      + ("its rows carry no mol_energy" if n_under is None else
                         f"{n_under} cached row(s) lie under energy_config.implausible_energy_below {floor:g}")
                      + " -> scoring the prior again under the screen")
                return None
        strip_lazy_sg_caches(batch)  # as init_prior_dataset does to the file's own batch: rebuilt by this code, not the writer's
        return energy.to(self.device), batch.to(self.device)

    ROW_LIST_KEYS = ('identifier', 'symmetry_operators')   # per-row Python lists a chunk drops before its device move
    REWARD_CACHE_CHECK_ROWS = 256

    @torch.no_grad()
    def _stored_reward_terms(self, batch, chunk: int = 8192, with_mol_energy: bool = False, rows=None, cids=None,
                             prior_path=None, with_store_terms: bool = False):
        """([n] seed energy, [n] log R at the run's temperature) of stored, scored rows, from their stored terms alone
        (prebuilt_sample_to_reward; MolecularCrystal.seed_energy_from), both float64 on the CPU. with_mol_energy adds a
        third, the ens_dict's [n] mol_energy (physical energy per molecule, unreferenced). with_store_terms adds a last,
        the [n, 4] float32 MolecularCrystal.store_terms_from of each row. rows: the rows to read, in this order (default
        every row); cids: their condition ids, attached for an energy reference to read.
        prior_path: `batch` is that pre-noised prior file's batch, and the result goes through the sidecar cache beside
        it (noised_prior.cache_path 'rewards'), keyed on the file, the rows, the condition ids, the temperature and the
        energy function's settings, clip and reference (and store_terms, when asked). A cached result is used only after
        a fresh scoring of REWARD_CACHE_CHECK_ROWS rows (random, plus the highest-energy rows, which the clip acts on)
        agrees with it."""
        if prior_path is None:
            return self._stored_reward_terms_fresh(batch, chunk, with_mol_energy, rows, cids, with_store_terms)
        import json
        from utils import _namespace_to_dict
        ef, T =self.energy_function, float(self.args.energy_config.temperature)
        n = int(batch.num_graphs) if rows is None else int(rows.numel())
        ref = getattr(ef, 'energy_reference', None)
        key = dict(file=noised_prior.file_identity(prior_path), n=n, mol=bool(with_mol_energy), T=T,
                   rows=None if rows is None else noised_prior.digest(torch.as_tensor(rows).long().cpu()),
                   cids=None if cids is None else noised_prior.digest(torch.as_tensor(cids).long().cpu()),
                   energy_function=str(self.args.energy_function),
                   energy_config=json.dumps(_namespace_to_dict(self.args.energy_config), sort_keys=True, default=str),
                   clip=getattr(ef, 'energy_clip', None), physical_clip=getattr(ef, 'physical_energy_clip', None),
                   reference=None if ref is None else noised_prior.digest(torch.as_tensor(ref).double()),
                   fd_chart=getattr(self, '_fd_chart_digest', None),
                   code=self._reward_code_digest(with_store_terms))
        if with_store_terms:
            key['store_terms'] = True
        side = noised_prior.cache_path(prior_path, 'rewards', key)
        hit = noised_prior.load_cache(side, key)
        if hit is not None:
            terms = hit['terms']
            # random rows (a new draw each launch), one share per (kind, split, space group, Z') stratum, and the
            # highest-energy rows, which the clip acts on
            idx = torch.randperm(n)[:min(n, self.REWARD_CACHE_CHECK_ROWS)]
            try:
                strat = torch.as_tensor(noised_prior.check_rows(batch, n=self.REWARD_CACHE_CHECK_ROWS)).long()
            except (AttributeError, KeyError, ValueError):     # no stratum tags on this batch: random and top rows only
                strat = torch.zeros(0, dtype=torch.long)
            if rows is not None:
                mark = torch.zeros(int(batch.num_graphs), dtype=torch.bool)
                mark[strat] = True
                strat = torch.nonzero(mark[torch.as_tensor(rows).long().cpu()]).flatten()
            top = torch.topk(terms[0].nan_to_num(-math.inf), min(n, 32)).indices
            idx = torch.unique(torch.cat([idx, strat, top]))
            sub_rows = idx if rows is None else torch.as_tensor(rows)[idx]
            fresh = self._stored_reward_terms_fresh(batch, chunk, with_mol_energy, sub_rows,
                                                    None if cids is None else torch.as_tensor(cids)[idx],
                                                    with_store_terms)
            if all(torch.allclose(f, c[idx], atol=1e-4, rtol=1e-5, equal_nan=True) for f, c in zip(fresh, terms)):
                print(f"reward cache: {n} rows read from {side} ({idx.numel()} rows re-scored and agree)", flush=True)
                return tuple(terms)
            print(f"reward cache {side}: {idx.numel()} re-scored rows disagree with the cache; recomputing every row",
                  flush=True)
        t0 = time()
        terms = self._stored_reward_terms_fresh(batch, chunk, with_mol_energy, rows, cids, with_store_terms)
        wrote = noised_prior.save_cache(side, key, terms=list(terms))
        print(f"reward cache: {n} rows scored in {time() - t0:.0f} s" + (f", written to {side}" if wrote else ''),
              flush=True)
        return terms

    #: the energy-function methods whose source _reward_code_digest hashes on every call, and with store terms
    REWARD_CODE = ('generator_energy', 'prebuilt_sample_to_reward', 'seed_energy_from', '_tempered_density')
    REWARD_CODE_TERMS = ('store_terms_from',)

    def _reward_code_digest(self, with_store_terms=False):
        """A digest of the source of the code that computes the cached values (REWARD_CODE: the reward path, with
        _tempered_density, which generator_energy calls; and REWARD_CODE_TERMS, the term columns, only when the cache
        holds them), so an edit to it misses the reward cache."""
        import hashlib
        import inspect
        ef, h = self.energy_function, hashlib.sha1()
        for name in self.REWARD_CODE + (self.REWARD_CODE_TERMS if with_store_terms else ()):
            fn = getattr(ef, name, None)
            try:
                h.update(inspect.getsource(fn).encode())
            except (TypeError, OSError):
                h.update(repr(fn).encode())
        return h.hexdigest()[:16]

    @torch.no_grad()
    def _stored_reward_terms_fresh(self, batch, chunk, with_mol_energy, rows, cids, with_store_terms=False):
        """_stored_reward_terms computed row by row, chunk by chunk. Each chunk drops ROW_LIST_KEYS before its device
        move: torch_geometric's move walks a Python list element by element, and the reward reads neither list."""
        ef, T = self.energy_function, float(self.args.energy_config.temperature)
        seed, log_r, mol, store_terms = [], [], [], []
        n = int(batch.num_graphs) if rows is None else int(rows.numel())
        for lo in range(0, n, chunk):
            at = (torch.arange(lo, min(lo + chunk, n)) if rows is None else rows[lo:lo + chunk]).to(batch.ptr.device)
            sub = batch.subsample_new_batch(at)
            for k in self.ROW_LIST_KEYS:
                if k in sub.keys() and isinstance(sub[k], (list, tuple)):
                    del sub[k]
            sub = sub.to(self.device)
            if cids is not None:
                sub.add_graph_attr(cids[lo:lo + chunk].to(sub.ptr.device), 'condition_id')
            lr, ens = ef.prebuilt_sample_to_reward(sub, T, return_ens_dict=True)
            seed.append(ef.seed_energy_from(ens).double().flatten().cpu())
            log_r.append(lr.double().flatten().cpu())
            if with_mol_energy:
                mol.append(torch.as_tensor(ens['mol_energy']).double().flatten().cpu())
            if with_store_terms:
                store_terms.append(ef.store_terms_from(ens))
        out = (torch.cat(seed), torch.cat(log_r)) + ((torch.cat(mol),) if with_mol_energy else ())
        return out + ((torch.cat(store_terms),) if with_store_terms else ())

    @torch.no_grad()
    def _fd_chart_points(self, batch):
        """crystal_coordinates 'fd': ([n] bool has a chart point, [n, data_ndim] chart rows s, zero where none, [n] log
        reference density on s, zero where none) of the crystals of a stored batch, canonicalised through the chart of
        each row's (space group, molecule radius): noised_prior.fd_chart_points, shared with the prior builder, its
        canonicalisation on the run's device."""
        return noised_prior.fd_chart_points(self.energy_function, batch, device=self.device)

    def _fd_chart_points_cached(self, batch, prior_path):
        """_fd_chart_points of a whole pre-noised prior file's batch, through the sidecar cache beside `prior_path`
        (noised_prior.cache_path 'fdchart', keyed on the file's size (not its mtime: a copy keeps the cache), its row count and this
        run's FD layout). A cached result is used only after a fresh conversion of noised_prior.FD_CACHE_CHECK_ROWS
        rows agrees with it; a disagreement (the chart code changed) recomputes and rewrites. Sets
        self._fd_chart_digest, the digest of those rows' chart points, which the metric bank's cache keys on."""
        ef = self.energy_function
        n = int(batch.num_graphs)
        key = dict(file=noised_prior.file_identity(prior_path), rows=n, data_ndim=int(ef.data_ndim),
                   space_groups=[int(g) for g in getattr(ef.fd_layout, 'groups', [])] or None)
        side = noised_prior.cache_path(prior_path, 'fdchart', key)
        idx = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:min(n, noised_prior.FD_CACHE_CHECK_ROWS)]
        hit = noised_prior.load_cache(side, key)
        if hit is not None:
            ok, state, log_ref = hit['ok'], hit['state'], hit['log_ref']
            ok2, s2, lr2 = self._fd_chart_points(batch.subsample_new_batch(idx.to(batch.ptr.device)))
            if not (torch.equal(ok2, ok[idx]) and torch.allclose(s2, state[idx], atol=1e-5)
                    and torch.allclose(lr2, log_ref[idx], atol=1e-4, rtol=1e-5)):
                print(f"fd cache {side}: {len(idx)} re-converted rows disagree with the cache (the chart code "
                      f"changed?); recomputing every row", flush=True)
                hit = None
            else:
                print(f"fd cache: chart points of {n} rows read from {side} ({len(idx)} rows re-converted and "
                      f"agree)", flush=True)
        if hit is None:
            t0 = time()
            ok, state, log_ref = self._fd_chart_points(batch)
            wrote = noised_prior.save_cache(side, key, ok=ok, state=state, log_ref=log_ref)
            print(f"fd cache: chart points of {n} rows converted in {time() - t0:.0f} s"
                  + (f", written to {side}" if wrote else ''), flush=True)
        self._fd_chart_digest = noised_prior.digest(ok[idx], state[idx])
        return ok, state, log_ref

    def _attach_fd_reference(self, batch, points=None):
        """crystal_coordinates 'fd': each stored row's log reference density on the FD chart (what generator_energy's
        Jacobian reads, `fd_log_reference`, otherwise set only when a crystal is built from FD rows) and its chart
        row (`fd_state`, read by _batch_latents), attached as row attributes so they ride with every draw. Returns [n] bool: the rows that have an FD chart point (a row
        that does not canonicalise, or whose canonical cell is outside the length box, has none and must be
        dropped; its reference is set to 0). `points`: _fd_chart_points' result when the caller already has it."""
        ok, state, log_ref = self._fd_chart_points(batch) if points is None else points
        batch.add_graph_attr(log_ref.to(batch.ptr.device), 'fd_log_reference')
        # the chart rows themselves, which _batch_latents reads instead of canonicalising every draw again
        batch.add_graph_attr(state.to(batch.ptr.device), 'fd_state')
        return ok

    def _load_noised_prior(self, prior, manifest):
        """(energy [n], batch) of a pre-noised prior file (data_processing/build_noised_prior.py) without scoring it:
        1. its identity (noised_prior.identity: the energy function, analysis settings, chart, eLJ coefficient) must
           equal this run's, else it raises;
        2. a stratified sample of cfg:noised_prior.check_rows rows is scored afresh and must match the stored terms
           (noised_prior.compare_terms), else it raises;
        3. the rows kept for training are the training split's rows of cfg:noised_prior.train_kinds inside the packing
           window and within window_kT x T of their condition's floor (noised_prior.select_rows). The held-out anchor
           groups and the clean training anchors under the same windows are kept apart as prior_heldout_batch and
           prior_anchor_batch, read only by density_readouts.
        energy is -T log R from the stored terms, the quantity _score_prior_rows returns."""
        ef, T = self.energy_function, float(self.args.energy_config.temperature)
        s = noised_prior.settings(self.args)
        self._noised_prior_settings = s   # read by the MLE draw (live_kernel)
        if int(manifest.get('format_version', -1)) != noised_prior.FORMAT_VERSION:
            raise ValueError(f"pre-noised prior {self.args.prior_path}: format_version "
                             f"{manifest.get('format_version')!r}, this code reads {noised_prior.FORMAT_VERSION}")
        bad = noised_prior.identity_mismatch(manifest['identity'], noised_prior.identity(self.args, ef))
        if bad:
            raise ValueError(f"pre-noised prior {self.args.prior_path} was scored under another energy definition; "
                             f"rebuild it for this run. Differences: " + '; '.join(bad)
                             + noised_prior.restamp_hint(manifest['identity'], noised_prior.identity(self.args, ef),
                                                         self.args.prior_path))

        fd_ok = None
        if getattr(ef, 'crystal_coordinates', 'latent') == 'fd':
            fd_ok = self._attach_fd_reference(prior, self._fd_chart_points_cached(prior, self.args.prior_path))
            print(f"pre-noised prior: FD chart points for {int(fd_ok.sum())} of {fd_ok.numel()} rows "
                  f"(rows without one are dropped)", flush=True)
        idx = noised_prior.check_rows(prior, s['check_rows'], seed=int(self.args.seed))
        if fd_ok is not None:
            idx = idx[fd_ok[torch.as_tensor(idx)].numpy()]
        stored = prior.subsample_new_batch(torch.as_tensor(idx, device=prior.ptr.device))
        _, fresh = self._score_prior_rows(stored, announce=False)
        ratio, worst, per_term = noised_prior.compare_terms(stored, fresh, self.args.energy_function)
        print(f"pre-noised prior: {len(idx)} rows re-scored (stratified by kind, split, space group, Z'); worst miss "
              f"{worst:.3g} ({ratio:.2f} x the tolerance {noised_prior.ABS_TOL} + {noised_prior.REL_TOL} |x|); per "
              f"term " + ', '.join(f"{k} {v:.3g}" for k, v in per_term.items()), flush=True)
        if not ratio <= 1.0:
            raise ValueError(f"pre-noised prior {self.args.prior_path}: a stored row does not re-score to its stored "
                             f"terms (worst miss {worst:.3g}): the file is stale or was built by other code")

        seed_e, log_r = self._stored_reward_terms(prior, prior_path=getattr(self.args, 'prior_path', None))
        if fd_ok is not None:
            log_r = torch.where(fd_ok, log_r, torch.full_like(log_r, float('nan')))
        kinds, splits = noised_prior.tag(prior, 'noised_kind'), noised_prior.tag(prior, 'noised_split')
        packing = torch.as_tensor(prior.packing_coeff).reshape(-1).double().cpu()
        groups = noised_prior.condition_groups(prior)
        window_e = noised_prior.window_energy(
            seed_e, kinds, groups, getattr(prior, 'basin_id', None), manifest, by=s['window_by'],
            parents=noised_prior.tag(prior, 'noised_parent') if s['window_by'] == 'parent' else None)
        self._noised_prior_manifest = manifest   # read by the kernel readouts' fresh gap (_kernel_readouts)
        masks, floor = noised_prior.select_rows(seed_e, packing, kinds, splits, groups, T, s, window_e=window_e)
        if self.store_settings() is not None:
            return self._store_take_rows(prior, manifest, seed_e, log_r, kinds, splits, groups, fd_ok, masks, floor)
        keep = masks['train'] & torch.isfinite(log_r)
        if s['live_kernel'] == 'physical':
            keep = self._physical_kernel_parents(prior, manifest, kinds, fd_ok, keep)
        n_groups = int(groups.max()) + 1
        kept_per = torch.bincount(groups[keep], minlength=n_groups)
        dev = prior.ptr.device
        pick = lambda m: prior.subsample_new_batch(torch.nonzero(m).flatten().to(dev)) if bool(m.any()) else None
        self.prior_is_prenoised = True   # the prior buffer is these rows: _prior_is_static
        self.prior_heldout_batch = pick(masks['heldout'] & torch.isfinite(log_r))
        self.prior_anchor_batch = pick(masks['anchors'] & torch.isfinite(log_r))
        # the prior buffer's seed: every scored training row, so the build's children carry into the buffer-fed
        # stages whatever train_kinds the MLE draw reads (init_prior_buffer_source)
        buf = masks['buffer'] & torch.isfinite(log_r)
        n_buf = int(buf.sum())
        # rows equal to the MLE set's need no second copy: the buffer then seeds from prior_dataset itself
        self._prior_buffer_rows = None if bool((buf == keep).all()) else pick(buf)
        print(f"pre-noised prior: {int(prior.num_graphs)} rows ({int((kinds == noised_prior.KIND_ANCHOR).sum())} "
              f"anchors, {int((kinds == noised_prior.KIND_CHILD).sum())} children; built K {manifest.get('k')} "
              + (f"basin-kernel children ({manifest.get('basin_kernel')}, windowed by their basin)"
                 if manifest.get('child_kernel') == 'basin' else
                 f"{manifest.get('child_kernel', 'iso')} kick at 10^U({manifest.get('log_lo')}, "
                 f"{manifest.get('log_hi')}) ({manifest.get('kick_units', 'latent')})")
              + f" and T {manifest.get('temperature')}); "
              f"training on {int(keep.sum())} rows of kinds {list(s['train_kinds'])} within {s['window_kT']} kT "
              f"(T {T:g}) of their condition floor and packing {s['packing_window']}; held-out anchor-group rows "
              f"{int(masks['heldout'].sum())}, clean training anchors {int(masks['anchors'].sum())}; conditions "
              f"{n_groups}, with no training row {int((kept_per == 0).sum())}, rows per condition min "
              f"{int(kept_per.min())} median {float(kept_per.float().median()):.0f} max {int(kept_per.max())}; "
              f"prior buffer seed {n_buf} scored training rows (anchors and children)",
              flush=True)
        if not bool(keep.any()):
            raise ValueError("pre-noised prior: no row survives the load-time selection")
        batch = prior.subsample_new_batch(torch.nonzero(keep).flatten().to(dev))
        if s['live_kernel'] == 'chart':
            if fd_ok is None:
                raise ValueError("noised_prior.live_kernel 'chart' needs energy_config.crystal_coordinates 'fd'")
            # each kept row's parent anchor's chart point, the centre of its fresh kick (_chart_kernel_table)
            kept = torch.nonzero(keep).flatten()
            parents = noised_prior.tag(prior, 'noised_parent')[kept]
            if bool((kinds[parents] != noised_prior.KIND_ANCHOR).any()):
                raise ValueError("noised_prior.live_kernel 'chart': a kept row's noised_parent is not an anchor")
            state = torch.as_tensor(prior.fd_state).float().cpu()
            own = state[kept]
            self._chart_center = torch.where(fd_ok[parents][:, None], state[parents], own)
            self._chart_center_rows = noised_prior.digest(own)
        energy = (-log_r[keep] * T).float()
        return energy.to(self.device), batch.to(self.device)

    # the manifest entries recorded under data/ for a pre-noised prior (manifest key -> data/ key)
    NOISED_PRIOR_RECORD = (('k', 'data/prior_noised_k'), ('log_lo', 'data/prior_noised_log_lo'),
                           ('log_hi', 'data/prior_noised_log_hi'),
                           ('window_kT_target', 'data/prior_noised_window_kT_target'),
                           ('temperature', 'data/prior_noised_build_T'))

    def _noised_prior_record(self, manifest):
        """The data/ keys publish_data_set_sizes records for prior_path: data/prior_prenoised 1 when the file carries
        noised_prior.MANIFEST_KEY (manifest not None), else 0; for a build, the manifest entries of NOISED_PRIOR_RECORD
        it holds. cfg:noised_prior is read through noised_prior.settings for every prior, so an unknown key raises on
        either kind; on a prior that is not a build a present block prints that it is inert. A build whose manifest
        temperature differs from energy_config.temperature prints a warning. live_kernel 'physical' on a prior that is
        not a build raises: _load_noised_prior would never run, and MLE would train on the stored rows with no kick.
        So does train_molecules: the prior's rows would not be cut to the chosen molecules."""
        s = noised_prior.settings(self.args)
        if manifest is None:
            if s['live_kernel'] == 'physical':
                raise ValueError(f"noised_prior.live_kernel 'physical' needs a pre-noised prior: {self.args.prior_path} "
                                 f"has no noised manifest, so no draw would be kicked")
            if s['train_molecules'] is not None:
                raise ValueError(f"noised_prior.train_molecules needs a pre-noised prior: {self.args.prior_path} has "
                                 f"no noised manifest, so its rows would not be cut to the chosen molecules")
            if getattr(self.args, 'noised_prior', None) is not None:
                print("noised_prior block inert: prior_path is not a pre-noised build", flush=True)
            return {'data/prior_prenoised': 0}
        record = {'data/prior_prenoised': 1}
        for key, name in self.NOISED_PRIOR_RECORD:
            if manifest.get(key) is not None:
                record[name] = manifest[key] if isinstance(manifest[key], int) else float(manifest[key])
        T, build_T = float(self.args.energy_config.temperature), manifest.get('temperature')
        if build_T is not None and abs(float(build_T) - T) > 1e-9 * max(1.0, abs(T)):
            print(f"WARNING: pre-noised prior {self.args.prior_path} was built at T {float(build_T):g} (its noise "
                  f"radius calibrated to {manifest.get('window_kT_target')} kT there); this run's "
                  f"energy_config.temperature is {T:g}", flush=True)
        return record

    def init_prior_dataset(self):

        # a store file (store_file.py, data_processing/net_to_store.py): rows in the row store's own layout, read with
        # no per-row crystal build and no full re-score (_load_store_file), memory-mapped so its row columns are read
        # as they are touched. Any other prior is loaded as before
        prior_data = store_file.load(self.args.prior_path)
        store_rows = store_file.is_store_file(prior_data)
        if not store_rows:
            prior_data = torch.load(self.args.prior_path, weights_only=False)
        prior = self._store_file_templates(prior_data) if store_rows else prior_data['equalized_prior']
        if not store_rows:
            self._refuse_mirrored_rows(prior, self.args.prior_path, 'prior_path')
            prior = self.subset_training_molecules(prior, 'prior_path')
        # the exp6 route's SMILES charges, for every condition molecule, before any row is scored: a molecule without
        # them raises here, all listed (MolecularCrystal.check_exp6_smiles); init_identifiers checks any further source
        check_exp6 = getattr(self.energy_function, 'check_exp6_smiles', None)
        if check_exp6 is not None:
            check_exp6([getattr(getattr(self, name, None), 'batch', None)
                        for name in ('mol_dataset', 'test_mol_dataset')] + [prior])
        if store_rows:
            prior = prior_data
        else:
            prior['smiles'] = None
        # identifier is NOT wiped (unlike smiles) -- init_identifiers() needs it
        # to build the mol_id registry, and since backward training draws
        # directly from this prior_dataset, an identifier-less prior can never
        # be matched back to the right condition_id (see init_identifiers()'s
        # docstring)
        # A pickled .pt file may carry stale/differently-shaped versions of the
        # lazily-built space-group caches (e.g. from an older codebase or a
        # dataset covering fewer space groups). Strip them so they rebuild fresh
        # and consistent with every other batch in this run. See
        # buffer.strip_lazy_sg_caches for details.
        if not store_rows:
            strip_lazy_sg_caches(prior)
        if 'thermal_scaling_factor' in prior_data:
            # SILENT UNIT CHANGE, be loud about it: the dataset's ELJ->UMA thermal
            # calibration REPLACES the config's lj_coeff for the whole run, so every
            # energy is scaled by this factor and the effective sampling temperature
            # is energy_config.temperature / factor (mipcas elj: 0.3636 -> kT 2.5
            # reads as ~6.9 in raw elj units). Toy priors don't carry the key, so
            # toy runs keep the config value -- a systematic toy-vs-physical unit
            # difference. Applied BEFORE the re-analysis pass below so every
            # generator_energy call this run, init included, uses one coefficient
            # (it used to apply after, leaving the re-analyzed gfn_energy stamps in
            # config units).
            # ⚠ ELJ ONLY, and fatal otherwise. The coefficient used to be applied
            # by the consumer, in a branch covering SIX energy functions
            # (lj/qlj/elj/silu/uma/mace). It now rides on the data and is applied
            # inside compute_eLJ_energy -- which exists on the eLJ route ALONE.
            # So on the other five a non-unit factor assigned here would reach
            # nothing at all: silently dropped, finite, plausible, wrong.
            #
            # Raising rather than restoring the multiply is deliberate. The
            # factor is definitionally an eLJ->UMA unit conversion
            # (calibrate_qm9_energy forms it as uma/elj), so applying it to an
            # energy already in UMA units would be wrong twice over. A non-unit
            # value on those routes is a malformed prior, not a missing feature.
            # Today every non-elj prior on disk carries 1.0 -- collate_prior.py
            # hard-codes en_scaling_factor = 1 for uma/mace -- so this raises on
            # nothing that currently exists, and catches the day that changes.
            _tsf = float(prior_data['thermal_scaling_factor'])
            if self.args.energy_function != 'elj' and abs(_tsf - 1.0) > 1e-9:
                raise ValueError(
                    f"prior carries thermal_scaling_factor={_tsf!r} but "
                    f"energy_function is {self.args.energy_function!r}. The "
                    f"coefficient is applied inside compute_eLJ_energy and "
                    f"reaches NO other route, so this value would be silently "
                    f"discarded and the run would train at the wrong effective "
                    f"temperature. Rebuild the prior with a unit factor, or run "
                    f"this prior on the elj route.")
            self.energy_function.lj_coeff = _tsf
        # a pre-noised prior (data_processing/build_noised_prior.py) is read from its stored terms behind a sampled
        # check, and filtered (_load_noised_prior); any other prior is scored here, as always
        noised_manifest = None if store_rows else prior_data.get(noised_prior.MANIFEST_KEY)
        self.prior_data_record = ({'data/prior_prenoised': 0, 'data/prior_store_file': 1} if store_rows
                                  else self._noised_prior_record(noised_manifest))
        if True:  # not hasattr(prior, self.args.energy_function):
            # cfg:prior_scan_cache -- reuse an earlier launch's pass when its identity matches and a
            # sample of rows re-scores to the cached energies (prior_scan_cache.py); otherwise score
            # every row, as always, and write the cache for the next launch.
            use_scan_cache = (bool(getattr(self.args, 'prior_scan_cache', False)) and noised_manifest is None
                              and not store_rows)
            cached_scan = self._prior_scan_from_cache(prior) if use_scan_cache else None
            if store_rows:
                energy, prior = self._load_store_file(prior_data)
                self._load_test_crystals()
            elif noised_manifest is not None:
                energy, prior = self._load_noised_prior(prior, noised_manifest)
            elif cached_scan is not None:
                energy, prior = cached_scan
            else:
                energy, prior = self._score_prior_rows(prior)
                if use_scan_cache:
                    identity = prior_scan_cache.scan_identity(self.args, prior.num_graphs,
                                                              getattr(self.energy_function, 'lj_coeff', None))
                    path = prior_scan_cache.cache_path(self.args.prior_path, identity)
                    if prior_scan_cache.save(path, identity, energy, prior):
                        print(f"prior scan cache: wrote {path}")

            # ARM THE SOFT ENERGY CLIP, from the distribution just measured.
            # `set_reward_clip` has had ZERO callers since it was written, so
            # `energy_clip` stayed None on every run and `reward_range` was an
            # inert knob -- the compression branch in generator_energy never
            # executed and log R was unbounded below. Recorded 2026-07-24,
            # re-verified 2026-07-30, still live until now.
            #
            # HERE, and after the pass rather than before it: the clip is derived
            # FROM the unclipped prior distribution (energy_clip =
            # reward_range * T + min(energy)), so measuring it through an
            # already-clipped scorer would define the threshold in terms of
            # itself. The prior's own stored energies are therefore unclipped,
            # which is correct -- they are the reference the clip is set against.
            #
            # reward = -energy / temperature (see MolecularCrystal.energy), so
            # the rewards this wants are just the negated, temperature-scaled
            # energies of the rows it has in hand.
            if getattr(self.energy_function, 'reward_range', None) is not None:
                _T = float(self.args.energy_config.temperature)
                _rewards = (-energy.detach().float().flatten() / _T)
                _rewards = _rewards[torch.isfinite(_rewards)]
                if _rewards.numel():
                    self.energy_function.set_reward_clip(_rewards.tolist())
                    # ⚠ REPORT THE OUTLIER EXPOSURE. set_reward_clip takes
                    # max(rewards) = -min(energy)/T, so the clip -- and with it
                    # the TARGET -- is pinned by a single extreme-value row out of
                    # ~1.6e5. One spuriously low prior energy drags the clip down
                    # and silently compresses the whole distribution, and
                    # "no spurious low energies" was FALSIFIED on this codebase.
                    # The gap between the min and the 0.1st percentile is the
                    # exposure: a few kT is the ordinary tail, a large gap means
                    # one row is setting the target for the run.
                    _q = quantile_any_size(_rewards.double(), 0.999).item()   # > 2^24 rows on a multi-group prior
                    _mx = float(_rewards.max())
                    _gap = _mx - _q
                    print(f"energy clip armed: reward_range "
                          f"{self.energy_function.reward_range} -> energy_clip "
                          f"{self.energy_function.energy_clip:.4g} "
                          f"(reward_clip {self.energy_function.reward_clip:.4g}); "
                          f"energies above the clip are log-compressed, not truncated")
                    print(f"energy clip pinned by max reward {_mx:.3f} over "
                          f"{_rewards.numel()} rows; p99.9 is {_q:.3f}, gap "
                          f"{_gap:.3f} (clip moved {_gap * _T:.2f} energy units "
                          f"by the single best row)")
                    # RAISE, don't warn. A low-energy outlier is a data-integrity
                    # failure in its own right -- spurious low energies are a
                    # MEASURED behaviour of this codebase, not a hypothetical --
                    # and it must never reach a production run. The bar is tied
                    # to the knob that defines the clip rather than to the level:
                    # the best row may not move the clip by more than a tenth of
                    # the reward_range window it is measured against.
                    _bar = 0.1 * float(self.energy_function.reward_range)
                    # A store file pools many molecules: the most strongly bound molecule's floor sits apart from the
                    # pooled 99.9th percentile by construction (store_dec04, exp-6: a zwitterion's rows reach -342
                    # kJ/mol against a pooled 0.1st percentile of -108), and every stored row is already cut to
                    # within window_kT of its own condition's floor at build and at load, which bounds a lone
                    # spurious low row. Reported, not refused, on that route.
                    if _gap > _bar and store_rows:
                        print(f"prior energy spread (store file, reported, not refused): the best row sits "
                              f"{_gap:.3f} reward units beyond the pooled 99.9th percentile (bar {_bar:.3f} "
                              f"on a single-system prior); each stored row is within window_kT of its own "
                              f"condition's floor", flush=True)
                    elif _gap > _bar:
                        raise ValueError(
                            f"prior energy outlier: the single best row sits "
                            f"{_gap:.3f} reward units ({_gap * _T:.2f} energy units) "
                            f"beyond the 99.9th percentile of {_rewards.numel()} rows, "
                            f"past the bar of {_bar:.3f} (0.1 * reward_range).\n"
                            f"set_reward_clip pins energy_clip on max(reward) = "
                            f"-min(energy)/T, so this ONE row is setting the clip -- "
                            f"and therefore the target -- for the whole run.\n"
                            f"Inspect the prior before training: a spurious low "
                            f"energy (an MLIP returning zeros, a clashing structure "
                            f"scoring below the true minimum) reads exactly like this.")
                else:
                    print("energy clip NOT armed: no finite prior rewards to "
                          "measure the range against")

            # HAND THE CARD BACK BEFORE TRAINING STARTS. This pass is the largest
            # allocation the process ever makes -- the whole prior scored through the
            # MLIP at supercell_size 10 -- and its blocks are shaped like supercell
            # neighbour lists, which a T-step MLP rollout can never reuse. They are
            # not leaked (the allocator holds them as free), but cuda_memory_fraction
            # is a HARD cap (set_per_process_memory_fraction, init above), so cached
            # blocks the run cannot reuse still count against it and the first large
            # training allocation can OOM behind them.
            #
            # ONE SHOT, HERE, deliberately: the same cleanup inside
            # batched_analyze_crystal_batch is commented out because that function runs
            # every training step on the uma/mace route, where empty_cache() costs a
            # device sync per call. At init it costs milliseconds, once.
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()

        # D33: confirm the tabulated dead latent rows still match what the crystal build
        # actually discards, now that a real batch with physical cell parameters exists.
        # Must run on real structures: a degenerate batch (a == b) cannot reveal the
        # tetragonal length constraint and would misreport a live row as dead.
        self._verify_dead_latent_rows(prior)

        self.prior_dataset = CrystalBuffer(prior,
                                           device=self.buffer_device,
                                           **self._buffer_kwargs(),
                                           **Modeller._store_buffer_kwargs(self),
                                           y_fn=self._buffer_y_fn(),
                                           exclude_keys=BULKY_ATTR_EXCLUDE_KEYS,
                                           )
        self.init_prior_buffer_source()

    def init_prior_buffer_source(self):
        """A pre-noised prior's buffer seed (_load_noised_prior's `buffer` rows: every scored training row, anchors
        and children) as a dataset built like prior_dataset, read by _prior_buffer_seed_source. Any other prior has
        none, and the buffer seeds from prior_dataset as before.

        Held on the CPU whatever buffer_device is: it is a seed source only, and both readers
        (_store_seed, the prior-buffer seed generator) move each chunk to self.device themselves. On the GPU it was a
        second resident copy of every training row beside prior_dataset (pool8sg4_nov20, 2026-11-20: ~4x P-1's rows)."""
        rows = getattr(self, '_prior_buffer_rows', None)
        self._prior_buffer_rows = None
        self.prior_buffer_source = None if rows is None else CrystalBuffer(
            rows, device='cpu', **self._buffer_kwargs(), y_fn=self._buffer_y_fn(),
            exclude_keys=BULKY_ATTR_EXCLUDE_KEYS)

    def _prior_buffer_seed_source(self):
        """The dataset the prior buffer and the row store seed from: prior_buffer_source on a pre-noised prior (its
        scored training rows, whatever noised_prior.train_kinds the MLE draw reads), else prior_dataset."""
        src = getattr(self, 'prior_buffer_source', None)
        return src if src is not None else self.prior_dataset

    @staticmethod
    def _load_condition_file(path):
        """Condition sets are saved as {'prior': batch} (see generate_toy_prior);
        unwrap to the batch. Shared by molecules_path and test_molecules_path -- the
        test branch used to hand the raw dict to CrystalBuffer, which fails on
        data.max_z_prime, so test_molecules_path could never load."""
        data = torch.load(path, weights_only=False)
        if isinstance(data, dict):
            for key, value in data.items():
                if key == 'prior':
                    return value
        return data

    def subset_training_molecules(self, batch, what):
        """The rows of a training-molecule file (`what`: 'molecules_path' or 'prior_path') this run keeps. The prior's
        batch is returned whole: on a pre-noised prior noised_parent holds file row indices, so _store_take_rows cuts
        it by mask instead. With cfg:noised_prior.train_molecules N (null: every row), the molecules_path rows of the N
        molecules with the lowest (molecule_u, identifier) (data_processing/molecule_subset.py::lowest_molecules),
        whose identifiers are kept in self._train_molecule_set for that mask. Raises when N is set without
        buffers.store enabled, or exceeds the molecules of molecules_path. inn_modeller.py's --molecule_fraction keeps
        a nested subset of the molecules, from both files alike."""
        if what != 'molecules_path':
            return batch
        self._train_molecule_set = None
        n_mol = noised_prior.settings(self.args)['train_molecules']
        if n_mol is None:
            return batch
        if Modeller.store_settings(self) is None:
            raise ValueError(f"noised_prior.train_molecules {n_mol} is read on the store route only: buffers.store is "
                             f"not enabled")
        from data_processing.molecule_subset import lowest_molecules
        ids = [str(m) for m in batch.identifier]
        try:
            kept = frozenset(lowest_molecules(ids, n_mol))
        except ValueError as e:
            raise ValueError(f"noised_prior.train_molecules {n_mol}: {self.args.molecules_path}: {e}") from None
        rows = [i for i, m in enumerate(ids) if m in kept]
        print(f"training molecules (noised_prior.train_molecules): {n_mol} of {len(set(ids))} molecules of "
              f"molecules_path, the lowest molecule_u; {len(rows)} of {len(ids)} rows kept; the prior's rows are cut "
              f"to them at load", flush=True)
        self._train_molecule_set = kept
        return batch.subsample_new_batch(rows)

    def _train_molecule_rows(self, prior):
        """[n] bool over the prior file's rows: the rows of the molecules cfg:noised_prior.train_molecules keeps
        (subset_training_molecules), or None when the key is null."""
        n_mol = self._noised_prior_settings.get('train_molecules')
        if n_mol is None:
            return None
        kept = getattr(self, '_train_molecule_set', None)
        if kept is None or len(kept) != n_mol:
            raise ValueError(f"noised_prior.train_molecules {n_mol}: the molecules_path hook "
                             f"(subset_training_molecules) chose {None if kept is None else len(kept)} molecules")
        return noised_prior.molecule_rows(prior, kept)

    def init_mol_dataset(self):
        mols = self._load_condition_file(self.args.molecules_path)
        self._refuse_mirrored_rows(mols, self.args.molecules_path, 'molecules_path')
        self.mol_dataset = CrystalBuffer(self.subset_training_molecules(mols, 'molecules_path'),
                                         device=self.buffer_device,
                                         **self._buffer_kwargs(),
                                         **Modeller._store_buffer_kwargs(self),
                                         exclude_keys=BULKY_ATTR_EXCLUDE_KEYS)

        if self.args.test_molecules_path is not None:
            test_mols = self._load_condition_file(self.args.test_molecules_path)
            self._refuse_mirrored_rows(test_mols, self.args.test_molecules_path, 'test_molecules_path')
            self.test_mol_dataset = CrystalBuffer(test_mols,
                                                  device=self.buffer_device,
                                                  **self._buffer_kwargs(),
                                                  **Modeller._store_buffer_kwargs(self),
                                                  exclude_keys=BULKY_ATTR_EXCLUDE_KEYS)
        else:
            self.test_mol_dataset = None

    def init_identifiers(self):
        """
        Assigns every distinct crystal_batch.identifier (a molecule for
        physical runs, or a standalone condition for toy runs) a stable
        integer `mol_id`, and attaches it to mol_dataset/prior_dataset/
        test_mol_dataset's resident batches -- condition_samples() reads it
        straight off the batch, the same way sg_ind/z_prime already ride
        along, to build condition_id.

        Backward training draws directly from prior_dataset (a separately
        loaded file, not sourced from mol_dataset), so the registry spans
        both -- otherwise samples drawn from prior_dataset would have no
        way to match the condition_id of the molecule they actually are.
        This assumes molecules_path/prior_path are prepared with matching
        .identifier fields for the same underlying molecule/condition
        (prep-side responsibility, not resolved here via fingerprint or
        geometric matching).

        Must run after mol_dataset/prior_dataset/test_mol_dataset are all
        loaded (registry needs every identifier upfront) and before
        init_condition_log_z() (which sizes the tracker table off
        energy_function.condition_library_size == n_molecules * n_sg * n_zp).
        """
        datasets = [self.mol_dataset, self.prior_dataset]
        if getattr(self, 'prior_buffer_source', None) is not None:
            datasets.append(self.prior_buffer_source)
        if self.test_mol_dataset is not None:
            datasets.append(self.test_mol_dataset)
        batches = [d.batch for d in datasets]
        # a pre-noised prior's held-out anchor groups and clean anchors (_load_noised_prior), read by density_readouts
        batches += [b for b in (getattr(self, 'prior_heldout_batch', None), getattr(self, 'prior_anchor_batch', None))
                    if b is not None]
        batches += list((getattr(self, 'test_crystal_batches', None) or {}).values())   # cfg:test_crystals_path
        load = getattr(self, '_store_load', None)
        if load is not None:   # one template per file condition: the rows the store's molecules are read from
            batches.append(load['templates'])

        identifiers = set()
        for batch in batches:
            if hasattr(batch, 'identifier'):
                identifiers.update(batch.identifier)

        self.identifier_registry = {ident: i for i, ident in enumerate(sorted(identifiers))}
        self.check_held_out_molecules()

        for batch in batches:
            if hasattr(batch, 'identifier'):
                mol_id = torch.tensor(
                    [self.identifier_registry[ident] for ident in batch.identifier],
                    dtype=torch.long, device=batch.device)  # match the (possibly GPU-resident) store
                batch.add_graph_attr(mol_id, 'mol_id')

        self.energy_function.set_n_molecules(max(len(self.identifier_registry), 1))
        if getattr(self.energy_function, 'check_exp6_smiles', None) is not None:   # exp6 route: rows keyed by mol_id
            self.energy_function.check_exp6_smiles(batches)
            self.energy_function.set_exp6_registry(self.identifier_registry)
        if load is not None:
            self._store_after_identifiers()

    def _prior_molecule_batch(self):
        """The prior batch that names the run's molecules: the store route's templates (its panels hold a sample of
        them), else prior_dataset's batch; None when neither is loaded."""
        load = getattr(self, '_store_load', None)
        if load is not None:
            return load['templates']
        if getattr(self, 'row_store', None) is not None:
            return self.row_store.templates
        return getattr(getattr(self, 'prior_dataset', None), 'batch', None)

    @staticmethod
    def _molecule_keys(batch, smiles=True):
        """(identifiers, canonical SMILES) of a batch, as sets. Identifiers are batch.identifier as given; SMILES are
        batch.smiles in data_processing.smiles_mixture.canon's stereo-free canonical form, unparseable ones left out
        (smiles=False skips them). Either set is empty when the batch (or None) does not carry that field."""
        def strings(key):
            value = getattr(batch, key, None) if batch is not None else None
            if value is None:
                return set()
            return {value} if isinstance(value, str) else set(value)
        canonical = set()
        if smiles:
            raw = {s for s in strings('smiles') if isinstance(s, str) and s}
            if raw:
                from data_processing.smiles_mixture import canon
                canonical = {c for c in map(canon, raw) if c is not None}
        return strings('identifier'), canonical

    def check_held_out_molecules(self):
        """Raises ValueError when a held-out molecule (test_mol_dataset) is also in a training source: mol_dataset
        (molecules_path), prior_dataset, prior_heldout_batch or prior_anchor_batch (all prior_path). A molecule matches
        by identifier, or by canonical SMILES (_molecule_keys) when both batches carry .smiles, so one molecule under
        two identifiers is caught. The message names both files and the number of shared molecules per source.
        Prints, without raising, when prior_dataset's identifiers differ from mol_dataset's."""
        args = getattr(self, 'args', None)
        mol_path, prior_path = getattr(args, 'molecules_path', None), getattr(args, 'prior_path', None)
        mol_ids, _ = self._molecule_keys(getattr(getattr(self, 'mol_dataset', None), 'batch', None), smiles=False)
        prior_ids, _ = self._molecule_keys(Modeller._prior_molecule_batch(self), smiles=False)
        if mol_ids and prior_ids and mol_ids != prior_ids:
            only_prior, only_mol = sorted(prior_ids - mol_ids), sorted(mol_ids - prior_ids)
            print(f"prior and condition molecule sets differ: {len(only_prior)} of {len(prior_ids)} prior_path "
                  f"({prior_path}) molecules are not in molecules_path ({mol_path}) (e.g. {only_prior[:3]}); "
                  f"{len(only_mol)} of {len(mol_ids)} molecules_path molecules are not in prior_path "
                  f"(e.g. {only_mol[:3]})", flush=True)

        test = getattr(self, 'test_mol_dataset', None)
        if test is None:
            return
        test_ids, test_smiles = self._molecule_keys(test.batch)
        sources = [('molecules_path', mol_path, getattr(self.mol_dataset, 'batch', None)),
                   ('prior_path', prior_path, Modeller._prior_molecule_batch(self)),
                   ('prior_path held-out anchor groups', prior_path, getattr(self, 'prior_heldout_batch', None)),
                   ('prior_path clean anchors', prior_path, getattr(self, 'prior_anchor_batch', None))]
        leaks = []
        for name, path, batch in sources:
            ids, smiles = self._molecule_keys(batch, smiles=bool(test_smiles))
            by_id, by_smiles = sorted(test_ids & ids), sorted(test_smiles & smiles)
            if by_id or by_smiles:
                leaks.append(f"{name} ({path}): {len(by_id)} by identifier (e.g. {by_id[:3]}), {len(by_smiles)} by "
                             f"canonical SMILES (e.g. {by_smiles[:3]})")
        if leaks:
            raise ValueError(f"held-out molecules of test_molecules_path ({getattr(args, 'test_molecules_path', None)}) "
                             f"are also training molecules: " + '; '.join(leaks))

    def publish_data_set_sizes(self, **extra):
        """The sizes of the run's data sets, measured after init_identifiers, into the wandb run config under data/
        when a run is open (printed always): train_molecules and test_molecules (distinct identifiers in molecules_path
        and test_molecules_path; 0 for no test file, or a batch without identifiers), prior_rows and prior_molecules
        (prior_dataset as loaded), molecules (the identifier registry: the union of the three),
        condition_library_size (the energy function's) and prior_data_record (init_prior_dataset's
        _noised_prior_record, when set). extra: a trainer's own data/ keys. Returns the dict."""
        def molecules(ds):
            b = getattr(ds, 'batch', None)
            return len(set(b.identifier)) if b is not None and hasattr(b, 'identifier') else 0

        load = getattr(self, '_store_load', None)
        sizes = {'data/train_molecules': molecules(self.mol_dataset),
                 'data/test_molecules': molecules(getattr(self, 'test_mol_dataset', None)),
                 'data/prior_rows': int(self.prior_dataset.batch.num_graphs if load is None else load['rows'].numel()),
                 'data/prior_molecules': (molecules(self.prior_dataset) if load is None
                                          else int(torch.unique(load['templates'].mol_id).numel())),
                 'data/molecules': len(self.identifier_registry),
                 'data/condition_library_size': int(self.energy_function.condition_library_size),
                 **getattr(self, 'prior_data_record', {}),
                 **extra}
        print('data sets: ' + ', '.join(f'{k[5:]} {v:g}' if isinstance(v, float) else f'{k[5:]} {v:,}'
                                        for k, v in sizes.items()), flush=True)
        if wandb.run is not None:
            wandb.config.update(sizes, allow_val_change=True)
        return sizes

    def init_energy_reference(self):
        """
        Install energy_config.energy_reference on the energy function. Under 'seed_min'
        E_ref(c) is each condition's lowest SEED energy: the minimum, over the prior's rows
        and the molecules / held-out conditions files' crystals, of
        MolecularCrystal.seed_energy_from -- this run's own scoring of those structures,
        without the Jacobian, penalties or clips, so it does not depend on temperature.
        The physical leg of every reward is then scored against it; only each
        condition's log Z moves.

        Runs after init_identifiers (condition ids need the registry) and before any
        buffer is seeded. A FULL RESUME must carry the same setting and the same table:
        the tracker's levels, the per-condition energy records and stored rewards are all
        in the currency they were written in, so a mismatch raises rather than mixing two.
        load_weights_only starts all of those fresh and is unaffected.
        """
        ef = self.energy_function
        table = resolve_energy_reference(
            ef.energy_reference_mode,
            getattr(self, '_resumed_energy_reference', None),  # set by Checkpointer.load_full
            self._seed_min_reference_table,
            float(self.args.energy_config.temperature))
        if table is None:
            return
        ef.set_energy_reference(table)
        n_mol = max(len(getattr(self, 'identifier_registry', {})), 1)
        print(f"energy reference 'seed_min' installed on {table.numel()} conditions "
              f"({n_mol} molecules): E_ref mean {float(table.mean()):.2f}, min {float(table.min()):.2f}, "
              f"max {float(table.max()):.2f} energy units; log R is now scored against each "
              f"condition's lowest seed energy", flush=True)

    @torch.no_grad()
    def _seed_min_reference_table(self, chunk: int = 8192) -> torch.Tensor:
        """Per condition_id, the minimum seed energy (MolecularCrystal.seed_energy_from)
        over prior_dataset's rows (already analysed at init) and the molecules / held-out
        conditions files' crystals (analysed here). Raises if a condition in the library
        gets no finite seed energy."""
        ef = self.energy_function
        T = float(self.args.energy_config.temperature)
        ids, energies = [], []

        def score(batch, analyse: bool):
            for start in range(0, batch.num_graphs, chunk):
                sub = batch.subsample_new_batch(
                    torch.arange(start, min(start + chunk, batch.num_graphs), device=batch.device))
                if analyse:
                    sub = sub.to(self.device)
                    _, sub = ef.batched_analyze_crystal_batch(
                        self._batch_latents(sub), sub,
                        T * torch.ones(sub.num_graphs, dtype=torch.float32, device=self.device),
                        return_batch=True, internal_oom_recovery=True)
                _, ens = ef.prebuilt_sample_to_reward(
                    sub, T * torch.ones(sub.num_graphs, dtype=torch.float32, device=sub.device),
                    return_ens_dict=True)
                energies.append(ef.seed_energy_from(ens).detach().float().flatten().cpu())
                ids.append(ef.condition_ids_of(sub).cpu())

        with ef.allow_unreferenced():
            load = getattr(self, '_store_load', None)
            if load is None:
                score(self.prior_dataset.batch, analyse=False)
            else:   # the first-pass seed energies of every stored row
                ids.append(load['cid'])
                energies.append(load['seed_e'].float())
            score(self.mol_dataset.batch, analyse=True)
            if getattr(self, 'test_mol_dataset', None) is not None:
                score(self.test_mol_dataset.batch, analyse=True)
        ids = torch.cat(ids)
        energies = torch.cat(energies)
        ok = torch.isfinite(energies)
        table = torch.full((ef.condition_library_size,), float('inf'), dtype=torch.float32)
        table.scatter_reduce_(0, ids[ok], energies[ok], reduce='amin', include_self=True)
        missing = ~torch.isfinite(table)
        if bool(missing.any()):
            raise ValueError(
                f"energy_reference 'seed_min': {int(missing.sum())} of {table.numel()} conditions "
                f"have no finite seed energy in the prior or the conditions files (e.g. condition_id "
                f"{int(torch.nonzero(missing)[0])}). Every condition the run can score needs a seed.")
        return table

    def train(self):
        with (wandb.init(project="GFN Energy",
                         config=flatten_wandb_params(self.args),
                         name=self.run_name,
                         tags=[self.args.tag] + (['smoke'] if getattr(self.args, 'smoke', False) else []))):
            self.times['initialization_start'] = time()
            # every chart's x-axis: the step counted from the weights' origin (checkpointing MODELLER_STATE_DEFAULTS
            # step_offset); equal to the step on a fresh run
            wandb.define_metric('global_step')
            wandb.define_metric('*', step_metric='global_step')

            # up before anything else so the occupancy trace covers init too -- the
            # MLIP load and the whole-prior scan are minutes of card time that the
            # scheduler's average includes and ours used not to see at all.
            self._start_gpu_util_thread()

            self.vram_ledger('baseline')

            # Reward init
            self.init_energy_function()
            self.vram_ledger('energy fn (MLIP loaded)')

            # Model Init
            self.init_gfn()
            self.vram_ledger('gfn model')

            # data init -- init_identifiers() needs mol_dataset/prior_dataset/test_mol_dataset
            # all loaded first (it builds one registry spanning all of them), and must itself
            # run before init_condition_log_z() (which preallocates the tracker table off
            # energy_function.condition_library_size, set by init_identifiers())
            self.init_mol_dataset()
            self.vram_ledger('mol_dataset')
            # the whole-prior re-analysis runs before any per-condition energy reference
            # can exist (it needs the identifier registry and these very energies)
            with self.energy_function.allow_unreferenced():
                self.init_prior_dataset()
            # THE ONE TO WATCH: this is the whole-prior MLIP re-analysis. If `cached`
            # jumps here and never comes back down, the startup energy evaluations are
            # holding the card and every later OOM is downstream of this line.
            self.vram_ledger('prior_dataset (MLIP scan)')
            self.init_identifiers()
            if getattr(self.energy_function, 'is_crystal', False):  # not the conformer route, which inherits train()
                self.publish_data_set_sizes()
            # before ANY buffer is seeded: every reward from here on is in the run's currency
            self.init_energy_reference()
            self.fit_policy_data_scalers()   # a flow policy's standardisers; a no-op for the SDE policy
            # the store route conditions every untagged draw (evals, rollouts, readouts) at the run's temperature; only
            # the MLE draw tags rows with their own (_kick_temperature)
            if (getattr(self.energy_function, 'temperature_conditioning', False)
                    and self.store_settings() is not None):
                self.energy_function.untagged_temperature = float(self.args.energy_config.temperature)
                # a stage setting `temperatures`: the density wall costs the same nats at every T
                # (MolecularCrystal.density_reference_temperature)
                if self._store_terms_on():
                    self.energy_function.density_reference_temperature = float(self.args.energy_config.temperature)
            # grow_prior_buffer() must run after init_identifiers() so the freshly
            # sampled batch inherits mol_id (via mol_dataset's registry) and matches
            # a checkpoint-restored prior_buffer. Kept before init_condition_log_z()
            # so the prior-sampling pass still sees no condition_log_z (its updates
            # are hasattr-gated), preserving the previous init-time behaviour.
            # prior_buffer seed (like grow_prior_buffer, needs init_identifiers()'s
            # mol_id on prior_dataset.batch; no sampling/energy involved). Runs
            # first so grow_prior_buffer's top-up sees the seeded fill level.
            restored = hasattr(self, 'prior_buffer')
            self.init_prior_buffer_seed()
            self.settle_seeded_store('prior_buffer', seeded=not restored)
            # An ungated fill from the prior SAMPLER while the buffer is under max_size,
            # reached only on a route that has one (ConformerModeller's InternalPrior;
            # the crystal route has none, _has_prior_sampler). Under source 'anchors'
            # the churn never draws from the sampler, so this fill is skipped, loudly.
            _prior_src = getattr(self.args.buffers.prior_buffer, 'source', 'prior_model')
            if self._has_prior_sampler() and _prior_src == 'anchors':
                print("grow_prior_buffer SKIPPED: buffers.prior_buffer.source is 'anchors' -- the "
                      "prior sampler must not fill the buffer", flush=True)
            elif self._has_prior_sampler():
                self.grow_prior_buffer()
            self.init_condition_log_z()
            restored = hasattr(self, 'anchor_buffer')
            self.init_anchor_buffer_seed()
            self.settle_seeded_store('anchor_buffer', seeded=not restored)
            self.init_row_store()   # buffers.store; a no-op when it is absent or off
            # Restored or seeded, every resident crystal row must be stamped with
            # THIS run's lj_coeff before anything draws from it. Here and not in
            # restore_buffers because the coefficient is calibrated in
            # init_prior_dataset, which runs after the sidecar is read.
            self.checkpointer.assert_buffer_currency('buffers seeded')
            # buffer_device: cuda puts prior/replay/anchor on the card. A big jump in
            # LIVE (not cached) here is the buffers, not a leak -- a different fix.
            self.vram_ledger('buffers seeded')

            # pin the starting stage on a fresh run and walk any skip_if chain
            # (e.g. a prior loaded by path skips the MLE warm-start stage);
            # resumed runs stay wherever their checkpoint says
            self.protocol.begin()

            self.times['initialization_end'] = time()
            # the wall-clock cycle cost/time/train_share and eval_share divide by: opened here, then at each eval's end
            self._cycle_start, self._cycle_train_s = self.times['initialization_end'], 0.0
            # the number every training allocation has to fit under, printed BEFORE
            # the first step so a launch that is already doomed says so at step 0
            self.vram_ledger('READY TO TRAIN')
            # device_count, NOT is_available alone: with CUDA_VISIBLE_DEVICES="" a CUDA
            # build still reports available on this machine while exposing no device, so
            # `get_device_properties(0)` raises "Invalid device id" and a deliberately
            # CPU-only run dies at READY TO TRAIN -- after every buffer is seeded, which is
            # the most expensive possible place to discover it. Same family as `device: cpu`
            # not being enough to keep a run off the card.
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                _total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
                _cap = float(getattr(self.args, 'cuda_memory_fraction', 1.0) or 1.0) * _total
                _res = torch.cuda.memory_reserved() / (1024 ** 2)
                print(f"vram: cuda_memory_fraction {getattr(self.args, 'cuda_memory_fraction', None)} "
                      f"x {_total:.0f} MiB = {_cap:.0f} MiB hard cap; "
                      f"{_cap - _res:.0f} MiB of it left for training allocations")

            # no wandb.watch(log='gradients'): 110 per-tensor histograms answered
            # 'is gradient reaching every submodel / is one cooling off' badly and
            # only every few thousand steps. gradnorm/* in ten_step_reporting is
            # the same question as six plottable, gateable scalars at train cadence
            # (see _submodel_grad_norms).

            self.gfn_model.train()
            self.set_detect_anomaly(do_anomaly_detection=self.args.anomaly_detection)
            print('policy gradient clip by stage (stage key grad_clip; guard = the grad_clip_guard block): '
                  + ', '.join(f"{s.name} {s.grad_clip}" for s in self.protocol.stages))
            init_step = self.step_ind * 1
            for self.step_ind in trange(init_step, self.args.epochs + 1):
                # THE ONLY PROFILING CALL IN THE HOT LOOP, and it is one boolean
                # compare unless a trace window is configured AND still open.
                # Once the window has written, `done` latches and this never
                # touches the profiler again for the rest of the run.
                self._trace_window.step(self.step_ind)
                current_loss = None
                metrics = {}
                if self.step_ind % 10 == 0:
                    self.set_loss_coeffs()
                    self.set_energy_coeffs()

                step_type = self.train_logic(self.step_ind)
                # captured BEFORE the step: an OOM slashes self.batch_size in
                # handle_train_epoch_error, and the throughput denominator wants
                # the size that was actually attempted at that cost
                attempted_batch = self.batch_size
                self.times['train_step_start'] = time()
                self._z_cal_rollouts = 0
                # energy seconds spent INSIDE this step, isolated by a before/after
                # snapshot. The raw counter on the energy function accumulates EVERY
                # call -- eval sampling, anchor screening, prior churn -- none of
                # which is inside the step timing, so dividing the raw total by the
                # step window gave energy/frac_of_step = 1.48 on the first real run.
                # A "fraction" above 1 is the metric confessing it is measuring two
                # different denominators.
                energy_s_before = getattr(self.energy_function, 'energy_seconds', 0.0)
                try:
                    current_loss = self.train_step(step_type)
                except FrozenTrainingState:
                    # FrozenTrainingState subclasses RuntimeError, so without this it
                    # would be caught below and treated as an OOM -- the batch would be
                    # slashed and the run would carry on in the very state the exception
                    # exists to end. It means UNRECOVERABLE; let it out.
                    raise
                except (RuntimeError, ValueError) as e:  # if we do hit OOM, slash the batch size
                    self.handle_train_epoch_error(e, step_type)
                # interspersed Z-only calibration steps (z_calibration_tick);
                # inside the timing window so their cost shows in step_dt
                if current_loss is not None:
                    # BEFORE the tick: a fill closes the whole gap from data the
                    # step already paid for, so it must pre-empt the servo's
                    # rollouts rather than run after they have spent an energy
                    # call each crawling at lr_flow. On a fused step whose
                    # forward loss is detached the fill already ran inside the
                    # step (fused_train_step, before the bwd/replay losses) and
                    # this call finds the stash consumed; it acts only when the
                    # forward loss was live.
                    self.z_level_fill()
                    self.z_calibration_tick(step_type)
                    self._store_grow()
                self.times['train_step_end'] = time()
                step_dt = self.times['train_step_end'] - self.times['train_step_start']
                if not hasattr(self, '_recent_step_times'):
                    self._recent_step_times = deque(maxlen=64)
                    self._recent_step_work = deque(maxlen=64)
                if not hasattr(self, '_recent_step_rolled'):
                    self._recent_step_rolled = deque(maxlen=64)
                self._recent_step_times.append(step_dt)  # feeds the sizer's rung median
                # did THIS step run a rollout? train_logic stamps _last_rollout_step
                # for the step it decides on, before the timed window opens. Under
                # rare rollouts a step is one of two costs, and the report needs both.
                self._recent_step_rolled.append(
                    getattr(self, '_last_rollout_step', None) == self.step_ind)
                # WORK, not just the training batch: z_calibration_tick runs
                # self._z_cal_rollouts extra full-batch rollouts inside the timing
                # window above, and its rate is frequency-modulated by a sensor that
                # decays on its own clock. Charging the rung only for attempted_batch
                # while timing all of it made step_dt fall at CONSTANT batch as the
                # sensor converged, and the knee credited that decay to its own
                # growth -- which is what walked prod0810 to batch 12226.
                self._recent_step_work.append(attempted_batch * (1 + self._z_cal_rollouts))
                self._throughput['samples'] += attempted_batch
                self._throughput['seconds'] += step_dt
                self._cycle_train_s = getattr(self, '_cycle_train_s', 0.0) + step_dt   # cost/time/train_share
                self._throughput['energy_seconds'] += max(
                    0.0, getattr(self.energy_function, 'energy_seconds', 0.0) - energy_s_before)
                # occupancy is NOT sampled here any more. It is sampled by the
                # daemon thread `_start_gpu_util_thread` puts up, because a reading
                # taken from this line lands at the same intra-step phase every time
                # and that bias moves with the batch -- handoff §2's sign-flipping
                # disagreement with the out-of-process streams. bench/ still drives
                # `_sample_gpu_util` directly on its virtual clock.
                # the controller scores the step it just timed, at the batch that
                # actually ran it: moving the batch before the append paired a new
                # batch with the old rung's timings (and made 'Batch Size' log one
                # rung ahead of train_step_time)
                if self.args.grow_batch_size:
                    self.select_batch_size()

                # The LR pool's regime clock and settling gate. Placed AFTER
                # step_dt, the sizer deques and select_batch_size on purpose:
                # the z_calibration_tick seat sits INSIDE the timing window, so
                # anything here would post its own wall time as this iteration's
                # step_dt and feed it to the rung median, the runaway guard and
                # the throughput meters.
                #
                # THE HARD TRIPWIRE, EVERY STEP. It used to ride `monitor_losses`
                # on the 10-step reporting clock, which is fine for a bar at 1e9
                # and useless for one derived from the run's own loss scale: a
                # too-hot rate detonates in tens of steps, so a 1-in-10 sampler
                # both reacts late and -- because the bars are fitted to the
                # burn-in window -- feeds that window one observation in ten.
                if current_loss is not None:
                    if self.lr_controller.observe(
                            step_type, current_loss,
                            getattr(self, 'last_grad_norm_pre_clip', None)) == 'diverged':
                        self.fire_loss_spike()

                # The LR schedule's seat, PER ITERATION: sets the scale from the
                # schedule, fits the bars at the end of its first segment and
                # advances their refit.
                self.lr_controller.tick()

                # train monitoring
                if self.step_ind % 10 == 0:
                    lr = self.step_lr_schedule()
                    metrics.update(self.ten_step_reporting())
                    self.monitor_losses(current_loss, step_type)
                    # gate publishers feed the exit triggers (gates/*); the
                    # protocol tick then runs the stage's balance nudge and
                    # arms the exit trigger (which pulls the next eval forward)
                    if self.protocol.stage.mle_gate is not None:
                        metrics.update(self.update_mle_gate())
                    metrics.update(self.observe_hot_lr())
                    self.protocol.tick()

                # evaluation work -- stage_ctrl 'request_eval' pulls the eval
                # forward to the step an exit trigger armed (or a reloaded
                # pre-transition snapshot stamped it), instead of waiting out
                # the rest of the eval period while the exit metrics degrade
                if ((self.step_ind % self.args.eval_period == 0 and self.step_ind > 0)
                        or self.step_ind == 50
                        or self.stage_ctrl.get('request_eval', False)):
                    # buffers are ~90% of a full save's bytes, so they ride the
                    # eval cadence rather than every 'running' save. Written
                    # BEFORE evaluation(), which is where stage transitions fire:
                    # this is the pre-transition buffer state, and a transition
                    # freezes its own tagged copy on top (protocol._snapshot)
                    self.checkpointer.save_buffers()
                    # the evaluation runs in training mode; every readout in it reads the noise-free condition
                    clean = getattr(self.gfn_model, 'clean_condition', None)
                    with (clean() if clean is not None else contextlib.nullcontext()):
                        metrics.update(self.evaluation(override_do_figs=self.stage_ctrl.get('request_eval', False)))

                # A protocol 'stop' on_exit fired inside evaluation()'s
                # transition: the phase's snapshots are on disk and there is no
                # next stage -- end the run NOW so the GPU is released (owner
                # 2026-08-26, phase-1 probe fans). The break lands on the
                # 'final' save + "Finished Training!" path below.
                if getattr(self, '_stop_requested', False):
                    if len(metrics) > 0:
                        self._log_metrics(metrics)
                    print(f"protocol stop honored at step {self.step_ind} -- "
                          f"ending the run")
                    break

                if len(metrics) > 0:
                    # array-valued metrics ride the eval_period grid only, so their
                    # wandb histogram-over-time panels get a uniform x-spacing --
                    # the off-grid evals (step 50, and the stage-transition
                    # request_eval pull-forwards) rendered the panels illegible.
                    # Those steps still log all their scalars.
                    if self.step_ind % self.args.eval_period != 0:
                        metrics = {k: v for k, v in metrics.items()
                                   if not (isinstance(v, wandb.Histogram)
                                           or (isinstance(v, np.ndarray) and v.size > 1))}
                    self._log_metrics(metrics)

                    # Only AFTER the first eval. record_peak used to fire from step 10,
                    # so a run killed early wrote a partial high-water mark that later
                    # launches then trusted as a measurement -- and the eval rollout is
                    # the single largest allocation of the step, so a pre-eval peak is a
                    # systematic UNDER-estimate. configs/gauss_aug12/make.py already
                    # documents this exact trap ("taken at step 150, before stage-2 fused
                    # training ... those arms would have died mid-run"); the lesson was
                    # never applied here.
                    # Record this config's VRAM high-water mark so the NEXT launch's
                    # pre-flight can project from a measurement instead of falling back
                    # to cuda_memory_fraction x total (a bound, not a prediction).
                    # Written here rather than at exit on purpose: an OOM kill or a
                    # BSOD never reaches an atexit hook, and those are exactly the runs
                    # whose footprint most needs to be on record. See gpu_guard.py.
                    if self.step_ind >= max(50, int(self.args.eval_period)):
                        self.record_vram_peak()

                if self.step_ind % 50 == 0:  # save running model
                    self.checkpointer.save('running')
                    # 'best' used to re-serialize the whole checkpoint every 10
                    # steps it improved, which alone was ~a quarter of train
                    # time. It's the same bytes 'running' just wrote, so link
                    # rather than rewrite them. The min is now only sampled
                    # every 50 steps, so 'best' means best of those samples.
                    if (self.combo_loss_record
                            and self.combo_loss_record[-1] <= np.amin(self.combo_loss_record)):
                        self.checkpointer.link('running', 'best')
                    # 'last_ok' -- THE REWIND TARGET, which is a different
                    # question from 'best' (owner, 2026-08-27). 'best' ranks
                    # QUALITY, and a scalar ranks distributional quality badly:
                    # a sideways move on the stage metric can be a genuine
                    # improvement and a dip can be mode collapse. A rewind does
                    # not need the best state, only a NON-DETONATING one. So
                    # take the most RECENT sample within a band of the best:
                    # sideways drift qualifies without anyone claiming to rank
                    # it, and "most recent healthy" is by construction as fresh
                    # as a pre-excursion state can be -- which is what the old
                    # 10*eval_period freshness bar was failing to deliver when
                    # it demoted a healthy 'best' and fell through to
                    # 'running' (written UNCONDITIONALLY, so it carries the
                    # excursion). Band is additive in the metric's own scale so
                    # it works for negative metrics too (bwd/mle ~ -22).
                    if self.combo_loss_record:
                        _bestv = float(np.amin(self.combo_loss_record))
                        _tol = float(getattr(self.args, 'rewind_tolerance', 0.25) or 0.0)
                        if self.combo_loss_record[-1] <= _bestv + _tol * abs(_bestv):
                            self.checkpointer.link('running', 'last_ok')
                    # PERIODIC ARCHIVE. The single-stage protocol fires no
                    # on_exit snapshots, so 'running'/'best' are the only saves
                    # and both are rewritten in place -- a killed run leaves no
                    # static reload point behind (this is how flwl4jxz's
                    # oscillating state was lost to the next launch within
                    # minutes). Linked, not re-serialized: atomic_save swaps the
                    # directory entry, so the archive keeps the old inode and
                    # these bytes are frozen at zero write cost.
                    self.checkpointer.archive(self.step_ind)

            self.flush_harvest()   # cfg:harvest: the rows still held in memory
            self.checkpointer.save('final', with_buffers=True)
            print("Finished Training!")

    def monitor_losses(self, current_loss, step_type):
        # NON-FINITE GRADIENT -> the divergence response, not silence. step_loss
        # returns early on a non-finite pre-clip norm, so current_loss is None and
        # the check_spike branch below never runs -- which is how a run could sit
        # in that state making zero progress. check_spike could not have caught it
        # anyway: its non-finite trigger reads last_grad_norm_pre_clip, which that
        # same early return leaves at its last FINITE value.
        # Fired on streak 1, 11, 21... rather than every step: a rewind needs a few
        # steps to show whether it took, and fire_loss_spike's own rewind budget is
        # the escalation path -- it raises FrozenTrainingState once exhausted.
        if getattr(self, '_nonfinite_pending', False):
            self._nonfinite_pending = False
            if (getattr(self, '_grad_nonfinite_streak', 0) % 10) == 1:
                print(f"non-finite gradient at {self.step_ind} "
                      f"(streak {self._grad_nonfinite_streak}) -> rewind + peak cut")
                self.fire_loss_spike()
        if current_loss is not None:
            # THE TRIPWIRE MOVED OUT OF HERE, to `lr_controller.observe` in the
            # host loop. This method runs on the 10-step reporting clock, which is
            # adequate for a 1e9 numerical-death bar and not for a bar derived
            # from the run's own loss scale: a too-hot rate detonates in tens of
            # steps, and the same window feeds the controller's bars.
            #
            # THE 'BEST' SCORE IS PHASE-DEPENDENT (owner decision 2026-08-25,
            # refining 2026-08-24's global tb_err_worst combo): each stage is
            # judged by the quantity it is actually optimizing, because a
            # phase-blind selector is blind to that phase's failure mode --
            # fwd/tb_err_worst sat FLAT (30-33) through a 20x vg_lb excursion
            # on var_conditioning, so 'best' kept advancing into poisoned
            # state. A channel not yet logged reads +LARGE; within any stage
            # the missing set is fixed so the constant cancels from every
            # comparison, and transitions clear the record anyway.
            LARGE = 1.0e6
            channels = self._best_metric_channels()
            # THE RECORD IS ONLY COMPARABLE UNDER ONE METRIC. A record carried
            # across a metric change -- a stage transition, a resume from a
            # checkpoint written under the old global combo -- holds values on
            # a different scale, and comparing against its min made every new
            # sample a "record": 'best' then re-linked to 'running' every 50
            # steps and degenerated into it, which is exactly the checkpoint
            # the rewind path exists to avoid (qm9c selC, 2026-08-25: three
            # fires, none restoring a pre-excursion state). The signature is
            # CHECKPOINTED so a resume detects the mismatch too.
            # WEIGHTS ARE PART OF THE SIGNATURE: changing a balance target
            # changes the score's scale, so the old record is not comparable
            # and must be cleared -- the same reason a stage transition clears
            # it. Without this, switching targets 1:1 -> 5:1 mid-run would
            # compare values from two different metrics.
            sig = '+'.join(f'{w:g}*{m}/{k}' for m, k, w in channels)
            if getattr(self, 'combo_loss_metric', None) != sig:
                if self.combo_loss_record:
                    print(f"best: metric changed to {sig} -- clearing the "
                          f"{len(self.combo_loss_record)}-sample record; values "
                          f"under the old metric are not comparable")
                self.combo_loss_record = []
                self.combo_loss_metric = sig
            total = 0.0
            for mode, key, weight in channels:
                v = self.metric_tracker.get(mode, key)
                total += LARGE if v is None else weight * float(v)
            self.combo_loss_record.append(total)

    def _best_metric_channels(self):
        """The (mode, key, weight) channels whose WEIGHTED SUM defines 'best'
        -- and therefore also 'last_ok', the rewind target, since both derive
        from the same record.

        THE CONTROLLER'S OWN WEIGHTING COMES FIRST (owner, 2026-08-27). A stage
        whose balance block declares `metrics` and `targets` has already stated
        the exchange rate between its branches: targets {fwd: 5, bwd: 1} says
        "fwd at 5 is as good as bwd at 1". That is precisely the normalisation
        needed to make two branch metrics commensurable, so the score is
        sum(metric_b / target_b) and its minimum means "balanced AND low"
        rather than "fwd low, bwd unexamined".

        WHY IT MATTERS: the single-channel var_conditioning selector below was
        blind to bwd entirely -- and fwd/logw_std_within is exactly the metric
        MODE COLLAPSE improves. A policy narrowing into safe modes lowers fwd
        spread, which advanced 'best' into the collapsed state while the
        distribution degraded. With bwd in the sum at a principled weight,
        collapse has to pay for itself. (Not un-gameable: weighted, fwd/5 ~ 3.4
        against bwd ~ 1.9, so a fwd drop still outweighs an equal-percentage
        bwd rise. Much harder to hide, not impossible.)

        Uses the balance block's OWN metric keys, not the loss channels: the
        targets are calibrated against those metrics (logw_std_within ~17 vs
        ~1.9), so applying them to vg_lb (~60 vs ~1.8) would normalise by the
        wrong scale.

        BOTH balance kinds qualify: `proportional` states the rate as
        per-branch targets, `ratio` states it as a numerator + setpoint. A
        stage with no balance at all falls through to the per-stage defaults
        below, which keep their 2026-08-25 behaviour:

          phase 1 / MLE stages (train_mode 'bwd')  ->  bwd/mle, the loss itself
          var_conditioning                         ->  fwd/logw_std_within (the
              channel the poisoning actually moved while tb_err stayed flat)
          everything else (equilibration et al.)   ->  fwd + bwd tb_err_worst
        """
        stage = getattr(getattr(self, 'protocol', None), 'stage', None)
        bal = getattr(stage, 'balance', None) or {}
        metrics = bal.get('metrics') or {}
        # BOTH BALANCE KINDS STATE AN EXCHANGE RATE, in different words.
        #   proportional: targets {fwd: 5, bwd: 1}    -> weight 1/target
        #   ratio:        numerator + setpoint 5      -> the steered ratio is
        #                 metrics[numerator] / metrics[other] -> setpoint, i.e.
        #                 numerator at 5 is as good as the other at 1, so the
        #                 numerator carries weight 1/setpoint and the other 1.
        # Equilibration is the ratio case: over_coverage / relative_under_wcen
        # -> 5 makes the score a two-sided COVERAGE score (the two directions
        # of distributional mismatch), which is a better statement of that
        # stage's quality than tb_err_worst -- a calibration error that sat
        # FLAT through a 20x vg_lb excursion on the neighbouring stage.
        #
        # ⚠ Z-DEPENDENCE (owner): these read against the learned head, so they
        # only mean what they say once Z has converged. That is not a reason to
        # prefer the previous selector -- tb_err_worst is Z-dependent too
        # (resid = (log_pf + log_Z) - (log_pb + log_r)); only logw_std_within
        # is Z-free. The caveat applies equally either way.
        weights = {}
        targets = bal.get('targets') or {}
        setpoint = bal.get('setpoint')
        numerator = bal.get('numerator')
        if metrics and targets:
            weights = {b: 1.0 / float(targets.get(b, 0.0) or 0.0)
                       for b in metrics if float(targets.get(b, 0.0) or 0.0) > 0.0}
            if len(weights) != len(metrics):
                weights = {}  # malformed: fall back, do not guess
        elif (metrics and numerator in metrics and setpoint
              and float(setpoint) > 0.0 and len(metrics) == 2):
            weights = {b: (1.0 / float(setpoint) if b == numerator else 1.0)
                       for b in metrics}
        if weights:
            out = []
            for branch, key in metrics.items():
                if '/' not in str(key):
                    out = []
                    break
                mode, chan = str(key).split('/', 1)
                out.append((mode, chan, weights[branch]))
            if out:
                return tuple(sorted(out))
        if getattr(stage, 'train_mode', None) == 'bwd':
            return (('bwd', 'mle', 1.0),)
        name = (getattr(stage, 'name', '') or '').lower()
        if 'conditioning' in name:
            return (('fwd', 'logw_std_within', 1.0),)
        return (('fwd', 'tb_err_worst', 1.0), ('bwd', 'tb_err_worst', 1.0))

    def _rewind_checkpoint_path(self):
        """Pick fire_loss_spike's rewind target, NEVER reverting to an earlier
        stage than the current one. Reloading a stale 'best' from a prior stage
        restores that stage's name + stage_ctrl but not its on_enter buffer
        surgery, so the run resumes the old stage against the current stage's
        live buffers (stab_july21c 512x6_T60: rewound buildout -> z_match and
        hung 11k steps fitting a 174k broad buffer a z_match Z was never
        calibrated for).

        A FRESH SAME-STAGE 'BEST' IS THE PREFERRED TARGET (owner decision
        2026-08-25, reversing 2026-08-24's rolling-first): 'running' is <= 50
        steps old but written UNCONDITIONALLY, so during a slow excursion it
        carries the excursion's onset -- the qm9c fire cascade rewound through
        three rolling checkpoints and still landed ~70 nats up. 'best' under
        the phase-dependent selector does NOT advance while its stage's
        health metric worsens, so a fresh best predates the incident by
        construction. The old objection (a frozen/near-init best re-tripping
        the bar, toy_wk_aug24) is handled by the freshness bound: stale past
        10 x eval_period and 'best' is demoted below 'running' again. Order:
        same-stage fresh 'best'; same-stage 'running'; this stage's
        'stage_start' turnover point (post-on_enter, healthy by construction);
        else bare 'best' so behavior is never worse than having no rule.

        ORDER AS OF 2026-08-27: same-stage 'last_ok' FIRST (the rewind's own
        target -- see the write site), then the existing chain unchanged.
        'last_ok' is what makes the stale-'best' question rare: the case that
        motivated it (qm9c_t20, five rewinds into an excursion because a
        healthy best at step 18500 sat 3250 steps back, past the
        10 x eval_period bar) is now caught by last_ok, which is both fresher
        than that best AND pre-excursion. The 2026-08-25 demotion of a stale
        'best' below 'running' is therefore LEFT ALONE: it encodes a real
        failure of its own (a frozen near-init best re-tripping the bar,
        toy_wk_aug24) that this change does not disprove.
        """
        idx = {s.name: s.index for s in self.protocol.stages}
        current = idx.get(self.protocol.stage.name, -1)

        def stage_and_step(tag):
            path = self.checkpointer.path_for(tag)
            if not os.path.exists(path):
                return None, None, path
            try:
                ck = torch.load(path, map_location='cpu', weights_only=False)
                ms = ck.get('modeller_state', {})
                return idx.get(ms.get('stage')), ms.get('step_ind'), path
            except Exception:
                return None, None, path

        ok_idx, ok_step, ok_path = stage_and_step('last_ok')
        if ok_idx is not None and ok_idx == current and ok_step is not None:
            print(f"rewind: targeting same-stage 'last_ok' from step {ok_step} "
                  f"({self.step_ind - int(ok_step)} steps back) -- most recent "
                  f"sample within {float(getattr(self.args, 'rewind_tolerance', 0.25)):.0%} "
                  f"of best, i.e. the freshest state known NOT to be diverging")
            return ok_path
        # NO FRESHNESS BAR ON 'last_ok': it is the most recent qualifying state
        # by construction, so if it IS old the run has been outside the band
        # that whole time and rewinding to it is still strictly better than
        # rewinding into the excursion. 'best' keeps its bar as the fallback.
        best_idx, best_step, best_path = stage_and_step('best')
        fresh_bar = 10 * int(getattr(self.args, 'eval_period', 500) or 500)
        if (best_idx is not None and best_idx == current
                and best_step is not None
                and 0 <= self.step_ind - int(best_step) <= fresh_bar):
            print(f"rewind: targeting same-stage 'best' from step {best_step} "
                  f"({self.step_ind - int(best_step)} steps back) -- the "
                  f"phase-dependent quality record does not advance into an "
                  f"excursion, unlike the rolling checkpoint")
            return best_path
        run_idx, run_step, run_path = stage_and_step('running')
        if run_idx is not None and run_idx >= current:
            # SAY WHICH TARGET WON, every path. On selC three fires rewound in
            # silence and nothing recorded that each one had fallen through to
            # 'running' (no best existed yet) -- the excursion-onset state.
            print(f"rewind: targeting 'running' from step {run_step}"
                  + ("" if best_path is None or best_idx is None else
                     f" (best was ineligible: stage_idx {best_idx}, step {best_step})"))
            return run_path
        start_idx, start_step, start_path = stage_and_step('stage_start')
        if start_idx == current:
            print(f"rewind: no same-stage rolling checkpoint; reverting to this "
                  f"stage's start rather than reversing the phase")
            return start_path
        if best_idx is not None and best_idx >= current:
            print(f"rewind: last resort -- 'best' from step {best_step}")
            return best_path
        if os.path.exists(best_path):
            print(f"rewind: last resort -- a PRIOR-stage 'best' from step {best_step}")
            return best_path
        return None

    def fire_loss_spike(self):
        """
        Divergence response: rewind to the best checkpoint AND cut the servo
        peak, recording the ceiling.

        The pairing is the point (docs/to_do_rebuild.md A5). A reload without
        an LR cut re-enters the same state at the same LR and explodes again;
        an LR cut without a reload keeps the damaged weights. The deleted
        middle layer's failure was never that it did both -- it was that it did
        them on a graduated trigger with a latch and a recovery ramp.

        Repeated divergences compound: each one halves the peak from wherever
        it stood, so the ceiling descends across policy deaths instead of
        sawtoothing (the djr13t0j failure -- a rewind restores checkpointed LR
        state, so the ceiling is held on the controller INSTANCE where the
        rewind cannot reach it).
        """
        self.total_reloads = getattr(self, 'total_reloads', 0) + 1
        # RATE, not a count: a fixed cap makes a long run likelier to abort for
        # the same per-step behaviour. Budget scales with steps elapsed, with a
        # floor so a detonation in the first few hundred steps still aborts.
        per_k = float(getattr(self.args, 'max_reloads_per_1k_steps', 0.2) or 0)
        cap = max(3.0, per_k * self.step_ind / 1000.0) if per_k > 0 else 0
        if cap > 0 and self.total_reloads > cap:
            # A rewind restores healthy WEIGHTS but not necessarily a
            # survivable LR: the peak cut applies to servo-managed groups, and
            # a config pinning every LR to an explicit float can rewind,
            # re-detonate at the same LR, and repeat forever -- never dying,
            # never recovering, holding a GPU indefinitely. N rewinds without
            # recovery IS the unrecoverable signal; the frozen detector cannot
            # see it because the grad norm keeps CHANGING (2471 -> 1.3e5 ->
            # 4.2e6 -> 9.2e7 on aug02 arm a2_T25_lr16_tight / d7z705wc).
            msg = (f"UNRECOVERABLE at step {self.step_ind}: {self.total_reloads} rewinds "
                   f"(budget {cap:.1f} at {per_k}/1k steps) and the run keeps "
                   f"re-detonating -- rewinding restores "
                   f"weights but not a survivable LR. Aborting so the GPU is released.")
            print(msg)
            try:
                wandb.run.summary['unrecoverable_abort'] = msg
            except Exception:
                pass
            raise FrozenTrainingState(msg)
        print(f"Divergence response: rewind #{self.total_reloads} + peak cut")
        running_checkpoint_path = self._rewind_checkpoint_path()
        if not (running_checkpoint_path and os.path.exists(running_checkpoint_path)):
            # NO REWIND TARGET. Previously this fell straight through in
            # silence, which is how the abort test (jgyk2lzl) detonated and
            # then ran on with no brake whatsoever: the run had a fresh
            # run_name so no '<prefix>_best.pt' existed yet.
            #
            # This is reachable in normal use: 'best' is only written once an
            # eval has improved, so any detonation inside the first eval_period
            # of a from-scratch run lands here. Say so LOUDLY and still take
            # the half of the response that is available.
            print(f"lr_ctrl WARNING: divergence at step {self.step_ind} but NO rewind "
                  f"target exists (looked for {running_checkpoint_path}). Cannot restore "
                  f"healthy weights; cutting the peak alone.")
            self.lr_controller.on_divergence()
            return
        if running_checkpoint_path and os.path.exists(running_checkpoint_path):
            self.checkpointer.load_model_only(running_checkpoint_path,
                                              load_optimizers=True)
            # fix also rolling metrics with appropriate rebase
            checkpoint = torch.load(running_checkpoint_path, map_location=self.device, weights_only=False)
            step = deepcopy(self.step_ind)
            self.checkpointer.set_state_dict(checkpoint['modeller_state'])
            self.metric_tracker.load_state_dict(checkpoint.get('metrics', {}))
            checkpoint_step = int(self.step_ind)
            self.step_ind = step
            # only pre-sidecar checkpoints carry buffers inline. Otherwise the
            # LIVE buffers are kept rather than pulled from the sidecar: no
            # rewind target (last_ok/best/running/stage_start) is ever written
            # with_buffers, so the only sidecar on disk is the ROLLING one --
            # a population up to eval_period old against a mean row age of
            # churn_rate/mean_residence_steps, i.e. 20-40x normal staleness,
            # every row already past the age backstop. Restoring it trains on
            # stale rows and then evicts them, which is strictly worse than
            # letting the live buffer churn out on its own. Pairing a buffer to
            # these weights needs a frozen sidecar at the rewind target.
            if any(checkpoint.get(k) is not None
                   for k in ('prior_buffer', 'replay_buffer', 'anchor_buffer')):
                self.checkpointer.restore_buffers(checkpoint, running_checkpoint_path)
            if checkpoint.get('condition_log_z') is not None:
                self.condition_log_z = ConditionLogZTracker.from_state_dict(
                    checkpoint['condition_log_z'], current_step=self.step_ind)
                # config owns behavior: mixing-rate/trust hyperparams re-assert
                # from the live config on every resume (from_state_dict restores
                # the stored ones, which silently deadens the config knobs).
                # clip_beta deliberately excluded: z_grad_ema's accumulated
                # history is denominated in it (fixed-ruler reasoning).
                cz = getattr(self.args, 'condition_log_z', None)
                if cz is not None:
                    for key in ('min_visits', 'half_life_visits', 'trim_frac',
                                'max_batch_weight'):
                        val = getattr(cz, key, None)
                        if val is not None:
                            setattr(self.condition_log_z, key, val)
                # same reason: this is a fact about THIS run's energy function,
                # not stored state. from_state_dict builds a fresh tracker with
                # the False default, so without re-asserting it here the guard
                # against an implicit physical alias would vanish on every rewind.
                self._arm_phys_energy_guard()
                # same for the trainable mask, which from_state_dict leaves unset
                self._set_tracker_trainable()
            if self.row_store is not None:
                self._store_rewind(checkpoint_step)

        # set_state_dict above restored lr_ctrl (the scale and any ramp in
        # flight) from the healthy checkpoint, so the cut below compounds off
        # the rate recorded THERE, not off the live one: the descent cannot
        # outrun the checkpoint cadence, because each fire re-inflates to the
        # target's scale before halving it. `on_divergence` both counts and
        # CUTS (owner's two-tier decision, 2026-08-24; the note that once
        # stood here saying it does not cut predates that). The rewind budget
        # (max_reloads_per_1k_steps) is what stops a loop.
        self.lr_controller.on_divergence()

    def update_ema_model(self):
        """The conformer route's separate EMA copy (utils.keeps_ema_copy): one EMA step toward
        gfn_model while ema_decay is set; aliased to gfn_model while it is null. A no-op once
        ema_model IS gfn_model, which on every other route it always is."""
        if self.ema_model is self.gfn_model:
            return
        decay = getattr(self.args, 'ema_decay', None)
        if decay is not None:
            update_ema(self.gfn_model, self.ema_model, decay=decay)
        else:
            self.ema_model = self.gfn_model

    # -- the weight average (model.kind nf, ema_decay; utils.WeightAverage) ------------------------------------------
    # Evaluations read it (evaluation); training rollouts, replay and stored-row draws read the raw weights. One
    # update per optimizer step that moves the policy (step_loss); it restarts from the live weights at every stage
    # transition (protocol.StageProtocol.advance, after the on_enter actions), and the on_enter action start_from_ema
    # first makes the live weights the outgoing stage's average.

    def _announce_weight_average(self):
        wa = getattr(self, 'weight_avg', None)
        if wa is None:
            if not keeps_ema_copy(self):
                print("weight average (ema_decay): off -- evaluations read the raw weights", flush=True)
            return
        print(f"weight average (ema_decay): decay {wa.decay:g}, per-update decay min({wa.decay:g}, (1 + s) / (10 + s)), "
              f"s = {wa.steps} updates so far; evaluations read the average, training draws the raw weights; it "
              f"restarts at every stage transition (on_enter start_from_ema loads it first)", flush=True)

    def restart_weight_average(self, reason: str):
        """The average restarts from the live weights, s = 0 (StageProtocol.advance). No-op without one."""
        wa = getattr(self, 'weight_avg', None)
        if wa is None:
            return
        n = wa.steps
        wa.restart(self.gfn_model)
        print(f"weight average: restarted from the live weights ({reason}; the old one held {n} updates)",
              flush=True)

    def start_from_weight_average(self):
        """Stage action start_from_ema: the live weights become the average (then the transition restarts it)."""
        wa = getattr(self, 'weight_avg', None)
        if wa is None:
            raise ValueError("start_from_ema needs the weight average: ema_decay on model.kind nf")
        wa.load_into(self.gfn_model)
        print(f"start_from_ema: the live weights are now the average of {wa.steps} updates"
              + (" (an average of 0 updates is the live weights: nothing changed)" if wa.steps == 0 else ""),
              flush=True)

    def set_detect_anomaly(self, do_anomaly_detection: bool):
        if do_anomaly_detection:
            torch.autograd.set_detect_anomaly(True)  # for debugging

            def grad_check_hook(grad, name):
                if not torch.isfinite(grad).all():
                    raise RuntimeError(f"NaN/Inf gradient in {name}")
                return grad

            for p_name, p in self.gfn_model.named_parameters():
                if p.requires_grad:
                    p.register_hook(lambda g, n=p_name: grad_check_hook(g, n))

    def train_step(self,
                   step_type,  # 'fwd' | 'bwd' | 'replay' | 'fused'
                   ):
        discretizer = get_discretizer(trajectory_T(self.args))

        accum_target = self.args.fused_grad_accum_min_samples if step_type == 'fused' else 0
        # batch >= target degenerates to a plain unscaled step: accumulation
        # only engages BELOW the target (e.g. an OOM-cut batch under the
        # gradient-stability floor), so a large batch is never loss-scaled by
        # batch/target > 1
        accumulating = accum_target > self.batch_size
        if not accumulating:
            self.fused_accum_count = 0  # drop any partial cycle from before a batch jump
        self.fused_accum_count = getattr(self, 'fused_accum_count', 0)
        starting_new_cycle = (not accumulating) or (self.fused_accum_count == 0)

        if starting_new_cycle:
            # The ray's held-out rule, in the one place that knows where the
            # pending step's data starts. Under accumulation a step descends
            # SEVERAL host iterations' batches, so excluding only the last one
            # would score the ray on data its own gradient came from -- biased
            # high, and biased in the direction that licenses too-large steps.
            self._probe_exclude_from = int(self.step_ind)
            # flow (Z head) params live in optimizers['flow'] for non-fused steps and
            # as a dedicated param group of optimizers['fused'] for fused steps, so the
            # right owner zeroes them either way: skip the standalone flow optimizer on
            # fused steps (optimizers[step_type] == 'fused' already covers its group).
            if 'flow' in self.optimizers and step_type != 'fused':
                self.optimizers['flow'].zero_grad(set_to_none=True)
            self.optimizers[step_type].zero_grad(set_to_none=True)

        # The composite this step descends, for the ray to score. A single-branch
        # step is that branch at weight 1; `fused_train_step` overwrites this with
        # the weights it actually formed.
        if step_type != 'fused':
            self._probe_weights = {step_type: 1.0}

        if step_type == 'fwd':
            loss, crystal_batch, loss_dict = self.fwd_train_step(
                discretizer,
                return_exp=True,
                repeats=self.mode_repeats('fwd'),
                report_losses=True
            )
            self.fwd_step_count += 1
            current_step_count = self.fwd_step_count

        elif step_type == 'bwd':
            loss, loss_dict = self.bwd_train_step(
                discretizer,
                repeats=self.mode_repeats('bwd'),
                report_losses=True)
            self.bwd_step_count += 1
            current_step_count = self.bwd_step_count

        elif step_type == 'replay':
            loss, loss_dict = self.replay_train_step(
                discretizer,
                repeats=self.mode_repeats('replay'),
                report_losses=True)
            self.replay_step_count += 1
            current_step_count = self.replay_step_count

        elif step_type == 'fused':
            loss, sub_losses = self.fused_train_step(
                discretizer,
                report_losses=True)

        else:
            assert False

        if step_type == 'fwd':
            # churn on the fly -- the training policy's own rollout at the
            # training grid, which is what ORIGIN_ROLLOUT names
            self.manage_replay_buffer(loss_dict,
                                      crystal_batch,
                                      origin=ORIGIN_ROLLOUT)
            del crystal_batch

        reported_loss = loss.cpu().detach().item()

        # Step probe: snapshot policy params, let the optimizer step land, then
        # re-score a frozen held-out batch at alpha in {0, 1/2, 1} along the step
        # actually taken. Sensor only -- measure() restores every parameter it
        # touches bitwise, and a probe that finds no step (non-finite gradient,
        # or mid-accumulation) tallies 'nostep' and returns without reading.
        probe_armed = self._ray_probe_armed()

        if step_type == 'fused' and getattr(self, '_fused_step_gradless', False):
            # NO GRAPH (fused_train_step's zero-eligible fallback with no
            # gradient-carrying term): no backward, no optimizer step, and the
            # accumulation count is left where it was. An armed ray probe finds
            # the parameters unmoved and defers ('deferred_no_step').
            self._gradless_fused_steps = getattr(self, '_gradless_fused_steps', 0) + 1
        elif accumulating:
            self.fused_accum_count += self.batch_size
            do_step = self.fused_accum_count >= accum_target
            self.step_loss(step_type, loss * (self.batch_size / accum_target), do_step=do_step,
                           aux_scale=self.batch_size / accum_target)
            if do_step:
                self.fused_accum_count = 0
        else:
            self.step_loss(step_type, loss)

        if probe_armed:
            # Sub-batches are dealt lazily, one at a time, inside measure(): the
            # loop is sub-batch outer / alpha inner, so peak memory is one
            # sub-batch regardless of n_sub while every contrast stays within one
            # batch. Each sub-batch is one harvested record PER ACTIVE BRANCH, so
            # the composite is paired branch-by-branch as well as alpha-by-alpha.
            def _loss(drawn):
                return self._probe_loss(drawn, discretizer)

            # The diagnostic second scorer: same batch, path re-sampled from the
            # current P_B rather than replayed. See RayCalibration.dual_score.
            def _loss_fresh(drawn):
                return self._probe_loss(drawn, discretizer, resample=True)

            reading = self.ray_cal.measure(
                self._probe_dealer(), _loss,
                _loss_fresh if self.ray_cal.dual_score else None)
            if reading is not None:
                self.lr_controller.on_calibration(reading)

        if step_type == 'fused':
            self.record_fused_substep_losses(sub_losses)
        elif current_step_count % 10 == 0:
            self._update_rolling(loss_dict, loss, step_type)

        # torch.cuda.synchronize()
        self.update_ema_model()
        return reported_loss

    def _fwd_gates(self, deactivate_threshold, force_refresh):
        """(fwd_ran, fwd_active) for this fused step.

        fwd_ran gates the ROLLOUT -- and with it the z_fill stash and replay
        admission; fwd_active gates whether the forward loss carries any WEIGHT.
        They are separate because a rollout is worth paying for on its own (the
        Z pin and fresh buffer rows) even when the branch contributes no
        gradient.

        RARER ROLLOUTS (docs/design/rarer_rollouts.md). The forward branch is
        the only branch that calls the energy function during a training step
        -- bwd and replay score PRE-BUILT rows -- so running it on 1 in `every`
        steps removes ~all training-time MLIP calls. The other two branches
        train every step and renormalise between themselves; z_level_fill is
        armed only on the steps fwd actually ran, so log Z is snapped at every
        rollout and frozen in between (the safe shape: an unpinned interval is
        where a low-lagging Z is absorbed by the policy). The force-refresh
        must NOT run fwd under a cadence: at refresh_every 10 it would call the
        MLIP every 10 steps regardless of `every`, silently.

        fwd_active is DERIVED from fwd_ran on both branches, which reproduces
        today's table exactly: off-cadence it is the frac test (and a
        force-refresh-only run is detached, weight 0), on-cadence the stages
        that set a cadence pin fwd_frac at 0, so it is False."""
        rollout_every = int(getattr(self.protocol.stage, 'fwd_rollout_every', 0) or 0)
        z_pin_every = int(getattr(self.protocol.stage, 'z_pin_rollout_every', 0) or 0)
        z_pin = False
        if rollout_every > 0:
            # THE CADENCE IS ANCHORED TO THE STAGE, NOT TO THE ABSOLUTE COUNTER, so
            # the FIRST fused step of a cadenced stage always rolls out. That step
            # is the Z bootstrap: it is the only thing that pins log Z on entry
            # (phase 1 gives Z no gradient at all -- it opens at whatever the
            # checkpoint carried), and the same rollout seeds the replay buffer, so
            # the buffer is not drawn from empty for the first N steps either.
            #
            # `step_ind % every` looked equivalent only because the acceptance runs
            # SKIP phase 1 (skip_if), which puts stage entry at step 0 where
            # 0 % every == 0. A run that actually trains phase 1 and transitions at,
            # say, step 5000 gets 5000 % 7 = 4: four steps of phase 2 trained
            # against an MLE-era log Z before anything pinned it.
            #
            # Derived lazily rather than checkpointed: on a mid-stage resume the
            # anchor re-seeds to the resume step, which rolls out immediately. That
            # is what a restart should do anyway -- re-pin Z before training on it.
            if getattr(self, '_cadence_anchor_stage', None) != self.protocol.stage.name:
                self._cadence_anchor_stage = self.protocol.stage.name
                self._cadence_anchor = self.step_ind
            fwd_ran = ((self.step_ind - self._cadence_anchor) % rollout_every == 0)
            # REPLAY WARM-UP (stage.replay_warmup_rows): while the replay buffer
            # holds fewer TRAINABLE rows (held-out rows excluded) than this, every
            # step rolls out. The first step it holds enough latches it OFF for
            # the rest of the stage, and a shrinking buffer never re-arms it.
            # Read on every step, cadence step or not, so it releases on the
            # first step the count is met. Per-stage and NOT checkpointed: a
            # resume with a restored buffer is satisfied on its first step, a
            # weights-only start warms again.
            warm_rows = int(getattr(self.protocol.stage, 'replay_warmup_rows', 0) or 0)
            warmup = False
            if warm_rows > 0:
                if getattr(self, '_warmup_stage', None) != self.protocol.stage.name:
                    self._warmup_stage = self.protocol.stage.name
                    self._warmup_done = False
                if not self._warmup_done:
                    rb = getattr(self, 'replay_buffer', None)
                    is_val = getattr(rb, 'is_val', None)
                    n = 0 if rb is None else len(rb) - (int(is_val.sum()) if is_val is not None else 0)
                    if n >= warm_rows:
                        self._warmup_done = True
                        print(f"replay warm-up released at step {self.step_ind}: {n} "
                              f"trainable replay rows >= replay_warmup_rows {warm_rows}; "
                              f"rollouts return to 1 in {rollout_every}", flush=True)
                    else:
                        warmup = True
            if fwd_ran:
                self._last_rollout_step = self.step_ind
            elif warmup:
                # ahead of the triggers, so a bar never reports a reason for a
                # step that was rolling out anyway. A real rollout: it admits,
                # carries the sidecar, and is counted in the tally below.
                fwd_ran = True
                self._last_rollout_step = self.step_ind
                self._warmup_count = getattr(self, '_warmup_count', 0) + 1
            elif self._rollout_trigger_fires(rollout_every):
                fwd_ran = True
            # Z-PIN: an extra rollout purely to re-pin log Z, on its own cadence.
            # Its rows are kept OUT of replay (see the manage_replay_buffer guard)
            # and it carries no gradient, so the only thing it changes against the
            # same stage without it is how often Z was pinned.
            if not fwd_ran and z_pin_every > 0                     and (self.step_ind - self._cadence_anchor) % z_pin_every == 0:
                fwd_ran = z_pin = True
        else:
            fwd_ran = bool(self.fwd_frac >= deactivate_threshold
                           or (force_refresh and not self.protocol.mode_dormant('fwd')))
        if fwd_ran:
            # THE COST AXIS OF THE WHOLE DESIGN, counted rather than inferred.
            # Energy calls per training step == rollout rate, because the forward
            # branch is the only branch that calls the energy function. Counted
            # here so it covers every path that produces a rollout: the cadence,
            # an off-cadence trigger, and the un-cadenced case (where it is 1.0
            # by construction, which is the baseline the savings are against).
            self._rollout_count = getattr(self, '_rollout_count', 0) + 1
            # ...and a CUMULATIVE total, because a per-window figure cannot
            # measure an interval longer than the window. See the report block.
            if getattr(self, '_rollout_total_stage', None) != self.protocol.stage.name:
                self._rollout_total_stage = self.protocol.stage.name
                self._rollout_total = 0
                self._rollout_total_from = self.step_ind
            self._rollout_total = getattr(self, '_rollout_total', 0) + 1
            if z_pin:
                # counted INSIDE the rollout tally (a z-pin is a real energy call
                # and the cost axis must not under-report it) and again on its own,
                # so the extra calls this knob buys are attributable.
                self._z_pin_count = getattr(self, '_z_pin_count', 0) + 1
        # a z-pin never carries weight: it exists for the stash, not the gradient
        return (fwd_ran,
                bool(fwd_ran and not z_pin and self.fwd_frac >= deactivate_threshold),
                z_pin)

    #: (key, default, direction) -- direction 'above' fires when the reading
    #: EXCEEDS the bar, 'below' when it falls under it. 0/None disables a bar.
    #: NO Z BAR. There is no live estimate of log Z's fixed point between
    #: rollouts -- the root is a property of a FRESH batch, and getting one IS the
    #: rollout. Two candidates were tried and both rejected: sqrt(q*elapsed)
    #: measures nothing (the backstop period respelled in nats), and the signed
    #: drift off birth_log_pf is only the P_F half, since learn_pb re-scores
    #: log_pb on every draw too. So the unpinned Z interval is bounded OPEN-LOOP,
    #: by fwd_rollout_every alone. That is a real limit of the design.
    ROLLOUT_TRIGGERS = (('drift_std_max', 'above'), ('ess_min', 'below'),
                        ('val_gap_max', 'above'), ('occupancy_min_batches', 'below'))

    def _rollout_trigger_reading(self, key, elapsed):
        """The live value each trigger compares against its bar, or None when it
        cannot be read yet (a missing reading NEVER fires -- an unmeasured
        quantity is not evidence of a problem)."""
        if key == 'drift_std_max':
            return getattr(self, '_replay_drift_std', None)
        if key == 'ess_min':
            return self.metric_tracker.get('replay', 'policy_drift_ess_frac')
        if key == 'val_gap_max':
            return self.metric_tracker.get('replay', 'val_gap_nats')
        if key == 'occupancy_min_batches':
            n = self._replay_rows()
            return (float(n) / max(self.batch_size, 1)) if n is not None else None
        return None

    def _rollout_trigger_fires(self, rollout_every):
        """Should an OFF-CADENCE step run an extra rollout?

        `fwd_rollout_every` is the BACKSTOP period, deliberately loose; these
        bars are what actually set the cadence, so a run spends rollouts where
        the state says it needs them rather than on a clock. Each bar answers a
        different failure, and each is reported under its own name so a run says
        WHY every off-cadence rollout happened:

          drift_std_max   replay/policy_drift_std -- the stored rows are far
                          off-policy. A rollout DILUTES (fresh rows in), it does
                          not evict; the hazard timescale is the stronger
                          actuator for staleness (replay_occupancy_and_cadence.md).
          ess_min         replay/policy_drift_ess_frac -- the same failure as a
                          fraction rather than nats; scale-free across systems.
          val_gap_max     replay/val_gap_nats -- the buffer is being memorised.
                          A rollout RAISES the admission rate and so LOWERS
                          reuse (= draws/admissions), which is the correct
                          actuator for this one.
          occupancy_min_batches   len(replay_buffer)/batch_size -- the draw has
                          too little to draw from. O >= B is a hard requirement
                          (each step draws a full batch); this is what a loose
                          period violates first.

        The minimum two-step gap is a PLACEMENT bound, not a cost bound: the
        readings are taken before this step's admission, so without it a
        chronically tripped bar fires at step 1 of every window and turns the
        cadence into rollouts at 0 and 1 (mod N).

        Nothing here is serialized: a resume re-reads at the next measurement,
        so every read goes through a default and a None reading never fires.
        """
        bars = getattr(self.protocol.stage, 'fwd_rollout_triggers', None) or {}
        if not bars:
            return False
        last = getattr(self, '_last_rollout_step', None)
        elapsed = (self.step_ind - last) if last is not None else self.step_ind
        fired = []
        for key, direction in self.ROLLOUT_TRIGGERS:
            bar = bars.get(key)
            if bar is None or float(bar) <= 0:
                continue
            v = self._rollout_trigger_reading(key, elapsed)
            if v is None or not math.isfinite(float(v)):
                continue
            v = float(v)
            if (v > float(bar)) if direction == 'above' else (v < float(bar)):
                fired.append((key, v, float(bar)))
        if not fired:
            return False
        if last is not None and elapsed < 2:
            return False
        self._last_rollout_step = self.step_ind
        counts = getattr(self, '_rollout_trigger_counts', None)
        if counts is None:
            counts = self._rollout_trigger_counts = {}
        for key, v, bar in fired:
            counts[key] = counts.get(key, 0) + 1
        why = ', '.join(f"{k} {v:.3f} vs {b:.3f}" for k, v, b in fired)
        print(f"fwd rollout triggered at step {self.step_ind} ({why}); "
              f"backstop period {rollout_every}, {elapsed} steps since the last rollout",
              flush=True)
        return True

    def fused_train_step(self,
                         discretizer,
                         report_losses: bool = True):
        """
        Fires fwd, bwd, and replay steps together and fuses their losses into a
        single weighted-sum loss (weighted by fwd_frac/bwd_frac/replay_frac),
        backed by its own optimizer -- the stage's balance rules move the fracs,
        which act here as loss weights rather than throughput shares.

        A branch whose frac has fallen below controller.deactivate_threshold is skipped
        entirely (not just down-weighted) to save its compute; the remaining active
        branches' weights are renormalized to sum to 1. Since the three fracs always sum
        to 1, at least one is guaranteed to survive as long as the threshold is < 1/3.

        Every controller.refresh_every steps, each NON-DORMANT branch (a branch some
        rule or exit term actually reads -- protocol.mode_dormant) is force-evaluated
        regardless of its frac, so its rolling metric_tracker stats don't go stale. A
        force-evaluated branch that's still below threshold contributes zero weight to
        the fused loss -- it's run only to refresh its stats, not for gradient.
        """
        # replay joins the fused loss only in stages whose balance can boost it
        # (mode_boostable, derived from the rule list -- the old 'fused stages only'
        # check): a stage that never boosts replay pins its frac at zero, and
        # the gate additionally keeps force_refresh from burning a replay pass
        # (and polluting its rolling stats) on a branch that isn't part of the stage
        replay_available = (self.protocol.mode_boostable('replay')
                            and (self._replay_rows() or 0) > 0)
        # per-stage override first (stage.deactivate_threshold), global default
        # otherwise -- pairs with the stage's min_fracs so each phase states
        # explicitly which modes may switch off (a min_frac at or above the
        # deactivate threshold = that mode is never skipped)
        stage_deact = self.protocol.stage.deactivate_threshold
        deactivate_threshold = (self.args.controller.deactivate_threshold
                                if stage_deact is None else stage_deact)

        self.fused_step_count = getattr(self, 'fused_step_count', 0) + 1
        force_refresh = self.fused_step_count % self.args.controller.refresh_every == 0

        sub_losses = {}
        weights = {}

        # THE LIVE SLOTS START EMPTY. They are cleared at the end of the step
        # too, but writers can run between steps (the host loop's z_calibration
        # tick, the ray probe), so a slot no branch refills this step must read
        # as MISSING, never as another step's rows.
        self.gfn_model._live_fwd = None
        self.gfn_model._live_bwd = None
        self.gfn_model._live_replay = None
        # score matching (gflownet_losses.py aux terms) and the pathwise terms' gradients: each branch call below
        # writes its own
        self.gfn_model._aux_terms = None
        self.gfn_model._pathwise_grads = None
        self._pathwise_pending = None
        # which branch's live rows pair with bwd's in the pooled term below
        pooled_src = getattr(self.args.fwd_loss_coeffs, 'pooled_source', 'fwd') or 'fwd'
        if pooled_src not in POOLED_SOURCES:
            raise ValueError(f"fwd_loss_coeffs.pooled_source={pooled_src!r}; must be one "
                             f"of {POOLED_SOURCES}")

        fwd_ran, fwd_active, fwd_z_pin = self._fwd_gates(deactivate_threshold,
                                                         force_refresh)
        # FORWARD Z SIDECAR (stage.fwd_z_sidecar): on a rollout that is not a
        # z-pin, the forward loss joins the fused loss at weight 1, OUTSIDE the
        # frac mix (added beside the pooled term below). fwd has no frac on
        # such a stage -- Stage refuses every way it could reach the mix -- so a
        # weighted forward branch here would count the same loss twice.
        sidecar = (bool(getattr(self.protocol.stage, 'fwd_z_sidecar', False))
                   and fwd_ran and not fwd_z_pin)
        if sidecar and fwd_active:
            raise RuntimeError(
                f"stage '{self.protocol.stage.name}': fwd_z_sidecar with the forward "
                f"branch ACTIVE (fwd_frac {self.fwd_frac:g} >= {deactivate_threshold:g}); "
                f"its loss would enter the frac mix and the sidecar both.")
        if fwd_ran:
            fwd_loss, crystal_batch, fwd_loss_dict = self.fwd_train_step(
                discretizer,
                return_exp=True,
                repeats=self.mode_repeats('fwd'),
                report_losses=report_losses)
            if not (fwd_active or sidecar):  # force-refresh only -- keep its graph out of the fused loss
                fwd_loss = fwd_loss.detach()
            sub_losses['fwd'] = (fwd_loss, fwd_loss_dict, fwd_active)
            weights['fwd'] = self.fwd_frac if fwd_active else 0.0
            # this branch's own logw, for the free Z re-level -- see z_level_fill
            self._stash_z_fill_logw(fwd_loss_dict)
            # FILL BEFORE THE OTHER BRANCHES. With the forward loss detached,
            # log_Z is in no live graph yet, so the pin lands here and the bwd
            # and replay residuals below are computed against the pinned level;
            # the host loop's post-step fill then finds the stash consumed. Left
            # at the post-step site, the pin described the pre-update policy and
            # landed after an optimizer step on Z taken against the stale level.
            # With a live forward loss (fwd_active or the sidecar) log_Z is
            # already in fwd's graph, so the post-step site still owns the fill.
            if not (fwd_active or sidecar):
                self.z_level_fill()

        # ALIGNED PER-CONDITION DRAW (stage.condition_draw). ONE condition set
        # per step, chosen after the rollout and before either buffer is drawn
        # (this step's admission lands at the end of the step, so its rows are
        # not in it); bwd then draws prior_rows and replay replay_rows rows per
        # chosen condition. With no eligible condition (e.g. an empty replay
        # buffer at stage entry) replay is skipped -- its share folds into bwd
        # below, as for an unpopulated buffer -- and bwd draws as it does today.
        cond_draw = None
        cond_spec = getattr(self.protocol.stage, 'condition_draw', None)
        if cond_spec:
            cids = self._choose_draw_conditions(cond_spec)
            if cids.size:
                cond_draw = dict(cond_spec, cids=cids)
            else:
                replay_available = False

        # a DORMANT mode (protocol.mode_dormant: nothing in this stage's rules
        # or exit trigger reads its rolling stats) skips its force-refresh
        # entirely -- a full rollout every refresh_every steps purely to keep
        # unread stats fresh is the dominant waste in a stage that doesn't use
        # them (the old forward-first stage-A bwd_dormant, generalized). Stats
        # just start stale in the next stage and populate once it reads them.
        bwd_refresh = force_refresh and not self.protocol.mode_dormant('bwd')
        bwd_active = self.bwd_frac >= deactivate_threshold
        if bwd_active or bwd_refresh:
            # ALIGNMENT: hand the forward batch's conditions to the backward
            # draw. Without it the two branches share only Gf*Gb/K conditions
            # (212 of 5265 measured, ~19% of rows) and the cross-branch pooled
            # term degenerates to each branch's own on the other 81%. Only
            # requested when that term is actually on, so every other stage
            # keeps the broad independent draw it was tuned for. Forward source
            # only: replay runs AFTER bwd, so bwd cannot be aligned to it here.
            # Not on a step the aligned draw serves: its condition set is the
            # alignment there.
            _tgt = None
            if cond_draw is None and pooled_src == 'fwd' and \
                    float(getattr(self.args.fwd_loss_coeffs, 'pooled_vg', 0.0) or 0.0) > 0:
                _lf = getattr(self.gfn_model, '_live_fwd', None)
                if _lf is not None and _lf.get('condition_id') is not None:
                    _tgt = _lf['condition_id'].detach().cpu().numpy()
            bwd_loss, bwd_loss_dict = self.bwd_train_step(
                discretizer,
                repeats=self.mode_repeats('bwd'),
                report_losses=report_losses,
                target_cids=_tgt,
                **({'condition_draw': cond_draw} if cond_draw is not None else {}))
            if not bwd_active:
                bwd_loss = bwd_loss.detach()
            sub_losses['bwd'] = (bwd_loss, bwd_loss_dict, bwd_active)
            weights['bwd'] = self.bwd_frac if bwd_active else 0.0

        if replay_available:
            replay_active = self.replay_frac >= deactivate_threshold
            if replay_active or (force_refresh and not self.protocol.mode_dormant('replay')):
                replay_loss, replay_loss_dict = self.replay_train_step(
                    discretizer,
                    repeats=self.mode_repeats('replay'),
                    report_losses=report_losses,
                    **({'condition_draw': cond_draw} if cond_draw is not None else {}))
                if not replay_active:
                    replay_loss = replay_loss.detach()
                sub_losses['replay'] = (replay_loss, replay_loss_dict, replay_active)
                weights['replay'] = self.replay_frac if replay_active else 0.0
        elif bwd_active:  # buffer not populated yet - fold its share into backward, as the alternating controller does
            weights['bwd'] += self.replay_frac

        assert sub_losses, "fused_train_step deactivated all three branches -- controller.deactivate_threshold must be < 1/3"

        total_weight = sum(weights.values())
        fused_loss = sum((weights[k] / total_weight) * sub_losses[k][0]
                         for k in sub_losses if weights[k] > 0)

        # CROSS-BRANCH POOLED VarGrad. Added OUTSIDE the frac-weighted sum on
        # purpose: it is not a branch term, it spans two, and scaling it by
        # either branch's share would make its gain a function of the balance
        # controller. Its coefficient and its knee are its own -- see
        # pooled_condition_vargrad on why the knee cannot be inherited.
        self._pooled_stats = {}
        pooled_coeff = float(getattr(self.args.fwd_loss_coeffs, 'pooled_vg', 0.0) or 0.0)
        if not getattr(self, '_pooled_coeff_announced', False):
            self._pooled_coeff_announced = True
            print('pooled VarGrad: resolved pooled_vg = %r (0 = term OFF)' % pooled_coeff, flush=True)
        if pooled_coeff > 0:
            # FIRST SIDE = pooled_source's slot. The estimator calls it "f"
            # throughout: pooled_ratio is then bwd's share against it, and
            # pooled_within_f is within-first -- replay's rows under 'replay'.
            first = getattr(self.gfn_model, f'_live_{pooled_src}', None)
            pooled_rows, pooled_stats = pooled_condition_vargrad(
                first,
                getattr(self.gfn_model, '_live_bwd', None),
                beta=float(getattr(self.args.fwd_loss_coeffs, 'pooled_beta', 40.0)),
                ratio=float(getattr(self.args.fwd_loss_coeffs, 'pooled_ratio', 0.5)),
                bridge_only=float(getattr(
                    self.args.fwd_loss_coeffs, 'pooled_bridge_only', 0.0) or 0.0) > 0.5,
                thin_by_condition=float(getattr(
                    self.args.fwd_loss_coeffs, 'pooled_thin_by_condition', 1.0)) > 0.5,
                center=getattr(self.args.fwd_loss_coeffs, 'pooled_center', 'mean') or 'mean',
                beta_fwd=(None if getattr(self.args.fwd_loss_coeffs, 'pooled_beta_fwd', None) is None
                          else float(self.args.fwd_loss_coeffs.pooled_beta_fwd)))
            # ANNOUNCED ONCE PER STATE, not once per process: at a stage entry the
            # aligned draw has no eligible condition (the replay buffer's first
            # rows land at the end of step 0), so a once-only line reads INERT
            # for a term that is ACTIVE from step 1. At most two lines, so a
            # cadenced fwd source that flips every rollout does not print each flip.
            state = 'ACTIVE' if pooled_rows is not None else 'INERT'
            announced = getattr(self, '_pooled_announced', set())
            if state not in announced:
                self._pooled_announced = announced | {state}
                lb = getattr(self.gfn_model, '_live_bwd', None)
                why = (' (cond_draw: no eligible condition this step)'
                       if state == 'INERT' and cond_spec and cond_draw is None else '')
                print(f"pooled VarGrad: coeff {pooled_coeff} centre "
                      f"{getattr(self.args.fwd_loss_coeffs, 'pooled_center', 'mean') or 'mean'} beta "
                      f"{getattr(self.args.fwd_loss_coeffs, 'pooled_beta', None)} ratio "
                      f"{getattr(self.args.fwd_loss_coeffs, 'pooled_ratio', None)} "
                      f"bridge_only "
                      f"{getattr(self.args.fwd_loss_coeffs, 'pooled_bridge_only', None)} | "
                      f"source {pooled_src}: live_{pooled_src} {'ok' if first else 'MISSING'} "
                      f"live_bwd {'ok' if lb else 'MISSING'} | "
                      f"term {state}{why} at step {getattr(self, 'step_ind', None)}",
                      flush=True)
            if pooled_rows is not None:
                fused_loss = fused_loss + pooled_coeff * pooled_rows.mean()
                pooled_stats['pooled_vg'] = pooled_rows.mean().detach()
                self._pooled_stats = {k: float(v.detach().cpu())
                                      for k, v in pooled_stats.items()}
                # the last step's values are one draw's; these three are also kept as
                # means over every step since the last log (log_metrics publishes *_avg)
                acc = self.__dict__.setdefault('_pooled_running', {})
                for key in POOLED_RUNNING_KEYS:
                    if key in self._pooled_stats:
                        total, n = acc.get(key, (0.0, 0))
                        acc[key] = (total + self._pooled_stats[key], n + 1)
            # published whenever the term is ON, active or inert, so a run says
            # which branch it paired with bwd
            self._pooled_stats['pooled_source_replay'] = float(pooled_src == 'replay')
        if sidecar:
            fused_loss = fused_loss + sub_losses['fwd'][0]
            self._sidecar_count = getattr(self, '_sidecar_count', 0) + 1
        # SCORE MATCHING (<branch>_loss_coeffs.score): added OUTSIDE the frac mix at its own coefficient, like the
        # pooled term, and only from a branch that trained this step (a force-refresh-only branch's terms are dropped
        # with its loss). fwd trains here on its rollouts whether or not its TB terms are frozen to a Z sidecar.
        aux = self.gfn_model._aux_terms or {}
        self.gfn_model._aux_terms = None
        trained = {'fwd': fwd_ran and (fwd_active or sidecar),
                   'bwd': 'bwd' in sub_losses and sub_losses['bwd'][2],
                   'replay': 'replay' in sub_losses and sub_losses['replay'][2]}
        for name, term in aux.items():
            if term is not None and trained.get(name.split('_')[0], False):
                fused_loss = fused_loss + term
        # PATHWISE REVERSE KL (<branch>_loss_coeffs.pathwise / pathwise_norm_frac): parameter gradients, added by
        # step_loss after the fused backward at each term's dose (_apply_pathwise_grads), OUTSIDE the frac mix. bwd
        # and replay (off-policy: their stored rows regenerated) only from a branch that trained this step; fwd
        # (on-policy) draws its own rows here on EVERY fused step, not on the rollout cadence, whatever the forward
        # branch's freeze_policy or sidecar: it is a policy term of its own.
        fwd_pw = pathwise_settings(self.args.fwd_loss_coeffs)
        if fwd_pw is not None:
            self._pathwise_fresh_step(fwd_pw)
        pw_terms = self.gfn_model._pathwise_grads or {}
        self.gfn_model._pathwise_grads = None
        pw_trained = {**trained, 'fwd': fwd_pw is not None}
        pw_terms = {k: v for k, v in pw_terms.items() if pw_trained.get(k, False) and v['grads'] is not None}
        self._pathwise_pending = pw_terms or None
        # NOTHING TO DESCEND. The aligned draw's zero-eligible fallback on a stage
        # whose bwd and replay blocks carry no term of their own (the pooled term
        # and the sidecar are the whole gradient -- var_conditioning): off the
        # rollout cadence such a step runs bwd alone, its loss is
        # get_gfn_backward_loss's zeros fallback, and there is no graph to
        # backpropagate. train_step takes no optimizer step on it (counted as
        # cond_draw/no_grad_steps) rather than let backward() raise. THAT FALLBACK
        # ONLY: a grad-free fused loss on any other step is a wiring fault and
        # still raises in step_loss.
        self._fused_step_gradless = (bool(cond_spec) and cond_draw is None
                                     and torch.is_tensor(fused_loss)
                                     and not fused_loss.requires_grad
                                     and not self._pathwise_pending)
        if self._fused_step_gradless and not getattr(self, '_gradless_announced', False):
            self._gradless_announced = True
            print(f"fused step {getattr(self, 'step_ind', None)}: no condition eligible for "
                  f"the aligned draw and no gradient-carrying term -- no optimizer step "
                  f"(counted as cond_draw/no_grad_steps; printed once)", flush=True)
        # never let a later step read this step's tensors
        self.gfn_model._live_fwd = None
        self.gfn_model._live_bwd = None
        self.gfn_model._live_replay = None
        # THE COMPOSITE THE STEP DESCENDS, handed to the ray sensor exactly as
        # formed rather than reconstructed from the fracs. Reconstruction would
        # miss both corrections above: an unavailable replay branch folds its
        # share into bwd, and a force-refresh-only branch contributes zero.
        self._probe_weights = {k: weights[k] / total_weight
                               for k in sub_losses if weights[k] > 0}

        if fwd_ran:
            # A Z-PIN ROLLOUT IS NOT INTAKE. Admitting it would put the extra
            # rollouts back into the buffer and re-couple pin frequency to buffer
            # freshness -- the exact confound the key exists to break.
            if not fwd_z_pin:
                # churn on the fly -- the fused step's own forward rollout
                self.manage_replay_buffer(fwd_loss_dict,
                                          crystal_batch,
                                          origin=ORIGIN_ROLLOUT)
            del crystal_batch

        return fused_loss, sub_losses

    def record_fused_substep_losses(self, sub_losses):
        # *_step_count means "times trained on" -- it paces buffer churn via
        # bwd_step_delta/replay_step_delta -- so a force-refresh-only run
        # (trained=False, zero weight in the fused loss) must not advance it.
        # Its rolling stats update unconditionally instead: fresh stats are the
        # run's whole purpose, and its frozen counter would otherwise pin the
        # %10 gate open or shut forever.
        for sub_type, (sub_loss, loss_dict, trained) in sub_losses.items():
            # unconditional, ahead of the %10 gate: the probe's whole purpose is
            # to sample faster than that gate allows (no-op unless armed)
            self._per_step_probe(loss_dict, sub_type)
            if trained:
                count = getattr(self, f'{sub_type}_step_count') + 1
                setattr(self, f'{sub_type}_step_count', count)
                if count % 10 == 0:
                    self._update_rolling(loss_dict, sub_loss, sub_type)
            else:
                self._update_rolling(loss_dict, sub_loss, sub_type)

    def _ramp_params(self):
        """
        (ramp_floor, ramp_width) from buffers.prior_buffer, validated so a
        degenerate ramp fails loudly at read time instead of silently zeroing
        or inverting under_coverage. Both live in ENERGY units of depth
        d = E - E*_c above each sample's own condition's best known energy:

            w_raw(d) = clamp((ramp_floor - d) / ramp_width, 0, 1)

        i.e. weight 0 for d >= ramp_floor (only samples within ramp_floor of
        their conditional minimum contribute at all), ramping linearly to 1 at
        d = ramp_floor - ramp_width, flat at 1 from there down to the minimum.
        ramp_width is the width of the transition band ANCHORED AT THE FLOOR
        -- not a second independent depth -- so validity is just
        0 < ramp_width <= ramp_floor and no subtraction of two config values
        can flip the ramp's sign (the legacy floor_range/knee_range pair
        silently inverted whenever knee > floor, zeroing under_coverage on
        every batch of good samples). Legacy configs still carrying
        ramp_floor_range/ramp_knee_range are converted (floor = floor_range,
        width = floor_range - knee_range) and pass through the same
        validation, so an inverted legacy pair now crashes instead.
        Returns (None, None) when the ramp is unconfigured.
        """
        cfg = getattr(getattr(self.args, 'buffers', None), 'prior_buffer', None)
        if cfg is None:
            return None, None
        floor = getattr(cfg, 'ramp_floor', None)
        width = getattr(cfg, 'ramp_width', None)
        if floor is None and width is None:  # legacy key names
            floor = getattr(cfg, 'ramp_floor_range', None)
            knee = getattr(cfg, 'ramp_knee_range', None)
            if floor is None and knee is None:
                return None, None
            width = None if (floor is None or knee is None) else floor - knee
        if floor is None or width is None:
            raise ValueError(
                f"prior_buffer ramp half-configured: need both ramp_floor and ramp_width "
                f"(got ramp_floor={floor}, ramp_width={width})")
        if not (0 < width <= floor):
            raise ValueError(
                f"prior_buffer ramp misconfigured: need 0 < ramp_width <= ramp_floor, "
                f"got ramp_floor={floor}, ramp_width={width} "
                f"(if using legacy keys, ramp_knee_range must be < ramp_floor_range)")
        return floor, width

    def _reward_ramp_kwargs(self, condition_id=None):
        """
        reward_floor/ramp_width for quick_tb_stats' weighted under_coverage:
        the _ramp_params depth-space ramp translated into per-sample reward
        space, expressed relative to the current best anchor reward rather
        than as absolute numbers -- so the ramp automatically tracks the
        achievable reward scale as it rises over training. Given
        anchor_buffer's PER-CONDITION current max M_c (each sample in
        `condition_id` looked up against its own condition's anchors, via
        _per_condition_max), depth d = M_c - log_r at temperature 1, so:

            reward_floor = M_c - ramp_floor   (weight 0 at or below)
            -> weight saturates to 1 at reward_floor + ramp_width,
               and stays at 1 all the way up through M_c.

        Per-condition rather than a single buffer-wide max because conditions
        can sit on very different achievable reward scales (e.g. under
        temperature_conditioning=True) -- a global max would let the
        best-off condition's scale gate every other condition's ramp.
        Conditions with no anchors yet fall back to the buffer-wide max.
        Falls back to (None, None) -- quick_tb_stats' old uniform-RMS behavior
        -- until there's an anchor buffer (and condition_id) to anchor the scale to.
        """
        anchor_buffer = getattr(self, 'anchor_buffer', None)
        if anchor_buffer is None or len(anchor_buffer) == 0 or condition_id is None:
            return dict(reward_floor=None, ramp_width=None)

        floor, width = self._ramp_params()
        if floor is None:
            return dict(reward_floor=None, ramp_width=None)

        condition_id = torch.as_tensor(condition_id)
        query_ids = condition_id.detach().cpu().long().flatten()
        anchor_max = _per_condition_max(anchor_buffer.condition_id, anchor_buffer.reward, query_ids)
        missing = ~torch.isfinite(anchor_max)
        if missing.any():
            anchor_max = anchor_max.clone()
            anchor_max[missing] = anchor_buffer.reward.max()

        return dict(reward_floor=(anchor_max - floor).to(condition_id.device),
                    ramp_width=width)

    def _condition_energy_floor(self, condition_id):
        """
        Per-sample best-known energy for that sample's own condition_id --
        the E_min(condition) baseline manage_prior_buffer's admission gate
        and reach trigger measure relative excess against, instead of an
        absolute reward threshold (mirrors AnchorBuffer.admit's per-condition
        energy gate; see _per_condition_min). Prefers condition_log_z's
        persistent best_energy, since it's updated from every fwd-eval batch
        and so sees a strict superset of what the anchor buffer's own
        (thinned) per-condition min sees; falls back to the anchor buffer's
        per-condition min when the tracker isn't configured. A condition with
        no observations from either source gets +inf, the same convention
        _per_condition_min/AnchorBuffer.admit use, so its first sample is
        always admitted regardless of margin. Returns None only when neither
        source exists yet at all (pre-bootstrap), signaling callers to fall
        back to the absolute reward_min floor. Result is moved back onto
        condition_id's original device, so it can be compared directly
        against energy computed upstream on either CPU (fwd-eval-sourced
        batches) or GPU (top_up_prior_from_anchors' freshly-rescored batch)
        without callers having to think about it.
        """
        condition_id = torch.as_tensor(condition_id)
        device = condition_id.device
        condition_id = condition_id.detach().cpu().long().flatten()

        tracker = getattr(self, 'condition_log_z', None)
        if tracker is not None:
            best_energy, mask = tracker.lookup_best_energy(condition_id)
            return torch.where(mask, best_energy, torch.full_like(best_energy, float('inf'))).to(device)

        anchor_buffer = getattr(self, 'anchor_buffer', None)
        if anchor_buffer is not None and len(anchor_buffer) > 0:
            return _per_condition_min(anchor_buffer.condition_id, anchor_buffer.energy, condition_id).to(device)

        return None

    def _per_step_probe(self, loss_dict, sub_type):
        """EVERY-STEP capture of the flat-direction coordinates, for the one
        test that the ordinary 1-in-10 logging cannot do.

        [[flat-direction-limit-cycle-phase2]] leaves one degeneracy open: every
        scalar is logged 1-in-10, and a true ~2.004-step mode (edge-of-stability
        period 2) sampled at that cadence aliases to a clean ~550-step
        sinusoid, which is exactly what the ripple looks like. A lag problem and
        a curvature problem want opposite fixes, so this has to be settled
        before any mechanism work. The discriminator is the lag-1
        autocorrelation of the DETRENDED per-step series:

            true ~550-step mode  -> rho_1 close to +1
            aliased 2-step mode  -> rho_1 close to -1

        Off unless per_step_probe_steps > 0, and it captures a bounded window
        (start at the first step taken, run for N steps, dump, stop) so it can
        never grow without limit on a long run. Cost while armed is two
        reductions over flow_states -- the same ones _update_rolling already
        does -- which is negligible against a rollout.

        Deliberately raw per-step values, no EMA and no tracker: the tracker is
        an EMA whose smoothing is precisely what would destroy a 2-step mode.
        """
        n = int(getattr(self.args, 'per_step_probe_steps', 0) or 0)
        if n <= 0 or sub_type != 'fwd':
            return
        buf = getattr(self, '_probe_buf', None)
        if buf is None:
            buf = self._probe_buf = []
            self._probe_start = self.step_ind
        if self.step_ind - self._probe_start >= n:
            return
        states = loss_dict.get('flow_states')
        if states is None or states.ndim != 3:
            return
        # CALIBRATION PANEL, not just the variance coordinates. The first probe
        # run (vlqklgmy) captured step_var/terminal_var only and came back
        # near-white at T=10 -- but [[flat-direction-limit-cycle-phase2]] already
        # says that at T=10 the ~120 step-dims are ~6x stiffer, the noise budget
        # cannot move, and the mode surfaces in slope_err/intercept_err instead.
        # So that null was measured on an observable predicted to be quiet.
        # These come from the same quick_tb_stats _update_rolling uses; one extra
        # call per step while armed is cheap against a rollout.
        cal = {}
        # the same centre _update_rolling uses: the persistent target when the loss
        # reads one, the learned head otherwise
        _pz = loss_dict.get('log_z_target')
        _pz = loss_dict['log_Z'] if _pz is None else _pz
        try:
            cal = quick_tb_stats(
                loss_dict['log_pf'], loss_dict['log_pb'],
                _pz, loss_dict['log_r'],
                clip_beta=getattr(getattr(self.args, f'{sub_type}_loss_coeffs'),
                                  'beta', None),
                condition_id=loss_dict.get('condition_id'),
                worst_quantile=self.args.conditional_worst_quantile,
                **self._reward_ramp_kwargs(loss_dict.get('condition_id')))
        except Exception:
            pass  # a diagnostic probe must never be able to kill a run
        row = [float(self.step_ind),
               float(states[:, -1].var(dim=0).mean()),
               float((states[:, 1:] - states[:, :-1]).pow(2).mean())
               if states.shape[1] > 1 else float('nan'),
               float(getattr(self, 'last_grad_norm_pre_clip', float('nan')) or float('nan')),
               float(cal.get('slope_err', float('nan'))),
               float(cal.get('intercept_err', float('nan'))),
               float(cal.get('scatter_err', float('nan'))),
               float(cal.get('tb_err', float('nan')))]
        buf.append(row)
        if self.step_ind - self._probe_start == n - 1:
            import numpy as _np
            path = os.path.join(self.args.checkpoints_dir,
                                f'per_step_probe_{self.args.run_name}.npz')
            arr = _np.asarray(buf, dtype=float)
            _np.savez(path, probe=arr,
                      columns=_np.array(['step', 'terminal_var', 'step_var',
                                         'grad_norm_pre_clip', 'slope_err',
                                         'intercept_err', 'scatter_err', 'tb_err']))
            print(f"per-step probe: wrote {arr.shape[0]} rows to {path}")

    def _update_rolling(self, loss_dict, sub_loss, sub_type):
        # CENTRE THE DIAGNOSTICS ON THE Z THE LOSS USES. Under tb_z_source 'persistent' the
        # residual in get_tb_loss is u - ema_logw(c), while log_Z_learned is trained by no
        # branch -- its conditional scalarMLP only drifts because the conditioner it reads
        # trains. Handing that to quick_tb_stats made tb_resid, tb_resid_clipped, tb_err,
        # tb_err_worst, cond_tb_err, scatter/slope/intercept_err and the coverage family all
        # measure a centre the objective never touches (measured 2026-09-25 on ctb25_tb_f:
        # fwd/tb_resid_clipped tracked log_Z_learned minus jensen_z exactly). Nothing is lost
        # by switching -- log_Z_learned and jensen_z are both still logged and their
        # difference IS the old unclipped tb_resid.
        _z = loss_dict.get('log_z_target')
        _z = loss_dict['log_Z'] if _z is None else _z
        # a reward-free draw (an MLE-only stage, get_gfn_backward_loss log_r None) has no log w to read
        stats = {} if 'log_r' not in loss_dict else quick_tb_stats(
            loss_dict['log_pf'], loss_dict['log_pb'], _z, loss_dict['log_r'],
            clip_beta=getattr(getattr(self.args, f'{sub_type}_loss_coeffs'), 'beta', None),
            condition_id=loss_dict.get('condition_id'),
            worst_quantile=self.args.conditional_worst_quantile,
            **self._reward_ramp_kwargs(loss_dict.get('condition_id')))
        stats.update({k: v.item() for k, v in loss_dict.items() if k not in
                      ['log_pf', 'log_pb', 'log_Z', 'log_r', 'losses', 'flow_states', 'resid', 'condition_id',
                       'log_T_tensor', 'log_z_target', 'mle_rows']})
        stats.update({'loss': sub_loss.cpu().detach().item()})
        stats.update({'log_Z_learned': loss_dict['log_Z'].cpu().mean().detach().item()})
        # NB the condition-aware metrics -- 'logw_std_within' (the clean
        # per-direction convergence signal, vs the batch-wide 'logw_std' that
        # between-condition log Z(c) spread dominates at scale) and the
        # calibration family (cond_tb_err / tb_err_worst / z_grad_worst) -- all
        # come straight out of quick_tb_stats above off the condition_id passed
        # in, so there is no branch here. See its docstring for which of them
        # degrade to their pooled counterparts on an unconditional batch and
        # which (only logw_std_within) are omitted outright.
        # box containment on the TRAIN-step cadence. 'Mean bounding_energy' exists
        # already but is EVAL-cadence (log_thermo_properties loops the eval batch),
        # far too coarse to gate a controller on: in 1219ddv9 boundary drift led the
        # r2 collapse by ~100 steps and unrecoverability by ~1300, so the warning
        # window is shorter than the eval interval. Mirrors generator_energy's
        # bounding_energy -- relu(|x|-1)^2 summed over dims, pre-temperature and
        # pre-bounding_coeff -- but read straight off the terminal latents, so it
        # costs no extra energy evaluation. contact_frac is the bounded companion:
        # box_violation spans 4500x over a run and says nothing on its own about how
        # much of the batch is involved.
        states = loss_dict.get('flow_states')
        if states is not None and states.ndim == 3:
            viol = (states[:, -1].abs() - 1.0).clamp(min=0.0)
            stats['box_violation'] = (viol ** 2).sum(dim=-1).mean().item()
            stats['box_contact_frac'] = (viol > 0).any(dim=-1).float().mean().item()
            # REALIZED spread, on the train-step clock. 'Mean F/B Var' are the
            # model's logvar PARAMETERS and are only available at eval cadence
            # (the train sampler runs return_gauss_params=False, so retaining
            # them would cost per-step tensors) -- but the quantity that
            # actually matters, how wide the sampled cloud is and how big its
            # steps are, is already sitting in flow_states for free. Both are
            # per-dim means so they're comparable across problems:
            #   terminal_var -- variance of the terminal latents across the
            #     batch: the width of what the policy is actually producing
            #   step_var -- mean squared increment along the trajectory: the
            #     realized per-step noise+drift budget, i.e. the train-cadence
            #     proxy for the joint P_F/P_B inflation that runs along TB's
            #     flat direction. Logged so the variance breathing can be
            #     phase-resolved against logw_std/box_contact instead of being
            #     sampled ~3x per cycle at eval cadence.
            # Averaged over LIVE dims only. The claim just above -- "both are per-dim
            # means so they're comparable across problems" -- fails if the denominator
            # counts dims that structurally cannot move: a monoclinic run holds 2 of 12
            # dead (D33), so a full-width mean would report terminal_var and step_var
            # ~10/12 of their true per-dof value and would drop DISCONTINUOUSLY at the
            # change, which reads as a coverage regression that never happened. Exactly
            # equal to the full-width mean for triclinic and toys.
            live_states = states
            live_idx = getattr(getattr(self, 'gfn_model', None), 'live_idx', None)
            if live_idx is not None and live_idx.numel() != states.shape[-1]:
                live_states = states.index_select(-1, live_idx.to(states.device))
            stats['terminal_var'] = live_states[:, -1].var(dim=0).mean().item()
            if states.shape[1] > 1:
                stats['step_var'] = (live_states[:, 1:] - live_states[:, :-1]).pow(2).mean().item()
        # RAW (pre-EMA) stats cache, one step deep: the MLE slope gate samples
        # bwd/mle from here every 10 steps -- raw batch losses are ~independent
        # across steps, so its OLS slope needs no autocorrelation correction
        # FORGETTING SENSOR for the gated-ramp balance (docs/design/rarer_rollouts.md):
        # mean of bwd/under_coverage over the last 150 steps minus the mean over
        # the 150 before. under_coverage oscillates with a ~150-step period and
        # 0.4-0.7 nat amplitude, so a period-matched difference cancels the
        # oscillation exactly where a sign-of-slope gate chattered 11-85% of the
        # time; against an injected +3-nat deterioration over 300 steps it alarms
        # in 120-190 steps at 0-5% false positives on four healthy arms
        # (memory: project_under_coverage_gate_calibration). NOT written until the
        # window is full: the tracker EMAs whatever it is given, so a NaN here
        # would poison the EMA and a zero would read as "not rising".
        if sub_type == 'bwd':
            self._forgetting_sensor(stats)
        self._last_stats[sub_type] = stats
        self.metric_tracker.update(sub_type, stats, self.step_ind)
        # per space group on a run over several (eval/sg_readouts.py::branch_group_stats): direction sg<g>, so the
        # keys publish as sg<g>/<sub_type>/<name> on the pooled keys' EMA clock; nothing on a single-group run
        for direction, vals in branch_group_stats(loss_dict, sub_type, *self._condition_group_axes()).items():
            self.metric_tracker.update(direction, vals, self.step_ind)

    def _condition_group_axes(self):
        """(space groups in condition_id's local order, Z' count): the energy function's, else the config's."""
        ef = getattr(self, 'energy_function', None)
        groups = list(getattr(ef, 'space_groups', None) or getattr(self.args, 'space_groups', None) or [])
        n_zp = getattr(ef, 'n_zp', None) or len(getattr(self.args, 'z_primes', None) or [1])
        return groups, int(n_zp)

    _UC_WINDOW_STEPS = 150

    _FORGETTING_CHANNELS = ('under_coverage', 'relative_under')

    def _forgetting_sensor(self, stats):
        """Write stats['<channel>_rise150'] for each channel in
        _FORGETTING_CHANNELS once 300 STEPS of that channel's history exist:
        mean over the last 150 steps minus mean over the 150 before.

        BOTH ARE COMPUTED; the stage's `balance.metric` picks which one steers.
        They measure different things and the choice is a design decision, not a
        default:

          under_coverage   negative-tail RMS of the Z-anchored residual
                           log_pf + log_Z - log_r - log_pb. Carries the level, so
                           a fill that moves log_Z by 4 nat moves it by ~4. That
                           is a feature when the bar is at 0 and the response is
                           symmetric (Z motion is then noise a hunting servo
                           averages out) and a defect when the bar is high and
                           the response is one-way: at bar 1.0 it fired on the
                           fill alone and starved replay for ~1000 steps.
          relative_under   the same statistic centred on the batch's own mean
                           log w, so Z motion drops out and only the within-batch
                           spread the policy can fix remains. Level-blind, and on
                           the 2026-09-07 acceptance run its whole observed range
                           was [-0.26, +0.63] against a bar of 1.0 -- it could not
                           fire at all.

        Windows are in STEPS, not samples. This method runs on _update_rolling's
        cadence -- every 10th trained bwd step -- so a sample-counted window would
        be 10x longer than intended and would not fill inside a short run.
        Timestamping each sample with step_ind makes the sensor indifferent to
        the call cadence, and 'full' means the oldest kept sample is within one
        stride of 300 steps old.
        """
        w = self._UC_WINDOW_STEPS
        now = int(self.step_ind)
        store = getattr(self, '_uc_hist', None)
        if not isinstance(store, dict):
            store = {}  # pre-multichannel runs kept a bare list here
        for channel in self._FORGETTING_CHANNELS:
            uc = stats.get(channel)
            if uc is None:
                continue
            uc = float(uc)
            if not math.isfinite(uc):
                continue
            hist = [(s, v) for s, v in store.get(channel, []) if s > now - 2 * w]
            hist.append((now, uc))
            store[channel] = hist
            recent = [v for s, v in hist if s > now - w]
            older = [v for s, v in hist if s <= now - w]
            stride = min((b - a for (a, _), (b, _) in zip(hist, hist[1:])), default=None)
            full = stride is not None and older and recent and hist[0][0] <= now - 2 * w + stride
            if full:
                stats[f'{channel}_rise150'] = float(np.mean(recent) - np.mean(older))
        self._uc_hist = store

    def _submodel_grad_norms(self):
        """
        Per-submodel gradient L2 norm, one row per named child of the GFN
        (forward_policy, backward_policy, flow_model, conditions_embedding_model,
        s_model, t_model -- whatever the arch actually has; nothing is hardcoded,
        so an arch change is picked up for free).

        This replaces wandb.watch(log='gradients'), which spent 110 histogram
        channels (~7000 bins per event) on two questions these scalars answer
        directly and at train cadence: is gradient reaching every part of the
        model (a line pinned at 0 = it is not), and is any sub-model cooling off
        (a line trending down). A submodel whose params all have grad=None
        reports 0.0 rather than being omitted -- a missing key vanishes silently
        on a dashboard, a zero is visible.

        MUST be called before clip_grad_norm_, which rescales grads in place.
        One stacked .cpu() so the whole set costs a single device sync, and only
        on reporting steps.
        """
        names, norms = [], []
        for name, mod in self.gfn_model.named_children():
            grads = [p.grad.detach() for p in mod.parameters(recurse=True)
                     if p.grad is not None]
            names.append(name)
            norms.append(torch.linalg.vector_norm(torch.stack(
                [torch.linalg.vector_norm(g) for g in grads]))
                         if grads else torch.zeros((), device=self.device))
        if not names:
            return {}
        return {f'gradnorm/{n}': v for n, v in
                zip(names, torch.stack(norms).cpu().tolist())}

    def _probe_dealer(self):
        """A `draw_fn` for RayCalibration over the larder.

        DETERMINISTIC. The old dealer drew n_sub sub-batches from the replay
        buffer, and those draws consume NumPy RNG that nothing restores -- so a
        calibration whose reading the controller then discarded still moved
        every subsequent training step (findings.md F-039), and probed and
        unprobed runs of the same config were not comparable. `Larder.take`
        selects the most recent eligible records instead: nothing is sampled,
        the sub-batches are disjoint rather than overlapping draws from one
        buffer, and the whole calibration is RNG-neutral.

        SOURCE, generalised. It used to be replay only, because replay was the
        only draw carrying STORED trajectories -- a bwd/dataset draw sets
        traj = None, so the evaluator would re-sample a fresh backward path at
        every alpha and the differences would be trajectory noise reported with
        high confidence. The larder records the path each live step ACTUALLY
        took, for every branch, so that constraint is lifted and with it the
        rule that `ray` is coherent only in a fused stage training replay TB.

        HELD OUT: `_probe_exclude_from` drops the batches the pending step's own
        gradient came from. Same-batch scoring is biased high -- a step reduces
        loss on its own batch more than on the population -- and would
        systematically license too-large steps.
        """
        deal = self.larder.take(tuple(self._probe_weights), self.ray_cal.n_sub,
                                self._probe_exclude_from)
        it = iter(deal or ())

        def draw():
            return next(it, None)

        return draw

    @torch.no_grad()
    def _probe_loss(self, drawn, discretizer, resample: bool = False):
        """
        Re-score one sub-batch under the CURRENT parameters, per branch and as
        the frac-weighted composite. Stored trajectories and stored energies, so
        no resampling and no energy calls.

        `resample=True` is the DIAGNOSTIC arm and is never on the actuating
        path: it re-samples the backward path from the current P_B instead of
        replaying the stored one, which is what a bwd/dataset branch actually
        trains on. Still no energy calls -- `log_r` is stored -- so the cost is
        one extra backward-sampling pass per alpha per sub-batch, and EVERY
        branch is re-sampled, including `replay`. That is deliberate: replay
        trains on stored paths, so its two readings SHOULD agree, and it is the
        control arm that says whether a gap on the other branches is about the
        sampling rule or about something else entirely.

        THE COMPOSITE IS WHAT THE CONTROLLER READS. The optimizer takes one step
        along the fused gradient, so alpha* has to be measured against the
        objective that step descends; a per-branch alpha* is the optimum for a
        direction nobody took. The per-branch numbers come back anyway -- each
        branch is evaluated at each alpha to form the sum -- so they are
        returned as free diagnostics and bracketed alongside.

        FORWARD ONLY -- the whole probe runs under no_grad and builds no graph,
        so it costs len(alphas) forward passes per active branch and zero
        backward passes.

        Two things deliberately NOT done here, both recorded in
        docs/to_do_rebuild.md A4c so they are not re-proposed:

        - Running one evaluation WITH grad to harvest a 'free' gradient. A
          backward is ~2x a forward, so the already-paid forward is the cheap
          third of a forward+backward; the saving is under 1% of training
          compute and it would put probe gradients into the training path.
        - Moving to alpha* instead of restoring to alpha=1. That is a line
          search, a live stage-2 option, but stage 1 restores so the probe
          cannot influence the trajectory it is measuring.

        Must not mutate training state: `LarderScorer.score` passes
        update_log_z=False (the single gate on the condition-log-Z tracker,
        gflownet_losses.py:432) and mode_level_stream=None, and unlike
        replay_train_step nothing here calls buffer.update_losses -- a probe
        score is not a training visit and must not count as one for churn,
        priority, or residence.
        """
        out = {}
        total = 0.0
        for branch, w in self._probe_weights.items():
            value = self.larder_scorer.score(drawn[branch], discretizer,
                                             resample=resample)
            out[branch] = value
            total += w * value
        out['composite'] = total
        return out

    def step_loss(self, step_type, loss, do_step: bool = True, aux_scale: float = 1.0):
        """aux_scale: the factor the caller scaled `loss` by (fused gradient accumulation), applied to the pathwise
        terms' gradients at a coefficient dose (_apply_pathwise_grads)."""
        aux = getattr(self.gfn_model, '_aux_terms', None)
        if aux:
            self.gfn_model._aux_terms = None
            raise RuntimeError(f"score terms {sorted(aux)} were computed on a '{step_type}' step and not "
                               f"consumed: they are added by fused_train_step only (train_mode fused)")
        left = getattr(self.gfn_model, '_pathwise_grads', None)
        if left:
            self.gfn_model._pathwise_grads = None
            raise RuntimeError(f"pathwise terms {sorted(left)} were computed on a '{step_type}' step and not "
                               f"consumed: they are added by fused_train_step only (train_mode fused)")
        pending, self._pathwise_pending = getattr(self, '_pathwise_pending', None), None
        if pending and step_type != 'fused':
            raise RuntimeError(f"pathwise terms {sorted(pending)} pending on a '{step_type}' step")
        pre = None
        if pending:   # mid-accumulation the policy already holds gradients: the main norm is this backward's own
            params = next(iter(pending.values()))['params']
            if any(q.grad is not None for q in params):
                pre = [None if q.grad is None else q.grad.detach().clone() for q in params]
        parts = getattr(self.gfn_model, '_mle_parts', None)
        if parts is not None:
            self.gfn_model._mle_parts = None
        if parts is not None and (step_type == 'fused' or not do_step):
            # a fused step's loss is a weighted sum of branches (and may be scaled for accumulation): the blocks' unit
            # gradients would replace every other branch's gradient
            raise NotImplementedError("nf orient_grad_balance on a fused step: it rebalances one bwd or replay "
                                      "branch's MLE gradient")
        if parts is not None and parts[0] is loss:
            self._balanced_backward(*parts[1:])
        elif not (pending and not loss.requires_grad):   # the pathwise terms alone may carry this step's gradient
            loss.backward()
        if pending:
            self._apply_pathwise_grads(pending, pre, aux_scale)
        if not do_step:
            return  # mid-accumulation: keep piling up gradients, don't clip/step yet

        # sampled on the same 1-in-10 clock as the rest of ten_step_reporting.
        # When a step runs more than one branch (an unfused stage), this holds
        # the LAST branch to reach an optimizer step, not their sum.
        if self.step_ind % 10 == 0:
            self._last_grad_norms = self._submodel_grad_norms()
            self._last_grad_norms.update(getattr(self, '_grad_balance_stats', None) or {})
            self._last_grad_norms.update(self._drain_pathwise_running())

        # THE BAR IS PER-BRANCH when grad_clip_guard is enabled: fwd/bwd/replay/
        # fused reach their own optimizer step here and an MLE gradient and a TB
        # gradient are different distributions, so one shared number is set by
        # whichever branch dominates the mixture (grad_clip_guard.py). Disabled =>
        # threshold() returns args.gradient_norm_clip, i.e. exactly the constant
        # this line used to read.
        # the stage key grad_clip (protocol.STAGE_GRAD_CLIPS): 'static' / 'none' bypass the guard for this stage
        stage_clip = getattr(getattr(getattr(self, 'protocol', None), 'stage', None), 'grad_clip', 'guard')
        if stage_clip != 'guard':
            bar = self.grad_guard.static_clip if stage_clip == 'static' else float('inf')
            pre_clip = torch.nn.utils.clip_grad_norm_(self.gfn_model.parameters(), bar).item()
        elif self.grad_guard.relative:   # grad_clip_guard.mode rel: the policy minus the level head (_relative_clip)
            pre_clip = self._relative_clip(step_type)
        else:
            bar = self.grad_guard.threshold(step_type)
            pre_clip = torch.nn.utils.clip_grad_norm_(
                self.gfn_model.parameters(), bar).item()
            # BEFORE the finiteness gate below, so a non-finite reading is counted by
            # the guard rather than vanishing down that early return. observe()
            # deliberately does not fold it into the bar: it is not a quantile
            # observation, and it is not a training event either since the step is
            # about to be skipped.
            self.grad_guard.observe(step_type, pre_clip)
        if not math.isfinite(pre_clip):
            print(f"Non-finite gradient at {self.step_ind}")
            self._grad_nonfinite += 1  # drained into gradnorm/nonfinite_steps
            # CONSECUTIVE streak, deliberately NOT drained by the reporter:
            # every non-finite step returns here without stepping the optimizer
            # AND without updating last_grad_norm_pre_clip, so a run in this
            # state makes literally zero progress while presenting a STALE
            # finite grad norm to every downstream check. The streak counter is
            # kept as telemetry (gradnorm/nonfinite_steps).
            self._grad_nonfinite_streak = getattr(self, '_grad_nonfinite_streak', 0) + 1
            # A non-finite GRADIENT is the same class of event as a non-finite
            # loss or a hard-failure excursion, so it gets the same response:
            # rewind to the last good checkpoint. It cannot be raised from
            # here -- fire_loss_spike reloads model/optimizer state, and this is
            # mid-step, after backward() and before the optimizer step -- so flag
            # it and let monitor_losses fire it at the point the divergence path
            # already runs. Rate-limited there, because the rewind needs a few
            # steps to show whether it took.
            self._nonfinite_pending = True
            # ...and the streak is no longer telemetry ONLY. Measured 2026-08-17 on
            # the QM9 conditional route: 1,579 consecutive non-finite steps from 902
            # to 4,058 -- ~3,150 steps of zero progress with tqdm advancing, the GPU
            # busy and the loss curves smooth, and nothing would have stopped it
            # inside its 13-hour wall clock. check_spike's non-finite trigger cannot
            # catch this: it reads last_grad_norm_pre_clip, which the return below
            # deliberately leaves at its last FINITE value, so the one guard meant to
            # fire is the one this path blinds. Abort instead, same exception and the
            # same "release the GPU" rationale as the rewind-budget path.
            bar = int(getattr(self.args, 'nonfinite_abort_streak', 50))
            if bar > 0 and self._grad_nonfinite_streak >= bar:
                first = self.step_ind - self._grad_nonfinite_streak + 1
                stale = getattr(self, 'last_grad_norm_pre_clip', float('nan'))
                raise FrozenTrainingState(
                    f"UNRECOVERABLE at step {self.step_ind}: {self._grad_nonfinite_streak} "
                    f"consecutive non-finite gradients (since step {first}). The optimizer "
                    f"has not stepped in that window, so the run is making no progress; "
                    f"last_grad_norm_pre_clip is stale at {stale:.4g} and every guard "
                    f"reading it is blind. Aborting so the GPU is released.")
            return  # skip non-finite
        self._grad_nonfinite_streak = 0  # a finite gradient landed: streak broken
        # raw (pre-clip) global grad norm, for reading how hard the clip binds:
        # persistently >> the bar means every step is rescaled and Adam is
        # effectively running on normalized gradients. With grad_clip_guard
        # enabled, gradclip/*_fire_rate answers that directly and per branch;
        # this scalar holds only the LAST branch to step, so it cannot.
        self.last_grad_norm_pre_clip = pre_clip

        self.optimizers[step_type].step()

        # Non-fused steps: step the standalone flow optimizer here (fwd/bwd/replay run
        # separately, so whichever one had freeze_z=False unambiguously trained Z).
        # Fused steps: skip it -- flow is a param group of optimizers['fused'], so the
        # .step() above already updated Z, using only the grad from whichever sub-loss
        # trained it (the fwd branch); if none did, those params had grad=None and Adam
        # skipped them, so there's no spurious update to guard against.
        if 'flow' in self.optimizers and step_type != 'fused':
            self.optimizers['flow'].step()
        wa = getattr(self, 'weight_avg', None)   # model.kind nf with ema_decay: one update per policy optimizer step
        if wa is not None:
            wa.update(self.gfn_model)

    def _relative_clip(self, step_type: str) -> float:
        """grad_clip_guard.mode rel (grad_clip_guard.py): the toy ladder's relative clip. The clipped set is every
        gfn_model parameter except the level head (flow_model), whose gradient is left as it is. g = that set's
        gradient norm; when g > bar (grad_guard.threshold) the set's gradients are multiplied by bar / g, as the toy
        does, and g is fed to grad_guard.observe (a non-finite whole-model norm feeds NaN, so the reference is not
        moved by a step that is about to be skipped). Returns the WHOLE model's pre-clip norm, sqrt(g^2 + g_head^2),
        which the finiteness gate, last_grad_norm_pre_clip and the hard-failure tripwire read in both modes."""
        head_ids = {id(q) for q in self.gfn_model.flow_model.parameters()}
        clip_set = [q for q in self.gfn_model.parameters() if id(q) not in head_ids]
        inf = float('inf')
        g = float(torch.nn.utils.clip_grad_norm_(clip_set, inf))
        g_head = float(torch.nn.utils.clip_grad_norm_(list(self.gfn_model.flow_model.parameters()), inf))
        full = math.hypot(g, g_head)
        bar = self.grad_guard.threshold(step_type)
        if math.isfinite(full) and g > bar:
            with torch.no_grad():
                for q in clip_set:
                    if q.grad is not None:
                        q.grad.mul_(bar / g)
        self.grad_guard.observe(step_type, g if math.isfinite(full) else float('nan'))
        return full

    def _balanced_backward(self, loss_c, loss_o, rho: float, pcgrad: bool):
        """nf orient_grad_balance: each parameter's gradient is rho g_O/|g_O| + g_C/|g_C| (gflownet_losses.py::
        combine_block_grads), g_C / g_O the gradients of the MLE term's other-row / orientation-row batch means, in place
        of loss.backward(). Logs gradbal/norm_C, norm_O, cos and ratio (|g_C| / |g_O|) on the 1-in-10 clock."""
        params = [q for q in self.gfn_model.parameters() if q.requires_grad]
        g_c = torch.autograd.grad(loss_c, params, retain_graph=True, allow_unused=True)
        g_o = torch.autograd.grad(loss_o, params, allow_unused=True)
        grads, stats = combine_block_grads(g_c, g_o, rho=rho, pcgrad=pcgrad)
        for q, g in zip(params, grads):
            if g is not None:
                q.grad = g.detach() if q.grad is None else q.grad + g.detach()
        if self.step_ind % 10 == 0:
            stats['ratio'] = stats['norm_C'] / max(stats['norm_O'], 1e-30)
            self._grad_balance_stats = {f'gradbal/{k}': v for k, v in stats.items()}

    def _apply_pathwise_grads(self, pending, pre, aux_scale: float = 1.0):
        """THE PATHWISE DOSE. Adds each pending pathwise term's parameter gradient (gflownet_losses.py::pathwise_term,
        at unit weight) into the policy's .grad, after the fused backward, at a scale per term:
          pathwise > 0            the coefficient (times aux_scale, the accumulation factor the fused loss carries);
          pathwise_norm_frac > 0  frac * |g_main| / |g_term|, so the term's gradient norm is that fraction of g_main's.
        g_main is the gradient the fused loss's backward just left on the same parameters (gflownet_losses.py::
        policy_parameters; mid-accumulation, minus the gradient `pre` held before it): every other term of the step,
        TB and the rest. A norm-fraction term on a step whose g_main is 0 or not finite adds nothing. The clip guards
        downstream see the sum. Each term's readouts, with main_grad_norm, scale and frac (|scale g_term| / |g_main|,
        the realised fraction), accumulate into the running means _drain_pathwise_running publishes."""
        params = next(iter(pending.values()))['params']
        main_sq = torch.zeros((), dtype=torch.float64)
        for i, q in enumerate(params):
            if q.grad is None:
                continue
            d = q.grad.detach() if pre is None or pre[i] is None else q.grad.detach() - pre[i]
            main_sq = main_sq + (d.double() ** 2).sum().cpu()
        main = float(main_sq.sqrt())
        run = self.__dict__.setdefault('_pathwise_running', {})
        for branch, term in pending.items():
            st, g_norm = term['settings'], float(term['stats']['grad_norm'])
            if st['pathwise_norm_frac'] > 0:
                ok = g_norm > 0 and math.isfinite(g_norm) and main > 0 and math.isfinite(main)
                scale = st['pathwise_norm_frac'] * main / g_norm if ok else 0.0
            else:
                scale = st['pathwise'] * float(aux_scale)
            if scale > 0 and math.isfinite(scale):
                for q, g in zip(term['params'], term['grads']):
                    if g is None:
                        continue
                    if q.grad is None:
                        q.grad = (scale * g.detach()).to(q.dtype)
                    else:
                        q.grad.add_(g.detach().to(q.grad.dtype), alpha=scale)
            frac = scale * g_norm / main if main > 0 else float('nan')
            for key, v in {**term['stats'], 'main_grad_norm': main, 'scale': scale, 'frac': frac}.items():
                v = float(v)
                if math.isfinite(v):
                    tot, n = run.get(f'pathwise/{branch}_{key}', (0.0, 0))
                    run[f'pathwise/{branch}_{key}'] = (tot + v, n + 1)
            tot, n = run.get(f'pathwise/{branch}_steps', (0.0, 0))
            run[f'pathwise/{branch}_steps'] = (tot + 1.0, 1)

    def _drain_pathwise_running(self):
        """The pathwise terms' readouts (_apply_pathwise_grads), each the mean over the steps since the last drain
        (pathwise/<branch>_steps: their count), cleared on read. Empty when no term ran."""
        run = getattr(self, '_pathwise_running', None) or {}
        self._pathwise_running = {}
        return {k: tot / max(n, 1) for k, (tot, n) in run.items()}

    def _pathwise_fresh_batch(self, k):
        """k fresh conditions for the on-policy pathwise term: mol_dataset rows drawn uniformly (with replacement only
        past its size), each in a uniformly drawn space group and Z' as the forward rollout draws them, at the stage's
        temperatures (or condition_samples' own draw), one row per condition. Returns (mol_batch, log_T [k],
        condition)."""
        n_rows = len(self.mol_dataset)
        rows = np.random.choice(n_rows, size=k, replace=k > n_rows).astype(np.int64)
        mols = self.mol_dataset.sample_graphs_at(rows)
        ef = self.energy_function
        if getattr(self, 'row_store', None) is not None:
            mol_batch = self._store_condition_batch(mols, 1).to(self.device)
            temps = self._stage_temperatures()
            temperature = None if temps is None else self._draw_temperatures(temps, k).to(self.device)
            mol_batch, log_T, condition, _ = ef.condition_samples(
                mol_batch, repeats=1, sg_inds=mol_batch.sg_ind.reshape(-1).long(),
                z_primes=mol_batch.z_prime.reshape(-1).long(),
                **({} if temperature is None else {'temperature': temperature}))
        else:
            mol_batch = mols.to(self.device)
            mol_batch.orient_molecule(mode='std')
            mol_batch, log_T, condition, _ = ef.condition_samples(mol_batch, repeats=1)
        return mol_batch, log_T, condition

    def _pathwise_fresh_step(self, settings):
        """The ON-POLICY pathwise term (fwd_loss_coeffs.pathwise / pathwise_norm_frac): pathwise_rows fresh draws (0:
        batch_size) at fresh conditions (_pathwise_fresh_batch), one grad-enabled reward call on them, the gradients
        into gfn._pathwise_grads['fwd'] (gflownet_losses.py::pathwise_term with x None). Run by fused_train_step on
        every step."""
        k = int(settings['pathwise_rows']) or int(self.batch_size)
        mol_batch, log_T, condition = self._pathwise_fresh_batch(k)
        out = pathwise_term(dict(settings, pathwise_rows=0), self.gfn_model, self.energy_function.log_reward,
                            condition, mol_batch, log_T)
        self.gfn_model._pathwise_grads = {**(self.gfn_model._pathwise_grads or {}), 'fwd': out}

    def z_calibration_tick(self, step_type):
        """
        Interspersed Z-only optimizer steps, on top of the ordinary training
        step. Frequency-modulated, never size-modulated: each step taken is a
        plain Adam step at the live flow LR, so there is no discontinuous
        re-level. (Frequency is the axis Adam cannot normalise away; an in-batch
        coefficient like emp_z_persistent is largely cancelled.)

        mode -- the step body:
          rollout      fresh fwd rollout under freeze_policy with the auxiliary
                       Z terms zeroed, so the head gets the fused step's own
                       Huber TB Z gradient. Sensor, actuator and fused loss then
                       share one fixed point. Costs a rollout + energy call.
          replay       same gradient over stored trajectories: no energy call,
                       but Z is calibrated to the buffer's measure, which lags
                       the policy. Raises unless intake and purge are both
                       residual-independent. Not recommended.
          regression   least squares onto the tracker's ema_logw over cached
                       condition embeddings. Nearly free; a mean-family target,
                       so its optimum differs from TB's winsorized one.

        sensor -- the trigger reading, all compared against `threshold`:
          grad_rms     RMS per-condition CLIPPED signed residual = the loss's
                       own first-order condition. Zeroes at the rollout
                       actuator's fixed point, so it cannot latch.
          rms          UNCLIPPED level dispersion. Floors at the winsorized-vs-
                       mean skew gap, i.e. reads a standing offset at the fixed
                       point -- a latch, not convergence.
          worst        upper-tail quantile over conditions (sensor_quantile).
          pooled       |EMA fwd/tb_resid_clipped|. Blind to per-condition
                       disagreement that cancels in the pool.

        Steps taken per train step = min(gain * (sensor/threshold - 1),
        max_steps_per_step), Bernoulli on the fraction, cut short once a
        rollout's own fresh reading falls under threshold * grace (rollout
        mode only).
        """
        cfg = getattr(self.args, 'z_calibration', None)
        # WHICH stages run Z-calibration is a stage property, so it is a stage
        # flag; the z_calibration block holds only HOW. As a global `enabled` it
        # was one of the keys a conditional run had to remember to switch off by
        # hand, and forgetting it drives Z-only steps into a per-condition flow
        # network that no stage has trained.
        if cfg is None or not self.protocol.flag('z_calibration'):
            return
        rep = self._z_cal_report = getattr(self, '_z_cal_report', {})
        rep['z_cal/p'] = 0.0
        # seconds accumulate across the report window exactly as z_cal/steps
        # does, so the two divide into a per-rollout cost; frac_of_step below
        # puts it beside energy/frac_of_step on the same denominator.
        rep.setdefault('z_cal/seconds', 0.0)
        if getattr(self, 'fused_accum_count', 0):
            return  # mid-accumulation: a zero_grad here would clobber piled-up grads
        if self.protocol.flag('scramble_conditions'):
            return
        mode = getattr(cfg, 'mode', 'rollout')
        if mode == 'regression' and getattr(self, '_z_cal_cache', None) is None:
            return
        owner = (self.optimizers.get('fused') if step_type == 'fused'
                 else self.optimizers.get('flow'))
        if owner is None:
            return
        sensor_name = getattr(cfg, 'sensor', 'grad_rms')
        if sensor_name == 'grad_rms':
            sensor = self.condition_log_z.rms_z_grad()  # 0.0 when cold
        elif sensor_name == 'rms':
            sensor = self.condition_log_z.rms_z_bias()  # 0.0 when cold
        elif sensor_name == 'worst':
            sensor = self.condition_log_z.worst_z_bias(
                quantile=getattr(cfg, 'sensor_quantile', 0.5))
        else:
            pooled = self.metric_tracker.get('fwd', 'tb_resid_clipped')
            sensor = abs(pooled) if pooled is not None else 0.0
        if not math.isfinite(sensor):
            return
        rep['z_cal/sensor'] = sensor
        threshold = getattr(cfg, 'threshold', 2.0)
        excess = sensor / max(threshold, 1e-9) - 1.0
        if excess <= 0:
            return
        p = min(getattr(cfg, 'gain', 1.0) * excess,
                getattr(cfg, 'max_steps_per_step', 2.0))
        rep['z_cal/p'] = p
        n = int(p)
        if torch.rand(()).item() < p - n:
            n += 1
        # ARM off the EMA'd sensor above, DISARM off each rollout's OWN fresh
        # first-order reading: the sensor is a smoothed decision to start, the
        # early-out is an unsmoothed measurement of whether there is anything
        # left to do. The two cannot be the same reading -- calibration steps
        # deliberately don't feed the rolling metrics (see _z_rollout_step), so
        # a loop keyed on the EMA never observes its own effect and always runs
        # to n. grace < 1 keeps arm and disarm from chattering across the bar.
        #
        # The fresh reading is single-batch and therefore noisy (SE ~ beta /
        # sqrt(batch)), but it does not need to be precise: the tick re-fires
        # every train step, so breaking one step early costs a re-entry and
        # breaking one step late costs one Adam step at lr_flow. Averaging
        # across the tick's steps would be WORSE -- Z moves between them, so
        # the mean is biased toward the pre-catch-up level and would overshoot.
        grace = float(getattr(cfg, 'grace', 0.8))
        bar = threshold * grace
        for _ in range(n):
            # TIMED, because this loop is permitted max_steps_per_step rollouts
            # per TRAIN step (100 canonically) and reported none of their cost.
            # On p4_mace_mle's phase 2 it ran 2-7 rollouts a step against a 7.4 s
            # step whose energy call was 0.77 s -- so the seconds it was spending
            # had to be inferred from a rollout-cost estimate rather than read.
            # A subsystem allowed to triple a train step reports what it takes.
            _t0 = time()
            if mode == 'rollout':
                ok, fresh = self._z_rollout_step(owner, cfg)
            elif mode == 'replay':
                ok, fresh = self._z_replay_step(owner, cfg)
            else:
                ok, fresh = self._z_calibration_step(owner, cfg), None
            rep['z_cal/seconds'] = rep.get('z_cal/seconds', 0.0) + (time() - _t0)
            if not ok:
                break
            rep['z_cal/steps'] = rep.get('z_cal/steps', 0) + 1
            # per-STEP tally (the rep counter above is cumulative-since-report).
            # Each rollout/replay step processes a full self.batch_size, so the
            # batch controller needs this to charge the rung for the calibration
            # work it caused -- see select_batch_size.
            self._z_cal_rollouts += 1
            if fresh is not None:
                rep['z_cal/fresh'] = fresh
                if fresh <= bar:
                    # Z is already inside the bar at the level this step STARTED
                    # from, so the step just taken was the last one worth paying
                    # for. Stale-EMA overshoot costs 1 rollout/train step here
                    # instead of max_steps_per_step of them.
                    rep['z_cal/early_out'] = rep.get('z_cal/early_out', 0) + 1
                    break

    def _z_rollout_step(self, owner, cfg):
        """
        One Z-only step on a FRESH forward rollout, under freeze_policy with the
        auxiliary Z terms (z_level, z_var, emp_z, emp_z_persistent) zeroed, so
        the flow head receives exactly the fused step's own Huber TB Z gradient
        on new on-policy data. Sensor, actuator and fused loss share one fixed
        point by construction.

        DOES feed replay-buffer intake -- one manage_replay_buffer call per
        step. A reward call is the expensive thing, so a rollout that has paid
        for one is never discarded unconsidered. Cost: churn_rate is a
        per-CALL budget, so a saturated tick admits up to
        (1 + max_steps_per_step) x churn_rate in one train step. Watch
        replay_buffer_admitted if the buffer starts reading as one instant.

        Does NOT update the rolling metrics: fwd/* drives the balance
        controller and must stay a reading of the TRAIN batch stream, not of an
        instrument firing at its own rate.

        The first call asserts the gradient really is confined to flow_model
        and raises otherwise -- the freeze_policy contract, checked once rather
        than trusted.

        Returns (ok, fresh). `fresh` = |mean clip(resid, +/-beta)| on this
        rollout's own batch, i.e. the loss's first-order condition in Z at the
        level this step STARTED from, clipped at the SAME beta the step's loss
        uses. Consumed by z_calibration_tick's early-out. None when ok is False.
        """
        coeffs = copy.deepcopy(self.args.fwd_loss_coeffs)
        coeffs.freeze_policy = 1.0
        for k in ('z_level', 'z_var', 'emp_z', 'emp_z_persistent'):
            if hasattr(coeffs, k):
                setattr(coeffs, k, 0.0)
        saved = self.args.fwd_loss_coeffs
        self.args.fwd_loss_coeffs = coeffs
        try:
            # report_losses=True for the early-out reading below and for the
            # churn call's fwd_stats; return_exp=True for the crystal batch the
            # buffer stores (a D2H copy -- see the REVISIT note).
            loss, crystal_batch, loss_dict = self.fwd_train_step(
                get_discretizer(trajectory_T(self.args)),
                return_exp=True,
                repeats=self.mode_repeats('fwd'),
                report_losses=True)
        except (RuntimeError, ValueError) as e:
            # INSIDE A BRACKET TRIAL, A CUDA OOM MUST REACH THE RACE OOM POLICY.
            # Swallowed here it bypasses the retry/abort seat entirely: the trial
            # carries on with this candidate's z-cal silently skipped (candidates
            # stop being comparable) and the card stays pressured with nothing
            # recording the event (audit 2026-08-25). In ordinary training the
            # swallow stands -- a skipped calibration is the designed response.
            if is_cuda_oom(e) and getattr(getattr(self, 'lr_controller', None),
                                          'driver', None) is not None:
                raise
            self._z_cal_report['z_cal/rollout_errors'] = (
                    self._z_cal_report.get('z_cal/rollout_errors', 0) + 1)
            return False, None
        finally:
            self.args.fwd_loss_coeffs = saved

        # churn BEFORE the requires_grad bail: the reward call is paid either
        # way, and these samples are on-policy regardless of whether this step
        # can train Z. Everything the buffer reads is already detached.
        # ORIGIN_ROLLOUT, not a measurement tag: fwd_train_step above ran the
        # TRAINING policy at the training discretizer (freeze_policy zeroes the
        # policy's gradient, not its forward pass), so these rows are the same
        # sample the fused step admits -- only the loss they were taken for
        # differs, and the buffer does not store that.
        if loss_dict is not None and self.protocol.flag('buffers_active'):
            self.manage_replay_buffer(loss_dict, crystal_batch, origin=ORIGIN_ROLLOUT)
        del crystal_batch

        if not loss.requires_grad:
            return False, None  # e.g. a stage running fwd freeze_z: nothing trains Z

        fresh = None
        if loss_dict is not None:
            with torch.no_grad():
                resid = ((loss_dict['log_pf'] + loss_dict['log_Z'])
                         - (loss_dict['log_pb'] + loss_dict['log_r']))
                fresh = float(resid.clamp(-coeffs.beta, coeffs.beta).mean().abs())
        owner.zero_grad(set_to_none=True)
        loss.backward()
        if not getattr(self, '_z_rollout_grads_verified', False):
            flow_ids = {id(p) for p in self.gfn_model.flow_model.parameters()}
            stray = [name for name, p in self.gfn_model.named_parameters()
                     if p.grad is not None and id(p) not in flow_ids]
            if stray:
                raise RuntimeError(
                    "z_calibration rollout step leaked gradient outside "
                    f"flow_model: {stray[:5]}")
            self._z_rollout_grads_verified = True
        torch.nn.utils.clip_grad_norm_(self.gfn_model.flow_model.parameters(),
                                       self.args.gradient_norm_clip)
        owner.step()
        owner.zero_grad(set_to_none=True)
        self._z_cal_report['z_cal/rollout_loss'] = float(loss.detach().cpu())
        return True, fresh

    def _z_replay_step(self, owner, cfg):
        """
        One Z-only step over a REPLAY draw: the same Huber TB Z gradient as
        rollout mode but over stored trajectories, so no policy rollout and no
        energy call.

        ⚠ Calibrates Z to the BUFFER's measure. TB's Z fixed point belongs to
        the measure the batch was drawn from, and the buffer differs from the
        on-policy stream in two ways:
          - scored admission skims the residual tail (raises rather than run)
          - even under uniform intake it LAGS the policy by ~tau steps
        The lag alone mis-centres the fused fwd loss, which reads the same
        log_Z. Not recommended; rollout mode is the reference.

        Draws read-only (side_effects=False): this tick fires at its own rate,
        and its corrections would otherwise reach the memorisation sensor as
        absorption the training branch never performed.

        Returns (ok, fresh) as _z_rollout_step does.
        """
        if not len(getattr(self, 'replay_buffer', []) or []):
            return False, None
        if self.replay_priority_config() is None:
            raise ValueError(
                "z_calibration.mode: replay requires buffers.replay_buffer.prioritise."
                "enabled -- without it the buffer runs SCORED admission (softmax over "
                "clipped |resid|), which skims the residual tail, so Z would be "
                "calibrated to that tail rather than to the on-policy mean. Use mode: "
                "rollout, or turn uniform intake on.")
        coeffs = copy.deepcopy(self.args.replay_loss_coeffs)
        coeffs.freeze_policy = 1.0
        coeffs.freeze_z = 0.0  # base config freezes Z on replay; this step IS the Z step
        for k in ('z_level', 'z_var', 'emp_z', 'emp_z_persistent', 'mle', 'vg_lb', 'vg_lme'):
            if hasattr(coeffs, k):
                setattr(coeffs, k, 0.0)
        saved = self.args.replay_loss_coeffs
        self.args.replay_loss_coeffs = coeffs
        try:
            loss, loss_dict = self.replay_train_step(
                get_discretizer(trajectory_T(self.args)),
                repeats=self.mode_repeats('replay'),
                report_losses=True,
                # read-only on the buffer: see replay_train_step's docstring.
                # This tick fires at its own rate, and its corrections would
                # otherwise reach the memorisation sensor as absorption the
                # training branch never performed.
                side_effects=False)
        except (RuntimeError, ValueError):
            self._z_cal_report['z_cal/replay_errors'] = (
                    self._z_cal_report.get('z_cal/replay_errors', 0) + 1)
            return False, None
        finally:
            self.args.replay_loss_coeffs = saved

        if not loss.requires_grad:
            return False, None
        fresh = None
        if loss_dict is not None:
            with torch.no_grad():
                resid = ((loss_dict['log_pf'] + loss_dict['log_Z'])
                         - (loss_dict['log_pb'] + loss_dict['log_r']))
                fresh = float(resid.clamp(-coeffs.beta, coeffs.beta).mean().abs())
        owner.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.gfn_model.flow_model.parameters(),
                                       self.args.gradient_norm_clip)
        owner.step()
        owner.zero_grad(set_to_none=True)
        self._z_cal_report['z_cal/replay_loss'] = float(loss.detach().cpu())
        return True, fresh

    def _z_calibration_step(self, owner, cfg):
        """
        One Z-only calibration step: weighted least squares of flow_model's
        log_Z(c) onto condition_log_z.ema_logw over the cached fwd-batch
        conditions (targets/weights: ConditionLogZTracker.calibration_targets).

        Only flow_model params ever receive gradients -- the cached embedding
        is detached -- so owner.step() moves nothing else (grad=None params
        are skipped by Adam entirely: no moment decay, no movement) and the
        flow group's Adam state stays the single warm one the training loop
        itself uses. Conditions with id % holdout_modulus == 0 are excluded
        from the loss and reported as an out-of-sample residual
        (z_cal/holdout_rms vs z_cal/train_rms: a growing gap means the head is
        fitting tracker noise rather than the level field).

        Returns False when nothing trustworthy was available to regress to.
        """
        emb, ids = self._z_cal_cache
        tgt, w = self.condition_log_z.calibration_targets(
            ids, step=self.step_ind,
            min_visits=getattr(cfg, 'min_visits', None),
            freshness_half_life_steps=getattr(cfg, 'freshness_half_life_steps', 300.0),
            se2_floor=getattr(cfg, 'se2_floor', 0.25))
        holdout_modulus = getattr(cfg, 'holdout_modulus', 8)
        holdout = ((ids % holdout_modulus == 0) if holdout_modulus > 0
                   else torch.zeros_like(ids, dtype=torch.bool))
        train_w = torch.where(holdout, torch.zeros_like(w), w)
        wsum = train_w.sum()
        if wsum <= 0:
            return False
        owner.zero_grad(set_to_none=True)
        pred = self.gfn_model.flow_model(emb).flatten()
        resid = pred - tgt.to(self.device)
        loss = ((train_w / wsum).to(self.device) * resid.pow(2)).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.gfn_model.flow_model.parameters(),
                                       self.args.gradient_norm_clip)
        owner.step()
        owner.zero_grad(set_to_none=True)
        rep = self._z_cal_report
        with torch.no_grad():
            r2 = resid.detach().pow(2).cpu()
            tr = (~holdout) & (w > 0)
            ho = holdout & (w > 0)
            if tr.any():
                rep['z_cal/train_rms'] = float(torch.sqrt(
                    (r2[tr] * w[tr]).sum() / w[tr].sum()))
                rep['z_cal/n_conditions'] = int(tr.sum())
            if ho.any():
                rep['z_cal/holdout_rms'] = float(torch.sqrt(
                    (r2[ho] * w[ho]).sum() / w[ho].sum()))
        return True

    def _fwd_exploration_std(self, init_state):
        es = float(getattr(self.args.fwd_loss_coeffs, 'exploration_std', 0.0) or 0.0)
        if es <= 0.0:
            return None
        return torch.full((init_state.shape[0],), es, device=init_state.device,
                          dtype=init_state.dtype)

    def fwd_train_step(self,
                       discretizer,
                       return_exp=False,
                       repeats: int = 1,
                       report_losses: bool = False,
                       ):
        temps = None
        if getattr(self, 'row_store', None) is not None:
            mol_batch = self._store_condition_batch(self._rollout_mol_batch(1), repeats).to(self.device)
            init_state = get_gfn_init_state(mol_batch.num_graphs, self.energy_function.data_ndim, self.device)
            # a stage setting `temperatures`: one temperature per molecule, shared by its `repeats` rows
            temps = self._stage_temperatures()
            temperature = (None if temps is None else self._draw_temperatures(
                temps, int(mol_batch.num_graphs) // max(1, int(repeats))).repeat_interleave(max(1, int(repeats))))
            mol_batch, log_T_tensor, condition, condition_id = self.energy_function.condition_samples(
                mol_batch, repeats=repeats, sg_inds=mol_batch.sg_ind.reshape(-1).long(),
                z_primes=mol_batch.z_prime.reshape(-1).long(),
                **({} if temperature is None else {'temperature': temperature.to(self.device)}))
        else:
            mol_batch = self._rollout_mol_batch(repeats)
            mol_batch = mol_batch.to(self.device)
            mol_batch.orient_molecule(mode='std')
            init_state = get_gfn_init_state(mol_batch.num_graphs, self.energy_function.data_ndim, self.device)
            mol_batch, log_T_tensor, condition, condition_id = self.energy_function.condition_samples(
                mol_batch, repeats=repeats)
        if self._rollout_group_mode() == 'level':   # each molecule's space group from the level, not uniform
            mol_batch, log_T_tensor, condition, condition_id = self._level_group_draw(mol_batch, log_T_tensor,
                                                                                      repeats)

        out = get_gfn_forward_loss(self.args.fwd_loss_coeffs,
                                   init_state,
                                   self.gfn_model,
                                   self.energy_function.log_reward,
                                   discretizer,
                                   mol_batch,
                                   log_T_tensor,
                                   # fwd_loss_coeffs.exploration_std: per-step additive
                                   # LOG-STD on the sampling kernel only (the scored
                                   # density stays the policy's own), so rollouts reach
                                   # off-policy regions. 0 = today's on-policy draw.
                                   exploration_std=self._fwd_exploration_std(init_state),
                                   return_exp=return_exp,
                                   condition=condition,
                                   repeats=repeats,
                                   report_losses=report_losses,
                                   condition_log_z=self.condition_log_z,
                                   condition_id=condition_id,
                                   tb_z_source=self.tb_z_source('fwd'),
                                   step=self.step_ind,
                                   anchor_energy_fn=self._anchor_energy_phys,
                                   # a stage setting `temperatures`: only rows at the run's temperature feed the
                                   # tracker, and emp_z / z_level group by (condition, temperature)
                                   **({} if temps is None else {
                                       'tracker_rows': self._at_run_temperature(log_T_tensor),
                                       'group_by_temperature': True}),
                                   )
        self._stash_z_cal_cache(condition_id)
        if report_losses:
            self._larder_harvest('fwd', out[-1], condition, condition_id,
                                 mol_batch, None, repeats)
        return out

    def _z_fill_head_is_fillable(self):
        """Can this step's forward batch legitimately set the log Z level?

        TESTED ON THE HEAD, NOT ON `conditional`. Under a full_flow head, or a
        conditional one carrying a scalarMLP over the condition embedding, there
        is no single scalar to fill -- the level is a field, not a number. But a
        CONDITIONAL run over a single condition keeps a LearnableScalar
        (GFN(scalar_flow=...), derived from the condition set), and there the
        level is a number again. Asking the head whether it has the attribute
        `z_level_fill` actually writes (`flow_model.scalar.data`) cannot disagree
        with the actuator; asking `self.gfn_model.conditional` did, and silently
        -- the fill was refused for the whole run, log Z sat frozen at its
        bootstrap value, and the only trace was `z_fill/eval_refused_head`.

        Otherwise the requirement is that the forward branch is not itself
        training the policy against this batch, because then the level and the
        policy move together and the fill would snap to a target that is still
        moving. Two configurations satisfy that:
          freeze_policy > 0            the Z-only forward branch (today's
                                       equilibration stage);
          tb_z_source 'batch_root'     the forward TB term takes its level from
            AND a rollout cadence      the batch root rather than the learned
                                       head, so the head is not what the branch
                                       is fitting -- but only under a cadence,
                                       which is what bounds how often a
                                       policy-training batch may set the level.
        The second clause is inert today: nothing sets tb_z_source 'batch_root'.
        """
        if self.gfn_model.full_flow or not hasattr(self.gfn_model.flow_model, 'scalar'):
            return False
        if float(getattr(self.args.fwd_loss_coeffs, 'freeze_policy', 0.0) or 0.0):
            return True
        return (self.tb_z_source('fwd') == 'batch_root'
                and int(getattr(self.protocol.stage, 'fwd_rollout_every', 0) or 0) > 0)

    def _stash_z_fill_logw(self, loss_dict):
        """
        Keep this fused step's forward per-trajectory `logw` for z_level_fill.

        get_tb_loss's residual is `log_pf + log_Z - log_pb - log_r`, i.e.
        `log_Z - logw` for `logw = log_pb + log_r - log_pf`. Stashing that vector
        costs one subtract on tensors the step already produced, and it is what
        makes the fill free: no rollout and no energy call, unlike the
        rollout-mode sidecar.

        Armed only where the head is fillable -- see _z_fill_head_is_fillable.
        """
        self._z_fill_logw = None
        if loss_dict is None:
            return
        if not self._z_fill_head_is_fillable():
            return
        if not all(k in loss_dict for k in ('log_pb', 'log_r', 'log_pf')):
            return
        with torch.no_grad():
            self._z_fill_logw = (loss_dict['log_pb'] + loss_dict['log_r']
                                 - loss_dict['log_pf']).detach().reshape(-1)

    def z_level_fill(self, logw=None, source='train', apply=True):
        """
        Set log_Z directly to this batch's TB fixed point, for gaps the
        frequency-modulated servo cannot close.

        `logw` None consumes the single-use training stash; an explicit tensor
        (the eval rollout, via _eval_z_fill) leaves the stash alone. `source`
        prefixes the report keys ('' for train, 'eval_' otherwise); apply=False
        reports the measurement and moves nothing -- not Z, not the absorber's
        belief, not the cooldown clock.

        fill_mode 'snap' (default) is the gated overwrite described below;
        'absorb' is a one-dimensional Kalman filter on log Z (see the branch).

        WHY A FILL RATHER THAN MORE STEPS. The sidecar's step size is
        magnitude-blind twice over: the Huber clips dL/dZ at beta, so a batch
        800 nats out reads exactly like one 10 nats out, and Adam then
        normalises whatever survives, so the head moves ~lr_flow nats per step
        regardless. Error decays LINEARLY, not exponentially, and a large debt
        is not recoverable inside a stage's budget. The fixed point itself is
        available in closed form from data the step already paid for
        (winsorized_z_root), so there is nothing to converge TO -- only a
        question of whether the batch resolves it.

        THE TWO GATES ANSWER THAT QUESTION SEPARATELY.
          fill_threshold  how far off is far enough to stop trusting the servo.
                          Defaulted at 2x beta: within one beta the clipped
                          gradient still carries magnitude and the servo is the
                          better instrument; past it every row is saturated.
          fill_se         whether THIS batch resolves the gap it claims. The
                          root's standard error is +inf when no row is
                          unclipped, so a batch carrying only a sign can never
                          license a fill.
        Both must pass. The threshold alone would fire on noise from a
        degenerate batch; the se gate alone would fire constantly on a
        well-resolved batch sitting a nat from its optimum, which is the
        servo's job.

        WHAT A FILL INVALIDATES. log_Z is the numeraire, so moving it re-signs
        every residual at once. The tracker's two level EMAs are shifted here
        (exactly for the unclipped one, to first order for the winsorized one).
        The metric_tracker's fwd/tb_resid_clipped -- what mk_dev's `pooled`
        sensor reads -- CANNOT be shifted from here and keeps reporting the
        pre-fill level for its own time constant. fill_cooldown_steps is what
        makes that safe: without it the same corrected gap re-arms the fill on
        a stale reading. The cooldown is the guarantee; the EMA shifts are a
        courtesy so the servo does not chase a ghost in the meantime.

        Adam's moments for the flow parameter are dropped, since they describe a
        pre-fill gradient that no longer points anywhere useful -- the same
        reason bootstrap_log_z fits through a fresh local Adam.
        """
        if logw is None:
            logw = getattr(self, '_z_fill_logw', None)
            self._z_fill_logw = None  # single-use: never fill twice off one batch
        cfg = getattr(self.args, 'z_calibration', None)
        if logw is None or cfg is None:
            return
        threshold = float(getattr(cfg, 'fill_threshold', 0.0) or 0.0)
        if threshold <= 0:
            return  # the fill is off by configuration, not by accident

        # created here, not in z_calibration_tick: the fill runs BEFORE the tick,
        # so on the first fused step of a run the dict does not exist yet
        rep = self._z_cal_report = getattr(self, '_z_cal_report', None) or {}
        pfx = '' if source == 'train' else f'{source}_'
        beta = float(self.args.fwd_loss_coeffs.beta)
        try:
            root, se, frac = winsorized_z_root(logw, beta)
        except ValueError:
            rep[f'z_fill/{pfx}bad_batch'] = rep.get(f'z_fill/{pfx}bad_batch', 0) + 1
            return

        current = float(self.gfn_model.flow_model.scalar.detach())
        gap = root - current
        rep[f'z_fill/{pfx}gap'] = gap
        rep[f'z_fill/{pfx}se'] = se
        rep[f'z_fill/{pfx}frac_unclipped'] = frac
        rep[f'z_fill/{pfx}n'] = float(logw.numel())
        if not apply:
            return
        cooldown = int(getattr(cfg, 'fill_cooldown_steps', 0) or 0)
        last = getattr(self, '_z_fill_last_step', None)
        if last is not None and (self.step_ind - last) < cooldown:
            return

        mode = str(getattr(cfg, 'fill_mode', 'snap') or 'snap')
        if mode == 'snap':
            if abs(gap) <= threshold:
                return
            if abs(gap) <= float(getattr(cfg, 'fill_se', 5.0)) * se:
                # includes the se = +inf case: an all-saturated batch never fills
                rep['z_fill/blocked_by_se'] = rep.get('z_fill/blocked_by_se', 0) + 1
                return
            dz, drop_moments = gap, True
        elif mode == 'absorb':
            # ONE-DIMENSIONAL KALMAN FILTER ON log Z. State (Z, P): P is how
            # uncertain the level is; it grows by fill_process_var per step
            # between applied measurements (the policy moves Z) and shrinks when
            # a measurement lands. Each measurement (root, se) moves Z by the
            # fraction K = P_pred / (P_pred + se^2) of its gap: a precise one
            # (a 10k-sample eval batch, or any batch late in training) is close
            # to a snap, a noisy early batch-400 one is mostly averaged. No
            # thresholds: the snap gates existed to keep noise out, and this
            # weights noise down instead of discarding it. The first
            # measurement is taken whole (diffuse prior) and leaves P = se^2.
            if not math.isfinite(se):
                rep['z_fill/blocked_by_se'] = rep.get('z_fill/blocked_by_se', 0) + 1
                return
            q = float(getattr(cfg, 'fill_process_var', 0.01) or 0.0)
            P = getattr(self, '_z_fill_P', None)
            last_applied = getattr(self, '_z_fill_last_applied', None)
            if P is None:
                K, P_post = 1.0, se * se
            else:
                elapsed = max(1, self.step_ind - last_applied) if last_applied is not None else 1
                P_pred = P + q * elapsed
                K = P_pred / (P_pred + se * se)
                P_post = P_pred * (se * se) / (P_pred + se * se)
            dz = K * gap
            self._z_fill_P = P_post
            rep['z_fill/K'] = K
            rep['z_fill/P'] = P_post
            rep['z_fill/dz'] = dz
            # Adam's moments for the flow parameter describe a pre-move gradient;
            # a small absorbed step leaves them meaningful, a large one does not
            drop_moments = abs(dz) > float(getattr(cfg, 'fill_moment_reset', 0.5) or 0.0)
        else:
            raise ValueError(f"z_calibration.fill_mode must be 'snap' or 'absorb', got {mode!r}")

        target = current + dz
        with torch.no_grad():
            self.gfn_model.flow_model.scalar.data.fill_(target)
        if drop_moments:
            for name in ('fused', 'flow'):
                opt = self.optimizers.get(name)
                if opt is None:
                    continue
                for p in self.gfn_model.flow_model.parameters():
                    opt.state.pop(p, None)
        tracker = getattr(self, 'condition_log_z', None)
        if tracker is not None:
            with torch.no_grad():
                # stored residual is logw - log_Z_learned, so raising log_Z by
                # `dz` lowers every stored level reading by the same amount
                tracker.z_bias_ema -= dz
                tracker.z_grad_ema = (tracker.z_grad_ema - dz).clamp(
                    -tracker.clip_beta, tracker.clip_beta)
        self._z_fill_last_step = self.step_ind
        self._z_fill_last_applied = self.step_ind
        rep['z_fill/fired'] = rep.get('z_fill/fired', 0) + 1
        rep['z_fill/root'] = root
        print(f"z_level_fill[{mode},{source}]: log_Z {current:.3f} -> {target:.3f} "
              f"(root {root:.3f}, gap {gap:+.3f} nats, se {se:.3f}, {frac:.1%} of rows unclipped) "
              f"at step {self.step_ind}")

    def bootstrap_z_by_rollout(self, n_samples=None):
        """
        Set log Z at stage entry from a LARGE forward rollout, through the same
        winsorized-Huber root every ordinary fill uses.

        WHY THIS EXISTS. Phase 1 gives log Z no gradient at all -- the MLE stage
        never touches the flow scalar, and the phase-1 exit checkpoints carry it
        at exactly 0.0 (verified on dev_elj_p2_cruise ... _phase1_exit.pt). Phase 2
        therefore opens tens of nats from its own fixed point and the cadenced fill
        has to walk the level in, which on rr07_rr_n7_v1 took 5.5 nats over the
        first 50 steps and was still climbing at step 1000. Everything trained in
        that window is trained against a level that is simply wrong.

        WHY THE HUBER ROOT AND NOT jensen_z / emp_z. Those are the two estimates
        the record-keeping has always carried, and neither is what the loss
        optimises: the Huber TB loss's stationary point in z is the winsorized
        root, and on a batch with a catastrophic-terminal tail the three separate
        by tens of nats (measured: jensen -15.0, emp +12.7, huber -0.6 on one
        synthetic batch with a 5% tail). Seeding from an estimator the fill will
        then pull away from just spends the walk-in twice. `quick_tb_stats` now
        reports `huber_z` alongside them so the three are comparable on every
        branch.

        WHY A BIG DRAW. se ~ rms/(sqrt(B) * frac_unclipped), and the entry batch is
        the least resolved one the run ever takes -- on rr07_rr_n7_v1 the step-0
        fill ran at se 2.60 with 18% of rows unclipped, the worst of all 201 fills,
        and the absorber handed it K = 1 because P opens empty. A bootstrap is
        exactly where the whole gap gets taken, so it is exactly where the
        measurement must be the best one available rather than the worst.

        The filter is re-opened (P := None) so this fill takes the whole gap even
        when one has already been applied, and the same rollout is admitted to the
        replay buffer -- so the buffer is seeded at entry rather than filling over
        the first N steps.
        """
        n = int(n_samples or getattr(self.args, 'eval_num_samples', 0) or self.batch_size)
        eval_discretizer = get_discretizer(trajectory_T(self.args))
        # side_effects False: this is a Z measurement, not an eval. It must not
        # write tracker Emin(c) or screen/admit anchors -- the anchor buffer is
        # frozen by config here, and a bootstrap that quietly moved it would be a
        # different run from the one the config describes.
        fwd_stats, sample_batch = self.fwd_eval_sampling(
            self.gfn_model, eval_discretizer, override_num_samples=n, side_effects=False)
        logw = (fwd_stats['log_r'] + fwd_stats['log_pbs'].sum(-1)
                - fwd_stats['log_pfs'].sum(-1)).detach().flatten().double()
        finite = torch.isfinite(logw)
        if int(finite.sum()) < 2:
            print(f"bootstrap_z_by_rollout: {n} samples produced {int(finite.sum())} finite "
                  f"log w -- log Z left at its checkpoint value")
            return
        if not hasattr(self.gfn_model.flow_model, 'scalar'):
            self._bootstrap_head_by_rollout(fwd_stats, logw, finite, n)
        else:
            self._bootstrap_scalar_by_rollout(logw[finite])
        if self.protocol.flag('buffers_active'):
            # on_policy: the live gfn_model, so log_pf is the training policy's
            # own score. ORIGIN_BOOTSTRAP all the same -- this is a one-off
            # entry draw at eval_num_samples on the training grid, so a stage
            # whose buffer is mostly bootstrap rows is reading one instant.
            self.manage_replay_buffer(fwd_stats, sample_batch, on_policy=True,
                                      origin=ORIGIN_BOOTSTRAP)

    def _bootstrap_head_by_rollout(self, fwd_stats, logw, finite, n):
        """A conditional level head log Z(c) (no global scalar): the rollout's log w goes to condition_log_z as one
        forward update, so each condition's ema_logw is its own samples' trimmed mean log w, and bootstrap_log_z fits
        the head onto those. A condition with fewer than condition_log_z.min_visits rows in the draw stays out of the
        fit; the head generalises to it from the others."""
        cid = fwd_stats['condition_id'].detach().flatten().cpu()[finite.cpu()]
        lw = logw[finite].float().cpu()
        tracker = self.condition_log_z
        tracker.update(cid, lw, step=self.step_ind)
        rows = torch.nonzero((tracker.count >= tracker.min_visits) & ~torch.isnan(tracker.ema_logw)).flatten()
        target = float(tracker.ema_logw[rows].mean()) if rows.numel() else float('nan')
        print(f"bootstrap_z_by_rollout: {n} forward samples, {lw.numel()} finite, {cid.unique().numel()} conditions, "
              f"{rows.numel()} with >= {tracker.min_visits} rows; mean per-condition log w {target:.3f}; fitting the head")
        self.bootstrap_log_z()

    def bootstrap_z_offset(self, n_samples=None):
        """
        Stage-entry action bootstrap_z:offset[:<n>]: shift log Z(c) by ONE constant, for every condition, to the
        winsorized-Huber root (gflownet_losses.py::winsorized_z_root, knee fwd_loss_coeffs.beta) of the residuals
        log w - log Z(c) over a forward rollout of n samples (default eval_num_samples, else the batch size). The
        head's per-condition shape is left to its online fit.

        WHY. A weights-only load into a TB stage carries no condition_log_z state, so the bare bootstrap_z (a
        regression onto the tracker's ema_logw) has nothing to fit, and bootstrap_z:rollout fits only conditions with
        condition_log_z.min_visits rows in its draw: with tens of thousands of conditions a rollout of a few thousand
        gives it none. The head then opens where MLE left it, at 0, and walks to the forward level at the rate its
        optimizer allows: pool8_big2_nov17_tb (wandb dh0y8yvg) opened 21 nats below and closed ~1.4 nats per 1k
        steps, and its TB error over the first 11k steps was that walk, sqrt(logw_std^2 + gap^2), to 0.1 nats.

        WHY THE HUBER ROOT. The forward emp_z sidecar moves the head with beta * smooth_l1(target, Z(c), beta), so the
        head's shared offset comes to rest where the residuals' clipped mean is zero: a Huber location with knee beta,
        not a mean. On a wide, skewed log w the two sit tens of nats apart (a local norbornane smoke: mean -46.7,
        root -6.6 on one 2000-row eval), and a seed at the mean would hand the sidecar that gap to walk. emp_z's
        targets are per-condition group means of forward groups of >= 2 rows; a uniform draw over many conditions is
        nearly all singletons, so the root here is taken over rows, which matches it exactly only when groups are
        singletons and is otherwise wider than the pair means by the within-condition spread.

        A Z measurement, not an eval: no tracker, anchor or replay-buffer writes. On the store route the scored rows
        are written to the store, tagged and undrawn. Applied to every policy copy (_policies). Left as loaded, with a
        line saying so, when the draw has under two finite rows or the root is not identified (winsorized_z_root's
        ValueError, or a non-finite root).

        In a stage setting `temperatures` the rows are drawn over the stage's list (fwd_eval_sampling temperatures).
        With one temperature listed, the root is the one above. With several, one root is taken per listed temperature
        (a temperature with under two finite rows or no root is skipped, with a printed line) and the shift is the
        smallest of them, so the head opens at or under every temperature's root; every root is printed and kept as
        boot/root@T for the next readout (_temperature_readouts).
        """
        n = int(n_samples or getattr(self.args, 'eval_num_samples', 0) or self.batch_size)
        if not all(hasattr(p, 'shift_level') for p in self._policies()):
            raise NotImplementedError("bootstrap_z:offset needs a policy with shift_level (models/nf_policy.py::"
                                      "NFPolicy); use bootstrap_z:rollout on this route")
        temps = self._stage_temperatures() if getattr(self, 'row_store', None) is not None else None
        eval_discretizer = get_discretizer(trajectory_T(self.args))
        fwd_stats, boot_batch = self.fwd_eval_sampling(
            self.gfn_model, eval_discretizer, override_num_samples=n, side_effects=False,
            **({} if temps is None else {'temperatures': temps}))
        if getattr(self, 'row_store', None) is not None:
            self._store_admit(fwd_stats, boot_batch, ORIGIN_BOOTSTRAP, eval_row=True, drawable=False)
        logw = (fwd_stats['log_r'] + fwd_stats['log_pbs'].sum(-1)
                - fwd_stats['log_pfs'].sum(-1)).detach().flatten().double()
        head = fwd_stats['log_flow'][:, 0].detach().flatten().double()
        resid = logw - head
        finite = torch.isfinite(resid)
        if temps is not None and len(set(temps)) > 1:
            self._bootstrap_z_offset_per_temperature(temps, fwd_stats, logw, head, resid, n)
            return
        if int(finite.sum()) < 2:
            print(f"bootstrap_z_offset: {n} samples produced {int(finite.sum())} finite log w -- log Z left as loaded")
            return
        beta = float(self.args.fwd_loss_coeffs.beta)
        try:
            delta, se, frac = winsorized_z_root(resid[finite], beta)
        except ValueError as e:
            print(f"bootstrap_z_offset: no Huber root on {int(finite.sum())} rows ({e}) -- log Z left as loaded")
            return
        delta, se, frac = float(delta), float(se), float(frac)
        if not math.isfinite(delta):
            print(f"bootstrap_z_offset: Huber root {delta} on {int(finite.sum())} rows -- log Z left as loaded")
            return
        for p in self._policies():
            p.shift_level(delta)
        print(f"bootstrap_z_offset: {int(finite.sum())}/{n} finite forward samples; mean log w {float(logw[finite].mean()):.3f}, "
              f"mean log Z(c) {float(head[finite].mean()):.3f} -> {float(head[finite].mean()) + delta:.3f} "
              f"(shift {delta:+.3f} = Huber root of log w - log Z(c), knee {beta:g}, se {se:.3f}, "
              f"{frac:.0%} of rows inside the knee; mean residual {float(resid[finite].mean()):+.3f})")

    def _bootstrap_z_offset_per_temperature(self, temps, fwd_stats, logw, head, resid, n):
        """bootstrap_z_offset in a stage listing several temperatures: one winsorized-Huber root of log w - log Z(c) per
        listed temperature (rows counted at the listed temperature nearest their log10 T), the head shifted by the
        smallest. A temperature with under two finite rows or no finite root is skipped; with none left, log Z is left
        as loaded."""
        beta = float(self.args.fwd_loss_coeffs.beta)
        listed = sorted(set(float(v) for v in temps))
        lt = torch.as_tensor(fwd_stats['log_T_tensor']).detach().double().flatten()
        which = (lt[:, None] - torch.log10(torch.tensor(listed, dtype=torch.float64))[None, :]).abs().argmin(1)
        finite = torch.isfinite(resid)
        roots, lines = {}, []
        for j, T in enumerate(listed):
            m = finite & (which == j)
            if int(m.sum()) < 2:
                lines.append(f"T {T:g}: {int(m.sum())} finite rows, skipped")
                continue
            try:
                delta, se, frac = (float(v) for v in winsorized_z_root(resid[m], beta))
            except ValueError as e:
                lines.append(f"T {T:g}: no Huber root on {int(m.sum())} rows ({e}), skipped")
                continue
            if not math.isfinite(delta):
                lines.append(f"T {T:g}: Huber root {delta} on {int(m.sum())} rows, skipped")
                continue
            roots[T] = delta
            lines.append(f"T {T:g}: root {delta:+.3f} (se {se:.3f}, {frac:.0%} inside the knee, {int(m.sum())} rows, "
                         f"mean log w {float(logw[m].mean()):.3f}, mean log Z(c) {float(head[m].mean()):.3f})")
        self._boot_roots = {f'boot/root@{T:g}': v for T, v in roots.items()}
        if not roots:
            print(f"bootstrap_z_offset: no temperature of {listed} has a root on {n} samples -- log Z left as loaded; "
                  + '; '.join(lines))
            return
        delta = min(roots.values())
        for p in self._policies():
            p.shift_level(delta)
        print(f"bootstrap_z_offset: {int(finite.sum())}/{n} finite forward samples over temperatures {listed}; shift "
              f"{delta:+.3f} = the smallest per-temperature Huber root of log w - log Z(c) (knee {beta:g}, spread "
              f"{max(roots.values()) - delta:.3f}); " + '; '.join(lines))

    def _bootstrap_scalar_by_rollout(self, logw):
        before = float(self.gfn_model.flow_model.scalar.detach())
        self._z_fill_P = None            # re-open the filter: take the whole gap
        self._z_fill_last_step = None    # and bypass any cooldown
        self.z_level_fill(logw=logw, source='boot', apply=True)
        after = float(self.gfn_model.flow_model.scalar.detach())
        print(f"bootstrap_z_by_rollout: log Z {before:.3f} -> {after:.3f} "
              f"from {logw.numel()} forward samples")

    def _eval_z_fill(self, fwd_stats):
        """Feed the eval rollout's log w to z_level_fill (z_calibration.fill_from_eval).

        The eval batch is the most precise Z measurement the run makes: se
        scales as 1/sqrt(B), and eval_num_samples is 2500-10000 against a
        training batch of 400-1600. 'report' logs z_fill/eval_gap and
        z_fill/eval_se beside the training fill's; 'fill' applies it through
        the same actuator (under fill_mode 'absorb' its precision sets its
        weight automatically). Refused, with the reason logged, when the eval
        batch is not a sample of the training policy at the training target:
        temperature conditioning (a temperature sweep), or the weight average
        (ema_decay on model.kind nf: the eval drew from the averaged weights). Eval and training share
        one grid (utils.trajectory_T).
        """
        cfg = getattr(self.args, 'z_calibration', None)
        mode = str(getattr(cfg, 'fill_from_eval', 'off') or 'off') if cfg is not None else 'off'
        if mode == 'off':
            return
        if mode not in ('report', 'fill'):
            raise ValueError(f"z_calibration.fill_from_eval must be off, report or fill, got {mode!r}")
        rep = self._z_cal_report = getattr(self, '_z_cal_report', None) or {}
        reason = None
        if not self._z_fill_head_is_fillable():
            reason = 'head'
        elif getattr(self.args, 'temperature_conditioning', False):
            reason = 'temperature'
        elif getattr(self, 'weight_avg', None) is not None:   # the eval drew from the averaged weights
            reason = 'weight_average'
        if reason is not None:
            rep[f'z_fill/eval_refused_{reason}'] = rep.get(f'z_fill/eval_refused_{reason}', 0) + 1
            return
        logw = (fwd_stats['log_r'] + fwd_stats['log_pbs'].sum(-1)
                - fwd_stats['log_pfs'].sum(-1)).detach().flatten().double()
        logw = logw[torch.isfinite(logw)]
        if logw.numel() < 2:
            return
        self.z_level_fill(logw=logw, source='eval', apply=(mode == 'fill'))

    def _stash_z_cal_cache(self, condition_id):
        """
        Pair the detached condition embedding the model stashed during the fwd
        rollout that just ran (gfn._z_cal_embedding, written in get_traj_fwd)
        with that rollout's condition_ids, reduced to one row per unique
        condition (repeats/tiling broadcast identical embedding rows per id).
        Consumed by z_calibration_tick, which re-feeds the cached embeddings to
        flow_model between rollouts -- so calibration steps never need their
        own rollout or conditioner pass. The cache is at most one train step
        stale in embedding terms (conditioner params move under it), which is
        the same one-step staleness every other use of the batch tolerates.
        """
        cfg = getattr(self.args, 'z_calibration', None)
        if cfg is None:
            return
        # GATED ON THE SAME TWO FACTS z_calibration_tick GATES ON, because this
        # cache is the only thing that tick's `regression` branch consumes.
        #
        # This used to read `cfg.enabled`, which is in utils._RETIRED_KEYS and
        # hard-fails at load -- so no config could set it, the cache was never
        # populated, and the `mode == 'regression'` gate in z_calibration_tick
        # returned every time. `mode: regression` was unreachable for as long as
        # that key has been retired, and unreachable SILENTLY: the run logs
        # z_cal/p = 0.0 and no z_cal/train_rms, which is exactly what a
        # calibration that ran and had nothing to do also looks like.
        #
        # The mode check is not just an optimisation. On the rollout route this
        # stash is pure cost -- an embedding slice and a unique() per fwd step
        # for a cache nothing reads.
        if not self.protocol.flag('z_calibration'):
            return
        if getattr(cfg, 'mode', 'rollout') != 'regression':
            return
        emb = getattr(self.gfn_model, '_z_cal_embedding', None)
        if emb is None or condition_id is None:
            return
        ids = condition_id.detach().to(emb.device).flatten()
        if ids.shape[0] != emb.shape[0]:
            return  # unexpected pairing; drop rather than mis-pair
        uniq, inverse = torch.unique(ids, return_inverse=True)
        first = torch.full((uniq.shape[0],), ids.shape[0],
                           dtype=torch.long, device=emb.device)
        first.scatter_reduce_(0, inverse,
                              torch.arange(ids.shape[0], device=emb.device),
                              reduce='amin', include_self=True)
        self._z_cal_cache = (emb[first], uniq.cpu())

    def scramble_applicable(self):
        """
        Structural applicability guard for the condition-embedding scramble
        (the stage flag scramble_conditions decides intent; this decides
        whether the mechanism can apply at all): the model must be conditional,
        and on vector conditions only -- under conditions_type='molecule'
        erasing molecule identity isn't the goal. The scramble itself lives
        inside the model (GFN._maybe_scramble_condition_embedding: conditioner
        runs on the TRUE pairing so the trunk sees real-scale embeddings, then
        its detached output rows are tile-permuted at the conditioner->trunk
        seam), so the trunk is actively trained to ignore the embedding and the
        stage's product is the unconditional mixture by construction rather
        than by MLE's empirical insensitivity to conditioning. No scrambled
        tensor ever exists outside the model, so condition/condition_id pairing
        in buffers, trackers, and per-sample losses is structurally safe.
        """
        return self.gfn_model.conditional and self.gfn_model.conditions_type == 'vector'

    def bwd_train_step(self,
                       discretizer,
                       repeats: int,
                       report_losses: bool = False,
                       target_cids=None,
                       condition_draw=None):
        # condition_draw: the fused step's aligned per-condition decision
        # (_choose_draw_conditions), or None for today's draw
        condition, condition_id, inds, latents, log_reward, mol_batch, traj = self.draw_bwd_sample(
            repeats, target_cids=target_cids,
            **({'condition_draw': condition_draw} if condition_draw is not None else {}))

        # unconditional-prior training: the scramble lives INSIDE the model, at the
        # conditioner->trunk seam (see GFN._maybe_scramble_condition_embedding) --
        # train.py hands down only the K-tile size. `condition`/`condition_id` here
        # stay correctly paired everywhere they flow: buffers, the tracker update
        # inside the loss, and the per-sample resids written back below.
        scramble_tiles = repeats if (self.protocol.flag('scramble_conditions')
                                     and self.scramble_applicable()) else 0

        loss, loss_dict = get_gfn_backward_loss(self.args.bwd_loss_coeffs,
                                                latents.to(self.device),
                                                self.gfn_model,
                                                None if log_reward is None else log_reward.to(self.device),
                                                discretizer,
                                                mol_batch,
                                                condition=condition,
                                                scramble_condition_tiles=scramble_tiles,
                                                repeats=repeats,
                                                report_losses=report_losses,
                                                trajectories=traj,
                                                condition_log_z=self.condition_log_z,
                                                condition_id=condition_id,
                                                tb_z_source=self.tb_z_source('bwd'),
                                                update_log_z=self._offpolicy_feeds_log_z(),
                                                step=self.step_ind,
                                                # J_B side of the z_match delta gate; a scrambled
                                                # embedding's log_pf is not the conditional
                                                # policy's level, so skip the feed there. Replay
                                                # deliberately never feeds either stream.
                                                mode_level_stream=None if scramble_tiles else 'bwd',
                                                # bwd_loss_coeffs.score with score_force 'live' scores the rows'
                                                # force now, at the route's temperature
                                                log_reward_fn=getattr(getattr(self, 'energy_function', None),
                                                                      'log_reward', None),
                                                log_T_tensor=self._bwd_log_T(latents),
                                                tracker_rows=self._row_tracker_rows(mol_batch))

        if self.row_store is not None:
            # a scrambled condition's log q is not the row's own: no write
            if not scramble_tiles:
                self._store_touch(inds, loss_dict)
            if getattr(mol_batch, 'row_log_T', None) is not None and loss_dict is not None:
                self._tally_temperature_rows('bwd', mol_batch.row_log_T, loss_dict.get('resid'))
        elif 'resid' in loss_dict:   # a reward-free draw has no residual to rank rows by
            priority = self._bwd_retention_priority(loss_dict)
            if self.bwd_sampling_mode == 'dataset':
                self.prior_dataset.update_losses(priority, inds)
            elif self.bwd_sampling_mode == 'prior':
                self.prior_buffer.update_losses(priority, inds)

        self._larder_harvest('bwd', loss_dict, condition, condition_id,
                             mol_batch, traj, repeats,
                             scramble_tiles=scramble_tiles)
        return loss, loss_dict

    def _bwd_retention_priority(self, loss_dict):
        """
        Per-sample priority for prior/dataset buffer retention (purge_lowest
        keeps the HIGH-priority samples), centered on the tracker's
        per-condition mean (ema_logw) -- the buffer's OWN normalizer -- in
        every stage, not just the terminal one. Rationale (same as the re-centered
        bwd under_coverage metric, see _bwd_under_center): whenever the
        learned Z lags the buffer-implied level -- the standing condition of
        any fused stage, not just the untrained-Z init the terminal stage starts
        from -- |log_Z - log_w| is
        dominated by that collective offset, so ranking by it degenerates to
        ranking by log_w alone (one-sided) and skews retention to
        off-policy/blowup tails instead of the samples that define each
        condition's Var(log w) spread. The centered two-sided ranking keeps
        the spread-defining samples in every regime, and coincides with the
        raw ranking exactly when Z has genuinely caught up. Falls back to raw
        resid where condition_id is absent or the tracker isn't warmed for
        that condition.
        """
        resid = loss_dict['resid']
        cid = loss_dict.get('condition_id')
        if cid is not None and hasattr(self, 'condition_log_z'):
            center, mask = self.condition_log_z.lookup(cid)
            log_w = loss_dict['log_r'] + loss_dict['log_pb'] - loss_dict['log_pf']
            centered = log_w - center.to(log_w.device)
            resid = torch.where(mask.to(log_w.device), centered, resid)
        return resid.abs()

    def replay_train_step(self,
                          discretizer,
                          repeats: int,
                          report_losses: bool = False,
                          side_effects: bool = True,
                          val_rows: int = 0,
                          condition_draw=None):
        """condition_draw is the fused step's aligned per-condition decision
        (_choose_draw_conditions); None = today's draw.

        side_effects=False draws and scores WITHOUT writing back to the
        buffer or the metric tracker. Used by z_calibration's replay mode, which
        fires at its own rate and must not be mistaken for training, and by the
        held-out probe (_replay_val_stats) via val_rows > 0 -- which draws the
        HELD-OUT rows, unweighted and with the Z tracker read-only, so its loss
        is the same functional as this step's training loss on rows the policy
        has never trained on.

        The three writes below are not bookkeeping, they are the inputs to two
        other controllers: `ema_loss` and `ema_logw` set the prioritised draw
        and the displacement purge, and `ema_loss` against the frozen
        `birth_loss` IS the memorisation sensor (module_buffers.md B8). A
        calibration tick correcting rows at its own cadence would show up there
        as absorption the training branch did not do, so the servo would read a
        memorisation signal manufactured by the instrument watching for it."""

        condition, condition_id, inds, latents, log_reward, mol_batch, traj = \
            self.draw_replay_sample(
                repeats, val_rows=val_rows,
                **({'condition_draw': condition_draw} if condition_draw is not None else {}))

        loss, loss_dict = get_gfn_backward_loss(self.args.replay_loss_coeffs,
                                                latents.to(self.device),
                                                self.gfn_model,
                                                log_reward.to(self.device),
                                                discretizer,
                                                mol_batch,
                                                condition=condition,
                                                repeats=repeats,
                                                report_losses=report_losses,
                                                trajectories=traj,
                                                condition_log_z=self.condition_log_z,
                                                condition_id=condition_id,
                                                tb_z_source=self.tb_z_source('replay'),
                                                # the probe reads the per-condition
                                                # Z target the training call just
                                                # used; it must not write one
                                                update_log_z=(self._offpolicy_feeds_log_z()
                                                              and not val_rows),
                                                step=self.step_ind,
                                                sample_weights=(None if val_rows
                                                                else self._replay_is_w),
                                                # its OWN slot: this runs after bwd
                                                # in the fused step. The probe and
                                                # the z_calibration tick stash nothing.
                                                live_stash=('replay' if (side_effects
                                                                         and not val_rows)
                                                            else None),
                                                # getattr: the stub modellers in tests/losses
                                                # carry no energy function; the term is off there
                                                log_reward_fn=getattr(getattr(self, 'energy_function', None),
                                                                      'log_reward', None),
                                                log_T_tensor=getattr(mol_batch, 'replay_log_T', None),
                                                tracker_rows=self._row_tracker_rows(mol_batch))

        if not side_effects:
            return loss, loss_dict

        if self.row_store is not None:
            self._store_touch(inds, loss_dict)
            if getattr(mol_batch, 'row_log_T', None) is not None and loss_dict is not None:
                self._tally_temperature_rows('replay', mol_batch.row_log_T, loss_dict.get('resid'))
            self._larder_harvest('replay', loss_dict, condition, condition_id,
                                 mol_batch, traj, repeats,
                                 sample_weights=self._replay_is_w)
            return loss, loss_dict

        self.replay_buffer.update_losses(loss_dict['resid'].abs(), inds)
        # Refresh the per-row log w EMA. This is what makes the prioritised draw
        # possible at all -- prioritised_weights reconstructs the SIGNED residual
        # as log_Z - ema_logw, and ema_loss (|resid|) cannot supply the sign.
        # The field and its checkpoint round-trip already existed; nothing
        # called it until now.
        logw = (loss_dict['log_r'] + loss_dict['log_pb'] - loss_dict['log_pf']).detach()
        self.replay_buffer.update_logw_stats(logw, inds)

        # Memorisation sensor -> the METRIC TRACKER, not just the wandb metrics
        # dict: the fwd_rollout_triggers ess_min / val_gap_max read it through
        # metric_tracker.get, so a stat that only reaches the report path is
        # invisible to them. On the 10-step metric cadence, like every other
        # rolling stat -- it is a mean over all resident rows.
        #
        # 'replay' has a second writer, _update_rolling on replay_step_count %
        # 10, whose phase against step_ind is not fixed (a resume re-runs the
        # saved step and shifts it by one). MetricTracker clocks each key on its
        # own last write, so both families decay on dt = 10 whatever the phase.
        # absorption_stats returns already-prefixed keys and the tracker
        # prefixes again, hence the strip.
        if self.step_ind % 10 == 0:
            payload = {}
            if (st := self.replay_buffer.absorption_stats()):
                payload.update({'ema_loss_mean': st['replay/ema_loss_mean'],
                                'birth_loss_mean': st['replay/birth_loss_mean'],
                                'resid_vs_intake': st['replay/resid_vs_intake'],
                                'lambda_tau': st['replay/lambda_tau']})
            payload.update(self._policy_drift_stats(inds, loss_dict.get('log_pf')))
            payload.update(self._replay_val_stats(
                discretizer, float(loss.detach()),
                train_resid=loss_dict.get('resid'), train_weights=self._replay_is_w))
            if payload:
                self.metric_tracker.update('replay', payload, self.step_ind)

        self._larder_harvest('replay', loss_dict, condition, condition_id,
                             mol_batch, traj, repeats,
                             sample_weights=self._replay_is_w)
        return loss, loss_dict

    def _condition_is_redrawn(self):
        """True when draw_replay_sample's condition_samples call RE-DRAWS a
        quantity that enters the condition vector, so a stored row is scored
        under a different condition at draw than at admission.

        It calls condition_samples(mol_batch, repeats=...) with no temperature
        and no sg_inds, and condition_samples then samples log T, the space
        group and Z' afresh. Only quantities that reach the forward kernel
        matter -- it sees (state, t, condition_embedding, t_next, dts) -- so the
        redraw closes the drift metric exactly when one of them is IN the
        condition: temperature_conditioning, or sg/zp conditioning with more
        than one choice. vector/embedding/molecule conditioning read off the
        stored row and are stable across a draw.

        MUST BE EXTENDED whenever condition_samples gains another redrawn term
        that enters `conds`; otherwise the metric silently starts measuring the
        redraw instead of the policy. Cached: the energy function is fixed for
        the run."""
        cached = getattr(self, '_cond_redrawn', None)
        if cached is not None:
            return cached
        ef = self.energy_function
        out = bool(getattr(ef, 'temperature_conditioning', False)
                   or (getattr(ef, 'sg_conditioning', False)
                       and len(getattr(ef, 'space_groups', ()) or ()) > 1)
                   or (getattr(ef, 'zp_conditioning', False)
                       and len(getattr(ef, 'z_primes', ()) or ()) > 1))
        self._cond_redrawn = out
        if out:
            print("replay policy-drift metric CLOSED: this route redraws the "
                  "condition at every replay draw, so log_pf at birth and at draw "
                  "are scored under different conditions.", flush=True)
        return out

    @torch.no_grad()
    def _policy_drift_stats(self, inds, log_pf_now):
        """How far the POLICY has moved off the trajectories it stored.

        d_i = log_pf_now - birth_log_pf over the drawn rows carrying a birth
        score: the current policy's score for a stored trajectory against the
        score the policy that generated it gave. Non-circular, unlike any
        Z-fit statistic, because nothing in the fill or the servo touches
        either side.

        policy_drift_std is the HEADLINE. d is a sum over T x data_ndim
        Gaussian log-density differences, so the Kish ESS of exp(d) is pinned
        at its 1/n floor once std(d) is a couple of nats and carries no
        gradation there; std stays informative on both sides and is the
        statistic any future bar must be keyed on. ess_frac is logged beside it
        because it is the recognisable form, not because it resolves.

        Returns bare (unprefixed) keys for the tracker. On the thin path the
        drift keys are ABSENT but covered_frac is still published, so 'nothing
        carries a birth score' never looks like 'replay is not running'."""
        self._replay_drift_std = None
        if log_pf_now is None or self._condition_is_redrawn():
            return {}
        idx = torch.as_tensor(np.asarray(inds).ravel(), dtype=torch.long)
        b = self.replay_buffer.birth_log_pf[idx].double()
        now = log_pf_now.detach().double().cpu().flatten()
        if now.numel() != b.numel():
            return {}
        d = now - b
        n_tot = d.numel()
        if n_tot == 0:
            return {}
        ok = torch.isfinite(d)
        n_ok = int(ok.sum())
        covered = float(n_ok) / float(n_tot)
        if n_ok < 2:
            return {'policy_drift_covered_frac': covered}
        d = d[ok]
        # max-shifted so an 800-nat spread stays finite; Kish is invariant to
        # a uniform rescaling of the weights, so the shift is exact
        w = torch.exp(d - d.max())
        s1, s2 = float(w.sum()), float((w * w).sum())
        std = float(d.std(unbiased=True))
        self._replay_drift_std = std
        return {'policy_drift_std': std,
                # SIGNED, where std/nats/ess are all magnitudes: the spread of
                # the drift (decorrelation) and its level shift are different
                # things and a policy can do either alone. Diagnostic ONLY.
                #
                # NOT a log w drift, and nothing should read it as one. Only
                # log_r is fixed for a stored row -- that is what makes replay
                # energy-free -- while `learn_pb` re-scores log_pb on every draw
                # exactly as it re-scores log_pf, so
                #     d log w = d log_pb - d log_pf
                # and this is the second term alone. Measuring d log w needs a
                # birth_log_w column the buffer does not have.
                'policy_drift_signed': float(d.mean()),
                'policy_drift_nats': float(d.abs().mean()),
                'policy_drift_ess_frac': (s1 * s1 / (n_ok * s2)) if s2 > 0 else 1.0,
                'policy_drift_covered_frac': covered}

    @staticmethod
    def _weighted_median(x, w=None):
        """Median of `x`, or the w-weighted median when `w` is given.

        The training draw is PRIORITISED, so a plain median over drawn rows is a
        median of the priority distribution, not of the buffer. The same weights
        that make the mean unbiased for the uniform-buffer average
        (prioritised_weights: E_p[w f] = E_uniform[f]) make this the uniform
        buffer's median, so the two sides of the gap estimate the same quantile
        of the same population. Ties and zero weights are harmless; an all-zero
        weight vector falls back to the unweighted median."""
        x = x.flatten()
        if x.numel() == 0:
            return float('nan')
        if w is None:
            return float(x.median())
        # .to(x.device): the IS weights are kept host-side (_replay_is_w is built
        # on CPU by the buffer's draw) while `resid` is on the accelerator, so the
        # argsort's indices and the weight vector land on different devices. The
        # CPU-only unit tests could not see this -- it failed on the first live
        # measurement instead, at step 10.
        w = w.flatten().clamp(min=0).to(x.device, x.dtype)
        if w.numel() != x.numel():
            # K repeats tile over the batch, exactly as the loss reduction does
            reps = x.numel() // max(w.numel(), 1)
            if reps * w.numel() != x.numel():
                return float(x.median())
            w = w.repeat_interleave(reps)
        total = float(w.sum())
        if not (total > 0):
            return float(x.median())
        order = torch.argsort(x)
        xs, cw = x[order], torch.cumsum(w[order], 0) / total
        idx = int(torch.searchsorted(cw, torch.tensor(0.5, device=cw.device, dtype=cw.dtype)))
        return float(xs[min(idx, xs.numel() - 1)])

    @torch.no_grad()
    def _replay_val_stats(self, discretizer, train_loss, train_resid=None,
                          train_weights=None):
        """The generalisation gap on the replay buffer: the same statistic, at
        the same parameters and the same Z, on rows that are never trained on.

        val_gap > 0 means the policy fits the exact stored trajectories better
        than equivalent ones it has not seen. Because it is a DIFFERENCE of two
        summaries taken within one step, a Z-level or loss-scale error shifts
        both sides together. It scores STORED trajectories through
        prebuilt_sample_to_reward, so it calls no energy function
        (docs/design/rarer_rollouts.md invariant 2).

        TWO SPELLINGS ARE REPORTED, and `val_gap_nats` is the one to read.

          val_gap       mean Huber loss, val minus train. NATS SQUARED, and a
                        MEAN of a statistic whose knee (beta 80) sits inside the
                        residual distribution (rms ~72 nats on rr07_rr_n7_v1), so
                        ~a quarter of rows land in the linear regime and the mean
                        is set by how many catastrophic rows fell on each side.
                        Measured 2026-09-07: one row at |resid| = 200 moves it by
                        63 -- larger than the whole median gap of 45. Kept only so
                        series already recorded stay comparable.
          val_gap_nats  median |resid|, val minus train, in NATS. One row cannot
                        move a median, and nats are the units every other scale on
                        the run is in (policy drift 13, log Z motion 8, fill se
                        1.5), so the number can be compared to something. The
                        train side uses the IS-WEIGHTED median so both sides
                        estimate the same quantile of the same population.
          val_gap_nats_se  the median's own standard error, from the val side's
                        MAD: 1.858 * MAD / sqrt(n) (the normal-consistent
                        1.253 * sigma / sqrt(n) with sigma = 1.4826 * MAD). A gap
                        inside ~2 se is not a measurement, and at val_cap 256 that
                        floor is ~2 nats -- which is what the sensor's resolution
                        actually is, stated rather than inferred.

        train_resid / train_weights are the TRAINING call's per-row residual and
        IS weights; without them only the loss-unit pair is written."""
        k = self._replay_val_size()
        if k <= 0:
            return {}
        # get_gfn_backward_loss writes gfn._live_replay under this flag, and
        # fused_train_step's pooled-VarGrad block reads it later in the SAME
        # step -- the probe must not be what that term sees. (val_rows > 0
        # already stashes nothing; the flag is the second guard.)
        stash = getattr(self.gfn_model, '_stash_live_branches', False)
        try:
            self.gfn_model._stash_live_branches = False
            _, loss_dict = self.replay_train_step(
                discretizer, repeats=self.mode_repeats('replay'),
                report_losses=True, side_effects=False, val_rows=k)
        except Exception as e:
            if not is_cuda_oom(e):
                raise
            # a diagnostic must never cut the global batch size: skip the
            # measurement and say so on the same clock as the series it
            # explains, so a val series that stops is a number rather than a
            # hole
            torch.cuda.empty_cache()
            return {'val_skips': 1.0}
        finally:
            self.gfn_model._stash_live_branches = stash
        losses = loss_dict['losses'].detach().flatten()
        val_loss = float(losses.mean())
        out = {'val_loss': val_loss,
               'val_gap': val_loss - train_loss,
               'val_n': float(losses.numel()),
               'val_skips': 0.0}

        # The nats spelling. |resid| is the per-row distance from log Z that the
        # Huber loss is a function of, so a robust summary of it is the same
        # quantity the loss reports, minus the squaring and the tail weighting.
        vr = loss_dict.get('resid')
        if vr is None or train_resid is None:
            return out
        vr = vr.detach().abs().flatten()
        vr = vr[torch.isfinite(vr)]
        tr = train_resid.detach().abs().flatten()
        if vr.numel() < 2 or tr.numel() < 1:
            return out
        v_med = self._weighted_median(vr)
        t_med = self._weighted_median(tr, train_weights)
        out['val_resid_med'] = v_med
        out['train_resid_med'] = t_med
        out['val_gap_nats'] = v_med - t_med
        # MAD-based se of the val median. Only the val side is used: the train
        # median is over ~2x the rows and is IS-weighted, so its se is the
        # smaller of the two and the sum is dominated by this term.
        mad = float((vr - v_med).abs().median())
        out['val_gap_nats_se'] = 1.858 * mad / (vr.numel() ** 0.5)
        return out

    @torch.no_grad()
    def _bwd_log_T(self, latents):
        """log10 T per stored row for a live reward call on the bwd branch (bwd_loss_coeffs.score, score_force 'live'):
        the route's temperature. None when the energy function has none (the loss then refuses a live force)."""
        ef = getattr(self, 'energy_function', None)
        T = getattr(ef, 'temperature', None)
        if T is None or bool(getattr(ef, 'temperature_conditioning', False)):
            return None
        return torch.full((latents.shape[0],), math.log10(float(T)))

    def _row_tracker_rows(self, mol_batch):
        """The bwd or replay rows that feed condition_log_z: under a stage setting `temperatures`, those drawn at the run's
        temperature (the batch's `row_log_T`, _store_draw); None, every row, otherwise."""
        row_log_T = getattr(mol_batch, 'row_log_T', None)
        return None if row_log_T is None else self._at_run_temperature(row_log_T)

    def draw_bwd_sample(self, repeats, target_cids=None, condition_draw=None):
        if self.row_store is not None:   # MLE: fresh kicks of anchors; TB: stored children
            kind = 'mle' if self.bwd_sampling_mode == 'dataset' else 'bwd'
            return self._store_draw(kind, repeats, target_cids=target_cids if kind == 'bwd' else None)
        traj = None
        if condition_draw is not None:
            # THE ALIGNED PER-CONDITION DRAW: exactly prior_rows distinct rows for
            # each condition the fused step chose, then `repeats` tiling. No
            # blocking, no loss weighting, no forward alignment: the condition
            # set and the rows per condition are fixed by the decision.
            if self.bwd_sampling_mode != 'prior':
                raise ValueError(
                    f"condition_draw needs bwd_sampling_mode 'prior' (it draws from "
                    f"prior_buffer), got {self.bwd_sampling_mode!r}.")
            cids, rows = condition_draw['cids'], int(condition_draw['prior_rows'])
            mol_batch, inds = next(
                self.prior_buffer.loader(
                    batch_size=int(cids.size) * rows, mode='graphs',
                    repeats=repeats, return_inds=True,
                    draw_cids=cids, rows_per_condition=rows))
            latents = self._batch_latents(mol_batch)
            latents = latents.to(self.device)
        elif self.bwd_sampling_mode == 'dataset':
            mol_batch, inds = next(
                self.prior_dataset.loader(
                    batch_size=self.batch_size, mode='graphs',
                    repeats=repeats, return_inds=True,
                    weighted=False,
                    temperature=0.1, beta=1.0))

            latents = self._batch_latents(mol_batch)
            latents = latents.to(self.device)
            self._mle_rows_drawn = int(getattr(self, '_mle_rows_drawn', 0)) + int(len(inds))
            if (getattr(self, '_noised_prior_settings', None) or {}).get('live_kernel'):
                # the stored row is the anchor; MLE trains on a fresh draw around it (log R stays the anchor's)
                latents = self._live_kernel_draw(latents, inds, mol_batch, repeats=repeats)

        elif self.bwd_sampling_mode == 'prior':
            # condition-blocked draws (C conditions x up to M distinct terminals
            # each) only while condition-grouped bwd VarGrad is active (var_conditioning:
            # vg_lb = phase2_bwd_vg_lb; _activate_phase3_losses turns it off) --
            # its cross-terminal signal otherwise only arrives via birthday
            # collisions. Phase 3's per-sample TB prefers the broad-coverage
            # independent draws, which block_m = 0 restores automatically.
            blc = self.args.bwd_loss_coeffs
            # ANY grouped-variance objective arms the blocked draw -- asked via
            # the shared predicate, never re-listed here. Open-coding the test
            # has failed twice: `vg_lb` alone missed vg_lme (2026-08-26), and
            # `vg_lb or vg_lme` missed pooled_vg (2026-08-28, measured
            # bwd/vg_group_size_mean 1.30 against the control's 1.99, three
            # quarters of backward rows contributing exactly zero). Both times
            # silently. NOTE the blocked path still bypasses weighted_bwd_sampling
            # -- a stage asking for both gets blocking; see _sample_indices.
            block_m = int(getattr(blc, 'condition_block_m', 0) or 0) \
                if _runs_grouped_vargrad(self.args, blc) else 0
            # gentle loss-weighted draw when the stage sets weighted_bwd_sampling:
            # tilt a small slice of the batch toward high-residual conditions via
            # the buffer's own ema_loss (the _bwd_retention_priority signal), so a
            # lagging condition draws extra bwd gradient without starving the rest.
            # beta is the UNIFORM fraction (floor): 0.9 => 10% of the batch
            # loss-weighted, 90% uniform. block_m draws bypass weighting entirely.
            weighted_bwd = self.protocol.flag('weighted_bwd_sampling')
            bwd_beta = getattr(self.args.buffers.prior_buffer, 'weighted_bwd_beta', 0.9) \
                if weighted_bwd else 1.0
            mol_batch, inds = next(
                self.prior_buffer.loader(
                    batch_size=self.batch_size, mode='graphs',
                    repeats=repeats, return_inds=True,
                    weighted=weighted_bwd,
                    temperature=0.5, beta=bwd_beta,
                    condition_block_m=block_m,
                    target_cids=target_cids))

            latents = self._batch_latents(mol_batch)
            latents = latents.to(self.device)
        else:
            assert False, f"sampling method {self.args.sampling} not implemented"
        mol_batch = mol_batch.to(self.device)
        # a stored row keeps its own space group and Z': its energy terms were scored on them, so neither is
        # resampled (condition_samples draws both at random when not handed them)
        mol_batch, log_T_tensor, condition, condition_id = self.energy_function.condition_samples(
            mol_batch, repeats=repeats, sg_inds=mol_batch.sg_ind.reshape(-1).long(),
            z_primes=mol_batch.z_prime.reshape(-1).long())
        temperature = 10 ** log_T_tensor
        if self._bwd_draw_is_reward_free():
            log_reward = None   # an MLE-only stage never reads log R (get_gfn_backward_loss log_r None)
        else:
            log_reward = self.energy_function.prebuilt_sample_to_reward(
                mol_batch, temperature)  # relies on the energy terms being attached to the graphs!

        return condition, condition_id, inds, latents, log_reward, mol_batch, traj

    def _bwd_draw_is_reward_free(self) -> bool:
        """Whether this step's backward draw goes unscored: the 'dataset' draw (the MLE stage's) under coefficients
        whose every log R term is 0 (gflownet_losses.bwd_loss_reads_reward) and with no pooled stash armed."""
        return (self.bwd_sampling_mode == 'dataset'
                and not bwd_loss_reads_reward(self.args.bwd_loss_coeffs)
                and not getattr(self.gfn_model, '_stash_live_branches', False))

    @torch.no_grad()
    def current_log_z(self):
        """
        Live log Z_learned as a plain float, without a rollout -- the
        prioritised draw needs it BEFORE any trajectory is scored, to turn the
        buffer's stored ema_logw into a signed residual (delta = log_Z - log_w).

        Unconditional route: flow_model is a LearnableScalar, so calling it with
        no arguments returns the scalar. Anything else (a conditional FlowModel
        needing an embedding) returns None, and the caller degrades to a uniform
        draw rather than guessing a level.
        """
        try:
            v = self.gfn_model.flow_model()
        except Exception:
            return None
        if v is None:
            return None
        v = torch.as_tensor(v).detach().flatten()
        if v.numel() != 1 or not torch.isfinite(v).all():
            return None
        return float(v[0])

    # ---- the crystal store route (crystal_store.py; docs/wiki/row-store.md) ----------------------------------------

    #: what a condition's template keeps of a prior row: the molecule and the fields the kick and the scorer read
    STORE_TEMPLATE_KEYS = ('z', 'pos', 'radius', 'mol_volume', 'sg_ind', 'z_prime', 'num_atoms', 'mass', 'x',
                           'max_z_prime', 'ptr', 'batch', 'mol_id', 'identifier')
    #: Angstrom: the largest displacement of a stored row's atoms from its condition's template
    STORE_FRAME_TOL = 0.02
    #: seed-sequence offsets of the store's readout panels and of the held-out eval panel
    STORE_PANEL_SEED, STORE_HELDOUT_SEED = 31, 23
    #: rounds an MLE draw takes to replace a row whose kick kept its anchor point
    MLE_KICK_ROUNDS = 3
    #: rows per origin, and the bars, of the smoke currency check (nats; units of T on mol_energy)
    STORE_CURRENCY_ROWS, STORE_CURRENCY_TOL, STORE_CURRENCY_REL = 64, 1e-2, 1e-5
    #: the uma route's bars are this many times wider: it runs TF32 (MXtalTools crystal_inference_settings), and the same
    #: crystal re-scored in another batch moved by 0.05 kJ/mol at 482 kJ/mol, log R by 0.02 nats (UMA-s 1.1, acridine,
    #: 2026-11-25)
    STORE_CURRENCY_UMA = 10.0

    def store_settings(self):
        """buffers.store merged over config_invariants.ROW_STORE_DEFAULTS when enabled, else None."""
        from config_invariants import row_store_settings
        return row_store_settings(self.args)

    def _store_buffer_kwargs(self):
        """CrystalBuffer keywords of a dataset on the store route: rows keep their stored molecule frame."""
        return {'orient': False} if Modeller.store_settings(self) is not None else {}

    def _store_stamp(self):
        """What the stored rows' x, log R, energy and condition ids depend on, and the store's format version."""
        from utils import _to_plain
        ef = self.energy_function
        ec = dict(_to_plain(self.args.energy_config))
        for k in ('internal_oom_recovery', 'mlip_compile', 'mlip_edge_chunk_size', 'mlip_activation_checkpointing',
                  'mlip_merge_mole'):
            ec.pop(k, None)
        ref = getattr(ef, 'energy_reference', None)
        reg = getattr(self, 'identifier_registry', {}) or {}
        path = str(self.args.prior_path)
        return {
            'store_format': crystal_store.FORMAT_VERSION,
            'noised_prior_identity': noised_prior.identity(self.args, ef),
            'noised_prior_settings': {k: (list(v) if isinstance(v, tuple) else v)
                                      for k, v in noised_prior.settings(self.args).items()},
            'prior_file': os.path.basename(path),
            'prior_bytes': os.path.getsize(path) if os.path.exists(path) else None,
            'prior_record': dict(getattr(self, 'prior_data_record', {}) or {}),
            'crystal_coordinates': getattr(ef, 'crystal_coordinates', 'latent'),
            'data_ndim': int(ef.data_ndim),
            'condition_library_size': int(ef.condition_library_size),
            'registry': sorted((str(k), int(v)) for k, v in reg.items()),
            'temperature': float(self.args.energy_config.temperature),
            'energy_config': ec,
            'energy_clip': None if getattr(ef, 'energy_clip', None) is None else float(ef.energy_clip),
            'energy_reference_mode': getattr(ef, 'energy_reference_mode', None),
            'energy_reference_table': (None if ref is None
                                       else [round(float(v), 6) for v in torch.as_tensor(ref).flatten().tolist()]),
            # the term columns (crystal_store.TERM_COLUMNS), held only when a stage sets `temperatures`; None reads as
            # absent (crystal_store.stamp_diff), so a store without them keeps the stamp it had before the key existed
            'store_terms': True if self._store_terms_on() else None,
        }

    def _store_terms_on(self):
        """Whether this run's store holds the term columns: the built store's own flag, else
        config_invariants.store_terms_on (buffers.store enabled and an active stage setting `temperatures`)."""
        st = getattr(self, 'row_store', None)
        if st is not None:
            return bool(getattr(st, 'with_terms', False))
        from config_invariants import store_terms_on
        from utils import _namespace_to_dict
        return store_terms_on(_namespace_to_dict(self.args))

    #: |log10 T - log10 T_run| at or under which a row counts as drawn at the run's temperature
    RUN_TEMPERATURE_ATOL = 1e-6

    def _stage_temperatures(self):
        """The current stage's `temperatures` (protocol.Stage.temperatures: kT values), or None. Raises when it is set
        and the store holds no term columns, which only a protocol changed after the store was built can cause."""
        temps = getattr(getattr(getattr(self, 'protocol', None), 'stage', None), 'temperatures', None)
        if temps is None:
            return None
        if not getattr(getattr(self, 'row_store', None), 'with_terms', False):
            raise RuntimeError(f"stage {getattr(self.protocol.stage, 'name', '?')!r} sets temperatures but the row store "
                               f"was built without its term columns")
        return tuple(temps)

    @staticmethod
    def _draw_temperatures(temps, n):
        """[n] float32 kT values over the list `temps`, stratified: entry k = (i + r) mod K for a random offset r, then
        a random permutation, so the counts of any two entries differ by at most one. Reads the global torch
        generator, as condition_samples' own temperature draw does."""
        K = len(temps)
        k = (torch.arange(n) + int(torch.randint(K, (1,)))) % K
        return torch.tensor(temps, dtype=torch.float32)[k[torch.randperm(n)]]

    def _at_run_temperature(self, log_T):
        """[n] bool, the rows whose log10 T is the run's (energy_config.temperature) within RUN_TEMPERATURE_ATOL."""
        lt = torch.as_tensor(log_T).detach().reshape(-1).double()
        return (lt - math.log10(float(self.args.energy_config.temperature))).abs() <= self.RUN_TEMPERATURE_ATOL

    def _check_store_terms(self, live_log_r, energy, terms, log_T, where):
        """The terms a write site stores must rebuild its live log R (MolecularCrystal.log_r_from_terms at log_T, the
        temperature the rows were scored at). Raises RuntimeError, with counts, when a row with a finite log R and
        energy has a non-finite term, or when the rebuild of such a row is non-finite or further than
        STORE_CURRENCY_TOL nats (x STORE_CURRENCY_UMA on uma) from its live log R. Never retries. Returns the largest
        gap (nats)."""
        live = torch.as_tensor(live_log_r).detach().float().flatten().cpu()
        e = torch.as_tensor(energy).detach().float().flatten().cpu()
        t = torch.as_tensor(terms).detach().float().cpu()
        lt = torch.as_tensor(log_T).detach().float().flatten().cpu()
        if lt.numel() == 1:
            lt = lt.expand(live.numel())
        ok = torch.isfinite(live) & torch.isfinite(e)
        bad = ok & ~torch.isfinite(t).all(1)
        if bool(bad.any()):
            raise RuntimeError(f"store terms ({where}): {int(bad.sum())} of {int(ok.sum())} rows with a finite log R and "
                               f"energy have a non-finite term {crystal_store.TERM_COLUMNS}")
        if not bool(ok.any()):
            return 0.0
        rebuilt = self.energy_function.log_r_from_terms(e[ok], t[ok], lt[ok]).float().cpu()
        gap = (rebuilt - live[ok]).abs()
        wide = self.STORE_CURRENCY_UMA if getattr(self.args, 'energy_function', None) == 'uma' else 1.0
        tol = self.STORE_CURRENCY_TOL * wide
        off = ~torch.isfinite(rebuilt) | (gap > tol)
        if bool(off.any()):
            w = int(torch.nan_to_num(gap, nan=math.inf).argmax())
            raise RuntimeError(f"store terms ({where}): the rebuilt log R of {int(off.sum())} of {int(ok.sum())} rows is "
                               f"non-finite or more than {tol:g} nats from the live one (worst: live "
                               f"{float(live[ok][w]):.6g}, rebuilt {float(rebuilt[w]):.6g}, at log10 T "
                               f"{float(lt[ok][w]):.4f})")
        return float(gap.max())

    def _store_template_batch(self, batch):
        """`batch` cut down to STORE_TEMPLATE_KEYS, never oriented."""
        for key in [k for k in batch.keys() if k not in self.STORE_TEMPLATE_KEYS]:
            del batch[key]
        return batch

    def _store_frame_check(self, prior, rows, tmpl, chunk: int = 1 << 20):
        """Raises unless each of `rows` has its template row's atoms (tmpl[i], same z) within STORE_FRAME_TOL Angstrom.
        Returns the largest displacement."""
        ptr, dev = prior.ptr.cpu(), prior.pos.device
        worst = 0.0
        for lo in range(0, rows.numel(), chunk):
            r, t = rows[lo:lo + chunk], tmpl[lo:lo + chunk]
            count = ptr[r + 1] - ptr[r]
            if bool((count != ptr[t + 1] - ptr[t]).any()):
                raise ValueError("buffers.store: a stored row has another atom count than its condition's template")
            group = torch.arange(r.numel()).repeat_interleave(count)
            off = torch.arange(int(count.sum())) - (count.cumsum(0) - count)[group]
            a, b = (ptr[r][group] + off).to(dev), (ptr[t][group] + off).to(dev)
            if not torch.equal(prior.z.reshape(-1)[a], prior.z.reshape(-1)[b]):
                raise ValueError("buffers.store: a stored row has other atoms than its condition's template")
            gap = float((prior.pos[a] - prior.pos[b]).norm(dim=1).max())
            worst = max(worst, gap)
            if gap > self.STORE_FRAME_TOL:
                raise ValueError(f"buffers.store: a stored row's atoms lie {gap:.2e} A from its condition's template "
                                 f"(bar {self.STORE_FRAME_TOL:g} A): the rows of a condition must share a frame")
        return worst

    def _store_take_rows(self, prior, manifest, seed_e, log_r, kinds, splits, groups, fd_ok, masks, floor):
        """The store route of _load_noised_prior, returning (-T log R of the kept rows, panel). Keeps every scored
        training row inside the load windows, with the parent anchor of each kept child (an anchor outside the window
        is stored undrawn, so it holds the link and is never kicked). A child whose parent has no chart point is
        dropped and counted. Holds the file batch and the row tables in self._store_load until init_row_store; the
        frozen readout panels (prior_dataset, prior_heldout_batch, prior_anchor_batch) are cut here by the eval lists'
        one selection rule (eval_panels.panel_rows: equal space-group shares, drawn uniformly), each at most
        4 * eval_num_samples rows, deterministic in the file and seed.
        Under cfg:noised_prior.train_molecules only the rows of the chosen molecules are stored and cut into panels
        (_train_molecule_rows, noised_prior.cut_masks; the file's rows keep their indices, which noised_parent reads),
        while the seed row mask a sidecar saves and the returned energies, which arm the reward clip and its outlier
        bar, are those of every molecule, so every subset shares the whole file's clip."""
        ef, T, s = self.energy_function, float(self.args.energy_config.temperature), self._noised_prior_settings
        if fd_ok is None:
            raise ValueError("buffers.store needs energy_config.crystal_coordinates 'fd'")
        rng = self._physical_log_range(s, manifest)
        kits = physical_kick.group_kits(ef.fd_layout)
        n = int(prior.num_graphs)
        state = torch.as_tensor(prior.fd_state).float().cpu()
        parents = noised_prior.tag(prior, 'noised_parent')
        is_anchor = kinds == noised_prior.KIND_ANCHOR
        finite = torch.isfinite(log_r)
        keep = self._store_seed_keep(masks['buffer'] & finite)
        kids = torch.nonzero(keep & ~is_anchor).flatten()
        par = parents[kids]
        if bool((par < 0).any()) or bool((par >= n).any()) or not bool(is_anchor[par].all()):
            raise ValueError("buffers.store: a kept child's noised_parent is not an anchor of this file")
        if bool((groups[par] != groups[kids]).any()) or bool((splits[par] != noised_prior.SPLIT_TRAIN).any()):
            raise ValueError("buffers.store: a kept child's parent anchor is in another condition or split")
        usable = fd_ok[par] & torch.isfinite(state[par]).all(1) & finite[par]
        keep[kids[~usable]] = False
        clip_rows = keep                       # every molecule's scored rows: the reward clip's
        subset = self._train_molecule_rows(prior)
        if subset is not None:
            masks = noised_prior.cut_masks(masks, subset)
            keep = keep & subset
            ours = subset[kids]
            kids, par, usable = kids[ours], par[ours], usable[ours]
        n_lost = int((~usable).sum())
        kids, par = kids[usable], par[usable]
        if not kids.numel():
            raise ValueError("buffers.store: no child survives the load-time selection")
        stored = keep.clone()
        stored[par] = True
        outside = stored & ~keep
        rows = torch.nonzero(stored).flatten()
        kind_rows = kinds[rows]
        slot_of = torch.cumsum(stored.long(), 0) - 1
        child = kind_rows == noised_prior.KIND_CHILD
        parent = torch.where(child, slot_of[torch.where(child, parents[rows], torch.zeros_like(rows))],
                             torch.full_like(rows, -1))

        n_groups = int(groups.max()) + 1
        anchors = rows[~child]
        first = torch.full((n_groups,), n, dtype=torch.long)
        first.scatter_reduce_(0, groups[anchors], anchors, reduce='amin', include_self=True)
        t_groups = torch.nonzero(first < n).flatten()
        gap = self._store_frame_check(prior, rows, first[groups[rows]])
        templates = self._store_template_batch(prior.subsample_new_batch(first[t_groups].to(prior.ptr.device)))
        floor_of = torch.full((n_groups,), float('inf'), dtype=torch.float64).scatter(0, groups, floor.double())

        cap = 4 * int(self.args.eval_num_samples)
        row_sg = torch.as_tensor(prior.sg_ind).reshape(-1).long().cpu()
        row_mol = self._row_molecules(prior)

        def panel(mask):   # the eval lists' one selection rule (eval_panels.panel_rows), over the masked rows
            at = torch.nonzero(mask).flatten()
            if at.numel():
                pick, _ = eval_panels.panel_rows(seed_e[at], row_sg[at], cap,
                                                 int(self.args.seed) + self.STORE_PANEL_SEED, molecule=row_mol[at])
                at = at[pick]
            return prior.subsample_new_batch(at.to(prior.ptr.device)) if at.numel() else None
        train_panel = panel(keep & ~is_anchor)
        self.prior_heldout_batch = panel(masks['heldout_children'] & finite)
        self.prior_anchor_batch = panel(masks['anchors'] & finite)
        self.prior_is_prenoised = True
        self._prior_buffer_rows = None
        self._store_load = dict(batch=prior, rows=rows, groups=groups[rows], kinds=kind_rows, parent=parent,
                                undrawn=outside[rows], seed_e=seed_e[rows], t_groups=t_groups, templates=templates,
                                floor=floor_of[t_groups])
        self._physical = dict(kits=kits, lo=float(rng[0]), hi=float(rng[1]), no_parent=n_lost, rows=0, full_route=0,
                              redrawn=0, kept=0, mle_kept_dropped=0)
        window = 'no energy window' if s['window_kT'] is None else f"{s['window_kT']} kT (T {T:g}) of the condition floor"
        print(f"crystal store load: {n} file rows; {rows.numel()} scored training rows stored over {t_groups.numel()} "
              f"conditions: {int((~child).sum())} anchors ({int(outside.sum())} outside the windows, stored undrawn "
              f"and never kicked) and {int(child.sum())} children; every other stored row lies inside {window} and "
              f"packing {s['packing_window']}; {n_lost} children dropped, their parent anchor having no chart point; rows lie "
              f"within {gap:.2e} A of their condition's template. MLE trains on fresh kicks of the in-window anchors, "
              f"10^U({rng[0]:g}, {rng[1]:g}) A, and those kicks are not window-filtered. Panels: "
              f"{int(train_panel.num_graphs)} train children, "
              f"{0 if self.prior_heldout_batch is None else int(self.prior_heldout_batch.num_graphs)} held-out "
              f"children, {0 if self.prior_anchor_batch is None else int(self.prior_anchor_batch.num_graphs)} anchors",
              flush=True)
        if subset is not None:
            print(f"crystal store load: noised_prior.train_molecules {s['train_molecules']}: {int(subset.sum())} of "
                  f"{n} file rows are the chosen molecules' and only those are stored; the energy clip is armed over the "
                  f"{int(clip_rows.sum())} scored training rows of every molecule", flush=True)
        return (-log_r[clip_rows] * T).float().to(self.device), train_panel.to(self.device)

    #: a store file's load check (_load_store_file): kJ/mol (energy units) on a re-scored row's mol_energy against its
    #: stored E, plus this share of |E|; the uma route takes noised_prior.UMA_TOL_SCALE times both. Its log R bar is
    #: STORE_CURRENCY_TOL plus that energy bar / T, so a row inside the energy bar passes the log R bar (log R moves at
    #: most 1 / T per unit of energy). 0.1 kJ/mol: re-scores of the exp-6 store (store_train_framefix, 2026-12-11)
    #: reach 0.027 kJ/mol in float32 on rows of the right frame and energy
    STORE_FILE_E_TOL, STORE_FILE_E_REL = 1e-1, 1e-5
    #: the lowest-energy rows the load check re-scores beside its random draw (the reward clip is pinned on the lowest)
    STORE_FILE_CHECK_LOWEST = 8

    def _store_file_templates(self, data):
        """The condition templates of a store file (store_file.py) this run reads: the conditions in its space groups
        and Z' and, under cfg:noised_prior.train_molecules, of the chosen molecules. Held in self._store_file_keys (key
        indices into the file) and self._store_file_tmpl for _load_store_file; check_exp6_smiles reads the batch
        before any row is scored."""
        groups = {int(g) for g in self.args.space_groups}
        zps = {int(z) for z in self.args.z_primes}
        chosen = getattr(self, '_train_molecule_set', None)
        keep = [i for i, k in enumerate(data['keys']) if int(k[1]) in groups and int(k[2]) in zps
                and (chosen is None or str(k[0]) in chosen)]
        if not keep:
            raise ValueError(f"store file {self.args.prior_path}: no condition in this run's space groups "
                             f"{sorted(groups)} and Z' {sorted(zps)}" + ('' if chosen is None else
                                                                         ' among the train_molecules molecules'))
        self._store_file_keys = torch.tensor(keep, dtype=torch.long)
        self._store_file_tmpl = store_file.condition_templates(data, self._store_file_keys)
        return self._store_file_tmpl

    def _load_store_file(self, data):
        """The store route's load of a store file (store_file.py; data_processing/net_to_store.py), returning (-T log R
        of the seeded rows, the frozen anchor panel), as _store_take_rows does for a pre-noised prior but with no
        per-row crystal build and no per-row energy call:
        1. the rows of this run's conditions (_store_file_templates) with finite columns are read straight from the
           file's arrays; each row's chart point is packed into the run's FD slot layout (store_file.pack), its
           energy is the stored E (the search's, screened by energy_config.implausible_energy_below as
           generator_energy screens), and its density, PV, penalty and log reference terms follow from its stored
           packing, log reference and molecule (store_file.row_terms), so log R is MolecularCrystal.log_r_from_terms;
        2. the load windows are noised_prior's: packing inside cfg:noised_prior.packing_window and seed energy within
           window_kT x T of the condition floor (noised_prior.condition_floor over its in-packing rows); every kept
           row is an anchor (no children: MLE kicks them live, the TB stage's children come from growth kicks);
        3. cfg:noised_prior.check_rows kept rows (seeded draw) plus the STORE_FILE_CHECK_LOWEST lowest, and the anchor
           panel, are built and scored through the run's own energy (analyze_crystal_batch on the condition template):
           a mol_energy further than STORE_FILE_E_TOL + STORE_FILE_E_REL |E| from the stored E, or a log R further than
           STORE_CURRENCY_TOL nats plus that energy bar / T from the stored-terms rebuild, raises (a file scored under another energy, chart or
           frame);
        4. the panel (at most 4 x eval_num_samples in-window anchors cut by eval_panels.panel_rows, equal
           space-group shares drawn uniformly, deterministic in the file and seed) is the
           prior_dataset batch, read as eval_bwd/mle; there are no held-out or anchor panels (held-out molecules are
           test_molecules_path's).
        Refuses a run without buffers.store, off the FD chart, or with an energy reference (log_r_from_terms does not
        hold it). The row tables wait in self._store_load for init_row_store."""
        ef, T = self.energy_function, float(self.args.energy_config.temperature)
        path = self.args.prior_path
        s = noised_prior.settings(self.args)
        self._noised_prior_settings, self._noised_prior_manifest = s, {}
        if self.store_settings() is None:
            raise ValueError(f"prior_path {path} is a store file: it seeds the row store, and buffers.store is off")
        if getattr(ef, 'crystal_coordinates', 'latent') != 'fd':
            raise ValueError(f"store file {path}: needs energy_config.crystal_coordinates 'fd'")
        if getattr(ef, 'energy_reference_mode', None) is not None:
            raise ValueError(f"store file {path}: energy_config.energy_reference is not supported on this route")
        rec = (data.get('record') or {}).get('shards') or [data.get('record') or {}]
        targets = {str((r or {}).get('energy', {}).get('target')) for r in rec if (r or {}).get('energy')}
        if targets and targets != {str(self.args.energy_function)}:
            raise ValueError(f"store file {path}: its energies are {sorted(targets)}, this run's energy_function is "
                             f"{self.args.energy_function!r}")
        t0 = time()
        keys = self._store_file_keys
        r = self._store_file_read(data, keys)
        rows, groups, sg, E, terms = r['rows'], r['groups'], r['sg'], r['E'], r['terms']
        seed_e, log_r, in_pack, finite = r['seed_e'], r['log_r'], r['in_pack'], r['finite']
        # the held-out crystals of training molecules: eval_panels.HELDOUT_FRAC of each condition's in-window rows,
        # never its lowest, out of training and scored as eval_bwd_heldout (build_noised_prior.heldout_mask's rule)
        held_m = torch.zeros_like(r['in_load'])
        cand = torch.nonzero(r['in_load']).flatten()
        held_m[cand] = eval_panels.heldout_rows(groups[cand], seed_e[cand], eval_panels.HELDOUT_FRAC,
                                                int(self.args.seed) + self.STORE_HELDOUT_SEED)
        keep = self._store_seed_keep(r['in_load'] & ~held_m)
        kept = torch.nonzero(keep).flatten()
        held = torch.nonzero(held_m & ~keep).flatten()
        if not kept.numel():
            raise ValueError(f"store file {path}: no row survives the load windows")
        x = store_file.pack(ef.fd_layout, torch.as_tensor(data['s'])[rows[kept]], sg[kept])
        t_read = time() - t0

        # 3. the check and the panels, scored through the run's own energy
        cap = 4 * int(self.args.eval_num_samples)
        g = torch.Generator().manual_seed(int(self.args.seed) + self.STORE_PANEL_SEED)
        mol = torch.as_tensor(data['mol_of_key']).long()[keys][groups]
        panel, _ = eval_panels.panel_rows(seed_e[kept], sg[kept], cap, int(self.args.seed) + self.STORE_PANEL_SEED,
                                          molecule=mol[kept])   # the eval lists' one rule
        held_panel, _ = eval_panels.panel_rows(seed_e[held], sg[held], cap,
                                               int(self.args.seed) + self.STORE_PANEL_SEED, molecule=mol[held])
        n_chk = min(int(s['check_rows']), kept.numel())
        chk = torch.randperm(kept.numel(), generator=g)[:n_chk]
        lowest = torch.topk(-seed_e[kept], min(self.STORE_FILE_CHECK_LOWEST, kept.numel())).indices
        at = torch.unique(torch.cat([kept[torch.cat([panel, chk, lowest])], held[held_panel]]))
        scored = self._store_file_score(data, self._store_file_tmpl, r, at, path,
                                        f"{n_chk} random, {lowest.numel()} lowest, the training and held-out panels")
        pick = lambda at_rows: scored.subsample_new_batch(torch.searchsorted(at, at_rows).to(scored.ptr.device))
        train_panel = pick(kept[panel])
        heldout_panel = pick(held[held_panel]) if held_panel.numel() else None

        t_groups = torch.unique(groups[kept])
        floor_of = torch.full((keys.numel(),), float('inf'), dtype=torch.float64).scatter_reduce(
            0, groups, torch.where(in_pack & finite, seed_e, torch.full_like(seed_e, float('inf'))), reduce='amin')
        templates = self._store_template_batch(self._store_file_tmpl.subsample_new_batch(t_groups).clone())
        self.prior_heldout_batch = None if heldout_panel is None else heldout_panel.to(self.device)
        self.prior_anchor_batch = None
        self.prior_is_prenoised = True
        self._prior_buffer_rows = None
        n = kept.numel()
        self._store_load = dict(route='file', rows=kept, x=x, E=E[kept], terms=terms[kept], groups=groups[kept],
                                kinds=torch.full((n,), noised_prior.KIND_ANCHOR, dtype=torch.long),
                                parent=torch.full((n,), -1, dtype=torch.long), undrawn=torch.zeros(n, dtype=torch.bool),
                                seed_e=seed_e[kept], t_groups=t_groups, templates=templates, floor=floor_of[t_groups])
        self._physical = dict(kits=physical_kick.group_kits(ef.fd_layout), no_parent=0, rows=0, full_route=0,
                              redrawn=0, kept=0, mle_kept_dropped=0)
        rng = self._physical_log_range(s, {})
        self._physical.update(lo=float(rng[0]), hi=float(rng[1]))
        window = 'no energy window' if s['window_kT'] is None else f"{s['window_kT']} kT (T {T:g}) of the condition floor"
        print(f"store file load: {len(data['keys'])} file conditions, {keys.numel()} in this run; {rows.numel()} rows "
              f"read, {n} stored as anchors over {t_groups.numel()} conditions inside {window} and packing "
              f"{s['packing_window']}; read in {t_read:.1f} s, checked in {time() - t0 - t_read:.1f} s. MLE trains on "
              f"fresh kicks of the anchors, 10^U({rng[0]:g}, {rng[1]:g}) A. {held.numel()} in-window rows held out of "
              f"training ({eval_panels.HELDOUT_FRAC:g} of each condition's, never its lowest). Panels: "
              f"{int(train_panel.num_graphs)} training anchors, "
              f"{0 if heldout_panel is None else int(heldout_panel.num_graphs)} held-out", flush=True)
        return (-log_r[kept] * T).float().to(self.device), train_panel.to(self.device)

    #: cfg:test_crystals_path's backward eval lists, by the split table's label of the molecule (net_to_store.py)
    TEST_CRYSTAL_SPLITS = {'heldout_random': 'test_random', 'heldout_scaffold': 'test_scaffold'}

    def _load_test_crystals(self):
        """cfg:test_crystals_path, a store file of held-out molecules' rows (net_to_store.py's store_heldout.pt): the
        stored crystals the held-out-molecule backward eval sets are cut from, by the training list's rule, so the
        between-molecule gap is matched. Read as the training store file is (_store_file_read: the run's space groups,
        Z' and load windows), restricted to the cfg:test_molecules_path molecules (the leak-filtered held-out list),
        split by each molecule's split label into test_random and test_scaffold (TEST_CRYSTAL_SPLITS), each cut by
        eval_panels.panel_rows (molecules with rows in every space group, equal space-group shares, uniform, at most
        4 * eval_num_samples rows) and built and checked through the run's own energy (_store_file_score). Sets
        self.test_crystal_batches {name: batch}; {} when the key is null. Refuses a run without test_molecules_path or
        without a store file at prior_path."""
        self.test_crystal_batches = {}
        path = getattr(self.args, 'test_crystals_path', None)
        if path is None:
            return
        test = getattr(self, 'test_mol_dataset', None)
        if test is None:
            raise ValueError(f"test_crystals_path {path}: needs test_molecules_path, whose molecules it reads")
        if (getattr(self, '_store_load', None) or {}).get('route') != 'file':
            raise ValueError(f"test_crystals_path {path}: needs a store file at prior_path, whose load windows it reads")
        data = store_file.load(path)
        if data is None:
            raise ValueError(f"test_crystals_path {path}: not a store file (store_file.py)")
        wanted = {str(i) for i in test.batch.identifier}
        groups, zps = {int(g) for g in self.args.space_groups}, {int(z) for z in self.args.z_primes}
        keys = torch.tensor([i for i, k in enumerate(data['keys']) if int(k[1]) in groups and int(k[2]) in zps
                             and str(k[0]) in wanted], dtype=torch.long)
        if not keys.numel():
            raise ValueError(f"test_crystals_path {path}: no condition of a test_molecules_path molecule in this run's "
                             f"space groups {sorted(groups)} and Z' {sorted(zps)}")
        tmpl = store_file.condition_templates(data, keys)
        check_exp6 = getattr(self.energy_function, 'check_exp6_smiles', None)
        if check_exp6 is not None:
            check_exp6([tmpl])
        r = self._store_file_read(data, keys)
        mol = torch.as_tensor(data['mol_of_key']).long()[keys][r['groups']]
        labels = sorted(self.TEST_CRYSTAL_SPLITS)
        code = torch.tensor([labels.index(str(v)) if str(v) in labels else -1 for v in data['split']], dtype=torch.long)
        cap, seed = 4 * int(self.args.eval_num_samples), int(self.args.seed) + self.STORE_PANEL_SEED
        for i, label in enumerate(labels):
            sel = torch.nonzero(r['in_load'] & (code[mol] == i)).flatten()
            pick, info = eval_panels.panel_rows(r['seed_e'][sel], r['sg'][sel], cap, seed, molecule=mol[sel])
            name = self.TEST_CRYSTAL_SPLITS[label]
            if not pick.numel():
                print(f"test_crystals_path: no {label} row passes the load windows and the list rule; no {name} set",
                      flush=True)
                continue
            self.test_crystal_batches[name] = self._store_file_score(data, tmpl, r, sel[pick], path,
                                                                     f"the {name} panel").to(self.device)
            print(f"test_crystals_path: {name} panel of {info['rows']} rows from {info['eligible_molecules']} {label} "
                  f"molecules with rows in every space group ({int(sel.numel())} in-window rows)", flush=True)

    def _store_file_read(self, data, keys):
        """The rows of a store file's conditions `keys` (key indices) with finite columns, read as _load_store_file
        reads them, all over those rows: rows (file row indices), groups (index into keys), sg, E (screened by
        energy_config.implausible_energy_below), terms (store_file.row_terms), seed_e, log_r (at the run's temperature),
        in_pack, finite, and in_load: inside cfg:noised_prior.packing_window and within window_kT x T of the condition
        floor (noised_prior.condition_floor over the in-packing rows)."""
        ef, T, s = self.energy_function, float(self.args.energy_config.temperature), self._noised_prior_settings
        n_keys = len(data['keys'])
        local = torch.full((n_keys,), -1, dtype=torch.long)
        local[keys] = torch.arange(keys.numel())
        cond = torch.as_tensor(data['condition']).long()
        rows = torch.nonzero((local[cond] >= 0) & store_file.finite_rows(data)).flatten()
        groups = local[cond[rows]]
        sg = store_file.key_space_groups(data)[keys][groups]
        E = torch.as_tensor(data['E'])[rows].float()
        if getattr(ef, 'implausible_energy_below', None) is not None:
            from energies.molecular_crystal import screen_implausible_energy
            E, flagged = screen_implausible_energy(E, ef.implausible_energy_below)
            if bool(flagged.any()):
                print(f"store file: {int(flagged.sum())} stored energies under energy_config.implausible_energy_below "
                      f"read at its magnitude", flush=True)
        packing = torch.as_tensor(data['packing'])[rows].float()
        # a row on a chart face takes the open box's log reference, as a live score of the same point does
        log_ref, n_face = store_file.open_box_log_ref(data, rows, sg, store_file.key_radius(data)[keys][groups])
        if n_face:
            print(f"store file: {n_face} rows on a chart face (within FD_OPEN_EPS) read at the open box's log "
                  f"reference, as a live score reads them", flush=True)
        terms = store_file.row_terms(ef, E, packing, log_ref, store_file.key_mol_volume(data)[keys][groups])
        seed_e = store_file.seed_energy(ef, E, terms)
        log_r = ef.log_r_from_terms(E, terms, math.log10(T)).double()
        lo, hi = s['packing_window']
        in_pack = (packing >= lo) & (packing <= hi)
        finite = torch.isfinite(seed_e) & torch.isfinite(log_r)
        floor = noised_prior.condition_floor(seed_e, groups, in_pack & finite)
        in_window = finite if s['window_kT'] is None else finite & (seed_e - floor <= s['window_kT'] * T)
        return dict(rows=rows, groups=groups, sg=sg, E=E, terms=terms, seed_e=seed_e, log_r=log_r, in_pack=in_pack,
                    finite=finite, in_load=in_pack & in_window & finite)

    def _store_file_score(self, data, tmpl, r, at, path, what):
        """Crystals of the read rows (_store_file_read's `r`) at the sorted positions `at`, built on the condition
        templates `tmpl` and scored through the run's own energy (analyze_crystal_batch), in `at`'s order, as one batch.
        The load check: a row whose mol_energy is further than STORE_FILE_E_TOL + STORE_FILE_E_REL |E| from its stored
        E, or whose log R is further than STORE_CURRENCY_TOL nats plus that energy bar / T from its stored-terms log R
        (both wider on the uma route), raises: the file was scored under another energy, chart or molecule frame."""
        ef, T = self.energy_function, float(self.args.energy_config.temperature)
        scored, live_e, live_lr = [], [], []
        for i in range(0, at.numel(), 1024):
            a = at[i:i + 1024]
            x = store_file.pack(ef.fd_layout, torch.as_tensor(data['s'])[r['rows'][a]], r['sg'][a])
            mol = tmpl.subsample_new_batch(r['groups'][a]).to(self.device)
            en, b = ef.analyze_crystal_batch(x.to(self.device), mol,
                                             T * torch.ones(a.numel(), device=self.device), return_batch=True)
            scored.append(b)
            live_e.append(torch.as_tensor(b.mol_energy).double().flatten().cpu())
            live_lr.append((-en.detach() / T).double().flatten().cpu())
        live_e, live_lr = torch.cat(live_e), torch.cat(live_lr)
        uma = getattr(self.args, 'energy_function', None) == 'uma'
        scale = noised_prior.UMA_TOL_SCALE if uma else 1.0
        e_ref, lr_ref = r['E'][at].double(), r['log_r'][at]
        e_gap = (live_e - e_ref).abs()
        e_bar = scale * (self.STORE_FILE_E_TOL + self.STORE_FILE_E_REL * e_ref.abs())
        lr_gap = (live_lr - lr_ref).abs()
        lr_bar = self.STORE_CURRENCY_TOL * (self.STORE_CURRENCY_UMA if uma else 1.0) + e_bar / T
        off = ~(e_gap <= e_bar) | ~(lr_gap <= lr_bar)
        print(f"store file check {path}: {at.numel()} rows re-scored ({what}); worst |mol_energy - stored E| "
              f"{float(e_gap.max()):.3g} (bar {self.STORE_FILE_E_TOL:g} + {self.STORE_FILE_E_REL:g} |E|), worst |log R - "
              f"stored-terms log R| {float(lr_gap.max()):.3g} nats (bar {self.STORE_CURRENCY_TOL:g} + energy bar / T)",
              flush=True)
        if bool(off.any()):
            w = int(torch.nan_to_num(e_gap / e_bar + lr_gap / lr_bar, nan=math.inf).argmax())
            raise ValueError(f"store file {path}: {int(off.sum())} of {at.numel()} re-scored rows miss their stored "
                             f"values (worst: stored E {float(e_ref[w]):.6g}, live {float(live_e[w]):.6g}; stored-terms "
                             f"log R {float(lr_ref[w]):.6g}, live {float(live_lr[w]):.6g}): the file was scored under "
                             f"another energy, chart or molecule frame")
        return merge_batches(scored) if len(scored) > 1 else scored[0]

    def _store_file_self_children(self, load, log_r, energy, x, cid, terms, room):
        """A store file's seed rows with each anchor also written as a child of itself (build_noised_prior.py
        --self_children's rule: the TB stage draws its backward rows from children only, and a search's recorded state
        is a scored row already), every column copied, no energy call. When anchors and their copies exceed `room`
        (the row limit less the headroom), a seeded uniform draw of anchors gets a copy, as CrystalStore.seed would
        thin the children; the load tables in `load` are extended to match (kinds, parent, undrawn, rows). Returns
        (log_r, energy, x, cid, terms) over anchors then children."""
        n = int(x.shape[0])
        k = min(n, int(room) - n)
        if k < 1:
            raise ValueError(f"buffers.store: {n} store-file anchors leave no room for a child under the row limit "
                             f"(room {int(room)}): raise ram_gb")
        pick = torch.arange(n) if k == n else torch.randperm(
            n, generator=torch.Generator().manual_seed(int(self.args.seed) + self.STORE_PANEL_SEED))[:k].sort().values
        load['kinds'] = torch.cat([load['kinds'], torch.full((k,), noised_prior.KIND_CHILD, dtype=torch.long)])
        load['parent'] = torch.cat([load['parent'], pick])      # an anchor's slot is its position: anchors seed first
        load['undrawn'] = torch.cat([load['undrawn'], torch.zeros(k, dtype=torch.bool)])
        load['rows'] = torch.cat([load['rows'], load['rows'][pick]])
        print(f"store file: {k} of {n} anchors written also as a child of themselves (the TB stage's stored rows until "
              f"growth kicks add more)", flush=True)
        cat = lambda v: None if v is None else torch.cat([v, v[pick]])
        return cat(log_r), cat(energy), cat(x), cat(cid), cat(terms)

    def _store_after_identifiers(self):
        """The store load once mol_id exists: each stored row's condition id, and one template per training condition.
        A training condition (a mol_dataset molecule in any of the run's space groups and Z') with no stored row takes
        the molecule's mol_dataset row as its template."""
        load, ef = self._store_load, self.energy_function
        t = load['templates']
        file_cids = ef.condition_ids_of(t).cpu()
        cid_of_group = torch.full((int(load['t_groups'].max()) + 1,), -1, dtype=torch.long)
        cid_of_group[load['t_groups']] = file_cids
        load['cid'] = cid_of_group[load['groups']]
        load['floor_cids'] = file_cids
        for key in ('identifier', 'smiles'):
            if key in t._store:
                del t[key]
        n_combo = int(ef.n_sg) * int(ef.n_zp)
        mb = self.mol_dataset.batch
        mol_ids = torch.as_tensor(mb.mol_id).long().flatten().cpu()
        wanted = (torch.unique(mol_ids)[:, None] * n_combo + torch.arange(n_combo)[None, :]).flatten()
        missing = wanted[~torch.isin(wanted, file_cids)]
        if missing.numel():
            first = torch.zeros(int(mol_ids.max()) + 1, dtype=torch.long)
            first[mol_ids.flip(0)] = torch.arange(mol_ids.numel() - 1, -1, -1)
            sg_lut, zp_lut = ef.sg_to_local.cpu(), ef.zp_to_local.cpu()
            sg_of = torch.zeros(int(ef.n_sg), dtype=torch.long)
            sg_of[sg_lut[sg_lut >= 0]] = torch.nonzero(sg_lut >= 0).flatten()
            zp_of = torch.zeros(int(ef.n_zp), dtype=torch.long)
            zp_of[zp_lut[zp_lut >= 0]] = torch.nonzero(zp_lut >= 0).flatten()
            local = missing % n_combo
            extra = self._store_template_batch(
                mb.subsample_new_batch(first[missing // n_combo].to(mb.ptr.device)).clone())
            for key in ('identifier', 'smiles'):
                if key in extra._store:
                    del extra[key]
            dev = extra.ptr.device
            extra.add_graph_attr(sg_of[local // int(ef.n_zp)].to(dev), 'sg_ind')
            extra.add_graph_attr(zp_of[local % int(ef.n_zp)].to(dev), 'z_prime')
            differ = set(t.keys()) ^ set(extra.keys())
            if differ:
                raise ValueError(f"buffers.store: a fallback template and a prior template differ in keys {sorted(differ)}")
            t = merge_batches([t, extra.to(t.ptr.device)])
            load['templates'] = t
        load['template_cids'] = torch.cat([file_cids, missing])
        print(f"crystal store templates: {load['template_cids'].numel()} conditions, {missing.numel()} of them with no "
              f"stored row (template from molecules_path)", flush=True)

    def _store_headroom(self):
        """H of crystal_store I11: the largest single add. Twice a rollout (B x fwd repeats, the rollout and its kicks),
        an eval rollout, or a stage-entry bootstrap_z:offset draw. B is max_batch_size under grow_batch_size, since the
        sizer may raise the batch up to it after the store is built."""
        from config_invariants import active_stages, _coeff
        from utils import _namespace_to_dict
        cfg = _namespace_to_dict(self.args)
        stages = [st for st in active_stages(cfg) if isinstance(st, dict)]
        reps = max([max(1, int(round(_coeff(cfg, st, 'fwd', 'repeats') or 1))) for st in stages] or [1])
        evals = int(self.args.eval_num_samples)
        B = int(self.args.max_batch_size) if getattr(self.args, 'grow_batch_size', False) else int(self.batch_size)
        sizes = [2 * B * reps, evals]
        for st in stages:
            for action in st.get('on_enter') or ():
                parts = str(action).split(':')
                if parts[0] == 'bootstrap_z' and len(parts) >= 2 and parts[1] == 'offset':
                    sizes.append(int(parts[2]) if len(parts) > 2 else evals)
        return max(sizes)

    def init_row_store(self):
        """Build the store when buffers.store is enabled, from the rows _load_noised_prior held, after the clip and
        energy reference are armed so stored log R is in the run's currency. Refuses the configurations
        config_invariants.row_store_is_well_formed reports as ERROR, and a row limit below anchors + 2 headroom.
        Warms condition_log_z's floors from every row given and every row a restored sidecar holds, then releases the
        file batch. With the store off, a parked sidecar entry of this run raises, because the run's next sidecar would
        drop its grown rows; another run's entry is cleared with a printed line."""
        s = self.store_settings()
        if s is None:
            state = getattr(self, '_row_store_state', None)
            if state is not None:
                src_run, src_step = getattr(self, '_row_store_source', (None, None))
                if src_run is not None and src_run == getattr(self, 'run_name', None):
                    raise ValueError(own_store_refusal(src_run, src_step, 'buffers.store is off in this launch'))
                print(f"row store in the buffer sidecar of run {src_run!r} ignored: buffers.store is off in this launch",
                      flush=True)
                self._row_store_state = None
            return
        from config_invariants import row_store_problems, store_row_limit, store_terms_on, ERROR
        from utils import _namespace_to_dict
        bad = [m for sev, m in row_store_problems(_namespace_to_dict(self.args)) if sev == ERROR]
        if bad:
            raise ValueError('buffers.store: ' + '; '.join(bad))
        load = getattr(self, '_store_load', None)
        if load is None:
            raise ValueError("buffers.store seeds from a pre-noised prior (noised_prior.py): prior_path is not one")
        slurm_mb = os.environ.get('SLURM_MEM_PER_NODE')
        if slurm_mb and float(slurm_mb) / 1024 < float(s['ram_gb']):
            raise ValueError(f"buffers.store.ram_gb {s['ram_gb']} exceeds the job's SLURM_MEM_PER_NODE {slurm_mb} MB")
        ef = self.energy_function
        H = self._store_headroom()
        terms_on = store_terms_on(_namespace_to_dict(self.args))
        max_rows = store_row_limit(float(s['ram_gb']), int(ef.data_ndim), float(s['ram_frac']), with_terms=terms_on)
        n_anchors = int((load['kinds'] == noised_prior.KIND_ANCHOR).sum())
        if n_anchors + 2 * H > max_rows:
            raise ValueError(f"buffers.store: {n_anchors} anchors + 2 x headroom {H} exceed the row limit {max_rows} "
                             f"(ram_gb {s['ram_gb']}, ram_frac {s['ram_frac']}): raise ram_gb")
        rows, cid = load['rows'], load['cid']
        if load.get('route') == 'file':   # a store file (_load_store_file): log R from the stored terms, clip armed
            energy, terms = load['E'], load['terms']
            log_r = ef.log_r_from_terms(energy, terms, math.log10(float(self.args.energy_config.temperature)))
            terms = terms if terms_on else None
            x = load['x']
            log_r, energy, x, cid, terms = self._store_file_self_children(load, log_r, energy, x, cid, terms,
                                                                           max_rows - H)
        else:
            got = self._stored_reward_terms(load['batch'], with_mol_energy=True, rows=rows, cids=cid,
                                            prior_path=getattr(self.args, 'prior_path', None),
                                            with_store_terms=terms_on)
            _, log_r, energy = got[:3]
            terms = got[3] if terms_on else None
            if terms_on:   # the seed rows were scored at the run's temperature
                self._check_store_terms(log_r, energy, terms, math.log10(float(self.args.energy_config.temperature)),
                                        'seed')
            x = torch.as_tensor(load['batch'].fd_state).float().cpu()[rows]
        n_cond = int(ef.condition_library_size)
        floor = torch.full((n_cond,), float('inf'), dtype=torch.float64)
        floor[load['floor_cids']] = load['floor']
        kind = torch.where(load['kinds'] == noised_prior.KIND_ANCHOR, torch.tensor(crystal_store.ANCHOR),
                           torch.tensor(crystal_store.CHILD))
        store = CrystalStore(int(x.shape[1]), n_cond, max_rows, H, seed=int(self.args.seed), with_terms=terms_on)
        store.seed(x, cid, kind, log_r, energy, load['parent'], load['undrawn'], load['templates'],
                   load['template_cids'], floor, **({'terms': terms} if terms_on else {}))
        store.check()
        self.row_store = store
        self._store_seed_best = store.best_energy.clone()     # per-condition seed minimum, read before any restore
        self._store_draw_tally = None
        self._store_cfg = s
        self._growth_owed = 0
        self._store_growth = dict(kicks=0, unchanged=0, scored=0, in_window=0, out_of_box=0)
        self._eval_pool = crystal_store.RolloutPool(int(self.args.eval_num_samples))
        self._physical['gen'] = torch.Generator().manual_seed(int(self.args.seed) + int(getattr(self, 'step_ind', 0)))
        self._store_warm_tracker(cid, log_r)
        if self.checkpointer.restore_row_store(self.row_store):     # a sidecar can hold rows its checkpoint never saw
            live = store.kind[:store.high_water] != crystal_store.FREE
            self._store_warm_tracker(store.cid[:store.high_water][live].long(), store.log_r[:store.high_water][live])
        print(f"crystal store seeded: {store.n_rows} rows ({store.n_anchors} anchors, {store.stats()['store/children']} "
              f"children, {store.stats()['store/undrawn']} undrawn) of {rows.numel()} given; {store.seed_nonfinite} "
              f"non-finite and {store.seed_orphans} orphaned rows dropped; row limit {max_rows} (ram_gb {s['ram_gb']}, "
              f"ram_frac {s['ram_frac']}), headroom {H}; {store.bytes_per_row():.1f} bytes per row", flush=True)
        self._store_load = None
        gc.collect()

    def _store_warm_tracker(self, cid, log_r):
        """condition_log_z's per-condition floors from -T log R of every row given to the store, in chunks; its
        discovery counters are left as they were."""
        tracker = getattr(self, 'condition_log_z', None)
        if tracker is None:
            raise ValueError("buffers.store warms condition_log_z's floors, and this run builds no condition_log_z")
        saved = {k: getattr(tracker, k) for k in ('_window_improved', '_window_depth', 'minima_improved_total',
                                                  'minima_depth_total')}
        T = float(self.args.energy_config.temperature)
        ok = torch.isfinite(log_r)
        c, e = cid[ok], (-log_r[ok] * T).float()
        for lo in range(0, c.numel(), ANCHOR_FLOOR_CHUNK_ROWS):
            tracker.update_best_energy(c[lo:lo + ANCHOR_FLOOR_CHUNK_ROWS], e[lo:lo + ANCHOR_FLOOR_CHUNK_ROWS],
                                       energy_phys=None)   # buffers.store refuses a prior_flow
        for k, v in saved.items():
            setattr(tracker, k, v)

    def _store_seed_keep(self, keep):
        """[n] bool, the file rows this launch seeds. On a resume of this run's own sidecar: the mask that sidecar was
        seeded from, so a row at a window edge whose recomputed energy moved by rounding on another node stays on the
        side it was. Sets self._store_seed_mask, the packed mask Checkpointer._row_store_entry saves."""
        state = getattr(self, '_row_store_state', None)
        src_run = getattr(self, '_row_store_source', (None, None))[0]
        saved = None if state is None or src_run != getattr(self, 'run_name', None) else state.get('seed_keep')
        if saved is not None:
            if int(saved['rows']) != keep.numel():
                raise ValueError(f"buffer sidecar of this run was seeded from {int(saved['rows'])} file rows; this "
                                 f"prior file has {keep.numel()}")
            was = torch.from_numpy(np.unpackbits(saved['bits'].numpy(), count=keep.numel()).astype(bool))
            print(f"crystal store load: the seed row mask comes from this run's sidecar; {int((was != keep).sum())} of "
                  f"{keep.numel()} rows differ from this launch's recomputed window", flush=True)
            keep = was
        self._store_seed_mask = dict(rows=keep.numel(), bits=torch.from_numpy(np.packbits(keep.numpy())))
        return keep

    def _store_rewind(self, checkpoint_step):
        """A rewind to `checkpoint_step`: log q written after it no longer describes the restored weights, and the
        eval's rollout pool holds rows of the discarded policy."""
        pool = getattr(self, '_eval_pool', None)
        if pool is not None:
            pool.clear()
        return self.row_store.invalidate_q_after(int(checkpoint_step))

    def _kick_anchors(self, rows, rho_out=None, temperature=None):
        """(x [n, d] float32, kept [n] bool) for the anchor slots `rows`: a fresh physical kick of each, from this run's
        own generator (seeded with seed + the launch step), so the global generators are neither read nor advanced.
        kept: the kick ran out of tries and returned the anchor's own point. rho_out [n] float64 (optional): each row's
        step length in Angstrom (physical_kick.kick). temperature [n] (optional, kT in energy units): each row's step is
        Gaussian with variance T / kappa per live coordinate (kappa = _kick_kappa), in place of a log-uniform length."""
        K, st = self._physical, self.row_store
        rows = torch.as_tensor(rows).long().flatten().cpu()
        cid = st.cid[rows].long()
        sigma = None
        if temperature is not None:
            sigma = torch.sqrt(torch.as_tensor(temperature, dtype=torch.float64).reshape(-1).cpu()
                               / self._kick_kappa(rows))
        x, counts = physical_kick.kick(K['kits'], st.x[rows], st.cond_sg[cid].long(), st.cond_radius[cid],
                                       st.cond_rg[cid], K['lo'], K['hi'],
                                       1 + int(self._noised_prior_settings['live_redraws']), generator=K['gen'],
                                       **({} if rho_out is None else {'rho_out': rho_out}),
                                       **({} if sigma is None else {'sigma': sigma}))
        for name, v in counts.items():
            K[name] += v
        self._physical_warn_full_route(K)
        return x, (x == st.x[rows]).all(1)

    def _kick_fresh(self, rows, with_rho=False, temperature=None):
        """(rows, x) of an MLE draw, which never holds an anchor point: a row whose kick kept its anchor is replaced by
        a kick of another uniformly drawn anchor, at most MLE_KICK_ROUNDS times, then dropped and counted. An empty
        draw raises. with_rho: (rows, x, rho), rho [n] float64 each kept row's step length (Angstrom).
        temperature [n] (optional): each slot's kick temperature (_kick_anchors), kept by the slot through its redraws;
        the result then ends with the kept rows' temperatures [n] float64."""
        st = self.row_store
        rows = rows.clone()
        temp = None if temperature is None else torch.as_tensor(temperature, dtype=torch.float64).reshape(-1).cpu()
        if temp is not None and temp.numel() != rows.numel():
            raise ValueError(f"_kick_fresh: {temp.numel()} temperatures for {rows.numel()} rows")
        rho = torch.zeros(rows.numel(), dtype=torch.float64) if with_rho else None
        x, kept = self._kick_anchors(rows, rho_out=rho, temperature=temp)
        for _ in range(self.MLE_KICK_ROUNDS):
            at = torch.nonzero(kept).flatten()
            if not at.numel():
                break
            rows[at] = st.draw_anchors(at.numel(), by=self._store_cfg['mle_draw'])
            rho_at = torch.zeros(at.numel(), dtype=torch.float64) if with_rho else None
            x[at], again = self._kick_anchors(rows[at], rho_out=rho_at,
                                              temperature=None if temp is None else temp[at])
            if with_rho:
                rho[at] = rho_at
            kept = torch.zeros_like(kept)
            kept[at] = again
        if bool(kept.any()):
            self._physical['mle_kept_dropped'] += int(kept.sum())
            rows, x = rows[~kept], x[~kept]
            rho = None if rho is None else rho[~kept]
            temp = None if temp is None else temp[~kept]
            if not rows.numel():
                raise RuntimeError("buffers.store: no MLE draw left the anchor point after "
                                   f"{self.MLE_KICK_ROUNDS} rounds of redraws")
        out = (rows, x, rho) if with_rho else (rows, x)
        return out if temp is None else out + (temp,)

    def _kick_labels_temperature(self):
        """Whether the MLE draw conditions each live kick on its effective temperature: temperature_conditioning on,
        with noised_prior.kick_kappa_per_atom set (config_invariants refuses either without the other on the store
        route)."""
        s = getattr(self, '_noised_prior_settings', None) or {}
        return (bool(getattr(self.energy_function, 'temperature_conditioning', False))
                and s.get('kick_kappa_per_atom') is not None)

    def _kick_temperature(self, rows, rho, mol):
        """Each MLE row's effective temperature (energy units per molecule, as energy_config.temperature): a harmonic
        kick of length rho costs about 0.5 kappa rho^2 and a Boltzmann sample has excess d kT / 2, so
        T_eff = kappa rho^2 / d, with kappa = noised_prior.kick_kappa_per_atom x the molecule's atom count (the
        stiffness grows about linearly with atoms) and d the live coordinates of the row's space group (_kick_dof).
        mol: the rows' molecule batch (one graph per row)."""
        atoms = torch.diff(mol.ptr.cpu()).to(torch.float64)
        kappa = float(self._noised_prior_settings['kick_kappa_per_atom']) * atoms
        return (kappa * rho * rho / self._kick_dof(rows)).to(torch.float32)

    def _kick_dof(self, rows):
        """[n] float64, the live coordinates d of each anchor slot's space group (physical_kick.GroupKit.live)."""
        kits, st = self._physical['kits'], self.row_store
        sg = st.cond_sg[st.cid[torch.as_tensor(rows).long().cpu()].long()].long()
        return torch.tensor([float(kits[int(g)].live.sum()) for g in sg.tolist()], dtype=torch.float64)

    def _kick_kappa(self, rows):
        """[n] float64, each anchor slot's kick stiffness kappa = noised_prior.kick_kappa_per_atom x the atom count of its
        condition's template (energy units per molecule per A^2), as _kick_temperature reads it."""
        st = self.row_store
        atoms = getattr(self, '_template_atoms', None)
        if atoms is None or atoms.numel() != int(st.templates.num_graphs):
            atoms = self._template_atoms = torch.diff(st.templates.ptr.cpu()).to(torch.float64)
        t = st.tmpl_of[st.cid[torch.as_tensor(rows).long().cpu()].long()].long()
        return float(self._noised_prior_settings['kick_kappa_per_atom']) * atoms[t]

    def _kick_temperature_range(self):
        """cfg:noised_prior.live_temperature_range as (T_lo, T_hi) when it and noised_prior.kick_kappa_per_atom are set,
        else None. The MLE draw then kicks each row at its drawn T; it labels the row with that T only under
        temperature_conditioning (_kick_labels_temperature)."""
        s = getattr(self, '_noised_prior_settings', None) or {}
        rng = s.get('live_temperature_range')
        if rng is None or s.get('kick_kappa_per_atom') is None:
            return None
        return float(rng[0]), float(rng[1])

    def _draw_kick_temperatures(self, n):
        """[n] float64 kT values log-uniform over _kick_temperature_range, from the physical kick's own generator, so
        the global generators are neither read nor advanced."""
        lo, hi = self._kick_temperature_range()
        u = torch.rand(int(n), dtype=torch.float64, generator=self._physical['gen'])
        return torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * u)

    def _store_replay_rows(self, B):
        """(rows [B], importance weights [B] or None) of the replay draw over on-policy rows: conditions uniform, rows
        by the rule buffers.store.replay_weight names in crystal_store.REPLAY_WEIGHTS. None for the uniform rule and for
        a rule of crystal_store.UNCORRECTED_RULES, whose loss is unweighted and whose draw is CrystalStore.draw_accepted."""
        st = self.row_store
        name = self._store_cfg['replay_weight']
        rule = crystal_store.REPLAY_WEIGHTS[name]
        if rule is crystal_store.uniform:
            return st.draw(crystal_store.ONPOLICY, B), None
        step = int(getattr(self, 'step_ind', 0))
        if name in crystal_store.UNCORRECTED_RULES:
            return st.draw_accepted(crystal_store.ONPOLICY, B, rule, step), None
        return st.draw_weighted(crystal_store.ONPOLICY, B, rule, step)

    def _store_draw(self, kind, repeats, target_cids=None):
        """draw_bwd_sample's 7-tuple from the store. 'mle': fresh kicks of uniformly drawn anchors, reward-free, with no
        store write (inds None). 'bwd': a uniform condition, then a uniform drawable child (in condition blocks of condition_block_m
        rows when a grouped VarGrad reads bwd: CrystalStore.draw_blocked; in the conditions `target_cids` when the
        pooled VarGrad aligns bwd to the fresh rollout's: CrystalStore.draw_in, M = max(condition_block_m, 1) per
        condition, the unaligned draw when none of them has a stored child). 'replay': a uniform
        condition, then an on-policy row by _store_replay_rows. Molecules come from each condition's template.
        inds is (rows tiled `repeats` times, store epoch). In a stage setting `temperatures`, each bwd or replay row
        takes a fresh temperature from the stage's list (_draw_temperatures, tiled with the row), its log R is
        rebuilt there from the stored terms (MolecularCrystal.log_r_from_terms, no energy call) and the batch carries
        the rows' log10 T as `row_log_T`."""
        st, ef, dev = self.row_store, self.energy_function, self.device
        B, R = int(self.batch_size), max(1, int(repeats))
        if kind == 'mle':
            if not self._bwd_draw_is_reward_free():
                raise ValueError("buffers.store: the MLE draw is unscored fresh kicks, but this stage's bwd loss reads "
                                 "log R")
            labelled = self._kick_labels_temperature()
            t_first = None
            if self._kick_temperature_range() is not None:
                # noised_prior.live_temperature_range: each row's temperature first, then a Gaussian kick at it
                # (labelled with it only under temperature_conditioning)
                rows, x, rho, t_first = self._kick_fresh(st.draw_anchors(B, by=self._store_cfg['mle_draw']),
                                                         with_rho=True, temperature=self._draw_kick_temperatures(B))
                if not labelled and not getattr(self, '_kick_temperature_shown', False):
                    qs = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
                    q, r = torch.quantile(t_first, qs).tolist(), torch.quantile(rho.double(), qs).tolist()
                    print(f"MLE kick temperatures (drawn log-uniform over noised_prior.live_temperature_range, each "
                          f"kicked at its own, unlabelled: no temperature_conditioning; first draw, {t_first.numel()} "
                          f"rows): P10 {q[0]:.3g}, median {q[1]:.3g}, P90 {q[2]:.3g} (energy_config.temperature "
                          f"{float(self.args.energy_config.temperature):g}); kick lengths P10 {r[0]:.3g}, median "
                          f"{r[1]:.3g}, P90 {r[2]:.3g} A", flush=True)
                    self._kick_temperature_shown = True
            elif labelled:
                rows, x, rho = self._kick_fresh(st.draw_anchors(B, by=self._store_cfg['mle_draw']), with_rho=True)
            else:
                rows, x = self._kick_fresh(st.draw_anchors(B, by=self._store_cfg['mle_draw']))
            idx = rows.repeat_interleave(R)
            latents, log_reward, inds = x.repeat_interleave(R, 0).to(dev), None, None
            self._mle_rows_drawn = int(getattr(self, '_mle_rows_drawn', 0)) + int(idx.numel())
        else:
            if kind == 'bwd':
                blc = self.args.bwd_loss_coeffs   # a grouped VarGrad on bwd reads condition blocks of M rows
                block_m = (int(getattr(blc, 'condition_block_m', 0) or 0)
                           if _runs_grouped_vargrad(self.args, blc) else 0)
                rows = None
                if target_cids is not None:   # pooled VarGrad: the fresh rollout's conditions
                    rows, missing = st.draw_in(crystal_store.CHILD, target_cids, B, max(block_m, 1))
                    t = getattr(self, '_store_align_tally', None) or {}
                    self._store_align_tally = t
                    t['draws'] = t.get('draws', 0) + 1
                    t['aligned'] = t.get('aligned', 0) + int(rows is not None)
                    t['missing'] = t.get('missing', 0.0) + float(missing)
                if rows is None:
                    rows = (st.draw_blocked(crystal_store.CHILD, B, block_m) if block_m >= 2
                            else st.draw(crystal_store.CHILD, B))
            else:
                rows, w = self._store_replay_rows(B)
                self._replay_is_w = None if w is None else w.repeat_interleave(R).float()
                self._replay_is_stats, self._replay_draw_origin = {}, {}
            self._tally_store_draw(kind, rows)
            idx = rows.repeat_interleave(R)
            latents, log_reward, inds = st.x[idx].to(dev), st.log_r[idx].to(dev), (idx, st.epoch)
        mol = st.mol_batch(st.cid[idx]).to(dev)
        temperature = None
        temps = self._stage_temperatures() if kind != 'mle' else None
        if temps is not None:
            temperature = self._draw_temperatures(temps, int(rows.numel())).repeat_interleave(R).to(dev)
        if kind == 'mle' and labelled:   # each kicked row conditions on its own (drawn or effective) temperature
            t_eff = (self._kick_temperature(rows, rho, st.mol_batch(st.cid[rows])) if t_first is None
                     else t_first.to(torch.float32))
            if not getattr(self, '_kick_temperature_shown', False):
                qs = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
                q, r = torch.quantile(t_eff.double(), qs).tolist(), torch.quantile(rho.double(), qs).tolist()
                how = ('drawn log-uniform over noised_prior.live_temperature_range, each kicked at its own'
                       if t_first is not None else 'effective, from the kick lengths')
                print(f"MLE kick temperatures ({how}; first draw, {t_eff.numel()} rows): P10 {q[0]:.3g}, median "
                      f"{q[1]:.3g}, P90 {q[2]:.3g} (energy_config.temperature "
                      f"{float(self.args.energy_config.temperature):g}); kick lengths P10 {r[0]:.3g}, median "
                      f"{r[1]:.3g}, P90 {r[2]:.3g} A", flush=True)
                self._kick_temperature_shown = True
            temperature = t_eff.repeat_interleave(R).to(dev)
        mol, log_T, condition, cid = ef.condition_samples(mol, temperature=temperature, repeats=R,
                                                          sg_inds=mol.sg_ind.reshape(-1).long(),
                                                          z_primes=mol.z_prime.reshape(-1).long())
        if temps is not None:
            log_reward = ef.log_r_from_terms(st.energy[idx], st.terms(idx), log_T.detach().flatten().cpu()).to(dev)
            mol.row_log_T = log_T.detach()
        traj = None
        if kind != 'mle':   # each row's temperature, for a live reward call at it (the off-policy pathwise term)
            mol.draw_log_T = log_T.detach()
        if kind == 'replay':
            traj = torch.stack([torch.zeros_like(latents), latents], 1)
            mol.replay_log_T = log_T.detach()
        return condition, cid, inds, latents, log_reward, mol, traj

    def _store_touch(self, inds, loss_dict):
        """Write the drawn rows' log q and signed TB residual from this step's loss. An MLE draw (inds None) writes
        nothing."""
        if inds is None:
            return
        idx, epoch = inds
        self.row_store.touch(idx, epoch, loss_dict['log_pf'], loss_dict['resid'], int(getattr(self, 'step_ind', 0)))

    def _store_admit(self, fwd_stats, sample_batch, origin, eval_row=False, drawable=True, durable=True):
        """Write every row of a scored rollout as an on-policy row; CrystalStore.add drops and counts non-finite rows.
        A training rollout (ORIGIN_ROLLOUT) owes one kick per row it wrote (_growth_kicks_due), on every
        buffers.store.growth_every-th training rollout (_owe_growth).

        Under buffers.store.keep_rollouts false a training rollout writes no row: it feeds the eval's trailing pool,
        lowers best_energy (invariant I6 counts every row given), owes kicks for its finite rows on the same cadence, and
        returns an empty index. Eval and bootstrap rows are written as before. In a stage setting `temperatures` a
        training rollout's rows join the per-temperature tally (_tally_temperature_rows) whether or not they are
        written."""
        st = self.row_store
        cid = fwd_stats.get('condition_id')
        if cid is None:
            cid = getattr(sample_batch, 'condition_id', None)
        if cid is None:
            raise RuntimeError("store admission: the rollout carries no condition_id")
        cid = torch.as_tensor(cid).detach().long().flatten().cpu()
        mol_energy = getattr(sample_batch, 'mol_energy', None)
        if mol_energy is None:
            raise RuntimeError("store admission: the rollout batch carries no mol_energy (the record currency)")
        energy = torch.as_tensor(mol_energy).detach().float().flatten().cpu()
        if energy.numel() != cid.numel():
            raise RuntimeError(f"store admission: mol_energy has {energy.numel()} rows, the rollout {cid.numel()}")
        x = fwd_stats['flow_states'][:, -1].detach().float().cpu()
        log_r = fwd_stats['log_r'].detach().float().flatten().cpu()
        log_pf = fwd_stats['log_pf'].detach().float().flatten().cpu()
        log_pb = fwd_stats['log_pb'].detach().float().flatten().cpu()
        log_z = fwd_stats['log_Z_learned'] if 'log_Z_learned' in fwd_stats else fwd_stats['log_Z']
        log_z = torch.as_tensor(log_z).detach().float().cpu()
        resid = (log_pf - log_pb) - (log_r - log_z.flatten())   # the live log R, at the row's own temperature
        if origin == ORIGIN_ROLLOUT and self._stage_temperatures() is not None:
            # every row the training rollout scored, written or not (keep_rollouts false writes none)
            self._tally_temperature_rows('fwd', fwd_stats['log_T_tensor'], resid,
                                         getattr(sample_batch, 'packing_coeff', None))
        if origin == ORIGIN_ROLLOUT and not self._store_cfg.get('keep_rollouts', True):
            ok = torch.isfinite(energy) & torch.isfinite(log_r) & torch.isfinite(x).all(1)   # add()'s finite rows
            if bool(ok.any()):
                st.best_energy.scatter_reduce_(0, cid[ok], energy[ok], reduce='amin', include_self=True)
            self._owe_growth(int(ok.sum()))
            self._eval_pool_add(fwd_stats, sample_batch)
            return torch.empty(0, dtype=torch.long)
        self._store_growth['out_of_box'] += int((x.abs() > 1.0 + 1e-6).any(1).sum())
        extra = {}
        if st.with_terms:
            # the terms rebuild the row's log R at any temperature; the stored log R is at the run's temperature (the
            # live one on rows scored there, the rebuild elsewhere), while log q and the residual stay at the row's own
            terms = self.energy_function.store_terms_from(sample_batch)
            log_T = torch.as_tensor(fwd_stats['log_T_tensor']).detach().float().flatten().cpu()
            self._check_store_terms(log_r, energy, terms, log_T, 'admission')
            # a row with a non-finite live log R keeps it, so add() drops exactly the rows it drops without terms
            keep_live = self._at_run_temperature(log_T) | ~torch.isfinite(log_r)
            if not bool(keep_live.all()):
                run_lt = math.log10(float(self.args.energy_config.temperature))
                log_r = torch.where(keep_live, log_r,
                                    self.energy_function.log_r_from_terms(energy, terms, run_lt).cpu())
            extra['terms'] = terms
        written = st.add(x, cid, crystal_store.ONPOLICY, int(origin), log_r, energy, int(self.step_ind),
                         undrawn=torch.full((cid.numel(),), not drawable), log_q=log_pf, resid=resid,
                         eval_row=eval_row, durable=durable, **extra)
        if origin == ORIGIN_ROLLOUT:
            self._owe_growth(int(written.numel()))
            self._eval_pool_add(fwd_stats, sample_batch)
        return written

    def _owe_growth(self, n):
        """Owe `n` growth kicks for this training rollout when it is the first of every buffers.store.growth_every
        training rollouts (1 = every one). The count is not checkpointed: a resume owes on its first rollout, so the
        kick rate holds and only the phase of the cadence moves."""
        every = int(self._store_cfg.get('growth_every', 1) or 1)
        k = self._growth_rollouts = int(getattr(self, '_growth_rollouts', 0)) + 1
        if (k - 1) % every == 0:
            self._growth_owed += int(n)

    def _eval_pool_add(self, fwd_stats, sample_batch):
        """A training rollout of a buffers_active stage into the eval's trailing pool: every row it scored, each with the
        level log_Z it was scored against."""
        pool = getattr(self, '_eval_pool', None)
        if pool is None or not self.protocol.flag('buffers_active'):
            return
        rows = {k: fwd_stats[k].detach().flatten() for k in ('log_r', 'log_pf', 'log_pb', 'log_Z', 'condition_id',
                                                             'log_T_tensor')}
        rows['flow_states'] = fwd_stats['flow_states'].detach()
        if self._stage_temperatures() is not None:   # the eval reads the run's temperature only
            keep = torch.nonzero(self._at_run_temperature(rows['log_T_tensor'])).flatten()
            if not keep.numel():
                return
            if keep.numel() < rows['log_r'].numel():
                rows = {k: v[keep.to(v.device)] for k, v in rows.items()}
                sample_batch = sample_batch.subsample_new_batch(keep.to(sample_batch.ptr.device))
        pool.add(rows, sample_batch, int(self.step_ind))

    def _eval_pool_refusal(self):
        """Why this eval draws fresh instead of reading the rollout pool, or None. The rollouts are not samples of the
        eval target under exploration noise, random frames, a fit-error condition draw or the weight average (the eval
        reads the averaged weights, utils.WeightAverage); a force readout scores the
        eval's own draw; a z_calibration eval fill on a fillable head takes the eval rows as a sample of the current
        policy."""
        if float(getattr(self.args.fwd_loss_coeffs, 'exploration_std', 0.0) or 0.0) > 0:
            return 'fwd_loss_coeffs.exploration_std > 0 (rollouts are off-policy)'
        if getattr(self.gfn_model, '_framed', False):
            return 'rotate_frames or mirror_frames (rollouts draw random frames, the eval reads the standard frame)'
        if self._rollout_draw_is_weighted():
            return 'weighted_condition_sampling (rollouts draw conditions by fit error, the eval draws them uniformly)'
        if getattr(self, 'drift_force', None) is not None:
            return 'drift_force (its readout scores the eval draw)'
        if getattr(self, 'weight_avg', None) is not None:
            return 'ema_decay (the eval reads the averaged weights, the rollouts drew from the raw ones)'
        cfg = getattr(self.args, 'z_calibration', None)
        if str(getattr(cfg, 'fill_from_eval', 'off') or 'off') != 'off' and self._z_fill_head_is_fillable():
            return 'z_calibration.fill_from_eval on a fillable head (it reads the eval rows as the current policy)'
        return None

    def _pool_eval_stats(self, rows):
        """The eval's per-row keys from pool rows. log_flow is [level, 0], each row keeping the level it was scored with;
        the Gaussian diagnostics are the NF policy's constant zeros."""
        n = rows['log_r'].shape[0]
        log_flow = torch.zeros(n, 2, dtype=rows['log_Z'].dtype)
        log_flow[:, 0] = rows['log_Z']
        stats = {k: rows[k] for k in ('flow_states', 'log_r', 'log_pf', 'log_pb', 'log_T_tensor', 'condition_id')}
        stats.update(log_pfs=rows['log_pf'][:, None], log_pbs=rows['log_pb'][:, None], log_flow=log_flow,
                     temperature=(self.energy_function.temperature * torch.ones(n, dtype=torch.float32)).cpu())
        stats.update({k: torch.zeros(n, 1) for k in self.gfn_model.GAUSS_PARAM_KEYS})
        return stats

    def _eval_forward_rows(self, eval_discretizer):
        """(stats, crystal batch, fresh, readouts) of the eval's on-policy rows. fresh: the (stats, batch) drawn and
        scored by this eval, which evaluation() admits; None when every row came from the pool. A buffers_active stage on
        the store route reads the trailing eval_num_samples rollout rows and draws only the shortfall, so the set is
        always eval_num_samples rows and an empty pool never blocks an eval; every other stage draws them all."""
        pool = getattr(self, '_eval_pool', None)
        if pool is None:
            stats, batch = self.fwd_eval_sampling(self.gfn_model, eval_discretizer)
            return stats, batch, (stats, batch), {}
        n = int(self.args.eval_num_samples)
        active = bool(self.protocol.flag('buffers_active'))
        why = self._eval_pool_refusal() if active else None
        if why is not None and why != getattr(self, '_eval_pool_refused', None):
            self._eval_pool_refused = why
            print(f"eval: on-policy rows drawn fresh, not from the rollout pool: {why}", flush=True)
        if why is not None or not active or pool.rows == 0:
            stats, batch = self.fwd_eval_sampling(self.gfn_model, eval_discretizer)
            return stats, batch, (stats, batch), {'eval/pool_rows': 0, 'eval/pool_fresh_rows': n,
                                                  'eval/pool_oldest_age_steps': float('nan')}
        t0 = time()
        rows, batch, oldest = pool.read(merge_batches)
        stats = self._pool_eval_stats(rows)
        k = rows['log_r'].shape[0]
        fresh = None
        if k < n:
            fresh = self.fwd_eval_sampling(self.gfn_model, eval_discretizer, override_num_samples=n - k)
            stats = {name: torch.cat([t, fresh[0][name].to(t.dtype)]) for name, t in stats.items()}
            batch = batch.append_batch(fresh[1])
        self._fwd_eval_summary(stats)
        self.times['eval_sampling_start'], self.times['eval_sampling_end'] = t0, time()
        return stats, batch, fresh, {'eval/pool_rows': k, 'eval/pool_fresh_rows': n - k,
                                     'eval/pool_oldest_age_steps': int(self.step_ind) - oldest}

    def _replay_rows(self):
        """Rows the replay branch can draw: the store's drawable on-policy rows when the store is on, else the replay
        buffer's length, else None (no buffer)."""
        if self.row_store is not None:
            return self.row_store.n_drawable(crystal_store.ONPOLICY)
        rb = getattr(self, 'replay_buffer', None)
        return len(rb) if rb is not None else None

    def _store_condition_batch(self, mols, repeats=1):
        """The stored templates for the molecule rows `mols`, each in a uniformly drawn space group and Z' (as
        condition_samples draws them), tiled `repeats` times. Never oriented."""
        ef = self.energy_function
        n = int(mols.num_graphs)
        sg = torch.as_tensor(np.random.choice(ef.space_groups, n, replace=True)).long()
        zp = torch.as_tensor(np.random.choice(ef.z_primes, n, replace=True)).long()
        cid = (torch.as_tensor(mols.mol_id).reshape(-1).long().cpu() * (int(ef.n_sg) * int(ef.n_zp))
               + ef.sg_to_local.cpu()[sg] * int(ef.n_zp) + ef.zp_to_local.cpu()[zp])
        return self.row_store.mol_batch(cid, repeats=repeats)

    def _store_heldout_panel(self, n):
        """The fixed held-out eval panel, or None without test molecules: (rows of test_mol_dataset, space group of each).
        min(n // (2 n_sg), test molecules) molecules (at least one), chosen once with seed + STORE_HELDOUT_SEED, each
        scored twice in every space group of the run."""
        panel = getattr(self, '_heldout_panel', None)
        if panel is not None:
            return panel
        test = getattr(self, 'test_mol_dataset', None)
        if test is None or int(test.batch.num_graphs) == 0:
            return None
        groups = [int(g) for g in self.energy_function.space_groups]
        mol_id = torch.as_tensor(test.batch.mol_id).long().flatten().cpu()
        uniq = torch.unique(mol_id)
        m = max(1, min(int(n) // (2 * len(groups)), uniq.numel()))
        g = torch.Generator().manual_seed(int(self.args.seed) + self.STORE_HELDOUT_SEED)
        chosen = uniq[torch.randperm(uniq.numel(), generator=g)[:m]]
        first = torch.zeros(int(mol_id.max()) + 1, dtype=torch.long)
        first[mol_id.flip(0)] = torch.arange(mol_id.numel() - 1, -1, -1)
        rows = first[chosen].repeat_interleave(2 * len(groups))
        sg = torch.tensor(groups, dtype=torch.long).repeat_interleave(2).repeat(m)
        self._heldout_panel = (rows, sg)
        print(f"held-out eval panel: {m} molecules x {len(groups)} space groups x 2 draws = {rows.numel()} rows, fixed "
              f"for the run", flush=True)
        return self._heldout_panel

    def _growth_kicks_due(self):
        """Kicks owed now: one per on-policy row each training rollout wrote, all paid after that rollout."""
        return int(getattr(self, '_growth_owed', 0))

    @torch.no_grad()
    def _store_grow(self):
        """Dataset growth: for each kick owed, a uniform condition, a uniform anchor of it, one physical kick and one
        energy call, stored as a child with its parent link. A kick outside the load's packing or fixed energy window
        (the frozen window_floor, not the falling best_energy) is stored undrawn. A row whose kick kept the anchor
        spends no energy call and stores nothing. Both condition_log_z minima take the scored rows."""
        st = self.row_store
        n = min(self._growth_kicks_due(), st.headroom) if st is not None else 0
        if n <= 0:
            return
        ef, T, dev = self.energy_function, float(self.args.energy_config.temperature), self.device
        np_cfg = self._noised_prior_settings
        rows = st.draw(crystal_store.ANCHOR, n)
        x, kept = self._kick_anchors(rows)
        self._growth_owed -= n
        tally = self._store_growth
        tally['kicks'] += n
        tally['unchanged'] += int(kept.sum())
        rows, x = rows[~kept], x[~kept]
        if not rows.numel():
            return
        cid = st.cid[rows].long()
        mol = st.mol_batch(cid).to(dev)
        mol, log_T, _, _ = ef.condition_samples(mol, sg_inds=mol.sg_ind.reshape(-1).long(),
                                                z_primes=mol.z_prime.reshape(-1).long())
        log_r, scored = ef.log_reward(x.to(dev), mol, log_T, return_exp=True,
                                      internal_oom_recovery=OOM_RECOVERY_KEEP_CACHE)
        log_r = log_r.detach().float().flatten().cpu()
        mol_energy = torch.as_tensor(scored.mol_energy).detach().float().flatten().cpu()
        e_win = ef.seed_energy_from(dict(mol_energy=torch.as_tensor(scored.mol_energy),
                                         density_energy=torch.as_tensor(scored.density_energy),
                                         pressure_energy=torch.as_tensor(scored.pressure_energy))
                                    ).detach().double().flatten().cpu()
        packing = torch.as_tensor(scored.packing_coeff).detach().double().flatten().cpu()
        lo, hi = np_cfg['packing_window']
        in_window = (packing >= lo) & (packing <= hi) & torch.isfinite(e_win)
        if np_cfg['window_kT'] is not None:
            in_window &= e_win <= st.window_floor[cid] + float(np_cfg['window_kT']) * T
        terms = None
        if st.with_terms:   # scored at the run's temperature (the untagged draw above)
            terms = ef.store_terms_from(scored)
            self._check_store_terms(log_r, mol_energy, terms, log_T.detach().flatten().cpu(), 'growth')
        written = st.add(x, cid, crystal_store.CHILD, crystal_store.ORIGIN_KICK, log_r, mol_energy, int(self.step_ind),
                         parent=rows, undrawn=~in_window, **({'terms': terms} if terms is not None else {}))
        finite = torch.isfinite(log_r) & torch.isfinite(mol_energy) & torch.isfinite(x).all(1)
        tally['scored'] += int(written.numel())
        tally['in_window'] += int((in_window & finite).sum())
        energy = -log_r * T
        _, energy_phys = self._anchor_energy(scored, energy)
        self.condition_log_z.update_best_energy(cid[finite], energy[finite],
                                                energy_phys=None if energy_phys is None else energy_phys[finite])

    @torch.no_grad()
    def _store_check_currency(self):
        """smoke: for each origin present, re-scores STORE_CURRENCY_ROWS stored rows through st.x and st.mol_batch and
        raises when log R differs by more than STORE_CURRENCY_TOL nats or a row's mol_energy by more than
        STORE_CURRENCY_TOL x T + STORE_CURRENCY_REL x |E| (float32 pair sums at |E| ~ 1e4 differ by ~0.05 between two
        re-score batch sizes). The energy bar judges only rows at or below the energy clip (energy_function.energy_clip,
        when armed): above it the reward reads the energy log-compressed, and an MLIP's float32 energy of an overlapping
        cell (MACE-CSP on acridine, 2026-11-25: a row at 9e5 kJ/mol moved by ~2e2 between batches, its log R by 1e-4
        nats) is judged by log R alone. On the uma route both bars are STORE_CURRENCY_UMA times wider (TF32). In a stage
        setting `temperatures`, each origin's rows also take _store_check_terms_currency. Reads no global generator."""
        st, ef = self.row_store, self.energy_function
        T = float(self.args.energy_config.temperature)
        wide = self.STORE_CURRENCY_UMA if getattr(self.args, 'energy_function', None) == 'uma' else 1.0
        tol = self.STORE_CURRENCY_TOL * wide
        temps = self._stage_temperatures()
        live = torch.nonzero(st.kind[:st.high_water] != crystal_store.FREE).flatten()
        rng = np.random.default_rng([int(self.args.seed), int(self.step_ind)])
        names = {crystal_store.ORIGIN_ROLLOUT: 'rollout', crystal_store.ORIGIN_EVAL: 'eval',
                 crystal_store.ORIGIN_BOOTSTRAP: 'bootstrap', crystal_store.ORIGIN_SEED: 'seed',
                 crystal_store.ORIGIN_KICK: 'kick'}
        line = []
        for o in torch.unique(st.origin[live]).tolist():
            pool = live[st.origin[live] == o]
            at = pool[torch.from_numpy(rng.choice(pool.numel(), min(self.STORE_CURRENCY_ROWS, pool.numel()),
                                                  replace=False))]
            mol = st.mol_batch(st.cid[at].long()).to(self.device)
            mol, log_T, _, _ = ef.condition_samples(mol, sg_inds=mol.sg_ind.reshape(-1).long(),
                                                    z_primes=mol.z_prime.reshape(-1).long())
            log_r, scored = ef.log_reward(st.x[at].to(self.device), mol, log_T, return_exp=True,
                                          internal_oom_recovery=True)
            d_r = float((log_r.detach().float().flatten().cpu() - st.log_r[at]).abs().max())
            gap = (torch.as_tensor(scored.mol_energy).detach().float().flatten().cpu() - st.energy[at]).abs()
            bar = tol * T + self.STORE_CURRENCY_REL * wide * st.energy[at].abs()
            clip = getattr(ef, 'energy_clip', None)
            judged = torch.ones_like(gap, dtype=torch.bool) if clip is None else st.energy[at] <= float(clip)
            gap = torch.where(judged, gap, torch.zeros_like(gap))
            d_e = float(gap.max())
            w = int((gap / bar).argmax())
            line.append(f"{names[o]} {at.numel()} rows, |d log R| {d_r:.2e} nats, |d E| {d_e:.2e} over the "
                        f"{int(judged.sum())} at or below the energy clip (row furthest past its bar: stored "
                        f"{float(st.energy[at][w]):.4g}, re-scored {float(torch.as_tensor(scored.mol_energy).flatten()[w]):.4g}, "
                        f"packing {float(torch.as_tensor(scored.packing_coeff).flatten()[w]):.3g})")
            if not (d_r <= tol and bool((gap <= bar).all())):
                raise RuntimeError(f"store currency check at step {int(self.step_ind)}: {line[-1]} (bars "
                                   f"{tol:g} nats, {tol * T:g} energy units + {self.STORE_CURRENCY_REL * wide:g} |E|)")
            if temps is not None:
                line[-1] += '; ' + self._store_check_terms_currency(at, temps, tol)
        print(f"store currency check at step {int(self.step_ind)}: " + '; '.join(line), flush=True)

    @torch.no_grad()
    def _store_check_terms_currency(self, at, temps, tol):
        """_store_check_currency in a stage setting `temperatures`, for the stored rows `at`: the rebuild from the term
        columns at the run's temperature must equal the stored log R, and a live re-score at the hottest listed
        temperature other than the run's must equal the rebuild there, each within `tol` nats. Returns the line."""
        st, ef = self.row_store, self.energy_function
        T = float(self.args.energy_config.temperature)
        e, terms = st.energy[at], st.terms(at)
        d_run = float((ef.log_r_from_terms(e, terms, math.log10(T)).cpu() - st.log_r[at]).abs().max())
        if not d_run <= tol:
            raise RuntimeError(f"store currency check at step {int(self.step_ind)}: the term rebuild at T {T:g} is "
                               f"{d_run:.2e} nats from the stored log R (bar {tol:g})")
        hot = [v for v in temps if not bool(self._at_run_temperature(torch.tensor([math.log10(v)]))[0])]
        if not hot:
            return f"terms at T {T:g} |d log R| {d_run:.2e}"
        Th = max(hot)
        mol = st.mol_batch(st.cid[at].long()).to(self.device)
        mol, log_T, _, _ = ef.condition_samples(mol, temperature=torch.full((at.numel(),), float(Th)).to(self.device),
                                                sg_inds=mol.sg_ind.reshape(-1).long(),
                                                z_primes=mol.z_prime.reshape(-1).long())
        live = ef.log_reward(st.x[at].to(self.device), mol, log_T, internal_oom_recovery=True)
        rebuilt = ef.log_r_from_terms(e, terms, log_T.detach().flatten().cpu())
        d_hot = float((live.detach().float().flatten().cpu() - rebuilt.cpu()).abs().max())
        if not d_hot <= tol:
            raise RuntimeError(f"store currency check at step {int(self.step_ind)}: a live re-score at T {Th:g} is "
                               f"{d_hot:.2e} nats from the term rebuild there (bar {tol:g})")
        return f"terms at T {T:g} |d log R| {d_run:.2e}, live at T {Th:g} |d log R| {d_hot:.2e}"

    STORE_IMPROVED_RTOL = 1e-5

    def _tally_store_draw(self, kind, rows):
        """Add one bwd or replay training draw's rows (before tiling by repeats) to the tally _store_draw_readouts
        drains: bwd counts the kicked children it drew; replay sums the rows' age (steps since birth, 0 for a row
        born after the current step, which a rewind or an older checkpoint's resume keeps) and their draws column
        before this draw. Rows of a step that then OOMs are counted: the tally is of draws made, not draws trained."""
        st = self.row_store
        t = getattr(self, '_store_draw_tally', None)
        if t is None:
            t = self._store_draw_tally = dict(bwd_n=0, bwd_kicked=0, replay_n=0, replay_age=0.0, replay_reuse=0.0)
        if kind == 'bwd':
            t['bwd_n'] += int(rows.numel())
            t['bwd_kicked'] += int((st.origin[rows] == crystal_store.ORIGIN_KICK).sum())
        else:
            step = int(getattr(self, 'step_ind', 0))
            t['replay_n'] += int(rows.numel())
            t['replay_age'] += float((step - st.birth_step[rows].double()).clamp_min(0.0).sum())
            t['replay_reuse'] += float(st.draws[rows].double().sum())

    def _store_draw_readouts(self):
        """The training draws since the last read, then cleared: store/bwd_draw_kicked_frac (share of bwd rows that are
        kicked children), store/replay_draw_age_mean (mean age of replay rows, steps) and store/replay_draw_reuse_mean
        (mean draws column of replay rows before the draw, occurrences). nan when the window drew no row of that
        branch."""
        t = getattr(self, '_store_draw_tally', None) or {}
        self._store_draw_tally = None
        bn, rn, nan = t.get('bwd_n', 0), t.get('replay_n', 0), float('nan')
        out = {'store/bwd_draw_kicked_frac': t['bwd_kicked'] / bn if bn else nan,
               'store/replay_draw_age_mean': t['replay_age'] / rn if rn else nan,
               'store/replay_draw_reuse_mean': t['replay_reuse'] / rn if rn else nan}
        a = getattr(self, '_store_align_tally', None) or {}
        self._store_align_tally = None
        if a.get('draws'):   # pooled VarGrad's aligned bwd draws (CrystalStore.draw_in)
            out['store/bwd_aligned_frac'] = a['aligned'] / a['draws']
            out['store/bwd_target_missing_frac'] = a['missing'] / a['draws']
        out.update(self._temperature_readouts())
        return out

    #: fwd packing values _tally_temperature_rows keeps per temperature between two reads (the newest)
    TEMPERATURE_TALLY_PACKING_ROWS = 100000

    def _tally_temperature_rows(self, branch, log_T, resid, packing=None):
        """In a stage setting `temperatures`: add one draw's rows (bwd, replay: the trained rows; fwd: every row a
        training rollout scored, written or not under buffers.store.keep_rollouts false) to the per-temperature tally
        _temperature_readouts drains. Each row is counted at the
        listed temperature nearest its log10 T. resid: the signed TB residual log P_F - log P_B - log R + log Z
        (nats; on fwd rows, log Z(c) - log w); packing: the rows' packing coefficients (fwd)."""
        temps = self._stage_temperatures()
        if temps is None or resid is None:
            return
        listed = sorted(set(float(v) for v in temps))
        lt = torch.as_tensor(log_T).detach().double().flatten().cpu()
        which = (lt[:, None] - torch.log10(torch.tensor(listed, dtype=torch.float64))[None, :]).abs().argmin(1)
        r = torch.as_tensor(resid).detach().double().flatten().cpu()
        pk = None if packing is None else torch.as_tensor(packing).detach().double().flatten().cpu()
        tally = getattr(self, '_temperature_tally', None)
        if tally is None:
            tally = self._temperature_tally = {}
        for j, T in enumerate(listed):
            m = which == j
            e = tally.setdefault((branch, T), dict(rows=0, n=0, s=0.0, s2=0.0, packing=[]))
            rr = r[m]
            rr = rr[torch.isfinite(rr)]
            e['rows'] += int(m.sum())
            e['n'] += int(rr.numel())
            e['s'] += float(rr.sum())
            e['s2'] += float((rr * rr).sum())
            if pk is not None and pk.numel() == m.numel():
                p = pk[m]
                e['packing'].append(p[torch.isfinite(p)])
                kept = torch.cat(e['packing'])[-self.TEMPERATURE_TALLY_PACKING_ROWS:]
                e['packing'] = [kept]

    def _temperature_readouts(self):
        """The per-temperature tally since the last read, then cleared: tbT/{bwd,replay,fwd}/rows@T (rows),
        tbT/<branch>/resid_mean@T and resid_rms@T (nats; NaN without a finite residual), and on fwd packing_p50@T and
        packing_p10@T; plus boot/root@T, the last bootstrap_z:offset Huber root at each temperature (nats)."""
        out = {}
        tally = getattr(self, '_temperature_tally', None) or {}
        self._temperature_tally = None
        nan = float('nan')
        for (branch, T), e in sorted(tally.items()):
            at = f'@{T:g}'
            out[f'tbT/{branch}/rows{at}'] = e['rows']
            out[f'tbT/{branch}/resid_mean{at}'] = e['s'] / e['n'] if e['n'] else nan
            out[f'tbT/{branch}/resid_rms{at}'] = math.sqrt(e['s2'] / e['n']) if e['n'] else nan
            if branch == 'fwd':
                p = torch.cat(e['packing']) if e['packing'] else torch.zeros(0, dtype=torch.float64)
                q = (torch.quantile(p, torch.tensor([0.5, 0.1], dtype=torch.float64)).tolist() if p.numel()
                     else [nan, nan])
                out[f'tbT/fwd/packing_p50{at}'], out[f'tbT/fwd/packing_p10{at}'] = q
        out.update(getattr(self, '_boot_roots', None) or {})
        self._boot_roots = None
        return out

    def _store_population_readouts(self):
        """O(rows) readouts over the store as it stands: on-policy reuse and coverage, the replay rule's weights over
        the drawable on-policy rows, and the count of conditions whose physical minimum is below their seed minimum by
        more than STORE_IMPROVED_RTOL of it (far above float32 rounding of a recomputed seed, far below a kick's
        typical improvement)."""
        st, out = self.row_store, {}
        hw = st.high_water
        on = torch.nonzero((st.kind[:hw] == crystal_store.ONPOLICY)
                           & ((st.flags[:hw] & crystal_store.UNDRAWN) == 0)).flatten()
        if on.numel():
            d = st.draws[on].double()
            out['store/onpolicy_draws_mean'] = float(d.mean())
            out['store/onpolicy_drawn_frac'] = float((d > 0).double().mean())
            name = self._store_cfg['replay_weight']
            rule = crystal_store.REPLAY_WEIGHTS[name]
            if rule is not crystal_store.uniform:
                w = rule(st, on, int(getattr(self, 'step_ind', 0))).double()
                out['store/replay_w_mean'] = float(w.mean())
                floor = crystal_store.RULE_FLOORS.get(name)
                if floor is not None:
                    out['store/replay_w_one_frac'] = float((w >= 1.0).double().mean())
                    out['store/replay_w_floor_frac'] = float((w <= floor * (1 + 1e-6)).double().mean())
        count = st.index.count.reshape(-1, crystal_store.N_KINDS)
        alive = count.sum(1) > 0
        if alive.any():
            per = count[:, crystal_store.ONPOLICY]
            out['store/onpolicy_cond_frac'] = float((per[alive] > 0).mean())
            if (per > 0).any():
                out['store/onpolicy_per_cond_median'] = float(np.median(per[per > 0]))
        seed = getattr(self, '_store_seed_best', None)
        if seed is not None:
            n = min(seed.numel(), st.best_energy.numel())
            s, b = seed[:n], st.best_energy[:n]
            out['store/conditions_improved'] = int((torch.isfinite(s) & (b < s - self.STORE_IMPROVED_RTOL * s.abs())).sum())
        return out

    #: rows per kind the store's energy quantiles read (_store_energy_readouts), a seeded uniform draw past it
    STORE_ENERGY_ROWS = 200_000

    def _store_energy_readouts(self):
        """The store's energy distribution by row kind: store/<kind>/excess_kT_{p10,p50,p90,mean} and store/<kind>/n,
        kind anchor, child or onpolicy, over the live rows of the kind (a seeded uniform draw of STORE_ENERGY_ROWS
        when there are more). A row's excess is (E - E_floor(c)) / T, nats, with E = -T log R in the run's currency
        and E_floor(c) its condition's best-known energy (_condition_energy_floor), as the forward draws'
        sample/excess_kT reads it, not clamped. Rows of a condition with no floor or a non-finite log R are left out;
        {} before any floor exists."""
        st, out = self.row_store, {}
        hw = st.high_water
        if not hw:
            return out
        T = float(self.args.energy_config.temperature)
        kinds = st.kind[:hw]
        g = torch.Generator().manual_seed(int(self.args.seed) + self.STORE_PANEL_SEED)
        for k, name in ((crystal_store.ANCHOR, 'anchor'), (crystal_store.CHILD, 'child'),
                        (crystal_store.ONPOLICY, 'onpolicy')):
            at = torch.nonzero(kinds == k).flatten()
            if not at.numel():
                continue
            if at.numel() > self.STORE_ENERGY_ROWS:
                at = at[torch.randperm(at.numel(), generator=g)[:self.STORE_ENERGY_ROWS]]
            floor = self._condition_energy_floor(st.cid[at].long())
            if floor is None:
                return {}
            u = -st.log_r[at].double() - floor.double().cpu().flatten() / T
            u = u[torch.isfinite(u)]
            out[f'store/{name}/n'] = int(at.numel())
            if u.numel():
                q = torch.quantile(u, torch.tensor([0.1, 0.5, 0.9], dtype=u.dtype))
                out.update({f'store/{name}/excess_kT_p10': float(q[0]), f'store/{name}/excess_kT_p50': float(q[1]),
                            f'store/{name}/excess_kT_p90': float(q[2]), f'store/{name}/excess_kT_mean': float(u.mean())})
        return out

    def _store_metrics(self):
        """store/* readouts: the store's counters, the growth tally, the training-draw tally since the last read, the
        population readouts and its rows per space group."""
        st, g = self.row_store, self._store_growth
        out = st.stats()
        out.update({'store/kicks_owed': self._growth_kicks_due(), 'store/kicks_drawn': g['kicks'],
                    'store/kicks_scored': g['scored'], 'store/kicks_unchanged': g['unchanged'],
                    'store/rows_out_of_box': g['out_of_box']})
        if g['scored']:
            out['store/kick_in_window_frac'] = g['in_window'] / g['scored']
        out.update(self._store_draw_readouts())
        out.update(self._store_population_readouts())
        out.update(self._store_energy_readouts())
        groups, n_zp = self._condition_group_axes()
        if len(groups) > 1 and st.n_rows:
            live = st.kind[:st.high_water] != crystal_store.FREE
            out.update(buffer_group_share(condition_groups(st.cid[:st.high_water][live].long(), groups, n_zp),
                                          groups, 'store_share'))
        return out

    def replay_priority_config(self):
        """kappa for the prioritised replay draw; None/<=0 disables it and the
        draw stays uniform. Absent config block => off, so this is inert for
        every existing config."""
        cfg = getattr(self.args.buffers.replay_buffer, 'prioritise', None)
        if cfg is None or not bool(getattr(cfg, 'enabled', False)):
            return None
        return float(getattr(cfg, 'kappa', 1.0))

    def replay_priority_symmetric(self):
        """`prioritise.symmetric` (default False): draw on |delta|^kappa instead
        of delta_plus^kappa, admitting UNDER-weighted rows (delta < 0) into the
        eligible set instead of zeroing them. See F-003 (docs/findings.md) --
        the default one-sided draw measurably leaves the forward tail
        uncorrected; this is the untested alternative it names. Absent =>
        False, so inert for every existing config."""
        cfg = getattr(self.args.buffers.replay_buffer, 'prioritise', None)
        return bool(getattr(cfg, 'symmetric', False))

    def replay_priority_floor(self):
        """`prioritise.floor_frac`: the relative floor on the surviving score,
        as a fraction of its median, which bounds the IS weight range by
        (median/floor)^kappa. Was configured but never read -- the call site
        passed only log_z/kappa/symmetric, so prioritised_weights silently used
        its own 0.25 default. The canonical value is also 0.25, so reconnecting
        it is inert there; it becomes live the moment anyone moves the knob the
        buffer docstring names as the first response to a bad weight tail."""
        cfg = getattr(self.args.buffers.replay_buffer, 'prioritise', None)
        return float(getattr(cfg, 'floor_frac', 0.25))

    def _replay_val_frac(self):
        """`buffers.replay_buffer.val_frac`: the fraction of each admission
        batch held out of training so the memorisation gap can be MEASURED.
        Absent/0 => off, and every draw path is then bit-identical to before
        the split existed (no row is flagged, so no mask is ever built)."""
        return float(getattr(self.args.buffers.replay_buffer, 'val_frac', 0.0) or 0.0)

    def _replay_val_size(self):
        """How many held-out rows to score this measurement; 0 = do not measure.

        Clipped to the live batch_size as well as to val_cap, so an OOM-cut
        batch shrinks the probe instead of reproducing the OOM. Below val_min
        the mean is noise, and writing it would poison the EMA it is read on."""
        rb = getattr(self, 'replay_buffer', None)
        if rb is None or self._replay_val_frac() <= 0:
            return 0
        cfg = self.args.buffers.replay_buffer
        n_val = int(rb.is_val.sum())
        if n_val < int(getattr(cfg, 'val_min', 64) or 0):
            return 0
        return int(min(int(getattr(cfg, 'val_cap', 256) or 0), self.batch_size, n_val))

    def draw_replay_sample(self, repeats, val_rows: int = 0, condition_draw=None):
        # val_rows > 0 draws that many HELD-OUT rows instead of a training
        # batch (the generalisation probe, _replay_val_stats). It deliberately
        # skips the prioritised machinery: the held-out rows have no residual
        # (ema_logw is never written for a row that is never drawn), and it
        # must not overwrite _replay_is_w / _replay_is_stats, which the
        # training draw of this same step still owns.
        if val_rows > 0:
            mol_batch, traj, inds = self.replay_buffer.sample_val_graphs(val_rows)
            return self._finish_replay_draw(mol_batch, traj, inds, repeats)
        if self.row_store is not None:   # buffers.store: on-policy rows, by the configured replay weight
            return self._store_draw('replay', repeats)

        # THE ALIGNED PER-CONDITION DRAW (fused step, stage.condition_draw):
        # exactly replay_rows distinct TRAINABLE rows for each chosen condition.
        # Unweighted, so no IS weights: the prioritised measure and the blocked
        # draw are refused with it at load, and both are cleared here so neither
        # this step's loss nor the logged ESS reads a draw that did not run.
        if condition_draw is not None:
            self._replay_is_w = None
            self._replay_is_stats = {}
            cids, rows = condition_draw['cids'], int(condition_draw['replay_rows'])
            mol_batch, traj, inds = next(
                self.replay_buffer.loader(
                    batch_size=int(cids.size) * rows, mode='graphs',
                    repeats=repeats, return_inds=True,
                    return_traj=True,
                    draw_cids=cids, rows_per_condition=rows))
            self._note_replay_draw_origins(inds)
            return self._finish_replay_draw(mol_batch, traj, inds, repeats)

        # Condition-blocked draw (C conditions x up to M distinct terminals
        # each), same mechanism as draw_bwd_sample and active only while
        # condition-grouped replay VarGrad is. Without it that branch is a SILENT
        # NO-OP: vg_loss is identically zero on singleton groups, and a uniform
        # draw groups rows only by birthday collision at a rate ~ batch_size /
        # library -- per-condition occupancy and buffer size cancel, so a bigger
        # buffer does NOT raise it. Zero loss, zero gradient, no error.
        # The gate also tests vg_by_condition, unlike draw_bwd_sample's narrower
        # vg_lb-only test: bwd's base block pins vg_by_condition at 1.0 while
        # replay's defaults to 0, and the legacy repeats-grouped estimator does
        # not read this grouping (replay repeats is 1 by design -- stored
        # trajectories, so K copies would be identical -- which makes that path
        # singleton-tiled and equally dead).
        rlc = self.args.replay_loss_coeffs
        block_m = int(getattr(rlc, 'condition_block_m', 0) or 0) \
            if (getattr(rlc, 'vg_by_condition', 0) > 0.5
                and _runs_grouped_vargrad(self.args, rlc)) else 0
        if block_m >= 2 and not hasattr(self.replay_buffer.batch, 'condition_id'):
            raise ValueError(
                "replay_loss_coeffs.condition_block_m needs condition_id on the "
                "stored batch. "
                "manage_replay_buffer admits the post-condition_samples forward "
                "batch, which carries it, so a buffer without it was built by "
                "another route.")

        # Prioritised-IS draw (docs/to_do_rebuild.md B5): p ~ delta_plus^kappa
        # (or |delta|^kappa under prioritise.symmetric) with the row weights
        # that undo it. delta is reconstructed from the buffer's ema_logw
        # against the live log Z -- signed, which |resid| is not.
        # self._replay_is_w carries the drawn rows' weights to
        # replay_train_step.
        kappa = self.replay_priority_config()
        p = None
        self._replay_is_w = None
        # Cleared rather than left to persist: log_metrics merges
        # _replay_is_stats by getattr on every call, so a blocked draw inheriting
        # the previous prioritised draw's ESS would keep reporting a healthy
        # prioritised estimator that is no longer running.
        self._replay_is_stats = {}
        if kappa is not None and block_m >= 2:
            # Not a silent precedence rule: _sample_indices returns from the
            # blocked branch BEFORE p is consulted, so the draw would come from
            # the blocked measure while the IS weights below still divided by p
            # -- the same inverse-measure error as the beta=1.0 bug documented
            # further down, and just as invisible in the loss.
            raise ValueError(
                "replay_loss_coeffs.condition_block_m >= 2 is mutually "
                "exclusive with buffers.replay_buffer.prioritise: blocked draws "
                "bypass `p` entirely in CrystalBuffer._sample_indices. Set "
                "prioritise.enabled false or condition_block_m 0.")
        if kappa is not None:
            log_z = self.current_log_z()
            if log_z is not None:
                # exclude= is the measure's half of the held-out split; the
                # draw's half is in CrystalBuffer._sample_indices. Both are
                # needed: p is a measure over every row, and _sample_indices
                # asserts the two agree.
                p, w_row = self.replay_buffer.prioritised_weights(
                    log_z, kappa=kappa, symmetric=self.replay_priority_symmetric(),
                    floor_frac=self.replay_priority_floor(),
                    exclude=self.replay_buffer.is_val)

        # beta is the fraction of the batch drawn UNIFORMLY, not a temperature:
        # _sample_indices splits the batch into n_uniform = batch*beta and
        # n_weighted = batch - n_uniform. The legacy call passed beta=1.0, which
        # is 100% uniform -- so a supplied `p` was silently ignored.
        #
        # That is fatal for the prioritised estimator rather than merely
        # suboptimal: the IS weights w ~ 1/delta_plus^kappa were still applied to
        # the loss, so a UNIFORM draw carrying 1/p weights targets a measure
        # ~ 1/delta^kappa -- the INVERSE of the intended one, up-weighting the
        # lowest-residual rows. It also drew ineligible (w = 0) rows, which is
        # why is_ess_frac tracked is_elig_frac exactly (0.40 vs 0.39 at kappa=0).
        #
        # With a computed p the draw must come entirely from it.
        draw_beta = 0.0 if p is not None else 1.0
        mol_batch, traj, inds = next(
            self.replay_buffer.loader(
                batch_size=self.batch_size, mode='graphs',
                repeats=repeats, return_inds=True,
                weighted=False,
                temperature=0.1, beta=draw_beta,
                return_traj=True, p=p,
                condition_block_m=block_m))

        if p is not None:
            wb = np.asarray(w_row)[np.asarray(inds).ravel()]
            self._replay_is_w = torch.as_tensor(wb, dtype=torch.float32)
            # ESS of the BATCH weights is the load-bearing diagnostic: the
            # estimator is unbiased at every kappa by construction, so the only
            # thing that can go wrong is variance -- and it goes wrong through
            # a heavy weight tail, not through the mean. ess_frac near 1 is
            # near-uniform; near 0 means a handful of rows own the batch.
            s1, s2 = float(wb.sum()), float((wb ** 2).sum())
            self._replay_is_stats = {
                'replay/is_ess_frac': (s1 * s1 / s2 / len(wb)) if s2 > 0 else 1.0,
                'replay/is_w_max_ratio': float(wb.max() / max(wb.mean(), 1e-12)),
                'replay/is_elig_frac': float((np.asarray(p) > 0).mean()),
            }

        self._note_replay_draw_origins(inds)
        return self._finish_replay_draw(mol_batch, traj, inds, repeats)

    def _note_replay_draw_origins(self, inds):
        """Stash the TRAINING draw's origin composition for the next log.

        Called from the two training draws only -- never from the held-out
        probe, whose rows are by construction never trained on, so folding them
        in would make the key answer a different question from the one it names.
        Empty (and the keys absent) on a buffer with no `origin` column."""
        origin = getattr(self.replay_buffer, 'origin', None)
        if origin is not None:
            rows = torch.as_tensor(np.asarray(inds).ravel(), dtype=torch.long)
            origin = origin[rows]
        self._replay_draw_origin = _origin_fracs(origin, 'replay_draw_origin_frac')

    def _stored_groups(self, mol_batch, probe: bool = False):
        """condition_samples kwargs that keep a stored row's own space group and Z' on an FD run over several
        space groups: its state is in the slots of its own group's chart (energies/fd_coordinates.py::FDSlotLayout),
        so a redrawn group would score it as another crystal. {} elsewhere (one group: nothing to redraw; the latent
        route keeps its redraw). probe: whether this run keeps them (a bool; mol_batch is not read)."""
        layout = getattr(self.energy_function, 'fd_layout', None)
        if probe:
            return layout is not None and layout.sg is None
        if layout is None or layout.sg is not None:
            return {}
        return dict(sg_inds=mol_batch.sg_ind.reshape(-1).long(), z_primes=mol_batch.z_prime.reshape(-1).long())

    def _finish_replay_draw(self, mol_batch, traj, inds, repeats):
        """Shared tail of every replay draw: latents, conditions, rewards.

        Both draws -- the prioritised training one and the held-out probe --
        must run this identically, or val_loss and train_loss would not be
        measured on the same footing."""
        latents = self._batch_latents(mol_batch)
        latents = latents.to(self.device)
        traj = traj.to(self.device)

        mol_batch = mol_batch.to(self.device)
        mol_batch, log_T_tensor, condition, condition_id = self.energy_function.condition_samples(
            mol_batch, repeats=repeats, **self._stored_groups(mol_batch))
        temperature = 10 ** log_T_tensor
        # the stored trajectory's last state is the policy's PRE-CLAMP terminal, i.e.
        # the raw latent the forward branch scored bounding on at admission; hand it
        # back so a stored row carries the same box penalty as a fresh one (crystal
        # route only: the conformer energy has no bounding term and no raw_latents)
        raw = None
        if self.energy_function.is_crystal:
            if traj.dim() != 3 or traj.shape[0] != mol_batch.num_graphs:
                raise RuntimeError(f"replay re-score: stored trajectories {tuple(traj.shape)} do not "
                                   f"pair 1:1 with the {mol_batch.num_graphs} drawn rows; bounding "
                                   f"cannot be scored on the stored terminals")
            raw = traj[:, -1]
        # raw_latents is a CRYSTAL-only keyword: the conformer energies take (mols, temperature)
        # and raised TypeError here on every replay draw, including the force_refresh draw that
        # runs at replay frac 0 -- so a conformer fused stage died within a few steps
        kw = {'raw_latents': raw} if self.energy_function.is_crystal else {}
        log_reward = self.energy_function.prebuilt_sample_to_reward(
            mol_batch, temperature, **kw)  # relies on the energy terms being attached to the graphs!
        # the drawn temperatures ride on the batch: the replay tail re-score
        # (replay_loss_coeffs.resample_last_k) must use THIS draw's T, and
        # condition_samples re-draws a fresh one on every call
        mol_batch.replay_log_T = log_T_tensor.detach()
        # the stored terminal force for these rows, RE-MIXED AT THE CURRENT
        # LAMBDA from the buffer's per-leg column (force_legs; NaN = none
        # recorded), read by replay_loss_coeffs.stored_force_k. A row admitted at
        # one lambda therefore carries the force of the target it is scored
        # against now -- the same lambda the log_reward above was composed at.
        _legs_at = getattr(self.replay_buffer, 'force_legs_at', None)
        _legs = _legs_at(inds) if _legs_at is not None else None
        if _legs is not None:
            from gflownet_losses import remix_force_legs
            mol_batch.replay_force = remix_force_legs(
                _legs.to(self.device), float(getattr(self.energy_function, 'lambda_mix', 1.0)))
        return condition, condition_id, inds, latents, log_reward, mol_batch, traj

    def handle_train_epoch_error(self, e, step_type):
        """
        Single shared OOM recovery path for every VRAM-bound loop (train fwd/bwd/replay/
        fused steps AND eval sampling all call this) -- there's one batch_size and one
        recovery policy, rather than several independently-tuned loops that can OOM at
        different, decorrelated moments. On OOM: zero all grads, free what we can, cut
        batch_size multiplicatively, and start a cooldown (see select_batch_size).
        """
        print(f"Caught error during '{step_type}' step: {str(e)}")
        if not is_cuda_oom(e):
            raise e  # will simply raise error if other or if training on CPU

        print("OOMED!")
        # the traceback's frames hold the failed step's graph; gc cannot free it while they do
        import traceback
        traceback.clear_frames(e.__traceback__)
        # counted BEFORE the step_ind == 0 bail below, and for eval OOMs as well as
        # train ones: this is the record that an allocation failed, not the record of
        # what the controller did about it. Which of the two it was is recoverable from
        # whether batch/oom_ceiling moved on the same step.
        self.batch_oom_events = getattr(self, 'batch_oom_events', 0) + 1
        if step_type not in TRAIN_MODES:   # FIRST, before any early return: see _cut_eval_draw
            return self._cut_eval_draw(step_type)
        # step 0 (train steps only now): the train loop moves on to step 1, where the next OOM cuts
        if self.step_ind == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return

        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=True)
        self.fused_accum_count = 0  # wiped along with the gradients above

        # break reference cycles
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

        # the size that just failed is a hard ceiling for this stage. Clearing the
        # baseline below re-arms the growth walk, and without a remembered ceiling
        # that walk climbs straight back into this same OOM -- prod0810 mipcas_elj
        # ran that sawtooth (6113->10086->OOM->5043->8321->OOM->4160->...) for the
        # rest of the run, burning a step plus a gc/empty_cache cycle each lap.
        #
        # TRAIN STEPS ONLY. This function is the shared recovery path for eval too
        # (eval_bwd, eval_fwd, anchor_refresh), and eval has a different memory
        # profile entirely: eval_num_samples per pass, no gradients.
        # Recording the TRAIN batch as a ceiling because an EVAL pass overflowed
        # installs a stage-lifetime cap that only a stage transition clears, on
        # evidence about a different allocation. Eval OOMs are self-limiting -- their
        # loops cut and retry -- so the cut below still applies to them; only the
        # ceiling is withheld. Gated on protocol.TRAIN_MODES rather than a list of
        # eval names so a new eval call site cannot opt itself in by accident.
        if step_type in TRAIN_MODES:
            oomed_at = self.batch_size
            # the stage's all-time smallest OOM, which the expiry does NOT clear. The
            # ceiling is re-derived from it so that a re-probe -- which climbs from
            # below and therefore re-OOMs a little HIGHER than the original -- cannot
            # ratchet the ceiling upward and forget the smallest size known not to fit.
            prior_min = getattr(self, 'batch_size_oom_min', None)
            self.batch_size_oom_min = (oomed_at if prior_min is None
                                       else min(prior_min, oomed_at))
            prior_ceiling = getattr(self, 'batch_size_oom_ceiling', None)
            self.batch_size_oom_ceiling = (self.batch_size_oom_min if prior_ceiling is None
                                           else min(prior_ceiling, oomed_at))
            # restart the expiry clock on every OOM, whether or not the ceiling
            # moved: a ceiling that keeps being re-confirmed must keep standing.
            self.batch_size_oom_ceiling_at = self.step_ind
            self.batch_size = max(
                1, int(self.batch_size * self.args.oom_batch_shrink_factor))
            self.batch_size_cooldown_until = (self.step_ind
                                              + self.args.oom_cooldown_steps)
            # whatever the sizer measured or concluded was at sizes the new ceiling
            # now bounds -- re-run the ladder under it after the cooldown. Never
            # grow blind: every rung is re-measured before it is held.
            self.batch_sizer = None
            # timings from the pre-cut rung would be scored against the post-cut batch
            if getattr(self, '_recent_step_times', None) is not None:
                self._recent_step_times.clear()
                self._recent_step_work.clear()
            if self.batch_size <= 1:
                raise RuntimeError("Cascading OOM Failure")
            print(f"Reducing batch size to {self.batch_size}")

    def _cut_eval_draw(self, step_type):
        """An OOM in an eval loop (eval_fwd, eval_bwd, anchor_refresh, or any step type outside TRAIN_MODES). Every eval
        loop retries IN PLACE at eval_draw_size(), so termination rests on this method alone: each call either cuts
        the eval draw to a strictly smaller size or raises at a draw of 1 -- a strictly falling positive integer, so a
        retry loop ends after at most log(draw)/log(1/oom_batch_shrink_factor) + 1 OOMs. It runs before any early return
        in handle_train_epoch_error: a step-0 bail there once skipped the cut, and a weights-only TB start (which
        evaluates at step 0) spun its first eval at one draw size for hours (acr_nov25 tb_* arms, 2026-11-27)."""
        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=True)
        self.fused_accum_count = 0  # wiped along with the gradients above
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
        # THE CUT IS TRAIN-ONLY TOO, not just the ceiling. Withholding the
        # ceiling but still cutting left the training batch hostage to an
        # allocation it has no relationship with: on the MLIP routes
        # train_prior makes NO energy call, so MLE can hold thousands of
        # samples, while eval scores eval_num_samples through the MLIP every
        # eval_period steps. Measured on p4_mace_mle (2026-08-21): the ladder
        # climbed 25 -> 400, an eval overflowed, the TRAIN batch was cut to
        # 156, and the cycle repeated for 11 OOM events in 2 h -- the batch
        # oscillating against a peak that training never produces.
        #
        # The existing justification for cutting was that eval OOMs are
        # self-limiting because their own loops cut and retry. That is the
        # reason the cut is unnecessary, not the reason it is safe: the retry
        # already bounds the eval allocation, so the training batch buys
        # nothing by shrinking and pays the whole MLE throughput for it.
        # EVAL SHRINKS ITS OWN DRAW, NOT THE TRAIN BATCH.
        #
        # The train batch must not be hostage to an allocation training never
        # makes: on the MLIP routes train_prior calls no energy function at
        # all, so MLE can hold thousands while eval scores eval_num_samples
        # through the MLIP. Cutting the train batch on an eval overflow made
        # the two compete -- p4_mace_mle (2026-08-21) sawtoothed 25 -> 400 ->
        # 156 for 11 OOM events in two hours.
        #
        # BUT THE CUT CANNOT SIMPLY BE DROPPED. Every eval retry loop
        # (bwd_eval_sampling, fwd_eval_sampling, anchor_refresh) draws at
        # `eval_draw_size()` and retries on OOM; the ONLY thing that makes the
        # retry smaller is this branch. Removing the cut without giving eval
        # its own size spun those loops forever at an unchanged size -- a
        # 100%-GPU hang with no further logging, which is what the first
        # attempt at this shipped and cost eight GPU-hours.
        cur = self.eval_draw_size()
        self.eval_batch_cap = max(1, int(cur * self.args.oom_batch_shrink_factor))
        if cur <= 1:
            raise EvalDrawFloor(
                f"OOM in '{step_type}' at an eval draw of 1 -- the eval loop "
                f"cannot shrink further and would spin here forever")
        print(f"OOM during '{step_type}': eval draw {cur} -> "
              f"{self.eval_batch_cap}; train batch stays {self.batch_size}")
        if not self.eval_draw_size() < cur:   # the termination proof above, enforced
            raise RuntimeError(f"OOM in '{step_type}': the eval draw did not shrink ({cur} -> "
                               f"{self.eval_draw_size()}); its retry loop would spin forever")

    def eval_draw_size(self) -> int:
        """Batch size for EVAL draws, which shrinks independently of training.

        Eval and training have different memory profiles -- eval runs the
        policy over eval_num_samples with no gradients, training runs it with
        them -- and on the MLIP routes they do not even call the same
        code (train_prior makes no energy call). One number for both means the
        cheaper one is capped by the more expensive one.

        Starts at the train batch and only ever falls, so an eval that has found
        a size that fits keeps it rather than rediscovering the ceiling on every
        pass. It is not restored on its own; a stage transition rebuilds it via
        reset_eval_draw_size().
        """
        cap = getattr(self, 'eval_batch_cap', None)
        return self.batch_size if cap is None else min(self.batch_size, cap)

    def reset_eval_draw_size(self):
        """Forget a learned eval cap -- for stage transitions, where the model,
        the batch and the memory profile all change at once."""
        self.eval_batch_cap = None

    def _bwd_eval_draw(self, mol_batch, discretizer):
        """One backward eval rollout from stored rows, at the eval temperature: the row's latent as the terminal
        state, its condition (its own space group and Z' where _stored_groups keeps them), its prebuilt reward and
        the policy's backward trajectory. Shared by bwd_eval_sampling and bwd_heldout_readouts so the two read on
        one footing. Returns (mol_batch, condition_id, flow_states, log_pfs, log_pbs, log_z, gauss_params, log_r),
        log_z the policy's per-row log Z (log_flow at the source)."""
        mol_batch = mol_batch.to(self.gfn_model.device)
        terminal_state = self._batch_latents(mol_batch)
        mol_batch, log_T_tensor, condition, condition_id = self.energy_function.condition_samples(
            mol_batch,
            temperature=torch.ones(mol_batch.num_graphs, dtype=torch.float32,
                                   device=mol_batch.device) * self.args.energy_config.temperature,
            **self._stored_groups(mol_batch))
        log_r = self.energy_function.prebuilt_sample_to_reward(mol_batch, temperature=10 ** log_T_tensor)
        terminal_state = terminal_state.to(self.gfn_model.device)
        condition = condition.to(self.gfn_model.device)
        flow_states, log_pfs, log_pbs, log_flow, gauss_params = self.gfn_model.get_traj_bwd(
            terminal_state, discretizer, condition, mol_batch, return_gauss_params=True)
        return mol_batch, condition_id, flow_states, log_pfs, log_pbs, log_flow[:, 0], gauss_params, log_r

    #: the frozen backward eval lists' seed offset (_eval_panels)
    EVAL_PANEL_SEED = 41

    @staticmethod
    def _row_molecules(batch):
        """[n] long: each row's molecule, by mol_id where init_identifiers has attached it, else numbered by
        identifier in order of first appearance."""
        if hasattr(batch, 'mol_id'):
            return torch.as_tensor(batch.mol_id).reshape(-1).long().cpu()
        table = {}
        return torch.tensor([table.setdefault(str(m), len(table)) for m in batch.identifier], dtype=torch.long)

    def _unbuilt_figures(self):
        """The figures and histogram arrays this trainer does not build: publish_names.UNBUILT_FIGURES on the crystal
        trainer, which does not publish them; none on the INN and conformer trainers, which publish their own."""
        return publish_names.UNBUILT_FIGURES if type(self) is Modeller else frozenset()

    def _frozen_eval_panels(self) -> bool:
        """The backward eval sets read frozen lists cut by the one selection rule (_eval_panels): the crystal trainer
        only. The conformer and INN trainers and the toy routes keep their own eval draws."""
        return type(self) is Modeller and bool(getattr(self.energy_function, 'is_crystal', False))

    def _eval_panels(self):
        """{name: (batch, rows)}: the backward eval lists, cut at the first eval and frozen for the run, so every eval
        scores the same crystals and a held-out list compares with the training list like for like:
          train    prior_dataset: the stored training crystals (on the store route, its load-time panel)
          heldout  prior_heldout_batch: held-out crystals of training molecules, where the prior holds them out
          test     test_mol_dataset: the stored crystals of held-out molecules (test_molecules_path), or, under
                   cfg:test_crystals_path, test_random and test_scaffold (_load_test_crystals)
        Each set goes through eval_panels.panel_rows (molecules with rows in every space group, equal space-group
        shares, a uniform draw over the rows with a finite seed energy, _stored_reward_terms), at most eval_num_samples rows, then all are cut again at the smallest
        list's row count, so the sets carry the same number of rows. A set with no source on this route, or no row
        left, is absent."""
        panels = getattr(self, '_eval_panel_rows', None)
        if panels is not None:
            return panels
        seed = int(self.args.seed) + self.EVAL_PANEL_SEED
        src = {'train': self.prior_dataset.batch, 'heldout': getattr(self, 'prior_heldout_batch', None)}
        crystals = getattr(self, 'test_crystal_batches', None) or {}
        src.update(crystals if crystals else {'test': getattr(getattr(self, 'test_mol_dataset', None), 'batch', None)})
        keyed = {}
        fd = getattr(self.energy_function, 'crystal_coordinates', 'latent') == 'fd'
        for name, batch in src.items():
            if batch is None or int(batch.num_graphs) == 0:
                continue
            scored, ok = batch, None
            if fd and not hasattr(batch, 'fd_state'):   # a conditions file (test_molecules_path): on a copy only, a
                scored = batch.subsample_new_batch(torch.arange(int(batch.num_graphs), device=batch.ptr.device))
                ok = self._attach_fd_reference(scored).reshape(-1).cpu()   # template must not carry the chart row
            seed_e, _ = self._stored_reward_terms(scored)
            if ok is not None:   # a row with no FD chart point has no state to score: never listed
                seed_e = torch.where(ok, seed_e, torch.full_like(seed_e, float('nan')))
            keyed[name] = (seed_e, torch.as_tensor(batch.sg_ind).reshape(-1).long().cpu(), self._row_molecules(batch))
        cap = int(self.args.eval_num_samples)
        sizes = {n: int(eval_panels.panel_rows(e, sg, cap, seed, molecule=m)[0].numel())
                 for n, (e, sg, m) in keyed.items()}
        sizes = {n: v for n, v in sizes.items() if v > 0}
        if 'train' not in sizes:
            raise ValueError("eval lists: no training row passes the list rule (eval_panels.panel_rows: a finite seed "
                             "energy, of a molecule with rows in every space group)")
        m = min(sizes.values())
        panels = {}
        for name in sizes:
            e, sg, mol = keyed[name]
            rows, info = eval_panels.panel_rows(e, sg, m, seed, molecule=mol)
            panels[name] = (src[name], rows)
            print(f"eval list {name}: {info['rows']} of {int(src[name].num_graphs)} rows, {info['per_group']} per space "
                  f"group over {info['groups']} (limited by group {info['limiting_group']}: {info['available']}), "
                  f"mean seed energy {info['mean_energy']:.3g}; frozen for the run",
                  flush=True)
        self._eval_panel_rows = panels
        return panels

    @torch.no_grad()
    def _panel_draws(self, batch, rows, discretizer, name, drop_on_floor):
        """Backward eval rollouts (_bwd_eval_draw) over a frozen list's rows, in chunks of the eval draw, pooled per
        row: the trajectory tensors, log_r, log_Z_learned (one number on an unconditional run), the extra columns and
        condition_id. A row with no FD chart point is left out. On a CUDA OOM the eval draw shrinks
        (handle_train_epoch_error); at a draw of 1, drop_on_floor returns None (the list is dropped this eval), else
        EvalDrawFloor propagates."""
        acc = defaultdict(list)
        fd = getattr(self.energy_function, 'crystal_coordinates', 'latent') == 'fd'
        cpu = lambda t: t.cpu().detach()
        i = 0
        while i < rows.numel():
            chunk = max(1, int(self.eval_draw_size()))
            try:
                sub = batch.subsample_new_batch(rows[i:i + chunk].to(batch.ptr.device))
                ok = None
                if fd and not hasattr(sub, 'fd_state'):
                    ok = self._attach_fd_reference(sub).reshape(-1).cpu()   # on this sub-batch only
                (mol_batch, condition_id, flow_states, log_pfs, log_pbs, log_z, gauss_params,
                 log_r) = self._bwd_eval_draw(sub, discretizer)
            except (RuntimeError, ValueError) as e:
                try:   # re-raises anything but a CUDA OOM; shrinks the eval draw, or raises EvalDrawFloor at 1
                    self.handle_train_epoch_error(e, 'eval_bwd')
                except EvalDrawFloor:
                    if not drop_on_floor:
                        raise
                    print(f"eval list {name}: dropped this eval: OOM at an eval draw of 1", flush=True)
                    return None
                continue
            cols = dict(flow_states=flow_states, log_pfs=log_pfs, log_pbs=log_pbs, log_r=log_r,
                        log_Z_learned=log_z, condition_id=torch.as_tensor(condition_id), **gauss_params,
                        **self._eval_extra_stats(mol_batch))
            for k, v in cols.items():
                v = cpu(torch.as_tensor(v))
                if ok is not None and v.dim() > 0 and v.shape[0] == ok.numel():
                    v = v[ok]
                acc[k].append(v)
            i += chunk
        pooled = {k: torch.cat(v, dim=0) for k, v in acc.items()}
        if pooled and not self.gfn_model.conditional:
            pooled['log_Z_learned'] = torch.mean(pooled['log_Z_learned'])
        return pooled

    @torch.no_grad()
    def bwd_heldout_readouts(self, discretizer):
        """The TB statistics of the two held-out backward eval sets, under the same quick_tb_stats call as the
        training set's (_eval_conditional_stats; the training set's are log_metrics' eval_bwd/):
          eval_bwd_heldout/<stat>   held-out crystals of training molecules (where the prior holds them out)
          eval_bwd_test/<stat>      stored crystals of held-out molecules (test_molecules_path)
          eval_bwd_test_random/<stat>, eval_bwd_test_scaffold/<stat>   the same under cfg:test_crystals_path, split by
                                    the molecules' split label
        each over its frozen list (_eval_panels), with per-row residual
            delta = log_Z + sum log P_F(tau) - log R(x) - sum log P_B(tau | x),   tau ~ P_B(. | x),
        drawn afresh each eval (so the curves carry rollout noise on fixed rows), plus sg<g>/<set>/tb_resid on a run
        over several space groups. log Z is the one the eval centres on (_eval_conditional_stats): a held-out molecule
        is a condition the tracker never saw, so it takes the untrusted fallback or the policy's Z(c) head."""
        if not self._frozen_eval_panels():
            return {}
        panels = self._eval_panels()
        out = {}
        for name, prefix in (('heldout', 'eval_bwd_heldout/'), ('test', 'eval_bwd_test/'),
                             ('test_random', 'eval_bwd_test_random/'), ('test_scaffold', 'eval_bwd_test_scaffold/')):
            if name not in panels:
                continue
            pooled = self._panel_draws(*panels[name], discretizer, name, drop_on_floor=True)
            if not pooled:
                continue
            out.update({f'{prefix}{k}': v for k, v in
                        self._eval_conditional_stats(pooled, self.args.bwd_loss_coeffs).items()})
            out.update(group_split_means(f'{prefix}tb_resid', self._panel_deltas(pooled), pooled['sg_ind'], None,
                                         self.args))
        return out

    @staticmethod
    def _panel_deltas(pooled):
        """[n] per-row TB residual delta = log Z + log P_F - log R - log P_B of pooled backward eval draws."""
        return (pooled['log_Z_learned'].reshape(-1) + pooled['log_pfs'].sum(-1) - pooled['log_r'].reshape(-1)
                - pooled['log_pbs'].sum(-1)).float().flatten()

    @torch.no_grad()
    def bwd_eval_sampling(self, discretizer):
        """The training backward eval set (eval_bwd/, published as eval_bwd_train/): backward eval draws over the
        frozen training list (_eval_panels), pooled per row for log_metrics and the figures. Off the frozen lists
        (_frozen_eval_panels), fresh draws of eval_num_samples training rows (_bwd_eval_sampling_draws).

        Deliberately NO tracker update() here (there used to be a phase-gated one): eval-time backward sampling (fixed
        eval temperature) is a different measurement protocol from the train-step bwd stream that feeds the tracker,
        and mixing protocols inflates the tracker's second moment by the between-stream mean shift, spiking the
        terminal stage's logw_std gate (and the ema_logw sawblade) at every eval. The train-time bwd/replay update()
        calls (phase-gated, in get_gfn_backward_loss) are untouched."""
        if not self._frozen_eval_panels():
            return self._bwd_eval_sampling_draws(discretizer)
        return self._panel_draws(*self._eval_panels()['train'], discretizer, 'train', drop_on_floor=False)

    @torch.no_grad()
    def _bwd_eval_sampling_draws(self, discretizer):
        """bwd_eval_sampling off the frozen lists (a conformer or toy run, which has no seed energies or space
        groups to cut them by): eval_num_samples rows drawn afresh from the training rows at every eval."""
        acc = defaultdict(list)
        samples = 0
        while samples < self.args.eval_num_samples:
            try:
                # the store route's frozen panel of children, in both stages
                if self.bwd_sampling_mode == 'dataset' or getattr(self, 'row_store', None) is not None:
                    mol_batch = next(self.prior_dataset.loader(batch_size=self.eval_draw_size(), mode='graphs'))
                elif self.bwd_sampling_mode == 'prior':
                    mol_batch = next(self.prior_buffer.loader(batch_size=self.eval_draw_size(), mode='graphs'))
                else:
                    assert False

                (mol_batch, condition_id, backward_flow_states, b_log_pfs, b_log_pbs, log_z, b_gauss_params,
                 log_r) = self._bwd_eval_draw(mol_batch, discretizer)

                samples += mol_batch.num_graphs

            except (RuntimeError, ValueError) as e:
                self.handle_train_epoch_error(e, 'eval_bwd')
                continue

            cpu = lambda t: t.cpu().detach()
            acc['flow_states'].append(cpu(backward_flow_states))
            acc['log_pfs'].append(cpu(b_log_pfs))
            acc['log_pbs'].append(cpu(b_log_pbs))
            for k, v in b_gauss_params.items():
                acc[k].append(cpu(v))
            acc['log_r'].append(cpu(log_r))
            acc['log_Z_learned'].append(cpu(log_z))
            for _k, _v in self._eval_extra_stats(mol_batch).items():
                acc[_k].append(cpu(_v))
            acc['condition_id'].append(cpu(condition_id))

        pooled = {k: torch.cat(v, dim=0) for k, v in acc.items()}
        if not self.gfn_model.conditional:
            pooled['log_Z_learned'] = torch.mean(pooled['log_Z_learned'])

        # deliberately NO tracker update() here (there used to be a phase-gated
        # one): same single-protocol principle as fwd_eval_sampling -- eval-time
        # backward sampling (fixed eval temperature) is a different
        # measurement protocol from the train-step bwd stream that feeds the
        # tracker, and mixing protocols inflates the tracker's second moment by
        # the between-stream mean shift, spiking the terminal stage's logw_std gate (and
        # the ema_logw sawblade) at every eval. The train-time bwd/replay
        # update() calls (phase-gated, in get_gfn_backward_loss) are untouched.

        return pooled

    def _eval_conditional_stats(self, stats, coeffs):
        """
        THE ONLY eval-time quick_tb_stats call. All three eval streams --
        'eval_fwd/' (train conditions), 'eval_bwd/', 'eval_test/' (held-out) --
        go through here, differing only in the accumulated tensors and in
        `coeffs` (the direction's *_loss_coeffs, for the Huber clip_beta behind
        tb_resid_clipped / z_grad_worst).

        ONE CALL SITE IS THE POINT, not a tidiness preference. The metric names
        are shared across streams and the dashboard reads them as a set, so any
        argument that changes what a name MEANS -- worst_quantile above all --
        has to be impossible to set on one stream and not another. It was not:
        the two calls this replaced omitted worst_quantile entirely and took
        quick_tb_stats' 0.5 default, while log_test_metrics recomputed the
        train-condition stats at the protocol quantile and overwrote four
        'eval_fwd/' keys on the way out. Which definition reached wandb was
        settled by dict-update order in evaluation(), and (because the overwrite
        only ran when a held-out set was configured) 'eval_fwd/tb_err_worst'
        silently meant the MEDIAN condition on a run with no
        `test_molecules_path` and the upper-tail one on a run with it. A new
        keyword added to one of two parallel calls would have inherited exactly
        the same defect, which is why there is now only one.

        worst_quantile is `conditional_worst_quantile` -- the same value every
        train-step site already passes (_update_rolling, the per-step probe) and
        the same one log_condition_fraction and condition_tracker_figs read, so
        'the worst-case condition' is one convention across the whole run
        rather than a per-call-site accident. Never a bare default here.
        """
        log_pf = stats['log_pfs'].sum(-1)
        log_pb = stats['log_pbs'].sum(-1)
        log_z = stats['log_Z_learned']
        log_r = stats['log_r']
        cid = stats.get('condition_id')
        # CENTRE ON THE Z THE LOSS USES, as _update_rolling does. Under tb_z_source
        # 'persistent' the training residual is u - ema_logw(c), so an eval stream
        # centred on log_Z_learned measured a different quantity from the training
        # stream of the same name: 2026-09-25 on pr2i43we, bwd/tb_err 33.0 against
        # eval_bwd/tb_err 81.7, the latter ~ |bwd_level - log_Z_learned|. Conditions
        # the tracker does not yet trust (below min_visits -- including every held-out
        # condition, which eval never feeds) get what the TB residual gives them: the
        # all-condition level under condition_log_z.untrusted_z 'global', else the head
        # (the one estimator that can generalise to an unseen condition, which is what
        # emp_z_persistent trains it to do).
        tracker = getattr(self, 'condition_log_z', None)
        if (tracker is not None and cid is not None
                and getattr(coeffs, 'tb_z_source', 'learned') == 'persistent'):
            zt, zm = tracker.lookup(cid)
            zt = zt.to(device=log_z.device, dtype=log_z.dtype)
            zm = zm.to(device=log_z.device).bool()
            log_z = tb_z_per_traj(log_z, zt, zm, tracker.untrusted_fallback())
        return quick_tb_stats(log_pf, log_pb, log_z, log_r,
                              clip_beta=getattr(coeffs, 'beta', None),
                              condition_id=cid,
                              worst_quantile=self.args.conditional_worst_quantile,
                              **self._reward_ramp_kwargs(cid))

    @torch.no_grad()
    def log_xcond_metrics(self, eval_discretizer, sample_batch):
        """
        Cross-conditional sharpening: are the per-condition distributions annealing into
        their own shapes, or settling into one shared basin wearing C labels?

        Scores each terminal under EVERY condition and decomposes the resulting density
        matrix (eval/xcond.py carries the derivation). Costs C^2 * per_condition * k
        backward rollouts and NO energy calls -- measured 2026-09-22 at 6400 rollouts in
        1.1 s on a laptop 5080 co-tenant with a live run at chunk_rows 2560; the same work
        in per-column batches took 6.4 s, so chunk_rows is the knob that matters.

        CONDITIONS COME FROM THE CALLER'S BATCH, not a fresh draw. fwd_eval_sampling
        advances the condition cycle, so drawing again here would shift which conditions
        the run trains on next -- a diagnostic that perturbs the run it observes.

        A policy with an exact density (log_density; the NF) scores each cell once with
        eval/xcond.py::cross_condition_delta_exact and ignores k, which may be null; the
        SDE policy needs an even k and raises on k null.

        Runs on evaluations whose step is a multiple of xcond_eval.every_n_evals eval
        periods (eval_cadence_fires); null or 0 is off.
        """
        cfg = getattr(self.args, 'xcond_eval', None)
        if cfg is None or not getattr(cfg, 'enabled', False):
            return {}
        # ON BY DEFAULT, so it must be inert off the conditional route rather than relying
        # on the distinct-condition_id guard below to notice. Same three flags
        # config_invariants.py::conditional_z_settings_are_conditional calls conditional.
        if not any(bool(getattr(self.args, k, False)) for k in
                   ('embedding_conditioning', 'molecule_conditioning', 'vector_conditioning')):
            return {}
        exact = hasattr(self.gfn_model, 'log_density')
        k = getattr(cfg, 'k', 4)
        if not exact and k is None:
            raise ValueError(
                "xcond_eval.k is null, but the SDE policy's cross-condition density is a "
                "k-rollout estimate: set xcond_eval.k to an even integer >= 2 (k null is "
                "accepted only under a policy with an exact density, model.kind nf)")
        if not eval_cadence_fires(self.step_ind, getattr(cfg, 'every_n_evals', None),
                                  getattr(self.args, 'eval_period', None)):
            return {}

        from eval.xcond import cross_condition_delta, cross_condition_delta_exact, xcond_metrics
        C = int(getattr(cfg, 'conditions', 20))
        n = int(getattr(cfg, 'per_condition', 4))
        batch = sample_batch.to(self.device)
        cid = getattr(batch, 'condition_id', None)
        # a square matrix needs C DISTINCT conditions; scoring a repeated condition as two
        # columns would put duplicate columns into the decomposition. The columns are the
        # first row of each of the batch's first C distinct conditions: an eval drawn with
        # replacement from a small condition set (one row per molecule) repeats conditions
        # within its first C rows, which used to skip the pass.
        first = {}
        if cid is not None:
            for i, v in enumerate(cid.reshape(-1).tolist()):
                first.setdefault(v, i)
        if len(first) < C:
            return {'xcond/skipped': 1.0}
        pick = torch.tensor(sorted(first.values())[:C], device=self.device)

        with torch.no_grad():
            cols = batch.subsample_new_batch(pick)
            cond_vec = cols.conditions
            dim = self._batch_latents(cols).shape[1]
            tile = torch.arange(C, device=self.device).repeat_interleave(n)
            states, *_ = self.gfn_model.get_traj_fwd(
                get_gfn_init_state(C * n, dim, self.device), eval_discretizer, None,
                cond_vec[tile], cols.subsample_new_batch(tile))
            chunk_rows = int(getattr(cfg, 'chunk_rows', 2560))
            if exact:
                delta, rep_a, rep_b = cross_condition_delta_exact(
                    self.gfn_model, cols, cond_vec, states[:, -1], chunk_rows=chunk_rows)
            else:
                delta, rep_a, rep_b = cross_condition_delta(
                    self.gfn_model, cols, cond_vec, states[:, -1], eval_discretizer, int(k),
                    chunk_rows=chunk_rows)
        out = xcond_metrics(delta, rep_a, rep_b,
                            worst_quantile=float(self.args.conditional_worst_quantile))
        out['xcond/skipped'] = 0.0
        return out

    #: per panel: (dataset attribute, metric prefix, seed offset)
    ZSG_PANELS = (('mol_dataset', 'zsg/', 13), ('test_mol_dataset', 'zsg_test/', 17))

    def log_zsg_panels(self, eval_discretizer):
        """
        Z(sg) panels on a run over two or more space groups with cfg:zsg_panel.enabled: a FIXED panel of
        zsg_panel.molecules molecules, drawn once (seed + 13) from mol_dataset, one row per distinct mol_id, and a
        second (prefix zsg_test/, seed + 17) from test_mol_dataset when cfg:test_molecules_path is set. Every panel
        molecule is scored in ALL run groups, at the run temperature (a temperature-conditioned run: a log T drawn once
        per molecule) and a Z' drawn once per molecule.

          head (every eval, no energy call): L(m, g) = models/group_draw.py::level_group_logits;
                <prefix>head_p_sg<g>, <prefix>head_level_sg<g>, <prefix>head_entropy_nats (eval/sg_readouts.py::
                head_panel_stats). Needs a conditional policy (its level reads the condition); skipped otherwise.

        Per-group levels live on different FD charts (different cell-coordinate counts and pose normalisation), so
        compare each group's curve over time, not levels across groups; p(g) here is a sampling allocation, not a
        thermodynamic group preference. Prints one captioned line per panel.
        """
        spec = getattr(self, 'zsg_panel_spec', None)
        if spec is None:
            from config_invariants import parse_zsg_panel
            spec = self.zsg_panel_spec = parse_zsg_panel(getattr(self.args, 'zsg_panel', None))
        groups, n_zp = self._condition_group_axes()
        if not spec['enabled'] or len({int(g) for g in groups}) < 2:
            return {}
        out = {}
        for attr, prefix, seed_off in self.ZSG_PANELS:
            dataset = getattr(self, attr, None)
            batch = getattr(dataset, 'batch', None)
            if batch is None or int(batch.num_graphs) == 0:
                continue
            panel = self._zsg_panel(attr, batch, spec['molecules'], seed_off)
            stats = {}
            if getattr(self.gfn_model, 'conditional', False):
                stats.update(head_panel_stats(self._zsg_head_levels(batch, panel, groups), groups, prefix))
            if stats:
                print(panel_line(stats, groups, prefix, int(panel['rows'].numel())), flush=True)
            out.update(stats)
        return out

    def _zsg_panel(self, attr, batch, n_mol, seed_off):
        """The fixed panel of `batch` (cached per dataset attribute): rows [M] (one per distinct mol_id where the
        batch carries mol_id, else distinct rows), and per row the temperature and Z' it is scored at. A function of
        cfg:seed and the dataset alone, so a resume rebuilds the same panel."""
        cache = self.__dict__.setdefault('_zsg_panel_cache', {})
        if attr in cache:
            return cache[attr]
        g = torch.Generator().manual_seed(int(self.args.seed) + int(seed_off))
        n = int(batch.num_graphs)
        mol_id = getattr(batch, 'mol_id', None)
        if mol_id is not None:
            mid = torch.as_tensor(mol_id).reshape(-1).cpu()
            first = {}
            for i, v in enumerate(mid.tolist()):
                first.setdefault(v, i)
            cand = torch.tensor(sorted(first.values()), dtype=torch.long)
        else:
            cand = torch.arange(n)
        rows = cand[torch.randperm(cand.numel(), generator=g)[:int(n_mol)]].sort().values
        ef = self.energy_function
        m = rows.numel()
        if getattr(ef, 'temperature_conditioning', False) and getattr(ef, 'untagged_temperature', None) is None:
            lo, hi = (float(v) for v in ef.log_temperature_range)
            temps = torch.pow(10.0, lo + torch.rand(m, generator=g) * (hi - lo))
        else:   # the store route's temperature-conditioned panel reads at the run's temperature, as every untagged draw
            temps = torch.full((m,), float(getattr(ef, 'untagged_temperature', None) or ef.temperature))
        zps = torch.as_tensor([int(z) for z in getattr(ef, 'z_primes', None) or [1]], dtype=torch.long)
        zp = zps[torch.randint(len(zps), (m,), generator=g)]
        cache[attr] = {'rows': rows, 'temps': temps.float(), 'zp': zp}
        return cache[attr]

    def _zsg_rows(self, batch, panel, sel):
        """The panel rows `sel` (indices into the panel) as a batch on the device, in the standard molecule frame off
        the store route and as stored on it, with their temperatures [n] and Z' [n]."""
        idx = panel['rows'][sel]
        mb = batch.subsample_new_batch(idx.to(batch.ptr.device)).to(self.device)
        if self.row_store is None:
            mb.orient_molecule(mode='standard')
        return mb, panel['temps'][sel].to(self.device), panel['zp'][sel].to(self.device)

    @torch.no_grad()
    def _zsg_head_levels(self, batch, panel, groups):
        """[M, G] float64: the policy's level L(m, g) of each panel molecule under each group."""
        from models.group_draw import level_group_logits
        ef = self.energy_function
        mb, temps, zp = self._zsg_rows(batch, panel, torch.arange(panel['rows'].numel()))

        def condition_of(g):
            mb_g, _, cond, _ = ef.condition_samples(mb.clone(), temperature=temps, sg_inds=torch.full_like(zp, g),
                                                    z_primes=zp)
            return mb_g, cond.to(self.device)
        return level_group_logits(self.gfn_model, condition_of, mb, groups).double().cpu()

    def log_test_metrics(self, eval_discretizer, fwd_stats):
        """
        Conditional generalization check: the same on-policy eval protocol run
        against HELD-OUT conditions (test_molecules_path), logged under
        'eval_test/', against the matching train-condition readings under
        'eval_fwd/'. The generalization gap is the difference between the two
        and is left to the dashboard rather than logged as its own channels.

        Pure measurement. fwd_eval_sampling runs with side_effects=False, so the
        held-out conditions never reach condition_log_z, the anchor buffer, or
        prior-buffer churn, and nothing here feeds a gate, controller or loss.
        """
        n = getattr(self.args, 'test_eval_num_samples', None) or self.args.eval_num_samples
        panel = self._store_heldout_panel(int(n)) if getattr(self, 'row_store', None) is not None else None
        if panel is not None:
            n = panel[0].numel()
        test_stats, test_batch = self.fwd_eval_sampling(self.gfn_model, eval_discretizer,
                                                        override_num_samples=int(n),
                                                        dataset=self.test_mol_dataset,
                                                        side_effects=False,
                                                        **({} if panel is None else {'panel': panel}))
        test_m = self._eval_conditional_stats(test_stats, self.args.fwd_loss_coeffs)

        metrics = {f'eval_test/{k}': v for k, v in test_m.items()}
        # THIS METHOD WRITES NOTHING UNDER 'eval_fwd/'. It used to re-run the
        # train-condition stats and republish four of them, because log_metrics
        # computed those keys at quick_tb_stats' default quantile rather than
        # the protocol's and they were not like-for-like with 'eval_test/'.
        # log_metrics now takes the quantile from the config (see
        # _eval_conditional_stats), so the train-condition series is already
        # correct at its own site, the duplicate pass over the full train eval
        # batch is gone, and the two streams cannot collide on one key.
        #
        # no 'eval_gap/' block either: it was exactly eval_fwd - eval_test on six
        # keys that are both already logged, so the generalization gap is a wandb
        # panel expression rather than six more channels. Read it on the QUANTILE
        # family, not the RMS one -- see module_metrics.md: the two streams pool
        # very different sample counts over very different condition counts, so
        # scatter_err / over_coverage / logw_std_within reach the tail at
        # different rates and their difference is sampling geometry.

        # SAMPLE QUALITY on held-out conditions, pooled and per-condition, the
        # same pair log_thermo_properties publishes at top level for the train
        # conditions. Only the 'reasonable' window transfers: it is an absolute
        # physical bar needing no per-condition reference, whereas the
        # non-thermal family is scored against Emin(c), which side_effects=False
        # never writes for a test condition (its condition_ids are disjoint --
        # init_identifiers mints one registry over distinct identifier strings),
        # so it would have nothing to reference and read a constant 0.
        if test_batch is not None:
            arr = lambda t: t.cpu().detach().numpy()
            is_good = self._reasonable_sample_mask(test_batch)
            metrics['eval_test/Reasonable Sample Fraction'] = is_good.float().mean().item()
            self.log_condition_fraction(metrics, arr, 'Reasonable', is_good,
                                        test_stats.get('condition_id'),
                                        getattr(self.args, 'reasonable_cond_bar', 0.5),
                                        higher_is_worse=False, prefix='eval_test/')
        return metrics

    def vram_ledger(self, tag: str):
        """
        One line of the init-time VRAM ledger: what is LIVE, what the allocator is
        HOLDING, and the difference.

        WHY THE DIFFERENCE IS THE WHOLE POINT. `allocated` is live tensors; `reserved`
        is what the caching allocator took from the driver and -- expandable_segments
        being unsupported here -- does not give back. `reserved - allocated` is free
        cache. That is normally harmless, except that `cuda_memory_fraction` is applied
        as a HARD per-process cap (set_per_process_memory_fraction, __init__), so cache
        the run cannot reuse still counts against the ceiling a training allocation has
        to fit under. Blocks shaped like MLIP supercell neighbour lists are exactly the
        kind a T-step MLP rollout will never ask for.

        Called at each init milestone so the question "do the startup mace evaluations
        give their VRAM back" is ANSWERED BY THE LOG rather than inferred from a batch
        size hours later. Read the ledger down the page: a large `cached` that appears
        at the prior re-analysis and never falls is the leak signature; a large
        `allocated` that appears when the buffers are built is buffer_device: cuda
        doing what it was told, and needs a different fix entirely.
        """
        if not torch.cuda.is_available():
            return
        try:
            alloc = torch.cuda.memory_allocated() / (1024 ** 2)
            res = torch.cuda.memory_reserved() / (1024 ** 2)
            peak = torch.cuda.max_memory_reserved() / (1024 ** 2)
            print(f"vram [{tag:<28}] live {alloc:8.0f} MiB | reserved {res:8.0f} MiB "
                  f"| cached {res - alloc:8.0f} MiB | peak reserved {peak:8.0f} MiB | t {time() - PROCESS_T0:7.0f} s")
            if not hasattr(self, '_vram_ledger'):
                self._vram_ledger = {}
            self._vram_ledger[tag] = (round(alloc), round(res))
        except Exception:
            pass  # a diagnostic must never be able to kill a run

    def vram_metrics(self):
        """The same three numbers as wandb series, so the ledger has a time axis past
        init. `vram/cached_mb` is the actionable one -- see vram_ledger."""
        if not torch.cuda.is_available():
            return {}
        try:
            alloc = torch.cuda.memory_allocated() / (1024 ** 2)
            res = torch.cuda.memory_reserved() / (1024 ** 2)
            return {'vram/live_mb': alloc, 'vram/reserved_mb': res,
                    'vram/cached_mb': res - alloc,
                    'vram/peak_reserved_mb': torch.cuda.max_memory_reserved() / (1024 ** 2),
                    # SEGMENTED peak: reset at the top of every evaluation, so this
                    # is the peak of the TRAIN phase since the last eval rather than
                    # a run-lifetime maximum. A batch sizer's memory constraint is a
                    # train-phase quantity, and eval shares `batch_size` -- so on a
                    # run with eval on, the lifetime peak is frequently the EVAL peak
                    # and using it to bound the training batch bounds the wrong
                    # thing. peak_reserved_mb is kept as-is; nothing that reads it
                    # today changes meaning.
                    'vram/peak_train_mb': self._phase_peak_mb()}
        except Exception:
            return {}

    def _phase_peak_mb(self):
        """Peak reserved MB since the last `reset_peak_memory_stats`, in MB.

        Separate from `vram/peak_reserved_mb` deliberately: that one is a
        run-lifetime high-water mark and several call sites already depend on it
        meaning exactly that (the pre-flight registry, the OOM ceiling report).
        """
        try:
            return torch.cuda.max_memory_reserved() / (1024 ** 2)
        except Exception:
            return 0.0

    def _reset_phase_peak(self):
        """Start a new VRAM phase window. Called at the top of `evaluation`, so a
        train-phase peak is never contaminated by the previous eval's allocation
        burst -- eval draws `eval_num_samples` through the same batch machinery
        and is often the larger of the two."""
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    def record_vram_peak(self):
        """
        Publish this run's peak RESERVED VRAM to the pre-flight registry.

        Reserved, not allocated: reserved is what the caching allocator holds from the
        driver and (with expandable_segments unsupported on this platform) does not
        give back, so it is what a co-tenant would actually find missing.

        Best-effort by construction -- a diagnostic must never be able to kill a
        training run, so every failure path here is swallowed.
        """
        try:
            if not torch.cuda.is_available():
                return
            peak_mb = int(torch.cuda.max_memory_reserved() / (1024 ** 2))
            live_mb = int(torch.cuda.max_memory_allocated() / (1024 ** 2))
            if peak_mb <= 0:
                return
            from gpu_guard import record_peak
            # both: their RATIO says whether co-tenancy needs a genuinely smaller job
            # or merely a lower cuda_memory_fraction. See record_peak's docstring.
            record_peak(self.args, peak_mb, live_mb)
        except Exception:
            pass

    def log_metrics(self, fwd_stats, bwd_stats, sample_batch):

        metrics = {}
        arr = lambda t: t.cpu().detach().numpy()
        val = lambda t: t.cpu().detach().item()

        # cross-branch pooled VarGrad. `pooled_mixed_frac` is the load-bearing
        # one: it is the fraction of pooled rows whose condition is present in
        # BOTH branches' batches, and the term does nothing on the rest. An
        # unaligned draw puts it near 0.19, at which point every downstream
        # reading is diluted five-fold and looks like a weak effect rather than
        # a mostly-absent one.
        metrics.update({'pooled/%s' % k: v
                        for k, v in getattr(self, '_pooled_stats', {}).items()})
        acc = self.__dict__.pop('_pooled_running', None) or {}
        metrics.update({'pooled/%s_avg' % k: total / n for k, (total, n) in acc.items()})
        # the force model on this eval's rollout states (force_agreement_stats); empty without a force term
        metrics.update(getattr(self, '_force_stats', {}))

        """Forward TB Stats"""
        log_r = fwd_stats['log_r']
        log_Z_learned = fwd_stats['log_Z_learned']
        log_T_tensor = fwd_stats['log_T_tensor']
        metrics.update({f'eval_fwd/{k}': v for k, v in
                        self._eval_conditional_stats(fwd_stats, self.args.fwd_loss_coeffs).items()})

        self.log_thermo_properties(arr, fwd_stats, log_T_tensor, log_Z_learned, log_r, metrics, sample_batch, val)

        """Backward TB Stats"""
        # parity / Z diagnostics (shared with fwd) -- same single call site, so
        # 'eval_bwd/tb_err_worst' and 'eval_fwd/tb_err_worst' name the same
        # quantile and the fwd/bwd parity read is a like-for-like one
        metrics.update({f'eval_bwd/{k}': v for k, v in
                        self._eval_conditional_stats(bwd_stats, self.args.bwd_loss_coeffs).items()})
        if 'sg_ind' in bwd_stats:   # the space-group view of the training set's level, as the held-out sets publish
            metrics.update(group_split_means('eval_bwd/tb_resid', self._panel_deltas(bwd_stats), bwd_stats['sg_ind'],
                                             None, self.args))
        bwd_log_pf = bwd_stats['log_pfs'].sum(-1)  # log_dist_stats reads the BWD stream

        def dump_numeric(metrics, prefix, obj):
            """Log the numeric settings behind this eval, but ONLY the ones that
            moved since the last eval (plus everything once, on the first eval,
            to establish the baseline).

            These are settings, not measurements: the energy function's
            constants never change at all within a run, and the loss
            coefficients change only when the protocol swaps stages. Re-logging
            all 68 of them every eval put a wall of flat lines in the run --
            the whole point of having them here is to see the STEP where a
            stage transition retuned something, and a channel that only emits
            on change shows exactly that (wandb holds the last value forward
            between points, so the panels still read correctly)."""
            cache = self._settings_log_cache
            d = obj if isinstance(obj, dict) else vars(obj)
            for k, v in d.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    key = f'{prefix}/{k}'
                    if key not in cache or cache[key] != v:
                        metrics[key] = v
                        cache[key] = v

        dump_numeric(metrics, 'energy_func/', self.energy_function)
        dump_numeric(metrics, 'loss_coeffs/fwd_', self.args.fwd_loss_coeffs)
        dump_numeric(metrics, 'loss_coeffs/bwd_', self.args.bwd_loss_coeffs)
        dump_numeric(metrics, 'loss_coeffs/replay_', self.args.replay_loss_coeffs)
        if type(self) is Modeller:
            self._publish_settings(metrics)

        self.log_dist_stats(bwd_log_pf, metrics, sample_batch)
        self.progress_metrics(metrics, sample_batch)

        "Trajectory Stats"
        for prefix in ['fwd', 'bwd']:
            if prefix == 'fwd':
                stats = fwd_stats
            elif prefix == 'bwd':
                stats = bwd_stats
            metrics[f'{prefix} Mean F Drift'] = stats['means_f'].abs().mean()
            metrics[f'{prefix} Mean B Drift'] = stats['means_b'].abs().mean()
            metrics[f'{prefix} Mean F Var'] = stats['logvars_f'].mean()  # total per-dim variance budget (s^2)
            metrics[f'{prefix} Mean B Var'] = stats['logvars_b'].mean()
            metrics[f'{prefix} Mean F Diag Var'] = stats['diag_logvars_f'].mean()  # private (non-DPLR) diagonal
            metrics[f'{prefix} Mean F Rho'] = stats['rho_f'].mean()  # DPLR correlated variance fraction; 0 when off
            metrics = {k: to_loggable(v) for k, v in metrics.items()}

        res = traj_overlap_report(fwd_stats, bwd_stats)  # torch tensors are fine; auto-converted
        metrics.update({**to_scalars(res)})

        return metrics

    def progress_metrics(self, metrics, sample_batch):
        """Marginal fit, energy-marginal overlap, and the rate-based exit verdict.

        ROUTE-AGNOSTIC BY CONSTRUCTION, and that is why it lives here rather than on the
        conformer subclass where it was first written. Everything it needs comes through
        ``_batch_latents`` -- ``latent_params()`` on a crystal, the torsion state on a
        conformer -- so the same code measures both, and the exit criterion can be validated
        across problems whose convergence times differ by orders of magnitude instead of on
        one molecule at one timescale.

        TARGETS ARE MEASURED, NEVER WRITTEN, which is what makes that portability real: a
        genuine draw of the reference is scored through the identical path, so
        ``w1r/perfect_median`` and ``w1r/perfect_worst`` re-derive themselves on a
        12-dimensional crystal latent (where 2-4 rows are structurally dead, D33) exactly as
        on an 87-column conformer state. The extreme-value statistic in particular calibrates
        very differently between the two, and nothing here needs to know that.

        PUBLISHED, NOT CONSUMED, unless a stage names ``gates/progress_done`` in its exit.
        WRAPPED, because a diagnostic must never take a run down with it.
        """
        import numpy as _np

        from progress_metrics import _PROGRESS_GATE, _column_w1_ratio, progress_gate
        try:
            spec = getattr(self.args, 'progress_gate', None)
            spec = dict(spec.__dict__) if hasattr(spec, '__dict__') else (spec or _PROGRESS_GATE)

            # ABSTENTIONS ARE ANNOUNCED, once per stage. These doors closed
            # silently on every baseline_aug24 C arm for 30k steps: the stage
            # exit named gates/progress_done, this producer declined to run,
            # and nothing anywhere said so -- the arms were structurally unable
            # to transition and the log read as healthy (swallowed-diagnostics
            # doctrine; owner investigation 2026-08-26).
            def abstain(why):
                stage = getattr(getattr(self, 'protocol', None), 'stage', None)
                key = (getattr(stage, 'name', '?'), why)
                seen = getattr(self, '_progress_abstained', None)
                if seen is None:
                    seen = self._progress_abstained = set()
                if key not in seen:
                    seen.add(key)
                    print(f"progress_metrics ABSTAINS ({why}) -- w1r/E gate "
                          f"channels will NOT be published this stage; an exit "
                          f"conditioned on gates/progress_done cannot fire")

            pd = getattr(self, 'prior_dataset', None)
            if pd is None or getattr(pd, 'batch', None) is None:
                return abstain('no prior_dataset batch')

            def host(t):
                if t is None:
                    return None
                return t.detach().cpu().numpy() if torch.is_tensor(t) else _np.asarray(t)

            smp = host(self._batch_latents(sample_batch))
            ref = host(self._batch_latents(pd.batch))
            per = host(getattr(self.energy_function, 'periodic_dims', None))
            if smp is None or smp.ndim != 2:
                return abstain('sample latents unavailable or not 2-D')
            if ref is None:
                return abstain('reference latents unavailable')
            if ref.shape[1] != smp.shape[1]:
                return abstain(f'latent width mismatch: samples {smp.shape[1]} '
                               f'vs reference {ref.shape[1]}')
            per = (_np.zeros(smp.shape[1], dtype=bool) if per is None
                   else _np.asarray(per).astype(bool))
            if not hasattr(self, '_w1_floor_cache'):
                self._w1_floor_cache = {}
            if getattr(self, 'row_store', None) is not None and ref.shape[0] < 4 * smp.shape[0]:
                abstain(f'readout panel of {ref.shape[0]} rows is under 4 x the {smp.shape[0]}-row eval draw')
            metrics.update(_column_w1_ratio(smp, ref, per, cache=self._w1_floor_cache))

            # energy marginal -- a JOINT function of every coordinate, so it sees the
            # correlation failures no 1-D marginal can (a column-shuffled sampler with
            # perfect marginals scores at the floor on w1r and fails here)
            ry = host(getattr(pd, 'y', None))
            sy = host(getattr(sample_batch, self._buffer_y_fn(), None))
            if ry is not None and sy is not None:
                from energies.conformer_eval_metrics import energy_marginal_overlap
                metrics.update(energy_marginal_overlap(
                    _np.asarray(sy).reshape(-1), _np.asarray(ry).reshape(-1),
                    temperature=float(getattr(self.energy_function, 'temperature', 1.0) or 1.0),
                    cache=self._w1_floor_cache))
                # ROUTE-AGNOSTIC energy keys, so the default gate spec names no
                # route-specific metric ('Mean Conformer Energy' does not exist on the
                # crystal route, and a spec that silently matches nothing yields a gate
                # that abstains forever while every seam reports healthy)
                rf = _np.asarray(ry, dtype=float);
                rf = rf[_np.isfinite(rf)]
                sf = _np.asarray(sy, dtype=float);
                sf = sf[_np.isfinite(sf)]
                if rf.size:
                    metrics['E/ref_median'] = float(_np.median(rf))
                if sf.size:
                    metrics['E/sample_median'] = float(_np.median(sf))

            hist = getattr(self, '_progress_history', None)
            if hist is None:
                hist = self._progress_history = {}
            watched = {m['key'] for m in spec.get('metrics', [])}
            watched |= {m['target_key'] for m in spec.get('metrics', []) if m.get('target_key')}
            for m in spec.get('veto_metrics', []):
                watched.add(m['key'])
                if m.get('target_key'):
                    watched.add(m['target_key'])
            for k in watched:
                v = metrics.get(k)
                if v is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if _np.isfinite(fv):
                    hist.setdefault(k, []).append((float(self.step_ind or 0), fv))
                    del hist[k][:-400]
            out = progress_gate(hist, spec, float(self.step_ind or 0))
            metrics.update(out)
            # Through publish_gate, NOT just the metrics dict: the exit trigger
            # resolves 'gates/*' against protocol.ctrl['gates'] and advances its
            # streak only on a fresh ctrl['gate_written'] stamp. Writing the
            # verdict only to wandb left both empty, so a stage gating on
            # gates/progress_done could never exit -- silently, the exact
            # welded-shut failure the exit redesign replaced (observed live on
            # toy_wk2_aug24/sl1ebn35: done=1 published for 1500+ steps, streak 0).
            # Publishing the 0 verdicts matters too: a resumed descent must
            # reset the trigger streak, same as mle_flat.
            if 'gates/progress_done' in out:
                self.protocol.publish_gate('progress_done', out['gates/progress_done'])
        except Exception as ex:
            print(f'progress_metrics skipped: {ex}')

    def log_dist_stats(self, log_pf, metrics, sample_batch):
        std_params = self._batch_latents(sample_batch)
        metrics['Total Var'] = std_params.var(dim=0).mean().cpu().detach().numpy()
        metrics['Total Mean'] = std_params.mean(dim=0).mean().cpu().detach().numpy()
        U, S, Vh = torch.linalg.svd(std_params - std_params.mean(0), full_matrices=False)
        eigvals = S ** 2
        explained_var_ratio = eigvals / eigvals.sum()
        loadings = Vh.T  # shape: (num_features, num_components)
        contrib_per_feature = (loadings ** 2) @ explained_var_ratio  # shape: (num_features,)
        d_eff = (explained_var_ratio ** 2).sum() ** -1
        metrics['Effective Dimension'] = d_eff.item()
        if getattr(self.args, 'repeats',
                   1) > 1:  # legacy global-repeats configs only; repeats now lives per-mode in *_loss_coeffs
            metrics['ess'] = log_ess_frac(log_pf, log_pf, repeats=1)  # only useful with repeats > 1
        sampled = std_params  # forward-sampled latents, already computed above
        n = sampled.shape[0]
        # draw the reference -- and an independent SECOND reference for the null
        # floor -- at the SAME sample count as the sampler, so the raw and null
        # sliced-W estimates share the same finite-sample floor (see below).
        x, _ = next(self.prior_dataset.loader(batch_size=n, mode='tensors'))
        x2, _ = next(self.prior_dataset.loader(batch_size=n, mode='tensors'))
        x = x.to(sampled.device, sampled.dtype)
        x2 = x2.to(sampled.device, sampled.dtype)
        # Debiased sliced-Wasserstein. SW has a positive, distribution-dependent
        # finite-sample floor: two independent N-sample empirical clouds of the
        # SAME distribution sit ~C/sqrt(N) apart, not at 0. We estimate that floor
        # directly on the reference (null = SW(ref, ref')) and subtract it. This is
        # valid exactly where it matters: near convergence sampler ~= ref, so the
        # raw and null floors coincide and cancel; far from convergence the true
        # signal swamps the floor, so the imperfect cancellation is negligible.
        # Both terms use the SAME seeded projections, so projection-level MC noise
        # is correlated between them and partly cancels in the difference too.
        proj_seed = 0
        raw = sliced_wasserstein(
            sampled, x, n_proj=500,
            generator=torch.Generator(device=sampled.device).manual_seed(proj_seed))
        null = sliced_wasserstein(
            x, x2, n_proj=500,
            generator=torch.Generator(device=sampled.device).manual_seed(proj_seed))
        metrics['wass'] = raw  # raw SW, logged for reference; phase1to2 gate uses wass_debiased
        metrics['wass_null'] = null
        metrics['wass_debiased'] = raw - null

        # Same debiased sliced-W, but against the anchor buffer's latent cloud:
        # how far the on-policy distribution sits from the confirmed-good
        # archive. The buffer is split into two disjoint draws (and the sampler
        # subsampled to match) so raw and null share the same finite-sample
        # floor, mirroring the prior-reference construction above.
        anchor_buffer = getattr(self, 'anchor_buffer', None)
        if anchor_buffer is not None and len(anchor_buffer) >= 4:
            ax = anchor_buffer.x.to(sampled.device, sampled.dtype)
            m = min(n, len(ax) // 2)
            perm = torch.randperm(len(ax), device=ax.device)
            a1, a2 = ax[perm[:m]], ax[perm[m:2 * m]]
            sub = sampled if m == n else sampled[torch.randperm(n, device=sampled.device)[:m]]
            raw = sliced_wasserstein(
                sub, a1, n_proj=500,
                generator=torch.Generator(device=sampled.device).manual_seed(proj_seed))
            null = sliced_wasserstein(
                a1, a2, n_proj=500,
                generator=torch.Generator(device=sampled.device).manual_seed(proj_seed))
            metrics['wass_anchor'] = raw
            metrics['wass_anchor_null'] = null
            metrics['wass_anchor_debiased'] = raw - null

    def log_thermo_properties(self, arr, fwd_stats, log_T_tensor, log_Z_learned, log_r, metrics, sample_batch, val):
        # energies. gfn_energy is skipped: it is logged just below as 'Mean
        # Sample Energy' (identical to float precision), and that name says
        # which of the several energies on the batch is the one the loss sees.
        for key in sample_batch.keys():
            if ('energy' in key or 'pot' in key) and key != 'gfn_energy':
                metrics['Mean ' + key] = val(sample_batch[key].mean())

        # the rotational Haar jacobian terms diverge (log) at r -> 0 and theta -> 0/pi
        # (clamped at ~37 nats), so a rare singularity graze moves the batch mean by
        # ~nothing -- the max is the diagnostic. jacob_july24: healthy-window peaks run
        # 0.8-3.5 nats and only hit the cap during an excursion already underway, so a
        # peak in the tens is a symptom to read, not a cause to chase
        for key in ['rot_r_jacobian_energy', 'rot_theta_jacobian_energy']:
            if key in sample_batch.keys():
                metrics['Max ' + key] = val(sample_batch[key].max())

        # physical properties
        self.log_physical_properties(metrics, sample_batch, val, arr)
        # conditions
        metrics['Crystal Mean Log Temperature'] = val(log_T_tensor.mean())
        if 'Crystal Log Temperature' not in self._unbuilt_figures():
            metrics['Crystal Log Temperature'] = arr(log_T_tensor)
        # training metrics
        metrics['Mean Sample Energy'] = val(sample_batch.gfn_energy.mean())
        metrics['Sample Energy'] = arr(sample_batch.gfn_energy.clip(max=50))
        metrics['Mean Sample Reward'] = val(log_r.mean())
        # no 'Sample Reward' histogram: log_r is -energy/T, so it was the
        # 'Sample Energy' histogram mirrored and rescaled, nothing more.
        # 'Empirical log Z' / 'Empirical log Z LB' are likewise gone -- they
        # were bit-identical to eval_fwd/emp_z and eval_fwd/jensen_z, which
        # sit next to the rest of the forward parity block where they belong.
        metrics['log Z learned'] = val(log_Z_learned.mean())
        # 1 = the dead-row table was confirmed against the real crystal build at startup,
        # 0 = the probe could not run and the table is UNVERIFIED for this run,
        # absent = not a crystal problem. See D33.
        _drv = getattr(self, '_dead_rows_verified', None)
        if _drv is not None:
            metrics['dead_rows/probe_verified'] = float(_drv)

        sample_is_good = self._reasonable_sample_mask(sample_batch)
        metrics["Reasonable Sample Fraction"] = sample_is_good.float().mean().item()
        # per space group (a run over several): the reasonable fraction and the forward Jensen estimate mean log w
        # (eval_fwd/jensen_z's definition, utils.quick_tb_stats) over each group's rows
        sg_rows = getattr(sample_batch, 'sg_ind', None)
        if sg_rows is not None:
            metrics.update(group_split_means('Reasonable Sample Fraction', sample_is_good.float(), sg_rows, None,
                                             self.args))
            if all(k in fwd_stats for k in ('log_r', 'log_pfs', 'log_pbs')):
                log_w = (fwd_stats['log_r'].reshape(-1) + fwd_stats['log_pbs'].sum(-1).reshape(-1)
                         - fwd_stats['log_pfs'].sum(-1).reshape(-1))
                metrics.update(group_split_means('eval_fwd/jensen_z', log_w, sg_rows, None, self.args))
            # the head's level over each group's rows, beside its Jensen estimate (a scalar head has one level)
            lz = torch.as_tensor(log_Z_learned).reshape(-1)
            if lz.numel() == torch.as_tensor(sg_rows).numel() and lz.numel() > 1:
                metrics.update(group_split_means('log_Z_learned', lz, sg_rows, None, self.args))

        # ...and the same indicator read PER CONDITION rather than pooled: a
        # batch fraction of 0.5 is a different (much worse) model when half the
        # library is at 0 than when every condition is at 0.5, and only the
        # per-condition view can tell them apart. See per_condition_fraction.
        self.log_condition_fraction(metrics, arr, 'Reasonable', sample_is_good,
                                    fwd_stats.get('condition_id'),
                                    getattr(self.args, 'reasonable_cond_bar', 0.5),
                                    higher_is_worse=False)

        # 'Reasonable Sample Fraction' just above is an ABSOLUTE, hand-set
        # physical window. This is the distribution-relative counterpart: how
        # much of the batch is so far above its own condition's best known
        # energy that no realisable density of states could explain it.
        self.log_nonthermal_tail(arr, fwd_stats, log_T_tensor, log_r, metrics,
                                 sample_batch=sample_batch)

    def _reasonable_sample_mask(self, sample_batch):
        """
        Per-sample 'is this a physically reasonable crystal', the ABSOLUTE
        hand-set window behind 'Reasonable Sample Fraction': bound energy, and a
        packing coefficient in 0.55-0.95.

        Prefers the rescaled `mol_energy` (matches the actual loss scale) over
        the bare energy_function attribute, which is only correct for toy (non
        lj-rescaled) energy functions that never set mol_energy.

        Shared by the train-condition and held-out readings so the two are
        computed by the same code, not by two copies that can drift -- the same
        like-for-like rule _eval_conditional_stats follows for the TB family.
        """
        en_func = self.energy_function.energy_function
        scaled_mol_energy = getattr(sample_batch, 'mol_energy', None)
        if scaled_mol_energy is None:
            scaled_mol_energy = sample_batch[en_func]
        return ((scaled_mol_energy < 0) * (sample_batch.packing_coeff > 0.55)
                * (sample_batch.packing_coeff < 0.95))

    def log_condition_fraction(self, metrics, arr, name, indicator, condition_id,
                               bar, higher_is_worse, prefix=''):
        """
        Publish the per-condition breakdown of a per-sample 0/1 indicator under
        '{prefix}Cond {name} *':

          'Cond {name} Failing Frac'  share of CONDITIONS that fail `bar`
          'Cond {name} Worst'         the conditional_worst_quantile bad tail
                                      across conditions, same convention as
                                      tb_err_worst
          'Cond {name} Spread'        binomial-debiased sd of the per-condition
                                      fraction -- the ONLY key here comparable
                                      across streams (see below)
          'Cond {name} Frac'          histogram of the per-condition fractions
          'Cond {name} N'             conditions scored -- divide the batch by
                                      it before trusting any of the above
                                      (per_condition_fraction: at 1 sample per
                                      condition the family degenerates to the
                                      pooled fraction)
          'Cond {name} Bar'           the bar itself, on change only

        `prefix` namespaces the SERIES ('eval_test/' for the held-out stream).
        The bar is deliberately NOT prefixed: it is a property of the metric
        family, not of the stream reading against it, so every prefix scores
        against one series and _log_setting's cache makes the second writer a
        no-op rather than a duplicate channel.

        CROSS-STREAM COMPARISONS GO ON 'Spread', not 'Failing Frac'. The two
        streams do not draw the same samples per condition (cond_aug11: 10000
        over ~900 train conditions vs 2000 over ~100 held-out ones, so n_c ~ 11
        against ~20), and 'Failing Frac' is biased by n_c -- binomial smearing
        pushes conditions across the bar, always toward that stream's own pooled
        fraction, so two identically-good streams report different numbers.
        'Spread' subtracts that noise and is unbiased at any n_c; the LEVEL
        comparison is already carried by the pooled fractions, which are batch
        means and so have no n_c dependence at all. 'Failing Frac' / 'Worst' /
        'Frac' stay WITHIN-stream readings: n_c is fixed for a given stream, so
        their trends over a run are clean.

        The whole family is ABSENT -- never nan, never 0 -- on unconditional
        runs, on a batch with fewer than 2 conditions, and when the bar is set
        to null. `bar` is a threshold on the per-condition fraction, not on the
        indicator; `higher_is_worse` says which side of it fails.
        """
        stats = per_condition_fraction(indicator, condition_id, bar,
                                       worst_quantile=self.args.conditional_worst_quantile,
                                       higher_is_worse=higher_is_worse)
        if stats is None:
            return
        metrics[f'{prefix}Cond {name} Failing Frac'] = stats['failing_frac']
        metrics[f'{prefix}Cond {name} Worst'] = stats['worst']
        if 'Cond Frac' not in self._unbuilt_figures():
            metrics[f'{prefix}Cond {name} Frac'] = arr(stats['per_condition'])
        metrics[f'{prefix}Cond {name} N'] = stats['n_conditions']
        if stats['spread'] is not None:  # absent, not 0, when every group is a singleton
            metrics[f'{prefix}Cond {name} Spread'] = stats['spread']
        self._log_setting(metrics, f'Cond {name} Bar', float(bar))

    #: energy-function attributes that are per-window counters or the live batch, not settings
    _ENERGY_FUNC_NOT_SETTINGS = frozenset({'energy_calls', 'energy_samples', 'energy_seconds', 'implausible_rows',
                                           'mlip_guarded_rows', 'mlip_contact_rows', 'num_sample', 'batch_size'})

    def _publish_settings(self, metrics):
        """The settings the eval's `dump_numeric` puts in `metrics`, routed off the history stream
        (publish_names drops `energy_func/*` and `loss_coeffs/*` from it), crystal trainer only:
          - energy-function settings -> the run config as `energy_func/<name>`, on the first eval of a leg (load-time
            values such as energy_clip and reward_clip are set by then);
          - the loss coefficients the trainer holds -> the run summary under their `loss_coeffs/` names, each time a
            stage moves one (analysis/checks R2 compares them there with the config's effective values), and
            `dead_rows/probe_verified` beside them;
          - an energy coefficient the current stage anneals (protocol.energy_coeffs) -> `stage/energy_coeff/<name>`
            every eval, the one setting that moves mid-stage."""
        run = wandb.run
        if not getattr(self, '_settings_published', False):
            ef = {f'energy_func/{k[len("energy_func//"):]}': v for k, v in metrics.items()
                  if k.startswith('energy_func//')
                  and k[len('energy_func//'):] not in self._ENERGY_FUNC_NOT_SETTINGS}
            if run is not None and ef:
                run.config.update(ef, allow_val_change=True)
            self._settings_published = True
        held = {k: v for k, v in metrics.items()
                if k.startswith('loss_coeffs/') or k == 'dead_rows/probe_verified'}
        if run is not None and held:
            run.summary.update(held)
        for name in self.protocol.energy_coeffs():
            v = getattr(self.energy_function, name, None)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                metrics[f'stage/energy_coeff/{name}'] = v

    def _log_setting(self, metrics, key, value):
        """
        Emit a SETTING, not a series: logged on the first eval and thereafter
        only when it changes. A reading scored against a bar is uninterpretable
        later without the bar (module_metrics.md S3), but re-logging a constant
        every eval is a flat line that looks like a measurement. wandb holds the
        last value forward, so the panels still read correctly. Same rule
        dump_numeric applies to the energy-function / loss-coefficient blocks.
        """
        if self._settings_log_cache.get(key) != value:
            metrics[key] = value
            self._settings_log_cache[key] = value

    def log_nonthermal_tail(self, arr, fwd_stats, log_T_tensor, log_r, metrics,
                            sample_batch=None):
        """
        The high-energy tail stated DIRECTLY, rather than inferred from mean
        energy, reasonable-sample fraction or an effective temperature.

        Per sample, the reduced excess energy -- its log-Boltzmann deficit
        against the best state known for its own condition:

            u = (E - Emin(c)) / T   ==   log R*(c) - log R

        u is in nats and is already both condition- and temperature-reduced,
        so it pools legitimately across a mixed-condition, mixed-T eval batch
        (unlike a raw energy, and unlike r2 -- module_metrics.md T0).

        HOW BIG IS OBVIOUSLY NON-THERMAL? Under any Boltzmann target, drawing a
        state u nats up costs e^-u, and the only thing that can pay for it is
        the number of states available up there:

            P(u > u*) = int_{u>u*} g(E) e^-E/T dE / Z  <=  (V_acc / V_ref) e^-u*

        so log P <= S - u*, where S = log(V_acc / V_ref) is the ENTROPY BUDGET
        -- the log-ratio of accessible configuration volume to that of the
        reference low-energy region. The latents live in a bounded box, so S is
        finite and extensive in the latent dimension:

            u* = data_ndim * nonthermal_entropy_per_dim

        with s = nonthermal_entropy_per_dim the per-axis budget in nats. Two
        equivalent readings of the default s = 4 (u* = 48 at data_ndim 12): as a
        pure entropy budget it grants the reference region as little as e^-4 ~
        1.8% of each axis; or, taking anchor_buffer's dup_cutoff (5% of an axis)
        as the reference size instead, S = 12*log(1/0.05) = 36 and the remaining
        12 nats are rarity margin, e^-12 ~ 1 draw in 1.6e5. Either way it is a
        conservative bar, which is what 'obviously' requires.

        `Nonthermal Fraction` is then the fraction of the batch that NO density
        of states this problem could have is able to explain -- a strictly
        stronger claim than 'high energy'. At elj/T=2.5 with data_ndim 12 and
        s=4, u* = 48 nats = 120 kJ/mol above Emin(c), well past anchor_buffer's
        thin_energy_window (50 kJ/mol, 'hopeless under any reweighting').

        The threshold is one bar on a distribution, so the tail's SHAPE is
        logged next to it: a fraction that is 0 while P99 climbs is a tail
        growing under the bar, which is the same event seen earlier.

        Emin(c) is the running per-condition record from condition_log_z, which
        fwd_eval_sampling has already updated with THIS batch, so u >= 0 by
        construction on that path and the metric cannot be flattered by a batch
        that is uniformly bad. The mirror-image weakness: early in a run Emin(c)
        is only as deep as what has been seen, so the tail is UNDER-reported
        until the records mature. Same direction as the other soft spot --
        non-finite energies are patched to 0 upstream (molecular_crystal.py's
        generator_energy), so a numerically blown-up sample reads as mildly
        excited rather than as tail. Both make this a lower bound on the tail;
        neither can manufacture one.

        Conditions with no record yet are excluded and counted in
        `Excess Energy Referenced Fraction`. Off when
        nonthermal_entropy_per_dim is 0 or null.

        EQUIPARTITION VARIANT, alongside and not replacing the above: the same
        u on the same scored rows, against a per-row bar from equipartition_bar
        (Gamma(k_i/2) upper quantile at 1 - nonthermal_equipartition_p, plus
        nonthermal_basin_window_kT), with k_i the row's real degree-of-freedom
        count from row_dof_count -- the carrier row's own width read off
        `sample_batch.state_mask`, else the n_dof above. Publishes
        `Nonthermal Fraction (equipartition)`, its `Cond Nonthermal
        (equipartition) *` family, and `Nonthermal Threshold (equipartition)
        Mean`, the mean bar over the scored rows. Off, additionally, when
        nonthermal_equipartition_p is 0 or null.
        """
        s_per_dim = getattr(self.args, 'nonthermal_entropy_per_dim', 4.0)
        s_per_dim = 0.0 if s_per_dim is None else float(s_per_dim)
        condition_id = fwd_stats.get('condition_id')
        if s_per_dim <= 0 or condition_id is None:
            return
        floor = self._condition_energy_floor(condition_id)
        if floor is None:  # pre-bootstrap: no tracker and no anchors to measure against
            return

        temperature = (10 ** log_T_tensor).detach().cpu().flatten()
        energy = -log_r.detach().cpu().flatten() * temperature
        floor = floor.detach().cpu().flatten().to(energy.dtype)
        seen = torch.isfinite(floor)
        metrics['Excess Energy Referenced Fraction'] = seen.float().mean().item()
        if not bool(seen.any()):
            return

        # clamped at 0: a negative excess means this sample IS the new record
        # for its condition, reachable only on the anchor-buffer fallback path
        # (which this batch has not been folded into). That is not a tail event.
        u = ((energy[seen] - floor[seen]) / temperature[seen]).clamp_min(0.0)
        # Per DEGREE OF FREEDOM, not per state slot: with dead latent rows held out of
        # the SDE (D33) the reachable entropy lives on live_dim dims, so scaling by the
        # full data_ndim would set the threshold too lenient by exactly the dead
        # fraction (12 -> 10 for monoclinic, i.e. 20% too high). Exactly identical for
        # triclinic and for toys, where live_dim == data_ndim, so no existing run or
        # logged threshold moves.
        n_dof = getattr(getattr(self, 'gfn_model', None), 'live_dim', None)
        if n_dof is None:
            n_dof = self.energy_function.data_ndim
        u_star = s_per_dim * float(n_dof)

        metrics['Nonthermal Fraction'] = (u > u_star).float().mean().item()
        # per-CONDITION view of the same bar, over the SAME scored rows: 'which
        # conditions are broken', not 'how much of the batch is'. cid is
        # subsetted by `seen` to match u, whose unreferenced rows were dropped.
        cid_seen = torch.as_tensor(condition_id).detach().cpu().flatten()[seen]
        self.log_condition_fraction(metrics, arr, 'Nonthermal', u > u_star, cid_seen,
                                    getattr(self.args, 'nonthermal_cond_bar', 0.1),
                                    higher_is_worse=True)
        q = torch.quantile(u, torch.tensor([0.5, 0.9, 0.99], dtype=u.dtype))
        if sample_batch is not None and getattr(sample_batch, 'sg_ind', None) is not None:
            sg_seen = torch.as_tensor(sample_batch.sg_ind).detach().reshape(-1).cpu()[seen]
            metrics.update(group_split_means('Excess Energy Nats P50', u, sg_seen, None, self.args, stat='median'))
            metrics.update(group_split_means('Excess Energy Nats Mean', u, sg_seen, None, self.args))
        metrics['Excess Energy Nats Mean'] = u.mean().item()
        metrics['Excess Energy Nats P50'] = q[0].item()
        metrics['Excess Energy Nats P90'] = q[1].item()
        metrics['Excess Energy Nats P99'] = q[2].item()
        metrics['Excess Energy Nats Max'] = u.max().item()
        metrics['Excess Energy Nats'] = arr(torch.log10(1.0 + u))  # log10 hist: u is non-negative and heavy-tailed
        # the same u per degree of freedom of the row's own molecule (row_dof_count):
        # equipartition puts the thermal mean at 1/2 whatever the molecule's size
        k_row = row_dof_count(sample_batch, int(seen.numel()), n_dof)[seen]
        u_dof = u / k_row.to(u.dtype).clamp_min(1.0)
        metrics['Excess Energy Nats Per DoF Mean'] = u_dof.mean().item()
        metrics['Excess Energy Nats Per DoF P50'] = u_dof.median().item()

        # the bar itself, emitted only when it moves: a reading in nats is
        # uninterpretable later without the threshold it was scored against
        # (module_metrics.md S3), but it is a setting, not a series
        self._log_setting(metrics, 'Nonthermal Threshold', u_star)

        # EQUIPARTITION bar, per row (equipartition_bar): the same u, a bar from
        # each row's own degree-of-freedom count rather than the padded width
        p_eq = getattr(self.args, 'nonthermal_equipartition_p', 1e-6)
        if p_eq is None or float(p_eq) <= 0:
            return
        window = getattr(self.args, 'nonthermal_basin_window_kT', 10.0)
        u_star_row = equipartition_bar(k_row, float(p_eq),
                                       0.0 if window is None else float(window)).to(u.dtype)
        hot_eq = u > u_star_row
        metrics['Nonthermal Fraction (equipartition)'] = hot_eq.float().mean().item()
        self.log_condition_fraction(metrics, arr, 'Nonthermal (equipartition)', hot_eq,
                                    cid_seen, getattr(self.args, 'nonthermal_cond_bar', 0.1),
                                    higher_is_worse=True)
        metrics['Nonthermal Threshold (equipartition) Mean'] = u_star_row.mean().item()

    def update_mle_gate(self):
        """
        MLE flatness gate, publishing gates/mle_flat for the warm-start
        stage's exit trigger. Runs at train cadence (every 10 steps) on the
        stages that declare the mle_gate flag.

        Samples the RAW per-step bwd MLE batch loss (self._last_stats, the
        pre-EMA value _update_rolling just computed) every 10 steps into a
        window of mle_gate.window train steps, then least-squares fits the
        slope. Raw batch losses are ~independent across steps -- unlike the
        old 100-step-time-constant EMA input, whose ~0.9 autocorrelation
        needed an AR(1) effective-sample-size correction and forced the
        window out to 1000 steps just to hold ~5 independent samples. On raw
        input, plain OLS standard errors apply and the same confidence fits
        in a ~3x shorter window.

        'Flat' = an EQUIVALENCE test on the descent rate: the upper
        mle_gate.slope_t-sigma bound on the rate (nats per 100 train steps -- the
        RATE needs no per-system normalization; nats are nats) lies below
        mle_gate.min_rate. Deliberately NOT a significance test: 'descent not
        significantly nonzero' also holds when the data is uninformative, so
        a significance gate fires hardest where it knows least (lcmft1z4:
        rate +0.96 nats/100 across a reload transient read as 'flat').
        Bounding the rate makes noise argue AGAINST exiting: an uncertain
        window cannot clear the bound. A RISING MLE (overfitting onset) still
        counts as flat -- the whole interval sits below min_rate -- since
        that's an exit signal, not progress.

        No internal latch or patience any more: the verdict is published
        per-check as gates/mle_flat in {0, 1} and the exit trigger's own
        `patience` does the latching (a resumed descent publishes 0 and
        resets the trigger streak -- the old un-latch-on-descent behavior,
        for free). The window rides in stage_ctrl['gate_state'], so it is
        checkpointed with the trigger streaks it feeds, and a short restored
        window publishes 0 until re-proven -- the old stale-latch guard,
        also for free. Returns loggable metrics.
        """
        metrics = {}
        raw = self._last_stats.get('bwd', {}).get('mle')
        if raw is None or not math.isfinite(raw):
            return metrics
        gs = self.protocol.gate_state('mle')
        # Parameters come from the STAGE that declares the gate, not from args:
        # they shape this stage's exit and nothing else consults them.
        gate = self.protocol.stage.mle_gate
        checks = max(int(gate['window']) // 10, 4)
        window = gs.setdefault('window', [])
        window.append(float(raw))
        del window[:-checks]
        if len(window) < checks:
            self.protocol.publish_gate('mle_flat', 0.0)
            return metrics
        y = np.asarray(window, dtype=float)
        n = len(y)
        x = np.arange(n, dtype=float)
        slope, intercept = np.polyfit(x, y, 1)  # slope per check = per 10 steps
        resid = y - (slope * x + intercept)
        sxx = float(((x - x.mean()) ** 2).sum())
        s2 = float((resid ** 2).sum()) / max(n - 2, 1)
        se = np.sqrt(s2 / sxx) if sxx > 0 and s2 > 0 else 0.0
        rate = -slope * 10.0  # nats per 100 train steps; > 0 = descending = improving
        se_rate = se * 10.0
        rate_hi = rate + float(gate['slope_t']) * se_rate
        flat = rate_hi < float(gate['min_rate'])
        self.protocol.publish_gate('mle_flat', float(flat))
        metrics['mle_gate_rate'] = rate  # nats/100 train steps; > 0 = improving
        metrics['mle_gate_rate_se'] = se_rate
        metrics['mle_gate_rate_hi'] = rate_hi  # the quantity actually tested
        metrics['mle_gate_flat'] = float(flat)
        return metrics

    def observe_hot_lr(self):
        """Feed the stage's drawdown sensor. REPORT-ONLY: returns metrics and
        moves nothing.

        THIS SEAT IS THE CALIBRATION. The thresholds were fitted on the wandb
        history, which is `metric_tracker.snapshot()` sampled on this exact
        10-step clock -- so the sensor reads `metric_tracker.get`, the same
        EMA-smoothed value `snapshot` emits, from the same tick. Two nearby
        alternatives are both wrong:

          * `self._last_stats[branch][name]` is the RAW pre-EMA statistic, which
            `update_mle_gate` two methods down deliberately reads -- that gate
            fits a slope and needs independent samples, while a level comparison
            does not. At alpha = 1 - exp(-10/100) = 0.0952 the raw value is
            ~10.5x more responsive, so on raw input every threshold is wrong in
            the unsafe direction and the sensor's noise analysis is void.
          * calling `snapshot(changed_only=True)` here would DRAIN `changed_keys`
            and silently delete those channels from the wandb row -- it has
            exactly one caller for that reason.

        The reading is returned straight into the metrics dict and NOT put back
        through `metric_tracker`, which would EMA a statistic that is already
        computed over an EMA.
        """
        spec = self.protocol.stage.hot_lr_sensor
        if spec is None:
            self._hot_lr = None
            return {}
        stage_name = self.protocol.stage.name
        sensor = getattr(self, '_hot_lr', None)
        if sensor is None or sensor.stage != stage_name:
            # PER STAGE, AND REBUILT ON A CHANGE. A window carrying the previous
            # stage's rows has a floor from another regime -- and on this
            # protocol `fwd/scatter_err` is not even written during
            # `train_prior`, which is bwd-only.
            from energy_sampling.lr_hot_sensor import HotSensor
            sensor = self._hot_lr = HotSensor(
                spec, stage_name, tracker_period=self.metric_tracker.period)
        direction, _, name = sensor.channel.partition('/')
        verdict = sensor.observe(self.step_ind,
                                 self.metric_tracker.get(direction, name),
                                 self.metric_tracker.written_step(direction, name))
        if verdict.get('fired'):
            print(f"hot_lr [{stage_name}]: FIRED at step {self.step_ind} -- "
                  f"{sensor.channel} at {verdict['value']:.6g} against a floor of "
                  f"{verdict['floor']:.6g}, drawdown {verdict['drawdown']:.4g} over "
                  f"a bar of {sensor.above:g}."
                  + (" REPORT ONLY: no learning rate has moved, and this says "
                     "the run is destabilising, not that the LR caused it."
                     if sensor.action != 'fire' else ''))
            # ACTION 'fire' (owner review 2026-08-26): route into the SAME
            # unified fire response as a bar fire -- rewind to the phase-correct
            # fresh 'best' + cut, via fire_loss_spike (whose reload seam calls
            # on_divergence exactly once, post-restore). This is the reviewed
            # code change the sensor's report-only doctrine required; with
            # rewinds cheap and best-targeting phase-aware, a false positive
            # costs ~50 steps. The sensor's window is DROPPED after the rewind
            # -- its trailing rows describe the excursion the restore just
            # erased, and re-reading them would re-fire every tick until the
            # reload budget aborted the run. The controller's fire cooldown is
            # shared so a bar fire and a sensor fire cannot double-respond to
            # one incident.
            if sensor.action == 'fire':
                c = self.lr_controller
                if self.step_ind >= int(getattr(c, '_fire_cooldown_until', 0)):
                    cooldown = int(c._cfg('fire_cooldown_steps', 100))
                    c._moderate_fires += 1
                    c._fire_cooldown_until = self.step_ind + cooldown
                    print(f"hot_lr [{stage_name}]: ACTION fire -- rewinding to "
                          f"the freshest same-stage checkpoint and cutting the "
                          f"rate (cooldown {cooldown}).")
                    out = sensor.report()
                    sensor.reset()
                    self.fire_loss_spike()
                    return out
        return sensor.report()

    def _merge_metrics(self, metrics, new, source):
        """
        dict.update() that REFUSES to overwrite. Two writers reaching the same
        metric key is not a merge, it is a disagreement about what that channel
        means, and plain update() resolves it by call order -- silently, and in
        favour of whichever function happens to run last.

        This is not hypothetical. log_metrics and log_test_metrics both wrote
        eval_fwd/{logw_std_within, cond_tb_err, tb_err_worst, z_grad_worst} with
        different worst_quantile values; the held-out call ran second and won,
        so a knob nobody had set on the eval path decided the meaning of four
        published series (see _eval_conditional_stats). The values were close
        enough to look like the same series and it went unnoticed until a
        cross-stream audit. This assertion would have fired on the first eval.

        HARD FAILURE, not a warning. Evals run every eval_period from the start,
        so a genuine collision kills the run in minutes rather than corrupting
        a week of logging, and a warning on a channel nobody is reading yet is
        the same class of defect as the bug it is meant to catch. The message
        carries both values because 'which one won' is the actual question.

        Not a licence to share a key deliberately: settings emitted from more
        than one stream go through _log_setting, whose cache makes the second
        writer a no-op, so they never reach here as duplicates.
        """
        dup = sorted(set(new) & set(metrics))
        assert not dup, (
                f"metric key collision merging {source}: {len(dup)} key(s) already "
                f"written by an earlier writer this eval. Give one of the two "
                f"streams its own namespace -- do NOT let update() order decide. "
                + "; ".join(f"{k!r} kept={metrics[k]!r} incoming={new[k]!r}"
                            for k in dup[:8])
                + (f" (+{len(dup) - 8} more)" if len(dup) > 8 else ""))
        metrics.update(new)
        return metrics

    @torch.no_grad()
    def density_readouts(self, n_rows: int = 4096, chunk: int = 1024):
        """_density_readouts with an out-of-memory fallback: on a CUDA OOM the cache is emptied and the whole readout
        is redone at half the chunk (the rows are fixed, so the numbers do not depend on the chunk), down to 32 rows;
        the smaller chunk is kept for later evals. The training step's batch sizer can leave less free memory than a
        1024-row chunk of the split atom encoder needs (2026-11-17: an augmented-MLE smoke crashed here at batch 40)."""
        chunk = min(chunk, int(getattr(self, '_readout_chunk', chunk)))
        while True:
            try:
                return self._density_readouts(n_rows, chunk)
            except torch.OutOfMemoryError:
                if chunk <= 32:
                    raise
                torch.cuda.empty_cache()
                chunk //= 2
                self._readout_chunk = chunk
                print(f'density readouts: CUDA out of memory, retrying at chunk {chunk}', flush=True)

    def _density_readouts(self, n_rows: int, chunk: int):
        """-log q of stored crystals under a policy with an exact density (policy.log_density; the NF), mean and P90
        per set. On the crystal trainer (_frozen_eval_panels) the sets are the backward eval sets' frozen lists
        (_eval_panels), the same rows their TB statistics read: eval_bwd/mle the training list,
        eval_bwd/mle_heldout_rows the held-out crystals of training molecules, eval_test/mle the held-out molecules'
        crystals (published as eval_bwd_train/mle, eval_bwd_heldout/mle, eval_bwd_test/mle; publish_names.py).
        Otherwise, under InnModeller's names so the two trainers' curves read alike:
          eval_bwd/mle               the training rows (prior_dataset as loaded and filtered)
          eval_bwd/mle_heldout_rows  a pre-noised prior's held-out anchor groups (training molecules, crystals never
                                     trained on): their gap to eval_bwd/mle is memorisation within a molecule
          eval_bwd/mle_anchors       a pre-noised prior's clean training anchors (its stage 1 trains on children)
          eval_bwd/mle_mol_crystals  the molecules_path crystals (one per training molecule)
          eval_test/mle              the test_molecules_path crystals (molecules never trained on)
        On the store route (Modeller._store_take_rows) the first three are frozen panels cut at load, each capped at
        4 * eval_num_samples rows: eval_bwd/mle reads prior_dataset, the in-window training CHILDREN, and is not the MLE
        draw, which is fresh unfiltered kicks of anchors (Modeller._store_draw); eval_bwd/mle_heldout_rows reads
        prior_heldout_batch, the held-out children; eval_bwd/mle_anchors reads prior_anchor_batch, the in-window
        training anchors, which MLE kicks and never trains on directly.
        Off the frozen lists, each set is read on the same up to n_rows rows at every eval (drawn once, seed + 3),
        through the backward
        draw's own path (the stored latent, the condition built from the row's own space group and Z'). A policy
        without an exact density reports nothing.
        `<key>_ref` is the same -log q against the common reference measure, -log q + log rho, with log rho the
        chart's log reference density (-jacobian_energy / T, the term the reward composes: compute_jacobian on the
        latent chart, fd_log_reference on the FD chart).
        ⚠ NOT YET COMPARABLE ACROSS CHARTS. compute_jacobian is the latent's reference density only up to a constant
        per space group, and the latent box holds k images of each crystal where the FD chart holds one, so a latent
        row's `_ref` sits log k - c(sg) above the FD measure (sg 2: k 4, c -1.355, so latent `_ref` - 2.742 is the
        comparable number; MXtalTools tests/fd/test_gate8_latent.py pins both). Within one chart it ranks runs."""
        policy = self.gfn_model
        if not hasattr(policy, 'log_density'):
            return {}
        if not hasattr(self, '_readout_rows'):
            self._readout_rows = {}
        if self._frozen_eval_panels():   # the backward eval sets' frozen lists, the rows their TB statistics read
            keys = {'train': 'eval_bwd/mle', 'heldout': 'eval_bwd/mle_heldout_rows', 'test': 'eval_test/mle',
                    'test_random': 'eval_bwd_test_random/mle', 'test_scaffold': 'eval_bwd_test_scaffold/mle'}
            sets = {keys[k]: b for k, (b, rows) in self._eval_panels().items()}
            self._readout_rows.update({keys[k]: rows for k, (b, rows) in self._eval_panels().items()})
        else:
            sets = {'eval_bwd/mle': self.prior_dataset.batch,
                    'eval_bwd/mle_heldout_rows': getattr(self, 'prior_heldout_batch', None),
                    'eval_bwd/mle_anchors': getattr(self, 'prior_anchor_batch', None),
                    'eval_bwd/mle_mol_crystals': self.mol_dataset.batch,
                    'eval_test/mle': getattr(getattr(self, 'test_mol_dataset', None), 'batch', None)}
        was_training = policy.training
        policy.eval()
        out = {}
        try:
            for key, batch in sets.items():
                if batch is None or int(batch.num_graphs) == 0:
                    continue
                if key not in self._readout_rows:
                    g = torch.Generator().manual_seed(int(self.args.seed) + 3)
                    n = int(batch.num_graphs)
                    self._readout_rows[key] = torch.randperm(n, generator=g)[:min(n_rows, n)].sort().values
                idx = self._readout_rows[key]
                ef, T = self.energy_function, float(self.args.energy_config.temperature)
                fd = getattr(ef, 'crystal_coordinates', 'latent') == 'fd'
                nll, log_ref, row_sg = [], [], []
                pol_set = getattr(policy, 'settings', {}) or {}
                rot_f, mir_f = bool(pol_set.get('rotate_frames')), bool(pol_set.get('mirror_frames'))
                spread_k = FRAME_SPREAD_K if (rot_f or mir_f) else 0
                framed = ([], [], [])   # the standard-frame -log q, [rows, K] -log q in K frames, the mirrored -log q
                for i in range(0, idx.numel(), chunk):
                    sub = batch.subsample_new_batch(idx[i:i + chunk].to(batch.ptr.device)).to(self.device)
                    if fd and not hasattr(sub, 'fd_state'):
                        self._attach_fd_reference(sub)   # on this sub-batch only: a template must not carry it
                    x = self._batch_latents(sub).to(self.device)
                    if fd:
                        log_ref.append(sub.fd_log_reference.reshape(-1).float().cpu())
                    else:
                        jac, _ = ef.compute_jacobian(sub, torch.full((int(sub.num_graphs),), T, device=self.device))
                        log_ref.append((-jac / T).reshape(-1).float().cpu())
                    sub, _, condition, _ = ef.condition_samples(
                        sub, sg_inds=sub.sg_ind.reshape(-1).long(), z_primes=sub.z_prime.reshape(-1).long())
                    nll.append(-policy.log_density(x, condition, sub).float().flatten().cpu())
                    row_sg.append(sub.sg_ind.reshape(-1).long().cpu())
                    if spread_k and i < FRAME_SPREAD_ROWS:   # model.nf rotate_frames: the same rows in K frames
                        m = min(int(sub.num_graphs), FRAME_SPREAD_ROWS - i)
                        framed[0].append(nll[-1][:m])
                        g = torch.Generator().manual_seed(int(self.args.seed) + 7 + i)
                        if rot_f:
                            q = torch.randn(spread_k, m, 4, generator=g, dtype=torch.float64)
                            q = q / q.norm(dim=-1, keepdim=True)
                        else:
                            q = torch.zeros(spread_k, m, 4, dtype=torch.float64)
                            q[..., 0] = 1.0
                        if mir_f:   # every second frame reflected
                            par = torch.tensor([1.0 if k % 2 == 0 else -1.0 for k in range(spread_k)],
                                               dtype=torch.float64)[:, None, None].expand(spread_k, m, 1)
                            q = torch.cat([q, par], -1)
                        sub_m = sub.subsample_new_batch(torch.arange(m, device=sub.ptr.device))
                        cols = [-policy.log_density(x[:m], condition[:m], sub_m, frames=q[k]).float().flatten().cpu()
                                for k in range(spread_k)]
                        framed[1].append(torch.stack(cols, 1))
                        if mir_f:   # the molecule reflected, no rotation
                            mq = torch.tensor([[1.0, 0.0, 0.0, 0.0, -1.0]], dtype=torch.float64).expand(m, 5)
                            framed[2].append(-policy.log_density(x[:m], condition[:m], sub_m, frames=mq)
                                             .float().flatten().cpu())
                nll, log_ref = torch.cat(nll), torch.cat(log_ref)
                if framed[1]:
                    f_std, f_all = torch.cat(framed[0]), torch.cat(framed[1])
                    out.update(frame_readouts(key, f_std, f_all))
                    if framed[2]:
                        f_mir = torch.cat(framed[2])
                        okm = torch.isfinite(f_mir) & torch.isfinite(f_std)
                        if bool(okm.any()):
                            out[f'{key}_mirror_shift'] = float((f_mir[okm] - f_std[okm]).mean())
                ok = torch.isfinite(nll)
                if bool(ok.any()):
                    out[key] = float(nll[ok].mean())
                    out.update(group_split_means(key, nll, torch.cat(row_sg), ok, self.args))
                    out[f'{key}_p90'] = float(torch.quantile(nll[ok].double(), 0.9))
                    ref = nll + log_ref
                    ok_ref = torch.isfinite(ref)
                    if bool(ok_ref.any()):
                        out[f'{key}_ref'] = float(ref[ok_ref].mean())
                out[f'{key}_nonfinite_frac'] = float((~ok).float().mean())
            out.update(self._kernel_readouts(n_rows, chunk))
            out.update(self._boltzmann_slope_readouts(chunk))
        finally:
            policy.train(was_training)
        out.update(generalisation_gaps(out, self._fresh_gap_source()))
        for key in ('eval_bwd_test_random/mle', 'eval_bwd_test_scaffold/mle'):   # cfg:test_crystals_path's sets
            if key in out and 'eval_bwd/mle' in out:
                out[f'{key}_gap'] = out[key] - out['eval_bwd/mle']
        print(f"density readouts at step {int(getattr(self, 'step_ind', 0))} (-log q, nats, mean over fixed rows): "
              + ', '.join(f"{k} {v:.3f}" for k, v in out.items() if k.count('/') == 1 and k.endswith(
                  ('mle', 'mle_heldout_rows', 'mle_anchors', 'mle_mol_crystals', 'mle_kernel', 'mle_kernel_heldout',
                   'mle_bank', '_ref', '_gap', '_frame_spread', '_frame_shift', '_frame_mean', '_frame_p90', '_mirror_shift'))),
              flush=True)
        return out

    #: the Boltzmann-slope readout (_boltzmann_slope_readouts): its panel's conditions, the stored rows it keeps per
    #: condition, the fewest rows at or below the energy clip a condition needs to enter, and the temperatures it reads
    #: at, as multiples of energy_config.temperature
    BOLTZMANN_PANEL_CONDITIONS = 64
    BOLTZMANN_PANEL_ROWS = 64
    BOLTZMANN_PANEL_MIN_ROWS = 8
    BOLTZMANN_PANEL_SPARE = 8
    BOLTZMANN_T_FACTORS = (1.0, 2.0, 4.0)

    @staticmethod
    def _within_condition_slope(y, u, cid):
        """(slope, r2) of the pooled within-condition least-squares line of y on u: both centred on their condition's
        means, slope = sum(y~ u~) / sum(u~^2) and r2 = 1 - sum((y~ - slope u~)^2) / sum(y~^2). Rows with a non-finite y
        or u are left out; (nan, nan) when no spread in u is left, r2 nan when none in y."""
        y = torch.as_tensor(y).detach().double().flatten().cpu()
        u = torch.as_tensor(u).detach().double().flatten().cpu()
        cid = torch.as_tensor(cid).long().flatten().cpu()
        ok = torch.isfinite(y) & torch.isfinite(u)
        y, u, cid = y[ok], u[ok], cid[ok]
        nan = float('nan')
        if y.numel() < 2:
            return nan, nan
        g = torch.unique(cid, return_inverse=True)[1]
        n = torch.bincount(g).double()
        yt = y - (torch.zeros(n.numel(), dtype=torch.float64).index_add_(0, g, y) / n)[g]
        ut = u - (torch.zeros(n.numel(), dtype=torch.float64).index_add_(0, g, u) / n)[g]
        suu, syy = float((ut * ut).sum()), float((yt * yt).sum())
        if not suu > 0:
            return nan, nan
        b = float((yt * ut).sum()) / suu
        return b, (1.0 - float(((yt - b * ut) ** 2).sum()) / syy) if syy > 0 else nan

    def _boltzmann_slope_panel(self):
        """The fixed panel _boltzmann_slope_readouts reads (False when no condition qualifies yet): dict(x [n, d],
        cid [n], u [n], j [n]) of up to BOLTZMANN_PANEL_ROWS stored anchors and children in each of up to
        BOLTZMANN_PANEL_CONDITIONS conditions (drawn with seed + 11) that hold at least BOLTZMANN_PANEL_MIN_ROWS of them
        at or below the energy clip, from at most BOLTZMANN_PANEL_SPARE x BOLTZMANN_PANEL_ROWS rows per condition. The
        readout keeps the first panel it gets, and the buffer sidecar keeps it for the run's own resume
        (checkpointing.Checkpointer.buffer_state). j is the FD chart's log reference density of the
        row (MolecularCrystal.fd_rows_to_params, no energy call) and u = -T_run (log R - j) the energy its stored log R
        reads (energy units): exact where the clip is the identity and the validity penalties (bounding, reduction)
        vanish, as they do on canonical in-box chart rows."""
        st, ef = self.row_store, self.energy_function
        T = float(self.args.energy_config.temperature)
        hw = st.high_water
        kind = st.kind[:hw]
        live = torch.nonzero((kind == crystal_store.ANCHOR) | (kind == crystal_store.CHILD)).flatten()
        cid_live = st.cid[live].long()
        counts = torch.bincount(cid_live, minlength=int(st.n_cond))
        cand = torch.nonzero(counts >= self.BOLTZMANN_PANEL_MIN_ROWS).flatten()
        g = torch.Generator().manual_seed(int(self.args.seed) + 11)
        # twice the conditions wanted, since the clip can take some below the floor
        chosen = cand[torch.randperm(cand.numel(), generator=g)[:2 * self.BOLTZMANN_PANEL_CONDITIONS]]
        rows = live[torch.isin(cid_live, chosen)]
        if not rows.numel():
            return False
        # at most BOLTZMANN_PANEL_SPARE x the panel's rows per condition (random within it) go on to the template batch
        # and the chart, whatever the store holds per condition
        c = st.cid[rows].long()
        o = torch.randperm(rows.numel(), generator=g)
        o = o[torch.argsort(c[o], stable=True)]
        cs = c[o]
        first = torch.searchsorted(cs, cs, right=False)
        rows = rows[o[(torch.arange(cs.numel()) - first) < self.BOLTZMANN_PANEL_SPARE * self.BOLTZMANN_PANEL_ROWS]]
        rows = rows.sort().values
        x, cid = st.x[rows].float(), st.cid[rows].long()
        mol = st.mol_batch(cid)
        j = ef.fd_rows_to_params(x, mol)[2].detach().double().cpu()
        u = -T * (st.log_r[rows].double() - j)
        clip = getattr(ef, 'energy_clip', None)
        ok = torch.isfinite(u) & torch.isfinite(j) & (u <= float(clip) if clip is not None else True)
        keep = []
        for c in chosen.tolist():
            at = torch.nonzero(ok & (cid == c)).flatten()
            if at.numel() < self.BOLTZMANN_PANEL_MIN_ROWS:
                continue
            keep.append(at[torch.randperm(at.numel(), generator=g)[:self.BOLTZMANN_PANEL_ROWS]].sort().values)
            if len(keep) == self.BOLTZMANN_PANEL_CONDITIONS:
                break
        if not keep:
            return False
        at = torch.cat(keep)
        return dict(x=x[at].clone(), cid=cid[at].clone(), u=u[at].clone(), j=j[at].clone())

    @torch.no_grad()
    def _boltzmann_slope_readouts(self, chunk):
        """Under temperature_conditioning on the store route (FD chart, a policy with an exact density): how Boltzmann
        the policy's temperature input is, on the fixed panel of stored crystals of _boltzmann_slope_panel, with no draw
        and no energy call. At each T = f x energy_config.temperature (f in BOLTZMANN_T_FACTORS) it evaluates
        log q(x | c, T), the condition built with T as condition_samples builds it, and fits y = log q - j on u within
        each condition (_within_condition_slope). A Boltzmann density at T has slope -1 / T, so
        eval_T/boltzmann_slope@T = -slope x T reads 1 for one (0 for a density blind to the energy), and
        eval_T/boltzmann_r2@T is the share of y's within-condition variance the line explains.
        eval_T/boltzmann_t_exponent (_log_log_slope) is the least-squares slope of log(readout) on log T over those
        temperatures: 1 for a policy blind to its temperature input (the readout then grows as T), 0 for one whose
        readout is the same at every T, as a Boltzmann density's is and a density trained to the temperature-first kicks'
        is (cfg:noised_prior.live_temperature_range), whose readout is the within-basin share of the panel's energy
        spread at every T; NaN when a readout is not finite and positive. Empty off that route or without a panel;
        prints one line."""
        ef, policy, st = self.energy_function, self.gfn_model, getattr(self, 'row_store', None)
        if (st is None or not getattr(ef, 'temperature_conditioning', False) or not hasattr(policy, 'log_density')
                or getattr(ef, 'crystal_coordinates', None) != 'fd'):
            return {}
        panel = getattr(self, '_boltzmann_panel', None)
        if panel is None:
            panel = self._boltzmann_slope_panel()
            if panel is False:   # retried at the next evaluation: growth can bring a condition up to the floor
                if not getattr(self, '_boltzmann_panel_wait_shown', False):
                    print(f"Boltzmann slope readout at step {int(getattr(self, 'step_ind', 0))}: off until a "
                          f"condition holds {self.BOLTZMANN_PANEL_MIN_ROWS} stored anchors and children at or below "
                          f"the energy clip (retried at every evaluation)", flush=True)
                    self._boltzmann_panel_wait_shown = True
                return {}
            self._boltzmann_panel = panel
        T_run = float(self.args.energy_config.temperature)
        out, line = {}, []
        n = int(panel['cid'].numel())
        for f in self.BOLTZMANN_T_FACTORS:
            T = f * T_run
            log_q = []
            for i in range(0, n, chunk):
                cid = panel['cid'][i:i + chunk]
                mol = st.mol_batch(cid).to(self.device)
                mol, _, condition, _ = ef.condition_samples(
                    mol, temperature=torch.full((int(cid.numel()),), T, device=self.device),
                    sg_inds=mol.sg_ind.reshape(-1).long(), z_primes=mol.z_prime.reshape(-1).long())
                x = panel['x'][i:i + chunk].to(self.device)
                log_q.append(policy.log_density(x, condition, mol).double().flatten().cpu())
            slope, r2 = self._within_condition_slope(torch.cat(log_q) - panel['j'], panel['u'], panel['cid'])
            out[f'eval_T/boltzmann_slope@{T:g}'] = -slope * T
            out[f'eval_T/boltzmann_r2@{T:g}'] = r2
            line.append(f"T {T:g}: -slope x T {-slope * T:.3f} (r2 {r2:.2f})")
        temps = [f * T_run for f in self.BOLTZMANN_T_FACTORS]
        e = self._log_log_slope(temps, [out[f'eval_T/boltzmann_slope@{T:g}'] for T in temps])
        out['eval_T/boltzmann_t_exponent'] = e
        print(f"Boltzmann slope readout at step {int(getattr(self, 'step_ind', 0))} ({n} stored rows over "
              f"{int(torch.unique(panel['cid']).numel())} conditions; 1 = Boltzmann at T, 0 = blind to the energy): "
              + '; '.join(line) + f"; T exponent {e:.3f} (1 = blind to T, 0 = the same at every T)", flush=True)
        return out

    @staticmethod
    def _log_log_slope(xs, ys):
        """The least-squares slope of log y on log x over the pairs (xs, ys); NaN when a y is not finite and positive,
        or the xs have no spread."""
        if not all(math.isfinite(float(v)) and float(v) > 0 for v in ys):
            return float('nan')
        lx = [math.log(float(v)) for v in xs]
        ly = [math.log(float(v)) for v in ys]
        mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
        sxx = sum((a - mx) ** 2 for a in lx)
        if not sxx > 0:
            return float('nan')
        return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sxx

    #: the fixed yardstick of the kernel readouts: draws of each basin's thermal ellipsoid at the run's temperature
    KERNEL_READOUT_TAU = 1.0

    def _kernel_readouts(self, n_rows, chunk):
        """density_readouts' sets on basin-kernel draws, for a basin-set build (rows carrying basin tags):
          eval_bwd/mle_kernel           fresh draws around the training rows' basins
          eval_bwd/mle_kernel_heldout   fresh draws around the held-out basins (prior_heldout_batch)
          eval_bwd/mle_bank             points of the live kernel's bank (noised_prior.live_bank), what the MLE
                                        draw reads; the bank's current values at fixed slots
        each with `<key>_nonfinite_frac`. density_readouts takes the gaps. The kernel draws are the 'hessian' shape at
        tau KERNEL_READOUT_TAU with the run's live_caps whatever the run's own live kernel (noised_prior.basin_factors,
        basin_draw, factored for the drawn basins only): up to n_rows draws per set, the rows drawn uniformly with
        replacement, drawn once (seed + 5) and read at every eval; draws with no chart point are dropped. -log q only:
        the points are not stored rows, so no reference term."""
        b = self.prior_dataset.batch
        if not hasattr(b, 'basin_p'):
            return {}
        s = getattr(self, '_noised_prior_settings', None) or noised_prior.DEFAULTS
        ef = self.energy_function
        chart = 'fd' if getattr(ef, 'crystal_coordinates', 'latent') == 'fd' else 'latent'
        out = {}
        # the kernel sets draw from each basin's Hessian: a band-set build (kind 'band', no Hessians) has none, so it
        # gets neither set (2026-11-12, the pool8 band sets crashed the first eval here)
        has_hessian = hasattr(b, 'basin_H')
        for key, batch in (('eval_bwd/mle_kernel', b),
                           ('eval_bwd/mle_kernel_heldout', getattr(self, 'prior_heldout_batch', None))):
            if not has_hessian or batch is None or int(batch.num_graphs) == 0:
                continue
            if key not in self._readout_rows:
                g = torch.Generator().manual_seed(int(self.args.seed) + 5)
                rows = torch.randint(int(batch.num_graphs), (n_rows,), generator=g)
                u, inv = torch.unique(rows, return_inverse=True)
                B = self._basin_rows(batch.subsample_new_batch(u.to(batch.ptr.device)), f'density readout {key}')
                L = noised_prior.basin_factors(B['H'], B['live'], s['live_caps'], float(ef.temperature),
                                               self.KERNEL_READOUT_TAU, 'hessian')
                width = int(self._batch_latents(batch.subsample_new_batch(u[:1].to(batch.ptr.device))).shape[1])
                pts, ok = noised_prior.basin_draw(B['p'], B['hand'], L, B['sg'], B['radius'], inv, chart,
                                                  fd_coordinates=getattr(ef, 'fd_coordinates_rows', None),
                                                  redraws=int(s['live_redraws']), width=width, generator=g,
                                                  pack=ef.fd_layout.pack if chart == 'fd' else None)
                self._readout_rows[key] = (rows[ok], pts[ok])
            rows, pts = self._readout_rows[key]
            self._put_nll(out, key, self._nll_at(batch, rows, lambda i, j: pts[i:j], chunk))
        bank = (getattr(self, '_basin', None) or {}).get('bank')
        if bank is not None:
            if 'eval_bwd/mle_bank' not in self._readout_rows:
                g = torch.Generator().manual_seed(int(self.args.seed) + 6)
                self._readout_rows['eval_bwd/mle_bank'] = (torch.randint(bank.shape[0], (n_rows,), generator=g),
                                                           torch.randint(bank.shape[1], (n_rows,), generator=g))
            rows, slots = self._readout_rows['eval_bwd/mle_bank']
            self._put_nll(out, 'eval_bwd/mle_bank', self._nll_at(b, rows, lambda i, j: bank[rows[i:j], slots[i:j]],
                                                                 chunk))
        return out

    def _fresh_gap_source(self):
        """The density readout eval_bwd/mle_fresh_gap subtracts from eval_bwd/mle_kernel, or None: the points the run
        trains on, when they are draws of the readout kernel itself ('hessian', tau KERNEL_READOUT_TAU, the run's
        live_caps), so the gap is memorisation of the draws within the trained basins and nothing else. The live
        kernel's bank under live_kernel 'basin'; the stored rows when live_kernel is off and the run trains on the
        children of a basin-kernel build drawn with that kernel (manifest child_kernel 'basin')."""
        s = getattr(self, '_noised_prior_settings', None)
        if s is None:
            return None
        if s['live_kernel'] == 'basin':
            same = s['live_shape'] == 'hessian' and float(s['live_tau']) == self.KERNEL_READOUT_TAU
            return 'eval_bwd/mle_bank' if same and int(s['live_bank']) > 0 else None
        if s['live_kernel'] is not None:
            return None
        m = getattr(self, '_noised_prior_manifest', None) or {}
        k = m.get('basin_kernel') or {}
        same = (m.get('child_kernel') == 'basin' and k.get('shape') == 'hessian'
                and float(k.get('tau', -1)) == self.KERNEL_READOUT_TAU
                and [float(c) for c in k.get('caps', [])] == [float(c) for c in s['live_caps']])
        return 'eval_bwd/mle' if same and list(s['train_kinds']) == ['child'] else None

    @staticmethod
    def _put_nll(out, key, value):
        """Write _nll_at's (mean, nonfinite share) under key and key_nonfinite_frac."""
        mean, frac = value
        if mean is not None:
            out[key] = mean
        out[f'{key}_nonfinite_frac'] = frac

    def _nll_at(self, batch, rows, points, chunk):
        """(mean -log q in nats over the finite values or None, share of non-finite values) of the policy at chart
        points points(i, j) (rows i..j) conditioned on batch's rows `rows`."""
        ef = self.energy_function
        nll = []
        for i in range(0, rows.numel(), chunk):
            sub = batch.subsample_new_batch(rows[i:i + chunk].to(batch.ptr.device)).to(self.device)
            x = points(i, i + chunk).to(self.device)
            sub, _, condition, _ = ef.condition_samples(
                sub, sg_inds=sub.sg_ind.reshape(-1).long(), z_primes=sub.z_prime.reshape(-1).long())
            nll.append(-self.gfn_model.log_density(x, condition, sub).float().flatten().cpu())
        nll = torch.cat(nll) if nll else torch.zeros(0)
        ok = torch.isfinite(nll)
        frac = float((~ok).float().mean()) if nll.numel() else 1.0
        return (float(nll[ok].mean()) if bool(ok.any()) else None), frac

    def update_heldout_gate(self, metrics):
        """Held-out plateau gate, publishing gates/heldout_flat once per evaluation (cfg heldout_gate,
        parsed by progress_metrics.parse_heldout_gate).

        The source is resolved against this eval's `metrics` (progress_metrics.resolve_heldout_source; `auto`
        takes the first density readout present) and pinned in the stage's gate_state('heldout') at its first
        resolution. Each fresh value goes through progress_metrics.heldout_plateau (trailing median over
        `smooth` evals, 1 when the best smoothed value of the last `evals` improves on the best before them by
        at most `nats`), and the verdict, 0 included, goes through protocol.publish_gate. The state rides
        stage_ctrl, so it is checkpointed and reset at every transition.

        An absent source publishes nothing and prints, once per stage, that an exit on gates/heldout_flat
        cannot fire; the stage's max_steps is then the only bound on such an exit. A non-finite value
        publishes 0 and is not recorded. Returns loggable metrics."""
        spec = getattr(self, 'heldout_gate_spec', None) or parse_heldout_gate(
            getattr(self.args, 'heldout_gate', None))
        gs = self.protocol.gate_state('heldout')
        key = gs.get('source') or resolve_heldout_source(spec['source'], metrics)
        value = metrics.get(key) if key is not None else None
        if value is None:
            stage = getattr(getattr(self.protocol, 'stage', None), 'name', '?')
            why = (f"no density readout ({', '.join(HELDOUT_AUTO_SOURCES)}) in this eval"
                   if spec['source'] == 'auto' and key is None else f'source {key or spec["source"]!r} absent')
            seen = getattr(self, '_heldout_abstained', None)
            if seen is None:
                seen = self._heldout_abstained = set()
            if (stage, why) not in seen:
                seen.add((stage, why))
                print(f"heldout_gate ABSTAINS ({why}) -- gates/heldout_flat will NOT be published this stage; "
                      f"an exit conditioned on gates/heldout_flat cannot fire", flush=True)
            return {}
        gs['source'] = key
        value = float(value)
        if not math.isfinite(value):
            self.protocol.publish_gate('heldout_flat', 0.0)
            return {'heldout_gate/flat': 0.0}
        out = heldout_plateau(gs, value, spec['evals'], spec['nats'], spec['smooth'])
        self.protocol.publish_gate('heldout_flat', out['flat'])
        res = {'heldout_gate/flat': out['flat']}
        if out['smoothed'] is not None:
            res['heldout_gate/smoothed'] = out['smoothed']   # nats, trailing median of the source
        if out['gain'] is not None:
            res['heldout_gate/gain'] = out['gain']           # nats; > 0 = the last `evals` improved on the best before
        return res

    def figs_due(self) -> bool:
        """Whether this evaluation's step is on the figure cadence: `figs_every_n_evals`
        eval periods (eval_cadence_fires). On `conformer_torsions`, whose configs set no
        `figs_every_n_evals`, the step period `figs_period` (0 or absent is off)."""
        from config_invariants import _CONFORMER_ENERGY_FUNCTIONS
        n = getattr(self.args, 'figs_every_n_evals', None)
        if n is None and getattr(self.args, 'energy_function', None) in _CONFORMER_ENERGY_FUNCTIONS:
            period = int(getattr(self.args, 'figs_period', 0) or 0)
            return period > 0 and self.step_ind % period == 0
        return eval_cadence_fires(self.step_ind, n, getattr(self.args, 'eval_period', None))

    def evaluation(self, override_do_figs: bool = False):
        """One evaluation: its readouts (_eval_readouts), then its wrap-up (_eval_wrapup: the Z fill, the stage
        transition, the admissions, the buffer upkeep). Under the weight average (model.kind nf, ema_decay;
        utils.WeightAverage) the readouts read the averaged weights, swapped into gfn_model around _eval_readouts only;
        the raw weights are back (a raise included) before the wrap-up acts on training state or a transition saves."""
        wa = getattr(self, 'weight_avg', None)
        with (wa.swapped(self.gfn_model) if wa is not None else contextlib.nullcontext()):
            readouts = self._eval_readouts(override_do_figs)
        return self._eval_wrapup(*readouts)

    def _eval_readouts(self, override_do_figs: bool = False):
        """The evaluation's sampling, metrics, figures and density readouts: (metrics, fwd_stats, sample_batch,
        fresh_rows) for _eval_wrapup."""
        metrics = {}
        # close the TRAIN-phase VRAM window before eval allocates anything, so
        # vram/peak_train_mb reported on the next 10-step report describes
        # training and not this eval's sampling burst
        metrics['vram/peak_train_phase_mb'] = self._phase_peak_mb()
        self._reset_phase_peak()
        # NB any pending pulled-forward request (stage_ctrl['request_eval'] --
        # set by an exit trigger arming, or stamped into a reloaded
        # pre-transition snapshot) is cleared by protocol.maybe_advance below,
        # which every evaluation reaches regardless of stage.
        # wall clock spent in the train loop since the last eval finished --
        # skipped on the first eval, which has no predecessor to measure from
        if 'eval_step_end' in self.times:
            self.times['inter_eval_start'] = self.times['eval_step_end']
            self.times['inter_eval_end'] = time()
        self.times['eval_step_start'] = time()
        eval_discretizer = get_discretizer(trajectory_T(self.args))

        # override_do_figs (a pulled-forward request_eval) builds AND logs figures off the cadence
        do_figs = self.figs_due() or override_do_figs

        '''sampling and metrics analysis'''
        fwd_stats, sample_batch, fresh_rows, pool_readouts = self._eval_forward_rows(eval_discretizer)
        metrics.update(pool_readouts)
        bwd_stats = self.bwd_eval_sampling(eval_discretizer)
        self._merge_metrics(metrics, self.log_metrics(fwd_stats, bwd_stats, sample_batch),
                            'log_metrics')
        self._merge_metrics(metrics, self.bwd_heldout_readouts(eval_discretizer), 'bwd_heldout_readouts')
        if getattr(self, 'test_mol_dataset', None) is not None:
            self._merge_metrics(metrics, self.log_test_metrics(eval_discretizer, fwd_stats),
                                'log_test_metrics')
        self._merge_metrics(metrics,
                            self.log_xcond_metrics(eval_discretizer, sample_batch),
                            'log_xcond_metrics')
        self._merge_metrics(metrics, self.log_zsg_panels(eval_discretizer), 'log_zsg_panels')

        self.times['eval_figs_start'] = time()
        fig_dict = {}
        if do_figs:
            # backstop on top of eval_figs' per-block guards: nothing in
            # figure land may interrupt a live run
            with fig_guard('eval figure generation'):
                x, y, ref_inds = next(self.prior_dataset.loader(batch_size=10000, mode='tensors', return_inds=True))
                anchor_buffer = getattr(self, 'anchor_buffer', None)
                anchor_latents = (anchor_buffer.x.detach().cpu().numpy()
                                  if anchor_buffer is not None and len(anchor_buffer) > 0 else None)
                fd_layout = getattr(self.energy_function, 'fd_layout', None)
                fd_groups = None
                if fd_layout is not None and fd_layout.sg is None:   # several groups: one figure per group
                    fd_groups = dict(layout=fd_layout,
                                     ref=self.prior_dataset.batch.sg_ind.reshape(-1).cpu()[
                                         torch.as_tensor(ref_inds, dtype=torch.long)],
                                     aux=(anchor_buffer.batch.sg_ind.reshape(-1).cpu()
                                          if anchor_latents is not None else None))
                # always sample from forward policy
                fig_dict, metrics = eval_figs(fwd_stats,
                                              bwd_stats,
                                              sample_batch.cpu(),
                                              x,
                                              self.args.energy_function,
                                              metrics,
                                              temperature_conditioning=self.args.temperature_conditioning,
                                              anchor_latents=anchor_latents,
                                              domain_figs=self._domain_figs,
                                              chart=('fd' if getattr(self.energy_function, 'crystal_coordinates',
                                                                     'latent') == 'fd' else 'latent'),
                                              fd_groups=fd_groups, skip=self._unbuilt_figures())
            if hasattr(self, 'condition_log_z') and 'Condition Tracker Histograms' not in self._unbuilt_figures():
                # cross-sections of the per-condition tracker state -- built
                # purely from its running stats, no sampling / energy calls
                with fig_guard('condition tracker figs'):
                    fig_dict.update(condition_tracker_figs(
                        self.condition_log_z, self.energy_function, self.step_ind,
                        worst_quantile=self.args.conditional_worst_quantile))
        self.times['eval_figs_end'] = time()

        '''logging and wrap up'''
        self.times['eval_wrapup_start'] = time()
        if do_figs:
            with fig_guard('fig filesize adjustment'):
                adjust_fig_filesize(fig_dict)
            metrics.update(fig_dict)

        metrics.update(self.density_readouts())
        return metrics, fwd_stats, sample_batch, fresh_rows

    def _eval_wrapup(self, metrics, fwd_stats, sample_batch, fresh_rows):
        """The evaluation after its readouts, on the raw weights (evaluation): counters, the held-out gate, the eval's
        Z fill, the stage transition (maybe_advance), the eval rows' admission and the buffer upkeep."""
        if int(getattr(self, '_mle_rows_drawn', 0)) > 0:
            # passes of the dataset-mode MLE draw over the fixed training rows (each row, on average, seen this many
            # times); with live_kernel set the rows are kernel centres, not the points trained on
            metrics['data/mle_passes'] = int(self._mle_rows_drawn) / max(
                1, (self.row_store.n_drawable(crystal_store.ANCHOR) if getattr(self, 'row_store', None) is not None
                    else len(self.prior_dataset)))
        chart = getattr(self, '_chart', None)
        if chart is not None and chart['draws']:
            metrics['live_kernel/out_of_box_first_try'] = chart['out'] / chart['draws']
            metrics['live_kernel/kept_centre'] = chart['kept'] / chart['draws']
        physical = getattr(self, '_physical', None)
        if physical is not None and physical['rows']:
            metrics['live_kernel/physical_full_route'] = physical['full_route'] / physical['rows']
            metrics['live_kernel/physical_redrawn'] = physical['redrawn'] / physical['rows']
            metrics['live_kernel/physical_kept_anchor'] = physical['kept'] / physical['rows']
            metrics['live_kernel/physical_rows_without_parent'] = physical['no_parent']
            if 'mle_kept_dropped' in physical:
                metrics['live_kernel/mle_kept_dropped'] = physical['mle_kept_dropped']
        metrics.update(self.update_heldout_gate(metrics))
        metrics.update({
            'Batch Size': self.batch_size,
            # NO LONGER THE SAME NUMBER. Eval draws shrink independently of the
            # train batch (see eval_draw_size), because they have different
            # memory profiles and on the MLIP routes train_prior makes no energy
            # call at all while eval scores every sample through the MLIP.
            # Logged because a train batch of 1000 beside an eval draw of 8 is
            # the whole diagnosis, and reading only the first hides it.
            'batch/eval_draw': float(self.eval_draw_size())})
        self.times['eval_wrapup_end'] = time()
        self.times['eval_step_end'] = time()
        # drained AFTER the two end stamps above, so every pair this eval opened
        # is closed by the time it is read. It used to run before them, which
        # paired THIS eval's eval_step_start with the PREVIOUS eval's
        # eval_step_end -- one garbage point per eval, at minus the inter-eval
        # gap (eval_step_time bottomed at -358 s against a true 9.2 s median,
        # eval_wrapup_time at -363 s), and the real value only arrived on the
        # next train-cadence report. Both now land once, correct, on the eval step.
        metrics.update(drain_elapsed_times(self.times))
        # SHARES OF WALL CLOCK over the cycle from the previous eval's end (or the end of initialization) to this
        # one's: training steps, and this eval. What neither covers is host overhead between steps (reports,
        # checkpoints, data). Clock readings the loop already takes; no device synchronisation.
        _cycle_wall = self.times['eval_step_end'] - getattr(self, '_cycle_start', self.times['eval_step_end'])
        if _cycle_wall > 0:
            metrics['cost/time/train_share'] = getattr(self, '_cycle_train_s', 0.0) / _cycle_wall
            if 'eval_step_time' in metrics:
                metrics['cost/time/eval_share'] = metrics['eval_step_time'] / _cycle_wall
        self._cycle_start, self._cycle_train_s = self.times['eval_step_end'], 0.0

        for key in metrics.keys():  # cleanup before logging
            if isinstance(metrics[key], np.ndarray):
                metrics[key] = loggable_array(metrics[key])
            elif torch.is_tensor(metrics[key]):
                metrics[key] = loggable_array(metrics[key].detach().cpu().numpy())

        # the eval rollout as a Z measurement -- BEFORE maybe_advance, so it
        # lands on the stage that produced it, never on the one being entered
        self._eval_z_fill(fwd_stats)

        # stage-exit check + transition: the trigger's tick-resolvable terms
        # were latched at train cadence; eval/* terms (e.g. eval/wass_debiased)
        # are checked here against the fresh metrics, and the transition --
        # snapshots, coeff switch, optimizer rebuild, LR re-warm, on_enter
        # actions -- executes inside this call. Also clears any pending
        # pulled-forward eval request, whoever set it.
        scored_in_tb = self.protocol.flag('buffers_active')   # the stage that scored these rows
        stage_before = self.protocol.stage
        self.protocol.maybe_advance(metrics)
        if getattr(self, 'row_store', None) is not None:
            if self.protocol.stage is not stage_before and getattr(self, '_eval_pool', None) is not None:
                self._eval_pool.clear()
            if fresh_rows is not None:      # pool rows were admitted when their rollout was scored
                self._admit_eval_rollout(*fresh_rows, drawable=scored_in_tb)
            if getattr(self.args, 'smoke', False):
                self._store_check_currency()
        elif self.protocol.flag('buffers_active'):  # add samples to off-policy buffer
            self._admit_eval_rollout(fwd_stats, sample_batch)

        if hasattr(self, 'anchor_buffer'):
            self.anchor_eval_cycle_count = getattr(self, 'anchor_eval_cycle_count', 0) + 1
            cfg = self.args.buffers.anchor_buffer
            # 0/null MEANS DISABLED. These were bare `%` on a direct attribute
            # read, so 0 was a ZeroDivisionError and a missing key an
            # AttributeError -- both mid-eval, hours into a run, with no
            # load-time refusal. Same `int(getattr(...) or 0)` shape the other
            # cadence knobs use (train.py's archive period, grad-clip refresh).
            # NB anchor_eval_cycle_count is NOT checkpointed, so the modulo
            # PHASE restarts on every resume and every rewind; "every 5th eval"
            # is not what happens across a chained multi-day run.
            thin_every = int(getattr(cfg, 'thin_every_n_evals', 0) or 0)
            refresh_every = int(getattr(cfg, 'refresh_every_n_evals', 0) or 0)
            if thin_every > 0 and self.anchor_eval_cycle_count % thin_every == 0:
                # the anchor currency on both sides: rows store E_anchor
                self.anchor_buffer.thin(
                    self.condition_log_z.best_energy_phys,
                    energy_window=cfg.thin_energy_window,
                    max_size=cfg.max_size,
                )
            if refresh_every > 0 and self.anchor_eval_cycle_count % refresh_every == 0:
                self.refresh_anchor_buffer_surprise()

        metrics.update(self.log_buffer_stats())
        metrics.update(self.log_condition_log_z_stats())

        return metrics

    def _buffer_core_stats(self, buff, prefix, loss_clip_min=0):
        """Length/steps/loss/energy readout shared by prior_buffer and
        replay_buffer -- both are CrystalBuffers scored by select_counts +
        ema_loss. loss_clip_min differs per caller (prior allows slightly
        negative log-loss; replay clips at 0)."""
        metrics = {
            f'{prefix}_length': len(buff),
            f'{prefix}_mean_steps': torch.nanmean(buff.select_counts.float()).item(),
            f'{prefix}_median_steps': torch.nanmedian(buff.select_counts.float()).item(),
            f'{prefix}_mean_loss': torch.nanmean(buff.ema_loss).item(),
            f'{prefix}_median_loss': torch.nanmedian(buff.ema_loss).item(),
            f'{prefix}_step_hist': safe_histogram(buff.select_counts.cpu().numpy()),
        }
        metrics.update(self.energy_stats(prefix, energy=buff.y))
        metrics.update(self.excess_energy_stats(prefix, buff.y, self._buffer_y_baseline(buff)))
        valid_losses = buff.ema_loss[~torch.isnan(buff.ema_loss)].cpu().numpy()
        if len(valid_losses) > 0:
            metrics[f'{prefix}_loss_hist'] = safe_histogram(
                np.clip(np.log10(valid_losses), min=loss_clip_min, max=3))
        return metrics

    def log_buffer_stats(self):
        # report on whatever backward is actually drawing from this stage:
        # the prior_buffer whenever bwd samples 'prior' (churned or -- in the
        # localized stages, buffers_active off -- frozen), the static
        # prior_dataset during the warm-start. Keyed on bwd_sampling_mode,
        # not buffers_active: the flag gates buffer MANAGEMENT, and the
        # localized anchor_seed/z_match variant deliberately draws from a
        # frozen prior_buffer with management paused
        if getattr(self, 'row_store', None) is not None:   # the store reports its own counters below
            buff = None
        elif self.bwd_sampling_mode == 'prior':
            buff = getattr(self, 'prior_buffer', None)
        else:
            buff = getattr(self, 'prior_dataset', None)

        metrics = {}
        if buff is not None:
            metrics.update(self._buffer_core_stats(buff, 'prior_buffer', loss_clip_min=-1))

        # Prior churn decomposed by source, accumulated since the previous eval's
        # drain (manage_prior_buffer runs inside eval, immediately before this) and
        # drained here, so these are per-eval-window rates rather than run totals.
        # Emission needs a prior_buffer to exist, but the drain below is
        # unconditional: a window that produced churn without a live buffer to
        # report it against must not carry stale counts into the next window.
        churn = self.prior_churn
        if hasattr(self, 'prior_buffer'):
            added = churn['from_prior_model'] + churn['from_anchors'] + churn['from_seed']
            # counts emit even when zero: a window with no intake at all is the
            # stall we most want to see, and gating it away would render that as a
            # gap in the series indistinguishable from missing data
            metrics.update({
                'prior_buffer_added': added,
                'prior_buffer_evicted': churn['evicted'],
                # subset of 'evicted': rows that stopped clearing their OWN
                # condition's admission gate because Emin(c) ratcheted down under
                # them, as opposed to loss-quantile evictions made to free
                # headroom. Persistently 0 with expire_max_frac > 0 means Emin(c)
                # has stopped moving, not that the channel is broken
                'prior_buffer_expired': churn['expired'],
                # rows the anchor top-up requested PURELY to satisfy
                # anchor_floor_frac, i.e. beyond what the per-condition shortfall
                # already asked for. 0 means the floor never bound this window
                'prior_buffer_anchor_floor_rows': churn['anchor_floor'],
                'prior_buffer_from_prior_model': churn['from_prior_model'],
                'prior_buffer_from_anchors': churn['from_anchors'],
                'prior_buffer_from_seed': churn['from_seed'],
                # 1 while a prior sampler exists (_has_prior_sampler: the conformer
                # route's InternalPrior), else 0 -- always 0 on the crystal route,
                # whose prior buffer fills from anchors.
                'prior_buffer_has_sampler': float(self._has_prior_sampler()),
                'prior_buffer_turnover': added / max(len(self.prior_buffer), 1),
                # retained key: previously emitted from the standalone
                # last_anchor_topup counter, now sourced from prior_churn so the
                # two can't drift apart
                'anchor_topup_last_n': churn['from_anchors'],
            })
            # the headline diagnostic: share of this window's intake that came from
            # replayed anchors rather than fresh search. -> 1 means the buffer is
            # feeding on its own archive. nan (not 0) when nothing was admitted at
            # all -- the fraction is genuinely undefined there, and 0 would read as
            # "healthy, all fresh"; same nan-means-no-qualifying-samples convention
            # as the under_coverage ramp
            metrics['prior_buffer_anchor_fraction'] = (
                churn['from_anchors'] / added if added > 0 else float('nan'))
            # how much of what the prior model was ASKED to supply passed the
            # admission gate; the shortfall is what anchors backfilled. nan when no
            # draw was requested this window (budget consumed by headroom/eligible
            # -drop caps, source 'anchors', or no prior sampler on this route)
            metrics['prior_buffer_prior_admit_rate'] = (
                churn['from_prior_model'] / churn['budget'] if churn['budget'] > 0 else float('nan'))
        # Shaped anchor tile: the last shaped draw's displacement from x_min, drained
        # so a window with no shaped draw emits nothing rather than repeating a value
        tile_disp = getattr(self, '_anchor_tile_disp', None)
        if tile_disp is not None:
            metrics['anchor_tile/disp_p50'], metrics['anchor_tile/disp_p90'] = tile_disp
            self._anchor_tile_disp = None
        for key in churn:
            churn[key] = 0

        if hasattr(self, 'replay_buffer'):
            metrics.update(self._buffer_core_stats(self.replay_buffer, 'replay_buffer'))
            # resident rows per space group on a run over several (sg<g>/replay_buffer_share; a group with none reads 0)
            if len(self.replay_buffer) > 0:
                metrics.update(buffer_group_share(getattr(self.replay_buffer.batch, 'sg_ind', None),
                                                  self._condition_group_axes()[0], 'replay_buffer_share'))
            # resident HELD-OUT rows: read against replay/val_n to see whether
            # the probe is scoring a sample of the pool or the whole of it
            metrics['replay_buffer_val_rows'] = float(self.replay_buffer.is_val.sum())
            # RESIDENT composition by admission origin, and the composition of
            # the last training draw beside it. Absent on a store with no
            # `origin` column, so nothing appears on a run that predates it --
            # see _origin_fracs. The pair separates two different questions: an
            # eval share here is what the buffer HOLDS, the same share in the
            # draw is what the gradient SAW.
            metrics.update(_origin_fracs(getattr(self.replay_buffer, 'origin', None),
                                         'replay_buffer_origin_frac'))
            metrics.update(getattr(self, '_replay_draw_origin', None) or {})
            replay_age = (self.step_ind - self.replay_buffer.birth_step).float()
            metrics.update({
                'replay_buffer_mean_age': replay_age.mean().item(),
                'replay_buffer_max_age': replay_age.max().item() if replay_age.numel() > 0 else 0.0,
                # WIDTH of the residence distribution, not its centre: this is
                # the quantity that governs how much the policy->buffer->
                # gradient path lowpasses itself, and mean/max say nothing
                # about it. A hard age cap gives a ~uniform age profile, CV
                # ~0.58; the memoryless eviction this buffer now uses gives
                # exponential residence, CV ~1. So ~1 is the healthy reading
                # here, and a drift toward ~0.58 means something has started
                # capping age after all.
                'replay_buffer_age_cv': (
                    (replay_age.std(unbiased=False) / replay_age.mean().clamp(min=1e-6)).item()
                    if replay_age.numel() > 1 else 0.0),
            })
            # LIVE improvement-since-admission, over rows drawn at least once.
            # The expired_delta below only sees rows on their way out; this is
            # the standing population, and it is what says whether the buffer
            # is full of rows still being incorporated (negative) or of
            # unincorporable ones (>= 0). stalled_frac is the acted-on slice of
            # this same distribution.
            live_delta = (self.replay_buffer.ema_loss - self.replay_buffer.birth_loss)
            live_delta = live_delta[(self.replay_buffer.select_counts > 0)
                                    & torch.isfinite(live_delta)]
            if live_delta.numel() > 0:
                metrics['replay_buffer_live_delta_mean'] = live_delta.mean().item()
                metrics['replay_buffer_live_delta_stalled_frac'] = (
                    (live_delta >= 0).float().mean().item())

            # churn accumulated since the previous eval's drain, i.e. one full
            # eval period of train steps; drained here so the counts are a rate
            # per window rather than a run-total
            admitted = self.replay_churn['admitted']
            metrics.update({
                'replay_buffer_admitted': admitted,
                'replay_buffer_evicted': self.replay_churn['evicted'],
                'replay_buffer_turnover': admitted / max(len(self.replay_buffer), 1),
                # candidates hard-excluded by admit_reward_min this window --
                # counted upstream of eligibility over the whole batch, so
                # this is a rate against sampled candidates, not churn_rate
                'replay_buffer_reward_rejected': self.replay_churn['reward_rejected'],
            })
            for key in self.replay_churn:
                self.replay_churn[key] = 0

            # Eviction-cause readouts (see manage_replay_buffer's tally
            # comments). The *_frac keys are shares of everything evicted this
            # window and are the primary diagnostic: under the old hard TTL,
            # age silently did 100% of eviction and that was invisible without
            # this split. backstop = hit the absolute age ceiling, which
            # should stay NEAR ZERO -- a non-trivial share means tau is set
            # too long for the intake rate. hazard = ordinary memoryless
            # turnover and should dominate.
            # expired_* keys describe the hazard cohort: expired_undrawn_frac =
            # evicted without a single draw (wasted slots), expired_delta =
            # mean death-minus-birth |resid| (negative = the live population is
            # being incorporated), expired_draws = draws received.
            coh = self.replay_cohort
            resolved = coh['backstop'] + coh['expired']
            if resolved > 0:
                metrics['replay_buffer_backstop_frac'] = coh['backstop'] / resolved
                metrics['replay_buffer_hazard_frac'] = coh['expired'] / resolved
            if coh['expired'] > 0:
                metrics['replay_buffer_expired_undrawn_frac'] = coh['expired_undrawn'] / coh['expired']
            if coh['expired_delta_n'] > 0:
                metrics['replay_buffer_expired_delta'] = coh['expired_delta_sum'] / coh['expired_delta_n']
            if coh['expired_drawn'] > 0:
                metrics['replay_buffer_expired_draws'] = coh['expired_draws_sum'] / coh['expired_drawn']
            self.replay_cohort = {'backstop': 0,
                                  'expired': 0, 'expired_undrawn': 0,
                                  'expired_drawn': 0, 'expired_draws_sum': 0,
                                  'expired_delta_sum': 0.0, 'expired_delta_n': 0}

        # screen_and_admit_anchors' funnel counts since the last read, drained
        # like the *_last_n counters below. Outside the anchor_buffer block:
        # with seed_source 'generated' the buffer does not exist until the first
        # admission, and a funnel that never admits is the case it reads out
        if hasattr(self, '_anchor_funnel'):
            for key, n in self._anchor_funnel.items():
                metrics[f'anchor_funnel/{key}'] = n
                self._anchor_funnel[key] = 0

        if hasattr(self, 'anchor_buffer'):
            metrics['anchor_buffer_length'] = len(self.anchor_buffer)
            metrics.update(self.energy_stats('anchor_buffer', energy=self.anchor_buffer.energy))
            # "the average anchor sample got XX (energy units) better this
            # window": per-condition mean energy drop since last eval,
            # averaged over conditions present in both snapshots -- see
            # AnchorBuffer.pop_mean_energy_improvement for why it's
            # condition-decomposed rather than a raw whole-buffer mean delta
            anchor_improvement, n_shared = self.anchor_buffer.pop_mean_energy_improvement()
            if anchor_improvement is not None:
                metrics['anchor_buffer_mean_energy_improvement_last_window'] = anchor_improvement
                metrics['anchor_buffer_mean_energy_improvement_n_conditions'] = n_shared
            if len(self.anchor_buffer) > 0:
                # energy above each anchor's own condition's minimum -- absolute
                # energy conflates per-condition offsets (conditions sit on very
                # different energy scales), so this is the spread that actually
                # reflects anchor quality within a condition
                cond_ids = self.anchor_buffer.condition_id
                cond_min = _per_condition_min(cond_ids, self.anchor_buffer.energy, cond_ids)
                rel_energy = (self.anchor_buffer.energy - cond_min).cpu().numpy()
                metrics.update({
                    'anchor_buffer_mean_energy_above_cond_min': float(np.mean(rel_energy)),
                    'anchor_buffer_median_energy_above_cond_min': float(np.median(rel_energy)),
                    'anchor_buffer_max_energy_above_cond_min': float(np.max(rel_energy)),
                    'anchor_buffer_energy_above_cond_min_hist': safe_histogram(rel_energy, num_bins=128),
                })
            # the *_last_n counters accumulate across every admission call in
            # the window (eval batch + prior batch + up to two topups per
            # cycle), so pop-and-reset here: read once, then zero for the next
            # window -- a plain last-call value gets clobbered by whichever
            # call runs last (see screen_and_admit_anchors)
            if hasattr(self, 'last_anchor_confirm_spread'):
                metrics['anchor_confirm_spread_last'] = self.last_anchor_confirm_spread
            if hasattr(self, 'last_anchor_admitted'):
                metrics['anchor_admitted_last_n'] = self.last_anchor_admitted
                self.last_anchor_admitted = 0
            if hasattr(self, 'last_anchor_topup_admitted'):
                metrics['anchor_topup_admitted_last_n'] = self.last_anchor_topup_admitted
                self.last_anchor_topup_admitted = 0
            valid_surprise = self.anchor_buffer.original_surprise[
                ~torch.isnan(self.anchor_buffer.original_surprise)].cpu().numpy()
            if len(valid_surprise) > 0:
                metrics['anchor_original_surprise_hist'] = safe_histogram(valid_surprise, num_bins=128)
            valid_priority = self.anchor_buffer.ema_loss[~torch.isnan(self.anchor_buffer.ema_loss)].cpu().numpy()
            if len(valid_priority) > 0:
                metrics['anchor_replay_priority_hist'] = safe_histogram(valid_priority, num_bins=128)

        if getattr(self, 'row_store', None) is not None:
            metrics.update(self._store_metrics())
        return metrics

    def log_condition_log_z_stats(self):
        """
        Histograms/summary stats over all visited conditions in
        self.condition_log_z: ema_logw (the Jensen lower-bound estimate
        actually fed back into training, see ConditionLogZTracker.lookup),
        ema_log_z_emp (the logmeanexp/empirical estimate), and their gap
        (ema_log_z_emp - ema_logw >= 0 by Jensen's inequality -- large gap
        means high-variance log importance weights for that condition).

        Also drains the tracker's minima-discovery telemetry (see
        ConditionLogZTracker.pop_discovery_stats) -- this is its single
        drain site, on eval cadence: per-window counts/depth of strict
        per-condition best_energy improvements, plus per-training-step
        rate EMAs that sit near 0 when minima have gone static and rise
        with discovery churn. Depth metrics are intensive -- energy units
        per visited condition -- so they don't grow with library size.
        """
        if not hasattr(self, 'condition_log_z'):
            return {}

        tracker = self.condition_log_z
        disc = tracker.pop_discovery_stats(self.step_ind)
        metrics = {
            'condition_minima_improved_last_window': disc['improved'],
            'condition_minima_first_visits_last_window': disc['first_visits'],
            'condition_minima_depth_last_window': disc['depth'],
            'condition_minima_rate_ema': disc['rate_ema'],
            'condition_minima_depth_rate_ema': disc['depth_rate_ema'],
            'condition_minima_improved_total': disc['improved_total'],
            'condition_minima_depth_total': disc['depth_total'],
        }

        valid = ~torch.isnan(tracker.ema_logw)
        if valid.sum() == 0:
            return metrics

        ema_logw = tracker.ema_logw[valid].cpu().numpy()
        ema_log_z_emp = tracker.ema_log_z_emp[valid].cpu().numpy()
        gap = ema_log_z_emp - ema_logw

        # other per-condition tracker fields, already maintained per condition
        # (same cross-sections the Condition Tracker Histograms plotly builds) --
        # surfaced here as native wandb histograms too. The tb_err distribution is
        # what the tb_err_worst gate takes its quantile OF, so this histogram is
        # the gate's own tail made visible: a single blown condition sits out here
        # while the pooled fit reads fine. tb_err/z_grad/z_bias are nan on
        # conditions not yet residual-warm; safe_histogram drops non-finite
        # entries, so no extra masking is needed.
        logw_std = np.sqrt(
            (tracker.ema_logw_sq - tracker.ema_logw ** 2).clamp(min=0.0)[valid].cpu().numpy())
        tb_err = tracker.cond_tb_err[valid].cpu().numpy()
        z_grad = tracker.z_grad_ema[valid].cpu().numpy()
        z_bias = tracker.z_bias_ema[valid].cpu().numpy()
        best_energy = tracker.best_energy[valid].cpu().numpy()
        best_energy = best_energy[np.isfinite(best_energy)]  # inf == visited but no energy yet

        metrics.update({
            'condition_log_z_num_visited': int(valid.sum().item()),
            'condition_log_z_mean_ema_logw': float(np.mean(ema_logw)),
            'condition_log_z_median_ema_logw': float(np.median(ema_logw)),
            'condition_log_z_ema_logw_hist': safe_histogram(ema_logw, num_bins=128),
            'condition_log_z_mean_ema_log_z_emp': float(np.mean(ema_log_z_emp)),
            'condition_log_z_median_ema_log_z_emp': float(np.median(ema_log_z_emp)),
            'condition_log_z_ema_log_z_emp_hist': safe_histogram(ema_log_z_emp, num_bins=128),
            'condition_log_z_mean_gap': float(np.mean(gap)),
            'condition_log_z_median_gap': float(np.median(gap)),
            'condition_log_z_gap_hist': safe_histogram(gap, num_bins=128),
            'condition_logw_std_hist': safe_histogram(logw_std, num_bins=128),
            'condition_tb_err_hist': safe_histogram(tb_err, num_bins=128),
            'condition_z_grad_hist': safe_histogram(z_grad, num_bins=128),
            'condition_z_bias_hist': safe_histogram(z_bias, num_bins=128),
            'condition_best_energy_hist': safe_histogram(best_energy, num_bins=128),
        })
        if np.isfinite(tb_err).any():
            metrics['condition_tb_err_median'] = float(np.nanmedian(tb_err))
        if best_energy.size:
            metrics['condition_best_energy_median'] = float(np.median(best_energy))
        # the lambda=1 (anchor currency) minimum over the same conditions. Only
        # when it is its own stream: under phys_is_alias it is a clone of
        # best_energy, so a lambda-free run logs no extra keys
        if not tracker.phys_is_alias:
            best_phys = tracker.best_energy_phys[valid].cpu().numpy()
            best_phys = best_phys[np.isfinite(best_phys)]
            metrics['condition_best_energy_phys_hist'] = safe_histogram(best_phys, num_bins=128)
            if best_phys.size:
                metrics['condition_best_energy_phys_median'] = float(np.median(best_phys))
        return metrics

    def energy_stats(self, prefix, energy=None, reward=None):
        """
        Mean, median, min/max and histogram of a buffer's energies.

        Reward is NOT reported alongside: it is -energy / temperature (the same
        fixed-T convention as prebuilt_sample_to_reward and
        top_up_prior_from_anchors), so every reward panel was the energy panel
        mirrored and rescaled by a constant -- verified at pearson -1.0000
        across prior/replay/anchor. Callers that only hold reward can still
        pass reward= and get it converted.
        """
        assert energy is not None or reward is not None, "must pass energy and/or reward"
        if energy is None:
            energy = -reward * self.energy_function.temperature

        energy_np = energy.detach().cpu().numpy()

        # an empty buffer is a legitimate state (a fresh/flushed replay buffer
        # before its first admission, or one the TTL has fully drained), and
        # min/max have no identity on an empty array -- log nothing rather than
        # crash the eval; the corresponding *_length metric carries the fact
        if energy_np.size == 0:
            return {}

        return {
            f'{prefix}_mean_energy': float(np.mean(energy_np)),
            f'{prefix}_median_energy': float(np.median(energy_np)),
            f'{prefix}_min_energy': float(np.min(energy_np)),
            f'{prefix}_max_energy': float(np.max(energy_np)),
            f'{prefix}_energy_hist': safe_histogram(energy_np, num_bins=128),
        }

    def _buffer_y_baseline(self, buff):
        """Per-row baseline for `buff.y`, in y's own currency, or None.

        None here: on the crystal route `y` is the raw backend term (`_buffer_y_fn`) and
        nothing in that currency is held per condition. A route that holds one returns it
        and `_buffer_core_stats` adds the `*_excess_energy` family.
        """
        return None

    def excess_energy_stats(self, prefix, energy, baseline):
        """`energy - baseline` per row: mean, median, min/max and histogram, in energy
        units. {} when there is no baseline or no row has a finite one."""
        if baseline is None:
            return {}
        excess = (torch.as_tensor(energy).detach().cpu().flatten().double()
                  - torch.as_tensor(baseline).detach().cpu().flatten().double())
        excess = excess[torch.isfinite(excess)].numpy()
        if excess.size == 0:
            return {}
        return {
            f'{prefix}_mean_excess_energy': float(np.mean(excess)),
            f'{prefix}_median_excess_energy': float(np.median(excess)),
            f'{prefix}_min_excess_energy': float(np.min(excess)),
            f'{prefix}_max_excess_energy': float(np.max(excess)),
            f'{prefix}_excess_energy_hist': safe_histogram(excess, num_bins=128),
        }

    def _prior_is_static(self, what: str) -> bool:
        """True when the prior buffer's rows are its whole content, so the in-run noising, churn, top-up and expiry of
        that buffer do not run (docs/design/prior_dataset_build.md): prior_path is a pre-noised build
        (_load_noised_prior), or cfg:buffers.prior_buffer.static is true, which holds the prior dataset's own rows
        (seeded whole by init_prior_buffer_seed) on a prior that is not. `what` names the skipped call, printed once."""
        prenoised = bool(getattr(self, 'prior_is_prenoised', False))
        if not (prenoised or self._prior_static_flag()):
            return False
        seen = self.__dict__.setdefault('_static_prior_skips', set())
        if what not in seen:
            seen.add(what)
            why = ("pre-noised prior: the prior buffer is the file's filtered rows, built offline" if prenoised else
                   "buffers.prior_buffer.static: the prior buffer is the prior dataset's rows")
            print(f"{why} -- {what} skipped", flush=True)
        return True

    def _prior_static_flag(self) -> bool:
        return bool(getattr(self.args.buffers.prior_buffer, 'static', False))

    def manage_prior_buffer(self, sample_batch):
        if hasattr(self, 'prior_buffer') and self._prior_is_static('manage_prior_buffer (admission, churn, expiry)'):
            return
        if not hasattr(self, 'prior_buffer'):
            self.prior_buffer = self.buffer_cls(
                sample_batch,
                device=self.buffer_device,
                **self._buffer_kwargs(),
                y_fn=self._buffer_y_fn(),
                exclude_keys=CHURNED_BUFFER_EXCLUDE_KEYS,
            )

        num_bwd_steps = self.bwd_step_delta()

        # always churn at least a little bit
        churn_batch_ref = getattr(self.args.buffers.prior_buffer, 'churn_batch_ref', self.batch_size)
        n_churn = max(1000,
                      int((num_bwd_steps / self.args.buffers.prior_buffer.mean_lifetime)
                          * churn_batch_ref))
        n_to_add = min(self.args.eval_num_samples,
                       n_churn)  # cap unrelated to GPU batch size -- eval_batch_size is retired, this is just a churn-rate limiter

        # membership is admission -- drop rows that would no longer clear their
        # own condition's gate. Runs BEFORE headroom is measured so its evictions
        # become intake room for this same call's churn cycle, which demotes the
        # loss-quantile branch below from the primary eviction channel to an
        # overflow handler.
        self._expire_stale_prior_rows()

        headroom = max(0, self.args.buffers.prior_buffer.max_size - len(self.prior_buffer))

        # Eligibility for eviction is RELATIVE (the bottom `quantile` of
        # visited rows), never an absolute loss bar. get_elig_drop_count cuts
        # at min(loss_floor, quantile), so a finite loss_floor in NATS turns
        # into a rate gate the moment the buffer is full: with headroom 0 the
        # eligible set is the ONLY intake path, and on any problem whose
        # per-sample backward residuals sit above that bar (elj plateaus at
        # 24-27) nothing is ever eligible, n_to_add collapses to 0, and churn
        # stops for good -- silently, since the buffer just looks full and
        # quiet. Passing +inf keeps the cut at the quantile alone, so ~25% of
        # visited rows are always evictable: the RATE stays owned by the churn
        # policy (n_churn) and loss only decides WHICH rows go, which was the
        # intent. This is what makes prior_buffer.init_fraction: 1.0 safe.
        _EVICT_QUANTILE, _EVICT_MIN_VISITS = 0.25, 5

        if n_to_add > headroom:
            elig_idx, _, _ = self.prior_buffer.get_elig_drop_count(
                quantile=_EVICT_QUANTILE,
                loss_floor=float('inf'),
                min_visits=_EVICT_MIN_VISITS,
            )
            elig_to_drop = elig_idx.numel()
            # only the overflow portion needs to be backed by eligible drops
            overflow = n_to_add - headroom
            n_to_add = headroom + min(elig_to_drop, overflow)

        space_needed = max(0, len(self.prior_buffer) + n_to_add - self.args.buffers.prior_buffer.max_size)
        if space_needed > 0:
            # purge_lowest returns nothing and may purge fewer than asked (forced
            # + eligible stochastic drops only), so count the realized eviction
            # from the length delta rather than trusting space_needed
            len_before = len(self.prior_buffer)
            self.prior_buffer.purge_lowest(
                space_needed,
                quantile=_EVICT_QUANTILE,
                loss_floor=float('inf'),
                min_visits=_EVICT_MIN_VISITS,
                # purge_lowest's FORCED branch drops every visited row under
                # loss_min with no cap -- num_to_purge bounds only the
                # stochastic remainder. ema_loss here is |centered TB residual|
                # in nats, so the 1.0 default evicts the whole learned
                # population the moment residuals fall under a nat. Disarmed
                # for the same reason loss_floor is inf: this call wants
                # exactly space_needed rows, chosen stochastically.
                loss_min=float('-inf'),
            )
            self.prior_churn['evicted'] += len_before - len(self.prior_buffer)

        self._prior_churn_cycle(n_to_add)

        # reach trigger: even prior_buffer's own upper tail is still hugging its
        # own condition's floor instead of reaching up toward that condition's
        # best anchor -- it isn't discovering/retaining good samples on its own,
        # so actively replace some of its worst material with anchor-sourced
        # top-up rather than waiting for a shortfall to expose the problem.
        # excess-above-condition-best (not raw energy/reward) is pooled across
        # the whole buffer for the quantile, so one condition's easier scale
        # can't make the buffer look healthier than it actually is elsewhere.
        if getattr(self, 'anchor_buffer', None) is not None and len(self.anchor_buffer) > 0 and len(
                self.prior_buffer) > 0:
            cfg = self.args.buffers.anchor_buffer
            margin = self._ramp_params()[0]
            # host-side cid: _condition_energy_floor returns on the input's
            # device, and everything below (y, quantile) is CPU bookkeeping --
            # with buffer_device: cuda the raw batch attr is a CUDA tensor
            prior_condition_id = self.prior_buffer.batch.condition_id.detach().cpu()
            energy_floor = self._condition_energy_floor(prior_condition_id)
            if energy_floor is not None:
                valid = torch.isfinite(energy_floor)
                if valid.any():
                    excess = self._prior_row_energy()[valid] - energy_floor[valid]
                    reach = 1.0 - torch.quantile(excess, cfg.reach_quantile).item() / margin
                    # `> 0` MATCHES THE OTHER TWO TOP-UP SITES. Both callers in  # todo this comment sucks
                    # _prior_churn_cycle gate on a positive size; this one gated
                    # only on the trigger, so `reach_topup_size: 0` -- the config
                    # spelling of "never top up on reach" -- reached the buffer
                    # with a zero request. No committed run could hit it: the
                    # committed reach trigger reads `prior_buffer.y` (raw elj)
                    # against a composite Emin(c) -- incommensurate, never fires.
                    # The uncommitted switch to `_prior_row_energy()` put both
                    # sides in the composite currency and woke it up. Measured
                    # here: q90 excess 81.97 -> reach 0.180 vs a 0.75 bar.
                    # NOT caused by moving lj_coeff onto the data -- that left
                    # the composite bit-identical and this reads the composite.
                    if reach < cfg.reach_threshold and int(cfg.reach_topup_size) > 0:
                        self.top_up_prior_from_anchors(cfg.reach_topup_size, purge_worst=True)

    def _expire_stale_prior_rows(self):
        """
        Gate-staleness eviction: MEMBERSHIP IS ADMISSION.

        A prior_buffer row belongs iff it would still be admitted today --
        `energy < Emin(c) + ramp_floor`, the identical test _prior_churn_cycle
        and top_up_prior_from_anchors gate on. Emin(c) ratchets down as the
        tracker sees better structures, so rows admitted under an older, looser
        gate stop clearing the current one.

        That is the ONLY sense in which a prior row is stale. The prior source
        (noised anchors, or a route's fixed prior sampler) does not move, so an
        old draw is still a perfectly valid draw from it -- unlike a replay
        trajectory, which goes stale because the policy that generated it
        moved. Nothing here needs a
        rollout: the energy is already stored and Emin(c) is already tracked.

        Energy-intrinsic and policy-independent, so this channel does not
        interact with the loss-quantile eviction in manage_prior_buffer, which
        it runs ahead of and thereby demotes to an overflow handler.

        Capped at `expire_max_frac` of the buffer per call, worst-excess first:
        one record-breaking anchor can drop Emin(c) far enough to stale a large
        slice of a condition at once, and an uncapped purge driven by an
        absolute bar is exactly the failure mode manage_prior_buffer's
        loss_floor=+inf comment is about (and that purge_lowest's `loss_min`
        still has). Truncation prints, never silent.

        Returns the number of rows dropped. expire_max_frac <= 0 -- the default
        for configs predating the key -- disables the channel outright.
        """
        cfg = self.args.buffers.prior_buffer
        max_frac = float(getattr(cfg, 'expire_max_frac', 0.0))
        n_rows = self._prior_buffer_len()
        if max_frac <= 0 or n_rows == 0:
            return 0

        # host-side throughout: _condition_energy_floor returns on its input's
        # device, and y/argsort/purge_by_index are all CPU bookkeeping (with
        # buffer_device: cuda the raw batch attr is a CUDA tensor)
        condition_id = self.prior_buffer.batch.condition_id.detach().cpu()
        energy_floor = self._condition_energy_floor(condition_id)
        if energy_floor is None:
            return 0  # pre-bootstrap: no tracker and no anchors, so no gate to apply

        energy_floor = energy_floor.cpu().flatten()
        # a condition with no observations carries Emin(c) = +inf, so its excess
        # is -inf and its rows are always kept -- the same convention that makes
        # a condition's FIRST sample admissible regardless of margin
        excess = self._prior_row_energy() - energy_floor
        stale = excess >= self._ramp_params()[0]
        n_stale = int(stale.sum())
        if n_stale == 0:
            return 0

        stale_idx = torch.nonzero(stale, as_tuple=False).flatten()
        cap = max(1, int(max_frac * n_rows))
        if n_stale > cap:
            order = torch.argsort(excess[stale_idx], descending=True)
            stale_idx = stale_idx[order[:cap]]
            print(f"prior_buffer gate-staleness purge capped at {cap} of {n_stale} stale rows "
                  f"({n_rows} resident): Emin(c) is moving faster than expire_max_frac "
                  f"{max_frac} allows -- the remainder expires over subsequent calls")

        self.prior_buffer.purge_by_index(stale_idx.numpy())
        n_dropped = int(stale_idx.numel())
        self.prior_churn['evicted'] += n_dropped
        self.prior_churn['expired'] += n_dropped
        return n_dropped

    def _prior_buffer_len(self):
        """len(prior_buffer) that tolerates the buffer not existing --
        rebuild_prior_by_churn deletes it and refills from nothing, so its loop
        can't assume the attribute is there yet."""
        buff = getattr(self, 'prior_buffer', None)
        return 0 if buff is None else len(buff)

    def _admit_to_prior_buffer(self, batch):
        """Add an admitted batch, constructing prior_buffer around the first one
        when it doesn't exist yet. manage_prior_buffer builds the buffer up
        front from its own sample_batch, but the from-zero rebuild has no such
        batch in hand, and either source (prior model or anchor top-up) may be
        the one that lands first."""
        if getattr(self, 'prior_buffer', None) is None:
            self.prior_buffer = self._fresh_prior_buffer(batch)
        else:
            self.prior_buffer.add(batch)

    def _prior_churn_cycle(self, budget: int):
        """
        One churn admission cycle: under source 'anchors' (the only crystal
        source) meet `budget` from noised anchors; otherwise draw `budget` from
        the route's prior sampler, admit what sits within ramp_floor of its own
        condition's best known energy, and backfill the shortfall from the
        permanent anchor archive.

        Shared by manage_prior_buffer's eval-cadence churn and
        rebuild_prior_by_churn's from-zero fill, so a rebuilt buffer holds the
        same source mix the running churn would have produced rather than a
        composition that has to be ground out afterwards.

        A route without a prior sampler (_has_prior_sampler False -- the
        crystal route) skips the draw entirely, and the caller's buffer is left
        to the anchor top-up paths.
        """
        if budget <= 0:
            return
        # ANCHOR-ONLY PRIOR (docs/design/rarer_rollouts.md, v1; the paper's S2
        # "noised buffer"): the churn budget is met by noising and re-scoring
        # rows drawn from the frozen anchor set -- top_up_prior_from_anchors,
        # the same path the shortfall backfill already uses -- so the prior
        # buffer refreshes on `mean_lifetime` with no prior sampler in the loop.
        # The only source on the crystal route (crystal_prior_model_is_retired);
        # the code default 'prior_model' is the conformer route's InternalPrior
        # draw. prior_buffer_prior_admit_rate reads nan here, as it counts
        # prior-sampler admits only.
        if getattr(self.args.buffers.prior_buffer, 'source', 'prior_model') == 'anchors':
            self.top_up_prior_from_anchors(budget)
            return
        if not self._has_prior_sampler():
            # Silent here changes the buffer's SOURCE MIX to 100% anchor with no
            # error and no log line -- the only tell is prior_buffer_prior_admit_rate
            # going nan (0/0) instead of 0.0, because budget below is never
            # incremented. Reached when source is not 'anchors' on a route with
            # no prior sampler. Reports once per stage rather than raising: an
            # anchor-only buffer is a legal composition, it just is not the one
            # the config describes.
            stage_name = self.protocol.stage.name
            if getattr(self, '_no_prior_sampler_warned_stage', None) != stage_name:
                self._no_prior_sampler_warned_stage = stage_name
                print(f"WARNING [stage '{stage_name}']: prior churn requested but this "
                      f"route has no prior sampler -- the draw is SKIPPED and the prior "
                      f"buffer fills from anchors only. Set buffers.prior_buffer.source "
                      f"'anchors'.")
            return

        metrics, sample_batch = self.sample_from_prior(budget)
        reward = metrics['log_r']
        energy = -reward * (10 ** metrics['log_T_tensor'])
        energy_floor = self._condition_energy_floor(metrics['condition_id'])
        if energy_floor is not None:
            good_inds = torch.argwhere(
                energy < energy_floor + self._ramp_params()[0]).flatten()
        else:
            # absolute floor: judged on the unreferenced log R (MolecularCrystal.unreferenced_log_r)
            good_inds = torch.argwhere(self.energy_function.unreferenced_log_r(reward, metrics['condition_id'])
                                       > self.args.buffers.prior_buffer.reward_min).flatten()
        if good_inds.numel() > 0:
            self._admit_to_prior_buffer(sample_batch.subsample_new_batch(good_inds))
        # denominator for the source mix: how much of the churn budget the
        # prior model earned before any anchor fallback fires below
        self.prior_churn['from_prior_model'] += int(good_inds.numel())
        self.prior_churn['budget'] += int(budget)

        if getattr(self, 'anchor_buffer', None) is None or len(self.anchor_buffer) == 0:
            return

        floor_frac = float(getattr(self.args.buffers.prior_buffer, 'anchor_floor_frac', 0.0))
        if floor_frac <= 0:
            # this cycle's prior-model draw came up short of admissible samples --
            # top up the gap from the permanent anchor archive instead of just
            # accepting a smaller churn this round
            shortfall = budget - int(good_inds.numel())
            if shortfall > 0:
                self.top_up_prior_from_anchors(shortfall)
            return

        # Per-condition intake. The pooled branch above computes ONE shortfall
        # over the whole draw and hands it to an archive-wide priority draw, so a
        # condition whose prior yield is zero carries no guarantee of any anchor
        # coverage -- the backfill lands wherever archive-wide priority sends it.
        # Here every condition the draw touched gets its own shortfall AND a
        # guaranteed quota, so the prior/anchor mix is specified rather than
        # emergent. Conditions absent from this draw are not shorted: the draw's
        # own condition sampling covers them across cycles. N_c == 1 makes the
        # two branches identical by construction.
        drawn_cid = torch.as_tensor(metrics['condition_id']).detach().cpu().long().flatten()
        if drawn_cid.numel() == 0:
            return
        admitted_cid = drawn_cid[good_inds.detach().cpu().flatten()]
        n_cid = int(drawn_cid.max().item()) + 1
        drawn_per_c = torch.bincount(drawn_cid, minlength=n_cid)
        admitted_per_c = torch.bincount(admitted_cid, minlength=n_cid)
        shortfall_per_c = (drawn_per_c - admitted_per_c).clamp(min=0)
        quota_per_c = torch.ceil(floor_frac * drawn_per_c.float()).long()
        want_per_c = torch.maximum(shortfall_per_c, quota_per_c)

        n_want = int(want_per_c.sum().item())
        if n_want > 0:
            # what the floor asked for BEYOND the shortfall the pooled branch
            # would have requested; 0 means the floor never bound this cycle
            self.prior_churn['anchor_floor'] += max(0, n_want - int(shortfall_per_c.sum().item()))
            self.top_up_prior_from_anchors(n_want, per_condition=want_per_c)

    @torch.no_grad()
    def rebuild_prior_by_churn(self, target_size: Optional[int] = None):
        """
        (A pre-noised prior skips this: _prior_is_static.)
        Stage action ('rebuild_prior_by_churn[:N]'): discard prior_buffer and
        refill it from zero by repeating the ordinary churn admission cycle
        (_prior_churn_cycle) until it holds target_size rows.

        Replaces reseed_prior_from_dataset:flush at the post-handoff boundary,
        which refilled to max_size straight from the prior dataset with no
        admission gate. That left two problems this avoids:

          composition -- the buffer arrived holding material the online gate
          would never have admitted, so backward TB trained against it while
          churn slowly ground it back out;

          rate -- a buffer at max_size has no headroom, so manage_prior_buffer
          falls through to the eligible-drop branch, and get_elig_drop_count
          needs select_counts >= min_visits, which only draws supply. Across a
          stage whose backward branch sits below deactivate_threshold nothing
          is ever drawn, so the eligible set stays empty, n_to_add collapses to
          zero and the prior-model draw is skipped for the whole stage -- the
          reach trigger's fixed top-up becomes the only intake.

        target_size defaults to buffers.prior_buffer.init_fraction of max_size.
        Stopping short of max_size is the point: the leftover headroom is what
        keeps the draw path open afterwards.

        Re-drawing each cycle (rather than one large draw split by source)
        keeps the result a genuine sample of what churn produces -- a low-yield
        prior lands anchor-dominated through the same shortfall backfill the
        eval-cadence path uses, instead of a fixed ratio imposed up front. A
        cycle that admits nothing at all ends the loop: with no prior model and
        no anchors to backfill from, further rounds cannot make progress.

        Admissions tally into prior_churn as usual, so the eval window
        containing this transition reports the rebuild's own source mix rather
        than a steady-state rate.
        """
        if self._prior_is_static('rebuild_prior_by_churn'):
            return
        cfg = self.args.buffers.prior_buffer
        if target_size is None:
            target_size = int(cfg.max_size * getattr(cfg, 'init_fraction', 0.25))
        target_size = max(0, min(int(target_size), cfg.max_size))

        n_before = self._prior_buffer_len()
        # the outgoing buffer is held, not dropped, until the rebuild has
        # something to replace it with: bwd_train_step's draw doesn't guard on
        # the attribute existing, so a rebuild that admitted nothing must leave
        # the incumbent in place rather than a hole
        incumbent = getattr(self, 'prior_buffer', None)
        if hasattr(self, 'prior_buffer'):
            del self.prior_buffer
        if target_size == 0:
            print("rebuild_prior_by_churn: target_size 0, prior_buffer left empty")
            return

        per_cycle = max(1, min(cfg.min_size, target_size))
        # ceil division without importing math; 4x slack over the ideal cycle
        # count absorbs partial-admission rounds without spinning forever
        max_cycles = 4 * (-(-target_size // per_cycle)) + 4

        cycles = 0
        while self._prior_buffer_len() < target_size and cycles < max_cycles:
            before = self._prior_buffer_len()
            self._prior_churn_cycle(min(per_cycle, target_size - before))
            cycles += 1
            if self._prior_buffer_len() == before:
                print(f"rebuild_prior_by_churn: cycle {cycles} admitted nothing, stopping early")
                break
        else:
            if self._prior_buffer_len() < target_size:
                print(f"rebuild_prior_by_churn: hit the {max_cycles}-cycle cap "
                      f"{self._prior_buffer_len()}/{target_size} rows short of target -- "
                      f"admission yield is low, not a stall")

        if getattr(self, 'prior_buffer', None) is None and incumbent is not None:
            self.prior_buffer = incumbent
            print(f"rebuild_prior_by_churn: nothing admitted, restored the incumbent "
                  f"{n_before}-row buffer (no prior model and no anchors to draw from)")
            return

        print(f"rebuild_prior_by_churn: prior_buffer {n_before} -> {self._prior_buffer_len()} rows "
              f"(target {target_size}, {cycles} churn cycles, {cfg.max_size - self._prior_buffer_len()} "
              f"rows of headroom left for churn)")

    @torch.no_grad()
    def _stratified_anchor_draw(self, per_condition):
        """
        Draw anchors with EXACT per-condition counts, so a guaranteed floor is
        guaranteed rather than merely expected.

        sample_graphs' `p` argument would fix the condition mix only in
        expectation, which is not a floor -- so the index set is built per
        condition here and handed to a single subsample. Within each condition
        the draw keeps sample_graphs' own semantics: priority-weighted on
        ema_loss (the AnchorBuffer replay priority) with cfg.replay_beta of the
        slice drawn uniformly as a random floor, weighted portion WITH
        replacement (_sample_indices does the same, and ignores replace= on that
        path). select_counts is bumped exactly as sample_graphs would.

        A condition holding no anchors leaves its quota unfilled and prints:
        borrowing that shortfall from another condition would silently undo the
        stratification this exists to provide.

        Returns (graphs, inds), or (None, None) if nothing could be drawn.
        """
        cfg = self.args.buffers.anchor_buffer
        anchor_cid = self.anchor_buffer.batch.condition_id.detach().cpu().long().flatten()
        weights = np.asarray(self.anchor_buffer._loss_weights(temperature=1.0),
                             dtype=np.float64).flatten()

        chosen, starved = [], []
        for cid in torch.nonzero(per_condition > 0, as_tuple=False).flatten().tolist():
            k = int(per_condition[cid].item())
            pool = torch.nonzero(anchor_cid == cid, as_tuple=False).flatten().numpy()
            if pool.size == 0:
                starved.append(cid)
                continue

            n_uniform = max(1, int(k * cfg.replay_beta))
            n_weighted = max(0, k - n_uniform)
            picks = [np.random.choice(pool, size=n_uniform, replace=n_uniform > pool.size)]
            if n_weighted > 0:
                p = weights[pool]
                total = p.sum()
                # a condition whose anchors are all NaN/zero-weight falls back to
                # uniform rather than raising inside np.random.choice
                p = (p / total) if (np.isfinite(total) and total > 0) else None
                picks.append(np.random.choice(pool, size=n_weighted, replace=True, p=p))
            chosen.append(np.concatenate(picks))

        if starved:
            print(f"anchor floor unfilled for {len(starved)} condition(s) holding no anchors "
                  f"(e.g. {starved[:5]}) -- quota skipped, never reassigned")
        if not chosen:
            return None, None

        inds = np.concatenate(chosen)
        self.anchor_buffer._bump_counts(inds)
        graphs = self.anchor_buffer.batch.subsample_new_batch(inds)
        graphs = self.anchor_buffer._drop_keys(
            graphs, ("symmetry_operators", "smiles", "identifier"))
        return graphs, inds

    def top_up_prior_from_anchors(self, n, purge_worst: bool = False, per_condition=None):
        """
        Top up prior_buffer from the anchor buffer: isotropically noise a
        batch of anchors in latent space and rescore them -- the same
        noise-then-rescore pattern already used by
        substitute_prior/calibrate_prior_noise in utils.py, just sourced from
        the permanent archive instead of the live buffer being calibrated.

        Anchors are drawn priority-weighted (AnchorBuffer.ema_loss, repurposed
        here as a replay-priority EMA -- see AnchorBuffer's docstring) with a
        random floor (cfg.replay_beta), rather than uniformly. The priority
        EMA itself is refreshed elsewhere, by refresh_anchor_buffer_surprise's
        periodic full sweep over the whole anchor buffer -- not here. An
        earlier version of this method measured each noised child's own
        surprise and routed it back to its parent per-draw, but that's a
        biased partial refresh (only touches priority-weighted-plus-floor
        draws) and was dropped once the full sweep existed to do the same job
        uniformly and without that bias.

        Children that strictly improve their condition's Emin(c) additionally
        stand for anchor admission (cfg.topup_admit_record_breakers) -- see
        the inline comment at that block for why no surprise measurement is
        spent on them. Previously these children could set records (and
        thereby trigger thin()'s energy-window purges against other anchors)
        while being structurally exempt from admission themselves.

        purge_worst: if True, first purge up to n of prior_buffer's worst
        entries by excess above their OWN condition's minimum, so the
        anchor-sourced batch actively replaces stale/pinned material instead of
        just padding on top of it (used by the reach trigger; the shortfall
        trigger leaves this False since headroom for that case is already
        handled upstream).

        per_condition: optional per-condition-id count vector. None keeps the
        archive-wide priority draw. Supplied, the draw is stratified to those
        exact counts (_stratified_anchor_draw) so an anchor floor is guaranteed
        per condition rather than merely expected -- `n` must equal its sum.
        """
        if self._prior_is_static('top_up_prior_from_anchors'):
            return
        cfg = self.args.buffers.anchor_buffer

        if purge_worst and self._prior_buffer_len() > 0:
            n_purge = min(n, len(self.prior_buffer))
            # Rank on EXCESS above each row's own condition minimum, not raw
            # energy. Absolute elj scales with molecule size, so a pooled raw-y
            # sort strips the small-molecule conditions wholesale on a
            # multi-condition run however good their structures are for their
            # own condition. The reach trigger that fires this already measures
            # excess (manage_prior_buffer) -- this is the same statistic applied
            # to the purge it drives. An unobserved condition's +inf floor sends
            # its rows to -inf, i.e. last, so they are never purged: the same
            # convention that makes a condition's first sample admissible.
            y = self._prior_row_energy()
            energy_floor = self._condition_energy_floor(
                self.prior_buffer.batch.condition_id.detach().cpu())
            score = y if energy_floor is None else y - energy_floor.cpu().flatten()
            worst_first = torch.argsort(score, descending=True)
            self.prior_buffer.purge_by_index(worst_first[:n_purge].numpy())
            self.prior_churn['evicted'] += int(n_purge)

        if per_condition is None:
            n_draw = min(n, len(self.anchor_buffer))
            anchor_batch, anchor_inds, _ = self.anchor_buffer.sample_graphs(
                n_draw, replace=False, weighted=True, temperature=1.0, beta=cfg.replay_beta)
        else:
            anchor_batch, anchor_inds = self._stratified_anchor_draw(per_condition)
            if anchor_batch is None:
                return
        anchor_batch = anchor_batch.clone().to(self.device)
        anchor_batch, log_T_tensor, condition, condition_id = self._noise_and_condition(
            anchor_batch, cfg.noise_log_range, anchor_inds=anchor_inds)

        terminal_latents = self._batch_latents(anchor_batch)
        # Bulk anchor scan, not the per-step hot path, and it runs inside a stage
        # transition's on_enter hook -- OUTSIDE the try/except around train_step that
        # slashes the batch on OOM. So an OOM here is fatal with nothing to catch it.
        # Force the chunked self-healing path, same as the two init-time whole-dataset
        # scans do. Per-call only: it does not touch self.internal_oom_recovery.
        reward, anchor_batch = self.energy_function.log_reward(
            terminal_latents, anchor_batch, log_T_tensor, return_exp=True,
            internal_oom_recovery=True)

        temperature = 10 ** log_T_tensor
        energy = -reward.detach() * temperature
        # E_anchor feeds only the record-breaker block below; the prior-buffer
        # admission gate stays on the mixture `energy`
        energy_anchor, energy_phys = self._anchor_energy(anchor_batch, energy)

        old_best = None
        if hasattr(self, 'condition_log_z'):
            # the one buffer-fill path that doesn't route through fwd_eval_sampling
            # (it noises+rescores stored anchors directly), so it needs its own hook.
            # Emin(c) is snapshotted first, in the anchor currency the record
            # breakers are judged in, so the record-breaker admission block below
            # can identify which children strictly improved it.
            old_best = self.condition_log_z.best_energy_phys[
                condition_id.detach().cpu().flatten()].clone()
            self.condition_log_z.update_best_energy(condition_id, energy, energy_phys=energy_phys)

        energy_floor = self._condition_energy_floor(condition_id)
        if energy_floor is not None:
            good_inds = torch.argwhere(
                energy < energy_floor + self._ramp_params()[0]).flatten()
        else:
            # absolute floor: judged on the unreferenced log R (MolecularCrystal.unreferenced_log_r)
            good_inds = torch.argwhere(self.energy_function.unreferenced_log_r(reward, condition_id)
                                       > self.args.buffers.prior_buffer.reward_min).flatten()
        if good_inds.numel() > 0:
            self._admit_to_prior_buffer(anchor_batch.subsample_new_batch(good_inds))
        # accumulated across calls (shortfall + reach trigger can both fire in
        # one cycle); log_buffer_stats zeroes it on read
        self.prior_churn['from_anchors'] += int(good_inds.numel())

        # Record-breaker admission: each drawn anchor's noised child stands for
        # admission iff it STRICTLY lowered its condition's Emin(c). A parent can
        # appear more than once -- _sample_indices ignores replace= entirely on
        # the beta>0 path and draws the weighted portion WITH replacement, as
        # does the stratified draw -- so AnchorBuffer.admit's same-condition
        # dup_cutoff pass is what resolves repeats, not the draw. No
        # surprise measurement is spent here -- the child is a strictly deeper
        # version of an already-vetted anchor, so it inherits its parent's
        # frozen original_surprise, and AnchorBuffer.admit's same-condition
        # dup_cutoff pass does the near-duplicate resolution: with small topup
        # noise the child usually lands within dup_cutoff of its parent and
        # replaces it in place (strictly-lower-energy rule), deepening the
        # archive rather than growing it. The strict-record-breaker
        # requirement is the anti-drift guard: per condition, admitted
        # children can only descend monotonically toward the physical
        # envelope, never wander laterally or revisit known depths -- so this
        # can't behave like an unguided MCMC chain concentrating into wells.
        # false/absent disables, restoring the old behavior (children update
        # Emin(c) but never stand for admission).
        self.last_anchor_topup_admitted = getattr(self, 'last_anchor_topup_admitted', 0)
        if getattr(cfg, 'topup_admit_record_breakers', False) and old_best is not None:
            anchor_cpu = energy_anchor.detach().cpu().flatten()
            improved = torch.nonzero(anchor_cpu < old_best, as_tuple=False).flatten()
            if improved.numel() > 0:
                parent_inds = torch.as_tensor(anchor_inds, dtype=torch.long).flatten().cpu()
                parent_surprise = self.anchor_buffer.original_surprise[parent_inds[improved]].clone()
                admit_batch = anchor_batch.subsample_new_batch(
                    improved.to(anchor_batch.device)).cpu()
                self.last_anchor_topup_admitted += self.anchor_buffer.admit(
                    admit_batch,
                    reward.detach().cpu().flatten()[improved],
                    anchor_cpu[improved],
                    dup_cutoff=cfg.dup_cutoff, admit_range=None,
                    original_surprise=parent_surprise,
                )
                if len(self.anchor_buffer) > cfg.max_size:
                    self.anchor_buffer.thin(
                        self.condition_log_z.best_energy_phys,
                        energy_window=cfg.thin_energy_window,
                        max_size=cfg.max_size,
                    )

    @torch.no_grad()
    def seed_prior_from_condition_minima(self, n_per_condition: int = 1, flush: bool = False):
        """
        Deterministic prior_buffer seed: one row per condition present in
        anchor_buffer (its lowest-energy entry, AnchorBuffer.
        best_per_condition_indices -- not a priority-weighted random draw, so
        coverage doesn't degrade as the condition library grows), tiled
        n_per_condition times and isotropically noised
        (log_noise_latent_parameters, same cfg.noise_log_range as
        top_up_prior_from_anchors). Total set size is exactly
        n_conditions_present * n_per_condition. Rescored and added to
        prior_buffer unconditionally (no energy-floor gate: these are each
        condition's own best known state, tiled and noised).

        flush=True ('seed_prior_from_anchors:N:flush') REPLACES the buffer
        with the seed set instead of adding to it: the localized-anchor_seed
        variant, where backward TB must fit the tight noise ball around each
        condition's best anchor rather than the (possibly broad, dataset-
        seeded) incumbent content. Pair with buffers_active: false on the
        localized stages -- otherwise eval-cadence churn (admissions within
        ramp_floor of best + anchor top-ups) re-broadens the buffer -- and
        with reseed_prior_from_dataset at the following stage boundary to
        restore coverage wholesale.

        Each tiled copy gets ONE log-uniform isotropic latent kick
        (noise_log_range). The local Metropolis reheat that used to replace
        that kick -- relaxing every copy at its own target temperature so the
        seed approximated each basin's thermal shape -- is deleted along with
        its `mcmc` config block; it is in git history if the staged
        anchor_seed -> z_match route it was built for ever returns.
        """
        if self._prior_is_static('seed_prior_from_anchors'):
            return
        cfg = self.args.buffers.anchor_buffer
        uniq_ids, row_idx = self.anchor_buffer.best_per_condition_indices()
        if row_idx.numel() == 0:
            return

        tiled_idx = row_idx.repeat_interleave(n_per_condition)
        seed_batch = self.anchor_buffer.batch.subsample_new_batch(tiled_idx).clone().to(self.device)

        # noised BEFORE conditioning, so the noised state is what gets
        # conditioned, oriented and scored
        seed_batch, log_T_tensor, condition, condition_id = self._noise_and_condition(
            seed_batch, cfg.noise_log_range, anchor_inds=tiled_idx)

        terminal_latents = self._batch_latents(seed_batch)
        reward, seed_batch = self.energy_function.log_reward(
            terminal_latents, seed_batch, log_T_tensor, return_exp=True)

        temperature = 10 ** log_T_tensor
        energy = -reward.detach() * temperature

        if hasattr(self, 'condition_log_z'):
            _, energy_phys = self._anchor_energy(seed_batch, energy)
            self.condition_log_z.update_best_energy(condition_id, energy, energy_phys=energy_phys)

        good_inds = torch.argwhere(torch.isfinite(energy)).flatten()
        if good_inds.numel() > 0:
            if flush:
                n_before = len(self.prior_buffer) if hasattr(self, 'prior_buffer') else 0
                self.prior_buffer = self._fresh_prior_buffer(seed_batch.subsample_new_batch(good_inds))
                print(f"seed_prior_from_anchors (flush): prior_buffer {n_before} -> "
                      f"{len(self.prior_buffer)} rows ({n_per_condition} noised best-anchor "
                      f"copies x {uniq_ids.numel()} conditions, minus non-finite rescores)")
            else:
                self.prior_buffer.add(seed_batch.subsample_new_batch(good_inds))
        self.prior_churn['from_anchors'] += int(good_inds.numel())

    @torch.no_grad()
    def refresh_anchor_buffer_surprise(self):
        """
        Full periodic re-measurement of every anchor's current surprise,
        refreshing AnchorBuffer.ema_loss (the replay-priority EMA -- see
        AnchorBuffer's docstring) directly. Almost identical to
        bwd_eval_sampling's backward-rollout call, except:
          - one rollout (K=1) per anchor, not the confirm-grade K=5-10 used
            at admission -- this is meant to be cheap and just needs to
            cover every anchor, not produce a low-variance estimate
          - iterated as a deterministic sweep over the whole anchor buffer
            (index chunks 0:bsz, bsz:2*bsz, ...), not a random draw-with-
            replacement over a held-out eval set -- every anchor gets
            touched exactly once per call, not a sample of them
          - no loss/metric aggregation or condition_log_z update; the only
            effect is the routed update_losses call at the end

        This is the sole source of replay-priority signal: routing from
        top_up_prior_from_anchors's own noised-child rollouts was dropped
        as a biased partial refresh (only touches priority-weighted-plus-
        floor draws), and continuous routing from real backward-training
        draws was ruled out as too invasive (anchor_buffer positions aren't
        stable across thin()'s reindexing, so it would need its own stable-
        id scheme). A periodic full sweep sidesteps both: every anchor is
        touched uniformly, and since indices are this call's own fresh
        torch.arange(n) rather than anything held across calls, there's no
        staleness to worry about.

        Called from evaluation()'s anchor_buffer block on its own cadence
        (buffers.anchor_buffer.refresh_every_n_evals), independent of
        thin()'s cadence -- a full sweep needs to guarantee coverage, so
        it's paced by a period rather than the rate-based churn prior_buffer/
        replay_buffer use elsewhere (see discussion at the call site).
        """
        if not hasattr(self, 'anchor_buffer') or len(self.anchor_buffer) == 0:
            return

        eval_discretizer = get_discretizer(trajectory_T(self.args))
        n = len(self.anchor_buffer)
        condition = self.anchor_buffer.batch.conditions.detach().to(self.device)
        latents = self.anchor_buffer.x.to(self.device)

        # centering terms: the refresh measures the SAME TB-residual axis as
        # admission/thin (screen_and_admit_anchors: log_r - log_Z(c) - log_p_hat,
        # larger = more surprising = more under-credited relative to merit),
        # NOT raw unreachability -(log_pf - log_pb), which it used to track.
        # The uncentered form is not comparable across conditions: anchors in
        # intrinsically diffuse/low-Z conditions score high forever -- even
        # once the policy weights them correctly -- so the priority-weighted
        # top-up draws (this EMA's sole consumer) skew toward hard-to-reach
        # conditions wholesale and never rotate off absorbed modes. Centering
        # costs nothing: reward is stored per anchor and log_Z(c) is a tracker
        # lookup. Where a condition's tracker slot isn't warmed (z_mask False,
        # e.g. seeded anchors), fall back to the uncentered value.
        reward_cpu = self.anchor_buffer.reward.cpu().flatten()
        if hasattr(self, 'condition_log_z'):
            anchor_cid = self.anchor_buffer.batch.condition_id.detach().cpu().flatten()
            log_Z_c, z_mask = self.condition_log_z.lookup(anchor_cid)
            log_Z_c, z_mask = log_Z_c.cpu(), z_mask.cpu()
        else:
            log_Z_c = torch.zeros(n)
            z_mask = torch.zeros(n, dtype=torch.bool)

        surprise = torch.empty(n, dtype=torch.float32)
        start = 0
        while start < n:
            end = min(start + self.eval_draw_size(), n)
            idx = torch.arange(start, end, device=self.device)
            try:
                chunk_batch = self.anchor_buffer.batch.subsample_new_batch(idx).to(self.device)
                _, log_pfs, log_pbs, _ = self.gfn_model.get_traj_bwd(
                    latents[idx], eval_discretizer, condition[idx], chunk_batch)
            except (RuntimeError, ValueError) as e:
                self.handle_train_epoch_error(e, 'anchor_refresh')
                continue
            log_p_est = (log_pfs.sum(-1) - log_pbs.sum(-1)).cpu()  # k=1 estimate of log_pf - log_pb
            idx_cpu = torch.arange(start, end)
            centered = reward_cpu[idx_cpu] - log_Z_c[idx_cpu] - log_p_est
            surprise[start:end] = torch.where(z_mask[idx_cpu], centered, -log_p_est)
            start = end

        self.anchor_buffer.update_losses(surprise, torch.arange(n))

    def bwd_step_delta(self):
        if not hasattr(self, 'prev_bwd_step_count'):
            num_bwd_steps = self.args.eval_period
        else:
            num_bwd_steps = self.bwd_step_count - self.prev_bwd_step_count
        self.prev_bwd_step_count = self.bwd_step_count
        return num_bwd_steps

    def replay_in_play(self) -> bool:
        """Has the CURRENT stage any use for the replay buffer? False means
        manage_replay_buffer is skipped outright -- no admission, no eviction,
        and (the part that actually costs) no per-step D2H of flow_states.

        DERIVED FROM THE STAGE, not from a config switch, so a protocol that
        never trains replay simply never builds the buffer, and one that does
        cannot be starved by a stale key. The three consumers, each named:

          - the fused replay branch. mode_boostable('replay') is the engine's
            own answer to "can this stage's balance raise replay off the floor"
            (fused_train_step gates the branch on exactly it), with one
            correction: active_modes counts a PINNED mode by the presence of
            its key, so `pinned: {replay: 0.0}` -- var_conditioning's way of
            saying "replay off" -- reads as boostable. A pin at zero is a pin at
            zero, so it is read by VALUE here.
          - z_calibration mode 'replay', which draws from it.

        THE RAY PROBE USED TO BE A THIRD CONSUMER and no longer is: it draws
        from the larder (`_probe_dealer`), which is fed by whatever branches the
        stage runs, so a stage declaring `lr_sensor: {kind: ray}` no longer
        forces a replay buffer it may not train. A fused stage that does train
        replay still reaches the clauses below on their own merits.

        Cost of being wrong in the OFF direction is bounded and self-healing:
        the buffer is supply-paced, so a stage that does want replay fills it
        from its own first fwd steps (churn_rate rows per step, equilibrium
        occupancy churn_rate x mean_residence_steps) instead of inheriting a
        warm one from the stage before. Rows that survive from an earlier
        managed stage are aged out by the backstop on the first managed call.
        That is the opposite of the tsched_july24 failure this must not
        recreate: there the buffer emptied DURING a stage that was drawing from
        it, because intake was paced demand-side. Nothing here changes intake
        while a stage draws.
        """
        stage = self.protocol.stage
        # A `mode: replay` Z sidecar DRAWS from the replay buffer, so the buffer
        # has to be managed even on a stage whose own losses never touch it.
        #
        # This read used to be `getattr(zc, 'enabled', False)`. That key is a
        # relocated retirement (utils._RETIRED_KEYS: it became the per-stage
        # flag below), so no config could set it and the whole clause was dead:
        # a replay-mode sidecar on a non-fused stage drew from a buffer nothing
        # was filling, and reported it as z_cal/replay_errors rather than as the
        # configuration error it was.
        zc = getattr(self.args, 'z_calibration', None)
        if (self.protocol.flag('z_calibration')
                and getattr(zc, 'mode', None) == 'replay'):
            return True
        if stage.train_mode != 'fused':
            return False  # TRAIN_MODES is ('bwd', 'fused'); only fused has branches
        if not self.protocol.mode_boostable('replay'):
            return False
        bal = stage.balance
        if bal is not None and bal['kind'] in ('proportional', 'constraint', 'ratio'):
            pinned = bal.get('pinned') or {}
            if 'replay' in pinned:
                return float(pinned['replay']) > 0.0
        return True

    def _replay_needs_force(self) -> bool:
        """Does the live replay loss consume the buffer's force_legs column?"""
        rc = getattr(self.args, 'replay_loss_coeffs', None)
        return (int(getattr(rc, 'stored_force_k', 0) or 0) > 0
                or (float(getattr(rc, 'score', 0.0) or 0.0) > 0
                    and (getattr(rc, 'score_force', 'live') or 'live') == 'stored'))

    def _admission_force_legs(self, fwd_stats, sample_batch, flow_states, idx):
        """[k, N_FORCE_LEGS, dim] per-leg d log R / d x_T for the admitted rows
        `idx` (gflownet_losses.terminal_force_legs), or None when the replay loss
        does not use forces (the buffer then stores NaN). The reward is re-scored
        with the terminal as a leaf on the SAME batch rows and the SAME drawn
        temperatures the rollout used (fwd_stats['log_T_tensor']; the fixed
        route temperature when a stats dict has none). Non-finite legs are
        zeroed and counted (force/nonfinite_frac[_leg])."""
        if not self._replay_needs_force() or idx.numel() == 0:
            return None
        from gflownet_losses import terminal_force_legs
        idx_cpu = idx.detach().cpu()
        rows = sample_batch.subsample_new_batch(idx_cpu).to(self.device)
        rows.orient_molecule(mode='std')
        log_T = fwd_stats.get('log_T_tensor')
        if log_T is None:
            log_T = torch.log10(torch.full((idx.numel(),), float(self.energy_function.temperature)))
        else:
            log_T = log_T.detach()[idx.to(log_T.device)]
        x = flow_states[idx.to(flow_states.device)].to(self.device)
        # CHUNKED, with the gradient taken PER CHUNK. terminal_force_legs keeps
        # the reward graph for every row it is handed until its one autograd
        # call, so its peak memory is the whole admitted batch: ~1.2 GB per
        # acridine crystal on MACE, ~0.2 GB per row on UMA (measured 2026-09-16
        # -- 16 acridine rows OOM'd an 8 GB cap). The energy function's own
        # OOM recovery cannot help, it only chunks the forward and the graphs
        # still accumulate. replay_loss_coeffs.force_chunk_rows bounds it.
        # ABSENT KEY = 8, the mk_dev default, NOT 0: a battery whose generator
        # bases on a frozen arm rather than mk_dev (dose_sep16 -> prod_sep12)
        # emits no key at all, and 0 there is the whole-batch call that cannot
        # fit an MLIP. An explicit 0 still means one call.
        # ...and the absent default is ROUTE-AWARE: on an MLIP the graph costs
        # ~0.2-1.2 GB per row so 8; on ELJ memory is nothing and every reward
        # call pays a fixed crystal-build overhead, so chunk 8 on 1600 rows was
        # 200 calls and ~100 s per admission (cluster n20_sf1, 2026-09-16:
        # energy/seconds 5.5 vs 0.22 per step, 3x the step time) -> one call.
        _fcr = getattr(self.args.replay_loss_coeffs, 'force_chunk_rows', None)
        if _fcr is None:
            _fcr = 8 if getattr(self.energy_function, 'predictor', None) is not None else 0
        chunk = int(_fcr)
        n = x.shape[0]
        if chunk <= 0 or chunk >= n:
            legs, stats = terminal_force_legs(log_T.to(self.device), self.energy_function, rows, x)
        else:
            parts, stat_list = [], []
            rows_cpu = rows.cpu()
            for lo in range(0, n, chunk):
                sl = list(range(lo, min(lo + chunk, n)))
                r = rows_cpu.subsample_new_batch(sl).to(self.device)
                l, st = terminal_force_legs(log_T[sl].to(self.device), self.energy_function, r, x[sl])
                parts.append(l); stat_list.append((len(sl), st))
                del r, l
            legs = torch.cat(parts, dim=0)
            # row-weighted means of the per-chunk stats; maxima as maxima
            stats = {}
            for k in stat_list[0][1]:
                vals = torch.stack([st[k].float() for _, st in stat_list])
                w = torch.tensor([float(c) for c, _ in stat_list], device=vals.device)
                stats[k] = vals.max() if k.endswith('_max') else (vals * w).sum() / w.sum()
        self.gfn_model._force_stats = stats
        return legs.to(self.buffer_device)

    @torch.no_grad()
    def harvest_scored_rows(self, fwd_stats, sample_batch, origin):
        """cfg:harvest: keep a scored rollout's rows for the next prior build (docs/design/prior_dataset_build.md, Saving
        every scored state). Kept: rows with a finite reward whose TB residual |log P_F - log P_B - log R + log Z| is at
        least min_abs_resid nats (owner 2026-10-27: low-error rows are dropped), and rows at or below their condition's
        best known energy. A kept row is the scored crystal itself (its energy terms already attached, the form a prior
        file holds), with harvest_step, harvest_origin and harvest_resid. Rows collect in memory and go to disk as
        one shard of at most shard_rows rows (flush_harvest), written whole under a name unique to the process."""
        cfg = getattr(self.args, 'harvest', None)
        if cfg is None or not bool(getattr(cfg, 'enabled', False)):
            return
        log_r = fwd_stats['log_r'].detach().flatten()
        log_z = fwd_stats['log_Z_learned'] if 'log_Z_learned' in fwd_stats else fwd_stats['log_Z']
        resid = ((fwd_stats['log_pf'] - fwd_stats['log_pb']) - (fwd_stats['log_r'] - log_z)).detach().flatten().cpu()
        log_r = log_r.cpu()
        cid = fwd_stats.get('condition_id')
        floor = (self._condition_energy_floor(torch.as_tensor(cid).detach().cpu().long().flatten())
                 if cid is not None else None)
        keep = noised_prior.harvest_mask(resid, log_r, float(self.args.energy_config.temperature),
                                         float(cfg.min_abs_resid), None if floor is None else floor.cpu().flatten())
        idx = torch.nonzero(keep).flatten()
        self.harvest_seen = getattr(self, 'harvest_seen', 0) + int(log_r.numel())
        if idx.numel() == 0:
            return
        rows = noised_prior.strip_analysis_helpers(
            sample_batch.subsample_new_batch(idx.to(sample_batch.ptr.device)).detach().cpu())
        n = int(idx.numel())
        # the molecule key a rebuild matches on: rollout batches drop `identifier`, so it is restored from the run's
        # registry through mol_id (a run-local index, not stable across runs, so never stored alone)
        ident = getattr(rows, 'identifier', None)
        if ident is None or len(ident) != n or any(i is None for i in ident):
            mol_id = getattr(rows, 'mol_id', None)
            if mol_id is None and cid is not None:
                ef = self.energy_function
                mol_id = torch.as_tensor(cid).detach().cpu().long().flatten()[idx] // (ef.n_sg * ef.n_zp)
            if mol_id is None:
                raise RuntimeError("harvest: a scored row carries neither identifier nor mol_id")
            by_id = {v: k for k, v in self.identifier_registry.items()}
            rows.identifier = [by_id[int(m)] for m in torch.as_tensor(mol_id).reshape(-1).tolist()]
        rows.add_graph_attr(torch.full((n,), int(self.step_ind), dtype=torch.long), 'harvest_step')
        rows.add_graph_attr(torch.full((n,), int(origin), dtype=torch.long), 'harvest_origin')
        rows.add_graph_attr(resid[idx].float(), 'harvest_resid')
        if not hasattr(self, '_harvest_parts'):
            self._harvest_parts, self._harvest_rows, self.harvest_kept = [], 0, 0
        self._harvest_parts.append(rows)
        self._harvest_rows += n
        self.harvest_kept += n
        if self._harvest_rows >= int(cfg.shard_rows):
            self.flush_harvest()

    def flush_harvest(self):
        """Write the harvested rows held in memory as one shard: <dir or checkpoints_dir/harvest>/<run_name>_
        <pid>_<first step>_<sequence>.pt, through a temporary name then a rename, so a shard on disk is always whole. Each
        shard carries the run's noised_prior identity, so a rebuild can refuse rows scored another way."""
        parts = getattr(self, '_harvest_parts', None)
        if not parts:
            return None
        cfg = self.args.harvest
        root = getattr(cfg, 'dir', None) or os.path.join(self.args.checkpoints_dir, 'harvest')
        os.makedirs(root, exist_ok=True)
        batch = merge_batches(parts)
        first = int(torch.as_tensor(batch.harvest_step).min())
        self._harvest_seq = getattr(self, '_harvest_seq', -1) + 1   # two shards can open on one step
        path = os.path.join(root, f"{self.run_name}_{os.getpid()}_{first:08d}_{self._harvest_seq:04d}.pt")
        torch.save({'rows': batch, 'identity': noised_prior.identity(self.args, self.energy_function),
                    'run_name': self.run_name, 'temperature': float(self.args.energy_config.temperature)},
                   path + '.partial')
        os.replace(path + '.partial', path)
        print(f"harvest: wrote {int(batch.num_graphs)} rows to {path} (kept {self.harvest_kept} of "
              f"{self.harvest_seen} scored rows so far)", flush=True)
        self._harvest_parts, self._harvest_rows = [], 0
        return path

    def manage_replay_buffer(self, fwd_stats, sample_batch, on_policy: bool = True,
                             origin: int = ORIGIN_ROLLOUT):
        """
        Store the full forward trajectory of on-policy samples with strongly
        over- or under-weighted terminals, so they can be replayed exactly
        (get_traj_replay) instead of re-sampled backward.

        NO-OP in a stage with no use for the buffer (replay_in_play), which is
        checked FIRST -- ahead of the residual arithmetic and the flow_states
        transfer, so an unused buffer costs nothing rather than costing the
        expensive part of a managed call.

        ADMISSION is unconditionally uniform over the sane pool (decisions.md
        D5, to_do_rebuild.md Phase 3 step 3). Selection lives entirely at the
        DRAW (buffers.replay_buffer.prioritise, draw_replay_sample): p ~
        delta_plus^kappa with self-normalised IS weights that undo it. A
        residual-scored admission rule would shape the buffer's density on
        top of that correction, re-entering the force spectrum uncorrected
        and counting the residual twice.

        PURGE is hazard (memoryless) + backstop (age) only -- both are
        residual-independent, so p_survive drops out of the IS weight cleanly.
        The old residual-dependent causes (floor: ema_loss corrected below a
        threshold; stalled: a draw count paired with a delta threshold) are
        retired: once the draw itself is prioritised, a corrected row already
        draws at p ~ 0, so they were buying memory, not gradient budget, and
        hazard reclaims that memory without reintroducing a residual-dependent
        survival probability. Their config keys are rejected at LOAD
        (utils._RETIRED_KEYS), not here -- a guard in this function first runs
        at a stage transition, which is hours into a run.

        Not just a variance-reduction gap -- it fabricated evidence. A row
        driven to delta ~ 0 by repeated replay IS the memorisation sensor's
        positive case (birth_loss vs ema_loss); floor/stalled purging it
        early would have deleted the evidence the sensor reads.

        DISPLACEMENT purge (freeing headroom beyond what toxic eviction frees)
        is uniform-random over the live pool, same reasoning: no residual-
        scored cap survives now that admission itself carries none.

        Negative-residual rows are admitted deliberately: they are dormant,
        not dead (delta moves as the policy moves), they draw with p ~ 0 under
        delta_plus so they cost memory rather than gradient budget, and
        filtering them CENSORS rather than reweights -- a row admitted at
        delta < 0 that would have gone positive is unrecoverable.

        Hard exclusions, upstream of admission and applied unconditionally:
        non-finite log_r/resid, and log_r < admit_reward_min. Eligibility is a
        BADNESS criterion, so without a reward floor the buffer's energy
        distribution is unbounded above.

        ADMISSION ALSO WRITES THE THREE PER-ROW COLUMNS, and this is the only
        place replay rows are born. `birth_log_pf` records the generating
        policy's own score for the row -- but only when `on_policy`: the
        eval-site call passes on_policy=False, so those rows are born NaN and
        are excluded from the drift statistic.
        `is_val` flags the held-out split (buffers.replay_buffer.val_frac); it
        is orthogonal to prioritisation because the flag is drawn uniformly and
        eviction is residual-independent, so p_survive still drops out of the
        IS weight. `origin` records WHICH ROLLOUT the row came off (ORIGIN_* in
        buffer.py); it is the caller's to state, because this function cannot
        tell an eval rollout from a fused-step one -- both arrive as fwd_stats
        plus a batch. It is a label, read only by the composition metrics, and
        changes no admission or eviction decision.
        """
        # cfg:harvest -- every scored rollout reaches this call, in every stage; the shard writer keeps its share
        self.harvest_scored_rows(fwd_stats, sample_batch, origin)
        if getattr(self, 'row_store', None) is not None:   # in every stage: the store keeps every scored row
            self._store_admit(fwd_stats, sample_batch, origin, eval_row=origin != ORIGIN_ROLLOUT,
                              drawable=origin == ORIGIN_ROLLOUT)
            return
        in_play = self.replay_in_play()
        if in_play is not self._replay_managed:
            # announced on every flip (both directions) so the transition print
            # is followed by an explicit statement of what the buffer is doing,
            # rather than leaving "is replay churning?" to be inferred from
            # whether replay_buffer_* metrics moved
            self._replay_managed = in_play
            print(f"replay buffer: management {'ON' if in_play else 'OFF'} under stage "
                  f"'{self.protocol.stage.name}'"
                  + ('' if in_play else " -- nothing in it trains replay, draws from it, "
                                        "or probes it (replay_in_play)"))
        if not in_play:
            return

        log_r = fwd_stats['log_r']
        log_pf = fwd_stats['log_pf']
        log_pb = fwd_stats['log_pb']
        log_Z_learned = fwd_stats['log_Z_learned'] if 'log_Z_learned' in fwd_stats else fwd_stats['log_Z']

        # resid stays on CPU: all the eviction logic below runs against the
        # buffer's CPU-resident ema_loss bookkeeping
        log_r_cpu = log_r.cpu()
        resid = ((log_pf - log_pb) - (log_r - log_Z_learned)).cpu()
        # domain-sanity gate: hard-exclude, never throttled (see docstring)
        sane = torch.isfinite(log_r_cpu) & torch.isfinite(resid)

        rb_cfg = self.args.buffers.replay_buffer
        # Absolute reward floor, on the same hard-exclude footing as the
        # finiteness check above: without it a physically garbage state is
        # admitted at full weight the moment the policy is badly calibrated
        # on it. None disables.
        reward_min = getattr(rb_cfg, 'admit_reward_min', None)
        if reward_min is not None:
            # absolute floor: judged on the unreferenced log R (MolecularCrystal.unreferenced_log_r)
            below = sane & (self.energy_function.unreferenced_log_r(log_r_cpu, fwd_stats.get('condition_id'))
                            < float(reward_min))
            self.replay_churn['reward_rejected'] += int(below.sum())
            sane &= ~below

        elig = torch.argwhere(sane).flatten()
        # trajectories go wherever the buffer lives -- no forced D2H when GPU-resident
        flow_states = fwd_stats['flow_states'].detach().to(self.buffer_device)
        # THE TERMINAL FORCE LEGS COLUMN, scored HERE for exactly the rows
        # admitted, and only when the replay loss will use it (replay_loss_coeffs
        # .stored_force_k > 0): one extra reward call with the terminal as a
        # leaf, on the admitted rows only, on every admission path alike
        # (training rollout, bootstrap, eval) -- like the MLIP cost itself, paid
        # only where the loss needs it. Otherwise every row is stored NaN.
        def _force_rows(idx):
            return self._admission_force_legs(fwd_stats, sample_batch, flow_states, idx)

        # --- bootstrap ---
        if not hasattr(self, 'replay_buffer'):
            if elig.numel() == 0:
                return
            add_inds = elig[_uniform_draw(elig.numel(), rb_cfg.max_size)]
            self.replay_buffer = self.buffer_cls(
                sample_batch.subsample_new_batch(add_inds),
                device=self.buffer_device,
                **self._buffer_kwargs(),
                y_fn=self._buffer_y_fn(),
                traj=flow_states[add_inds.to(flow_states.device)],
                init_loss=resid[add_inds].abs(),
                exclude_keys=CHURNED_BUFFER_EXCLUDE_KEYS,
                birth_step=self.step_ind,
                # the bootstrap cohort is up to max_size rows -- flagging it
                # here too is what stops the whole first buffer being trainable
                birth_log_pf=(log_pf.detach().cpu()[add_inds] if on_policy else None),
                is_val=_val_flags(add_inds.numel(), self._replay_val_frac()),
                origin=int(origin),
                force_legs=_force_rows(add_inds),
            )
            self.replay_churn['admitted'] += int(add_inds.numel())
            return

        # Single-pass churn: every eviction source (toxic/TTL, softmax purge)
        # is collected against the CURRENT indexing, then ONE purge_by_index
        # and ONE add run at the end -- purge_by_index rebuilds the whole
        # resident store, so doing it once instead of per-source matters.
        ema = self.replay_buffer.ema_loss
        n = len(self.replay_buffer)

        # EVICTION, two causes -- neither shapes the bulk of the age
        # distribution, which is the point:
        #   hazard    memoryless: evict n/tau rows per call, uniformly at
        #             random -> exponential residence, mean tau, CV ~1. A WIDE
        #             lag distribution, so a strong lowpass on the
        #             policy->buffer->gradient path.
        #   backstop  hard ceiling at backstop_mult * tau, binding on
        #             ~exp(-backstop_mult) of rows. Bounds worst-case staleness
        #             without reshaping the bulk.
        # Both are residual-independent, so p_survive drops out of the IS
        # weight cleanly -- no residual-scored purge cause survives now that
        # the draw itself carries the prioritisation. The keys that drove the
        # old floor/stalled causes are rejected at LOAD (utils._RETIRED_KEYS);
        # tau = 0 here means neither of these two arms, which is why
        # mean_residence_steps is load-bearing rather than optional.
        # Occupancy is emergent (Little's law: n = admit_rate * tau); max_size
        # is a memory guard, not a target. Eviction is proportional to n, so
        # occupancy decays toward the intake equilibrium rather than falling off
        # a cliff at a fixed age. The hazard budget is per manage CALL, matching
        # churn_rate.
        age = self.step_ind - self.replay_buffer.birth_step
        tau = float(getattr(rb_cfg, 'mean_residence_steps', 0) or 0)
        expired_mask = torch.zeros(n, dtype=torch.bool)
        hazard_mask = torch.zeros(n, dtype=torch.bool)
        if tau > 0:
            backstop = int(tau * float(getattr(rb_cfg, 'backstop_mult', 5.0)))
            if backstop > 0:
                expired_mask = age > backstop
            # hazard draws only from rows backstop didn't already claim, so
            # the per-call budget is not silently spent on rows that were
            # leaving anyway
            surv = torch.argwhere(~expired_mask).flatten()
            # THE HAZARD IS PER STEP, NOT PER CALL. This function runs once per
            # forward rollout (plus once per eval), and under fwd_rollout_every
            # those calls are `every` steps apart -- a per-call budget of 1/tau
            # would then give a residence of every*tau steps while the backstop
            # above still compares an age in STEPS, so the two clocks disagreed
            # by exactly `every`. Scaling the budget by the steps elapsed since
            # the last call makes `mean_residence_steps` mean steps on every
            # cadence, and at every=1 reproduces the old 1/tau per fused step.
            # (It also stops the eval-site call, landing on the same step as a
            # fused call, from spending a second full budget: elapsed is 0.)
            last = getattr(self, '_last_replay_manage_step', None)
            elapsed = (self.step_ind - last) if last is not None else 1
            hazard_frac = min(1.0, max(0.0, float(elapsed) / tau))
            n_hazard = int(round(surv.numel() * hazard_frac))
            self._last_replay_manage_step = self.step_ind
            if n_hazard > 0:
                hazard_mask[surv[torch.randperm(surv.numel())[:n_hazard]]] = True

        toxic_mask = expired_mask | hazard_mask
        toxic = torch.argwhere(toxic_mask).flatten()

        # --- cohort telemetry. backstop is tallied as a plain count. Death-vs
        # -birth deltas are tallied on the HAZARD cohort specifically: random
        # eviction is independent of both the loss value and age, so it's the
        # one exit carrying no selection bias in either direction -- it reads
        # the live population. (An age-based TTL cohort would over-sample the
        # long-lived high-|resid| rows the draw protects, which is what made
        # an earlier version of this delta ambiguous between "learning" and
        # "survivor composition".) NB an undrawn row's ema never updates after
        # admission (update_losses only touches drawn rows), so deltas are
        # only defined on the drawn subset; undrawn expiries are counted
        # separately as wasted slots.
        self.replay_cohort['backstop'] += int(expired_mask.sum())
        hazard_cohort = hazard_mask
        n_expired = int(hazard_cohort.sum())
        if n_expired > 0:
            counts = self.replay_buffer.select_counts[hazard_cohort]
            drawn = counts > 0
            delta = (ema[hazard_cohort] - self.replay_buffer.birth_loss[hazard_cohort])[drawn]
            delta = delta[torch.isfinite(delta)]
            self.replay_cohort['expired'] += n_expired
            self.replay_cohort['expired_undrawn'] += int((~drawn).sum())
            self.replay_cohort['expired_drawn'] += int(drawn.sum())
            self.replay_cohort['expired_draws_sum'] += int(counts[drawn].sum())
            self.replay_cohort['expired_delta_sum'] += float(delta.sum())
            self.replay_cohort['expired_delta_n'] += int(delta.numel())

        # --- admission: uniform draw without replacement over this batch's
        # eligible pool, budgeted churn_rate rows PER MANAGE CALL (one call
        # per fwd/fused train step, plus one per eval). SUPPLY-side pacing,
        # deliberately: v1 paced this by elapsed REPLAY steps (demand-side),
        # which deadlocked -- replay only runs on a non-empty buffer, so the
        # admission budget required replay steps while replay steps required
        # admissions. Any TTL mass-expiry during a replay-dormant stage
        # (z_match, replay frac 0.001) zeroed the buffer PERMANENTLY, and
        # buildout then rode the variance blowup into terminal-rewind
        # sawtooths (survival was a race between the z_match stage's duration
        # and the since-retired hard age cap). Supply-side intake
        # runs whether or not replay is training, so the buffer is warm
        # whenever a stage wants to draw from it ---
        # CHURN TRACKS THE LIVE BATCH. `churn_rate` is configured against the ENTRY
        # batch, but grow_batch_size moves the draw underneath it while the occupancy
        # bar is read as len(buffer) / LIVE batch. Frozen churn therefore made a
        # 2.0-batch bar UNREACHABLE -- steady state is
        #     O / B_live = (churn / B_live) * (tau / N_eff)
        # so at churn 1000 against a grown 4000 the bar needed tau/N_eff = 8 while the
        # arms shipped 3, occupancy_min_batches fired forever, and every rr_sep08
        # cadence was dragged to N_eff = churn*tau/(2*B_live) = 0.375*N: 2.7x the
        # intended energy calls, on the one axis the whole design exists to control.
        # Predicted 7.5/18.75/37.5/75 against measured 7.5/18.3/33.1/72.9.
        #
        # Scaling by the ratio preserves what the config MEANT at any live batch:
        # batch_size rows per call where churn == batch (the rr07 contract), and a
        # deliberate fraction where it is less -- the conformer route ships churn 80
        # against batches of 16-1000 and keeps that fraction rather than being
        # silently promoted to store-all.
        # churn_rate 0 = batch_size rows per call, the LIVE batch_size, so growth
        # needs no ratio. That is `churn_rate == batch_size` stated as one value.
        # STORE-ALL ONLY AT fwd repeats 1: a rollout carries batch_size x repeats
        # rows, so at repeats R each call keeps a uniform 1/R of them (at R = 2 a
        # condition keeps both its rows ~1/4 of the time).
        # MUST be tested before the ratio below:
        # 0 * B/entry_b is 0, which would fall through to the max(1, ...) floor
        # and admit a single row per call.
        if float(rb_cfg.churn_rate) <= 0:
            churn_live = int(self.batch_size)
        else:
            entry_b = max(1, int(getattr(self.args, 'batch_size', self.batch_size) or 1))
            churn_live = int(round(float(rb_cfg.churn_rate) * self.batch_size / entry_b))
        n_admit = min(elig.numel(), max(1, churn_live))
        add_inds = elig[_uniform_draw(elig.numel(), n_admit)]

        # --- purge: TTL/toxic eviction frees headroom first; a uniform-random
        # draw over the LIVE incumbents covers whatever admission needs beyond
        # that -- residual-independent, same reasoning as hazard/backstop ---
        headroom = max(0, rb_cfg.max_size - (n - toxic.numel()))
        n_extra_purge = max(0, add_inds.numel() - headroom)
        extra_purge = torch.zeros(0, dtype=torch.long)
        if n_extra_purge > 0:
            live = torch.argwhere(~toxic_mask).flatten()
            extra_purge = live[_uniform_draw(live.numel(), n_extra_purge)]

        purge_idx = torch.cat([toxic, extra_purge])

        if purge_idx.numel() > 0:
            self.replay_buffer.purge_by_index(purge_idx)
            self.replay_churn['evicted'] += int(purge_idx.numel())

        if add_inds.numel() > 0:
            self.replay_buffer.add(
                sample_batch.subsample_new_batch(add_inds),
                traj=flow_states[add_inds.to(flow_states.device)],
                init_loss=resid[add_inds].abs(),
                birth_step=self.step_ind,
                birth_log_pf=(log_pf.detach().cpu()[add_inds] if on_policy else None),
                is_val=_val_flags(add_inds.numel(), self._replay_val_frac()),
                origin=int(origin),
                force_legs=_force_rows(add_inds),
            )
            self.replay_churn['admitted'] += int(add_inds.numel())

    def _admit_eval_rollout(self, fwd_stats, sample_batch, drawable: bool = True):
        """The eval rollout's two buffer admissions, together because only one
        of them is optional. On the store route, one write instead: every scored row, tagged EVAL, drawable only when
        a TB stage scored it (`drawable`); no prior buffer is built.

        The PRIOR buffer always takes it: that store is off-policy by design and
        an eval batch is exactly what it wants.

        The REPLAY buffer takes it only under buffers.replay_buffer
        .admit_from_eval (default true = the behaviour every route shipped
        with). What it admits is a DIFFERENT SAMPLE from the fused step's: the
        eval rollout, at model.sde.T, at eval_num_samples. Admission is capped at
        churn_rate, so at eval_num_samples 10000 with churn_rate = batch 1000 it
        admits 1000 rows per eval against a rollout intake of 1000 per
        fwd_rollout_every steps -- ~17% of the buffer at every 20. Those rows
        are born with a NaN birth_log_pf (on_policy=False below) and are
        excluded from the drift statistic, so the contamination shows up only as
        `replay/policy_drift_covered_frac` sitting at 0.84 rather than 1.

        Gated rather than removed because on the unconditional routes the eval
        rows are a small, deliberately off-policy share of a buffer whose loss
        weight is small; on the conditional route replay carries half the loss
        and the same rows are half a different model's distribution.

        Under the weight average (ema_decay) the eval rows are the averaged policy's draws, not the trained policy's,
        and are never trained on (as in the toy ladder): the store writes them undrawn and non-durable in every stage,
        and the replay buffer does not take them.
        """
        averaged = getattr(self, 'weight_avg', None) is not None
        if getattr(self, 'row_store', None) is not None:
            drawable = bool(drawable) and not averaged
            self.harvest_scored_rows(fwd_stats, sample_batch, ORIGIN_EVAL)
            self._store_admit(fwd_stats, sample_batch, ORIGIN_EVAL, eval_row=True, drawable=drawable,
                              durable=drawable)
            return
        self.manage_prior_buffer(sample_batch)
        if averaged or not bool(getattr(self.args.buffers.replay_buffer, 'admit_from_eval', True)):
            return
        # on_policy=False: these fwd_stats are the eval rollout's, so the rows
        # are born with a NaN birth_log_pf
        self.manage_replay_buffer(fwd_stats, sample_batch, on_policy=False,
                                  origin=ORIGIN_EVAL)

    def settle_seeded_store(self, name, seeded: bool):
        """After `name`'s seed at init (prior_buffer, anchor_buffer). seeded: this launch's seed built the store (it
        was not restored whole from a sidecar). Then its row digest is kept (self._seed_digests), so the checkpointer
        writes the store compactly -- records only, no graphs -- while its rows are still the seed's
        (checkpointing.Checkpointer._store_state), and a compact entry a restore parked is applied onto the rebuilt
        rows (Checkpointer.apply_compact_store, which refuses rows that are not the ones the records belong to). A
        parked entry with no store to receive it raises."""
        parked = (getattr(self, '_compact_records', None) or {}).pop(name, None)
        if parked is not None:
            self.checkpointer.apply_compact_store(name, parked)
        b = getattr(self, name, None)
        if seeded and b is not None and torch.is_tensor(getattr(b, 'x', None)):
            self.__dict__.setdefault('_seed_digests', {})[name] = (
                parked['compact_seed'] if parked is not None else noised_prior.digest(b.x))

    def init_prior_buffer_seed(self):
        """
        Optionally pre-populate self.prior_buffer at init time from the
        prebuilt prior dataset, instead of letting it start empty and fill at
        churn rate (manage_prior_buffer) once a buffers_active stage starts drawing from
        it. buffers.prior_buffer.seed_source:
          'generated'      -- default, unchanged: lazy creation from the first
                              fwd-eval batch, then churn-rate filling
          'prior_dataset'  -- seed from self.prior_dataset.batch (already
                              re-analyzed at init and carrying mol_id after
                              init_identifiers(), so it matches generated
                              candidates' append_batch key set), randomly
                              subsampled to max_size if larger
        Seeding constructs a fresh CrystalBuffer, so every per-sample record
        (ema_loss, select_counts, ema_logw) starts clean: churn/purge
        priorities re-form under the current policy instead of inheriting the
        dataset's own warm-start bookkeeping. Must run after init_identifiers()
        and is skipped when a checkpoint-restored prior_buffer already exists.
        """
        if hasattr(self, 'prior_buffer'):
            return  # already populated from a reloaded checkpoint -- don't clobber it
        if getattr(self, '_store_load', None) is not None:
            return  # the store holds the prior's rows (init_row_store)
        seed_source = getattr(self.args.buffers.prior_buffer, 'seed_source', 'generated')
        if self._prior_static_flag() and not getattr(self, 'prior_is_prenoised', False):
            # nothing enters a static buffer after this seed, so it must be the whole dataset
            n_rows = len(self.prior_dataset) if hasattr(self, 'prior_dataset') else 0
            if seed_source != 'prior_dataset' or n_rows > self.args.buffers.prior_buffer.max_size:
                raise ValueError(
                    f"buffers.prior_buffer.static needs seed_source 'prior_dataset' and max_size >= the "
                    f"prior's rows, since nothing enters the buffer after its seed; got seed_source "
                    f"{seed_source!r}, max_size {self.args.buffers.prior_buffer.max_size}, {n_rows} rows")
        if seed_source != 'prior_dataset':
            return

        for seed_batch in self._prior_dataset_seed_batches(self.args.buffers.prior_buffer.max_size):
            if hasattr(self, 'prior_buffer'):
                self.prior_buffer.add(seed_batch)
            else:
                self.prior_buffer = self._fresh_prior_buffer(seed_batch)
        print(f"Seeded prior_buffer with {len(self.prior_buffer)} prior-dataset samples (fresh loss records)")

    def _prior_dataset_seed_batches(self, limit: int):
        """
        The prior-dataset draw both seeding paths share (init_prior_buffer_seed
        and the reseed_prior_from_dataset stage action): clone, random-subsample
        to `limit` if larger, then give it the exact treatment manage_prior_buffer's
        generated candidates get -- append_batch demands exact key parity, so
        condition_samples attaches `conditions`/`condition_id` (riding along
        into the buffer generically), with the batch's own sg_ind/z_prime
        passed through so prebuilt values are honored rather than resampled;
        then drop the string keys candidates never carry (sample_graphs drops
        them at draw time; identifier was already consumed into mol_id by
        init_identifiers()).

        Yields one batch, or on a compact conformer prior dataset one per chunk of
        rows (_dataset_row_batches), so the draw is never held in full at once;
        the first builds the buffer and the rest are added to it.
        """
        for seed_batch in _dataset_row_batches(self._prior_buffer_seed_source(), limit):
            seed_batch = seed_batch.to(self.device)
            seed_batch, _, _, _ = self.energy_function.condition_samples(
                seed_batch,
                sg_inds=getattr(seed_batch, 'sg_ind', None),
                z_primes=getattr(seed_batch, 'z_prime', None))
            seed_batch = AnchorBuffer._drop_keys(seed_batch, ("smiles", "identifier"))
            yield seed_batch

    def _fresh_prior_buffer(self, seed_batch):
        """Construct a new CrystalBuffer around seed_batch with clean
        per-sample records -- the single construction recipe shared by init
        seeding and seed_prior_from_condition_minima's flush path."""
        return self.buffer_cls(
            seed_batch,
            device=self.buffer_device,
            **self._buffer_kwargs(),
            y_fn=self._buffer_y_fn(),
            exclude_keys=CHURNED_BUFFER_EXCLUDE_KEYS,
        )

    def reseed_prior_from_dataset(self, flush: bool = False):
        """
        Stage action (protocol: 'reseed_prior_from_dataset[:flush]'): re-add the
        prior dataset into prior_buffer with fresh per-sample records -- the
        coverage counterpart to seed_prior_from_anchors:N:flush. A localized
        anchor_seed/z_match runs on the flushed-down buffer (with
        buffers_active off so churn can't re-broaden it); this restores broad
        coverage wholesale at the next stage boundary instead of waiting on
        churn top-ups (~1k/eval window never re-broadens a 150k dataset).

        flush=True REPLACES the buffer with a fresh full-size dataset draw,
        discarding the localized anchor_seed content first. That content is the
        tight noised ball around each condition's single lowest-energy anchor --
        a heavily biased sub-population, all mass at one point -- so adding the
        dataset over it (flush=False) leaves a stripe of it in the reseeded
        buffer (a distinct diagonal cluster in the backward-TB parity plot).
        flush=False (default) is additive: the current (local) content is
        untouched and the dataset draw is subsampled to the remaining headroom.
        """
        if not hasattr(self, 'prior_dataset'):
            return
        current = len(self.prior_buffer) if hasattr(self, 'prior_buffer') else 0
        max_size = self.args.buffers.prior_buffer.max_size
        limit = max_size if flush else max_size - current
        if limit <= 0:
            return
        replace = flush or not hasattr(self, 'prior_buffer')
        n_seeded = 0
        for seed_batch in self._prior_dataset_seed_batches(limit):
            if replace:
                self.prior_buffer = self._fresh_prior_buffer(seed_batch)
                replace = False
            else:
                self.prior_buffer.add(seed_batch)
            n_seeded += int(seed_batch.num_graphs)
        self.prior_churn['from_seed'] += n_seeded
        mode = '(flush, replaced)' if flush else '(additive)'
        print(f"reseed_prior_from_dataset {mode}: prior_buffer {current} -> {len(self.prior_buffer)} rows "
              f"({'replaced with ' if flush else '+'}{n_seeded} prior-dataset samples, "
              f"fresh loss records)")

    def apply_anchor_buffer_policy(self, source):
        """Re-assert the anchor buffer's config-owned policy. CALL AFTER EVERY
        CONSTRUCTION -- the config seed, the lazy bootstrap, and every restore
        from the buffer sidecar.

        CONFIG OWNS BEHAVIOUR; STATE DICTS DO NOT. `frozen` is deliberately not
        serialised: a run resumed under a config that no longer freezes must not
        stay frozen, and vice versa.

        THE RESUME HOLE THIS CLOSES. `AnchorBuffer.from_state_dict` restores
        `ema_loss` verbatim, and re-seeding is blocked once the buffer exists,
        so a chained run whose earlier leg ran with the surprise sweep enabled
        would come back holding a fully-populated priority vector that nothing
        can ever update again -- permanently stale weights masquerading as live
        ones. Worse than uniform, and silent. So when NO writer is enabled the
        vector is blanked back to all-NaN, which is the only state
        `_loss_weights` treats as uniform: a PARTIALLY-NaN vector is not
        neutral, it fills the NaN rows with the 0.90 quantile of the rest.
        """
        buf = getattr(self, 'anchor_buffer', None)
        if buf is None:
            return
        # THE STORED ENERGY MUST BE E_anchor on a run with a prior_flow. A store
        # without the stamp was written before the anchor currency existed and
        # holds each row's MIXED energy at its admission-time lambda, which thin and
        # admit would compare against the lambda=1 minimum; nothing on the row says
        # which lambda it was. A lambda-free run is unaffected: its stored energy
        # always was E_anchor. Both constructors stamp, so this can only fire on a
        # sidecar restore.
        currency = getattr(buf, 'energy_currency', None)
        if (getattr(getattr(self, 'energy_function', None), 'prior_flow', None) is not None
                and currency != ANCHOR_ENERGY_CURRENCY):
            raise BufferCurrencyError(
                f"anchor_buffer [{source}] ({len(buf)} rows) records energy_currency="
                f"{currency!r}, not {ANCHOR_ENERGY_CURRENCY!r}, on a run whose energy "
                f"function carries a prior_flow: its stored energies are lambda-mixed "
                f"totals at each row's admission-time lambda, not the lambda=1 anchor "
                f"currency best_energy_phys is kept in. Start from a weights-only load "
                f"(the anchor buffer is re-seeded), or delete the sidecar's anchor store.")
        cfg = self.args.buffers.anchor_buffer
        buf.frozen = bool(getattr(cfg, 'frozen', False))

        if bool(getattr(cfg, 'online_loss_flow', False)):
            raise NotImplementedError(
                "buffers.anchor_buffer.online_loss_flow: true is not implemented. The "
                "per-draw priority update it names was removed from this codebase "
                "(it only touched drawn rows, and roughly three quarters of anchors "
                "are never drawn in a run, so it cannot serve the coverage purpose "
                "the periodic sweep serves). The key exists so the choice is explicit "
                "rather than absent; set it false, or implement the flow before "
                "enabling it.")

        writers_live = int(getattr(cfg, 'refresh_every_n_evals', 0) or 0) > 0
        if not writers_live:
            import torch as _t
            already = bool(_t.isnan(buf.ema_loss).all())
            buf.ema_loss = _t.full_like(buf.ema_loss, float('nan'))
            buf.birth_loss = _t.full_like(buf.birth_loss, float('nan'))
            if not already:
                print(f"anchor_buffer [{source}]: no priority writer is enabled "
                      f"(refresh_every_n_evals={getattr(cfg, 'refresh_every_n_evals', None)}, "
                      f"online_loss_flow=False), so ema_loss is blanked to NaN -- the "
                      f"anchor draw is UNIFORM. Restored priorities would otherwise be "
                      f"frozen at a stale value nothing can refresh.")
        print(f"anchor_buffer [{source}]: frozen={buf.frozen}, "
              f"refresh_every_n_evals={getattr(cfg, 'refresh_every_n_evals', None)}, "
              f"rows={len(buf)}")
        # The tile sidecar is keyed to THIS anchor set, so it is read here -- the one
        # place every construction and every restore passes through -- and not at a
        # fixed point in init, which the resume path does not reach in the same order.
        if getattr(cfg, 'tile', 'iso') == 'shaped':
            self._load_anchor_tile(source)
        elif getattr(cfg, 'tile', 'iso') == 'metric':
            self._metric_noise_log_range()   # refuse a missing or malformed range at construction, not at the first draw

    def _load_anchor_tile(self, source):
        """Read buffers.anchor_buffer.shape_path and bind it to the LIVE anchor set.

        Four checks, each fatal: the file exists, format_version == 1, the row count
        matches the anchor buffer, and anchor_x_sha1 matches the sha1 of the live
        anchor_buffer.x taken over its contiguous float32 bytes. There is no fallback
        to the isotropic draw -- a tile bound to a different anchor set would jitter
        every row around another anchor's minimum and nothing downstream would say so.
        """
        import hashlib

        cfg = self.args.buffers.anchor_buffer
        buf = self.anchor_buffer
        path = getattr(cfg, 'shape_path', None)
        if not path:
            raise ValueError(
                "buffers.anchor_buffer.tile is 'shaped' but shape_path is unset.")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"anchor tile sidecar not found: {path} (buffers.anchor_buffer.shape_path)")
        d = torch.load(path, map_location='cpu', weights_only=False)

        version = d.get('format_version')
        if version != 1:
            raise ValueError(
                f"anchor tile sidecar {path} has format_version={version!r}, expected 1.")
        n = len(buf)
        if int(d['n']) != n:
            raise ValueError(
                f"anchor tile sidecar {path} holds n={int(d['n'])} rows against an anchor "
                f"buffer [{source}] of {n}. The tile is per-anchor and positional.")
        live_sha = hashlib.sha1(
            buf.x.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()
        if d.get('anchor_x_sha1') != live_sha:
            raise ValueError(
                f"anchor tile sidecar {path} was built for a different anchor set: it "
                f"records anchor_x_sha1={d.get('anchor_x_sha1')!r}, the live anchor_buffer.x "
                f"[{source}] hashes to {live_sha!r}. Rebuild the sidecar against this "
                f"anchor set.")
        dim = int(d['dim'])
        if int(buf.x.shape[1]) != dim:
            raise ValueError(
                f"anchor tile sidecar {path} holds dim={dim} against anchor latents of "
                f"width {int(buf.x.shape[1])}.")

        temperature = float(getattr(cfg, 'tile_temperature', 1.0))
        width_cap = float(getattr(cfg, 'tile_width_cap', 0.15))
        self._anchor_tile = {
            'x_min': d['x_min'].to(self.device, torch.float32),
            'evals': d['evals'].to(self.device, torch.float32),
            'evecs': d['evecs'].to(self.device, torch.float32),
            'temperature': temperature,
            'width_cap': width_cap,
        }
        print(f"anchor tile: shaped, n={n}, sha ok, tile_temperature={temperature}, "
              f"width_cap={width_cap}")

    def init_anchor_buffer_seed(self):
        """
        Optionally pre-populate self.anchor_buffer at init time instead of
        letting screen_and_admit_anchors's lazy bootstrap build it from the
        first fwd-eval-sampled batch (its `if not hasattr(self,
        'anchor_buffer')` branch). buffers.anchor_buffer.seed_source:
          'generated'      -- default, unchanged: lazy bootstrap from generated samples
          'prior_dataset'  -- seed from self.prior_dataset, the real high-quality
                              dataset already loaded for backward training
          <a path>         -- anything else is treated as a path and torch.load'd
                              the same way molecules_path/prior_path are, for
                              side-loading a curated set of good seeds
        Since screen_and_admit_anchors only bootstraps when self.anchor_buffer
        doesn't exist yet, pre-populating it here fully replaces that path --
        no changes needed there. Seed entries carry no rollout-based surprise
        measurement (original_surprise is left NaN, per AnchorBuffer's legacy
        fallback), so they're immune to thin()'s original-surprise-ranked
        hard-cap backstop until they're confirmed/re-admitted through normal
        training.
        """
        if hasattr(self, 'anchor_buffer'):
            return  # already populated from a reloaded checkpoint -- don't clobber it
        if getattr(self, '_store_load', None) is not None:
            return  # init_row_store warms the tracker's floors from every stored row

        cfg = self.args.buffers.anchor_buffer
        seed_source = getattr(cfg, 'seed_source', 'generated')
        # seed_floors_only: score the seed rows only to warm condition_log_z's per-condition energy floors (the
        # Excess Energy readouts and the admission gates measure against them), in chunks of ANCHOR_FLOOR_CHUNK_ROWS,
        # and build no anchor buffer. Under frozen, screen_and_admit_anchors then admits nothing (the seeded buffer
        # would have been frozen); otherwise it bootstraps one from generated samples, as under seed_source
        # 'generated'. For a stage that never reads the anchor buffer (MLE) on a prior too large for a second GPU copy
        # (pool8sg4_nov20: 30.6M rows).
        floors_only = bool(getattr(cfg, 'seed_floors_only', False))
        if seed_source == 'generated':
            if floors_only:
                raise ValueError("buffers.anchor_buffer.seed_floors_only needs seed_source 'prior_dataset' (or a "
                                 "path): with 'generated' there are no seed rows to take floors from")
            return
        if floors_only and not hasattr(self, 'condition_log_z'):
            raise ValueError("buffers.anchor_buffer.seed_floors_only warms condition_log_z's floors, and this run "
                             "builds no condition_log_z tracker")

        if seed_source == 'prior_dataset' and floors_only:
            seed_batches = (b.to(self.device) for b in _dataset_row_chunks(self.prior_dataset, ANCHOR_FLOOR_CHUNK_ROWS))
        elif seed_source == 'prior_dataset':
            # one batch, or one per chunk of a compact conformer prior dataset
            seed_batches = (b.to(self.device) for b in _dataset_row_batches(self.prior_dataset))
        else:
            seed_data = torch.load(seed_source, weights_only=False)
            if isinstance(seed_data, dict):
                seed_data = seed_data.get('equalized_prior', seed_data.get('prior', seed_data))
            seed_batch = collate_data_list(seed_data, max_z_prime=max(self.args.z_primes)) \
                if isinstance(seed_data, list) else seed_data
            self._refuse_mirrored_rows(seed_batch, seed_source, 'buffers.anchor_buffer.seed_source')
            seed_batch = seed_batch.to(self.device)
            # Strip lazily-built caches before anything computes off a
            # side-loaded batch. See buffer.strip_lazy_sg_caches for why.
            strip_lazy_sg_caches(seed_batch)
            _, seed_batch = self.energy_function.batched_analyze_crystal_batch(
                self._batch_latents(seed_batch), seed_batch,
                self.args.energy_config.temperature * torch.ones(
                    seed_batch.num_graphs, dtype=torch.float32, device=self.device),
                return_batch=True, internal_oom_recovery=True)
            seed_batches = [seed_batch.to(self.device)]

        n_floor_rows = n_floor_chunks = 0
        if floors_only:
            # update_best_energy counts a condition whose minimum falls in a later chunk as a discovered improvement;
            # the one-batch seed counts every condition as a first visit only. Kept and restored after the loop.
            _tr = self.condition_log_z
            _discovery = {k: getattr(_tr, k) for k in ('_window_improved', '_window_depth', 'minima_improved_total',
                                                         'minima_depth_total')}
        for seed_batch in seed_batches:
            # condition_samples resolves condition_id through mol_id (the dense
            # integer init_identifiers() minted per identifier string), not the
            # identifier itself. A side-loaded seed batch never went through
            # init_identifiers(), so without this mapping every entry would
            # collapse onto molecule index 0 (condition_samples' legacy fallback)
            # and be tracked under the wrong condition -- and mol_id-less entries
            # would break append_batch key parity against generated candidates,
            # which do carry mol_id. Registry misses are fatal: they mean
            # seed_source wasn't prepared alongside molecules_path/prior_path.
            if not hasattr(seed_batch, 'mol_id'):
                if not hasattr(seed_batch, 'identifier'):
                    raise KeyError(
                        "anchor seed batch has neither mol_id nor identifier -- can't resolve "
                        "condition_id; regenerate seed_source with generate_toy_prior.py")
                missing = sorted({ident for ident in seed_batch.identifier
                                  if ident not in self.identifier_registry})
                if missing:
                    raise KeyError(
                        f"anchor seed batch has {len(missing)} identifiers absent from the identifier "
                        f"registry (e.g. {missing[0]!r}) -- seed_source must be prepared with the same "
                        f"identifiers as molecules_path/prior_path")
                seed_batch.add_graph_attr(
                    torch.tensor([self.identifier_registry[ident] for ident in seed_batch.identifier],
                                 dtype=torch.long, device=seed_batch.device),
                    'mol_id')

            seed_batch, log_T_tensor, condition, condition_id = self.energy_function.condition_samples(
                seed_batch, sg_inds=getattr(seed_batch, 'sg_ind', None), z_primes=getattr(seed_batch, 'z_prime', None))
            temperature = 10 ** log_T_tensor
            if getattr(self.energy_function, 'prior_flow', None) is not None:
                # _anchor_energy below reads the legs off the rows, so they must be the
                # legs of THIS rescore (at each row's conditioned temperature), not the
                # ones the source batch was analysed with. Written back the same way
                # analyze_crystal_batch attaches every ens_dict key.
                reward, ens_dict = self.energy_function.prebuilt_sample_to_reward(
                    seed_batch, temperature, return_ens_dict=True)
                for key in ens_dict.keys():
                    setattr(seed_batch, key, ens_dict[key].cpu().detach())
            else:
                reward = self.energy_function.prebuilt_sample_to_reward(seed_batch, temperature)
            energy = -reward.detach() * temperature
            energy_anchor, energy_phys = self._anchor_energy(seed_batch, energy)

            # Warm each seeded condition's Emin(c) from these on-target seed
            # energies. The anchor buffer and condition_log_z are distinct objects:
            # seeding the former does NOT inform the latter, and BOTH the admission
            # plausibility gate (screen_and_admit_anchors) and thin()'s purge gate
            # calibrate against best_energy_phys(c), not against the anchor buffer's own
            # energies. Without this, best_energy(c) stays inf until the terminal stage's prior
            # churn warms it from broad, high-energy prior-model samples -- which
            # then admits (and can't purge) those bad samples as each condition's
            # "per-condition best", exactly the behaviour these good seeds are meant
            # to pre-empt. best_energy is a protocol-independent running min, so
            # folding in real scored seed samples is always valid.
            if hasattr(self, 'condition_log_z'):
                self.condition_log_z.update_best_energy(condition_id, energy, energy_phys=energy_phys)
            if floors_only:
                n_floor_rows += int(seed_batch.num_graphs)
                n_floor_chunks += 1
                continue

            # Generated candidates arrive without the string keys (sample_graphs
            # drops them at draw time), and append_batch demands key parity, so the
            # resident batch must not carry them either. identifier has already
            # been consumed into mol_id above. symmetry_operators is NOT dropped:
            # unlike the strings, condition_samples' reset_sg_info re-attaches it
            # per graph, so candidates always carry it and parity needs it kept.
            seed_batch = AnchorBuffer._drop_keys(seed_batch, ("smiles", "identifier"))
            if hasattr(self, 'anchor_buffer'):
                self.anchor_buffer.add(seed_batch, reward=reward.cpu(), energy=energy_anchor.cpu())
                continue
            self.anchor_buffer = self.anchor_buffer_cls(
                seed_batch,  # function-owned transient; the buffer moves it to buffer_device itself
                device=self.buffer_device,
                reward=reward.cpu(),
                energy=energy_anchor.cpu(),
                **self._buffer_kwargs(),
                exclude_keys=BULKY_ATTR_EXCLUDE_KEYS,
            )
        if floors_only:
            for k, v in _discovery.items():
                setattr(self.condition_log_z, k, v)
            seen = int(torch.isfinite(self.condition_log_z.best_energy_phys).sum())
            later = ("no admission while frozen" if bool(getattr(cfg, 'frozen', False))
                     else "bootstraps from generated samples")
            print(f"anchor_buffer seed_floors_only: {n_floor_rows} {seed_source} rows scored in {n_floor_chunks} "
                  f"chunk(s); condition_log_z floors set for {seen} conditions; no anchor buffer built ({later})",
                  flush=True)
            return
        self.apply_anchor_buffer_policy('config seed')


    @torch.no_grad()
    def screen_and_admit_anchors(self, sample_batch, log_r, energy, log_pf_est):
        """
        Promote a state to the anchor buffer iff it has good Boltzmann weight
        (energy near Emin(c)) AND the forward policy under-samples it relative
        to that weight.

        "Surprise" is the TB residual, 0 at the fixed point:

            surprise = log_Z(c) + log_pf - log_pb - log_r

        surprise << 0 = an under-weighted high-reward mode. log_r and log_Z(c)
        are deterministic given (x, condition), so centring adds no rollout
        variance to log_pf - log_pb.

        Two stages:
          1. screen   energy pre-filter AND the surprise gate, both pure tensor
                      comparisons. Uses the free k=1 log_pf_est from
                      fwd_eval_sampling, so no backward rollout is spent.
                      Candidates whose condition has no warmed-up log_Z(c) are
                      held back -- the axis is not trustworthy yet.
          2. confirm  K backward rollouts (IWAE/logsumexp) on survivors only,
                      through the SAME residual form. Dominated by the best
                      rollout, so one unlucky trajectory cannot fake surprise.

        Called on both prior-model batches and on-policy eval batches, via
        fwd_eval_sampling's single call site, so one criterion gates both.
        top_up_prior_from_anchors' record-breaker children bypass it: a strictly
        deeper version of an admitted anchor needs no novelty judgement, and
        energies are real so a damaged policy cannot fake one.

        Behind a policy-health gate (health_gate_floor / health_gate_ceiling):
        admissions pause while the ruler is miscalibrated, which also means they
        pause through early buildout and briefly after stage transitions.

        original_surprise is stored frozen at admission and used by thin() to
        rank the buffer; AnchorBuffer.admit's dup_cutoff is a literal-duplicate
        catch on the confirmed set, not a novelty judgement.
        """
        if not hasattr(self, 'condition_log_z'):
            # no tracker yet (anything sampled before init_condition_log_z;
            # every condition_log_z use on that path is hasattr-gated, see
            # train()) means no warmed-up log_Z(c) axis, which is exactly the
            # all-False z_mask case -> nothing to screen
            return
        if getattr(getattr(self, 'anchor_buffer', None), 'frozen', False):
            # buffers.anchor_buffer.frozen (set on the buffer by
            # apply_anchor_buffer_policy): AnchorBuffer.admit returns 0 and thin
            # returns without acting, so no screen and no confirm rollouts. The
            # funnel, admitted count and confirm spread are never set, so
            # log_buffer_stats publishes none of them. A buffer not yet built
            # (seed_source 'generated') still takes the lazy-bootstrap constructor.
            return
        cfg = self.args.buffers.anchor_buffer
        if (not hasattr(self, 'anchor_buffer') and bool(getattr(cfg, 'seed_floors_only', False))
                and bool(getattr(cfg, 'frozen', False))):
            # seed_floors_only built no buffer, but frozen asks for none to be admitted to: the seed's buffer would
            # have been frozen here, so the run screens nothing and never lazily bootstraps one from generated rows
            return
        # admission count accumulated since the last log_buffer_stats read
        # (which zeroes it): this runs more than once per eval cycle (the eval
        # batch at evaluation(), then manage_prior_buffer's prior batch), so a
        # plain per-call value would be clobbered by whichever call runs last
        # -- systematically the prior batch, whose unsurprising samples the
        # gate correctly rejects, making the logged count read 0 while the
        # buffer grows
        self.last_anchor_admitted = getattr(self, 'last_anchor_admitted', 0)
        # admission funnel, same accumulate-then-drain contract as the count
        # above (log_buffer_stats reads and zeroes it): calls, calls stopped at
        # the health gate, then rows surviving each gate in order
        if not hasattr(self, '_anchor_funnel'):
            self._anchor_funnel = dict.fromkeys(
                ('calls', 'health_blocked', 'candidates', 'in_window', 'warm',
                 'screened', 'confirmed'), 0)
        funnel = self._anchor_funnel
        funnel['calls'] += 1
        # Policy-health gate: refuse to adjudicate novelty while the ruler is
        # broken. Surprise is measured THROUGH the live policy's log_pf, so a
        # damaged policy reads its own log_pf collapse as fake surprise on
        # everything, and the resulting flood outruns condition_log_z's
        # absorption (which cancels a uniform shift only after its half-life).
        #
        # Two channels, both naming a fwd metric in config so the ruler can be
        # swapped without a code change: FLOOR blocks when its metric falls
        # below the bar, CEILING when |its metric| rises above. Bars are named
        # for their ROLE (health_gate_floor / _ceiling), not for a metric, so a
        # swap cannot leave a bar named after the metric it no longer uses.
        # A cold channel abstains rather than blocks, so warm-start seeding is
        # unaffected. floor_metric: null disables that channel.
        #
        # ⚠ A BAR DOES NOT SURVIVE A RULER SWAP. tb_resid_clipped is signed and
        # beta-bounded and its 0.5 is the Z-currency bar z_calibration holds;
        # tb_err_worst is an unbounded RMS reading 18-21 when healthy. Change
        # metric and bar together or not at all.
        floor_name = getattr(cfg, 'health_gate_floor_metric', 'r2')
        ceil_name = getattr(cfg, 'health_gate_ceiling_metric', 'tb_resid_clipped')
        floor_bar = getattr(cfg, 'health_gate_floor', 0.9)
        ceil_bar = getattr(cfg, 'health_gate_ceiling', 0.5)
        floor_val = self.metric_tracker.get('fwd', floor_name) if floor_bar is not None else None
        ceil_val = self.metric_tracker.get('fwd', ceil_name) if ceil_bar is not None else None
        if ((floor_val is not None and floor_val < float(floor_bar))
                or (ceil_val is not None and abs(ceil_val) > float(ceil_bar))):
            funnel['health_blocked'] += 1
            return
        log_r = torch.as_tensor(log_r).detach().to(self.device).flatten()
        energy = torch.as_tensor(energy).detach().to(self.device).flatten()
        log_pf_est = torch.as_tensor(log_pf_est).detach().to(self.device).flatten()
        if energy.numel() == 0:
            return
        # the anchor currency, for the screen window and the energy stored on
        # admission; the surprise terms below stay on log_r (the TB residual
        # against the target actually being sampled)
        energy_anchor, _ = self._anchor_energy(sample_batch, energy)

        sample_batch = sample_batch.clone().to(self.device)
        condition = sample_batch.conditions.detach().to(self.device)
        condition_id = sample_batch.condition_id.detach().to(self.device).flatten()

        best_phys = self.condition_log_z.best_energy_phys.to(self.device)[condition_id]
        visited = torch.isfinite(best_phys)
        plausible = visited & (energy_anchor < best_phys + cfg.screen_energy_window)

        # per-condition log Z (stable ema_logw target) anchoring the TB-residual
        # axis; z_mask is False for conditions not yet warmed up, where the
        # axis -- and therefore the gate -- can't be trusted.
        log_Z_c, z_mask = self.condition_log_z.lookup(condition_id)
        log_Z_c = log_Z_c.to(self.device)
        z_mask = z_mask.to(self.device)
        # one host sync for both mask counts
        in_window, warm = torch.stack([plausible.sum(), (plausible & z_mask).sum()]).tolist()
        funnel['candidates'] += energy.numel()
        funnel['in_window'] += in_window
        funnel['warm'] += warm

        # TB residual from the free k=1 forward-path estimate of log_pf - log_pb.
        # No backward rollout spent screening; confirm below re-checks
        # survivors with the proper K-sample IWAE under the same residual
        # form, so this cheap gate only narrows the confirm set.
        screen_surprise = log_Z_c + log_pf_est - log_r
        screen_idx = torch.nonzero(
            plausible & z_mask & (screen_surprise < cfg.surprise_cutoff),
            as_tuple=False).flatten()
        funnel['screened'] += screen_idx.numel()
        if screen_idx.numel() == 0:
            return

        eval_discretizer = get_discretizer(trajectory_T(self.args))
        latents = self._batch_latents(sample_batch)

        K = cfg.confirm_k
        n_cand = screen_idx.numel()
        # ONE subsample, not two. With a single screened candidate the intermediate batch has
        # one graph, whose per-graph [1, X] tensors every batch op reads as SHARED metadata --
        # so the second subsample passed them through untiled and the K-row batch carried one
        # row of dof_atoms / state_mask for K graphs.
        tile = torch.arange(n_cand, device=self.device).repeat_interleave(K)
        tiled_batch = sample_batch.subsample_new_batch(screen_idx[tile])

        _, c_log_pfs, c_log_pbs, _ = self.gfn_model.get_traj_bwd(
            latents[screen_idx][tile], eval_discretizer,
            condition[screen_idx][tile], tiled_batch)
        log_w_k, log_p_hat = log_pf_estimate(c_log_pfs.sum(-1), c_log_pbs.sum(-1), K)

        # same TB-residual axis as the screen gate, now on the accurate
        # K-sample log_p_hat (IWAE estimate of log_pf - log_pb) instead of the
        # k=1 screen estimate.
        confirm_surprise = log_Z_c[screen_idx] + log_p_hat - log_r[screen_idx]
        confirmed_local = torch.nonzero(confirm_surprise < cfg.confirm_cutoff, as_tuple=False).flatten()
        funnel['confirmed'] += confirmed_local.numel()
        if confirmed_local.numel() == 0:
            return
        confirmed_idx = screen_idx[confirmed_local]

        spread = (log_w_k.max(dim=1).values - log_w_k.min(dim=1).values)[confirmed_local]
        self.last_anchor_confirm_spread = spread.mean().item()

        # store the TB residual itself, not -log_p_hat: sign flipped so larger
        # = more surprising, matching thin()'s "drop lowest first".
        original_surprise = (-confirm_surprise[confirmed_local]).cpu()
        admit_batch = sample_batch.subsample_new_batch(confirmed_idx).cpu()
        admit_reward = log_r[confirmed_idx].cpu()
        admit_energy = energy_anchor[confirmed_idx].cpu()

        if not hasattr(self, 'anchor_buffer'):
            self.anchor_buffer = self.anchor_buffer_cls(
                admit_batch, device=self.buffer_device,
                reward=admit_reward, energy=admit_energy,
                original_surprise=original_surprise,
                **self._buffer_kwargs(),
                exclude_keys=BULKY_ATTR_EXCLUDE_KEYS,
            )
            self.last_anchor_admitted += len(self.anchor_buffer)
            self.apply_anchor_buffer_policy('lazy bootstrap')
            return

        self.last_anchor_admitted += self.anchor_buffer.admit(
            admit_batch, admit_reward, admit_energy,
            dup_cutoff=cfg.dup_cutoff, admit_range=None,
            original_surprise=original_surprise,
        )

        if len(self.anchor_buffer) > cfg.max_size:
            self.anchor_buffer.thin(
                self.condition_log_z.best_energy_phys,
                energy_window=cfg.thin_energy_window,
                max_size=cfg.max_size,
            )

    def sample_from_prior(self, num_samples):
        """``(metrics, sample_batch)`` drawn from the route's prior sampler. The crystal
        route has none (_has_prior_sampler is False), so nothing here calls this; a route
        that has one (ConformerModeller) overrides both."""
        raise NotImplementedError('this route has no prior sampler (_has_prior_sampler)')

    def grow_prior_buffer(self):
        """Ungated init-time fill from the prior sampler up to prior_buffer.min_size rows.
        Reached only where _has_prior_sampler() is True (train())."""
        if not hasattr(self, 'prior_buffer'):
            buffer_length = 0
        else:
            buffer_length = len(self.prior_buffer)

        missing = self.args.buffers.prior_buffer.max_size - buffer_length
        num_samples = min(self.args.buffers.prior_buffer.min_size, missing)
        if num_samples > 0:
            metrics, sample_batch = self.sample_from_prior(num_samples)

            if not hasattr(self, 'prior_buffer'):
                self.prior_buffer = self.buffer_cls(
                    sample_batch,
                    device=self.buffer_device,
                    **self._buffer_kwargs(),
                    y_fn=self._buffer_y_fn(),
                    exclude_keys=CHURNED_BUFFER_EXCLUDE_KEYS,
                )
            else:
                self.prior_buffer.add(sample_batch)
            # ungated fill (no admission gate on this path) -- tracked separately
            # so it can't be mistaken for the prior model earning its churn budget
            self.prior_churn['from_seed'] += int(num_samples)

    def _fwd_eval_summary(self, pooled):
        """Writes the eval's pooled summary into `pooled` (nonfinite_rows, nonfinite_frac, log_Z, log_Z_lb,
        log_Z_learned) from its per-row log_r, log_pfs, log_pbs and log_flow; returns the per-row log weight. Fresh and
        pool-fed evals both come through here."""
        # Z estimates computed ONCE over the pooled trajectories
        log_weight = pooled['log_r'] + pooled['log_pbs'].sum(-1) - pooled['log_pfs'].sum(-1)

        # POOLED AGGREGATES ARE COMPUTED OVER THE FINITE ROWS ONLY, and the reason is
        # that NaN is CONTAGIOUS through a reduction in a way a wrong number is not.
        # logmeanexp and mean both return NaN if a SINGLE row is NaN, so one crashed
        # sample out of eval_num_samples would take out this eval's entire log_Z --
        # and a NaN metric then fails every threshold comparison in BOTH directions,
        # so a stage gate reading it never fires. That is the silent-stall mode, and
        # it has happened here before (1,579 consecutive non-finite steps, ~13 h, on
        # the QM9 conditional route). A failed MLIP forward substitutes NaN
        # deliberately (uma_utils._crashed_energy); localising it to the rows it
        # actually ruined is what keeps the rest of the eval readable.
        finite_w = torch.isfinite(log_weight)
        n_bad = int((~finite_w).sum())
        if n_bad:
            print(f"eval: {n_bad}/{log_weight.numel()} non-finite log-weights excluded "
                  f"from pooled Z estimates (check energy/uma_crash_rows)")
        # reported ALWAYS, including 0 -- an absent key reads as "not instrumented"
        pooled['nonfinite_rows'] = torch.tensor(float(n_bad))
        pooled['nonfinite_frac'] = torch.tensor(n_bad / max(log_weight.numel(), 1))
        # all-bad is left to produce NaN rather than a fabricated finite number: at
        # that point there is no measurement to report and pretending otherwise is
        # the original defect in a new place
        good_w = log_weight[finite_w] if n_bad and finite_w.any() else log_weight
        pooled['log_Z'] = logmeanexp(good_w)
        pooled['log_Z_lb'] = good_w.mean()
        pooled['log_Z_learned'] = pooled['log_flow'][:, 0]
        return log_weight

    @torch.no_grad()
    def fwd_eval_sampling(self, model, eval_discretizer, override_num_samples: Optional[int] = None,
                          dataset=None, side_effects: bool = True, panel=None, temperatures=None):
        """
        On-policy evaluation sampling.

        dataset: condition source, defaulting to mol_dataset. Pass test_mol_dataset
        to run the same protocol against held-out conditions.

        side_effects: when False this pass updates NOTHING -- no condition_log_z
        best-energy, no anchor screen/admit, no eval-timing writes. Required for the
        held-out pass: both update paths below would otherwise fold test conditions
        into training state (tracker Emin(c), anchor buffer, and transitively
        prior-buffer churn, since manage_prior_buffer consumes the same pooled
        batch), which is exactly what a held-out set must never touch.

        panel: (rows, space groups), a fixed draw of `dataset`'s rows, each row scored in its given group
        (_store_heldout_panel). On the store route the training draw reads the condition's template and is never
        oriented.

        temperatures: kT values; each row takes one, stratified (_draw_temperatures), in place of the run's
        temperature (bootstrap_z_offset in a stage setting `temperatures`).
        """
        dataset = self.mol_dataset if dataset is None else dataset
        if side_effects:
            self.times['eval_sampling_start'] = time()

        acc = defaultdict(list)
        sample_batch = None
        n_collected = 0

        if override_num_samples is not None:
            num_samples = override_num_samples
        else:
            num_samples = self.args.eval_num_samples

        while n_collected < num_samples:
            # eval_draw_size(), NOT batch_size: this loop retries on OOM and the
            # ONLY thing that shrinks the retry is the eval cap. Reading the train
            # batch here made every retry reissue the same allocation -- p4_mace_mle
            # asked for 45 GiB at eval draws of 8, 5, 3 and 1 alike.
            bsz = min(num_samples - n_collected, self.eval_draw_size())
            try:
                sg_inds = z_primes = None
                if panel is not None:
                    at = torch.arange(n_collected, n_collected + bsz)
                    mol_batch = dataset.sample_graphs_at(panel[0][at].numpy()).to(self.device)
                    sg_inds = panel[1][at].to(self.device)
                elif getattr(self, 'row_store', None) is not None:
                    mol_batch = self._store_condition_batch(next(dataset.loader(bsz, mode='graphs'))).to(self.device)
                    sg_inds = mol_batch.sg_ind.reshape(-1).long()
                    z_primes = mol_batch.z_prime.reshape(-1).long()
                else:
                    mol_batch = next(dataset.loader(bsz, mode='graphs'))
                    mol_batch = mol_batch.to(self.device)
                    mol_batch.orient_molecule(mode='standard')
                init_state = get_gfn_init_state(bsz,
                                                self.energy_function.data_ndim, self.device)

                if (self.args.temperature_conditioning
                        and getattr(self.energy_function, 'untagged_temperature', None) is None):
                    u = torch.rand(mol_batch.num_graphs, dtype=torch.float32, device=self.device)
                    # Transform to [log_low, log_high]
                    random_log_T_tensor = (self.energy_function.log_temperature_range[0] + u *
                                           (
                                                   self.energy_function.log_temperature_range[1] -
                                                   self.energy_function.log_temperature_range[
                                                       0]))

                    random_temperatures = 10 ** random_log_T_tensor
                    temperatures_i = random_temperatures

                elif temperatures is not None:
                    temperatures_i = self._draw_temperatures(temperatures, int(mol_batch.num_graphs)).to(self.device)
                else:   # the store route's untagged draws take the run's temperature (MolecularCrystal.untagged_temperature)
                    temperatures_i = self.energy_function.temperature * torch.ones(mol_batch.num_graphs,
                                                                                   dtype=torch.float32,
                                                                                   device=self.device)

                # the policy stays in training mode here; under NF frames the draws present the standard frame
                # (NFPolicy.standard_frames), as the density readouts' eval mode does
                frame = getattr(model, 'standard_frames', None)
                with (frame() if frame is not None else contextlib.nullcontext()):
                    out = sample_eval_fwd_trajs(init_state, model, eval_discretizer,
                                                self.energy_function, mol_batch,
                                                no_conditioning=False,
                                                sg_inds=sg_inds, z_primes=z_primes,
                                                temperatures=temperatures_i)
            except (RuntimeError, ValueError) as e:
                self.handle_train_epoch_error(e, 'eval_fwd')
                continue

            if side_effects and n_collected == 0 and getattr(self, 'drift_force', None) is not None:
                # the first eval batch of the training conditions: read by log_metrics. The agreement
                # check belongs to a force term; state features alone log the provider's counters
                if self.gfn_model.force_on:
                    self._force_stats = self.force_agreement_stats(
                        model, out['flow_states'], mol_batch, eval_discretizer)
                else:
                    self._force_stats = self.provider_counts(model)

            sample_batch_i = out.pop('sample_batch')
            sample_batch_i = sample_batch_i.detach().cpu()
            if sample_batch is None:
                sample_batch = sample_batch_i
            else:
                sample_batch = sample_batch.append_batch(sample_batch_i)
            n_collected += sample_batch_i.num_graphs

            for k, v in out.pop('gauss_params').items():
                acc[k].append(v)
            for k, v in out.items():
                acc[k].append(v)
            acc['temperature'].append(temperatures_i.cpu().detach())

        pooled = {k: torch.cat(v) for k, v in acc.items()}
        log_weight = self._fwd_eval_summary(pooled)

        # energy computed unconditionally (not just under condition_log_z) since
        # screen_and_admit_anchors below needs it regardless of whether the persistent
        # per-condition tracker is present
        temperature = 10 ** pooled['log_T_tensor']
        energy = -pooled['log_r'] * temperature

        # deliberately NO tracker update() or update_z_residual() here (both used
        # to be): this eval batch is a different measurement protocol on several
        # axes at once -- a fresh log-uniform temperature
        # sweep, uniform mol draws, ~eval_num_samples pooled rows -- while the
        # ConditionLogZTracker is a rolling estimate over the *train-step*
        # stream, and every training-facing consumer of it (the terminal logw_std
        # gate, the bootstrap_log_z handoff target, z_grad/controller, persistent
        # tb_z_source) needs a single, homogeneous protocol. Mixing the eval
        # stream in spiked those statistics at every eval: the z-residual and
        # (worse) the second moment, since folding in a stream with a shifted
        # mean inflates ema_logw_sq - ema_logw^2 by the between-stream
        # (delta mean)^2 term even when both streams are individually tight --
        # and the phase gates read the tracker moments immediately after this
        # function runs, i.e. at peak contamination. This was also the root of
        # the old ema_logw "sawblade at eval cycles" that max_batch_weight only
        # bandaged (it caps trust, but can't fix a shifted value). The train
        # stream updates every step and dominates on evidence anyway; eval-batch
        # statistics remain fully available in the eval metrics themselves.
        if side_effects and hasattr(self, 'condition_log_z'):
            # best-seen energy IS protocol-independent (a running min), so it
            # still takes eval evidence -- covers eval sampling
            # itself, and (since sample_from_prior/manage_prior_buffer/
            # screen_and_admit_anchors all consume this same pooled batch) transitively
            # covers prior-buffer churn and anchor-buffer admission too, with no
            # separate hook needed at either of those call sites. Runs before
            # screen_and_admit_anchors below, so this batch's own energies are
            # already folded into Emin(c) by the time it screens against it.
            # E_anchor is read off sample_batch, appended in the same loop order as
            # every pooled tensor (_anchor_energy refuses a row-count mismatch).
            _, energy_phys = self._anchor_energy(sample_batch, energy)
            self.condition_log_z.update_best_energy(pooled['condition_id'], energy,
                                                    energy_phys=energy_phys)
            # the exception to the above: under condition_log_z.z_feed 'forward' a stage with no forward
            # branch has no train stream to mix with, and these draws are its only forward level
            self._eval_feed_log_z(pooled['condition_id'], log_weight)

        # covers evaluation()'s on-policy eval sampling -- freshly generated,
        # freshly scored batches, so valid anchor candidates.
        # log_pf_est = k=1 forward-path estimate of log_pf - log_pb; reused by
        # the screen stage (TB-residual axis built inside) so it spends no
        # backward rollouts pre-filtering.
        if side_effects:
            log_pf_est = pooled['log_pf'] - pooled['log_pb']
            self.screen_and_admit_anchors(sample_batch, pooled['log_r'], energy, log_pf_est)

            self.times['eval_sampling_end'] = time()

        return pooled, sample_batch


if __name__ == '__main__':
    # Parse and fully preflight the config before asking for a GPU.  A malformed
    # launch command or invalid canonical config is a CPU-side contract failure,
    # not a reason to inspect or reserve accelerator state.
    _args = get_train_args()

    # GPU pre-flight, BEFORE Modeller() touches CUDA. Two training runs on one card
    # took this machine down with a BSOD three times on 2026-08-11/12 -- the driver
    # does not politely OOM, so there is nothing to catch afterwards and the check has
    # to happen here, first. Judges occupancy on other train.py/train_conformer.py
    # processes and on free VRAM, NOT on the ~30 desktop apps nvidia-smi reports as
    # compute processes. Override with GFN_ALLOW_GPU_SHARING=1; see gpu_guard.py.
    from gpu_guard import require_free_gpu, GPUBusy

    try:
        require_free_gpu()
    except GPUBusy as _e:
        # SystemExit, not sys.exit: `sys` is not imported in this module, and a
        # NameError here would defeat the check it is guarding.
        raise SystemExit(str(_e))

    modeller = Modeller(args=_args)
    modeller.train()
