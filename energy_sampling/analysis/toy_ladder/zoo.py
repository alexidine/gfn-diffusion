"""Run zoo (owner, 2026-12-02): MLE on fresh exact draws, the crystal NF baseline on every unconditional problem, then
random configs from the knob quiver, each run on every problem, watched live on a dashboard so the owner can prune.

  python zoo.py run [--jobs 4]     launch (resumable: a run with a finished summary.json is not run again)

ZOO_LEVEL=2 (environment) selects level 2 (owner, 2026-12-02, after level 1 showed most architecture knobs inert on
the easy problems): harder problems (rotated stretched basins, 64 basins, 12-D) with U-Many and U-Str kept as anchors,
and a quiver of the regimes level 1 left out (warmup length, where the decay ends, weight averaging, learning rate
scaled with width, two blocks, Fourier input features), 2-4 knobs per config. Output in ROOT/zoo2/.

Each sampled config changes 1-3 knobs from the baseline (values drawn uniformly from the knob's non-baseline values).
Everything lands in ROOT/zoo/: index.jsonl (one line per config: cid, diff, seed list), one run.py directory per run,
and control.json, re-read before every launch, which steers sampling (the owner's pruning, applied by hand):
  {"exclude": {"tf_norm": ["none"]},   knob values never sampled again (queued runs with them are dropped)
   "weights": {"mle_lr": 3.0},         relative odds of a knob being one of the changed ones (default 1)
   "stop": false,                       true: launch nothing more (running runs finish on their own)
   "sample": true}                      false: run what the index lists (new seeds, failed runs) but sample no new
                                        configs; the sampler ends when that queue is empty
Running runs are never killed by the sampler. Bound: no launch after MAX_HOURS or MAX_RUNS runs; each run stops itself
at max_minutes, so the sampler always ends."""
import hashlib
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ladder import ROOT, PY, CONTROL, _U, _UP2, _M1B  # noqa: E402
from run import DEFAULTS  # noqa: E402

LEVEL = int(os.environ.get('ZOO_LEVEL', '1'))
TB_LEVELS = (9, 10, 11, 12, 13, 14)   # the TB zoos: TB phase read on energy calls
ARRAY = os.environ.get('ZOO_ARRAY')   # multi-GPU: this sampler's array index (own index file, cid prefix, seed)
ARRAY = None if ARRAY in (None, '') else int(ARRAY)
# ZOO_ARRAY_N = n (with ZOO_ARRAY = k; designed levels only): n array tasks share ONE index.jsonl (task 0 writes the
# baseline / fixed lines once; the others wait for the file, at most until the launch cutoff) and task k launches only
# the queue items at positions i with i % n == k (positions in the full queue: config lines in file order x seeds x
# problems, so every task computes the same split). Unset: the per-array behaviour (own index file, cid prefix, seed).
ARRAY_N = os.environ.get('ZOO_ARRAY_N')
ARRAY_N = None if ARRAY_N in (None, '') else int(ARRAY_N)
# owner, 2026-12-04: the queued cluster job configs/tbzoo_dec03 (ZOO_LEVEL 9, ZOO_ARRAY 1, on a GPU node) keeps its
# queue place but runs the level-10 battery instead of level-9 random sampling: remapped here, before anything reads
# LEVEL (its sbatch body is fixed once submitted; the code it runs is read when it starts)
if LEVEL == 9 and ARRAY == 1 and float(os.environ.get('ZOO_GPU_GB', '0')) > 0:
    LEVEL, ARRAY = 10, None
    print('zoo: level 9 / array 1 on a GPU node -> level 10 (recipe battery; tbzoo_dec03 remap)', flush=True)
OUT = f'{ROOT}/zoo' if LEVEL == 1 else f'{ROOT}/zoo{LEVEL}'
MAX_HOURS = float(os.environ.get('ZOO_HOURS', '6.0'))   # no launch after this; each run then stops itself
MAX_RUNS, CONFIG_SEED = int(os.environ.get('ZOO_MAX_RUNS', '5000' if LEVEL in (11, 12, 13, 14) else '200')), 20261202 + (LEVEL - 1)
CONFIG_SEED += 1000 * (ARRAY or 0)
SAMPLE_SEEDS = [0]   # seeds per sampled config
REF = []             # reference configs run next to the baseline (2 seeds), never sampled
GPU_GB = float(os.environ.get('ZOO_GPU_GB', '0'))   # > 0 (cluster): per-run memory caps sized from the card
# ZOO_MAX_MIN (minutes): when set, every run's wall-time bound (max_minutes) is this value, replacing the level's own
# rule (cluster: 120 at level 9, 75 at level 10; level 11 keeps each config's own max_minutes, per problem)
MAX_MIN = os.environ.get('ZOO_MAX_MIN')
MAX_MIN = None if MAX_MIN in (None, '') else float(MAX_MIN)
# ZOO_FAST=1: every run gets the speed-only knobs (run.py tf_ckpt 0: no layer recomputation in backward; graph_mest 1:
# the M-estimate replayed from a CUDA graph; graph_draws 1: q's draws of <= 4,096 rows replayed from CUDA graphs;
# graph_density 1: the TB step's density passes and backward replayed). Same training trajectory bit for bit (z000
# U-Base 2026-12-06; the graph knobs also level-14 U-Many256, H2 and a conditional toy, 2026-12-07); graph_density
# reserves ~0.1-0.4 GB more;
# ~0.1 GB more reserved memory. A run saved with tf_ckpt 1 (save_mle) cannot be loaded into a fast run (START_KEYS)
# Default (owner 2026-12-06, "implement these for the toy"): on for local runs (no ZOO_GPU_GB), off on a cluster card;
# ZOO_FAST=0 / 1 overrides either way
FAST = os.environ.get('ZOO_FAST', '1' if GPU_GB <= 0 else '0') not in ('', '0')
# owner 2026-12-06: the laptop's card stays below ~80% use and ~80% memory (above, the machine stutters). Local
# default: ZOO_UTIL_CAP 65 (run.py gpu_util_cap: each run paces itself on the whole card's utilisation) and
# ZOO_VRAM_MAX 0.8 (a run launches only while the card's memory in use plus its cap stays under it; the first queue
# item that fits goes first, so a large run waits while small ones proceed). Cluster: both off; 0 = off
UTIL_CAP = float(os.environ.get('ZOO_UTIL_CAP', '65' if GPU_GB <= 0 else '0'))
VRAM_MAX = float(os.environ.get('ZOO_VRAM_MAX', '0.8' if GPU_GB <= 0 else '0'))
RUN_CAP = float(os.environ.get('ZOO_RUN_CAP', '0'))   # > 0: every run's mem_frac (a fraction of the card), overriding run_cfg's rules
# ZOO_EVAL_LIGHT=1 (owner 2026-12-07, "pare some of the expensive eval"): evaluation-only settings cut for every run this
# sampler launches (training unchanged: evaluations draw from their own streams under eval_iso): at most 16,384 draws
# per evaluation, an evaluation every 500 TB / MLE steps, no extra averaged / raw KL readouts, no held-out repeat on an
# unconditional target. The 262k final KL stays
EVAL_LIGHT = os.environ.get('ZOO_EVAL_LIGHT', '0') not in ('', '0')
# ZOO_SHARE_MLE=1 (owner 2026-12-07, "a great idea, we already do it in production"): runs whose MLE phase is identical
# (same problem, seed and every MLE-side setting) share one MLE start: the first launched runs MLE and saves it
# (run.py save_mle), the others load it (init_from) and run only TB; while the first is still in MLE, the rest of that
# group wait and other queue items go first (termination: when the producer ends without a start, the next one in the
# group produces it). Runs with no TB phase (MLE-only gates) never share
SHARE_MLE = os.environ.get('ZOO_SHARE_MLE', '0') not in ('', '0')
_MLE_SIDE = ('adam_b2', 'lr_from', 'weight_decay', 'grad_clip', 'force_w_mle', 'force_norm', 'force_anneal', 'force_n',
             'tb_from_ema', 'eval_iso', 'device')


def start_path(cfg):
    """The shared MLE start's file for this run config: a hash of every setting the MLE phase reads."""
    from run import START_KEYS
    keys = set(START_KEYS) | set(_MLE_SIDE) | {k for k in cfg if k.startswith('mle_')}
    vals = {k: cfg.get(k) for k in sorted(keys)}
    if not float(cfg.get('force_w_mle') or 0) > 0:   # MLE reads the force keys only under an MLE force term: hash
        # the level's own values (CONTROL, BASE), so a TB-only force setting shares the start of the config without it
        # and every existing start keeps its hash
        for k in ('force_norm', 'force_anneal', 'force_n'):
            vals[k] = {**CONTROL, **BASE}.get(k)
    if cfg.get('anchor_src', 'minima') != 'minima':   # band anchors replace the MLE centres: their knobs set the start
        for k in ('anchor_src', 'band_starts', 'band_steps', 'band_every', 'band_kT', 'band_net'):
            vals[k] = cfg.get(k)
        if cfg.get('band_from', 'uniform') != 'uniform':   # kicked-draw starts: hashed only off the default, so every
            # existing band start keeps its hash
            for k in ('band_from', 'band_kick_lo', 'band_kick_hi'):
                vals[k] = cfg.get(k)
    h = hashlib.sha1(json.dumps(vals, sort_keys=True, default=str).encode()).hexdigest()
    return f'{OUT}/starts/{h[:12]}.pt'
# ZOO_MEM_BUDGET = b (fraction of the card, > 0): the summed memory caps (mem_frac, run_cfg) of this sampler's running
# runs stay <= b. The queue is launched in order: the next run starts only when its cap fits beside the running ones
# (or nothing runs), so a large-cap run is never starved by smaller ones behind it; --jobs still bounds the count.
# Default: level 11 0.4 locally (the session's 40% share of the shared card) and 0.95 on a cluster card (ZOO_GPU_GB);
# other levels 0 = off (count bound only, the old behaviour). The caps are per-process limits, not measured use:
# summary.json's peak_mem_gb is the evidence to resize caps or b from.
MEM_BUDGET = float(os.environ.get('ZOO_MEM_BUDGET', '') or ((0.95 if GPU_GB > 0 else 0.4) if LEVEL in (11, 12, 13, 14) else 0.0))
LIVE_S = 900   # a run counts as live (an earlier sampler still runs it) while its log or trace.jsonl was written this
# recently: trace.jsonl gets a line every 10 steps, the log one per eval (250 steps); 900 s covers a slow eval
N_KNOBS = {9: ([1, 2], [0.6, 0.4]), 10: ([1], [1.0]), 11: ([1], [1.0]), 12: ([1], [1.0]), 13: ([1], [1.0]), 14: ([1], [1.0]), 6: ([1], [1.0]), 7: ([1], [1.0]), 8: ([1], [1.0]), 1: ([1, 2, 3], [0.4, 0.35, 0.25]), 2: ([2, 3, 4], [0.4, 0.35, 0.25]),
           3: ([2, 3, 4, 5], [0.3, 0.3, 0.25, 0.15]), 4: ([1], [1.0]),
           5: ([1, 2, 3, 4], [0.2, 0.35, 0.3, 0.15])}[LEVEL]
FIXED = None   # a designed level: every config listed up front, none sampled
BUDGET, DECAY = 10000, 2500
PROBLEMS = {'U-Base': _U, 'U-Many': _UP2['UM'], 'U-Str': _UP2['US'], 'U-Dim8': _UP2['U8']}
PROBLEM_DESC = {'U-Base': '4-D, 4 equal round basins', 'U-Many': '4-D, 16 basins of unequal weight',
                'U-Str': '4-D, 4 stretched basins (stiff/soft width ratio 10)', 'U-Dim8': '8-D, 4 equal round basins'}
BASE = dict(_M1B, mle_max=BUDGET, mle_decay_steps=DECAY, eval_every=500, max_minutes=60.0, mem_frac=0.2)
# knob -> (label, values incl. the baseline's). decay_frac is the decay window as a share of the budget.
QUIVER = {
    'mle_lr': ('peak learning rate', [1e-4, 1.5e-4, 3e-4, 6e-4]),
    'mle_batch': ('batch (draws/step)', [256, 512, 1024, 2048]),
    'decay_frac': ('LR decay window, share of steps', [0.25, 0.5, 1.0]),
    'tf_width': ('transformer width', [128, 256, 512]),
    'tf_layers': ('transformer layers', [2, 4, 8]),
    'tf_heads': ('attention heads', [4, 8, 16]),
    'tf_mlp_ratio': ('MLP ratio', [2, 4, 8]),
    'tf_norm': ('norm', ['layer', 'rms', 'none']),
    'tf_dropout': ('dropout', [0.0, 0.1]),
    'bins': ('spline bins', [24, 32, 48, 64]),
    'min_bin_height': ('bin-height floor (0 = library default 1e-3)', [0.0, 1e-7]),
    'tied': ('tied knot derivatives', [0.0, 2.0]),
    'adam_b2': ('Adam beta2', [0.99, 0.999]),
    'weight_decay': ('weight decay', [0.0, 1e-4]),
    'grad_clip': ('grad-norm clip', [0.0, 1.0]),
    'tf_fp32': ('fp32 layers', [0, 1]),
}
if LEVEL == 2:
    PROBLEMS = {'U-Many': _UP2['UM'], 'U-Str': _UP2['US'],
                'U-Rot': dict(_U, kinds='cccc', aniso=10.0, rot=1),
                'U-Many64': dict(_U, M=64, weight_spread=1.0, anchor_mode='equal'),
                'U-Dim12': dict(_U, N=12, kinds='bc' * 6)}
    PROBLEM_DESC = {'U-Many': '4-D, 16 basins of unequal weight', 'U-Str': '4-D, 4 stretched basins, axis-aligned',
                    'U-Rot': '4-D, 4 stretched basins (ratio 10) at random angles to the rows',
                    'U-Many64': '4-D, 64 basins of unequal weight', 'U-Dim12': '12-D, 4 equal round basins'}
    QUIVER = {
        'mle_lr': ('peak learning rate', [1e-4, 1.5e-4, 3e-4, 6e-4]),
        'lr_width': ('learning rate scaled by 256 / width', [0, 1]),
        'mle_ramp': ('LR warm-up steps', [200, 1000, 2000]),
        'mle_lr_end': ('LR at the end, x peak', [0.1, 0.01, 0.0]),
        'decay_frac': ('LR decay window, share of steps', [0.25, 0.5, 1.0]),
        'mle_batch': ('batch (draws/step)', [512, 1024, 2048]),
        'mle_ema': ('weight averaging, EMA decay (0.999 = last ~1000 steps)', [0.0, 0.99, 0.999]),
        'grad_clip': ('grad-norm clip', [0.0, 1.0]),
        'adam_b2': ('Adam beta2', [0.99, 0.999]),
        'tf_width': ('transformer width', [64, 128, 256, 512]),
        'tf_layers': ('transformer layers', [1, 2, 4, 8]),
        'blocks': ('flow blocks', [1, 2]),
        'fourier_k': ('sin/cos input features, k (up to 2^k pi x)', [0, 2, 4]),
        'bins': ('spline bins', [24, 32, 48, 64]),
    }
if LEVEL == 3:   # owner, 2026-12-02: a wide random run over every problem, easy and hard, on one cluster GPU
    PROBLEMS = {'U-Base': _U, 'U-Many': _UP2['UM'], 'U-Str': _UP2['US'], 'U-Dim8': _UP2['U8'],
                'U-Rot': dict(_U, kinds='cccc', aniso=10.0, rot=1),
                'U-Many64': dict(_U, M=64, weight_spread=1.0, anchor_mode='equal'),
                'U-Dim12': dict(_U, N=12, kinds='bc' * 6)}
    PROBLEM_DESC = {'U-Base': '4-D, 4 equal round basins', 'U-Many': '4-D, 16 basins of unequal weight',
                    'U-Str': '4-D, 4 stretched basins (ratio 10), axis-aligned',
                    'U-Dim8': '8-D, 4 equal round basins',
                    'U-Rot': '4-D, 4 stretched basins (ratio 10) at random angles to the rows',
                    'U-Many64': '4-D, 64 basins of unequal weight', 'U-Dim12': '12-D, 4 equal round basins'}
    BASE = dict(BASE, max_minutes=30.0)
    QUIVER = {
        'mle_lr': ('peak learning rate', [1e-4, 1.5e-4, 3e-4, 6e-4, 1e-3]),
        'lr_width': ('learning rate scaled by 256 / width', [0, 1]),
        'mle_ramp': ('LR warm-up steps', [200, 1000, 2000]),
        'mle_lr_end': ('LR at the end, x peak', [0.1, 0.01, 0.0]),
        'decay_frac': ('LR decay window, share of steps', [0.25, 0.5, 1.0]),
        'mle_batch': ('batch (draws/step)', [256, 512, 1024, 2048]),
        'mle_ema': ('weight averaging, EMA decay (0.999 = last ~1000 steps)', [0.0, 0.99, 0.999]),
        'grad_clip': ('grad-norm clip', [0.0, 1.0]),
        'adam_b2': ('Adam beta2', [0.95, 0.99, 0.999]),
        'weight_decay': ('weight decay', [0.0, 1e-4]),
        'tf_width': ('transformer width', [64, 128, 256, 512]),
        'tf_layers': ('transformer layers', [1, 2, 4, 8]),
        'tf_heads': ('attention heads', [4, 8, 16]),
        'tf_mlp_ratio': ('MLP ratio', [2, 4, 8]),
        'tf_norm': ('norm', ['layer', 'rms', 'none']),
        'tf_dropout': ('dropout', [0.0, 0.1]),
        'blocks': ('flow blocks', [1, 2, 3]),
        'fourier_k': ('sin/cos input features, k (up to 2^k pi x)', [0, 2, 4]),
        'bins': ('spline bins', [16, 24, 32, 48, 64]),
        'tied': ('tied knot derivatives', [0.0, 2.0]),
    }
if LEVEL == 4:   # owner, 2026-12-02: does a data-quantile spline start (run.py spline_init) beat the even start?
    PROBLEMS = {'U-Base': _U, 'U-Many': _UP2['UM'], 'U-Dim8': _UP2['U8'],
                'U-Rot': dict(_U, kinds='cccc', aniso=10.0, rot=1),
                'U-Many64': dict(_U, M=64, weight_spread=1.0, anchor_mode='equal')}
    PROBLEM_DESC = {'U-Base': '4-D, 4 equal round basins', 'U-Many': '4-D, 16 basins of unequal weight',
                    'U-Dim8': '8-D, 4 equal round basins',
                    'U-Rot': '4-D, 4 stretched basins (ratio 10) at random angles to the rows',
                    'U-Many64': '4-D, 64 basins of unequal weight'}
    BASE = dict(BASE, max_minutes=30.0)
    QUIVER = {'spline_init': ('spline start', ['even', 'quantile']), 'bins': ('spline bins', [16, 32])}
    FIXED = [{'spline_init': 'quantile'}, {'bins': 16}, {'bins': 16, 'spline_init': 'quantile'}]
if LEVEL == 5:   # owner, 2026-12-02: optimise around the stabilised recipe, on harder problems, overnight on GPUs
    # the hard problems of levels 2-3 plus: narrow basins (width 0.005: spline resolution), 16 rotated stretched basins
    # in 8-D (the conditioner must shift every conditional), and 16-D (past the crystal's 12 rows)
    PROBLEMS = {'U-Str': _UP2['US'], 'U-Rot': dict(_U, kinds='cccc', aniso=10.0, rot=1),
                'U-Many64': dict(_U, M=64, weight_spread=1.0, anchor_mode='equal'),
                'U-Dim12': dict(_U, N=12, kinds='bc' * 6),
                'U-Narrow': dict(_U, sigma=0.005),
                'U-RotMany': dict(_U, N=8, kinds='c' * 8, M=16, weight_spread=1.0, anchor_mode='equal', aniso=10.0,
                                  rot=1),
                'U-Dim16': dict(_U, N=16, kinds='bc' * 8)}
    PROBLEM_DESC = {'U-Str': '4-D, 4 stretched basins (ratio 10), axis-aligned',
                    'U-Rot': '4-D, 4 stretched basins (ratio 10) at random angles to the rows',
                    'U-Many64': '4-D, 64 basins of unequal weight', 'U-Dim12': '12-D, 4 equal round basins',
                    'U-Narrow': '4-D, 4 basins of width 0.005 (a quarter of the usual)',
                    'U-RotMany': '8-D, 16 stretched basins at random angles',
                    'U-Dim16': '16-D, 4 equal round basins'}
    # the recipe the levels 1-3 point to: weight averaging, a 1000-step warm-up, Adam beta2 0.99, the LR decayed over
    # the rest of the run to 0 (run_cfg caps the decay at budget - warm-up)
    DECAY = BUDGET
    BASE = dict(BASE, max_minutes=90.0, mle_ema=0.999, mle_ramp=1000, mle_decay_steps=BUDGET, mle_lr_end=0.0,
                adam_b2=0.99)
    REF = [{'mle_ema': 0.0, 'mle_ramp': 200, 'decay_frac': 0.25, 'mle_lr_end': 0.1, 'adam_b2': 0.999}]   # old baseline
    SAMPLE_SEEDS = [0, 1]
    QUIVER = {
        'mle_lr': ('peak learning rate', [1e-4, 2e-4, 3e-4, 5e-4]),
        'lr_width': ('learning rate scaled by 256 / width', [0, 1]),
        'mle_ramp': ('LR warm-up steps', [500, 1000, 2000]),
        'mle_lr_end': ('LR at the end, x peak', [0.0, 0.01, 0.1]),
        'decay_frac': ('LR decay window, share of steps', [0.5, 1.0]),
        'mle_ema': ('weight averaging, EMA decay (0.999 = last ~1000 steps)', [0.99, 0.999, 0.9995]),
        'adam_b2': ('Adam beta2', [0.99, 0.999]),
        'grad_clip': ('grad-norm clip', [0.0, 1.0]),
        'mle_batch': ('batch (draws/step)', [512, 1024, 2048]),
        'tf_width': ('transformer width', [128, 256, 384, 512]),
        'tf_layers': ('transformer layers', [2, 4, 6, 8]),
        'blocks': ('flow blocks', [1, 2, 3]),
        'fourier_k': ('sin/cos input features, k (up to 2^k pi x)', [0, 2, 4]),
        'bins': ('spline bins', [24, 32, 48, 64]),
        'spline_init': ('spline start', ['even', 'quantile']),
    }
if LEVEL in (6, 7, 8):   # owner, 2026-12-03: an unconditional ladder toward the crystal landscape (target.hier_layout): 12-D, all
    # rows circular (the FD chart, no symmetry images), crystal-matched basin shapes (MIPCAS Hessians: stiffest width
    # ~0.006, stiff/soft ratio 8-30, in-basin coupling via rotation dial 0.14), each rung adds one level of ruggedness.
    # A first local look (owner away, 2026-12-03): the level-5 recipe, 1 and 2 flow blocks, one seed; the eval reads
    # one condition (d_c 0: every condition is the same target) with many draws, since 72 components need them.
    _H = dict(N=12, kinds='c' * 12, d_c=0, n_cond=1, n_held=1, M=1, sigma=0.006, eval_conds=1, eval_samples=16384)
    _hj = lambda **kw: json.dumps(kw, sort_keys=True)
    PROBLEMS = {'H1-Major': dict(_H, hier=_hj(majors=6, metas=1, nests=1)),
                'H2-Meta': dict(_H, hier=_hj(majors=6, metas=4, nests=1)),
                'H3-Nest': dict(_H, hier=_hj(majors=6, metas=4, nests=3)),
                'H4-Spread': dict(_H, hier=_hj(majors=6, metas=4, nests=3, f_major=4.0, f_meta=4.0, f_nest=2.0))}
    PROBLEM_DESC = {'H1-Major': '12-D, 6 crystal-shaped basins >= 10 kT apart',
                    'H2-Meta': '12-D, 6 major basins x 4 metastable basins (barriers 2-5 kT)',
                    'H3-Nest': '12-D, 6 x 4 basins, each with 3 nested minima (barriers 0.5-1 kT)',
                    'H4-Spread': 'H3 with masses spread over ~10 kT instead of ~5'}
    # crystal scale (MIPCAS: 5-6 major basins after symmetry, ~hundreds of distinct structures within the 10 kT window)
    PROBLEMS['H5-Crystal'] = dict(_H, hier=_hj(majors=6, metas=12, nests=4))
    PROBLEM_DESC['H5-Crystal'] = '12-D, 6 x 12 metastable basins x 4 nested minima (288 components)'
    if LEVEL == 6:
        del PROBLEMS['H5-Crystal'], PROBLEM_DESC['H5-Crystal']
    BASE = dict(BASE, max_minutes=75.0, mle_ema=0.999, mle_ramp=1000, mle_decay_steps=BUDGET, mle_lr_end=0.0,
                adam_b2=0.99)
    DECAY = BUDGET
    REF = []
    FIXED = [{'blocks': 2}]
    BASE_SEEDS = [0]
    N_KNOBS = ([1], [1.0])
    QUIVER = {'blocks': ('flow blocks', [1, 2, 3])}
    if LEVEL == 7:   # owner, 2026-12-03 (option A): does the hot mass keep falling to thermal, or level off? Every rung
        # at 4x the steps (40k, LR decayed to 0 over the run after the warm-up), 1 / 2 / 3 blocks, 2 seeds, cluster
        BUDGET = DECAY = 40000
        BASE = dict(BASE, mle_max=BUDGET, mle_decay_steps=BUDGET, eval_every=2000, max_minutes=480.0)
        FIXED = [{'blocks': 2}, {'blocks': 3}]
        BASE_SEEDS = [0, 1]
    if LEVEL == 8:   # owner, 2026-12-03 (option B, "a few promising knobs only"): one-knob changes from the recipe
        # that the pooled effects map (levels 1-5) favoured, on the rugged rungs, 10k steps, 2 seeds, cluster
        del PROBLEMS['H1-Major'], PROBLEM_DESC['H1-Major']
        BASE = dict(BASE, max_minutes=120.0)
        QUIVER = {'bins': ('spline bins', [32, 48, 64]), 'mle_lr': ('peak learning rate', [2e-4, 3e-4, 5e-4]),
                  'mle_batch': ('batch (draws/step)', [512, 1024]),
                  'mle_ema': ('weight averaging, EMA decay', [0.999, 0.9995]),
                  'tf_width': ('transformer width', [256, 384])}
        FIXED = [{'bins': 48}, {'bins': 64}, {'mle_lr': 2e-4}, {'mle_lr': 5e-4}, {'mle_batch': 1024},
                 {'mle_ema': 0.9995}, {'tf_width': 384}]
        BASE_SEEDS = [0, 1]
if LEVEL in TB_LEVELS:   # owner, 2026-12-03: back to the simple problems, tricks for a FAST TB phase. A start like the crystal's:
    # anchors = basin minima (a search finds every basin, anchor_mode equal); MLE (the zoo recipe, 3000 steps, weight
    # averaging) on kicked copies of them ("children", Gaussian kicks 2.5 sigma: mode-covering and hot); TB from its
    # averaged weights, stored rows = other kicked copies of the minima (crystal kick law: uniform direction, radius
    # log-uniform 0.05-2.15 sigma). Baseline TB = the dec02 unconditional winner (pooled loss, M-estimate level, knees
    # 2 fresh / 10 stored, 256 fresh + 64 stored rows per step, LR 3e-4, 500-step ramp, cosine to 0.1x over the last
    # 1500 of 6000 steps). Read on energy calls (q's draws), not steps.
    from ladder import _UP2 as _P2
    _T = dict(n_cond=1, n_held=1, d_c=0, anchor_mode='equal', m_s=64, mle_fresh=0, mle_rows='centres',
              kick_law='gauss', noise=0.05, mle_max=3000, mle_ramp=300, mle_decay_steps=2700, mle_lr_end=0.0,
              mle_ema=0.999, adam_b2=0.99, tb_from_ema=1,
              loss='pooled', center='mest', beta=10.0, beta_fwd=2.0, conds_per_step=1, fwd_per_cond=256,
              bwd_per_cond=64, tb_rows='centres_kicked', tb_kick_law='loguni', tb_kick_lo=0.05, tb_kick_hi=2.15,
              tb_noise=0.02, tb_steps=6000, tb_lr=3e-4, tb_ramp=500, tb_decay_steps=1500, tb_lr_end=0.1,
              eval_every=250, eval_conds=1, eval_samples=16384, max_minutes=60.0)
    PROBLEMS = {'U-Base': dict(_U, **_T, mle_copies=512, tb_copies=512),
                'U-Many': dict(_P2['UM'], **_T, mle_copies=128, tb_copies=128),
                'U-Str': dict(_P2['US'], **dict(_T, kick_law='hess'), mle_copies=512, tb_copies=512),
                'U-Dim8': dict(_P2['U8'], **_T, mle_copies=512, tb_copies=512)}
    PROBLEM_DESC = {'U-Base': '4-D, 4 equal round basins', 'U-Many': '4-D, 16 basins of unequal weight',
                    'U-Str': '4-D, 4 stretched basins (ratio 10), axis-aligned', 'U-Dim8': '8-D, 4 equal round basins'}
    # problems run only when a config names them in its `problems` list (never by the random sampler)
    # U-Mixed (2026-12-04, narrow basins are the slow ones): one problem with round basins of widths 0.005 / 0.01 /
    # 0.02 / 0.05 (sigma 0.01 x width_mult), so no single step size suits every basin. Kicks shaped per basin ('hess'):
    # MLE starts at 2.5 widths, TB stored rows at 1 width (a thermal draw about each minimum).
    EXTRA_PROBLEMS = {'U-Mixed': dict(_U, **dict(_T, sigma=0.01, width_mult='0.5,1,2,5', kick_law='hess', noise=0.025,
                                                 tb_kick_law='hess', tb_noise=0.01), mle_copies=512, tb_copies=512)}
    EXTRA_DESC = {'U-Mixed': '4-D, 4 round basins of widths 0.005, 0.01, 0.02, 0.05'}
    BASE = dict(BASE, **_T)   # (also inside each problem, which run_cfg applies after BASE)
    BUDGET = 3000 + 6000   # MLE + TB steps (the dashboard reads TB on energy calls)
    DECAY = 2700
    REF = []
    FIXED = None
    BASE_SEEDS = [0, 1]
    SAMPLE_SEEDS = [0]
    QUIVER = {
        'tb_lr': ('TB peak learning rate', [1e-4, 3e-4, 1e-3]),
        'tb_ramp': ('TB LR warm-up steps', [100, 500, 2000]),
        'tb_decay_frac': ('TB LR decay window, share of TB steps', [0.25, 1.0]),
        'tb_lr_end': ('TB LR at the end, x peak', [0.0, 0.1]),
        'tb_ema': ('TB weight averaging (evaluations read it)', [0.0, 0.99, 0.999]),
        'center': ('TB level', ['mest', 'head', 'fwd_lme', 'mean_detached', 'exact']),   # 'mean' in the graph
        # refuses the fresh-draw knee (it is plain VarGrad: loss 'vargrad')
        'bwd_per_cond': ('stored rows per step', [16, 64, 256]),
        'fwd_per_cond': ('fresh draws (energy calls) per step', [64, 256, 1024]),
        'tb_kick_law': ('stored-row kick law', ['loguni', 'gauss']),
        'start_heat': ('MLE start kick, x 2.5 basin widths', [0.4, 1.0, 2.0]),
        'mle_mix': ('MLE term on the stored rows during TB', [0.0, 0.1]),
        'switch': ('MLE -> TB switch', ['fresh', 'tween']),
        'beta': ('stored-row knee (nats)', [3.0, 10.0, 30.0]),
        'beta_fwd': ('fresh-draw knee (nats)', [1.0, 2.0, 5.0]),
        'tb_from_ema': ('TB starts from MLE averaged weights', [0, 1]),
        'tb_clip_rel': ('adaptive TB grad clip, x running grad norm (0 = off)', [0.0, 2.0, 5.0]),
        'mle_live': ('MLE on fresh kicks every step (no fixed store)', [0, 1]),
        # force (score) matching (owner 2026-12-03, "include score matching in the mix"): weight per phase, and how
        # the term is normed, scheduled and where it is applied (these three only act with a weight > 0)
        'force_w_mle': ('force term weight in MLE', [0.0, 0.01, 0.1, 1.0]),
        'force_w_tb': ('force term weight in TB', [0.0, 0.01, 0.1, 1.0]),
        'force_norm': ('force term norm', ['huber', 'rel', 'none', 'metric']),
        'force_anneal': ('force term schedule over its phase', ['const', 'down', 'up']),
        'force_rows': ('TB force term rows', ['fresh', 'stored', 'both', 'fresh_iw']),
    }
    BASE = dict(BASE, force_norm='huber')
    FORCE_SHAPE = ('force_norm', 'force_anneal', 'force_rows')
if LEVEL == 10:   # owner, 2026-12-04: designed battery around the level-9 recipe (TB LR 1e-4 held + adaptive grad
    # clip 2x + live MLE kicks), on the cluster: (a) start heat x MLE kick law, (b) TB stored-row law, (c) level x loss
    # form. Each config on the four simple problems; the recipe baseline 2 seeds, the grid 1 seed. No random sampling.
    REC = {'tb_lr': 1e-4, 'tb_clip_rel': 2.0, 'mle_live': 1, 'kick_lo': 0.05}
    BASE = dict(BASE, **REC)
    PROBLEMS = {k: dict(v, **REC) for k, v in PROBLEMS.items()}
    EXTRA_PROBLEMS = {k: dict(v, **REC) for k, v in EXTRA_PROBLEMS.items()}
    FIXED = ([{'start_heat': h} for h in (0.2, 0.4, 2.0)]                                 # heat, problem-default law
             + [{'kick_law': 'loguni', 'start_heat': h} for h in (0.2, 0.4, 1.0, 2.0)]    # heat, crystal law
             + [{'center': lv} for lv in ('fwd_lme', 'head', 'mean_detached', 'exact')]  # level (pooled loss)
             + [{'loss': 'tb', 'center': 'head'}, {'loss': 'vargrad', 'center': 'mean'}]  # loss form (own levels
             # are pooled-loss only)
             + [{'tb_kick_law': 'gauss'}, {'tb_kick_law': 'hess'}])                       # stored-row law
    BASE_SEEDS = [0, 1]
    FIXED_SEEDS = [0]
    QUIVER = dict(QUIVER, kick_law=('MLE kick law', ['gauss', 'hess', 'loguni']),
                  loss=('TB loss form', ['pooled', 'tb', 'vargrad']),
                  start_heat=('MLE start kick, x 2.5 basin widths', [0.2, 0.4, 1.0, 2.0]),
                  tb_kick_law=('stored-row kick law', ['loguni', 'gauss', 'hess']))
if LEVEL in (11, 12, 13, 14):   # owner, 2026-12-04: "unconditional mastery": a designed TB battery (configs queued by hand into
    # index.jsonl; no random sampling) on the current best recipe = level 10's recipe (TB LR 1e-4: 500-step ramp, hold,
    # cosine to 0.1x over the last 1500 of 6000 TB steps; adaptive grad clip 2x; live MLE kicks) + 2 flow blocks + fast
    # SOAP (power step + QR refresh every 50 steps, 1-D params on Adam). Regular problems: the four round ones and
    # U-Mixed (baseline z000, 2 seeds, on these five). Hard problems run only when a config names them (`problems`).
    REC = {'tb_lr': 1e-4, 'tb_clip_rel': 2.0, 'mle_live': 1, 'kick_lo': 0.05,
           'blocks': 2, 'tb_opt': 'soap', 'soap_1d': 0, 'soap_refresh': 'qr', 'soap_freq': 50}
    BASE = dict(BASE, **REC, max_minutes=120.0)
    PROBLEMS = {k: dict(v, **REC, max_minutes=120.0) for k, v in {**PROBLEMS, **EXTRA_PROBLEMS}.items()}
    PROBLEM_DESC = {**PROBLEM_DESC, **EXTRA_DESC}

    def _merge(*ds, **kw):
        out = {}
        for d in ds + (kw,):
            out.update(d)
        return out

    # Kick sizes (rule for every level-11 entry; the level-9/10 problems keep their absolute 0.05 / 0.02, which is
    # this rule at width 0.02): w = the problem's representative basin width = the target's sigma (round basins: their
    # width; stretched or rotated basins: the geometric-mean width, which the 'hess' law turns into each basin's own
    # per-axis widths; hierarchical targets: t.sigma = w_min, the median stiffest width). MLE start kicks noise = 2.5 w
    # (2.5 widths, start_heat 1); TB stored-row kicks tb_noise = 1 w (a thermal draw, laws 'gauss' / 'hess'; the
    # 'loguni' law reads tb_kick_lo / tb_kick_hi in units of sigma instead). Kick laws: round basins keep level 9's
    # (MLE 'gauss', stored rows 'loguni'); stretched, rotated or hierarchical basins kick 'hess' in both phases.
    def _kicks(w):
        return dict(noise=2.5 * w, tb_noise=1.0 * w)
    _T11 = _merge(_T, REC)
    _HESS = dict(kick_law='hess', tb_kick_law='hess')
    # copies per basin keep the store at ~2-8k rows (copies x basins); m_s >= M (anchor_mode 'equal': every basin gets
    # an anchor, run.py refuses fewer); eval_samples (survey 2026-12-04): enough q draws for the per-basin readouts
    # (temperature needs >= 1000 per basin, populations count basins >= 1e-3 mass), 65,536 where there are many unequal
    # basins in few rows, 32,768 on the 24-72-component hierarchical rungs (a 16k-draw hierarchical eval peaked ~2.2 GB at
    # level 6, so memory, not readout need, sets it there); max_minutes per problem (local wall, 2 blocks + SOAP,
    # estimated with ~2x margin; ZOO_MAX_MIN overrides)
    _hj = lambda **kw: json.dumps(kw, sort_keys=True)
    _H11 = _merge(_T11, _HESS, _kicks(0.006), N=12, kinds='c' * 12, d_c=0, n_cond=1, n_held=1, M=1, sigma=0.006,
                  eval_conds=1)
    EXTRA_PROBLEMS = {
        'U-Rot': _merge(_U, _T11, _HESS, _kicks(0.02), kinds='cccc', aniso=10.0, rot=1, m_s=64, mle_copies=512,
                        tb_copies=512, eval_samples=16384, max_minutes=120.0),
        'U-RotMany': _merge(_U, _T11, _HESS, _kicks(0.02), N=8, kinds='c' * 8, M=16, weight_spread=1.0, aniso=10.0,
                            rot=1, m_s=64, mle_copies=128, tb_copies=128, eval_samples=65536, max_minutes=180.0),
        'U-Many64': _merge(_U, _T11, _kicks(0.02), M=64, weight_spread=1.0, m_s=64, mle_copies=32, tb_copies=32,
                           eval_samples=65536, max_minutes=150.0),
        'U-Dim12': _merge(_U, _T11, _kicks(0.02), N=12, kinds='bc' * 6, m_s=64, mle_copies=512, tb_copies=512,
                          eval_samples=16384, max_minutes=180.0),
        'U-Dim16': _merge(_U, _T11, _kicks(0.02), N=16, kinds='bc' * 8, m_s=64, mle_copies=512, tb_copies=512,
                          eval_samples=16384, max_minutes=240.0),
        'U-Narrow': _merge(_U, _T11, _kicks(0.005), sigma=0.005, m_s=64, mle_copies=512, tb_copies=512,
                           eval_samples=16384, max_minutes=120.0),
        'H1': _merge(_H11, hier=_hj(majors=6, metas=1, nests=1), m_s=64, mle_copies=512, tb_copies=512,
                     eval_samples=16384, max_minutes=180.0),
        'H2': _merge(_H11, hier=_hj(majors=6, metas=4, nests=1), m_s=64, mle_copies=128, tb_copies=128,
                     eval_samples=32768, max_minutes=240.0),
        'H3': _merge(_H11, hier=_hj(majors=6, metas=4, nests=3), m_s=72, mle_copies=64, tb_copies=64,
                     eval_samples=32768, max_minutes=240.0),
        'H4': _merge(_H11, hier=_hj(majors=6, metas=4, nests=3, f_major=4.0, f_meta=4.0, f_nest=2.0), m_s=72,
                     mle_copies=64, tb_copies=64, eval_samples=32768, max_minutes=240.0)}
    EXTRA_DESC = {'U-Rot': '4-D, 4 stretched basins (ratio 10) at random angles to the rows',
                  'U-RotMany': '8-D, 16 stretched basins (ratio 10) at random angles, unequal weights',
                  'U-Many64': '4-D, 64 basins, masses over 2 decades',
                  'U-Dim12': '12-D, 4 equal round basins', 'U-Dim16': '16-D, 4 equal round basins',
                  'U-Narrow': '4-D, 4 round basins of width 0.005 (a quarter of the usual)',
                  'H1': '12-D, 6 crystal-shaped basins >= 10 kT apart (hierarchical rung 1)',
                  'H2': '12-D, 6 major basins x 4 metastable basins (barriers 2-5 kT)',
                  'H3': '12-D, 6 x 4 basins, each with 3 nested minima (barriers 0.5-1 kT)',
                  'H4': 'H3 with masses spread over ~10 kT instead of ~5'}
    FIXED = []   # designed: the sampler runs the index's lines and ends when they are done (never samples)
    BASE_SEEDS = [0, 1]
    FIXED_SEEDS = [0]
    QUIVER = dict(QUIVER, kick_law=('MLE kick law', ['gauss', 'hess', 'loguni']),
                  loss=('TB loss form', ['pooled', 'tb', 'vargrad']),
                  start_heat=('MLE start kick, x 2.5 basin widths', [0.2, 0.4, 1.0, 2.0]),
                  tb_kick_law=('stored-row kick law', ['loguni', 'gauss', 'hess']))
if LEVEL in (12, 13, 14):   # owner, 2026-12-06: level 11's problems and recipe, read without the LR-decay confound: every run
    # evaluates TB's averaged weights (tb_ema 0.999; also logs the raw weights and averages at 0.99 / 0.995, KL only:
    # every decay d is capped at (1 + s) / (10 + s) at TB step s, so 0.999 averages ~s / 9 steps for the whole 6k-step run
    # and only decays reached by then differ: 0.99 from s ~ 900, 0.995 from s ~ 1800),
    # its evaluations draw from their own streams (eval_iso: they no longer perturb training, so level-12 runs do not
    # pair with level 11's), and it ends with a 262,144-draw KL(p||q) (summary final_kl). Designed battery, configs
    # queued by hand into zoo12/index.jsonl; baseline z000.
    REC12 = dict(tb_ema=0.999, eval_iso=1, ema_extra='0.99,0.995', kl_raw=1, final_eval_samples=262144)
    BASE = dict(BASE, **REC12)
    PROBLEMS = {k: dict(v, **REC12) for k, v in PROBLEMS.items()}
    EXTRA_PROBLEMS = {k: dict(v, **REC12) for k, v in EXTRA_PROBLEMS.items()}
if LEVEL in (13, 14):   # owner, 2026-12-06: "go further afield. Harder problems, more extreme hypotheses" (local GPU, while the
    # cluster runs level 12): level 12's recipe and readouts on harder targets, one seed, extreme one-knob arms; every
    # config line names its problems
    _X13 = {
        'H5': _merge(_H11, hier=_hj(majors=6, metas=12, nests=4), m_s=288, mle_copies=16, tb_copies=16,
                     eval_samples=32768, max_minutes=300.0),
        'H3-24': _merge(_H11, N=24, kinds='c' * 24, hier=_hj(majors=6, metas=4, nests=3), m_s=72, mle_copies=64,
                        tb_copies=64, eval_samples=32768, max_minutes=360.0),
        'U-Rot100': _merge(_U, _T11, _HESS, _kicks(0.01), sigma=0.01, kinds='cccc', aniso=100.0, rot=1, m_s=64,
                           mle_copies=512, tb_copies=512, eval_samples=16384, max_minutes=150.0),
        'U-Narrow4': _merge(_U, _T11, _kicks(0.0025), sigma=0.0025, m_s=64, mle_copies=512, tb_copies=512,
                            eval_samples=16384, max_minutes=150.0),
        'U-Many256': _merge(_U, _T11, _kicks(0.02), M=256, weight_spread=2.0, m_s=256, mle_copies=8, tb_copies=8,
                            eval_samples=65536, max_minutes=200.0),
        'U-Dim32': _merge(_U, _T11, _kicks(0.02), N=32, kinds='bc' * 16, m_s=64, mle_copies=512, tb_copies=512,
                          eval_samples=16384, max_minutes=300.0)}

    # conditional toy (owner 2026-12-11, first experiment of the conditional-prior plan): H2's layout (12-D, 24 basins)
    # under K discrete one-hot conditions, each shifting every basin's log-weight by N(0, 2^2) nats and the level by
    # N(0, 2^2) (target.py n_disc), positions shared, every basin present in every condition. Every step visits all K
    # conditions with H2's per-condition diet (256 fresh draws + 64 stored rows each; MLE batch 512 per condition).
    # Evaluations: every condition, 16,384 draws each, no held-out repeat (the held-out conditions are the same K),
    # per-basin q_m / p_m on 1,024 draws per basin (strat_samples). H2-C1: the same code path with one condition, which
    # is H2 itself (target.py: a single condition has no shift and no one-hot column)
    def _hc(K):
        return _merge(_H11, hier=_hj(majors=6, metas=4, nests=1), m_s=64, mle_copies=128, tb_copies=128,
                      n_disc=K, disc_w=1.0, disc_level=2.0, n_cond=K, n_held=K, conds_per_step=K, eval_conds=K,
                      eval_held=0, mle_batch=512 * K, eval_samples=16384, strat_samples=1024,
                      max_minutes=240.0 if K == 1 else 480.0)
    _X13.update({'H2-C4': _hc(4), 'H2-C1': _hc(1)})

    # condition families (2026-12-11; target.py module docstring). Crystal-like kicks for MLE rows and stored rows alike
    # (isotropic, log-uniform radius 0.195-7.75 sigma). H2-CC: H2's layout along a continuous molecule axis c in [-1, 1]
    # (16 training points on a grid, the 15 midpoints held out): each major basin moves as a whole (4 geometric-mean
    # widths rms, its basins keeping their relative placement), each basin also moves on its own (0.5 widths rms),
    # reweights, narrows and rises with c; 3 sibling pairs split / merge along a gate field (threshold -0.5: both present
    # near the field's zero, one alone at either end); the prior holds basins of mass >= 3e-3 (above the readouts'
    # judged-mass cut 1e-3, so a basin can be judged where the prior missed it) and misses 3 basins in every row (one
    # per mass tercile: the class no condition's prior covers). H2-CS: H2-CC plus a harsh step at c_0 = 0 (4 basins
    # appear or vanish, the rest shift 3 widths and up to ~1 nat). H2-CK<K>: H2-C<K> with each condition a signed
    # permutation + half-period shift of the rows (exact pushforwards), 3 basins missed in every row. H2-CM4: 4
    # molecules (H2-CC's axis) x 4 such conditions (16 rows; 3 x 4 held out at the midpoints)
    _LOGUNI = dict(kick_law='loguni', kick_lo=0.195, kick_hi=7.75, tb_kick_law='loguni', tb_kick_lo=0.195,
                   tb_kick_hi=7.75)
    _PHI = {k: DEFAULTS[k] for k in ('smooth', 'mode_amp', 'weight_spread', 'level_amp', 'n_feat')}

    def _hcc(**kw):
        return _merge(_H11, _LOGUNI, _PHI, dict(
            hier=_hj(majors=6, metas=4, nests=1), m_s=64, mle_copies=128, tb_copies=128, d_c=1, cond_draw='grid',
            n_cond=16, held_draw='mid', n_held=15, conds_per_step=16, eval_conds=16, eval_held=1, mle_batch=512 * 16,
            eval_samples=16384, strat_samples=1024, prior_p_min=3e-3, prior_sys_n=3, max_minutes=480.0), kw)
    _CC = dict(cc_pos_amp=0.5, cc_pos_rough=0.5, cc_w_amp=1.0, cc_w_rough=0.5, cc_width_amp=0.3, cc_level_amp=2.0,
               cc_gates=3, cc_gate_thr=-0.5, cc_pos_major_amp=4.0, cc_pos_major_rough=0.5)
    _X13.update({'H2-CC': _hcc(**_CC), 'H2-CS': _hcc(**_CC, cc_step_n=4, cc_step_shift=3.0, cc_step_w=1.0),
                 **{f'H2-CK{K}': _merge(_hc(K), _LOGUNI, disc_op='sperm_t', prior_sys_n=3) for K in (4, 8, 16)},
                 'H2-CM4': _hcc(**_CC, n_disc=4, disc_w=1.0, disc_level=2.0, disc_op='sperm_t', n_mol=4, n_held=12,
                                eval_samples=4096)})
    EXTRA_PROBLEMS = {**EXTRA_PROBLEMS, **{k: dict(v, **REC12) for k, v in _X13.items()}}
    EXTRA_DESC = {**EXTRA_DESC,
                  'H5': '12-D, 6 x 12 basins, each with 4 nested minima (288 components; the level-6 crystal-like rung)',
                  'H3-24': 'H3 in 24 rows (6 x 4 basins x 3 nested minima)',
                  'U-Rot100': '4-D, 4 basins stretched 100:1 (widths 0.001-0.1) at random angles',
                  'U-Narrow4': '4-D, 4 round basins of width 0.0025 (an eighth of the usual)',
                  'U-Many256': '4-D, 256 basins, masses over 4 decades',
                  'U-Dim32': '32-D, 4 equal round basins',
                  'H2-C4': 'H2 under 4 discrete conditions (one-hot), basin weights shifted by up to 2 nats between conditions',
                  'H2-C1': 'H2 through the conditional code path with one condition (= H2)',
                  'H2-CC': 'H2 along a continuous molecule axis: major basins move whole, basins reweight, narrow, rise; '
                           '3 sibling pairs split and merge',
                  'H2-CS': 'H2-CC with a harsh step at c = 0 (4 basins appear or vanish, the rest shift)',
                  **{f'H2-CK{K}': f'H2 under {K} conditions, each a signed row permutation + half-period shift of the '
                                  f'landscape' for K in (4, 8, 16)},
                  'H2-CM4': '4 molecules on H2-CC\'s axis x 4 permuted conditions (16 rows)'}
if LEVEL == 14:   # owner, 2026-12-07: replay ("a naive replay recipe to build around": store every live draw, replace
    # forward draws by replay draws on most steps, live draws every N steps; then how, when and why to draw what replay
    # rows and how to weight them). Level 13's problems; the base is the combination recipe from levels 12-13 (3 flow
    # blocks, TB LR 2e-4, stored copies x4); runs are compared on energy calls (replay steps call none)
    REC14 = dict(blocks=3, tb_lr=2e-4, tb_copies_mult=4.0)
    BASE = dict(BASE, **REC14)
    PROBLEMS = {k: dict(v, **REC14) for k, v in PROBLEMS.items()}
    EXTRA_PROBLEMS = {k: dict(v, **REC14) for k, v in EXTRA_PROBLEMS.items()}
    QUIVER = dict(QUIVER, tb_lr=('TB peak learning rate', [1e-4, 2e-4, 3e-4, 1e-3]))   # (the base's 2e-4 listed)
EXTRA_PROBLEMS = globals().get('EXTRA_PROBLEMS', {})
EXTRA_DESC = globals().get('EXTRA_DESC', {})
BASE_SEEDS = globals().get('BASE_SEEDS', [0, 1])
FIXED_SEEDS = globals().get('FIXED_SEEDS', BASE_SEEDS)
_SPECIAL = {'lr_width': 0, 'tb_decay_frac': 0.25, 'start_heat': 1.0}
BASEVAL = {k: (_SPECIAL[k] if k in _SPECIAL else DECAY / BUDGET if k == 'decay_frac' else BASE.get(k, DEFAULTS[k]))
           for k in QUIVER}
for _k, (_l, _v) in QUIVER.items():
    assert BASEVAL[_k] in _v, (_k, BASEVAL[_k])


def _g(v):
    return f'{v:g}' if isinstance(v, float) else str(v)


# one phrase per knob value, saying what the run does differently from the baseline
TITLE = {
    'tb_lr': lambda v: f'TB peak LR {_g(v)}',
    'tb_ramp': lambda v: f'TB warm-up over {v} steps',
    'tb_decay_frac': lambda v: ('TB LR decays over the whole run' if v >= 1 else
                                f'TB LR decays over the last {round(100 * v)}% of steps'),
    'tb_lr_end': lambda v: 'TB LR decays to 0' if v == 0 else f'TB LR decays to {_g(v)} x peak',
    'tb_ema': lambda v: ('no TB weight averaging' if not v else
                         f'TB evaluated on a running average of the weights over ~{round(1 / (1 - v))} steps'),
    # level names (owner, 2026-12-03): source (step = recomputed from each step's rows, detached: VarGrad-style;
    # learned; exact) . estimator (mean / Huber / lme) . target (J_f fresh draws, J_b stored rows, J_fb both, by count)
    'center': lambda v: {'mest': 'level: step Huber J_fb', 'head': 'level: learned lme J_f',
                         'fwd_lme': 'level: step lme J_f', 'mean': 'level: step mean J_fb (in the graph)',
                         'mean_detached': 'level: step mean J_fb', 'mid': 'level: step (J_f + J_b) / 2',
                         'fwd_mean': 'level: step mean J_f', 'exact': 'level: exact log Z'}.get(v, f'level {v}'),
    'bwd_per_cond': lambda v: f'{v} stored rows per step',
    'fwd_per_cond': lambda v: f'{v} fresh draws (energy calls) per step',
    'tb_kick_law': lambda v: {'loguni': 'stored rows kicked by the crystal law (log-uniform radius)',
                              'gauss': 'stored rows kicked as an isotropic Gaussian (1 basin width)',
                              'hess': 'stored rows kicked as a thermal Gaussian shaped by each basin'}.get(v, v),
    'kick_law': lambda v: {'loguni': 'MLE kicks by the crystal law (log-uniform radius)',
                           'gauss': 'MLE kicks isotropic Gaussian', 'hess': 'MLE kicks shaped by each basin'}.get(v, v),
    'loss': lambda v: {'pooled': 'pooled TB loss (fresh + stored)', 'tb': 'per-row TB on a learned head',
                       'vargrad': 'VarGrad on fresh draws only'}.get(v, v),
    'start_heat': lambda v: f'MLE start kicks x{_g(v)} ({_g(2.5 * v)} basin widths)',
    'mle_mix': lambda v: f'MLE term {_g(v)} on stored rows during TB' if v else 'no MLE term during TB',
    'switch': lambda v: 'MLE blends into TB (tween)' if v == 'tween' else 'TB starts afresh after MLE',
    'beta': lambda v: f'stored-row knee {_g(v)} nats',
    'beta_fwd': lambda v: f'fresh-draw knee {_g(v)} nats',
    'tb_from_ema': lambda v: 'TB starts from MLE averaged weights' if v else 'TB starts from MLE raw weights',
    'force_w_mle': lambda v: f'force term x{_g(v)} in MLE' if v else 'no force term in MLE',
    'force_w_tb': lambda v: f'force term x{_g(v)} in TB' if v else 'no force term in TB',
    'force_norm': lambda v: {'huber': 'force error Huber-clipped per row', 'rel': 'force error relative to the force',
                             'none': 'force error squared, unclipped',
                             'metric': 'force error in basin widths per axis, Huber-clipped'}.get(v, v),
    'force_anneal': lambda v: {'const': 'force weight constant', 'down': 'force weight annealed 1 -> 0',
                               'up': 'force weight ramped 0 -> 1'}.get(v, v),
    'force_rows': lambda v: {'fresh': 'TB forces on fresh draws', 'stored': 'TB forces on stored rows',
                             'both': 'TB forces on fresh draws and stored rows',
                             'fresh_iw': 'TB forces on fresh draws, importance-weighted to p'}.get(v, v),
    'mle_live': lambda v: 'MLE on fresh kicks of the minima every step' if v else 'MLE on a fixed store of kicked rows',
    'tb_clip_rel': lambda v: (f'TB grad norm clipped at {_g(v)}x its running average (spike filter)' if v else
                              'no TB grad clip'),
    'mle_lr': lambda v: f'peak LR {_g(v)}',
    'lr_width': lambda v: 'peak LR scaled by 256 / width' if v else 'peak LR not scaled by width',
    'mle_ramp': lambda v: f'LR warm-up over {v} steps',
    'mle_lr_end': lambda v: 'LR decays to 0' if v == 0 else f'LR decays to {_g(v)} x peak',
    'decay_frac': lambda v: ('LR decays over the whole run' if v >= 1 else
                             f'LR decays over the last {round(100 * v)}% of steps'),
    'mle_batch': lambda v: f'batch {v} draws',
    'mle_ema': lambda v: ('no weight averaging' if not v else
                          f'evaluated on a running average of the weights over ~{round(1 / (1 - v))} steps'),
    'grad_clip': lambda v: f'grad-norm clip at {_g(v)}' if v else 'no grad clip',
    'adam_b2': lambda v: f'Adam beta2 {_g(v)}',
    'weight_decay': lambda v: f'weight decay {_g(v)}' if v else 'no weight decay',
    'tf_width': lambda v: f'transformer {v} wide',
    'tf_layers': lambda v: f'transformer {v} layer{"s" if v != 1 else ""}',
    'tf_heads': lambda v: f'{v} attention heads',
    'tf_mlp_ratio': lambda v: f'transformer MLP {v}x wide',
    'tf_norm': lambda v: {'layer': 'LayerNorm', 'rms': 'RMSNorm', 'none': 'no normalisation'}.get(v, str(v)),
    'tf_dropout': lambda v: f'dropout {_g(v)}' if v else 'no dropout',
    'tf_fp32': lambda v: 'transformer in fp32' if v else 'transformer in bf16',
    'blocks': lambda v: f'{v} flow block{"s" if v != 1 else ""}',
    'soap_freq': lambda v: f'SOAP basis refreshed every {v} steps',
    'soap_1d': lambda v: 'SOAP preconditions 1-D params' if v else 'SOAP: 1-D params on plain Adam',
    'soap_refresh': lambda v: {'eigh': 'SOAP refresh by eigendecomposition', 'qr': 'SOAP refresh by power step + QR'}.get(v, str(v)),
    'tb_opt': lambda v: {'adam': 'TB optimiser Adam', 'soap': 'TB optimiser SOAP (Adam in the Shampoo eigenbasis)'}.get(v, str(v)),
    'tb_b1': lambda v: 'TB Adam beta1 0.9 (library default)' if v is None else f'TB Adam beta1 {_g(v)}',
    'tb_b2': lambda v: 'TB Adam beta2 0.999 (library default)' if v is None else f'TB Adam beta2 {_g(v)}',
    'soap_b1': lambda v: f'SOAP beta1 {_g(v)}',
    'soap_b2': lambda v: f'SOAP beta2 {_g(v)} (also its Shampoo statistics)',
    'tb_clip_decay': lambda v: (f'TB grad-clip reference averaged over ~{round(1 / (1 - v))} steps (decay {_g(v)})'
                                if v < 1 else f'TB grad-clip reference decay {_g(v)}'),
    'tb_clip_warm': lambda v: f'TB grad clip active after {v} steps',
    'fourier_k': lambda v: (f'sin/cos input features up to {2 ** v} pi x' if v else 'no extra sin/cos input features'),
    'bins': lambda v: f'{v} spline bins',
    'min_bin_height': lambda v: (f'bin heights floored at {_g(v)}' if v else
                                 'bin heights floored at 1e-3 (library default)'),
    'tied': lambda v: 'knot slopes tied to the neighbouring bins' if v else 'knot slopes free',
    'spline_init': lambda v: ('spline starts from the data quantiles' if v == 'quantile' else
                              'spline starts with even knots'),
    'fkl_w': lambda v: f'forward KL x{_g(v)} on fresh draws (importance-weighted)' if v else 'no forward-KL term',
    'pw_frac': lambda v: (f'pathwise reverse-KL gradient at {_g(v)}x the TB gradient norm' if v else
                          'no pathwise gradient'),
    'pw_rows': lambda v: f'pathwise term on {v} fresh draws',
    'tb_copies_mult': lambda v: f'stored copies per basin x{_g(v)}',
    'tb_reach_mult': lambda v: f'stored-row kick size x{_g(v)}',
    'min_bin_width': lambda v: f'spline bin floor {_g(v)} (library 1e-3)' if v else 'spline bin floor 1e-3',
    'mle_fresh': lambda v: 'MLE on fresh exact draws of p' if v else 'MLE on kicked minima',
    'ema_extra': lambda v: f'extra averaged-weight readouts {v}' if v else 'no extra averaged-weight readouts',
    'kl_raw': lambda v: 'raw-weight KL readout' if v else 'no raw-weight KL readout',
    'replay': lambda v: 'replay store on' if v else 'no replay',
    'replay_live_every': lambda v: f'live draws every {v} steps (replay otherwise)',
    'replay_select': lambda v: {'uniform': 'replay rows uniform', 'recent': 'replay rows weighted to recent',
                                'resid': 'replay rows by |residual|', 'resid_pos': 'replay rows where q is too low',
                                'resid_neg': 'replay rows where q is too high', 'lowR': 'replay rows at high energy',
                                'highR': 'replay rows at low energy', 'lowq': 'replay rows rare under q'}.get(v, v),
    'replay_iw': lambda v: 'replay draws importance-corrected' if v else 'no replay draw correction',
    'replay_stale': lambda v: 'replay rows weighted towards current q' if v else 'no staleness weight',
    'replay_eval': lambda v: 'evaluation draws stored for replay' if v else 'evaluation draws not stored',
    'replay_tau': lambda v: f'replay recency scale {_g(v)} steps',
    'replay_kappa': lambda v: f'replay weight exponent {_g(v)}',
    'tb_live': lambda v: {'off': 'fixed stored rows', 'kicks': 'stored rows kicked afresh every step',
                          'exact': 'stored rows = fresh exact draws of p (oracle)'}.get(v, v),
    'noise': lambda v: f'MLE kick width {_g(v)}' if v else 'MLE rows unkicked (exact)',
    'tb_steps': lambda v: f'{v} TB steps' if v else 'MLE only (no TB)',
    'mle_max': lambda v: f'{v} MLE steps',
    'mle_decay_steps': lambda v: f'MLE LR decays over the last {v} steps',
    'max_minutes': lambda v: f'wall bound {_g(v)} min',
    'prior_holes': lambda v: {'': 'prior finds every basin in every condition',
                              'holes': 'prior misses a designed set of basins per condition (each found elsewhere)',
                              'sys': 'prior misses the same 3 basins in every condition',
                              'sg': 'prior misses a set per space group, in every molecule',
                              'mol': 'prior misses a set per molecule, in every space group'}.get(v, f'prior_holes {v}'),
    'holes_seed': lambda v: f'prior-hole design seed {v}',
    'holes_n': lambda v: f'{v} basins missed per condition',
    # condition families (2026-12-11)
    'disc_op': lambda v: {'': 'conditions share one landscape (weights shifted)',
                          'sperm': 'each condition a signed row permutation of the landscape',
                          'sperm_t': 'each condition a signed row permutation + half-period shift'}.get(v, v),
    'disc_rho': lambda v: (f'{round(100 * v)}% of basins replaced by an own basin per condition' if v else
                           'no own basins'),
    'cond_in': lambda v: {'onehot': 'condition input one-hot', 'op': 'condition input = the operation',
                          'both': 'condition input one-hot + the operation'}.get(v, v),
    'holes_own': lambda v: f'prior misses {v} own basin{"s" if v != 1 else ""} per condition',
    'cc_pos_amp': lambda v: f'basins move {_g(v)} widths rms along c',
    'cc_pos_rough': lambda v: f'position roughness {_g(v)}',
    'cc_w_amp': lambda v: f'basin log-weights vary {_g(v)} nats rms along c',
    'cc_w_rough': lambda v: f'weight roughness {_g(v)}',
    'cc_width_amp': lambda v: f'basin widths shrink by up to e^{-2 * v:.2g} along c',
    'cc_width_rough': lambda v: f'width roughness {_g(v)}',
    'cc_level_amp': lambda v: f'log Z varies {_g(v)} nats rms along c',
    'cc_level_rough': lambda v: f'level roughness {_g(v)}',
    'cc_gates': lambda v: f'{v} sibling pair{"s" if v != 1 else ""} swap presence along c',
    'cc_gate_thr': lambda v: f'gate threshold {_g(v)}',
    'cc_gate_sharp': lambda v: f'gate sharpness {_g(v)}',
    'cc_gate_rough': lambda v: f'gate roughness {_g(v)}',
    'cc_off': lambda v: f'absent basins {_g(v)} nats down',
    'cc_step_n': lambda v: f'harsh step at c = 0: {v} basins appear or vanish',
    'cc_step_shift': lambda v: f'step moves the other basins {_g(v)} widths',
    'cc_step_w': lambda v: f'step shifts the other basins\' log-weights {_g(v)} nats rms',
    'cc_step_sharp': lambda v: f'step sharpness {_g(v)}',
    'cc_freq': lambda v: f'field base frequency {_g(v)}',
    'cc_oct': lambda v: f'{v} field octaves',
    'cc_lac': lambda v: f'octave frequency ratio {_g(v)}',
    'cc_feat': lambda v: f'{v} features per octave',
    'cc_pos_major_amp': lambda v: f'major basins move {_g(v)} widths rms along c, their basins together',
    'cc_pos_major_rough': lambda v: f'major position roughness {_g(v)}',
    'cond_draw': lambda v: f'training points drawn {v}',
    'held_draw': lambda v: f'held-out points drawn {v}' if v != 'mid' else 'held-out points at the grid midpoints',
    'n_mol': lambda v: f'{v} molecules x every condition',
    'prior_conds': lambda v: {'all': 'prior anchors every training row', 'every': 'prior anchors every k-th row',
                              'frac': 'prior anchors a random share of rows',
                              'side': 'prior anchors one side of the molecule axis'}.get(v, v),
    'prior_every': lambda v: f'prior anchors every {v}th row',
    'prior_frac': lambda v: f'prior anchors {round(100 * v)}% of rows',
    'prior_axis': lambda v: f'prior side along real axis {v}',
    'prior_p_min': lambda v: f'prior finds basins of mass >= {_g(v)}' if v else 'prior finds basins of any mass',
    'tb_conds': lambda v: 'TB on anchored rows only' if v == 'anchored' else 'TB on every training row',
    'prior_sys_n': lambda v: f'prior misses the same {v} basins in every row (a control no prior covers)',
}


def label(diff):
    return '; '.join(TITLE[k](v) if k in TITLE else (f'{QUIVER[k][0]} {_g(v)}' if k in QUIVER else f'{k} {_g(v)}')
                     for k, v in diff.items()) or 'baseline'


def run_cfg(diff, prob, seed):
    c = {**CONTROL, **BASE, **{**PROBLEMS, **EXTRA_PROBLEMS}[prob], 'seed': seed}
    for k, v in diff.items():
        if k == 'decay_frac':
            c['mle_decay_steps'] = int(round(v * BUDGET))
        elif k == 'tb_decay_frac':   # level 9: the TB decay window as a share of TB steps (at most what the ramp leaves)
            c['tb_decay_steps'] = min(int(round(v * c['tb_steps'])), int(c['tb_steps']) - int(c['tb_ramp']))
        elif k == 'start_heat':      # level 9: the MLE start's kick scaled
            c['noise'] = c['noise'] * v
            c['kick_hi'] = 2.15 * v      # the same scale for the log-uniform law (radius 0.05 - 2.15 widths at 1)
        elif k != 'lr_width':
            c[k] = v
    if EVAL_LIGHT:   # before the memory caps, which read eval_samples
        c.update(eval_samples=min(int(c.get('eval_samples', 16384)), 16384), eval_every=max(int(c.get('eval_every', 250)), 500),
                 ema_extra='', kl_raw=0, mle_eval_every=max(int(c.get('mle_eval_every', 100)), 500),
                 eval_held=0 if int(c.get('d_c', 1)) == 0 else 1)   # (profiled 2026-12-07: ~10 s per eval, half of it the
        # held-out repeat of an unconditional target; 30 of a run's ~42 evals were MLE-phase curve points)
    if LEVEL in TB_LEVELS:   # the TB decay window never longer than what the TB warm-up leaves
        c['tb_decay_steps'] = max(0, min(int(c['tb_decay_steps']), int(c['tb_steps']) - int(c['tb_ramp'])))
    if 5 <= LEVEL <= 8:   # a decay window never longer than what the warm-up leaves, so every run ends at its end LR
        c['mle_decay_steps'] = min(int(c['mle_decay_steps']), BUDGET - int(c.get('mle_ramp', 200)))
    if diff.get('lr_width'):   # applied after the other knobs, so it scales whatever peak LR the config has
        c['mle_lr'] = c['mle_lr'] * 256.0 / c.get('tf_width', 256)
    if c.get('mle_batch', 512) * c.get('tf_width', 256) >= 2048 * 512:   # z008 U-Dim8 ran out of memory at 0.2
        c['mem_frac'] = 0.35
    if LEVEL > 1:   # GPU memory cap from the activation size (batch x width x rows), 0.2 at the baseline, at most 0.45
        est = c.get('mle_batch', 512) * c.get('tf_width', 256) * c['N'] * c.get('blocks', 1) / (512 * 256 * 4)
        c['mem_frac'] = min(0.45, max(c['mem_frac'], 0.2 * est ** 0.5))
        if GPU_GB > 0:   # a cap in GB (3.2 GB at the baseline, the local card's 0.2), as a fraction of this card
            c['mem_frac'] = min(0.5, 3.2 * max(1.0, est) ** 0.5 / GPU_GB)
    if LEVEL in (9, 10) and GPU_GB > 0:    # cluster, 16 runs per card: slower per run, so a longer per-run bound
        c['max_minutes'] = 120.0             # (level 11: each config's own max_minutes, set per problem)
        if LEVEL == 10:   # a short job: every run must end inside it
            c['max_minutes'] = 75.0
    if MAX_MIN is not None:   # ZOO_MAX_MIN: the job's own per-run bound, whatever the level's rule
        c['max_minutes'] = MAX_MIN
    if LEVEL in TB_LEVELS and GPU_GB <= 0:   # local card: small runs, 4 at a time inside the 40% share (U-Dim8's 16k-draw
        c['mem_frac'] = 0.09 if c['N'] <= 4 and c.get('blocks', 1) <= 1 else 0.14   # eval did not fit 0.09); 2 flow
        # blocks or 1024 fresh draws a step: more
        if c.get('fwd_per_cond', 256) > 256:
            c['mem_frac'] = 0.14
        if LEVEL in (11, 12, 13, 14) and (c['N'] >= 12 or c.get('hier')):   # 12-16 rows, or a hierarchical eval (level 6: a 16k-draw
            c['mem_frac'] = 0.25                               # one peaked ~2.2 GB); fewer jobs alongside them
        elif LEVEL in (11, 12, 13, 14) and c.get('eval_samples', 16384) > 16384:   # 65k-draw evals (footprint unmeasured)
            c['mem_frac'] = 0.2
    if LEVEL in (6, 7, 8) and GPU_GB <= 0:   # local card: two runs at 0.2 each (the 40% share); a 16k-draw eval peaks ~2.2 GB
        c['mem_frac'] = 0.2
    if UTIL_CAP > 0:
        c['gpu_util_cap'] = UTIL_CAP
    if FAST:
        c.update(tf_ckpt=0, graph_mest=1, graph_draws=1, graph_density=1)
        if GPU_GB <= 0:   # no recomputation keeps every layer's activations: more memory than the 0.1 GB seen on 2-block
            # U-Base (b3_U-Dim8_s0, 3 blocks x 8 rows, ran out at the 0.14 cap = 2.2 GB, 2026-12-06): local caps doubled
            c['mem_frac'] = min(0.45, 2.0 * float(c['mem_frac']))
    if VRAM_MAX > 0 and GPU_GB <= 0:   # under the card-memory limit, one run's cap at most 0.35 of the card (the owner's
        # other programs hold ~0.4; an H3-24 run peaked at 4.3 GB allocated = 0.26)
        c['mem_frac'] = min(0.35, float(c['mem_frac']))
    if RUN_CAP > 0:   # ZOO_RUN_CAP: every run's memory cap, whatever the rules above (2026-12-09: H5 / H3-24 runs at the
        c['mem_frac'] = RUN_CAP   # local 0.35 cap ran out on the Windows allocator's fragmentation, 4.1 GB in use)
    return c


_CTL = {'exclude': {}, 'weights': {}, 'stop': False}


def control():
    """control.json, created whole if missing (written to a private temp file, then moved into place, so a sampler
    sharing OUT never reads it half-written). A file being saved by hand that does not parse: retried for ~1 s, then
    the last good control is used (and said)."""
    global _CTL
    f = f'{OUT}/control.json'
    if not os.path.exists(f):
        tmp = f'{f}.{os.getpid()}.tmp'
        with open(tmp, 'w') as fh:
            json.dump({'exclude': {}, 'weights': {}, 'stop': False}, fh, indent=1)
        try:
            os.replace(tmp, f)
        except OSError:   # another sampler's copy landed first
            os.remove(tmp)
    for k in range(5):
        try:
            with open(f) as fh:
                _CTL = json.load(fh)
            return _CTL
        except (json.JSONDecodeError, OSError):
            time.sleep(0.2)
    print(f'control.json does not parse: using the last good control {_CTL}', flush=True)
    return _CTL


def allowed(diff, ctl):
    ex = ctl.get('exclude', {})
    full = {**BASEVAL, **diff}
    return not any(full[k] in vs for k, vs in ex.items() if k in full)


def sample(rng, ctl, seen):
    knobs = list(QUIVER)
    w = [float(ctl.get('weights', {}).get(k, 1.0)) for k in knobs]
    for _ in range(1000):
        n = rng.choices(*N_KNOBS)[0]
        ks = set()
        while len(ks) < n:
            ks.add(rng.choices(knobs, w)[0])
        diff = {k: rng.choice([v for v in QUIVER[k][1] if v != BASEVAL[k]]) for k in sorted(ks)}
        if diff.get('lr_width') and 'tf_width' not in diff:   # scaling by 256 / width is a no-op at the base width
            continue
        if LEVEL in TB_LEVELS and any(k in diff for k in FORCE_SHAPE):   # a force-term shape needs a force weight to act:
            if not (diff.get('force_w_mle') or diff.get('force_w_tb')):   # add one (TB weight, a nonzero value)
                diff['force_w_tb'] = rng.choice([0.01, 0.1, 1.0])
            if 'force_rows' in diff and not diff.get('force_w_tb'):
                continue
        key = json.dumps(diff, sort_keys=True)
        if key not in seen and allowed(diff, ctl):
            seen.add(key)
            return diff
    return None


def done(name):
    """A finished run, not launched again: its summary says 'done', or 'time' (it hit its own max_minutes; a rerun at
    the same bound would likely time out again, and would overwrite its record). Delete its directory to rerun it."""
    f = f'{OUT}/{name}/summary.json'
    if not os.path.exists(f):
        return False
    st = json.load(open(f)).get('stopped')
    if st == 'time':
        print(f'kept {name}: it stopped at its time bound (delete its directory to rerun it)', flush=True)
    return st in ('done', 'time')


def live(name):
    """An earlier sampler still runs `name`: no summary yet, and its log or trace.jsonl written within LIVE_S."""
    if os.path.exists(f'{OUT}/{name}/summary.json'):
        return False
    ts = [os.path.getmtime(p) for p in (f'{OUT}/{name}.log', f'{OUT}/{name}/trace.jsonl') if os.path.exists(p)]
    return bool(ts) and time.time() - max(ts) < LIVE_S


def read_index(f):
    """index.jsonl's config lines (blank lines skipped; absent file: none)."""
    if not os.path.exists(f):
        return []
    with open(f) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main(jobs):
    t0 = time.time()   # the launch cutoff (MAX_HOURS) counts from here, so any wait for the shared index counts too
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(CONFIG_SEED)
    shared = ARRAY_N is not None   # ZOO_ARRAY_N: array tasks share one index, each launching its share of the queue
    if shared and (ARRAY is None or not 0 <= ARRAY < ARRAY_N):
        raise SystemExit(f'ZOO_ARRAY_N={ARRAY_N} needs ZOO_ARRAY in 0..{ARRAY_N - 1} (got {ARRAY})')
    if shared and FIXED is None:
        raise SystemExit(f'ZOO_ARRAY_N needs a designed level: level {LEVEL} samples configs, and tasks sharing one '
                         f'index would race')
    idx_f = f'{OUT}/index.jsonl' if ARRAY is None or shared else f'{OUT}/index_a{ARRAY}.jsonl'
    pfx = '' if ARRAY is None or shared else f'a{ARRAY}'
    if shared and ARRAY != 0:   # task 0 writes the shared index if it is absent or empty: wait for config lines,
        # bounded by the launch cutoff (same clock t0: no launch could follow it anyway), so a task 0 that never
        # starts ends this task too
        while not read_index(idx_f):
            if time.time() - t0 > MAX_HOURS * 3600:
                print(f'zoo stopped: no config lines in {idx_f} by the launch cutoff ({MAX_HOURS} h); task 0 never '
                      f'wrote them', flush=True)
                return
            time.sleep(10)
    configs = read_index(idx_f)
    seen = {json.dumps(c['diff'], sort_keys=True) for c in configs}
    if not configs and ARRAY in (None, 0):   # the baseline and the fixed configs: once, on the first sampler
        configs.append({'cid': 'z000', 'diff': {}, 'label': 'baseline', 'seeds': list(BASE_SEEDS)})
        for diff in REF + (FIXED or []):   # reference / designed configs listed up front, 2 seeds each
            configs.append({'cid': f'z{len(configs):03d}', 'diff': diff, 'label': label(diff),
                            'seeds': list(FIXED_SEEDS)})
            seen.add(json.dumps(diff, sort_keys=True))
        if shared:   # written whole, then moved into place: a waiting task never reads a half-written index
            with open(idx_f + '.tmp', 'w') as f:
                for c in configs:
                    f.write(json.dumps(c) + '\n')
            os.replace(idx_f + '.tmp', idx_f)
        else:
            with open(idx_f, 'a') as f:
                for c in configs:
                    f.write(json.dumps(c) + '\n')
    queue = [(c, p, s) for c in configs for s in c['seeds'] for p in (c.get('problems') or PROBLEMS)]
    if shared:   # this task's share: queue positions i with i % n == k (the same full queue in every task: the
        # fingerprint below must match across tasks; lines edited in place, not appended, between task starts break it)
        queue = [q for i, q in enumerate(queue) if i % ARRAY_N == ARRAY]
        fp = hashlib.sha1(json.dumps([[c['cid'], c['diff'], c['seeds'], c.get('problems')] for c in configs],
                                     sort_keys=True).encode()).hexdigest()[:10]
        print(f'array task {ARRAY} of {ARRAY_N}: {len(queue)} queue items from {idx_f} ({len(configs)} config lines, '
              f'fingerprint {fp})', flush=True)
    cap_of = {}   # run name -> its memory cap (mem_frac), for ZOO_MEM_BUDGET

    def cap(name, c_, p_, s_):
        if name not in cap_of:
            cap_of[name] = float(run_cfg(c_['diff'], p_, s_)['mem_frac'])
        return cap_of[name]
    items = {f'{c_["cid"]}_{p_}_s{s_}': (c_, p_, s_) for c_, p_, s_ in queue}
    launched, running, ext = 0, [], []
    producing = {}   # ZOO_SHARE_MLE: start file -> the run producing it

    def blocked(c2, p2, s2):
        if not SHARE_MLE:
            return False
        cfg2 = run_cfg(c2['diff'], p2, s2)
        if int(cfg2.get('tb_steps', 0)) <= 0:
            return False
        sp2 = start_path(cfg2)
        return sp2 in producing and not os.path.exists(sp2)

    def adopt_start(name):   # an adopted run launched as a shared start's producer still produces it (a restarted sampler)
        try:
            sp_ = json.load(open(f'{OUT}/{name}/config.json')).get('save_mle')
        except (OSError, ValueError):
            return
        if sp_ and not os.path.exists(sp_):
            producing[sp_] = name
            print(f"{name} is producing shared MLE start {os.path.basename(sp_)}: its group waits", flush=True)
    for c_, p_, s_ in queue:   # adopt, up front, every run an earlier sampler started and that is still live
        n_ = f'{c_["cid"]}_{p_}_s{s_}'
        if live(n_):
            ext.append(n_)
            adopt_start(n_)
            print(f'adopted {n_}: live (an earlier sampler runs it); counted against jobs', flush=True)
    th = os.environ.get('ZOO_OMP', '2')   # CPU threads per run
    env = dict(os.environ, OMP_NUM_THREADS=th, MKL_NUM_THREADS=th)
    while True:
        ctl = control()
        for name, p, log in [r for r in running if r[1].poll() is not None]:
            log.close()
            running.remove((name, p, log))
            for sp_ in [k for k, v in producing.items() if v == name]:   # its start exists now, or the next run makes it
                del producing[sp_]
            print(f'finished {name}: exit {p.returncode}', flush=True)
        stopping = ctl.get('stop') or time.time() - t0 > MAX_HOURS * 3600 or launched >= MAX_RUNS
        # runs an earlier sampler launched and that are still live count against jobs and the budget (adopted)
        ext = [n for n in ext if live(n)]
        for sp_ in [k for k, v in producing.items() if v not in ext and v not in [r[0] for r in running]]:
            del producing[sp_]   # an adopted producer that ended: its start exists now, or the next run makes it
        while not stopping and len(running) + len(ext) < jobs:
            queue = [q for q in queue if allowed(q[0]['diff'], ctl)]
            if not queue and (ctl.get('sample', True) is False or FIXED is not None):
                stopping = True
                break
            if not queue:
                diff = sample(rng, ctl, seen)
                if diff is None:
                    stopping = True
                    break
                c = {'cid': f'{pfx}z{len(configs):03d}', 'diff': diff, 'label': label(diff), 'seeds': SAMPLE_SEEDS}
                configs.append(c)
                with open(idx_f, 'a') as f:
                    f.write(json.dumps(c) + '\n')
                queue = [(c, p, s) for s in SAMPLE_SEEDS for p in PROBLEMS]
                print(f'sampled {c["cid"]}: {c["label"]}', flush=True)
            c, prob, seed = queue[0]
            name = f'{c["cid"]}_{prob}_s{seed}'
            items[name] = (c, prob, seed)
            if done(name):
                queue.pop(0)
                continue
            if live(name):   # launched by an earlier sampler and still running (a restarted sampler): adopt, skip
                queue.pop(0)
                if name not in ext:
                    print(f'adopted {name}: live (an earlier sampler runs it); counted against jobs', flush=True)
                    ext.append(name)
                    adopt_start(name)
                continue
            if MEM_BUDGET > 0 and (running or ext):   # in queue order: wait until the head's cap fits beside the
                # running caps (termination: every running run ends at its own max_minutes, an adopted one leaves
                # `ext` once it is no longer live, and with nothing running the head always starts)
                used = sum(cap(n, *items[n]) for n in [r[0] for r in running] + ext if n in items)
                if used + cap(name, c, prob, seed) > MEM_BUDGET + 1e-9:
                    break
            vm = None
            if VRAM_MAX > 0:   # the card's memory in use (every process) plus this run's cap must stay under VRAM_MAX;
                # if the head does not fit, the first later item that does goes first (termination: no launch after the
                # MAX_HOURS cutoff, so a run that never fits ends the wait there)
                import gpu_load
                vm = gpu_load.mem_frac()
            if vm is not None or SHARE_MLE:   # (ZOO_SHARE_MLE: also skip items whose shared start is still in MLE)
                fit = next((i for i, (c2, p2, s2) in enumerate(queue)
                            if not done(f'{c2["cid"]}_{p2}_s{s2}') and not live(f'{c2["cid"]}_{p2}_s{s2}')
                            and (vm is None or vm + cap(f'{c2["cid"]}_{p2}_s{s2}', c2, p2, s2) <= VRAM_MAX + 1e-9)
                            and not blocked(c2, p2, s2)), None)
                if fit is None:
                    if not getattr(main, '_vram_wait', False):
                        print(f'waiting: card memory {vm:.0%} in use or shared MLE starts still running; no queued run '
                              f'can start' if vm is not None else 'waiting: shared MLE starts still running', flush=True)
                        main._vram_wait = True
                    break
                main._vram_wait = False
                if fit > 0:
                    queue.insert(0, queue.pop(fit))
                    c, prob, seed = queue[0]
                    name = f'{c["cid"]}_{prob}_s{seed}'
                    items[name] = (c, prob, seed)
            queue.pop(0)
            cfg_ = run_cfg(c['diff'], prob, seed)
            if SHARE_MLE and int(cfg_.get('tb_steps', 0)) > 0 and not cfg_.get('init_from') and not cfg_.get('save_mle'):
                sp_ = start_path(cfg_)
                if os.path.exists(sp_):
                    cfg_['init_from'] = sp_
                else:
                    cfg_['save_mle'] = sp_
                    producing[sp_] = name
            kv = [f'{k}={v}' for k, v in cfg_.items()]
            log = open(f'{OUT}/{name}.log', 'w')
            # local (Windows laptop, owner 2026-12-06 "big lag"): runs at below-normal CPU priority, so the desktop and
            # the owner's programs win any contention for the host thread these launch-bound runs keep busy
            pri = ({'creationflags': subprocess.BELOW_NORMAL_PRIORITY_CLASS}
                   if sys.platform == 'win32' and GPU_GB <= 0 else {})
            p = subprocess.Popen([PY, '-u', os.path.join(HERE, 'run.py'), '--name', name, '--battery', os.path.basename(OUT), *kv],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=os.path.dirname(os.path.dirname(HERE)), env=env, **pri)
            running.append((name, p, log))
            launched += 1
            print(f'started {name} (pid {p.pid})', flush=True)
        if stopping and not running and not ext:
            print(f'zoo stopped: {launched} runs launched, {len(configs)} configs', flush=True)
            return
        time.sleep(5)


if __name__ == '__main__':
    opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if sys.argv[1] == 'run':
        main(int(opt('--jobs', 4)))
