"""Dashboard data for the run zoo (zoo.py): one JSON with every config and run, for the live page.

  python zoo_data.py --out data.json

Per run: the training loss minus the exact target entropy H(p) (with fresh exact draws the training NLL is
H(p) + KL(p||q), so this is a running KL estimate), as 200-step means, and the KL(p||q) evaluations. H(p) per problem is
a 200k-draw Monte Carlo estimate from the exact target (cached in zoo/H.json)."""
import argparse
import collections
import json
import math
import re
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zoo import OUT, LEVEL, TB_LEVELS, PROBLEMS, PROBLEM_DESC, EXTRA_PROBLEMS, EXTRA_DESC, QUIVER, BASEVAL, BUDGET, run_cfg, label  # noqa: E402
from run import DEFAULTS as RUN_DEFAULTS, make_target  # noqa: E402

K = 20   # trace points per mean (trace every 10 steps -> 200-step mean)
# run.py grad_probe's eval readings (gw_*: replay worth by gradients; suffix _p: in the optimiser's metric)
GW_KEYS = tuple(f'gw_{q}{suf}' for q in ('rho', 'rho_se', 'null', 'null_se', 'stored', 'nu', 'bsimple', 'n')
                for suf in ('', '_p'))
# run.py dir_probe's eval readings (dir_*: running-average live vs replay gradient direction, nulls by parity; _p in the
# optimiser's metric) and the per-kind raw gradient norm and clipped share over each eval interval
DIR_KEYS = tuple(f'dir_{q}{suf}' for q in ('null_live', 'null_rp', 'cos', 'rel', 'ratio') for suf in ('', '_p')) + (
    'gn_live', 'gn_rp', 'clip_live', 'clip_rp')
# run.py continuous stored-row refresh (tb_refresh_n / tb_store_cap / ovf_target, 2026-12-10): step-level readings, and
# the store-overfit median by idle time (bins a0..a3 = <64, 64-256, 256-1024, >=1024 TB steps since last use) with counts
RF_KEYS = ('store_rows', 'refresh_n', 'refresh_calls', 'twin_calls', 'ovf_ctl_n', 'ovf_ctl_act')
IDLE_KEYS = tuple(f'ovf_idle_{q}{j}' for q in ('a', 'n') for j in range(4))
# run.py replay age ceiling (replay_max_age) and replay-gap tether (rp_gap_floor), 2026-12-10: the interval's oldest drawn
# replay row (TB steps), the store's share young enough to draw, the effective cadence k_eff and the tether's action
# (+1 tighten, -1 release, 0 hold)
RT_KEYS = ('rp_age_max_seen', 'rp_eligible_frac', 'k_eff', 'rp_tether_act')
# run.py conditional readouts (2026-12-11, discrete conditions + prior_holes): the worst condition's KL(p||q) and head log Z
# error, and per (condition, basin) cell split by whether the condition's prior FOUND or MISSED the basin: lost cells
# (p >= 1e-3, q < 0.1 p), worst |ln q_m / p_m| over p >= 1e-2 (eval-draw masses; strat_core_*: the per-basin estimate),
# mean |q_m - p_m|. Per-condition lists (kl_by_cond, cov_lost_*_by_cond) stay in metrics.jsonl
# Condition families (2026-12-11): the same per cell class (run.py cell_classes: found_own = found own basin; miss_sg /
# miss_mol / miss_far = missed, with the same basin found at the same molecule under another condition / another
# molecule under the same condition / neither; miss_orph = missed with no such evidence, the TB-exploration floor a
# rescue class is read against), and the worst KL over anchored / unanchored training rows
CELL_TAGS = ('found_own', 'miss_sg', 'miss_mol', 'miss_far', 'miss_orph')
COND_KEYS = ('kl_max', 'logz_head_err_max', 'cov_lost_found', 'cov_lost_missed', 'pop_err_found', 'pop_err_missed',
             'mass_err_found', 'mass_err_missed', 'strat_core_max_lr_found', 'strat_core_max_lr_missed',
             'strat_core_lost_found', 'strat_core_lost_missed', 'kl_max_anch', 'kl_max_unanch') + tuple(
    f'{k}_{tag}' for tag in CELL_TAGS for k in ('cov_lost', 'cov_of', 'strat_core_max_lr', 'strat_core_lost'))
# 'solved' (owner, 2026-12-02): every basin of p mass >= 1e-3 covered (q >= 0.1 p), populations within POP_KT kT,
# core in-basin temperature (median-based) in [T_LO, T_HI] on every row of every basin q holds >= 1000 draws of,
# and at most HOT of q's draws above the target's 99.9th energy percentile (thermal: 0.001)
POP_KT, T_LO, T_HI, HOT = 0.5, 0.8, 1.25, 0.01


def entropy(c):
    import torch
    c = {**RUN_DEFAULTS, **c}   # (a config written before a key existed: its default)
    t = make_target(c, 'cpu')
    C = t.sample_conditions(c['n_cond'], seed=1000 + c['target_seed'], draw=c['cond_draw'])
    g = torch.Generator().manual_seed(0)
    ci = torch.randint(0, C.shape[0], (200000,), generator=g)
    x, _ = t.sample(C[ci], gen=g)
    # log R in chunks of 20k draws (a 72-component 12-D target makes [draws, M, N] float64 temporaries: 1.4 GB each at
    # 200k draws in one piece)
    lp = torch.cat([t.log_r(x[i:i + 20000], C[ci[i:i + 20000]]) - t.log_z(C[ci[i:i + 20000]])
                    for i in range(0, x.shape[0], 20000)])
    return float(-lp.mean())


# the settings that define the target: a config whose diff changes one of them has its own entropy
TARGET_KEYS = ('N', 'kinds', 'd_c', 'M', 'sigma', 'smooth', 'mode_amp', 'weight_spread', 'level_amp', 'n_feat',
               'target_seed', 'aniso', 'rot', 'hier', 'width_mult', 'n_disc', 'disc_w', 'disc_level', 'n_cond',
               'disc_op', 'disc_rho', 'n_mol', 'cond_draw') + tuple(
    k for k in RUN_DEFAULTS if k.startswith('cc_'))


def h_key(diff, p):
    """Entropy cache key: the problem name, or (diff changes the target) the name plus the target settings."""
    if not any(k in diff for k in TARGET_KEYS):
        return p
    c = run_cfg(diff, p, 0)
    return p + '|' + json.dumps({k: c.get(k) for k in TARGET_KEYS}, sort_keys=True)


def entropies(pairs):
    """H per h_key for (diff, problem) pairs, cached in H.json."""
    f = f'{OUT}/H.json'
    H = json.load(open(f)) if os.path.exists(f) else {}
    todo = {h_key(d, p): (d, p) for d, p in pairs}
    if set(todo) - set(H):
        from run import DEFAULTS
        for k, (d, p) in todo.items():
            if k not in H:
                try:
                    H[k] = entropy({**DEFAULTS, **run_cfg(d, p, 0)})
                except (RuntimeError, MemoryError):   # e.g. 256 basins: the estimate needs GBs. The TB levels never
                    if LEVEL not in TB_LEVELS:      # read H (it only turns an MLE loss into a KL), so: none
                        raise
                    H[k] = None
        json.dump(H, open(f, 'w'), indent=1)
    return H


def jl(f):
    if not os.path.exists(f):
        return []
    out = []
    for line in open(f):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:   # a line being written
            pass
    return out


def rnd(x, n=4):
    return None if x is None or not np.isfinite(x) else float(f'{x:.{n}g}')


def one_run(c, prob, seed, H):
    name = f'{c["cid"]}_{prob}_s{seed}'
    d = f'{OUT}/{name}'
    cfg = run_cfg(c['diff'], prob, seed)
    decay_from, budget = BUDGET - int(cfg['mle_decay_steps']), BUDGET
    # level 9 (TB): steps run over MLE then TB (hand-off at mle_max); each eval also carries its phase (0 MLE, 1 TB)
    # and its energy calls (q's fresh draws in TB; 0 at the hand-off, none in MLE) for the energy-calls axis
    m0, fw = int(cfg['mle_max']), int(cfg['fwd_per_cond']) * int(cfg['conds_per_step'])
    if float(cfg.get('pw_frac', 0.0)) > 0:   # the pathwise term's forces: one energy call per row (run.py counts them)
        fw += min(int(cfg.get('pw_rows', 64)), fw)   # (run.py DEFAULTS pw_rows 64)
    if int(cfg.get('replay', 0)):   # replay steps call no energy: live draws every replay_live_every-th step (the axis
        fw = fw / max(int(cfg.get('replay_live_every', 4)), 1)   # reads each eval's recorded calls; this sets the budget)
    extra = {}
    if LEVEL in TB_LEVELS:
        budget = m0 + int(cfg['tb_steps'])
        decay_from = budget - int(cfg['tb_decay_steps'])
        extra = {'handoff': m0, 'budget_calls': int(cfg['tb_steps']) * fw,
                 'decay_calls': (int(cfg['tb_steps']) - int(cfg['tb_decay_steps'])) * fw}
    r = {'name': name, 'cid': c['cid'], 'problem': prob, 'seed': seed, 'budget': budget, 'decay_from': decay_from, **extra,
         'line': {'step': [], 'wall': [], 'kl': []}, 'evals': {'step': [], 'wall': [], 'kl': []},
         'kl_end': None, 'kl_at_decay': None, 'solved_step': None, 'solved_end': None, 'has_temp': False, 'steps_done': 0, 'minutes': None, 'error': None}
    if not os.path.isdir(d) and not os.path.exists(f'{OUT}/{name}.log'):
        r['status'] = 'queued'
        return r
    ev = [e for e in jl(f'{d}/metrics.jsonl') if isinstance(e.get('train'), dict) and e['train'].get('kl_mean') is not None]
    es = [e['step'] for e in ev]
    ew = [e.get('wall_s', 0.0) / 60 for e in ev]
    r['evals'] = {'step': es, 'wall': [rnd(w) for w in ew], 'kl': [rnd(e['train']['kl_mean']) for e in ev]}
    if LEVEL in TB_LEVELS:
        r['evals']['ph'] = [0 if e.get('phase') == 'mle' else 1 for e in ev]
        # each eval's own recorded energy calls where the run logged them (replay, pathwise and stored evaluation draws
        # change the count per step); the step-based count otherwise
        r['evals']['calls'] = [(e['calls'] if e.get('calls') is not None else (e['step'] - m0) * fw)
                               if e['step'] >= m0 else None for e in ev]
    # populations and coverage: from the run's eval record, or (runs started before the readouts) from per_mode.jsonl
    pm = {e['step']: e for e in jl(f'{d}/per_mode.jsonl')}
    pop, lost, tlo, thi, hot, ok = [], [], [], [], [], []
    for e in ev:
        tr_ = e['train']
        if 'pop_err_kt_meta' in tr_:   # hierarchical target: populations judged per metastable basin (a nested
            # component of mass 1e-3 gets ~16 of 16k eval draws, so its own ratio is noise), coverage per component
            pe, cl = tr_['pop_err_kt_meta'], tr_['cov_lost']
        elif 'pop_err_kt' in tr_:
            pe, cl = tr_['pop_err_kt'], tr_['cov_lost']
        elif e['step'] in pm:
            q_, p_ = pm[e['step']]['q'][0], pm[e['step']]['p'][0]
            big = [(a, b) for a, b in zip(q_, p_) if b >= 1e-3]
            pe = max(abs(math.log(max(a, 1e-6) / b)) for a, b in big) if big else None
            cl = sum(a < 0.1 * b for a, b in big)
        else:
            pe = cl = None
        lo, hi, hm = tr_.get('temp_lo'), tr_.get('temp_hi'), tr_.get('hot_mass')
        pop.append(rnd(pe, 3)); lost.append(cl); tlo.append(rnd(lo, 3)); thi.append(rnd(hi, 3)); hot.append(rnd(hm, 3))
        ok.append(None if lo is None or pe is None or hm is None else
                  bool(cl == 0 and pe <= POP_KT and T_LO <= lo and hi <= T_HI and hm <= HOT))
    r['evals'].update({'pop': pop, 'lost': lost, 'tlo': tlo, 'thi': thi, 'hot': hot, 'ok': ok,
                       'terr': [None if a is None else rnd(max(abs(math.log(a)), abs(math.log(b))), 3) for a, b in zip(tlo, thi)]})
    hit = [s_ for s_, o in zip(es, ok) if o]
    r['solved_step'] = hit[0] if hit else None
    r['solved_end'] = ok[-1] if ok else None
    r['has_temp'] = any(v is not None for v in hot)   # runs with the full readout (median temperature + hot mass)
    if LEVEL in TB_LEVELS:   # the extra readouts (runs launched before they existed have none)
        g = lambda k, f=lambda v: v: [None if e['train'].get(k) is None else rnd(f(e['train'][k])) for e in ev]
        r['evals'].update({'score': g('score_err'), 'jf': g('rkl_med'), 'uncov': g('cover', lambda v: 1.0 - v),
                           'uncov_b': g('cover_basin', lambda v: 1.0 - v), 'ovf_tb': g('ovf_tb'), 'ovf_mle': g('ovf_mle'),
                           'kl_raw': g('kl_raw'), 'kl_e99': g('kl_ema0.99'), 'kl_e995': g('kl_ema0.995')})
        top = lambda k: [None if e.get(k) is None else rnd(e[k]) for e in ev]   # step-level readouts (replay)

        # rp_memo as committed in b02582bb (logged with rp_memo_pi); an earlier uncommitted sensor of the same name
        # (logged with rp_memo_slope, local stage-1 runs of 2026-12-08) measured something else and is not shown
        memo_ok = lambda e: e.get('rp_memo') is not None and 'rp_memo_pi' in e

        def rp_stale(e):   # run.py's formula, recomputed for runs logged before it (b02582bb: rp_memo but no rp_stale)
            if e.get('rp_stale') is not None:
                return rnd(e['rp_stale'])
            fw_, gap, mm_ = e.get('fw_err'), e.get('rp_gap'), e.get('rp_memo')
            if not fw_ or gap is None or not memo_ok(e):
                return None
            mm_ = min(mm_, 0.9)
            return rnd(((fw_ + gap) / (1.0 - mm_) - fw_) / fw_)
        r['evals'].update({'rp_gap': top('rp_gap'), 'rp_frac': top('replay_frac'),
                           # replay memorisation / staleness sensors and the refresh controller's knobs (dec08 runs)
                           'rp_memo': [rnd(e['rp_memo']) if memo_ok(e) else None for e in ev], 'rp_stale': [rp_stale(e) for e in ev], 'replay_k': top('replay_k'),
                           # anchor reuse cap R: 0 = never re-kick, shown as 128 (above the grid's 64) on a log axis
                           'reuse_R': [None if e.get('reuse_R') is None else (128 if e['reuse_R'] == 0 else e['reuse_R'])
                                       for e in ev],
                           'ctl_anchor_memo': top('ctl_anchor_memo'), 'ovf_tb_ho': g('ovf_tb_ho'),
                           # controller ctl_window >= 2: the window medians the last decision used
                           'ctl_k_memo': top('ctl_k_memo'), 'ctl_k_stale': top('ctl_k_stale'),
                           'ctl_R_memo': top('ctl_R_memo'),
                           # replay readings by row age and the step statistics split by step kind (run.py 2026-12-10,
                           # replacing rp_memo, rp_stale): age bins a0..a4 = <32, 32-128, 128-512, 512-2048, >=2048 steps
                           'rp_drift': top('rp_drift'), 'rp_drift_tail': top('rp_drift_tail'),
                           **{f'rp_{q}_a{j}': top(f'rp_{q}_a{j}') for q in ('gap', 'drift') for j in range(5)},
                           **{f'{q}_f_{t}': top(f'{q}_f_{t}') for q in ('sat', 'coef') for t in ('live', 'rp')},
                           # run.py grad_probe (2026-12-10): replay worth by gradients, raw and in the optimiser's
                           # metric (_p)
                           **{k: top(k) for k in GW_KEYS},
                           **{k: top(k) for k in DIR_KEYS},   # run.py dir_probe (2026-12-10)
                           **{k: top(k) for k in RF_KEYS}, **{k: g(k) for k in IDLE_KEYS},
                           **{k: top(k) for k in RT_KEYS}, **{k: g(k) for k in COND_KEYS}})
        # every energy call: the sampler's fresh draws plus the stored rows' scoring and re-kicks (runs that log it)
        if any(e.get('stored_calls') is not None for e in ev):
            r['evals']['calls_all'] = [None if c_ is None or e.get('stored_calls') is None else c_ + e['stored_calls']
                                       for c_, e in zip(r['evals']['calls'], ev)]
    tr = [e for e in jl(f'{d}/trace.jsonl') if 'loss' in e]
    if len(tr) >= K:
        st = np.array([e['step'] for e in tr], float)
        raw = np.array([e['loss'] for e in tr], float)
        lo = raw - (H[prob] if H[prob] is not None else 0.0)   # (TB levels: H unused below)
        n = len(lo) // K
        sm, ss = lo[:n * K].reshape(n, K).mean(1), st[:n * K].reshape(n, K)[:, -1]
        wall = np.interp(ss, es, ew) if len(es) > 1 else np.full_like(ss, np.nan)
        # level 9: no KL line (the TB loss is not an NLL, so loss - entropy is not a KL); the raw loss instead
        r['line'] = {'step': [int(s) for s in ss], 'wall': [rnd(w) for w in wall],
                     'kl': [] if LEVEL in TB_LEVELS else [rnd(v) if v > 0 else None for v in sm]}
        if LEVEL in TB_LEVELS:
            r['line']['tbloss'] = [rnd(v) for v in raw[:n * K].reshape(n, K).mean(1)]
            gnv = np.array([e.get('gn', np.nan) for e in tr], float)[:n * K].reshape(n, K)
            with np.errstate(all='ignore'):   # the largest grad norm in each 200-step window (MLE: none traced)
                r['line']['gn'] = [None if not np.isfinite(v) else rnd(v) for v in np.nanmax(np.where(np.isfinite(gnv), gnv, -np.inf), 1)]
        r['steps_done'] = int(st[-1])
    if ev:
        r['minutes'] = rnd(ew[-1], 3)
        if LEVEL in TB_LEVELS:
            r['steps_done'] = int(es[-1])
        at = [e for e in ev if e['step'] == decay_from]
        r['kl_at_decay'] = rnd(at[0]['train']['kl_mean']) if at else None
    summ = f'{d}/summary.json'
    if os.path.exists(summ) and json.load(open(summ)).get('stopped') == 'done':
        r['status'] = 'done'
        r['kl_end'] = rnd(ev[-1]['train']['kl_mean']) if ev else None
        ts_ = json.load(open(summ)).get('time_split') or {}   # where the wall time went (training share, GPU busy)
        r['train_share'], r['gpu_busy'] = ts_.get('train_share'), ts_.get('gpu_busy')
        fk = json.load(open(summ)).get('final_kl')   # level 12: the 262k-draw end KL (evaluated and raw weights)
        if fk:
            r['kl_final'], r['kl_final_se'], r['kl_final_raw'] = rnd(fk['kl']), rnd(fk['kl_se']), rnd(fk['kl_raw'])
        return r
    if os.path.exists(summ) and json.load(open(summ)).get('stopped') == 'time':   # hit max_minutes before the budget
        r['status'] = 'failed'
        r['error'] = f"stopped at the run's wall-time bound at {r['steps_done']} of {budget} (LR decay unfinished)"
        return r
    log = f'{OUT}/{name}.log'
    txt = open(log, errors='replace').read() if os.path.exists(log) else ''
    last = ([l for l in txt.strip().splitlines() if l.strip()] or [''])[-1]
    if 'Traceback' in txt or re.match(r'^\w*(Error|Exception)\b', last):   # a SyntaxError at start prints no Traceback
        r['status'] = 'failed'
        r['error'] = [l for l in txt.strip().splitlines() if l.strip()][-1][:300]
    else:
        r['status'] = 'running'
    return r


def _kick(law, noise, sigma, lo, hi):
    if law == 'gauss':
        return f'Gaussian kicks {noise / sigma:g} widths'
    if law == 'hess':
        return f'Hessian-shaped kicks {noise / sigma:g} widths'
    return f'kicks at log-uniform radius {lo:g}-{hi:g} widths'


# level names (owner, 2026-12-03): source . estimator . target. Source: 'step' = recomputed from each step's rows,
# detached (VarGrad-style), 'learned' = a trained head, 'exact' = the true log Z. Target: J_f / J_b = log R - log q
# over the fresh draws / the stored rows, J_fb = both, weighted by their counts
LEVEL_NAMES = {'mest': 'step Huber J_fb', 'head': 'learned lme J_f', 'fwd_lme': 'step lme J_f',
               'mean': 'step mean J_fb (in the graph)', 'mean_detached': 'step mean J_fb', 'exact': 'exact log Z',
               'fwd_mean': 'step mean J_f',
               'fwd_median': 'step median J_f', 'mid': 'step (J_f + J_b) / 2'}


def _end(v):
    return '0' if v == 0 else f'{v:g}x peak'


def store_desc(c):
    """A config's row stores and training, per phase, as short keyed items split into data and training (the
    dashboard joins them and marks the items that differ from the baseline's); counts are U-Base's (2,048 rows on
    every problem: copies x basins)."""
    from run import DEFAULTS
    c = {**DEFAULTS, **c}
    if c.get('hier'):   # a hierarchical target sets its own component count (majors x metas x nests; config M is 1)
        from target import HIER_DEFAULTS
        h = {**HIER_DEFAULTS, **json.loads(c['hier'])}
        c['M'] = int(h['majors']) * int(h['metas']) * int(h['nests'])
    n_mle = c['mle_copies'] * c['M'] if c['mle_rows'] == 'centres' else c['m_s'] * c['kicks']
    mle = {'data': [['rows', 'fresh exact draws of the target every step' if c.get('mle_fresh') else
                     'fresh kicks of the minima every step' if c.get('mle_live') else
                     f"{n_mle:,} rows ({c['mle_copies']} per basin minimum)"],
                    ['kick', _kick(c['kick_law'], c['noise'], c['sigma'], c['kick_lo'], c['kick_hi'])]],
           'train': [['flow', f"{c['blocks']} flow block{'s' if c['blocks'] != 1 else ''}"],
                     ['steps', f"{c['mle_max']:,} steps x {c['mle_batch']} rows"],
                     ['lr', f"LR {c['mle_lr']:g}, warm-up {c['mle_ramp']}, decays to {_end(c['mle_lr_end'])}"],
                     ['ema', f"weight avg {c['mle_ema']:g}" if c['mle_ema'] else 'no weight avg'],
                     ['force', (f"force x{c['force_w_mle']:g}, {c['force_norm']}, {c['force_anneal']}"
                                if c.get('force_w_mle') else 'no force term')]]}
    if c['tb_rows'] == 'centres_kicked':
        cp, rm = max(1, int(round(c['tb_copies'] * float(c.get('tb_copies_mult', 1.0))))), float(c.get('tb_reach_mult', 1.0))
        store = [['store', f"store {cp * c['M']:,} ({cp} per minimum, new copies)"],
                 ['law', _kick(c['tb_kick_law'], c['tb_noise'] * rm, c['sigma'], c['tb_kick_lo'] * rm, c['tb_kick_hi'] * rm)]]
    else:
        store = [['store', 'store = the basin minima' if c['tb_rows'] == 'centres' else 'store = the MLE rows']]
    dec = int(c['tb_decay_steps'])
    if int(c['tb_steps']) <= 0:   # MLE only (a floor check): no TB phase
        return {'mle': mle, 'tb': {'data': [['none', 'no TB phase']], 'train': [['none', 'no TB phase (MLE only)']]}}
    tb = {'data': [['fresh', f"{c['fwd_per_cond']} fresh draws/step"], ['stored', f"{c['bwd_per_cond']} stored rows/step"]]
                  + store,
          'train': [['level', f"level {LEVEL_NAMES.get(c['center'], c['center'])}"],
                    ['knees', f"knees {c['beta_fwd']:g} fresh / {c['beta']:g} stored"],
                    ['opt', (f"optimiser SOAP (refresh {c.get('soap_refresh', 'eigh')} every {c.get('soap_freq', 10)}, "
                             f"1-D params {'preconditioned' if c.get('soap_1d', 1) else 'on Adam'})")
                            if c.get('tb_opt') == 'soap' else 'optimiser Adam'],
                    ['lr', f"LR {c['tb_lr']:g}, warm-up {c['tb_ramp']}, decay last {round(100 * dec / c['tb_steps'])}% to {_end(c['tb_lr_end'])}"],
                    ['start', ('from MLE avg weights' if c['tb_from_ema'] else 'from MLE raw weights')
                     + (', blended switch' if c['switch'] == 'tween' else '')],
                    ['mix', f"MLE term {c['mle_mix']:g}" if c['mle_mix'] else 'no MLE term'],
                    ['ema', f"weight avg {c['tb_ema']:g}" if c['tb_ema'] else 'no weight avg'],
                    ['clip', f"grad clip {c['tb_clip_rel']:g}x" if c.get('tb_clip_rel') else 'no grad clip'],
                    ['force', (f"force x{c['force_w_tb']:g} on {c['force_rows']} rows, {c['force_norm']}, {c['force_anneal']}"
                               if c.get('force_w_tb') else 'no force term')]]}
    return {'mle': mle, 'tb': tb}


EXTRA_LABELS = {'tb_opt': 'TB optimiser', 'soap_freq': 'SOAP refresh interval (steps)', 'soap_1d': 'SOAP preconditions 1-D params',
                'soap_refresh': 'SOAP refresh method', 'blocks': 'flow blocks', 'aniso': 'target stiff/soft width ratio',
                'sigma': 'target basin width', 'noise': 'MLE start kick width', 'width_mult': 'target per-basin width factors',
                'tb_steps': 'TB steps', 'max_minutes': 'run time bound (min)',
                'tb_b1': 'TB Adam beta1 (null = library default 0.9)',
                'tb_b2': 'TB Adam beta2 (null = library default 0.999)',
                'soap_b1': 'SOAP beta1', 'soap_b2': 'SOAP beta2 (also its Shampoo statistics)',
                'tb_clip_decay': 'TB grad-clip reference decay', 'tb_clip_warm': 'TB grad-clip warm-up (steps)',
                'tb_noise': 'TB stored-row kick width', 'eval_samples': 'eval draws',
                'm_s': 'anchor slots (>= basins)', 'mle_copies': 'MLE rows per basin minimum',
                'tb_copies': 'TB stored rows per basin minimum'}


def extra_knobs(configs):
    """Diff keys a designed config sets that are not zoo knobs (QUIVER): listed as knobs too, so the page can filter
    and colour by them; base = the baseline run's value (the zoo code's), values in order of appearance."""
    from run import DEFAULTS
    b = {**DEFAULTS, **run_cfg({}, next(iter(PROBLEMS)), 0)}
    out = {}
    for c in configs:
        for k, v in c['diff'].items():
            if k in QUIVER or k in ('lr_width', 'decay_frac'):
                continue
            kn = out.setdefault(k, {'name': k, 'label': EXTRA_LABELS.get(k, k), 'base': b.get(k), 'values': [b.get(k)]})
            if v not in kn['values']:
                kn['values'].append(v)
    return list(out.values())


def first_start(c):
    """When the config's first run started (epoch s: its config.json, written at launch); None while none has."""
    ts = [os.path.getmtime(f'{OUT}/{c["cid"]}_{p}_s{s_}/config.json') for p, s_ in c['_pairs']
          if os.path.exists(f'{OUT}/{c["cid"]}_{p}_s{s_}/config.json')]
    return round(min(ts)) if ts else None


def build():
    import glob   # one index per sampler: index.jsonl, or index_a<k>.jsonl on a multi-GPU level
    configs = []   # lines with the same cid (a config's runs queued in parts, to order them) merged into one config;
    # its runs are the union of each line's own seeds x problems (never the cross product of the merged lists)
    for c in (c for f in sorted(glob.glob(f'{OUT}/index*.jsonl')) for c in jl(f)):
        pairs = [(p_, s_) for s_ in c['seeds'] for p_ in (c.get('problems') or PROBLEMS)]
        m = next((q for q in configs if q['cid'] == c['cid']), None)
        if m is None:
            m = dict(c, seeds=[], problems=[], _pairs=[])
            configs.append(m)
        m['_pairs'] += [q for q in pairs if q not in m['_pairs']]
        m['seeds'] += [s_ for _, s_ in pairs if s_ not in m['seeds']]
        m['problems'] += [p_ for p_, _ in pairs if p_ not in m['problems']]
    # the problems shown: every main one, plus each extra one a config names in its `problems` list
    probs = list(PROBLEMS) + [p for p in EXTRA_PROBLEMS if any(p in (c.get('problems') or ()) for c in configs)]
    # the problems' entropies turn an MLE loss into a KL; the TB pages never read them, and from level 13 they are
    # unaffordable (256 basins, 32 rows: GBs or a crash), so TB levels >= 13 skip them
    H = (entropies([({}, p) for p in probs] + [(c['diff'], p) for c in configs for p in (c.get('problems') or PROBLEMS)])
         if LEVEL < 13 else collections.defaultdict(lambda: None))
    runs = [one_run(c, p, s, {p: H[h_key(c['diff'], p)]}) for c in configs for p, s in c['_pairs']]
    return {'updated': time.strftime('%Y-%m-%d %H:%M'),
            'level': LEVEL,
            'title': (f'TB run zoo, level {LEVEL}: TB phase by energy calls' + (' (cluster: designed battery around the recipe)' if LEVEL == 10 else
                                                                                  ' (unconditional mastery: designed battery, 2 blocks + SOAP recipe, simple and hard problems)' if LEVEL == 11 else
                                                                                  ' (mastery, read on averaged weights: no decay confound, isolated evaluations)' if LEVEL == 12 else
                                                                                  ' (further afield: harder problems, extreme arms)' if LEVEL == 13 else
                                                                                  ' (replay: live draws every N steps, replay rows otherwise; read on energy calls)' if LEVEL == 14 else '') if LEVEL in TB_LEVELS else
                      'MLE run zoo' + ('' if LEVEL == 1 else f', level {LEVEL}') + ': time series by problem'),
            'x_label': 'step',
            'has_calls': LEVEL in TB_LEVELS,
            'extra_metrics': (['score', 'jf', 'uncov', 'uncov_b', 'ovf_tb', 'ovf_mle', 'tbloss', 'gn']
                              + (['kl_raw', 'kl_e99', 'kl_e995'] if LEVEL >= 12 else [])
                              + (['rp_gap'] if LEVEL >= 14 else [])
                              # the dec08 sensors and controller knobs: listed only where some run logged them
                              + [k for k in ((('rp_gap',) if LEVEL < 14 else ()) + ('rp_memo', 'rp_stale', 'replay_k', 'reuse_R', 'ctl_anchor_memo', 'ovf_tb_ho',
                                                                         'ctl_k_memo', 'ctl_k_stale', 'ctl_R_memo',
                                                                         'rp_drift', 'rp_drift_tail')
                                                                        + tuple(f'rp_{q}_a{j}' for q in ('gap', 'drift') for j in range(5))
                                                                        + tuple(f'{q}_f_{t}' for q in ('sat', 'coef') for t in ('live', 'rp'))
                                                                        + GW_KEYS + DIR_KEYS + RF_KEYS + IDLE_KEYS + RT_KEYS
                                                                        + COND_KEYS)
                                 if any(v is not None for r_ in runs for v in (r_.get('evals') or {}).get(k) or ())])
                             if LEVEL in TB_LEVELS else [],
            'has_calls_all': any((r_.get('evals') or {}).get('calls_all') for r_ in runs),
            # the run-details card: each config's stores and training on its first problem (levels 9-10: the first
            # main problem for every config, as before; level 11: the config's own first problem, so a config naming
            # only hard problems shows their rows and kicks)
            'stores': {c['cid']: store_desc(run_cfg(c['diff'], ((c.get('problems') or list(PROBLEMS)) if LEVEL >= 11
                                                                 else list(PROBLEMS))[0], 0)) for c in configs}
                      if LEVEL in TB_LEVELS else {},
            'budget_note': (f'3k MLE steps (no energy calls) on kicked copies of the basin minima, then '
                            f"6k TB steps (hand-off rule; MLE evaluations dotted, TB solid). The 'energy calls' axis counts the "
                            f"sampler's fresh draws in TB (256 per step at the baseline). TB LR ramps over 500 steps, holds, then "
                            f'cosine to 0.1x over the shaded window'
                            if LEVEL in TB_LEVELS else
                            f'{BUDGET // 1000}k MLE steps per run; peak LR held, then cosine decay to 0.1x over the '
                            f'shaded window (default the last {int(run_cfg({}, next(iter(PROBLEMS)), 0)["mle_decay_steps"])} steps)'),
            'solved_rule': {'pop_kt': POP_KT, 't_lo': T_LO, 't_hi': T_HI, 'hot': HOT, 'p_min': 1e-3, 'q_count': 1000},
            'problems': [{'name': p, 'desc': {**PROBLEM_DESC, **EXTRA_DESC}[p], 'H': rnd(H[p], 5)} for p in probs],
            'knobs': [{'name': k, 'label': l, 'base': BASEVAL[k], 'values': v} for k, (l, v) in QUIVER.items()] + extra_knobs(configs),
            'configs': [{'cid': c['cid'], 'diff': c['diff'], 'label': label(c['diff']), 't0': first_start(c)} for c in configs],
            'runs': runs}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    data = build()
    json.dump(data, open(a.out, 'w'), separators=(',', ':'))
    st = {}
    for r in data['runs']:
        st[r['status']] = st.get(r['status'], 0) + 1
    print(f'{len(data["configs"])} configs, runs {st}, {os.path.getsize(a.out) // 1024} kB')
