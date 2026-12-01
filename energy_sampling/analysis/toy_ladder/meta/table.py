"""Feature / outcome table over toy-ladder run folders: one row per arm, for the meta-model of TB convergence.

    python analysis/toy_ladder/meta/table.py [<battery> ...] [--csv out.csv]     (from energy_sampling/; default: all)

Reads D:/crystal_datasets/local_runs/toy_ladder/<battery>/<arm>/ metrics.jsonl (evals), trace.jsonl (LR and loss every
10 steps, newer runs), config.json or summary.json (settings), meta.json (written by meta/sweep.py: run.py's file hash
at launch). An arm without metrics.jsonl or without a TB eval is skipped.

OUTCOMES (KL = KL(p||q), median over the eval conditions, nats; 'held' = the held-out conditions):
  kl_end_held     KL over the last WINDOW (4) TB evals, geometric mean (a held LR makes single evals scatter by up
                  to ~0.3 decades; kl_end_snap is the last eval alone). Success criteria: < 1e-2 (loose), < 1e-3 (bar).
  kl_end_train    the same on training conditions.
  kl_mle_held     KL at the MLE -> TB switch: the floor TB starts from.
  tb_gain         log10(kl_mle_held / kl_end_held): decades TB removed (> 0: TB helped; < 0: TB made it worse).
  kl_best_held    lowest KL over the TB evals.
  tb_steps_1e2 / tb_steps_1e3   TB steps from the switch to the first eval with held KL below the bar; None if never
                  (censored at tb_steps_done). Also wall_1e2 / wall_1e3 (s since the switch; contaminated by GPU sharing).
  drawup          instability: the largest climb of held KL above its best-so-far within TB after the LR ramp,
                  max_t log10(KL_t / min_{s<=t} KL_s) (decades), KL floored at
                  KL_FLOOR = 1e-3. 0 = never got worse.
  rise_frac       share of post-ramp eval-to-eval intervals in which held KL (floored) rose by more than 10%.
  lost_peak / lost_end   modes lost on training conditions (q's mass < 10% of p's on a mode with p-mass > 5%), as a
                  share of such modes: the TB-phase maximum and the end value.
  unstable        drawup > log10(1.5) or lost_peak > 0.
  converged       kl_end_held < 1e-2.
  kl_h_held, gain_h, drawup_h, lost_peak_h, unstable_h   the same read up to the first eval >= HORIZON (1500) TB
                  steps after the switch (KL: geometric mean of the WINDOW evals ending there; kl_h_snap = that eval
                  alone): the comparable outcome across arms with different TB lengths and LR decays.
MECHANISM READOUTS (measured in the run, so not features for prediction): knee_frac_tb = mean over TB evals of the
share of rows past the huber knee (pooled_knee_frac); loss_swing = log10(p90 / p10) of the traced TB loss after the
ramp (trace.jsonl only); ess_end_held.

FEATURES: the raw knobs (run.py DEFAULTS) plus derived dimensionless ones (see `derived`), and `switch`: how the LR
moved at the MLE -> TB switch (never mix switch modes silently: fit within one, or keep it as a feature)."""
import hashlib
import json
import math
import os
import sys

ROOT = 'D:/crystal_datasets/local_runs/toy_ladder'
UNSTABLE_DRAWUP = math.log10(1.5)
HORIZON = 1500    # TB steps: the common horizon of the *_h outcomes
WINDOW = 4        # evals averaged (geometric mean) for the KL outcomes
KL_FLOOR = 1e-3   # instability is read on max(KL, this): climbs below the ladder's bar are not instability


def _jsonl(f):
    out = []
    if os.path.exists(f):
        for line in open(f):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:   # a line being written
                    pass
    return out


def file_sha(path):
    return hashlib.sha1(open(path, 'rb').read()).hexdigest()[:10]


def switch_mode(arm_dir, cfg):
    """How the LR moved at the MLE -> TB switch. A `switch` key in the config wins (a harness that names it); otherwise
    inferred from the harness generation: config.json without `switch` (13b793b7 only) started TB at MLE's last LR and
    moved geometrically to tb_lr ('from_mle_lr'); runs before it used what 074a2176 names 'fresh' (new Adam, TB LR
    ramping from lr_from x tb_lr)."""
    if 'switch' in cfg:
        return str(cfg['switch'])
    return 'from_mle_lr' if os.path.exists(os.path.join(arm_dir, 'config.json')) else 'fresh'


def load_config(arm_dir):
    for name in ('config.json', 'summary.json'):
        f = os.path.join(arm_dir, name)
        if os.path.exists(f):
            d = json.load(open(f))
            return d.get('config', d)
    log = arm_dir.rstrip('/\\') + '.log'
    for line in open(log, errors='replace') if os.path.exists(log) else []:
        if line.startswith('{"seed"'):
            return json.loads(line)
    return None


def derived(c):
    """Dimensionless characteristics that could transfer to the crystal. r2 = 1 + (noise/sigma)^2 is the variance
    ratio of the noised anchors' modes to p's (MLE on the anchors fits p convolved with the noise)."""
    N, s, M = c['N'], c['sigma'], c['M']
    kinds = c['kinds'] * N if len(c['kinds']) == 1 else c['kinds']
    ns = c['noise'] / s
    r2 = 1.0 + ns * ns
    d = {
        'n_circ': sum(k == 'c' for k in kinds),
        'noise_over_sigma': ns,
        # analytic KL(p || p * noise) for separated Gaussian modes: the MLE floor the anchor noise alone sets (nats)
        'kl_noise_floor': 0.5 * N * (1.0 / r2 - 1.0 + math.log(r2)),
        # sd of log R - log q over q's draws when q = p * noise: sqrt(N/2) (r2 - 1) (nats); and over the huber knee
        'logw_sd_mle': math.sqrt(N / 2.0) * (r2 - 1.0),
        # information p carries beyond the uniform box (period-2 rows): N ln(2 / (sigma sqrt(2 pi e))) - ln M (nats)
        'info_nats': N * math.log(2.0 / (s * math.sqrt(2 * math.pi * math.e))) - math.log(M),
        # per-row log R contrast inside a mode at one sigma off-centre is 1/2; across the box it is ~ 1/(2 sigma^2)
        'contrast_box': 0.5 / (s * s),
        'anchors_per_mode': c['m_s'] / M,
        'p_mode_uncovered': (1.0 - 1.0 / M) ** c['m_s'],
        'stored_share': c['bwd_per_cond'] / (c['fwd_per_cond'] + c['bwd_per_cond']) if c['loss'] != 'vargrad' else 0.0,
        'rows_per_step': c['conds_per_step'] * (c['fwd_per_cond'] + c['bwd_per_cond']),
        'draws_per_cond_tb': c['tb_steps'] * c['conds_per_step'] * c['fwd_per_cond'] / c['n_cond'],
        'width_x_depth': c['hidden'] * c['depth'] * c['blocks'],
    }
    d['logw_sd_over_beta'] = d['logw_sd_mle'] / c['beta']
    d['lr_x_logw_sd'] = c['tb_lr'] * max(d['logw_sd_mle'], 1e-3)
    return d


def _wmean(tb, upto):
    """Geometric mean of held KL over the WINDOW TB evals ending at index upto (fewer if TB has fewer)."""
    v = [math.log10(max(r['held']['kl_med'], 1e-6)) for r in tb[max(0, upto - WINDOW + 1):upto + 1]]
    return 10 ** (sum(v) / len(v))


def _instability(tb, s0, ramp):
    post = [r for r in tb if r['step'] - s0 >= ramp]
    best, drawup, rises = math.inf, 0.0, []
    for r in tb:
        k = max(r['held']['kl_med'], KL_FLOOR)
        best = min(best, k)
        if r['step'] - s0 >= ramp:
            drawup = max(drawup, math.log10(k / best))
    for a, b in zip(post, post[1:]):
        rises.append(max(b['held']['kl_med'], KL_FLOOR) > 1.1 * max(a['held']['kl_med'], KL_FLOOR))
    big = max(tb[-1]['train']['big_modes'], 1)
    lost_peak = max(r['train']['lost_modes'] for r in tb) / big
    return {'drawup': drawup, 'rise_frac': sum(rises) / len(rises) if rises else None, 'lost_peak': lost_peak,
            'lost_end': tb[-1]['train']['lost_modes'] / big,
            'unstable': int(drawup > UNSTABLE_DRAWUP or lost_peak > 0)}


def outcomes(recs, trace, cfg):
    mle = [r for r in recs if r['phase'] == 'mle']
    tb = [r for r in recs if r['phase'] == 'tb']
    if not mle or not tb:
        return None
    sw = mle[-1]
    s0, w0 = sw['step'], sw['wall_s']
    kh = [r['held']['kl_med'] for r in tb]
    o = {'kl_mle_held': sw['held']['kl_med'], 'kl_mle_train': sw['train']['kl_med'],
         'kl_end_held': _wmean(tb, len(tb) - 1), 'kl_end_snap': kh[-1], 'kl_end_train': tb[-1]['train']['kl_med'], 'kl_best_held': min(kh),
         'mle_steps': s0, 'tb_steps_done': tb[-1]['step'] - s0, 'wall_mle_s': w0, 'wall_tb_s': tb[-1]['wall_s'] - w0,
         'ess_end_held': tb[-1]['held']['ess_med'], 'logz_is_err_end_held': tb[-1]['held']['logz_is_err']}
    o['tb_gain'] = math.log10(max(o['kl_mle_held'], 1e-6) / max(o['kl_end_held'], 1e-6))
    for bar, key in ((1e-2, '1e2'), (1e-3, '1e3')):
        hit = next((r for r in tb if r['held']['kl_med'] < bar), None)
        o['tb_steps_' + key] = hit['step'] - s0 if hit else None
        o['wall_' + key] = round(hit['wall_s'] - w0, 1) if hit else None
    o.update(_instability(tb, s0, cfg.get('tb_ramp', 0)))
    # the same at a common TB horizon, so arms with different tb_steps / decay compare (the first eval >= HORIZON
    # TB steps after the switch; None if the arm never got there)
    at = next((i for i, r in enumerate(tb) if r['step'] - s0 >= HORIZON), None)
    if at is None:
        o.update(kl_h_held=None, kl_h_snap=None, gain_h=None, drawup_h=None, lost_peak_h=None, unstable_h=None)
    else:
        o['kl_h_held'] = _wmean(tb, at)
        o['kl_h_snap'] = tb[at]['held']['kl_med']
        o['gain_h'] = math.log10(max(o['kl_mle_held'], 1e-6) / max(o['kl_h_held'], 1e-6))
        h = _instability(tb[:at + 1], s0, cfg.get('tb_ramp', 0))
        o.update(drawup_h=h['drawup'], lost_peak_h=h['lost_peak'], unstable_h=h['unstable'])
    o['converged'] = int(o['kl_end_held'] < 1e-2)
    kf = [r['pooled_knee_frac'] for r in tb if 'pooled_knee_frac' in r]
    o['knee_frac_tb'] = sum(kf) / len(kf) if kf else None
    tl = sorted(abs(t['loss']) for t in trace if t['phase'] == 'tb' and t['step'] - s0 >= cfg.get('tb_ramp', 0))
    if len(tl) >= 10:
        o['loss_swing'] = math.log10(max(tl[int(0.9 * len(tl))], 1e-9) / max(tl[int(0.1 * len(tl))], 1e-9))
    else:
        o['loss_swing'] = None
    return o


def load_arm(arm_dir):
    cfg = load_config(arm_dir)
    if cfg is None:
        return None
    recs = _jsonl(os.path.join(arm_dir, 'metrics.jsonl'))
    o = outcomes(recs, _jsonl(os.path.join(arm_dir, 'trace.jsonl')), cfg)
    if o is None:
        return None
    summ = os.path.join(arm_dir, 'summary.json')
    meta = os.path.join(arm_dir, 'meta.json')
    row = {'battery': os.path.basename(os.path.dirname(arm_dir.rstrip('/\\'))), 'arm': cfg.get('name'),
           'finished': os.path.exists(summ), 'switch': switch_mode(arm_dir, cfg),
           'harness_sha': json.load(open(meta)).get('run_sha') if os.path.exists(meta) else None}
    if os.path.exists(summ):
        s = json.load(open(summ))
        row.update(params=s.get('params'), stopped=s.get('stopped'), mle_trigger=s.get('mle_trigger'))
    row.update({k: v for k, v in cfg.items() if k not in ('name', 'battery', 'device', 'mem_frac')})
    row.update(derived(cfg))
    row.update(o)
    return row


def build(batteries=None, root=ROOT):
    batteries = batteries or sorted(b for b in os.listdir(root) if os.path.isdir(os.path.join(root, b)))
    rows = []
    for b in batteries:
        bd = os.path.join(root, b)
        for a in sorted(os.listdir(bd)):
            ad = os.path.join(bd, a)
            if os.path.isdir(ad) and os.path.exists(os.path.join(ad, 'metrics.jsonl')):
                r = load_arm(ad)
                if r is not None:
                    rows.append(r)
    return rows


SHOW = [('battery/arm', 24, lambda r: f"{r['battery']}/{r['arm']}"), ('N', 2, 'N'), ('M', 2, 'M'),
        ('sigma', 5, 'sigma'), ('noise/sig', 9, 'noise_over_sigma'), ('TB LR', 7, 'tb_lr'), ('width', 5, 'hidden'),
        ('switch', 11, 'switch'), ('KL MLE held', 11, 'kl_mle_held'), ('KL end held', 11, 'kl_end_held'),
        ('TB gain dec', 11, 'tb_gain'), ('drawup dec', 10, 'drawup'), ('lost peak', 9, 'lost_peak'),
        ('knee frac', 9, 'knee_frac_tb'), ('TB st<.01', 9, 'tb_steps_1e2')]


def _fmt(v, w):
    if isinstance(v, float):
        return f'{v:{w}.3g}'
    return f'{"-" if v is None else v!s:>{w}}'


def show(rows):
    print('Toy-ladder arms: KL = median KL(p||q) over held-out conditions (nats); TB gain and drawup in decades of KL;'
          ' lost peak = share of p-mass>5% modes lost (train); knee frac = mean share of TB rows past the huber knee;'
          ' TB st<.01 = TB steps to held KL < 1e-2 (- = never). One seed per arm unless named otherwise.')
    print(' '.join(f'{h:>{w}}' for h, w, _ in SHOW))
    for r in rows:
        print(' '.join(_fmt(k(r) if callable(k) else r.get(k), w) for _, w, k in SHOW))


def to_csv(rows, path):
    import csv
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:]]
    csv_out = None
    if '--csv' in args:
        i = args.index('--csv')
        csv_out = args[i + 1]
        del args[i:i + 2]
    rows = build(args or None)
    show(rows)
    if csv_out:
        to_csv(rows, csv_out)
        print(f'wrote {len(rows)} rows to {csv_out}')
