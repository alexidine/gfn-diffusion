"""Run table over the TB zoos (levels 9-12) for the meta-model: one row per finished run, with problem descriptors,
knob descriptors grouped by mechanism, and outcomes that avoid the known readout confounds.

    python analysis/toy_ladder/meta/zoo_table.py [--csv out.csv]      (from energy_sampling/; CPU only, reads files)

Reads D:/crystal_datasets/local_runs/toy_ladder/zoo{9,10,11,12}/<cid>_<problem>_s<seed>/ config.json (the full run
config; a key absent from an older run takes run.py's DEFAULTS value), metrics.jsonl (evals every 250 steps; TB evals
carry `calls` = q's fresh draws so far), summary.json; and each zoo's H.json (H(p), nats, 200k-draw MC per problem).

OUTCOMES (KL = KL(p||q) of the evaluated weights, nats; one condition, so train = the problem)
  kl_win        PRIMARY: geometric mean of KL over the TB evals whose energy calls lie in WIN = 0.64M-1.15M (TB steps
                2500-4500 at the baseline's 256 draws per step, inside its held LR): the sampler's quality at a fixed
                energy budget, whatever its schedule did by then. None if the run never reached the window.
  kl_hold       geometric mean of KL over the TB evals in the last 2000 steps of the held-LR window
                [tb_ramp, tb_steps - tb_decay_steps]: read before any LR decay, so it does not reward a cooldown.
                Several evals average the eval's Monte Carlo noise (SE ~ sqrt(2 KL / 16384) per eval).
  kl_end        geometric mean of the last 4 TB evals (includes the decay; for reference).
  calls_1e2 / calls_3e3 / calls_1e3   q's fresh draws (energy calls) in TB until the first eval with KL below the bar;
                None = never (censored at calls_done).
  calls_solved  calls until the owner's 'solved' rule first holds (zoo_data.py: every basin of mass >= 1e-3 covered,
                populations within 0.5 kT, in-basin temperature 0.8-1.25, hot mass <= 1%); None = never.
  solved_end    the rule holds at the last eval.
  kl_mle        KL at the MLE -> TB hand-off (the floor TB starts from).
PROBLEM DESCRIPTORS (from the run's target settings): info_nats = N ln 2 - H(p) (what p says beyond the uniform box),
  log2 M, mass spread (weight_spread), log10 aniso, rot, log10 width range (width_mult max/min), log10 narrowest width,
  hier_depth (levels of the hierarchy with more than one member).
KNOB DESCRIPTORS (absolute values from config.json, so every zoo's baseline sits in one space), grouped by mechanism in
  KNOB_GROUPS. PROTOCOL: level, eval_ema (evaluations read averaged weights), eval_iso (evals leave training's RNG)."""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LADDER = os.path.dirname(HERE)
ROOT = 'D:/crystal_datasets/local_runs/toy_ladder'
ZOOS = {'zoo9': 9, 'zoo10': 10, 'zoo11': 11, 'zoo12': 12}
WIN = (0.64e6, 1.15e6)   # energy calls: the window kl_win averages over
HOLD_TAIL = 2000   # TB steps at the end of the held-LR window that kl_hold averages over
POP_KT, T_LO, T_HI, HOT = 0.5, 0.8, 1.25, 0.01   # zoo_data.py's 'solved' rule


def _defaults():
    import ast
    src = open(os.path.join(LADDER, 'run.py'), encoding='utf-8').read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'DEFAULTS')
    return {kw.arg: ast.literal_eval(kw.value) for kw in node.value.keywords}


def _jl(f):
    out = []
    for line in open(f, errors='replace') if os.path.exists(f) else []:
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _geo(v):
    v = [max(x, 1e-6) for x in v if x is not None]
    return 10 ** (sum(math.log10(x) for x in v) / len(v)) if v else None


def problem_desc(c, H):
    N, M = int(c['N']), int(c['M'])
    wm = [float(x) for x in str(c.get('width_mult') or '').split(',') if x.strip()] or [1.0]
    aniso = float(c.get('aniso') or 1.0)
    hier = json.loads(c['hier']) if c.get('hier') else None
    depth = 0 if not hier else sum(int(hier.get(k, 1)) > 1 for k in ('majors', 'metas', 'nests'))
    n_basins = M if not hier else int(hier.get('majors', 1)) * int(hier.get('metas', 1)) * int(hier.get('nests', 1))
    sig = float(c['sigma'])
    # narrowest per-row width: sigma x the smallest width multiplier, / sqrt(aniso) on stretched basins (the
    # geometric-mean width is sigma, so the stiff axis is sigma / sqrt(aniso))
    narrow = sig * min(wm) / math.sqrt(aniso)
    return {'N': N, 'log2_basins': math.log2(n_basins), 'mass_spread': float(c.get('weight_spread') or 0.0),
            'log10_aniso': math.log10(aniso), 'rot': int(c.get('rot') or 0),
            'log10_width_range': math.log10(max(wm) / min(wm)), 'log10_narrow': math.log10(narrow),
            'hier_depth': depth, 'H_p': H, 'info_nats': N * math.log(2.0) - H if H is not None else
            (_info_analytic(N, sig, M) if not hier and len(wm) == 1 and not float(c.get('weight_spread') or 0) else None)}


def _info_analytic(N, sigma, M):
    """N ln(2 / (sigma sqrt(2 pi e))) - ln M: equal separated Gaussian basins of geometric-mean width sigma (matches the
    200k-draw H(p) of U-Base to 0.01 nats; anisotropy at fixed geometric-mean width leaves it unchanged)."""
    return N * math.log(2.0 / (sigma * math.sqrt(2 * math.pi * math.e))) - math.log(M)


def knob_desc(c):
    """Absolute knob values, log-scaled where they act multiplicatively."""
    lg = lambda v: math.log10(max(float(v), 1e-12))
    fw, bw = int(c['fwd_per_cond']) * int(c['conds_per_step']), int(c['bwd_per_cond']) * int(c['conds_per_step'])
    tb = int(c['tb_steps'])
    return {
        # step size / gradient noise
        'log10_tb_lr': lg(c['tb_lr']), 'soap': int(c.get('tb_opt', 'adam') == 'soap'),
        'clip_rel': float(c.get('tb_clip_rel', 0.0)), 'log2_fwd': math.log2(fw),
        'log10_lr_per_draw': lg(c['tb_lr']) - 0.5 * math.log10(fw),   # SGD-noise scale ~ LR / sqrt(batch)
        # store: rows per step, copies, reach of the stored-row kicks
        'log2_bwd': math.log2(max(bw, 1)), 'stored_share': bw / (fw + bw), 'log2_tb_copies': math.log2(int(c['tb_copies'])),
        'tb_kick_law': c.get('tb_kick_law', 'loguni'), 'tb_kick_hi': float(c.get('tb_kick_hi', 2.15)),
        # capacity
        'blocks': int(c['blocks']), 'log2_bins': math.log2(int(c['bins'])), 'log2_tf_width': math.log2(int(c.get('tf_width', 256))),
        # level construction / loss
        'center': c['center'], 'loss': c['loss'], 'beta': float(c['beta']), 'beta_fwd': float(c.get('beta_fwd', 2.0)),
        'knee_mad': float(c.get('knee_mad', 0.0)),
        # schedule and start
        'tb_ramp': int(c['tb_ramp']), 'decay_frac': int(c['tb_decay_steps']) / max(tb, 1), 'tb_lr_end': float(c['tb_lr_end']),
        'start_heat': float(c['noise']) / (2.5 * float(c['sigma'])), 'mle_live': int(c.get('mle_live', 0)),
        'kick_law': c.get('kick_law', 'gauss'), 'mle_mix': float(c.get('mle_mix', 0.0)),
        # score matching (paused by the owner: data only)
        'force_w_tb': float(c.get('force_w_tb', 0.0)), 'force_w_mle': float(c.get('force_w_mle', 0.0)),
        # protocol
        'eval_ema': float(c.get('tb_ema', 0.0)), 'eval_iso': int(c.get('eval_iso', 0)),
    }


KNOB_GROUPS = {
    'step': ['log10_tb_lr', 'soap', 'clip_rel', 'log2_fwd', 'log10_lr_per_draw'],
    'store': ['log2_bwd', 'stored_share', 'log2_tb_copies', 'tb_kick_hi'],
    'capacity': ['blocks', 'log2_bins', 'log2_tf_width'],
    'level': ['beta', 'beta_fwd', 'knee_mad'],
    'schedule': ['tb_ramp', 'decay_frac', 'tb_lr_end', 'start_heat', 'mle_live', 'mle_mix'],
    'force': ['force_w_tb', 'force_w_mle'],
    'protocol': ['eval_ema', 'eval_iso'],
}
PROBLEM_KEYS = ['info_nats', 'N', 'log2_basins', 'mass_spread', 'log10_aniso', 'rot', 'log10_width_range',
                'log10_narrow', 'hier_depth']


def _solved(tr):
    if 'pop_err_kt_meta' in tr:
        pe, cl = tr['pop_err_kt_meta'], tr.get('cov_lost')
    else:
        pe, cl = tr.get('pop_err_kt'), tr.get('cov_lost')
    lo, hi, hm = tr.get('temp_lo'), tr.get('temp_hi'), tr.get('hot_mass')
    if None in (pe, cl, lo, hi, hm):
        return None
    return bool(cl == 0 and pe <= POP_KT and T_LO <= lo and hi <= T_HI and hm <= HOT)


def outcomes(ev, c):
    m0 = int(c['mle_max'])
    fw = int(c['fwd_per_cond']) * int(c['conds_per_step'])
    mle = [e for e in ev if e.get('phase') == 'mle']
    tb = [e for e in ev if e.get('phase') == 'tb']
    if not tb:
        return None
    for e in tb:
        if e.get('calls') is None:
            e['calls'] = (e['step'] - m0) * fw
    kl = lambda e: e['train'].get('kl_mean')
    hold_end = int(c['tb_steps']) - int(c['tb_decay_steps'])
    hold = [e for e in tb if max(int(c['tb_ramp']), hold_end - HOLD_TAIL) <= e['step'] - m0 <= hold_end]
    o = {'kl_mle': kl(mle[-1]) if mle else None, 'kl_hold': _geo([kl(e) for e in hold]), 'n_hold_evals': len(hold),
         'kl_win': _geo([kl(e) for e in tb if WIN[0] <= e['calls'] <= WIN[1]]),
         'n_win_evals': sum(WIN[0] <= e['calls'] <= WIN[1] for e in tb),
         'kl_end': _geo([kl(e) for e in tb[-4:]]), 'calls_done': tb[-1]['calls'],
         'hold_calls_mid': hold[len(hold) // 2]['calls'] if hold else None}
    for bar, k in ((1e-2, '1e2'), (3e-3, '3e3'), (1e-3, '1e3')):
        hit = next((e for e in tb if kl(e) is not None and kl(e) < bar), None)
        o['calls_' + k] = hit['calls'] if hit else None
    sv = [(e['calls'], _solved(e['train'])) for e in tb]
    o['solved_known'] = any(s is not None for _, s in sv)
    hit = next((cl for cl, s in sv if s), None)
    o['calls_solved'] = hit
    o['solved_end'] = sv[-1][1]
    o['lost_end'] = tb[-1]['train'].get('cov_lost')
    return o


def problem_of(name, cid):
    rest = name[len(cid) + 1:]
    return rest.rsplit('_s', 1)[0]


def build(zoos=ZOOS, root=ROOT):
    D = _defaults()
    rows = []
    for z, level in zoos.items():
        zd = os.path.join(root, z)
        H = json.load(open(os.path.join(zd, 'H.json'))) if os.path.exists(os.path.join(zd, 'H.json')) else {}
        cids = {}
        for f in sorted(glob.glob(os.path.join(zd, 'index*.jsonl'))):
            for line in _jl(f):
                cids[line['cid']] = line
        for cf in sorted(glob.glob(os.path.join(zd, '*', 'config.json'))):
            d = os.path.dirname(cf)
            name = os.path.basename(d)
            s = os.path.join(d, 'summary.json')
            if not os.path.exists(s) or json.load(open(s)).get('stopped') != 'done':
                continue
            c = {**D, **json.load(open(cf))}
            cid = next((k for k in sorted(cids, key=len, reverse=True) if name.startswith(k + '_')), name.split('_')[0])
            prob = problem_of(name, cid)
            o = outcomes(_jl(os.path.join(d, 'metrics.jsonl')), c)
            if o is None:
                continue
            diff = cids.get(cid, {}).get('diff', {})
            from_target = any(k in diff for k in ('N', 'kinds', 'M', 'sigma', 'weight_spread', 'aniso', 'rot', 'hier',
                                                  'width_mult'))
            row = {'zoo': z, 'level': level, 'run': name, 'cid': f'{z}:{cid}', 'problem': prob, 'seed': int(c['seed']),
                   'diff': json.dumps(diff, sort_keys=True), 'target_changed': from_target}
            row.update(problem_desc(c, None if from_target else H.get(prob)))
            row.update(knob_desc(c))
            row.update(o)
            rows.append(row)
    return rows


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
    rows = build()
    import collections
    by = collections.Counter((r['zoo'], r['problem']) for r in rows)
    print(f'{len(rows)} finished runs; runs per (zoo, problem):')
    for k, n in sorted(by.items()):
        print(f'  {k[0]:6} {k[1]:10} {n}')
    if '--csv' in sys.argv:
        to_csv(rows, sys.argv[sys.argv.index('--csv') + 1])
