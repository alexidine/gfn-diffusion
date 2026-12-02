"""Dashboard data for the run zoo (zoo.py): one JSON with every config and run, for the live page.

  python zoo_data.py --out data.json

Per run: the training loss minus the exact target entropy H(p) (with fresh exact draws the training NLL is
H(p) + KL(p||q), so this is a running KL estimate), as 200-step means, and the KL(p||q) evaluations. H(p) per problem is
a 200k-draw Monte Carlo estimate from the exact target (cached in zoo/H.json)."""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zoo import OUT, PROBLEMS, PROBLEM_DESC, QUIVER, BASEVAL, BUDGET, run_cfg, label  # noqa: E402

K = 20   # trace points per mean (trace every 10 steps -> 200-step mean)


def entropy(c):
    import torch
    from target import MixtureTarget
    t = MixtureTarget(N=c['N'], kinds=c['kinds'], d_c=c['d_c'], M=c['M'], sigma=c['sigma'], smooth=c['smooth'],
                      mode_amp=c['mode_amp'], weight_spread=c['weight_spread'], level_amp=c['level_amp'],
                      n_feat=c['n_feat'], seed=c['target_seed'], device='cpu', aniso=c.get('aniso') or 1.0)
    C = t.sample_conditions(c['n_cond'], seed=1000 + c['target_seed'])
    g = torch.Generator().manual_seed(0)
    ci = torch.randint(0, C.shape[0], (200000,), generator=g)
    x, _ = t.sample(C[ci], gen=g)
    return float(-(t.log_r(x, C[ci]) - t.log_z(C[ci])).mean())


def entropies():
    f = f'{OUT}/H.json'
    H = json.load(open(f)) if os.path.exists(f) else {}
    if set(H) != set(PROBLEMS):
        from run import DEFAULTS
        for p in PROBLEMS:
            if p not in H:
                H[p] = entropy({**DEFAULTS, **run_cfg({}, p, 0)})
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
    decay_from = BUDGET - int(cfg['mle_decay_steps'])
    r = {'name': name, 'cid': c['cid'], 'problem': prob, 'seed': seed, 'budget': BUDGET, 'decay_from': decay_from,
         'line': {'step': [], 'wall': [], 'kl': []}, 'evals': {'step': [], 'wall': [], 'kl': []},
         'kl_end': None, 'kl_at_decay': None, 'steps_done': 0, 'minutes': None, 'error': None}
    if not os.path.isdir(d):
        r['status'] = 'queued'
        return r
    ev = [e for e in jl(f'{d}/metrics.jsonl') if isinstance(e.get('train'), dict) and e['train'].get('kl_mean') is not None]
    es = [e['step'] for e in ev]
    ew = [e.get('wall_s', 0.0) / 60 for e in ev]
    r['evals'] = {'step': es, 'wall': [rnd(w) for w in ew], 'kl': [rnd(e['train']['kl_mean']) for e in ev]}
    tr = [e for e in jl(f'{d}/trace.jsonl') if 'loss' in e]
    if len(tr) >= K:
        st = np.array([e['step'] for e in tr], float)
        lo = np.array([e['loss'] for e in tr], float) - H[prob]
        n = len(lo) // K
        sm, ss = lo[:n * K].reshape(n, K).mean(1), st[:n * K].reshape(n, K)[:, -1]
        wall = np.interp(ss, es, ew) if len(es) > 1 else np.full_like(ss, np.nan)
        r['line'] = {'step': [int(s) for s in ss], 'wall': [rnd(w) for w in wall],
                     'kl': [rnd(v) if v > 0 else None for v in sm]}
        r['steps_done'] = int(st[-1])
    if ev:
        r['minutes'] = rnd(ew[-1], 3)
        at = [e for e in ev if e['step'] == decay_from]
        r['kl_at_decay'] = rnd(at[0]['train']['kl_mean']) if at else None
    summ = f'{d}/summary.json'
    if os.path.exists(summ) and json.load(open(summ)).get('stopped') == 'done':
        r['status'] = 'done'
        r['kl_end'] = rnd(ev[-1]['train']['kl_mean']) if ev else None
        return r
    log = f'{OUT}/{name}.log'
    txt = open(log, errors='replace').read() if os.path.exists(log) else ''
    if 'Traceback' in txt:
        r['status'] = 'failed'
        r['error'] = [l for l in txt.strip().splitlines() if l.strip()][-1][:300]
    else:
        r['status'] = 'running'
    return r


def build():
    H = entropies()
    configs = jl(f'{OUT}/index.jsonl')
    runs = [one_run(c, p, s, H) for c in configs for s in c['seeds'] for p in PROBLEMS]
    return {'updated': time.strftime('%Y-%m-%d %H:%M'),
            'budget_note': f'{BUDGET // 1000}k MLE steps per run; peak LR held, then cosine decay to 0.1x over the '
                           f'shaded window (default the last {int(BASEVAL["decay_frac"] * BUDGET)} steps)',
            'problems': [{'name': p, 'desc': PROBLEM_DESC[p], 'H': rnd(H[p], 5)} for p in PROBLEMS],
            'knobs': [{'name': k, 'label': l, 'base': BASEVAL[k], 'values': v} for k, (l, v) in QUIVER.items()],
            'configs': [{'cid': c['cid'], 'diff': c['diff'], 'label': label(c['diff'])} for c in configs],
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
