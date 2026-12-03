"""One-body knob effects across zoo levels (owner, 2026-12-02): for every knob value, how runs that use it compare with
their level's baseline, pooled over problems and levels.

  python zoo_effects.py --data L1.json L2.json L3.json --out effects   (the data files zoo_data.py exports)

Per finished run, three responses, each relative to the same level's baseline on the same problem (mean over the
baseline's seeds):
  end  = ln(KL at the end of the 10k budget / baseline's)        (budget-limited: every run is still falling)
  mid  = ln(KL at step 5000 / baseline's at 5000)                 (constant-LR phase for most configs)
  spike = the largest rise of the 200-step training-loss line above its running minimum after step 1000 (nats)
Effects: a ridge regression of each response on one-hot knob values (baseline values are the reference; every config
contributes its runs), lambda 1 per run; 90% intervals by resampling configs (the config is the unit: its runs share
one random draw of knobs). A knob value seen in fewer than 3 configs is reported but flagged. Pooling over problems
assumes an effect is a common multiplier on every problem; per-problem effects are a later step."""
import argparse
import json
import math
import os

import numpy as np


def load(paths):
    rows, base = [], {}
    for li, p in enumerate(paths):
        d = json.load(open(p))
        lv = d.get('level', li + 1)
        knob_base = {k['name']: k['base'] for k in d['knobs']}

        def mid(r):
            for s, k in zip(r['evals']['step'], r['evals']['kl']):
                if s == 5000 and k:
                    return k
            return None

        def spike(r):
            st, v = r['line']['step'], r['line']['kl']
            best, out = math.inf, 0.0
            for s, k in zip(st, v):
                if k is None:
                    continue
                if s > 1000:
                    out = max(out, k - best)
                best = min(best, k)
            return out

        for prob in {r['problem'] for r in d['runs']}:
            br = [r for r in d['runs'] if r['cid'] == 'z000' and r['problem'] == prob and r['status'] == 'done']
            ends = [r['kl_end'] for r in br if r['kl_end']]
            mids = [mid(r) for r in br if mid(r)]
            base[(lv, prob)] = (np.mean(ends) if ends else None, np.mean(mids) if mids else None)
        cfg = {c['cid']: c for c in d['configs']}
        for r in d['runs']:
            if r['status'] != 'done' or r['cid'] == 'z000' or not r['kl_end']:
                continue
            be, bm = base[(lv, r['problem'])]
            m = mid(r)
            rows.append(dict(level=lv, cid=f"L{lv}{r['cid']}", problem=r['problem'], diff=cfg[r['cid']]['diff'],
                             label=cfg[r['cid']]['label'],
                             end=math.log(r['kl_end'] / be) if be else None,
                             mid=math.log(m / bm) if (m and bm) else None, spike=spike(r)))
        # baseline runs' spikes, the reference level for the spike response
        for r in d['runs']:
            if r['cid'] == 'z000' and r['status'] == 'done':
                rows.append(dict(level=lv, cid=f'L{lv}z000', problem=r['problem'], diff={}, label='baseline',
                                 end=0.0, mid=0.0, spike=spike(r)))
    return rows


def features(rows):
    keys = sorted({(k, json.dumps(v)) for r in rows for k, v in r['diff'].items()})
    X = np.zeros((len(rows), len(keys)))
    for i, r in enumerate(rows):
        for k, v in r['diff'].items():
            X[i, keys.index((k, json.dumps(v)))] = 1.0
    return keys, X


def ridge(X, y, lam=1.0):
    Xc = np.hstack([np.ones((len(y), 1)), X])
    A = Xc.T @ Xc + lam * np.diag([0.0] + [1.0] * X.shape[1])
    return np.linalg.solve(A, Xc.T @ y)[1:]


def fit(rows, resp, n_boot=400, seed=0):
    rs = [r for r in rows if r[resp] is not None]
    keys, X = features(rs)
    y = np.array([r[resp] for r in rs])
    beta = ridge(X, y)
    cids = sorted({r['cid'] for r in rs})
    by = {c: [i for i, r in enumerate(rs) if r['cid'] == c] for c in cids}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(len(cids), len(cids))
        idx = [i for j in pick for i in by[cids[j]]]
        b = ridge(X[idx], y[idx])
        b[X[idx].sum(0) == 0] = np.nan   # a resample without the knob value says nothing about it
        boots.append(b)
    boots = np.array(boots)
    lo, hi = np.nanpercentile(boots, 5, axis=0), np.nanpercentile(boots, 95, axis=0)
    ncfg = [len({rs[i]['cid'] for i in np.nonzero(X[:, j])[0]}) for j in range(len(keys))]
    for j in range(len(keys)):   # one config: no spread to resample, no interval
        if ncfg[j] < 2:
            lo[j] = hi[j] = np.nan
    return {keys[j]: (beta[j], lo[j], hi[j], ncfg[j], int(X[:, j].sum())) for j in range(len(keys))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from zoo import TITLE, _g
    rows = load(a.data)
    E = {resp: fit(rows, resp) for resp in ('end', 'mid', 'spike')}
    keys = sorted(E['end'], key=lambda k: E['end'][k][0])
    lines = ['| knob value | configs (runs) | end KL x baseline, 90% CI | KL at 5k x baseline, 90% CI | '
             'largest loss spike vs baseline (nats), 90% CI |', '|---|---|---|---|---|']
    for k in keys:
        name, v = k[0], json.loads(k[1])
        lab = TITLE[name](v) if name in TITLE else f'{name} {_g(v)}'
        b, lo, hi, nc, nr = E['end'][k]
        m = E['mid'].get(k)
        sp = E['spike'].get(k)
        flag = ' (few)' if nc < 3 else ''
        cell = lambda t, f: '–' if t is None else f(t)
        ci = lambda l, h, f: 'no interval' if (l is None or np.isnan(l)) else f(l, h)
        lines.append(f"| {lab}{flag} | {nc} ({nr}) | x{math.exp(b):.2f} (" + ci(lo, hi, lambda l, h: f'{math.exp(l):.2f}-{math.exp(h):.2f}') + ") | "
                     + cell(m, lambda t: f"x{math.exp(t[0]):.2f} (" + ci(t[1], t[2], lambda l, h: f'{math.exp(l):.2f}-{math.exp(h):.2f}') + ")") + ' | '
                     + cell(sp, lambda t: f"{t[0]:+.2f} (" + ci(t[1], t[2], lambda l, h: f'{l:+.2f} to {h:+.2f}') + ")") + ' |')
    n_runs = len([r for r in rows if r['cid'][-4:] != 'z000'])
    cap = (f"*One-body effects of each knob value, from {n_runs} finished non-baseline runs in "
           f"{len({r['cid'] for r in rows}) - len(a.data)} configs across zoo levels {', '.join(str(i + 1) for i in range(len(a.data)))}"
           " (one seed per config in levels 1-3, two in levels 4-5; every run still falling at its 10k-step end). Ridge regression on one-hot knob "
           "values, baseline values as reference; 90% intervals by resampling configs (resamples without the value skipped; none for a value in one config). x1 = no change; below 1 is "
           "better. The baseline's own seed spread is about x0.5-2 mid-run, so an interval that spans 1 is no "
           "effect.*")
    open(os.path.join(a.out, 'effects.md'), 'w', encoding='utf-8').write(cap + '\n\n' + '\n'.join(lines) + '\n')
    clean = lambda v: [None if (isinstance(x, float) and np.isnan(x)) else float(x) if isinstance(x, (float, np.floating)) else x
                       for x in v]
    json.dump({resp: {f'{k[0]}={k[1]}': clean(v) for k, v in E[resp].items()} for resp in E},
              open(os.path.join(a.out, 'effects.json'), 'w'), indent=1)
    print(cap)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
