"""Tables for REPORT.md from the out/*.jsonl files of toy_floor.py, mode_sweep.py, leak_check.py and crystal_rows.py.

    python analysis/spline_floor/summarise.py > analysis/spline_floor/out/tables.md
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')


def rows(pattern):
    r = []
    for f in sorted(glob.glob(os.path.join(OUT, pattern))):
        r += [json.loads(l) for l in open(f)]
    return r


def f4(v):
    return '-' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.4f}'


def toy_tables():
    R = rows('toy_*.jsonl')
    if not R:
        return
    by = defaultdict(list)
    for r in R:
        by[(r['problem'], r['bins'], r['h_min'])].append(r)
    probs = [p for p in ('UBase', 'UMany', 'UStr', 'UDim8') if any(k[0] == p for k in by)]
    bins = sorted({k[1] for k in by})

    def summed(p, K, h, key):
        rs = by.get((p, K, h), [])
        if not rs:
            return None
        N = max(r['row'] for r in R if r['problem'] == p) + 1
        per = defaultdict(list)
        for r in rs:
            per[r['row']].append(r[key])
        if len(per) < N:
            return None   # incomplete
        return sum(np.mean(v) for v in per.values())

    for h in (1e-7, 1e-5, 1e-3):
        print(f'\n**Toy floor, summed over rows (nats), h_min = {h:g}.** Cell: best start / NF uniform start.\n')
        print('| problem | ' + ' | '.join(f'{K} bins' for K in bins) + ' |')
        print('|---|' + '---|' * len(bins))
        for p in probs:
            cells = []
            for K in bins:
                a, b = summed(p, K, h, 'kl'), summed(p, K, h, 'kl_uniform_init')
                cells.append('-' if a is None else f'{a:.4f} / {b:.3f}')
            print(f'| {p} | ' + ' | '.join(cells) + ' |')
    print('\n**Toy floor per row (nats), h_min 1e-7, best start; conditionals: mean over the conditioning points.**\n')
    for p in probs:
        N = max(r['row'] for r in R if r['problem'] == p) + 1
        print(f'\n{p}\n')
        print('| row (kind, modes) | ' + ' | '.join(f'{K}' for K in bins) + ' |')
        print('|---|' + '---|' * len(bins))
        for j in range(N):
            rs = [r for r in R if r['problem'] == p and r['row'] == j and r['h_min'] == 1e-7]
            if not rs:
                continue
            cells = []
            for K in bins:
                v = [r['kl'] for r in rs if r['bins'] == K]
                u = [r['kl_uniform_init'] for r in rs if r['bins'] == K]
                cells.append(f'{np.mean(v):.4f} / {np.mean(u):.3f}' if v else '-')
            nm = sorted({r['n_modes'] for r in rs})
            print(f'| {j} ({rs[0]["kind"]}, {nm}) | ' + ' | '.join(cells) + ' |')


def sweep_tables():
    for fn, title in (('sweep_modes_b.jsonl', 'M equal modes, sigma 0.02, bounded row'),
                      ('sweep_sigma_b.jsonl', 'M modes of width sigma, bounded row')):
        R = rows(fn)
        if not R:
            continue
        bins = sorted({r['bins'] for r in R})
        print(f'\n**Single-row floor KL (nats), {title}, h_min 1e-7.** Cell: best start / NF uniform start.\n')
        print('| M, sigma | ' + ' | '.join(f'{K}' for K in bins) + ' |')
        print('|---|' + '---|' * len(bins))
        for key in sorted({(r['M'], r['sigma']) for r in R}, key=lambda k: (k[0], -k[1])):
            cells = []
            for K in bins:
                v = [r for r in R if (r['M'], r['sigma'], r['bins']) == (*key, K)]
                cells.append(f'{v[0]["kl"]:.4f} / {v[0]["kl_uniform_init"]:.3f}' if v else '-')
            print(f'| {key[0]}, {key[1]:g} | ' + ' | '.join(cells) + ' |')


def leak_table():
    R = rows('leak_check.jsonl')
    if not R:
        return
    print('\n**Height-floor leak, U-Base rows.** KL (nats) and bins at the floor (height < 2 h_min); prediction bins x h_min.\n')
    print('| row | bins | h_min | best start: KL, floor bins | uniform start: KL, floor bins | bins x h_min |')
    print('|---|---|---|---|---|---|')
    key = sorted({(r['row'], r['bins'], r['h_min']) for r in R}, key=lambda k: (k[0], k[1], -k[2]))
    for k in key:
        b = [r for r in R if (r['row'], r['bins'], r['h_min']) == k and r['start'] == 'best']
        u = [r for r in R if (r['row'], r['bins'], r['h_min']) == k and r['start'] == 'uniform']
        if not b or not u:
            continue
        print(f'| {k[0]} ({b[0]["kind"]}, {b[0]["n_modes"]} modes) | {k[1]} | {k[2]:g} | {b[0]["kl"]:.4f}, {b[0]["n_floor_bins"]} '
              f'| {u[0]["kl"]:.4f}, {u[0]["n_floor_bins"]} | {k[1] * k[2]:.4f} |')


def crystal_tables():
    R = rows('mipcas_marginals*.jsonl')
    if R:
        print('\n**MIPCAS marginals.** Held-out NLL (nats/row) above the best bins count, h_min 1e-7; knee = fewest bins '
              'within 0.005 nats of the best.\n')
        print('| row | set | modes | narrowest mode sigma (latent) | 8 | 16 | 24 | 32 | 48 | 64 | knee (bins) | leak at 32: NLL(1e-3) - NLL(1e-7) |')
        print('|---|---|---|---|---|---|---|---|---|---|---|---|')
        for j in range(12):
            for s in ('anchors', 'children'):
                rs = [r for r in R if r['row'] == j and r['set'] == s]
                if not rs:
                    continue
                lo = {r['bins']: r['test_nll'] for r in rs if r['h_min'] == 1e-7}
                hi = [r['test_nll'] for r in rs if r['h_min'] == 1e-3 and r['bins'] == 32]
                best = min(lo.values())
                knee = min([K for K, v in lo.items() if v - best <= 0.005], default=None)
                cells = [f'{lo[K] - best:.3f}' if K in lo else '-' for K in (8, 16, 24, 32, 48, 64)]
                sm = rs[0]['sig_min']
                print(f'| {j} ({rs[0]["kind"]}) | {s} | {rs[0]["n_modes"]} | {"-" if sm is None else f"{sm:.4f}"} | '
                      + ' | '.join(cells) + f' | {knee} | {(hi[0] - lo[32]) if hi and 32 in lo else float("nan"):.4f} |')
    R = rows('mipcas_mixture_*.jsonl')
    if R:
        bins = sorted({r['bins'] for r in R})
        print('\n**MIPCAS anchor-blob model, exact conditionals p(x_j | x_<j).** Floor KL (nats), h_min 1e-7, mean over '
              'conditioning points. Cell: best start / NF uniform start.\n')
        print('| row | ESS (anchor images) | modes | ' + ' | '.join(f'{K}' for K in bins) + ' |')
        print('|---|---|---|' + '---|' * len(bins))
        tot = defaultdict(float)
        totu = defaultdict(float)
        for j in range(12):
            rs = [r for r in R if r['row'] == j and r['h_min'] == 1e-7]
            if not rs:
                continue
            cells = []
            for K in bins:
                v = [r['kl'] for r in rs if r['bins'] == K]
                u = [r['kl_uniform_init'] for r in rs if r['bins'] == K]
                tot[K] += np.mean(v) if v else np.nan
                totu[K] += np.mean(u) if u else np.nan
                cells.append(f'{np.mean(v):.4f} / {np.mean(u):.3f}' if v else '-')
            ess = np.mean([r['ess'] for r in rs if r['bins'] == bins[0]])
            nm = sorted({r['n_modes'] for r in rs})
            print(f'| {j} ({rs[0]["kind"]}) | {ess:.1f} | {nm} | ' + ' | '.join(cells) + ' |')
        print('| sum | | | ' + ' | '.join(f'{tot[K]:.4f} / {totu[K]:.3f}' for K in bins) + ' |')
        lk = [(r['row'], r['kl']) for r in R if r['bins'] == 32 and r['h_min'] == 1e-3]
        l7 = [(r['row'], r['kl']) for r in R if r['bins'] == 32 and r['h_min'] == 1e-7]
        if lk and l7:
            print(f'\nleak at 32 bins, summed over rows (mean per row x rows): KL(1e-3) - KL(1e-7) = '
                  f'{sum(np.mean([v for jj, v in lk if jj == j]) - np.mean([v for jj, v in l7 if jj == j]) for j in sorted({a for a, _ in lk})):.4f} nats')
    R = rows('mipcas_binned.jsonl')
    if R:
        print('\n**MIPCAS children, binned conditionals.** Held-out NLL above the best bins count (nats/row), weighted '
              'by bin share; h_min 1e-7.\n')
        print('| row | conditioned on | modes (per cell, median) | 8 | 16 | 32 | 64 |')
        print('|---|---|---|---|---|---|---|')
        for j in range(12):
            for sch in ('row0_q5', 'row01_q3x3'):
                rs = [r for r in R if r['row'] == j and r['scheme'] == sch]
                if not rs:
                    continue
                cells = sorted({r['cell'] for r in rs})
                agg = {}
                for K in (8, 16, 32, 64):
                    v = [(r['share'], r['test_nll']) for r in rs if r['bins'] == K]
                    if len(v) == len(cells):
                        sh = sum(a for a, _ in v)
                        agg[K] = sum(a * b for a, b in v) / sh
                if not agg:
                    continue
                best = min(agg.values())
                nm = np.median([r['n_modes'] for r in rs if r['bins'] == 8])
                print(f'| {j} | {sch} | {nm:g} | ' + ' | '.join(f'{agg[K] - best:.3f}' if K in agg else '-'
                                                           for K in (8, 16, 32, 64)) + ' |')


if __name__ == '__main__':
    toy_tables()
    sweep_tables()
    leak_table()
    crystal_tables()
