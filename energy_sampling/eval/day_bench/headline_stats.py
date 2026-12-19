"""Primary endpoint of the Day benchmark with intervals and paired tests, from each molecule's ``protocol_report``
modes table (``<mol>/report_<view>/protocol_modes<tag>.csv``: per window mode, the draws of each source that find it
after the deepest relaxation).

Primary endpoint (owner 2026-12-16: all of Day's groups by default; ``--view 4groups`` gives the parallel development
view): reach = share of a molecule's window modes found by at least one draw, averaged over molecules with equal weight
(the mean, not the median). Per source against ``--ours``, on the molecules both were scored on:
- our mean on the same molecules, and the paired difference in mean reach with a 95% t-interval over molecules;
- molecules won, tied and lost;
- the primary test, at molecule level: two-sided sign-flip (paired permutation) p over the per-molecule differences,
  exact over all 2^n assignments up to EXACT_MAX molecules (with 6 the smallest possible p is 0.031), else from
  N_FLIPS seeded random assignments (p = (hits + 1) / (N_FLIPS + 1)), and its Holm adjustment over all comparisons;
- a mode-level supplement that describes these molecules and draw sets only: modes only ours found (b) against modes
  only the other found (c), pooled over molecules (so weighted by mode count), exact two-sided binomial (McNemar) p.
Fewer than ``--min_mols`` shared molecules: descriptive only (no interval or test). Draw-to-draw noise inside a molecule
is in neither the interval nor the test (one draw set per sampler).

usage:
    python -m eval.day_bench.headline_stats PILOT OUT_CSV [--view allgroups|4groups] [--ours long_ctl] [--min_mols 4]
"""
import argparse
import csv
import os

import numpy as np
import itertools

from scipy.stats import binomtest, t as student_t

MOLS = 'dihixl,dunven,fowbau,lijfug,mexcup,xdhurc'
#: the sign-flip test enumerates all 2^n assignments up to EXACT_MAX molecules (2^16 x 16 int64 = 8 MB); above, it draws
#: N_FLIPS random assignments in chunks of CHUNK (all 2^27 at the 27-molecule small tier would need 27 GB)
EXACT_MAX, N_FLIPS, CHUNK = 16, 200_000, 20_000


def found_sets(pilot, mol, view, tag):
    """{source: bool [window modes]} found at the deepest depth, or None when the table is missing."""
    p = os.path.join(pilot, mol, f'report_{view}', f'protocol_modes{tag}.csv')
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p, encoding='utf-8')))
    cols = [k for k in rows[0] if k.endswith(' steps') and ': draws finding it at ' in k]
    return {k.split(': draws finding it at ')[0]: np.array([int(r[k]) > 0 for r in rows]) for k in cols}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pilot')
    ap.add_argument('out_csv')
    ap.add_argument('--view', default='allgroups', choices=('allgroups', '4groups'))
    ap.add_argument('--mols', default=MOLS)
    ap.add_argument('--ours', default='long_ctl')
    ap.add_argument('--tag', default='_15of20')
    ap.add_argument('--min_mols', type=int, default=4)
    a = ap.parse_args()
    F = {m: found_sets(a.pilot, m, a.view, a.tag) for m in a.mols.split(',')}
    F = {m: f for m, f in F.items() if f}
    sources = sorted({s for f in F.values() for s in f})
    rows = []
    for s in sources:
        mols = [m for m in F if s in F[m] and a.ours in F[m]]
        reach = np.array([100 * F[m][s].mean() for m in mols])
        ours = np.array([100 * F[m][a.ours].mean() for m in mols])
        row = {'source': s, 'molecules': len(mols), 'mean reach (%)': round(float(reach.mean()), 1),
               'median reach (%)': round(float(np.median(reach)), 1)}
        if s != a.ours:
            d = ours - reach
            n = len(d)
            b = int(sum((F[m][a.ours] & ~F[m][s]).sum() for m in mols))
            c = int(sum((~F[m][a.ours] & F[m][s]).sum() for m in mols))
            row.update({'ours on the same molecules, mean reach (%)': round(float(ours.mean()), 1),
                        'ours minus this, mean reach (points)': round(float(d.mean()), 1),
                        'molecules ours higher / tied / lower': f'{int((d > 0).sum())} / {int((d == 0).sum())} / '
                                                                 f'{int((d < 0).sum())}',
                        'modes only ours found': b, 'modes only this found': c,
                        'mode-level p (McNemar; these molecules and draws only)':
                            f'{binomtest(b, b + c, 0.5).pvalue:.3g}' if b + c else '1'})
            if n >= a.min_mols:
                half = student_t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
                if n <= EXACT_MAX:  # every one of the 2^n sign assignments
                    flips = np.array(list(itertools.product((1, -1), repeat=n)))
                    p = float(np.mean(np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12))
                    method = f'exact, all 2^{n} sign flips'
                else:  # seeded random sign flips; p = (hits + 1) / (draws + 1)
                    rng = np.random.default_rng(0)
                    hits = 0
                    for _ in range(N_FLIPS // CHUNK):
                        flips = rng.choice((1, -1), size=(CHUNK, n))
                        hits += int((np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12).sum())
                    p = (hits + 1) / (N_FLIPS + 1)
                    method = f'Monte Carlo, {N_FLIPS:,} random sign flips (seed 0)'
                row['95% t-interval over molecules'] = f'{d.mean() - half:.1f} to {d.mean() + half:.1f}'
                row['molecule-level p (sign-flip)'] = p
                row['sign-flip method'] = method
            else:
                row['95% t-interval over molecules'] = f'{n} molecules: descriptive only'
        rows.append(row)
    # Holm over the molecule-level tests
    comp = sorted([r for r in rows if 'molecule-level p (sign-flip)' in r],
                  key=lambda r: r['molecule-level p (sign-flip)'])
    k, running = len(comp), 0.0
    for i, r in enumerate(comp):
        running = max(running, min(1.0, (k - i) * r['molecule-level p (sign-flip)']))
        r['molecule-level p, Holm-adjusted'] = running
    for r in rows:
        for key in ('molecule-level p (sign-flip)', 'molecule-level p, Holm-adjusted'):
            if key in r:
                r[key] = f'{r[key]:.3g}'
    rows.sort(key=lambda r: -r['mean reach (%)'])
    keys = list(dict.fromkeys(k for r in rows for k in r))
    os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
    with open(a.out_csv, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: r.get(k, '') for k in keys} for r in rows])
    print(f'{a.view}: mean reach over molecules (window modes found after relaxation), paired against {a.ours}; '
          f't-interval and sign-flip test over molecules (exact up to {EXACT_MAX}, else Monte Carlo) (Holm over {k}); McNemar pools modes, a supplement')
    for r in rows:
        print('  ' + '; '.join(f'{k} {v}' for k, v in r.items()))


if __name__ == '__main__':
    main()
