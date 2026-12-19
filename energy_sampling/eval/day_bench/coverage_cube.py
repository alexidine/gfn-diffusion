"""Coverage of the window modes over three knobs at once: relaxation steps E, draws N and match radius r.

For each molecule in the small-tier draft and each sampler: C(E, N, r) = expected share of window modes with at least
one of N draws (a random subset of the sampler's draws, exact expectation over subsets) whose structure after E FIRE
steps lies within r identity tolerances of one of the mode's members. r = 1 is identity (the report's reach at E = 500,
N = 500); larger r credits near misses. Draws that are not legit, not rebuilt, or severe at depth E (van der Waals
overlap below 0.75) find nothing but still count among the n draws, as in ``protocol_report``.
Also the Boltzmann version: the same credit weighted by each window mode's 300 K weight (``protocol_report.mode_table``,
summed over the mode's members), normalised over the window.

Inputs: RUN/<mol>/score_all.npz (distances; read only), INTERIM/<mol>/<key>_refined/refine_exp6_tuned.csv (the
relaxation records), INTERIM/<mol>/calibration/compack_calibration.csv (tolerance at 15/20), INTERIM/dash/molecules.csv
(molecules 'in draft'). All-groups window.

Expected coverage after N of n draws, with h_m draws finding mode m: 1 - C(n - h_m, N) / C(n, N), averaged over window
modes (or weighted). Exact; no random orders.

Output: INTERIM/dash/cube.csv (sampler, molecule, E, N, r, modes, boltzmann; percent). Checks against dash/reach.csv at
E = 500, N = 500, r = 1.

usage (CPU, one thread; from energy_sampling/):
    python -m eval.day_bench.coverage_cube [--run RUN] [--interim INTERIM] [--radii 1,1.5,2,3]
"""
import argparse
import csv
import os

import numpy as np
from scipy.special import gammaln

from eval.day_bench.protocol_report import found_matrices, mode_table, modes

KEYS = {'long_ctl': 'MXtalGFlow', 'packflow': 'PackFlow', 'random': 'random search, four groups',
        'random_all': 'random search, all groups', 'clari-m': 'Clari-M', 'clari-h': 'Clari-H'}
NS = tuple(sorted({1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500} | set(range(25, 501, 25))))


def read(path):
    with open(path, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def miss_prob(n, h, N):
    """P(no finder among N of n draws) = C(n - h, N) / C(n, N), elementwise over h."""
    h = np.asarray(h, float)
    out = np.zeros_like(h)
    ok = n - h >= N
    lc = lambda a, b: gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)  # noqa: E731
    out[ok] = np.exp(lc(n - h[ok], N) - lc(n, N))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='artifacts/generator_scouting_oct19/small_dec17')
    ap.add_argument('--interim', default='artifacts/generator_scouting_oct19/small_dec17_interim')
    ap.add_argument('--radii', default='1,1.5,2,3')
    a = ap.parse_args()
    radii = [float(x) for x in a.radii.split(',')]
    mols = [r['molecule'] for r in read(os.path.join(a.interim, 'dash', 'molecules.csv')) if r['status'] == 'in draft']
    out = []
    for mol in mols:
        z = {k: v for k, v in np.load(os.path.join(a.run, mol, 'score_all.npz')).items()}
        for k in ('label', 'folder', 'fname'):
            z[k] = z[k].astype(str)
        cal = {r['level']: r for r in read(os.path.join(a.interim, mol, 'calibration', 'compack_calibration.csv'))}
        tol = float(cal['15/20']['tolerance'])
        lab_of = modes(z['D_ref'], tol)
        mt = mode_table(z, lab_of, 8.0)
        win = mt['in_window']
        w = mt['weight'][win] / mt['weight'][win].sum()
        depths = sorted(set(int(k) for k in z['depth']))
        for key, name in KEYS.items():
            p = os.path.join(a.interim, mol, f'{key}_refined', 'refine_exp6_tuned.csv')
            if not os.path.exists(p):
                continue
            rows = read(p)
            n = len(rows)
            for r in radii:
                F, _ = found_matrices(z, rows, [f'{key}_refined'] * n, key, r * tol, lab_of, 0.75, depths)
                for E in depths:
                    h = F[E][:, win].sum(0)
                    for N in NS:
                        if N > n:
                            continue
                        hit = 1 - miss_prob(n, h, N)
                        out.append(dict(sampler=name, molecule=mol, E=E, N=N, r=r, modes=round(100 * hit.mean(), 3),
                                        boltzmann=round(100 * float(hit @ w), 3)))
        print(f'{mol}: {int(win.sum())} window modes, tolerance {tol}', flush=True)
    path = os.path.join(a.interim, 'dash', 'cube.csv')
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    print(f'wrote {path}: {len(out)} rows')
    # check: E = deepest, N = 500, r = 1 equals the report's reach
    reach = {(r['sampler'], r['molecule']): float(r['reach']) for r in read(os.path.join(a.interim, 'dash', 'reach.csv'))}
    bad = [(o['sampler'], o['molecule'], o['modes'], reach.get((o['sampler'], o['molecule'])))
           for o in out if o['E'] == 500 and o['N'] == 500 and o['r'] == 1.0
           and abs(o['modes'] - reach.get((o['sampler'], o['molecule']), np.nan)) > 0.06]
    print(f'check against dash/reach.csv (E 500, N 500, r 1): {len(bad)} mismatches', bad[:5])


if __name__ == '__main__':
    main()
