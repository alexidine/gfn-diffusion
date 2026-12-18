"""Kernel coverage: how much of the reference landscape's Boltzmann weight lies near a sampler's draws, read at a range
of kernel widths, with no discrete modes.

Reference: every Day minimum (relaxed in our FF) that belongs to a window mode (``protocol_report.modes`` at the
molecule's identity tolerance, ``mode_table`` with the 8 kJ/mol window), each weighted by its own 300 K Boltzmann factor
on Day's corrected energy (FIT+DMA where none), normalised over these minima. A draw set S covers minimum i to the
extent exp(-d_i^2 / (2 s^2)), d_i = the smallest RDF distance from i to a draw in S, in units of the molecule's identity
tolerance, s = the kernel width in the same units. Coverage = sum_i w_i exp(-d_i^2 / (2 s^2)) (Boltzmann-weighted) and
the plain mean over the minima (uniform). Small s approaches exact identity; large s credits draws in the neighbourhood.

Draws: raw = depth 0, legit and rebuilt; relaxed = the deepest depth, legit, rebuilt and free of severe overlap
(``ov`` >= 0.75), as ``protocol_report.found_matrices``. Draws missing from the scored set count as absent. N < all
draws: mean over 50 random subsets (seed 0); N = all: exact.

Inputs: RUN/<mol>/score_all.npz (read only), INTERIM/<mol>/<key>_refined/refine_exp6_tuned.csv,
INTERIM/<mol>/calibration/compack_calibration.csv (15/20), INTERIM/dash/molecules.csv ('in draft').
Output: INTERIM/dash/kernel.csv (sampler, molecule, stage, width, N, boltzmann, uniform; percent).

usage (CPU, one thread; from energy_sampling/):
    python -m eval.day_bench.kernel_coverage [--run RUN] [--interim INTERIM]
"""
import argparse
import csv
import os

import numpy as np

from eval.day_bench.protocol_report import KT, mode_table, modes

KEYS = {'long_f30': 'MXtalGFlow', 'packflow': 'PackFlow', 'random': 'random search, four groups',
        'random_all': 'random search, all groups', 'clari-m': 'Clari-M', 'clari-h': 'Clari-H'}
WIDTHS = tuple(np.round(np.arange(0.25, 6.01, 0.25), 2))
NS = (10, 25, 50, 100, 200, 300, 400, 500)
SUBSETS = 50


def read(path):
    with open(path, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='artifacts/generator_scouting_oct19/small_dec17')
    ap.add_argument('--interim', default='artifacts/generator_scouting_oct19/small_dec17_interim')
    a = ap.parse_args()
    mols = [r['molecule'] for r in read(os.path.join(a.interim, 'dash', 'molecules.csv')) if r['status'] == 'in draft']
    rng = np.random.default_rng(0)
    out = []
    for mol in mols:
        z = {k: v for k, v in np.load(os.path.join(a.run, mol, 'score_all.npz')).items()}
        for k in ('label', 'folder', 'fname'):
            z[k] = z[k].astype(str)
        cal = {r['level']: r for r in read(os.path.join(a.interim, mol, 'calibration', 'compack_calibration.csv'))}
        tol = float(cal['15/20']['tolerance'])
        lab_of = modes(z['D_ref'], tol)
        win_modes = np.nonzero(mode_table(z, lab_of, 8.0)['in_window'])[0]
        ref = np.isin(lab_of, win_modes)
        e = np.where(np.isfinite(z['ref_corrected_rel']), z['ref_corrected_rel'], z['ref_fitdma_rel'])[ref]
        w = np.exp(-(e - e.min()) / KT)
        w /= w.sum()
        deep = max(int(k) for k in z['depth'])
        idx = {(f, fl, int(k)): i for i, (f, fl, k) in enumerate(zip(z['folder'], z['fname'], z['depth']))}
        for key, name in KEYS.items():
            p = os.path.join(a.interim, mol, f'{key}_refined', 'refine_exp6_tuned.csv')
            if not os.path.exists(p):
                continue
            rows = read(p)
            n = len(rows)
            for stage, depth, clash in (('raw', 0, -np.inf), ('relaxed', deep, 0.75)):
                take = [idx.get((f'{key}_refined', r['file'], depth)) for r in rows
                        if r['legit'] == 'True' and r['rebuilt'] == 'True' and float(r.get(f'ov_{depth}', 1)) >= clash]
                take = np.array([i for i in take if i is not None], dtype=int)
                # rows of D for this draw set, in tolerance units, over the window minima; unscored draws are absent
                Dd = z['D'][take][:, ref] / tol if len(take) else np.full((0, int(ref.sum())), np.inf)
                Dd = np.where(np.isfinite(Dd), Dd, np.inf)
                # each draw keeps its slot among the n draws, so subsets of N draws are drawn over all n
                slot = np.full(n, -1)
                slot[:len(take)] = np.arange(len(take))
                for N in NS:
                    if N > n:
                        continue
                    if N == n:
                        dmins = [Dd.min(0) if len(Dd) else np.full(int(ref.sum()), np.inf)]
                    else:
                        dmins = []
                        for _ in range(SUBSETS):
                            s = slot[rng.choice(n, N, replace=False)]
                            s = s[s >= 0]
                            dmins.append(Dd[s].min(0) if len(s) else np.full(int(ref.sum()), np.inf))
                    for wd in WIDTHS:
                        k = np.array([np.exp(-dm ** 2 / (2 * wd ** 2)) for dm in dmins])
                        out.append(dict(sampler=name, molecule=mol, stage=stage, width=wd, N=N,
                                        boltzmann=round(100 * float((k @ w).mean()), 3),
                                        uniform=round(100 * float(k.mean()), 3)))
        print(f'{mol}: {int(ref.sum())} window minima, tolerance {tol}', flush=True)
    path = os.path.join(a.interim, 'dash', 'kernel.csv')
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    print(f'wrote {path}: {len(out)} rows')


if __name__ == '__main__':
    main()
