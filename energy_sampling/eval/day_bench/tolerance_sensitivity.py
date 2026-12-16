"""Sensitivity of reach to the identity tolerance: does the RDF cut favour some samplers over others?

Modes and the window stay as the benchmark defines them (complete linkage at the COMPACK-calibrated 15/20 tolerance,
all of Day's groups unless ``--groups``); only the hit criterion is widened: a valid relaxed endpoint finds a mode when
its RDF distance to a member is within ``scale`` x the tolerance (``protocol_report.found_matrices`` with the larger
cut). Mean reach over molecules per sampler for each scale, and each sampler's rank.

usage:
    python -m eval.day_bench.tolerance_sensitivity PILOT OUT_CSV [--scales 1,1.25,1.5] [--groups all]
"""
import argparse
import csv
import os

import numpy as np

from eval.day_bench import protocol_report as pr

MOLS = 'dihixl,dunven,fowbau,lijfug,mexcup,xdhurc'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pilot')
    ap.add_argument('out_csv')
    ap.add_argument('--mols', default=MOLS)
    ap.add_argument('--scales', default='1,1.25,1.5')
    ap.add_argument('--groups', default='all')
    ap.add_argument('--energy', default='exp6_tuned')
    a = ap.parse_args()
    scales = [float(x) for x in a.scales.split(',')]
    reach = {}
    for mol in a.mols.split(','):
        md = os.path.join(a.pilot, mol)
        z = {k: v for k, v in np.load(os.path.join(md, 'score_all.npz')).items()}
        for k in ('label', 'folder', 'fname'):
            z[k] = z[k].astype(str)
        if a.groups != 'all':
            z = pr.restrict(z, [int(g) for g in a.groups.split(',')])
        cal = {r['level']: r for r in csv.DictReader(open(os.path.join(md, 'calibration', 'compack_calibration.csv')))}
        tol = float(cal['15/20']['tolerance'])
        lab_of = pr.modes(z['D_ref'], tol)
        win = pr.mode_table(z, lab_of, 8.0)['in_window']
        deep = int(z['depth'].max())
        for lab in sorted(set(z['label'])):
            d = os.path.join(md, f'{lab}_refined')
            rows = list(csv.DictReader(open(os.path.join(d, f'refine_{a.energy}.csv'))))
            for sc in scales:
                F, _ = pr.found_matrices(z, rows, [os.path.basename(d)] * len(rows), lab, sc * tol, lab_of, 0.75,
                                         [deep])
                reach.setdefault((lab, sc), {})[mol] = 100 * float(F[deep].any(0)[win].mean())
        print(f'{mol}: done', flush=True)
    labs = sorted({l for l, _ in reach})
    out = []
    for lab in labs:
        row = {'sampler': lab, 'molecules': len(reach[(lab, scales[0])])}
        for sc in scales:
            row[f'mean reach at {sc:g} x tolerance (%)'] = round(float(np.mean(list(reach[(lab, sc)].values()))), 1)
        out.append(row)
    for sc in scales:
        key = f'mean reach at {sc:g} x tolerance (%)'
        six = sorted([r for r in out if r['molecules'] == len(a.mols.split(','))], key=lambda r: -r[key])
        for i, r in enumerate(six):
            r[f'rank at {sc:g} x (six-molecule samplers)'] = i + 1
    with open(a.out_csv, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in out for k in r)))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print('  ' + '; '.join(f'{k} {v}' for k, v in r.items()))


if __name__ == '__main__':
    main()
