"""Panel table of experimental-structure recovery, from ``exp_recovery`` outputs (no COMPACK runs; CPU, seconds).

Per molecule and sampler, from OUT_DIR/exp_<mol>.csv (per-sampler counts) and OUT_DIR/exp_<mol>_pairs.csv (every
endpoint compared with the experimental crystal by COMPACK at 30% / 30 degrees, 20-molecule shell):

- found: endpoints matching the experimental crystal, at two rules: at least 15 of 20 molecules, and all 20 of 20
  (the CSP convention).
- draws per match = all draws / matches (an invalid draw costs a draw and finds nothing; the geometric 1 / hit rate,
  not the expected position of the first match), with an exact 95% Clopper-Pearson interval.
- draws per match given the right cell: our model and random search counted over draws in the experimental space
  group only; P1 generators over draws whose cell holds a whole multiple of the experimental form's molecules per
  primitive cell. It answers a different question (cost once the space group or cell size is known); blank where the
  experimental space group is not one the sampler draws.
- trained on the molecule: from the generators' published training lists (``external_generators/leak_lists``,
  PackFlow ``data/refcodes``); unknown where the list is not public.
- the exp-6 ceiling (Day's experimental minimum relaxed under exp-6, against the experimental crystal) and flags for
  molecules where the reference itself is weak.

usage (from energy_sampling/):
    python -m eval.day_bench.exp_recovery_table PILOT OUT_DIR

Writes OUT_DIR/exp_recovery_panel.csv and prints a summary.
"""
import argparse
import csv
import glob
import os
import re

import numpy as np
from scipy.stats import beta

CLARI_SPLIT = {'clari-h', 'clari-m', 'crystaf', 'packora'}  # trained on the Clari CSD split: all six panel molecules
PACKFLOW_HELD_OUT = {'fowbau', 'xdhurc'}  # absent from PackFlow's data/refcodes splits
OURS = {'long_f30', 'random'}  # our model (trained on exp-6 energy only, no panel molecule) and random search
FLAGS = {
    'dihixl': 'exp-6 moves the experimental minimum: relaxed, it matches the experimental crystal 15/20 only',
    'dunven': "Day's best minimum matches experiment at RMSD 0.69 A only",
    'fowbau': "experimental space group 11 absent from Day's set; matched Day's P21 minimum",
}


def trained(sampler, mol):
    if sampler in OURS:
        return 'no'
    if sampler in CLARI_SPLIT:
        return 'yes'
    if sampler == 'packflow':
        return 'no' if mol in PACKFLOW_HELD_OUT else 'yes'
    return 'unknown'


def per_match(n, k):
    """(n / k, low, high): draws per match with an exact 95% interval on the hit rate; k = 0 gives (inf, n/3.7, inf)."""
    if n == 0:
        return np.nan, np.nan, np.nan
    lo_p = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi_p = beta.ppf(0.975, k + 1, n - k)
    return (n / k if k else np.inf), 1 / hi_p, (1 / lo_p if lo_p > 0 else np.inf)


def fmt(x):
    return '' if not np.isfinite(x) else f'{x:.0f}' if x >= 10 else f'{x:.1f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pilot')
    ap.add_argument('out_dir')
    ap.add_argument('--energy', default='exp6_tuned')
    a = ap.parse_args()
    out = []
    for f in sorted(glob.glob(os.path.join(a.out_dir, 'exp_*.csv'))):
        if f.endswith(('_minima.csv', '_pairs.csv', '_panel.csv')):
            continue
        mol = os.path.basename(f)[4:-4]
        rows = list(csv.DictReader(open(f)))
        pairs = list(csv.DictReader(open(os.path.join(a.out_dir, f'exp_{mol}_pairs.csv'))))
        minima = list(csv.DictReader(open(os.path.join(a.out_dir, f'exp_{mol}_minima.csv'))))
        best = max((m for m in minima if m['nmatched']), key=lambda m: (int(m['nmatched']), -float(m['rmsd'])))
        z = np.load(os.path.join(a.pilot, mol, 'score_all.npz'))
        zprim = int(z['ref_zprim'][list(z['ref_file'].astype(str)).index(best['minimum'])])
        exp_sg = int(rows[0]['experimental space group'])
        for r in rows:
            s = r['sampler']
            refine = list(csv.DictReader(open(os.path.join(a.pilot, mol, f'{s}_refined', f'refine_{a.energy}.csv'))))
            n = len(refine)
            if s in OURS:
                sg_of = lambda fn: int(re.search(r'_sg(\d+)_', fn).group(1))
                right = {x['file'] for x in refine if sg_of(x['file']) == exp_sg}
            else:
                right = {x['file'] for x in refine if x['z'] and int(x['z']) % zprim == 0}
            mine = [p for p in pairs if p['sampler'] == s and p['nmatched']]
            m15 = [p for p in mine if int(p['nmatched']) >= 15]
            m20 = [p for p in mine if int(p['nmatched']) >= 20]
            no_verdict = sum(1 for p in pairs if p['sampler'] == s and not p['nmatched'])
            row = {'molecule': mol, 'sampler': s, 'trained on this molecule': trained(s, mol), 'draws': n,
                   'valid endpoints': r['valid endpoints'], 'compared by COMPACK': len(mine) + no_verdict,
                   'no COMPACK verdict': no_verdict,
                   'found (>= 15/20 molecules)': len(m15), 'found (20/20 molecules)': len(m20),
                   'best RMSD at 20/20 (A)': f'{min(float(p["rmsd"]) for p in m20):.3f}' if m20 else ''}
            for tag, m in (('15/20', m15), ('20/20', m20)):
                v, lo, hi = per_match(n, len(m))
                row[f'draws per match, {tag}'] = fmt(v) if len(m) else f'> {n}'
                row[f'draws per match, {tag}, 95% interval'] = f'{fmt(lo)}-{fmt(hi) or "inf"}'
                k = sum(p['endpoint'] in right for p in m)
                row[f'draws per match given the right cell, {tag}'] = (
                    '' if not right else fmt(len(right) / k) if k else f'> {len(right)}')
            row['right-cell draws'] = len(right)
            row['RDF hits on the experimental mode (screen)'] = r['endpoints finding the experimental mode']
            row['experimental mode above lowest exp-6 minimum (kJ/mol)'] = r[
                'experimental mode energy above lowest under exp-6 (kJ/mol)']
            row['exp-6 ceiling (molecules matched / RMSD A)'] = (
                f"{r.get('exp-6 ceiling: Day experimental minimum relaxed, molecules matched', '')}/"
                f"{r.get('exp-6 ceiling RMSD (A)', '')}")
            row['flag'] = FLAGS.get(mol, '')
            out.append(row)
    path = os.path.join(a.out_dir, 'exp_recovery_panel.csv')
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    mols = sorted({o['molecule'] for o in out})
    order = ['long_f30', 'clari-h', 'clari-m', 'crystaf', 'packflow', 'sala', 'packora', 'random', 'mcf']
    print('Matches to the experimental crystal, COMPACK 20/20 (15/20), and all-draw draws per 20/20 match '
          '[95% interval]; * = trained on the molecule, ? = training list not public. 500 draws per cell, one seed.')
    print('sampler'.ljust(10) + ''.join(m.ljust(24) for m in mols))
    for s in order:
        cells = []
        for m in mols:
            o = [x for x in out if x['molecule'] == m and x['sampler'] == s]
            if not o:
                cells.append('-'.ljust(24))
                continue
            o = o[0]
            mark = {'yes': '*', 'unknown': '?', 'no': ''}[o['trained on this molecule']]
            cells.append(f"{o['found (20/20 molecules)']}({o['found (>= 15/20 molecules)']}) "
                         f"{o['draws per match, 20/20']}[{o['draws per match, 20/20, 95% interval']}]{mark}".ljust(24))
        print(s.ljust(10) + ''.join(cells))
    for m in mols:
        if FLAGS.get(m):
            print(f'  {m}: {FLAGS[m]}')
    print(f'wrote {path}')


if __name__ == '__main__':
    main()
