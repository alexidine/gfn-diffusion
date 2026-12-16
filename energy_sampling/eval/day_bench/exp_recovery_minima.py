"""COMPACK of the experimental crystal against every Day minimum in a set of space groups (CPU, licensed CSD Python
API), for ``exp_recovery_table``'s exact-sampler reference: the reference must count the same event as a sampler's
matches (a structure overlaying the experimental crystal at 20/20 or 15/20 molecules), not landings in an RDF mode.

Reads ``exp_recovery``'s OUT_DIR/exp_<REFCODE>.cif and compares it with every Day minimum of ``--groups`` after
exp-6 relaxation (``ref_all/depth_500``, the structures an exact exp-6 sampler that lands in that basin ends at, and
what a sampler's relaxed endpoint is compared on), writing OUT_DIR/exp_<mol>_minima_relaxed.csv.

usage (from energy_sampling/, the CSD Python API venv):
    python -m eval.day_bench.exp_recovery_minima PILOT MOL REFCODE OUT_DIR [--groups 2,14,19,61] [--workers 3]
"""
import argparse
import csv
import os

import numpy as np

from eval.day_bench.exp_recovery import _cif_of, run, write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pilot')
    ap.add_argument('mol')
    ap.add_argument('refcode')
    ap.add_argument('out_dir')
    ap.add_argument('--groups', default='2,14,19,61')
    ap.add_argument('--shell', type=int, default=20)
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    md = os.path.join(a.pilot, a.mol)
    exp_cif = os.path.join(a.out_dir, f'exp_{a.refcode}.cif')
    z = np.load(os.path.join(md, 'score_all.npz'))
    files, sg = z['ref_file'].astype(str), z['ref_sg']
    paths = z['ref_path'].astype(str)
    groups = [int(g) for g in a.groups.split(',')]
    cache = os.path.join(a.out_dir, 'cif_cache')
    todo = [i for i in range(len(files)) if sg[i] in groups]
    res = run([(i, _cif_of(paths[i], cache)) for i in todo], a.shell, exp_cif, a.workers) if todo else []
    rows = [dict(minimum=files[i], day_sg=int(sg[i]), nmatched='' if n is None else n,
                 rmsd='' if r is None else f'{r:.3f}', error=err) for i, n, r, err in res]
    write(os.path.join(a.out_dir, f'exp_{a.mol}_minima_relaxed.csv'), rows)
    n15 = sum(1 for r in rows if r['nmatched'] != '' and int(r['nmatched']) >= 15 and int(r['day_sg']) in groups)
    n20 = sum(1 for r in rows if r['nmatched'] != '' and int(r['nmatched']) >= 20 and int(r['day_sg']) in groups)
    print(f'{a.mol}: {len(todo)} relaxed minima compared; in groups {a.groups}: {n20} match 20/20, {n15} match 15/20',
          flush=True)


if __name__ == '__main__':
    main()
