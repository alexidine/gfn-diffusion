"""Check a molecule's COMPACK calibration pairs against its current scores, after a rescore (2026-12-19: scores made
before the Dec 17 rebuild check held a few structures rebuilt as other crystals, and the calibration pairs carry the
RDF distance read from those scores).

For each pair (structure, minimum) in ``calibration/compack_calibration_pairs.csv`` the RDF distance is looked up in
``score_all.npz`` (row by the structure's path, column by the minimum's path). A pair whose stored distance differs
from the current one by more than ``TOL`` (absolute, in RDF distance units) is reported; with ``--write`` the pairs
file is then rewritten with the current distances (the original kept as ``compack_calibration_pairs_pre_dec19.csv``),
so ``protocol_compack --refit`` can refit the tolerance without rerunning COMPACK. A pair whose structure or minimum
is no longer scored is reported and kept as it is.

usage: python -m eval.day_bench.calib_pairs_check RUN MOL [MOL ...] [--write]
"""
import argparse
import csv
import os
import shutil

import numpy as np

TOL = 1e-4


def norm(p):
    return os.path.normpath(str(p)).replace('\\', '/').lower()


def check(run, mol, write):
    d = os.path.join(run, mol)
    pf = os.path.join(d, 'calibration', 'compack_calibration_pairs.csv')
    if not os.path.exists(pf):
        print(f'{mol}: no pairs file')
        return
    z = np.load(os.path.join(d, 'score_all.npz'))
    row = {norm(p): i for i, p in enumerate(z['path'])}
    col = {norm(p): j for j, p in enumerate(z['ref_path'])}
    rows = list(csv.DictReader(open(pf)))
    changed, missing = [], 0
    for r in rows:
        i, j = row.get(norm(r['structure'])), col.get(norm(r['minimum']))
        if i is None or j is None:
            missing += 1
            continue
        new = float(z['D'][i, j])
        if abs(new - float(r['rdf'])) > TOL:
            changed.append((r, new))
    print(f'{mol}: {len(rows)} pairs, {len(changed)} with a changed RDF distance (> {TOL:g}), {missing} no longer '
          f'scored' + ''.join(f'\n    {os.path.basename(r["structure"])} depth {r["depth"]}: {float(r["rdf"]):.4f} -> '
                              f'{new:.4f} (COMPACK matched {r["nmatched"]})' for r, new in changed))
    if write and changed:
        keep = os.path.join(d, 'calibration', 'compack_calibration_pairs_pre_dec19.csv')
        if not os.path.exists(keep):
            shutil.copy2(pf, keep)
        upd = {id(r): new for r, new in changed}
        with open(pf, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                if id(r) in upd:
                    r = dict(r, rdf=f'{upd[id(r)]:.4f}')
                w.writerow(r)
        print(f'    rewrote {pf} (original kept as {os.path.basename(keep)})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('mols', nargs='+')
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    for m in a.mols:
        check(a.run, m, a.write)


if __name__ == '__main__':
    main()
