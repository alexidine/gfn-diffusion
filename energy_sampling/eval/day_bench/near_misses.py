"""How strict is the RDF tolerance for recall? COMPACK on a sample of near misses (local only: needs the CSD Python API).

A near miss: one of Day's 10 most stable modes that a sampler does not match at the tolerance although a clash-free relaxed
draw lies within three tolerances of a member. Per molecule and sampler (``KEYS``) up to two are drawn at random, and COMPACK
compares that nearest draw with that nearest member (shell of 20; a match is 15 or more). Molecules on which one comparison
takes 5 s or more (``SLOW``) are left out. ``near`` and ``far``: how many of the ten are 1 to 3 and more than 3 tolerances away.

usage (one process, one thread, about 8 min per half):  python -m eval.day_bench.near_misses RUN INTERIM WORK 0/2
    then with 1/2, then ``merge``:                       python -m eval.day_bench.near_misses RUN INTERIM WORK merge
writes WORK/near_misses.<part>.csv; merge writes INTERIM/dash/compack_near_misses.csv
"""
import csv
import os
import sys

import numpy as np

from eval.day_bench import protocol_compack as pc
from eval.day_bench import protocol_report as pr
from eval.day_bench.report_stats import CLASH, FAR, read

SLOW = ('tetraz', 'trizin', 'benzen', 'bnzqui', 'yapmei', 'zasguy', 'cyhexo', 'cukciu')
KEYS = ('long_ctl', 'packora', 'random_all')
PER, LOWEST = 2, 10


def near_misses(P, I, m, key, z, tol, of, low):
    """[(row of z, minimum, distance in tolerances)], number of the ten farther than ``FAR``"""
    lab, fn = z['label'].astype(str), z['fname'].astype(str)
    ov = {r['file']: float(r['ov_500'] or 0) for r in read(f'{I}/{m}/{key}_refined/refine_exp6_tuned.csv')}
    k = np.nonzero((lab == key) & (z['depth'] == 500))[0]
    k = k[[ov[fn[i]] >= CLASH for i in k]]
    D, out, far = z['D'][k] / tol, [], 0
    for q in low:
        members = np.nonzero(of == q)[0]
        x = D[:, members]
        a, b = np.unravel_index(x.argmin(), x.shape)
        far += x[a, b] > FAR
        if 1 < x[a, b] <= FAR:
            out.append((k[a], members[b], float(x[a, b])))
    return out, int(far)


def run(P, I, work, part, n):
    cifs = os.path.join(work, f'cif_{part}')
    os.makedirs(cifs, exist_ok=True)
    pc._init(20, cifs)
    rng, rows = np.random.default_rng(3 + part), []
    mols = [r['molecule'] for r in read(f'{I}/dash/molecules.csv') if r['status'] == 'in draft' and r['molecule'] not in SLOW]
    for m in mols[part::n]:
        z = dict(np.load(f'{I}/{m}/score_all.npz'))
        tol = float({q['level']: q for q in read(f'{I}/{m}/calibration/compack_calibration.csv')}['15/20']['tolerance'])
        of = pr.modes(z['D_ref'], tol)
        t = pr.mode_table(z, of, 8.0)
        win = np.nonzero(t['in_window'])[0]
        e = np.where(np.isfinite(t['corrected']), t['corrected'], t['fitdma'])[win]
        low = win[np.argsort(e, kind='stable')[:LOWEST]]
        for key in KEYS:
            c, far = near_misses(P, I, m, key, z, tol, of, low)
            for j in rng.permutation(len(c))[:PER]:
                i, r, d = c[j]
                a = pc._compare((f'{P}/{m}/{key}_refined/depth_500/{z["fname"][i]}',
                                 f'{P}/{m}/ref_all/depth_500/{z["ref_file"][r]}', 500, d * tol))
                rows.append(dict(molecule=m, sampler=key, near=len(c), far=far, distance=round(d, 2), matched=a['nmatched'], error=a['error']))
        print(m, len(rows), flush=True)
        write(os.path.join(work, f'near_misses.{part}.csv'), rows)


def write(path, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    P, I, work, part = sys.argv[1:5]
    if part != 'merge':
        return run(P, I, work, *(int(x) for x in part.split('/')))
    rows = [r for f in sorted(os.listdir(work)) if f.startswith('near_misses.') for r in read(os.path.join(work, f)) if r['matched'] != '']
    write(f'{I}/dash/compack_near_misses.csv', rows)
    for s in KEYS:
        q = [r for r in rows if r['sampler'] == s]
        print(f'{s}: {sum(int(r["matched"]) >= 15 for r in q)} of {len(q)} sampled near misses match')


if __name__ == '__main__':
    main()
