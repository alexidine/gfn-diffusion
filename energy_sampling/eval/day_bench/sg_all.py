"""Space group of every scored draw, before and after relaxation, for every sampler (the report's space-group figure).

spglib (``landscape_map.landed_group``: angle tolerance 5 degrees) on the saved structures RUN/<mol>/<key>_refined/
depth_{0, 500}, at one length tolerance (0.5 A) for both stages, so the two are comparable; 0 = spglib returned nothing.
The draws are those in the snapshot's score_all.npz at depth 500. One file per molecule, written when the molecule is
finished, so a rerun continues; ``merge`` counts them, and takes a raw draw's group from its file name (sample_sg<g>_)
where the sampler was asked for one: spglib cannot read some clashing random draws.

usage (CPU, one process, one thread; from energy_sampling/):
    python -m eval.day_bench.sg_all draws RUN INTERIM [--part 0/2]    writes INTERIM/sg_all/<mol>.csv
    python -m eval.day_bench.sg_all merge INTERIM                     writes INTERIM/dash/sg_all.csv
        (sampler, molecule, stage, group, draws, share: the group's % of that sampler's draws of the molecule)
"""
import csv
import os
import re
import sys
import time

import numpy as np

from eval.day_bench.landscape_map import landed_group
from eval.day_bench.protocol_report import SAMPLER_NAMES

SYMPREC = 0.5


def read(p):
    with open(p, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def write(p, rows):
    with open(p + '.part', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(p + '.part', p)


def in_draft(interim):
    return [r['molecule'] for r in read(f'{interim}/dash/molecules.csv') if r['status'] == 'in draft']


def draws(run, interim, part='0/1', skip=('oxtal',)):
    i, n = (int(x) for x in part.split('/'))
    os.makedirs(f'{interim}/sg_all', exist_ok=True)
    for m in in_draft(interim)[i::n]:
        out = f'{interim}/sg_all/{m}.csv'
        z = np.load(f'{interim}/{m}/score_all.npz')
        lab, dep, fn = z['label'].astype(str), z['depth'], z['fname'].astype(str)
        rows = read(out) if os.path.exists(out) else []
        have, t = {r['sampler'] for r in rows}, time.time()
        todo = [k for k in SAMPLER_NAMES if k in set(lab) and k not in have and k not in skip]
        if not todo:
            continue
        for k in todo:
            for f in fn[(lab == k) & (dep == 500)]:
                d = f'{run}/{m}/{k}_refined'
                rows.append(dict(sampler=k, file=f, raw=landed_group(f'{d}/depth_0/{f}', SYMPREC),
                                 relaxed=landed_group(f'{d}/depth_500/{f}', SYMPREC)))
        write(out, rows)
        print(f'{m}: {len(rows)} draws, {time.time() - t:.0f} s', flush=True)


def merge(interim):
    out = []
    for m in in_draft(interim):
        rows = read(f'{interim}/sg_all/{m}.csv')
        for k in dict.fromkeys(r['sampler'] for r in rows):
            for stage in ('raw', 'relaxed'):
                asked = [re.match(r'sample_sg(\d+)_', r['file']) if stage == 'raw' else None for r in rows if r['sampler'] == k]
                g = np.array([int(q.group(1)) if q else int(r[stage]) for q, r in zip(asked, (r for r in rows if r['sampler'] == k))])
                out += [dict(sampler=SAMPLER_NAMES[k], molecule=m, stage=stage, group=int(x), draws=int(c),
                             share=round(100 * c / len(g), 4)) for x, c in zip(*np.unique(g, return_counts=True))]
    write(f'{interim}/dash/sg_all.csv', out)
    print(f'{len(out)} rows, {len({r["molecule"] for r in out})} molecules')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'draws':
        draws(a[1], a[2], a[a.index('--part') + 1] if '--part' in a else '0/1', ('oxtal', 'mcf'))
    else:
        merge(a[1])
