"""What relaxation does to MXtalGFlow's space groups: how far draws move, and how modes outside the four groups it draws
in are reached (owner questions, 2026-12-20, on the space-group figure and table).

Per relaxed draw: the group it was drawn in, spglib's group of the relaxed structure at 0.1, 0.5 (the report's setting)
and 1.0 A, and how the rotation set of the raw draw (0.1 A) compares with the relaxed one (0.5 A): loss (subgroup), gain,
same, or unrelated. Per hit (a legit, clash-free relaxed draw within the tolerance of a mode outside the four groups):
- genuine: the draw's relaxed group lies outside the four and is one a member of the mode has, in Day's landscape or once
  relaxed in our FF;
- label only: the draw's group is one of the four, and a member of the mode has it once relaxed in our FF (only Day's label
  puts the mode outside);
- near match: neither; within the tolerance only.
Per draw of a fixed random subsample: the benchmark RDF distance between the raw draw and its own relaxed structure.

Reads RUN/<mol>/<sampler>_refined and ref_all, and INTERIM/<mol>/{score_all.npz, calibration/}; writes only
INTERIM/dash/sg_draws.csv, sg_hits.csv and sg_moves.csv. Distances in identity tolerances of the molecule.

usage (CPU, one process, about 10 s per molecule; from energy_sampling/):
    python -m eval.day_bench.sg_moves RUN INTERIM [--sampler long_ctl] [--n 60]
"""
import argparse
import csv
import os
import re

import numpy as np
import spglib
from ase.io import read

from eval.day_bench import protocol_report as pr

GROUPS = (2, 14, 19, 61)
PRECS = (0.1, 0.5, 1.0)


def symmetry(atoms, symprec):
    """(space-group number, set of rotations); (0, None) when spglib finds none"""
    try:
        ds = spglib.get_symmetry_dataset((atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers), symprec=symprec,
                                         angle_tolerance=5.0)
    except Exception:
        ds = None
    return (0, None) if ds is None else (int(ds.number), {tuple(r.ravel()) for r in ds.rotations})


def relation(raw, relaxed):
    if raw is None or relaxed is None:
        return 'undetected'
    return 'same' if raw == relaxed else 'loss' if relaxed < raw else 'gain' if relaxed > raw else 'unrelated'


def category(group, day_groups, relaxed_groups):
    if group not in day_groups | relaxed_groups:
        return 'near match'
    return 'label only' if group in GROUPS else 'genuine'


def molecule(run, interim, m, lab, n, draws, hits, moves):
    import torch
    from eval.day_bench.day_landscape import csd_reader, load_reference
    from eval.day_bench.protocol_score import rebuild
    from eval.day_bench.rdf_embed import rdfs
    from mxtaltools.analysis.crystal_rdf import compute_rdf_distance
    d = f'{run}/{m}'
    z = dict(np.load(f'{interim}/{m}/score_all.npz'))
    for k in ('label', 'fname', 'ref_file'):
        z[k] = z[k].astype(str)
    tol = float({r['level']: r for r in csv.DictReader(open(f'{interim}/{m}/calibration/compack_calibration.csv'))}
                ['15/20']['tolerance'])
    of = pr.modes(z['D_ref'], tol)
    outside = np.where(pr.mode_table(z, of, 8.0)['in_window'] & ~pr.modes_inside(z, of, GROUPS))[0]
    rows = list(csv.DictReader(open(f'{d}/{lab}_refined/refine_exp6_tuned.csv')))
    found, _ = pr.found_matrices(z, rows, [f'{lab}_refined'] * len(rows), lab, tol, of, 0.75, [0, 500])
    row_of = {(f, int(k)): i for i, (f, k, s) in enumerate(zip(z['fname'], z['depth'], z['label'])) if s == lab}
    ref_group = np.array([symmetry(read(f'{d}/ref_all/depth_500/{f}'), 0.5)[0] for f in z['ref_file']])
    group = {}
    for r in rows:
        p = [f'{d}/{lab}_refined/depth_{k}/{r["file"]}' for k in (0, 500)]
        if r['rebuilt'] != 'True' or not os.path.exists(p[1]):
            continue
        end = read(p[1])
        sym = {s: symmetry(end, s) for s in PRECS}
        g0 = int(re.match(r'sample_sg(\d+)_', r['file']).group(1))
        group[r['file']] = sym[0.5][0]
        draws.append(dict(molecule=m, file=r['file'], drawn=g0, **{f'relaxed_{s}': sym[s][0] for s in PRECS},
                          relation=relation(symmetry(read(p[0]), 0.1)[1], sym[0.5][1])))
    for mo in outside:
        mem = np.where(of == mo)[0]
        for j in np.where(found[500][:, mo])[0]:
            f = rows[j]['file']
            i0, i5 = row_of.get((f, 0)), row_of[(f, 500)]
            hits.append(dict(molecule=m, mode=int(mo), file=f, group=group.get(f, 0),
                             kind=category(group.get(f, 0), set(z['ref_sg'][mem].tolist()), set(ref_group[mem].tolist())),
                             distance=z['D'][i5][mem].min() / tol,
                             raw_distance=z['D'][i0][mem].min() / tol if i0 is not None else np.nan,
                             raw_hit=bool(found[0][j, mo])))
    ref = load_reference(m.upper(), open(f'{d}/ref_all/conformer.txt').read().strip(), csd_reader('day:'))
    mine = [r for r in draws if r['molecule'] == m]
    take = np.random.default_rng(0).choice(len(mine), min(n, len(mine)), replace=False)
    cr, keep = [], []
    for r in (mine[i] for i in take):
        two = [rebuild(f'{d}/{lab}_refined/depth_{k}/{r["file"]}', ref, r['file'])[0] for k in (0, 500)]
        if all(c is not None for c in two):
            cr += two
            keep.append(r)
    rdf, bins = rdfs(cr, device='cpu', chunk=4)
    with torch.no_grad():
        dist = compute_rdf_distance(rdf[0::2], rdf[1::2], bins).numpy() / tol
    moves += [dict(molecule=m, file=r['file'], changed=r['drawn'] != r['relaxed_0.5'], relation=r['relation'], distance=x)
              for r, x in zip(keep, dist)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('interim')
    ap.add_argument('--sampler', default='long_ctl')
    ap.add_argument('--n', type=int, default=60, help='draws per molecule whose raw-to-relaxed distance is computed')
    a = ap.parse_args()
    import torch
    torch.set_num_threads(2)
    mols = [r['molecule'] for r in csv.DictReader(open(f'{a.interim}/dash/molecules.csv')) if r['status'] == 'in draft']
    draws, hits, moves = [], [], []
    for m in mols:
        molecule(a.run, a.interim, m, a.sampler, a.n, draws, hits, moves)
        print(f'{m}: {sum(h["molecule"] == m for h in hits)} hits on outside modes', flush=True)
    for name, rows in (('sg_draws', draws), ('sg_hits', hits), ('sg_moves', moves)):
        with open(f'{a.interim}/dash/{name}.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f'wrote {name}.csv: {len(rows)} rows', flush=True)


if __name__ == '__main__':
    main()
