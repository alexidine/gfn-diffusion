"""Experimental-structure recovery per sampler on one Day landscape (CPU, licensed CSD Python API).

1. The experimental form is the CSD entry ``--refcode`` (Day's table S3 names it). It is compared by COMPACK
   (``compack_endpoints.engine``: 30% / 30 degrees, ``--shell`` molecules) with each of Day's own minima (``ref_all``
   depth 0, Day's FIT+DMA geometry) in the experimental space group, then with every other minimum if none of those
   matches at least ``--match`` molecules (fowbau: space group 11 is absent from Day's set). The experimental minimum is
   the one matching the most molecules (then lowest RMSD); the run stops if none matches ``--match``.
2. The experimental mode is that minimum's mode: complete linkage on the reference minima's RDF distances (all space
   groups) cut at the COMPACK-calibrated tolerance (``--level``), as ``protocol_report.modes``.
3. Per sampler in ``score_all.npz``: a draw finds the experimental form when its endpoint (deepest depth) is valid
   (legit, rebuilt, smallest contact at least ``--clash`` of the Bondi sum) and within the tolerance of a member of the
   experimental mode, as ``protocol_report.found_matrices``; a raw hit (depth 0) needs legit, rebuilt and the raw
   contact check only. Reported: hits, raw hits, and draws per hit (all draws / hits: an invalid draw costs a draw).
   RDF hits are a screen only: complete linkage can merge other structures into the experimental mode.
4. COMPACK check: each sampler's endpoints within ``--margin`` x tolerance of the experimental mode (default: every
   valid endpoint; a 15/20 match at 30% / 30 degrees is looser than the RDF identity cut, and matches were seen out to
   3.7 x tolerance), nearest first, at most ``--cap``, are compared with the experimental crystal itself. Reported:
   endpoints compared, comparisons with no verdict, endpoints matching at least ``--match`` of the shell, best RMSD.
   ``exp_recovery_table`` turns the pairs file into the panel table (20/20 and 15/20 rules, intervals, leak flags).
5. Control (the exp-6 ceiling): Day's experimental minimum relaxed under exp-6, compared with the experimental crystal.

usage (from energy_sampling/, the CSD Python API venv):
    python -m eval.day_bench.exp_recovery PILOT MOL REFCODE OUT_DIR [--shell 20] [--match 15] [--margin inf]
        [--cap 100000] [--workers 3]

Writes OUT_DIR/exp_<mol>_minima.csv (the minima compared with the experimental form), OUT_DIR/exp_<mol>_pairs.csv (the
endpoint comparisons) and OUT_DIR/exp_<mol>.csv (one row per sampler).
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from eval.day_bench.protocol_report import modes

_ENGINE, _EXP = None, None


def _init(shell, exp_cif):
    global _ENGINE, _EXP
    from eval.day_bench.compack_endpoints import engine, read
    _ENGINE = engine()
    _ENGINE.settings.packing_shell_size = shell
    _EXP = read(exp_cif)


def _cif_of(path, cache):
    """A CIF for ``path``: itself, or an extended-XYZ structure written as a CIF into ``cache``."""
    if not path.endswith('.extxyz'):
        return path
    import hashlib
    from ase.io import read as ase_read, write
    cif = os.path.join(cache, hashlib.md5(path.encode()).hexdigest() + '.cif')
    if not os.path.exists(cif):
        atoms = ase_read(path)
        atoms.arrays.pop('bb_indices', None)
        write(cif, atoms, format='cif')
    return cif


def _compare(job):
    """(key, molecules matched or None, RMSD or None, error) for one structure against the experimental crystal."""
    key, cif = job
    from eval.day_bench import compack_endpoints as ce
    try:
        n, rmsd = ce.compare(_ENGINE, ce.read(cif), _EXP, key, 'exp')
        return key, n, rmsd, '' if n is not None else 'timeout or no result'
    except Exception as e:  # unreadable or unperceivable structure: no verdict, recorded
        return key, None, None, f'{type(e).__name__}: {e}'[:120]


def run(jobs, shell, exp_cif, workers):
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(shell, exp_cif)) as pool:
        return list(pool.map(_compare, jobs))


def write(path, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pilot')
    ap.add_argument('mol')
    ap.add_argument('refcode')
    ap.add_argument('out_dir')
    ap.add_argument('--level', default='15/20')
    ap.add_argument('--shell', type=int, default=20)
    ap.add_argument('--match', type=int, default=15)
    ap.add_argument('--margin', type=float, default=float('inf'))
    ap.add_argument('--cap', type=int, default=100000)
    ap.add_argument('--clash', type=float, default=0.75)
    ap.add_argument('--energy', default='exp6_tuned')
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    from ccdc.io import CrystalWriter, EntryReader

    md = os.path.join(a.pilot, a.mol)
    os.makedirs(a.out_dir, exist_ok=True)
    cache = os.path.join(a.out_dir, 'cif_cache')
    os.makedirs(cache, exist_ok=True)
    entry = EntryReader('CSD').entry(a.refcode)
    exp_sg = entry.crystal.spacegroup_number_and_setting[0]
    exp_cif = os.path.join(a.out_dir, f'exp_{a.refcode}.cif')
    with CrystalWriter(exp_cif) as w:
        w.write(entry.crystal)

    cal = {r['level']: r for r in csv.DictReader(open(os.path.join(md, 'calibration', 'compack_calibration.csv')))}
    tol = float(cal[a.level]['tolerance'])
    z = dict(np.load(os.path.join(md, 'score_all.npz')))
    for k in ('label', 'folder', 'fname', 'path', 'ref_path', 'ref_file'):
        z[k] = z[k].astype(str)
    lab_of = modes(z['D_ref'], tol)

    # 1. which of Day's minima is the experimental form
    day_cif = lambda f: os.path.join(md, 'ref_all', 'cifs', f.replace('.extxyz', '.cif'))
    in_sg = [i for i in range(len(z['ref_file'])) if z['ref_sg'][i] == exp_sg]
    res = run([(i, day_cif(z['ref_file'][i])) for i in in_sg], a.shell, exp_cif, a.workers) if in_sg else []
    fallback = not any(n is not None and n >= a.match for _, n, _, _ in res)
    if fallback:
        rest = [i for i in range(len(z['ref_file'])) if i not in set(in_sg)]
        print(f'{a.mol}: no Day minimum in space group {exp_sg} matches {a.match}/{a.shell}; comparing the other '
              f'{len(rest)} minima', flush=True)
        res += run([(i, day_cif(z['ref_file'][i])) for i in rest], a.shell, exp_cif, a.workers)
    mrows = [dict(minimum=z['ref_file'][i], day_sg=int(z['ref_sg'][i]), mode=int(lab_of[i]),
                  fitdma_rel=f'{z["ref_fitdma_rel"][i]:.2f}', corrected_rel=f'{z["ref_corrected_rel"][i]:.2f}',
                  nmatched='' if n is None else n, rmsd='' if r is None else f'{r:.3f}', error=err)
             for i, n, r, err in res]
    write(os.path.join(a.out_dir, f'exp_{a.mol}_minima.csv'), mrows)
    ok = [(n, -r, i) for i, n, r, _ in res if n is not None]
    if not ok:
        raise SystemExit(f'{a.mol}: no Day minimum could be compared with {a.refcode}')
    n_best, neg_rmsd, i_exp = max(ok)
    if n_best < a.match:
        raise SystemExit(f'{a.mol}: the best Day minimum matches {a.refcode} at {n_best}/{a.shell} only, below --match')
    mode = lab_of[i_exp]
    members = np.nonzero(lab_of == mode)[0]
    e_exp6 = z['ref_e'][members].min() - z['ref_e'].min()
    print(f'{a.mol}: {a.refcode} (space group {exp_sg}) = Day minimum {z["ref_file"][i_exp]} ({n_best}/{a.shell} '
          f'molecules, RMSD {-neg_rmsd:.3f}); mode {mode} with {len(members)} minima, '
          f'{e_exp6:.2f} kJ/mol above the lowest minimum under exp-6; tolerance {tol:.4f}', flush=True)

    # control: the experimental minimum after exp-6 relaxation against the experimental crystal; the best match a
    # sampler can reach through an exp-6 relaxation
    (_, n_ceil, r_ceil, _), = run([(0, _cif_of(z['ref_path'][i_exp], cache))], a.shell, exp_cif, 1)
    print(f'{a.mol}: exp-6 ceiling = Day experimental minimum after exp-6 relaxation against the experimental crystal: '
          f'{n_ceil}/{a.shell} molecules, RMSD {r_ceil}', flush=True)

    # 3. per sampler: hits on the experimental mode
    deep = int(z['depth'].max())
    out, jobs, dist = [], [], {}
    for lab in sorted(set(z['label'])):
        folder = f'{lab}_refined'
        rows = list(csv.DictReader(open(os.path.join(md, folder, f'refine_{a.energy}.csv'))))
        valid = {r['file']: r for r in rows if r['legit'] == 'True' and r['rebuilt'] == 'True'
                 and float(r[f'ov_{deep}']) >= a.clash}
        sel = (z['label'] == lab) & (z['depth'] == deep)
        idx = {f: i for f, i in zip(z['fname'][sel], np.nonzero(sel)[0]) if f in valid}
        raw_sel = (z['label'] == lab) & (z['depth'] == 0)
        raw_ok = {r['file'] for r in rows if r['legit'] == 'True' and r['rebuilt'] == 'True'
                  and float(r['ov_0']) >= a.clash}
        raw_idx = {f: i for f, i in zip(z['fname'][raw_sel], np.nonzero(raw_sel)[0]) if f in raw_ok}
        d_exp = {f: float(z['D'][i, members].min()) for f, i in idx.items()}
        hits = [f for f, d in d_exp.items() if d <= tol]
        raw_hits = sum(float(z['D'][i, members].min()) <= tol for i in raw_idx.values())
        near = sorted((f for f, d in d_exp.items() if d <= a.margin * tol), key=d_exp.get)[:a.cap]
        dist.update({(lab, f): (d_exp[f] / tol, d_exp[f] <= tol) for f in near})
        jobs += [((lab, f), _cif_of(z['path'][idx[f]], cache)) for f in near]
        out.append({'molecule': a.mol, 'refcode': a.refcode, 'experimental space group': exp_sg,
                    'matched Day minimum': z['ref_file'][i_exp], 'matched Day minimum space group':
                    int(z['ref_sg'][i_exp]), 'matched outside the experimental space group': fallback,
                    'sampler': lab, 'draws': len(rows), 'valid endpoints': len(idx),
                    'endpoints finding the experimental mode': len(hits), 'raw draws finding it': raw_hits,
                    'draws per RDF hit (all draws / hits)': f'{len(rows) / len(hits):.0f}' if hits else '',
                    'nearest endpoint distance (tolerance units)': f'{min(d_exp.values()) / tol:.2f}' if d_exp else '',
                    'experimental mode energy above lowest under exp-6 (kJ/mol)': f'{e_exp6:.2f}',
                    'exp-6 ceiling: Day experimental minimum relaxed, molecules matched': '' if n_ceil is None else n_ceil,
                    'exp-6 ceiling RMSD (A)': '' if r_ceil is None else f'{r_ceil:.3f}'})

    # 4. COMPACK check of the hits and near misses against the experimental crystal
    pres = run(jobs, a.shell, exp_cif, a.workers) if jobs else []
    prow = []
    for (lab, f), n, r, err in pres:
        prow.append(dict(sampler=lab, endpoint=f, distance_to_mode_tol_units=f'{dist[(lab, f)][0]:.2f}',
                         rdf_hit=dist[(lab, f)][1], nmatched='' if n is None else n,
                         rmsd='' if r is None else f'{r:.3f}', error=err))
    by = {}
    for p in prow:
        by.setdefault(p['sampler'], []).append(p)
    for o in out:
        ps = by.get(o['sampler'], [])
        m = [p for p in ps if p['nmatched'] != '' and int(p['nmatched']) >= a.match]
        inside = [p for p in ps if p['rdf_hit']]
        o['COMPACK compared'] = len(ps)
        o['COMPACK no verdict'] = sum(p['nmatched'] == '' for p in ps)
        o['RDF hits COMPACK-confirmed'] = sum(p in m for p in inside)
        o['near misses (beyond 1 tol) COMPACK-matched'] = sum(p not in inside for p in m)
        o[f'experimental form found (COMPACK >= {a.match}/{a.shell})'] = len(m)
        o['draws per COMPACK match (all draws / matches)'] = f'{o["draws"] / len(m):.0f}' if m else ''
        o['farthest COMPACK match (tolerance units)'] = max((float(p['distance_to_mode_tol_units']) for p in m),
                                                            default='')
        o['COMPACK best RMSD (A)'] = min((float(p['rmsd']) for p in m), default='')
    if prow:
        write(os.path.join(a.out_dir, f'exp_{a.mol}_pairs.csv'), prow)
    write(os.path.join(a.out_dir, f'exp_{a.mol}.csv'), out)
    for o in out:
        print('  ' + '; '.join(f'{k} {v}' for k, v in o.items() if k not in ('molecule', 'refcode')), flush=True)


if __name__ == '__main__':
    main()
