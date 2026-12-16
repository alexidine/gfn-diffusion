"""Cheap checks that the benchmark energy is not grossly wrong on a molecule (owner, 2026-12-15: moderate errors are the
force field's fit and acceptable; what matters is large fake basins, or big real basins excluded). Both read what a
``run_bench`` folder already holds; nothing is relaxed again.

  real basins   Day's lowest ``--top`` structures (corrected ranking where present, else FIT+DMA) should each keep their
                packing through the benchmark relaxation and stay within ``--window`` kJ/mol of the lowest relaxed
                reference structure. Packing kept = RDF distance within ``--tol`` between Day's structure and its
                relaxation with the relaxed molecules put back on Day's cell (``on_cell``), so a uniform contraction of
                the cell does not count as a change of packing.
  fake basins   endpoints of a sampler's relaxation (random search by default: an unbiased exp-6 search) more than
                ``--margin`` kJ/mol below the lowest relaxed reference structure and farther than ``--tol`` from every
                reference minimum: deep minima the force field has that Day's landscape does not lead to.

Writes OUT_DIR/exp6_sanity.csv (one row per molecule) and OUT_DIR/exp6_fake_candidates.csv (the flagged endpoints, the
input of a MACE-CSP spot check).

usage (licensed CSD Python API):
    python -m eval.day_bench.exp6_sanity OUT_DIR MOL_DIR [MOL_DIR ...] [--energy exp6_tuned] [--tol 0.09] [--top 5]
        [--window 8] [--margin 3] [--sampler random]
"""
import argparse
import csv
import glob
import os
import re
import tempfile
import warnings

import numpy as np

#: a molecule is flagged when more than this many of Day's lowest structures are lost, or any fake basin is found: one
#: low structure relaxing into a neighbouring packing is the moderate error the owner accepts (mexcup, 2026-12-15: one
#: of 5, Day +3.5 kJ/mol, ends +6.5 kJ/mol in another packing)
MAX_LOST = 1


def deepest(folder):
    return max(int(re.search(r'depth_(\d+)', p).group(1)) for p in glob.glob(os.path.join(folder, 'depth_*')))


def on_cell(relaxed, cell):
    """``relaxed`` (molecule label per atom, ``bb_indices``) with each molecule moved rigidly so that its fractional
    centroid in the relaxed cell is its fractional centroid in ``cell``, which replaces the relaxed cell."""
    out = relaxed.copy()
    lab = relaxed.arrays['bb_indices']
    old, new = np.asarray(relaxed.cell), np.asarray(cell)
    for k in np.unique(lab):
        idx = np.nonzero(lab == k)[0]
        c = relaxed.positions[idx].mean(0)
        out.positions[idx] = relaxed.positions[idx] - c + np.linalg.solve(old.T, c) @ new
    out.set_cell(new, scale_atoms=False)
    return out


def day_rank(row):
    """Day's energy of a reference.csv row, kJ/mol above the landscape's lowest: corrected where present."""
    return float(row['corrected_rel']) if row.get('corrected_rel') not in (None, '') else float(row['fitdma_rel'])


def fake_candidates(e, dmin, e_ref_min, tol, margin):
    """Indices of endpoints more than ``margin`` below ``e_ref_min`` and farther than ``tol`` from every reference
    minimum (``dmin``: each endpoint's distance to its nearest)."""
    e, dmin = np.asarray(e, dtype=float), np.asarray(dmin, dtype=float)
    return np.nonzero((e < e_ref_min - margin) & (dmin > tol))[0]


def check(mol_dir, energy, tol, top, window, margin, sampler, reader, ref_name='ref', score_name='score.npz'):
    from ase.io import read, write
    from eval.day_bench.day_landscape import load_reference
    from eval.day_bench.protocol_placement import pair_distances
    ref_dir = os.path.join(mol_dir, ref_name)
    refcode = os.path.basename(os.path.normpath(mol_dir)).upper()
    ref = load_reference(refcode, open(os.path.join(ref_dir, 'conformer.txt')).read().strip(), reader)
    k = deepest(ref_dir)
    day = {r['file']: r for r in csv.DictReader(open(os.path.join(ref_dir, 'reference.csv')))}
    relaxed = {r['file']: float(r[f'e_{k}']) for r in csv.DictReader(open(os.path.join(ref_dir, f'refine_{energy}.csv')))
               if r['rebuilt'] == 'True'}
    e_ref_min = min(relaxed.values())
    # real basins: Day's lowest, packing and energy after relaxation
    lowest = sorted((f for f in relaxed if f in day), key=lambda f: day_rank(day[f]))[:top]
    tmp = tempfile.mkdtemp()
    starts, moved = [], []
    for f in lowest:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            a, b = read(os.path.join(ref_dir, 'depth_0', f)), read(os.path.join(ref_dir, f'depth_{k}', f))
        p = os.path.join(tmp, f)
        write(p, on_cell(b, a.cell), format='extxyz')
        starts.append(os.path.join(ref_dir, 'depth_0', f))
        moved.append(p)
    d_pack = pair_distances(starts, moved, ref, 'cpu')
    e_rel = np.array([relaxed[f] - e_ref_min for f in lowest])
    kept = (d_pack <= tol) & (e_rel <= window)
    # fake basins: the sampler's endpoints against the reference minima
    z = np.load(os.path.join(mol_dir, score_name))
    sel = (z['label'] == sampler) & (z['depth'] == z['depth'][z['label'] == sampler].max())
    files, dmin = z['fname'][sel], z['D'][sel].min(1)
    sdir = os.path.join(mol_dir, f'{sampler}_refined')
    ks = deepest(sdir)
    e_s = {r['file']: float(r[f'e_{ks}']) for r in csv.DictReader(open(os.path.join(sdir, f'refine_{energy}.csv')))
           if r['rebuilt'] == 'True'}
    e = np.array([e_s[f] for f in files])
    idx = fake_candidates(e, dmin, e_ref_min, tol, margin)
    fakes = [dict(molecule=refcode.lower(), file=str(files[i]), path=os.path.join(sdir, f'depth_{ks}', str(files[i])),
                  below_lowest_reference=float(e_ref_min - e[i]), nearest_reference_distance=float(dmin[i]))
             for i in idx[np.argsort(e[idx])]]
    summary = dict(molecule=refcode.lower(), real_checked=len(lowest), real_kept=int(kept.sum()),
                   real_lost='; '.join(f'{f} (Day +{day_rank(day[f]):.1f} kJ/mol; packing distance {dp:.3f}; '
                                       f'relaxed +{de:.1f} kJ/mol)'
                                       for f, ok, dp, de in zip(lowest, kept, d_pack, e_rel) if not ok),
                   sampler_endpoints=len(files), fake_candidates=len(fakes),
                   lowest_endpoint_below_reference=float(e_ref_min - e.min()),
                   verdict='flag' if (len(lowest) - kept.sum() > MAX_LOST or fakes) else 'pass')
    return summary, fakes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir')
    ap.add_argument('mol_dirs', nargs='+')
    ap.add_argument('--energy', default='exp6_tuned')
    ap.add_argument('--tol', type=float, default=0.09)
    ap.add_argument('--top', type=int, default=5)
    ap.add_argument('--window', type=float, default=8.0)
    ap.add_argument('--margin', type=float, default=3.0)
    ap.add_argument('--sampler', default='random')
    ap.add_argument('--ref_name', default='ref', help='reference folder inside each molecule folder')
    ap.add_argument('--score_name', default='score.npz', help='protocol_score file inside each molecule folder')
    a = ap.parse_args()
    from ccdc import io as ccdc_io
    reader = ccdc_io.EntryReader('CSD')
    os.makedirs(a.out_dir, exist_ok=True)
    rows, fakes = [], []
    for d in a.mol_dirs:
        s, f = check(d, a.energy, a.tol, a.top, a.window, a.margin, a.sampler, reader, a.ref_name, a.score_name)
        rows.append(s)
        fakes += f
        print(s, flush=True)
    for name, data in (('exp6_sanity.csv', rows), ('exp6_fake_candidates.csv', fakes)):
        with open(os.path.join(a.out_dir, name), 'w', newline='') as fh:
            if data:
                w = csv.DictWriter(fh, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    print(f'{sum(r["verdict"] == "pass" for r in rows)} of {len(rows)} molecules pass; {len(fakes)} fake-basin '
          f'candidates -> {a.out_dir}', flush=True)


if __name__ == '__main__':
    main()
