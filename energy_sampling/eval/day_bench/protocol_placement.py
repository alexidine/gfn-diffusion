"""Does it matter where Day's conformer replaces a generator's own molecule (docs/design/day_benchmark_scope.md, D2)?
The same raw samples through two placements, compared endpoint by endpoint:

  early  ``protocol_refine`` on the raw samples: substitute, then the rigid optimisation (EARLY_DIR);
  late   ``protocol_late`` (relaxed as generated under an MLIP), then ``protocol_refine``: substitute into the relaxed
         packing, then a rigid polish (LATE_DIR).

Per sample, at each path's deepest depth: the nearest reference minimum and its RDF distance, the reference mode it falls
in (complete linkage at --tolerance, as ``protocol_report.modes``; none when farther than the tolerance from every
minimum), the RDF distance between the two endpoints themselves, the benchmark energy of each, and the energy calls each
path spent. The placement is immaterial for a molecule when the endpoints agree within the tolerance.

SCORE_NPZ is ``protocol_score`` run with the sources ``early=EARLY_DIR`` and ``late=LATE_DIR``.

usage (licensed CSD Python API; GPU):
    python -m eval.day_bench.protocol_placement OUT_CSV REFCODE REF_DIR SCORE_NPZ EARLY_DIR LATE_DIR --tolerance T
        [--late_relax LATE_RELAX_CSV] [--energy exp6] [--device cuda]
"""
import argparse
import csv
import glob
import os
import re
import warnings

import numpy as np
import torch
from ase.io import read

from eval.day_bench.protocol_report import modes


def deepest(folder):
    return max(int(re.search(r'depth_(\d+)', p).group(1)) for p in glob.glob(os.path.join(folder, 'depth_*')))


def nearest_modes(D, lab_of, tol):
    """(nearest minimum, its distance, its mode or -1 beyond ``tol``) per row of D [samples, minima]."""
    i = D.argmin(1)
    d = D[np.arange(len(D)), i]
    return i, d, np.where(d <= tol, lab_of[i], -1)


def agreement(mode_a, mode_b, pair_d, tol):
    """Shares over paired samples: same mode, both in no mode, exactly one in a mode, two different modes, and the
    endpoints themselves within ``tol`` of each other."""
    a, b = np.asarray(mode_a), np.asarray(mode_b)
    n = len(a)
    return dict(n=n, same_mode=float(((a == b) & (a >= 0)).mean()), both_none=float(((a < 0) & (b < 0)).mean()),
                one_only=float(((a < 0) ^ (b < 0)).mean()), different=float(((a != b) & (a >= 0) & (b >= 0)).mean()),
                endpoints_within_tol=float((np.asarray(pair_d) <= tol).mean()))


def pair_distances(paths_a, paths_b, ref, device):
    """RDF distance between each pair of endpoint cells (protocol_score's rebuild, RDF and distance)."""
    from eval.day_bench.p1_relax import p1_crystal
    from eval.day_bench.rdf_embed import rdfs
    from mxtaltools.analysis.crystal_rdf import compute_rdf_distance
    crystals = []
    for p in list(paths_a) + list(paths_b):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            c, why = p1_crystal(read(p), ref, identifier=os.path.basename(p))
        assert c is not None, f'{p}: {why}'
        crystals.append(c)
    rdf, bins = rdfs(crystals, device=device, chunk=32 if str(device).startswith('cuda') else 4)
    n = len(paths_a)
    with torch.no_grad():
        d = compute_rdf_distance(rdf[:n].to(device), rdf[n:].to(device), bins.to(device))
    return d.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_csv')
    ap.add_argument('refcode')
    ap.add_argument('ref_dir')
    ap.add_argument('score_npz')
    ap.add_argument('early_dir')
    ap.add_argument('late_dir')
    ap.add_argument('--tolerance', type=float, required=True)
    ap.add_argument('--late_relax', default=None, help="protocol_late's late_relax.csv: the MLIP steps per sample")
    ap.add_argument('--energy', default='exp6')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--names', default='early,late', help="the two sources' labels in SCORE_NPZ, in the order of the dirs")
    a = ap.parse_args()
    na, nb = a.names.split(',')
    from ccdc import io as ccdc_io
    from eval.day_bench.day_landscape import load_reference
    if str(a.device).startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(0.3)
    ref = load_reference(a.refcode, open(os.path.join(a.ref_dir, 'conformer.txt')).read().strip(),
                         ccdc_io.EntryReader('CSD'))
    z = np.load(a.score_npz)
    lab_of = modes(z['D_ref'], a.tolerance)
    side = {}
    for name, folder in ((na, a.early_dir), (nb, a.late_dir)):
        k = deepest(folder)
        sel = (z['label'] == name) & (z['depth'] == k)
        i, d, m = nearest_modes(z['D'][sel], lab_of, a.tolerance)
        refine = {r['file']: r for r in csv.DictReader(open(os.path.join(folder, f'refine_{a.energy}.csv')))}
        side[name] = {f: dict(nearest=int(ii), dist=float(dd), mode=int(mm), e=float(refine[f][f'e_{k}']),
                              steps=int(refine[f]['steps']), path=os.path.join(folder, f'depth_{k}', f))
                      for f, ii, dd, mm in zip(z['fname'][sel], i, d, m)}
    mlip = {}
    if a.late_relax:
        mlip = {r['file']: int(r['steps']) for r in csv.DictReader(open(a.late_relax)) if r.get('steps')}
    files = sorted(set(side[na]) & set(side[nb]))
    pair = pair_distances([side[na][f]['path'] for f in files], [side[nb][f]['path'] for f in files], ref,
                          a.device)
    rows = []
    for f, pd_ in zip(files, pair):
        e, l = side[na][f], side[nb][f]
        rows.append({'file': f, f'mode_{na}': e['mode'], f'dist_{na}': e['dist'], f'mode_{nb}': l['mode'],
                     f'dist_{nb}': l['dist'], 'pair_distance': float(pd_), f'e_{na}': e['e'], f'e_{nb}': l['e'],
                     f'calls_{na}': e['steps'], f'calls_{nb}_mlip': mlip.get(f, ''), f'calls_{nb}_polish': l['steps']})
    with open(a.out_csv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = agreement([r[f'mode_{na}'] for r in rows], [r[f'mode_{nb}'] for r in rows], pair, a.tolerance)
    de = np.array([r[f'e_{nb}'] - r[f'e_{na}'] for r in rows])
    print(f'{a.refcode}: {s["n"]} samples through both placements, tolerance {a.tolerance:g} (RDF distance); '
          f'{len(set(lab_of))} reference modes.')
    print(f'  endpoints within the tolerance of each other: {s["endpoints_within_tol"]:.2f} (median pair distance '
          f'{np.median(pair):.3f})')
    print(f'  same reference mode {s["same_mode"]:.2f}; neither in a mode {s["both_none"]:.2f}; only one in a mode '
          f'{s["one_only"]:.2f}; different modes {s["different"]:.2f}')
    print(f'  benchmark energy, {nb} minus {na}: median {np.median(de):+.2f} kJ/mol (10-90% {np.percentile(de, 10):+.2f}'
          f' to {np.percentile(de, 90):+.2f})')
    if mlip:
        print(f'  calls: {na} median {np.median([r[f"calls_{na}"] for r in rows]):.0f} rigid; {nb} median '
              f'{np.median([r[f"calls_{nb}_mlip"] for r in rows if r[f"calls_{nb}_mlip"] != ""]):.0f} MLIP + '
              f'{np.median([r[f"calls_{nb}_polish"] for r in rows]):.0f} rigid')
    print(f'wrote {a.out_csv}', flush=True)


if __name__ == '__main__':
    main()
