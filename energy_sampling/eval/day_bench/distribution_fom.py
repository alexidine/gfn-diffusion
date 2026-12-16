"""Distribution-level figures of merit for the Day benchmark panel: how far a sampler's draws, as a whole, are from
Day's Boltzmann distribution over the four-group minima, in the benchmark's own RDF distance.

Target: Day's four-group minima (P-1, P2_1/c, P2_1 2_1 2_1, Pbca), each weighted exp(-E/kT) at 300 K with Day's energy
(the Delta-ML corrected one where it exists, FIT+DMA otherwise) -- no benchmark energy in the weights. Draws: every
rebuilt draw of the sampler, equal weight. Three stages:
- ``raw vs Day``: raw draws against the minima as Day gave them (``landscape_map``'s ``D_raw_day``; no exp-6 anywhere);
- ``raw vs exp-6 minima`` and ``relaxed vs exp-6 minima``: draws at depth 0 / the deepest depth against the minima
  relaxed under exp-6 (``score_all.npz``).
Per stage: W1 = the earth mover's distance between the two weighted point sets with the RDF distance as ground metric
(exact optimal transport, POT ``emd2``), in units of the molecule's identity tolerance -- it charges both draws far from
any minimum and probability mass the draws leave uncovered; precision = share of draws within one tolerance of some
minimum; recall = Boltzmann mass of minima with a draw within one tolerance.

usage:
    python -m eval.day_bench.distribution_fom PILOT MAP_DIR OUT_CSV [--mols ...]
"""
import argparse
import csv
import os

import numpy as np

GROUPS = (2, 14, 19, 61)
KT = 0.0083144626 * 300  # kJ/mol


def main():
    import ot
    ap = argparse.ArgumentParser()
    ap.add_argument('pilot'), ap.add_argument('map_dir'), ap.add_argument('out_csv')
    ap.add_argument('--mols', default='dihixl,dunven,fowbau,lijfug,mexcup,xdhurc')
    a = ap.parse_args()
    out = []
    for mol in a.mols.split(','):
        z = np.load(os.path.join(a.pilot, mol, 'score_all.npz'))
        M = np.load(os.path.join(a.map_dir, f'{mol}_map.npz'))
        cal = {r['level']: r for r in csv.DictReader(open(os.path.join(a.pilot, mol, 'calibration',
                                                                       'compack_calibration.csv')))}
        tol = float(cal['15/20']['tolerance'])
        keep = np.isin(z['ref_sg'], GROUPS)
        e = np.where(np.isfinite(z['ref_corrected_rel']), z['ref_corrected_rel'], z['ref_fitdma_rel'])[keep]
        w = np.exp(-(e - e.min()) / KT)
        w = w / w.sum()
        ref_files = z['ref_file'].astype(str)[keep]
        kind, lab_m, fn = M['kind'].astype(str), M['label'].astype(str), M['fname'].astype(str)
        day_col = {f: k for k, f in enumerate(fn[kind == 'day'])}
        cols_day = np.array([day_col[f] for f in ref_files])
        raw_rows = np.where(kind == 'raw')[0]
        label, depth = z['label'].astype(str), z['depth']
        deep = int(depth.max())
        for lab in sorted(set(label)):
            sel_raw_map = np.array([k for k, i in enumerate(raw_rows) if lab_m[i] == lab])
            stages = {'raw vs Day': M['D_raw_day'][sel_raw_map][:, cols_day],
                      'raw vs exp-6 minima': z['D'][(label == lab) & (depth == 0)][:, keep],
                      'relaxed vs exp-6 minima': z['D'][(label == lab) & (depth == deep)][:, keep]}
            for stage, C in stages.items():
                C = C.astype(np.float64)
                n = len(C)
                w1 = ot.emd2(np.full(n, 1.0 / n), w, C, numItermax=2_000_000) / tol
                near = C <= tol
                out.append(dict(molecule=mol, sampler=lab, stage=stage, draws=n, w1=round(float(w1), 3),
                                precision=round(100 * float(near.any(1).mean()), 1),
                                recall=round(100 * float(w[near.any(0)].sum()), 1)))
        print(f'{mol}: done', flush=True)
    with open(a.out_csv, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    print(f'wrote {a.out_csv}')


if __name__ == '__main__':
    main()
