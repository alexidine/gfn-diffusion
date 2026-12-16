"""Distribution-level figures of merit for the Day benchmark panel: how far a sampler's draws, as a whole, are from
Day's Boltzmann distribution over the minima of ``--groups``, in the benchmark's own RDF distance.

Target: Day's minima in ``--groups`` (default ``all``, the benchmark's headline view, owner 2026-12-16; ``2,14,19,61``
= the four groups our models express, the development view), each weighted exp(-E/kT) at 300 K with Day's energy
(the Delta-ML corrected one where it exists, FIT+DMA otherwise) -- no benchmark energy in the weights. Draws: every
rebuilt draw of the sampler, equal weight. Three stages:
- ``raw vs Day``: raw draws against the minima as Day gave them (``landscape_map``'s ``D_raw_day``; no exp-6 anywhere);
- ``raw vs exp-6 minima`` and ``relaxed vs exp-6 minima``: draws at depth 0 / the deepest depth against the minima
  relaxed under exp-6 (``score_all.npz``).
Per stage: W1 = the earth mover's distance between the two weighted point sets with the RDF distance as ground metric
(exact optimal transport, POT ``emd2``), in units of the molecule's identity tolerance -- it charges both draws far from
any minimum and probability mass the draws leave uncovered; precision = share of draws within one tolerance of some
minimum; recall = Boltzmann mass of minima with a draw within one tolerance.

``--coverage OUT2_CSV`` also writes per sampler and molecule the coverage measures, over the window modes of ``--groups``
(equal weight per mode), that separate "does it miss modes" from per-draw quality:
- observed reach after relaxation (window modes with at least one relaxed draw within the tolerance);
- asymptotic reach: Chao2, the bias-corrected incidence-based richness estimate (each draw a sample, each found mode an
  incidence; Q1 / Q2 = modes found by exactly one / two draws, m draws),
  S_inf = S_obs + (m - 1) / m * Q1 (Q1 - 1) / (2 (Q2 + 1)), capped at the window -- an estimate of how many window
  modes the same sampler-plus-relaxation would find with unlimited draws; 1 - S_inf / window = modes it systematically
  misses (an estimate, a lower bound on misses when rare modes go entirely unseen), with Chao's 95% interval (variance
  from Q1, Q2; log-normal on the unseen part) -- wide when few modes are hit exactly twice;
- Good-Turing sample coverage 1 - Q1 / (hits): the share of future hits that land on a mode already seen;
- distance from each window mode to its nearest draw (min over the mode's members), in tolerance units: median, 90th
  percentile and worst (largest), for raw draws against Day's minima as given and for relaxed draws against the
  exp-6-relaxed minima.

usage:
    python -m eval.day_bench.distribution_fom PILOT MAP_DIR OUT_CSV [--mols ...] [--coverage OUT2_CSV]
        [--groups all|2,14,19,61]
"""
import argparse
import csv
import os

import numpy as np

KT = 0.0083144626 * 300  # kJ/mol


def main():
    import ot
    ap = argparse.ArgumentParser()
    ap.add_argument('pilot'), ap.add_argument('map_dir'), ap.add_argument('out_csv')
    ap.add_argument('--mols', default='dihixl,dunven,fowbau,lijfug,mexcup,xdhurc')
    ap.add_argument('--coverage', default=None)
    ap.add_argument('--groups', default='all', help="'all' or a comma list of space-group numbers")
    a = ap.parse_args()
    groups = None if a.groups == 'all' else [int(g) for g in a.groups.split(',')]
    from eval.day_bench import protocol_report as pr
    out, cov_rows = [], []
    for mol in a.mols.split(','):
        z = np.load(os.path.join(a.pilot, mol, 'score_all.npz'))
        M = np.load(os.path.join(a.map_dir, f'{mol}_map.npz'))
        cal = {r['level']: r for r in csv.DictReader(open(os.path.join(a.pilot, mol, 'calibration',
                                                                       'compack_calibration.csv')))}
        tol = float(cal['15/20']['tolerance'])
        keep = np.ones(len(z['ref_sg']), dtype=bool) if groups is None else np.isin(z['ref_sg'], groups)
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
        if a.coverage:
            zd = {k: v for k, v in z.items()}
            for k in ('label', 'folder', 'fname'):
                zd[k] = zd[k].astype(str)
            z4 = zd if groups is None else pr.restrict(zd, groups)
            lab_of = pr.modes(z4['D_ref'], tol)
            win = pr.mode_table(z4, lab_of, 8.0)['in_window']
            wmodes = np.where(win)[0]
            W = len(wmodes)
            for lab in sorted(set(label)):
                d = os.path.join(a.pilot, mol, f'{lab}_refined')
                rows = list(csv.DictReader(open(os.path.join(d, 'refine_exp6_tuned.csv'))))
                F, _ = pr.found_matrices(z4, rows, [os.path.basename(d)] * len(rows), lab, tol, lab_of, 0.75, [deep])
                Fw = F[deep][:, wmodes]
                m = len(rows)
                cnt = Fw.sum(0)
                s_obs, q1, q2 = int((cnt > 0).sum()), int((cnt == 1).sum()), int((cnt == 2).sum())
                s_inf = min(W, s_obs + (m - 1) / m * q1 * (q1 - 1) / (2 * (q2 + 1)))
                hits = int(cnt.sum())
                # 95% interval for Chao2 (Chao 1987 variance, log-normal interval on the unseen part), capped at the window
                A = (m - 1) / m
                if q2 > 0:
                    r = q1 / q2
                    var = q2 * (A / 2 * r ** 2 + A ** 2 * r ** 3 + A ** 2 / 4 * r ** 4)
                else:
                    var = A * q1 * (q1 - 1) / 2 + A ** 2 * q1 * (2 * q1 - 1) ** 2 / 4 - A ** 2 * q1 ** 4 / (4 * max(s_inf, 1))
                t = s_inf - s_obs
                if t > 0 and var > 0:
                    k = np.exp(1.96 * np.sqrt(np.log(1 + var / t ** 2)))
                    lo, hi = s_obs + t / k, min(W, s_obs + t * k)
                else:
                    lo, hi = s_obs, s_inf
                rec = dict(molecule=mol, sampler=lab, window_modes=W, draws=m, found=s_obs, singletons=q1, doubletons=q2,
                           reach=round(100 * s_obs / W, 1), reach_inf=round(100 * s_inf / W, 1),
                           reach_inf_lo=round(100 * lo / W, 1), reach_inf_hi=round(100 * hi / W, 1),
                           missed_inf=round(100 * (1 - s_inf / W), 1),
                           gt_coverage=round(100 * (1 - q1 / hits), 1) if hits else '')
                # mode -> nearest draw distances (min over the mode's members), tolerance units
                sel_raw_map = np.array([k for k, i in enumerate(raw_rows) if lab_m[i] == lab])
                for stage, C in (('raw', M['D_raw_day'][sel_raw_map][:, cols_day]),
                                 ('relaxed', z['D'][(label == lab) & (depth == deep)][:, keep])):
                    per_ref = C.min(0) / tol
                    per_mode = np.array([per_ref[lab_of == k].min() for k in wmodes])
                    rec[f'{stage}_miss_median'] = round(float(np.median(per_mode)), 2)
                    rec[f'{stage}_miss_p90'] = round(float(np.percentile(per_mode, 90)), 2)
                    rec[f'{stage}_miss_worst'] = round(float(per_mode.max()), 2)
                cov_rows.append(rec)
        print(f'{mol}: done', flush=True)
    with open(a.out_csv, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    print(f'wrote {a.out_csv}')
    if a.coverage:
        with open(a.coverage, 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=list(cov_rows[0]))
            wr.writeheader()
            wr.writerows(cov_rows)
        print(f'wrote {a.coverage}')


if __name__ == '__main__':
    main()
