"""Raw against relaxed: how close each sampler's draws lie to the window modes before and after the benchmark relaxation.

Every coverage number in the small-tier report (reach, ``protocol_report``'s topline) is read after up to 500 FIRE
steps; at the identity tolerance raw draws find almost nothing. This readout puts raw and relaxed draws on one scale.

Inputs, per molecule (``--mols``, default: status 'in draft' in DASH/molecules.csv):
- RUN/<mol>/score_all.npz: ``protocol_score``'s RDF distances ``D`` [structures, reference minima] and ``D_ref`` (read
  only; nothing is written under RUN);
- INTERIM/<mol>/<sampler>_refined/refine_exp6_tuned.csv: the relaxation records the interim report read (legit,
  rebuilt, overlap per depth);
- INTERIM/<mol>/calibration/compack_calibration.csv: the identity tolerance at level 15/20.

Definitions (all-groups view, as ``protocol_report`` without ``--groups``):
- window modes: ``protocol_report.modes`` (complete linkage on ``D_ref`` cut at the tolerance) and
  ``protocol_report.mode_table`` with an 8 kJ/mol window, the definitions the report uses; the script checks its mode
  ids against INTERIM/<mol>/report_allgroups/protocol_modes_15of20.csv;
- a draw's structure at a stage: raw = depth 0 (as substituted, no optimisation), relaxed = the deepest depth (500);
  draws enter when legit and rebuilt and scored at that depth (no severe-overlap filter);
- d(draw, mode) = the smallest RDF distance from the draw to one of the mode's members;
- median_d_over_tol: median over draws of min over window modes of d / tolerance;
- cov_r<r>: % of window modes with at least one draw at d <= r x tolerance. Relaxed cov_r1 is the report's reach
  without its severe-overlap filter (a draw whose smallest intermolecular heavy-atom distance / Bondi sum is below
  0.75 finds nothing there), so it is >= reach; the script prints both and the reach it reproduces with the filter.

Output: DASH/raw_relaxed.csv, one row per (sampler key, molecule, stage): sampler, molecule, stage, draws (scored),
window_modes, tolerance, median_d_over_tol, cov_r1, cov_r1.5, cov_r2, cov_r3, cov_r5 (% of window modes).

usage (CPU, one thread; from energy_sampling/):
    python -m eval.day_bench.raw_relaxed [--run artifacts/generator_scouting_oct19/small_dec17]
        [--interim artifacts/generator_scouting_oct19/small_dec17_interim] [--mols a,b] [--clash 0.75]
"""
import argparse
import csv
import os

import numpy as np

from eval.day_bench.protocol_report import SAMPLER_NAMES, mode_table, modes

R_GRID = (1, 1.5, 2, 3, 5)
SAMPLERS = tuple(SAMPLER_NAMES)  # a sampler with no relaxation record or no scores for a molecule is skipped there


def tolerance(path, level='15/20'):
    cal = {r['level']: r for r in csv.DictReader(open(path))}
    return float(cal[level]['tolerance'])


def one_molecule(run, interim, mol, clash, window=8.0):
    z = np.load(os.path.join(run, mol, 'score_all.npz'))
    D, D_ref = z['D'], z['D_ref']
    folder, fname, depth = z['folder'].astype(str), z['fname'].astype(str), z['depth']
    tol = tolerance(os.path.join(interim, mol, 'calibration', 'compack_calibration.csv'))
    lab_of = modes(D_ref, tol)
    mt = mode_table({'ref_fitdma_rel': z['ref_fitdma_rel'], 'ref_corrected_rel': z['ref_corrected_rel'],
                     'ref_zprim': z['ref_zprim']}, lab_of, window)
    win = np.nonzero(mt['in_window'])[0]
    rep = os.path.join(interim, mol, 'report_allgroups', 'protocol_modes_15of20.csv')
    rep_modes = {int(r['mode']) for r in csv.DictReader(open(rep))}
    if rep_modes != set(win.tolist()):
        raise SystemExit(f'{mol}: window modes differ from {rep} ({len(win)} here, {len(rep_modes)} there)')
    deep = int(depth.max())
    idx = {(f, n, int(k)): i for i, (f, n, k) in enumerate(zip(folder, fname, depth))}
    out, checks = [], []
    for s in SAMPLERS:
        path = os.path.join(interim, mol, f'{s}_refined', 'refine_exp6_tuned.csv')
        if not os.path.exists(path) or s not in set(z['label'].astype(str)):
            continue
        rows = [r for r in csv.DictReader(open(path)) if r['legit'] == 'True' and r['rebuilt'] == 'True']
        for stage, k in (('raw', 0), ('relaxed', deep)):
            sel = [(idx[(f'{s}_refined', r['file'], k)], float(r[f'ov_{k}'])) for r in rows
                   if (f'{s}_refined', r['file'], k) in idx]
            ii = np.array([i for i, _ in sel], dtype=int)
            ok = np.array([ov >= clash for _, ov in sel], dtype=bool)
            # d(draw, mode) over the window modes: [draws, window modes]
            dm = np.stack([D[ii][:, lab_of == m].min(1) for m in win], 1) / tol if len(ii) else np.zeros((0, len(win)))
            row = dict(sampler=s, molecule=mol, stage=stage, draws=len(ii), window_modes=len(win),
                       tolerance=f'{tol:.4f}',
                       median_d_over_tol=f'{np.median(dm.min(1)):.3f}' if len(ii) else '')
            for r_ in R_GRID:
                row[f'cov_r{r_:g}'] = f'{100 * (dm <= r_).any(0).mean():.1f}' if len(ii) else '0.0'
            out.append(row)
            if stage == 'relaxed':
                checks.append((s, float(row['cov_r1']), 100 * (dm[ok] <= 1).any(0).mean() if ok.any() else 0.0))
    return out, checks, deep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='artifacts/generator_scouting_oct19/small_dec17')
    ap.add_argument('--interim', default='artifacts/generator_scouting_oct19/small_dec17_interim')
    ap.add_argument('--mols', default=None)
    ap.add_argument('--clash', type=float, default=0.75)
    a = ap.parse_args()
    dash = os.path.join(a.interim, 'dash')
    mols = a.mols.split(',') if a.mols else [r['molecule'] for r in csv.DictReader(open(os.path.join(dash,
                                                                                                    'molecules.csv')))
                                            if r['status'] == 'in draft']
    reach = {}
    for m in mols:  # the report's reach, all-groups view
        for r in csv.DictReader(open(os.path.join(a.interim, m, 'report_allgroups', 'protocol_topline_15of20.csv'))):
            key = next(k for k in r if k.startswith('reach at') and k.endswith('(% of window modes)'))
            reach[(r['source'], m)] = float(r[key])
    rows = []
    print('relaxed r=1 check: sampler, molecule, cov_r1 (no overlap filter), same with the filter, report reach')
    for m in mols:
        out, checks, deep = one_molecule(a.run, a.interim, m, a.clash)
        rows += out
        for s, c1, c1f in checks:
            rr = reach.get((s, m), np.nan)
            flag = '' if abs(c1f - rr) < 0.05 else '  MISMATCH'
            print(f'  {s:10s} {m:8s} {c1:5.1f} {c1f:5.1f} {rr:5.1f}{flag}', flush=True)
    with open(os.path.join(dash, 'raw_relaxed.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f'wrote {os.path.join(dash, "raw_relaxed.csv")}: {len(rows)} rows, {len(mols)} molecules')


if __name__ == '__main__':
    main()
