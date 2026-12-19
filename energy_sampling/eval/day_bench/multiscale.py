"""Multi-scale and Boltzmann-weighted coverage of the window modes, and how distinct the window modes are.

The report's reach counts a window mode as found when one relaxed draw lies within the identity tolerance (COMPACK
15/20) of one of its members. Its window modes are tolerance-sized balls, so a dense landscape gives hundreds of them.
This readout measures (1) how far apart the window modes are, in tolerance units, and how many remain when modes closer
than a looser scale are merged; (2) coverage at several scales, hard and smooth, unweighted and Boltzmann-weighted.

Inputs, per molecule (``--mols``, default: status 'in draft' in INTERIM/dash/molecules.csv):
- RUN/<mol>/score_all.npz (read only): ``D`` [structures, reference minima] and ``D_ref`` [minima, minima] RDF
  distances (``protocol_score``), the reference minima's Day energies, space groups and molecules per primitive cell;
- INTERIM/<mol>/<sampler>_refined/refine_exp6_tuned.csv: the relaxation records the interim report read;
- INTERIM/<mol>/calibration/compack_calibration.csv: identity tolerance ``tol`` at level 15/20;
- INTERIM/<mol>/report_allgroups/protocol_topline_15of20.csv, protocol_modes_15of20.csv and INTERIM/dash/reach.csv,
  for the checks.

Definitions (all-groups view: every reference minimum, as ``protocol_report`` without ``--groups``):
- modes, window, Boltzmann weight: ``protocol_report.modes`` (complete linkage on ``D_ref`` at ``tol``) and
  ``protocol_report.mode_table`` with the 8 kJ/mol window; weight = 300 K factor on the corrected energy (FIT+DMA where
  none), summed over a mode's members. Window mode ids are checked against the report's protocol_modes csv.
- distance between two modes: single = smallest member-pair distance, complete = largest (``D_ref`` symmetrised).
- a draw at a stage (raw = depth 0, relaxed = depth 500): legit, rebuilt, scored at that depth and not severe there
  (van der Waals overlap ``ov_k`` >= ``--clash``), as ``protocol_report.found_matrices``.
- d(mode) = min over the stage's draws and the mode's members of the RDF distance, in units of ``tol``.
- hard coverage at r: share of window modes with d(mode) <= r. r = 1 relaxed is the report's reach.
- family coverage at R: window modes merged by complete linkage on the complete mode distance at R x tol (every pair
  of modes in a family lies within R x tol); share of families holding a mode with d(mode) <= 1.
- kernel coverage at s: mean over window modes of exp(-(d(mode) / s)^2 / 2) (= max over draws of the Gaussian kernel).
- Boltzmann versions (measure suffix ``_boltzmann``): the same per-mode credit weighted by the 300 K weight and
  normalised over ALL modes, as the report's 'Boltzmann mass' (so out-of-window modes count, and the window holds less
  than 100%); for families, all modes are merged at R and a family's weight is its modes' sum. Hard r = 1 relaxed is the
  report's 'mass at 500 steps (% Boltzmann)'.
- reference rows (sampler 'reference'): window-mode count; nearest-neighbour single distance between window modes
  (quantiles, tol units); window-mode clusters under complete and single linkage at r x tol; energy spread within the
  complete-linkage clusters (median over clusters of 2+ modes of max - min mode energy, kJ/mol); share of window modes in
  such clusters; Boltzmann effective number of complete-linkage families over the window (1 / sum of squared shares).
- per-sampler distance rows: median over draws of the nearest window-mode distance (tol units) per stage, and a lower
  bound on how far a draw moves in relaxation, max over minima of |d(raw, minimum) - d(relaxed, minimum)| / tol (the
  RDF distance is a mean of per-channel earth mover's distances, a metric, so the triangle inequality gives the bound).

Output: INTERIM/dash/multiscale.csv, one row per (sampler, molecule, stage, measure, scale): sampler (display name),
sampler_key, molecule, stage, measure, scale, value, unit. Coverage values are % (of window modes, of families, or of the
total Boltzmann weight). Prints the checks and a table of means over molecules.

usage (CPU, one thread; from energy_sampling/):
    python -m eval.day_bench.multiscale [--run artifacts/generator_scouting_oct19/small_dec17]
        [--interim artifacts/generator_scouting_oct19/small_dec17_interim] [--mols a,b] [--clash 0.75]
        [--hard 1,2,3] [--family 2,3] [--kernel 1,2] [--clusters 1,1.5,2,3,5]
"""
import argparse
import csv
import os

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from eval.day_bench.protocol_report import mode_table, modes

SAMPLERS = ('long_ctl', 'packflow', 'random', 'random_all', 'clari-m', 'clari-h')
NAMES = {'long_ctl': 'MXtalGFlow', 'packflow': 'PackFlow', 'random': 'random search, four groups',
         'random_all': 'random search, all groups', 'clari-m': 'Clari-M', 'clari-h': 'Clari-H'}


def floats(s):
    return [float(x) for x in s.split(',')]


def tolerance(path, level='15/20'):
    return float({r['level']: r for r in csv.DictReader(open(path))}[level]['tolerance'])


def by_mode(lab_of):
    """Reference order sorted by mode and the start of each mode's block (for ``reduceat``)."""
    order = np.argsort(lab_of, kind='stable')
    return order, np.r_[0, np.nonzero(np.diff(lab_of[order]))[0] + 1]


def mode_distances(D_ref, lab_of):
    """[modes, modes] single (min member pair) and complete (max member pair) distances."""
    D = np.maximum(D_ref, D_ref.T).astype(float)
    np.fill_diagonal(D, 0.0)
    o, s = by_mode(lab_of)
    Ds = D[o][:, o]
    single = np.minimum.reduceat(np.minimum.reduceat(Ds, s, 0), s, 1)
    complete = np.maximum.reduceat(np.maximum.reduceat(Ds, s, 0), s, 1)
    np.fill_diagonal(single, 0.0)
    np.fill_diagonal(complete, 0.0)
    return single, complete


def clusters(Dm, t, method):
    """Cluster label per item: ``method`` linkage on the square distance matrix ``Dm`` cut at ``t``."""
    if len(Dm) < 2:
        return np.zeros(len(Dm), dtype=int)
    return fcluster(linkage(squareform(Dm, checks=False), method=method), t=t, criterion='distance') - 1


def draw_mode_distance(D_rows, lab_of):
    """[draws, modes] smallest distance from each draw to each mode's members (NaN read as never close)."""
    o, s = by_mode(lab_of)
    X = np.where(np.isfinite(D_rows), D_rows, np.inf)[:, o]
    return np.minimum.reduceat(X, s, 1) if len(X) else np.zeros((0, len(s)))


def one_molecule(run, interim, mol, a):
    z = {k: v for k, v in np.load(os.path.join(run, mol, 'score_all.npz')).items()}
    for k in ('label', 'folder', 'fname'):
        z[k] = z[k].astype(str)
    tol = tolerance(os.path.join(interim, mol, 'calibration', 'compack_calibration.csv'))
    lab_of = modes(z['D_ref'], tol)
    mt = mode_table(z, lab_of, a.window)
    win = mt['in_window']
    w = np.nonzero(win)[0]
    rep = os.path.join(interim, mol, 'report_allgroups', 'protocol_modes_15of20.csv')
    rep_modes = {int(r['mode']) for r in csv.DictReader(open(rep))}
    if rep_modes != set(w.tolist()):
        raise SystemExit(f'{mol}: window modes differ from {rep} ({len(w)} here, {len(rep_modes)} there)')
    weight = mt['weight'] / mt['weight'].sum()
    e_mode = np.where(np.isfinite(mt['corrected']), mt['corrected'], mt['fitdma'])
    single, complete = mode_distances(z['D_ref'], lab_of)
    single, complete = single / tol, complete / tol
    out = []

    def put(sampler, stage, measure, scale, value, unit):
        out.append(dict(sampler=NAMES.get(sampler, sampler), sampler_key=sampler, molecule=mol, stage=stage,
                        measure=measure, scale='' if scale is None else f'{scale:g}', value=f'{value:.4g}', unit=unit))

    # (1) how distinct the window modes are
    sw, cw = single[np.ix_(w, w)], complete[np.ix_(w, w)]
    put('reference', 'modes', 'window_modes', None, len(w), 'count')
    put('reference', 'modes', 'window_boltzmann_share', None, 100 * weight[w].sum(), '% of Boltzmann weight')
    put('reference', 'modes', 'reference_effective_modes', None, 1 / ((weight[w] / weight[w].sum()) ** 2).sum(),
        'count (Boltzmann effective number over window modes)')
    if len(w) > 1:
        nn = np.where(np.eye(len(w), dtype=bool), np.inf, sw).min(1)
        for q in (0.1, 0.5, 0.9):
            put('reference', 'modes', f'nn_single_q{int(100 * q)}', None, np.quantile(nn, q), 'tol units')
    for r in a.clusters:
        for method, Dm in (('complete', cw), ('single', sw)):
            c = clusters(Dm, r, method)
            put('reference', 'modes', f'clusters_{method}', r, len(set(c)), 'count of window-mode clusters')
            if method == 'complete':
                spreads = [np.ptp(e_mode[w][c == k]) for k in set(c) if (c == k).sum() > 1]
                put('reference', 'modes', 'cluster_energy_spread_median', r, np.median(spreads) if spreads else 0.0,
                    'kJ/mol (max - min mode energy, clusters of 2+ modes)')
                multi = np.isin(c, [k for k in set(c) if (c == k).sum() > 1])
                put('reference', 'modes', 'modes_in_multimode_clusters', r, 100 * multi.mean(), '% of window modes')
                fw = np.bincount(c, weights=weight[w])
                fw = fw / fw.sum()
                put('reference', 'modes', 'boltzmann_effective_families', r, 1 / (fw ** 2).sum(),
                    'count (Boltzmann effective number of families in the window)')
    fam_win = {R: clusters(cw, R, 'complete') for R in a.family}
    fam_all = {R: clusters(complete, R, 'complete') for R in a.family}

    # (2) coverage at several scales, per sampler and stage
    idx = {(f, n, int(k)): i for i, (f, n, k) in enumerate(zip(z['folder'], z['fname'], z['depth']))}
    deep = int(z['depth'].max())
    sums = {}
    for s in SAMPLERS:
        path = os.path.join(interim, mol, f'{s}_refined', 'refine_exp6_tuned.csv')
        if not os.path.exists(path):
            continue
        rows = [r for r in csv.DictReader(open(path)) if r['legit'] == 'True' and r['rebuilt'] == 'True']
        folder = f'{s}_refined'
        for stage, k in (('raw', 0), ('relaxed', deep)):
            ii = np.array([idx[(folder, r['file'], k)] for r in rows if (folder, r['file'], k) in idx
                           and float(r[f'ov_{k}']) >= a.clash], dtype=int)
            dm = draw_mode_distance(z['D'][ii].astype(float), lab_of) / tol
            d = dm.min(0) if len(ii) else np.full(len(weight), np.inf)
            put(s, stage, 'draws', None, len(ii), 'count (legit, rebuilt, not severe)')
            if len(ii):
                put(s, stage, 'nearest_window_mode_median', None, np.median(dm[:, w].min(1)), 'tol units')
            for r_ in a.hard:
                hit = d <= r_ + 1e-12
                put(s, stage, 'hard_modes', r_, 100 * hit[w].mean(), '% of window modes')
                put(s, stage, 'hard_boltzmann', r_, 100 * weight[hit].sum(), '% of Boltzmann weight (all modes)')
                sums[(s, stage, 'hard', r_)] = (100 * hit[w].mean(), 100 * weight[hit].sum())
            hit1 = d <= 1 + 1e-12
            for R in a.family:
                cwn, can = fam_win[R], fam_all[R]
                fh = np.zeros(cwn.max() + 1, dtype=bool)
                fh[cwn[hit1[w]]] = True
                fa = np.zeros(can.max() + 1, dtype=bool)
                fa[can[hit1]] = True
                put(s, stage, 'family_modes', R, 100 * fh.mean(), '% of window-mode families')
                put(s, stage, 'family_boltzmann', R, 100 * weight[fa[can]].sum(), '% of Boltzmann weight (all modes)')
            for s_ in a.kernel:
                g = np.exp(-0.5 * (d / s_) ** 2)
                put(s, stage, 'kernel_modes', s_, 100 * g[w].mean(), '% (mean Gaussian credit over window modes)')
                put(s, stage, 'kernel_boltzmann', s_, 100 * (weight * g).sum(), '% of Boltzmann weight (all modes)')
        # relaxation move, lower bound, over draws scored at both depths
        both = [(idx[(folder, r['file'], 0)], idx[(folder, r['file'], deep)]) for r in rows
                if (folder, r['file'], 0) in idx and (folder, r['file'], deep) in idx]
        if both:
            i0, i1 = np.array(both).T
            mv = np.nanmax(np.abs(z['D'][i0].astype(float) - z['D'][i1].astype(float)), 1) / tol
            put(s, 'raw->relaxed', 'relax_move_lower_bound_median', None, np.median(mv), 'tol units')
    return out, sums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='artifacts/generator_scouting_oct19/small_dec17')
    ap.add_argument('--interim', default='artifacts/generator_scouting_oct19/small_dec17_interim')
    ap.add_argument('--mols', default=None)
    ap.add_argument('--clash', type=float, default=0.75)
    ap.add_argument('--window', type=float, default=8.0)
    ap.add_argument('--hard', type=floats, default=[1, 2, 3])
    ap.add_argument('--family', type=floats, default=[2, 3])
    ap.add_argument('--kernel', type=floats, default=[1, 2])
    ap.add_argument('--clusters', type=floats, default=[1, 1.5, 2, 3, 5])
    a = ap.parse_args()
    dash = os.path.join(a.interim, 'dash')
    mols = a.mols.split(',') if a.mols else [r['molecule'] for r in csv.DictReader(open(os.path.join(dash,
                                             'molecules.csv'))) if r['status'] == 'in draft']
    reach = {(r['sampler'], r['molecule']): float(r['reach']) for r in csv.DictReader(open(os.path.join(dash,
                                                                                                        'reach.csv')))}
    rows, bad = [], 0
    print('checks (relaxed, r = 1): sampler, molecule, hard_modes vs dash/reach.csv, hard_boltzmann vs topline mass; '
          'raw: hard_modes vs topline raw coverage, hard_boltzmann vs raw mass')
    for m in mols:
        out, sums = one_molecule(a.run, a.interim, m, a)
        rows += out
        top = {r['source']: r for r in csv.DictReader(open(os.path.join(a.interim, m, 'report_allgroups',
                                                                         'protocol_topline_15of20.csv')))}
        for (s, stage, _, r_), (hm, hb) in sums.items():
            if r_ != 1 or s not in top:
                continue
            t = top[s]
            if stage == 'relaxed':
                ref_m = reach.get((NAMES[s], m), np.nan)
                ref_b = float(next(v for k, v in t.items() if k.startswith('mass at')))
                ok = abs(hm - ref_m) < 0.06 and abs(hb - ref_b) < 1e-6 * max(1, ref_b) + 1e-4
            else:
                ref_m, ref_b = float(t['raw coverage (% of window modes)']), float(t['raw mass (% Boltzmann)'])
                ok = abs(hm - ref_m) < 1e-4 and abs(hb - ref_b) < 1e-4
            bad += not ok
            if not ok or stage == 'relaxed':
                print(f'  {s:10s} {m:7s} {stage:7s} {hm:6.2f} vs {ref_m:6.2f}   {hb:6.2f} vs {ref_b:6.2f}'
                      + ('' if ok else '  MISMATCH'), flush=True)
    path = os.path.join(dash, 'multiscale.csv')
    with open(path, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f'checks: {bad} mismatches; wrote {path}: {len(rows)} rows, {len(mols)} molecules')

    # means over molecules per sampler
    keys = sorted({(r['measure'], r['scale']) for r in rows if r['sampler_key'] != 'reference'
                   and r['measure'].split('_')[0] in ('hard', 'family', 'kernel')})
    print(f'\nmeans over {len(mols)} molecules (% ; all-groups window; severe draws excluded):')
    for stage in ('relaxed', 'raw'):
        print(f'  stage {stage}: ' + ' | '.join(f'{m} {sc}' for m, sc in keys))
        for s in SAMPLERS:
            vals = []
            for m_, sc in keys:
                v = [float(r['value']) for r in rows if r['sampler_key'] == s and r['stage'] == stage
                     and r['measure'] == m_ and r['scale'] == sc]
                vals.append(f'{np.mean(v):5.1f}' if v else '  -  ')
            if any(v.strip() != '-' for v in vals):
                print(f'    {NAMES[s]:28s} ' + ' '.join(vals))


if __name__ == '__main__':
    main()
