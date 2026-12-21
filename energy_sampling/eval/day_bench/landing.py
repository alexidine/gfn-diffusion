"""Where each sampler's draws land in space-group terms, and reach split by space group, for the small-tier panel.

No RDFs are computed: mode membership comes from ``protocol_score``'s saved distances (``score_all.npz``), space groups
from spglib on the saved structures.

Definitions
- Four groups G = 2, 14, 19, 61 (P-1, P2_1/c, P2_12_12_1, Pbca): the groups our model draws in.
- Counts in landing.csv are over rebuilt draws (``rebuilt``), except ``draws``.
- Start group: the group a draw was generated in. Random search and our model name it in the file name
  (``sample_sg<g>_<k>``); the P1-cell generators (``P1_CELL``: PackFlow, the Clari line, CrystAF-UMA, Packora-L,
  MolCrystalFlow) draw P1 cells by construction (start group 1). Any other sampler (SALA) has no recorded start group:
  its ``start_in_4g`` is blank. ``raw_in_4g`` also counts the
  raw (depth 0) structures spglib places in G at symprec 0.1 (``landscape_map.report``'s raw rule).
- Landed group: spglib (``landscape_map.landed_group``, symprec ``--symprec`` default 0.5, angle tolerance 5 deg) on
  the deepest-depth structure (500 FIRE steps, rigid molecules, every molecule of the P1 cell free, so a draw can leave
  its start group). ``undetected`` = rebuilt draws spglib returned nothing for; draws not rebuilt are not classed.
- Window modes and found: as ``protocol_report`` (complete-linkage modes at the molecule's COMPACK 15/20 tolerance,
  in the window when <= 8 kJ/mol above Day's lowest under FIT+DMA and Delta-ML; a draw finds a mode when it is legit,
  rebuilt, not severe at the deepest depth (overlap >= 0.75) and within the tolerance of a member). A mode is *inside*
  G when some member's Day group is in G (``protocol_report.modes_inside``).
- Windows (column ``window`` of ingroup.csv): ``all`` = every window mode of the full landscape; ``all_inside`` /
  ``all_outside`` = its modes inside / outside G (same modes, same clustering); ``4g`` = the separate window built from
  Day's G minima only (``protocol_report --groups``, the report's current "four groups" view).
- Reach = share of the window's modes found by >= 1 draw of the set used: every draw (``reach_all_draws``) or only the
  draws that landed in G (``reach_ingroup_draws``); ``reach_at_<N>`` = median over 200 random orders of the reach of N
  in-group draws (blank when the sampler has fewer than N), as ``landscape_map.report``.

Inputs: SCORES/<mol>/score_all.npz (``--scores``, default RUN; the snapshot passes INTERIM, which holds a copy),
INTERIM/<mol>/<key>_refined/refine_exp6_tuned.csv (RUN's when INTERIM has no copy), RUN/<mol>/<key>_refined/depth_<k>/
*.extxyz (read only), INTERIM/<mol>/calibration/compack_calibration.csv (tolerance, level 15/20), INTERIM/dash/molecules.csv (molecules with
status 'in draft', unless --mols). Samplers: ``--samplers``, default every benchmark sampler
(``protocol_report.SAMPLER_NAMES``); one with no scores or no relaxation record for a molecule is skipped there.
Outputs: INTERIM/dash/landing.csv (sampler, molecule, draws, rebuilt, start_in_4g, raw_in_4g, relaxed_in_4g,
relaxed_p1, relaxed_other, undetected; counts of draws) and INTERIM/dash/ingroup.csv (sampler, molecule, window,
window_modes, found_all_draws, reach_all_draws, ingroup_draws, found_ingroup_draws, reach_ingroup_draws,
found_by_other_draws, reach_at_50, reach_at_100, reach_at_200; reach in % of the window's modes). Prints means over
molecules.

usage (CPU, one thread):
    python -m eval.day_bench.landing RUN INTERIM [--mols a,b] [--symprec 0.5] [--samplers long_ctl,packflow,...]
        [--scores DIR] [--out DIR]
"""
import argparse
import csv
import os
import re

import numpy as np

from eval.day_bench import protocol_report as pr
from eval.day_bench.landscape_map import GROUPS, landed_group

N_MATCH = (50, 100, 200)
#: generators whose draws are P1 cells by construction
P1_CELL = ('packflow', 'clari-m', 'clari-h', 'crystaf', 'packora', 'mcf')
ENERGY = 'exp6_tuned'


def start_group(fname, key):
    m = re.match(r'sample_sg(\d+)_', fname)
    if m:
        return int(m.group(1))
    if key in P1_CELL:
        return 1
    return 0


def write(path, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def reach(F, score):
    return 100 * float(F.any(0) @ score) if len(F) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run'), ap.add_argument('interim')
    ap.add_argument('--mols', default=None)
    ap.add_argument('--symprec', type=float, default=0.5)
    ap.add_argument('--samplers', default=','.join(pr.SAMPLER_NAMES))
    ap.add_argument('--scores', default=None, help='folder holding <mol>/score_all.npz (default RUN)')
    ap.add_argument('--out', default=None, help='output folder (default INTERIM/dash)')
    a = ap.parse_args()
    mols = a.mols.split(',') if a.mols else [r['molecule'] for r in csv.DictReader(
        open(os.path.join(a.interim, 'dash', 'molecules.csv'))) if r['status'] == 'in draft']
    keys = a.samplers.split(',')
    G = list(GROUPS)
    land, ing, other = [], [], {}
    for mol in mols:
        z = {k: v for k, v in np.load(os.path.join(a.scores or a.run, mol, 'score_all.npz')).items()}
        for k in ('label', 'folder', 'fname'):
            z[k] = z[k].astype(str)
        cal = {r['level']: r for r in csv.DictReader(open(os.path.join(a.interim, mol, 'calibration',
                                                                       'compack_calibration.csv')))}
        tol = float(cal['15/20']['tolerance'])
        deep = max(int(k) for k in z['depth'])
        # the two reference views
        lab_all = pr.modes(z['D_ref'], tol)
        win_all = pr.mode_table(z, lab_all, 8.0)['in_window']
        ins = pr.modes_inside(z, lab_all, G)
        z4 = pr.restrict(z, G)
        lab_4 = pr.modes(z4['D_ref'], tol)
        win_4 = pr.mode_table(z4, lab_4, 8.0)['in_window']
        views = {'all': (z, lab_all, win_all), 'all_inside': (z, lab_all, win_all & ins),
                 'all_outside': (z, lab_all, win_all & ~ins), '4g': (z4, lab_4, win_4)}
        for key in keys:
            d = os.path.join(a.run, mol, f'{key}_refined')
            rec = os.path.join(a.interim, mol, f'{key}_refined', f'refine_{ENERGY}.csv')
            rec = rec if os.path.exists(rec) else os.path.join(d, f'refine_{ENERGY}.csv')
            if key not in set(z['label']) or not os.path.exists(rec):
                continue
            rows = list(csv.DictReader(open(rec)))
            folder = os.path.basename(os.path.normpath(d))
            reb = np.array([r['rebuilt'] == 'True' for r in rows])
            sg_start = np.array([start_group(r['file'], key) for r in rows])
            sg_raw = np.array([landed_group(os.path.join(d, 'depth_0', r['file']), 0.1)
                               if ok and os.path.exists(os.path.join(d, 'depth_0', r['file'])) else -1
                               for r, ok in zip(rows, reb)])
            sg_deep = np.array([landed_group(os.path.join(d, f'depth_{deep}', r['file']), a.symprec)
                                if ok and os.path.exists(os.path.join(d, f'depth_{deep}', r['file'])) else -1
                                for r, ok in zip(rows, reb)])
            in4 = np.isin(sg_deep, G)
            for g in sg_deep[reb & ~in4 & (sg_deep > 1)]:
                other.setdefault(key, {}).setdefault(int(g), 0)
                other[key][int(g)] += 1
            land.append(dict(sampler=key, molecule=mol, draws=len(rows), rebuilt=int(reb.sum()),
                             start_in_4g=int((reb & np.isin(sg_start, G)).sum()) if (sg_start > 0).any() else '',
                             raw_in_4g=int(np.isin(sg_raw, G).sum()),
                             relaxed_in_4g=int(in4.sum()), relaxed_p1=int((sg_deep == 1).sum()),
                             relaxed_other=int((reb & ~in4 & (sg_deep > 1)).sum()),
                             undetected=int((reb & (sg_deep == 0)).sum())))
            Fref = {}
            for vname, (zz, lab, win) in views.items():
                if id(zz) not in Fref:
                    Fref[id(zz)] = pr.found_matrices(zz, rows, [folder] * len(rows), key, tol, lab, 0.75, [deep])[0][deep]
                Fw = Fref[id(zz)][:, win]
                n_w = int(win.sum())
                score = np.full(n_w, 1.0 / max(1, n_w))
                Fin = Fw[in4]
                row = dict(sampler=key, molecule=mol, window=vname, window_modes=n_w,
                           found_all_draws=int(Fw.any(0).sum()), reach_all_draws=round(reach(Fw, score), 1),
                           ingroup_draws=int(in4.sum()), found_ingroup_draws=int(Fin.any(0).sum()) if len(Fin) else 0,
                           reach_ingroup_draws=round(reach(Fin, score), 1),
                           found_by_other_draws=int(Fw[~in4].any(0).sum()) if (~in4).any() else 0)
                rng = np.random.default_rng(0)
                for n in N_MATCH:
                    if len(Fin) < n or n_w == 0:
                        row[f'reach_at_{n}'] = ''
                        continue
                    cov = [float(Fin[rng.permutation(len(Fin))[:n]].any(0) @ score) for _ in range(200)]
                    row[f'reach_at_{n}'] = round(100 * float(np.median(cov)), 1)
                ing.append(row)
        print(f'{mol}: ' + '; '.join(f'{r["sampler"]} landed in G {r["relaxed_in_4g"]}/{r["rebuilt"]}, P1 '
                                     f'{r["relaxed_p1"]}' for r in land if r['molecule'] == mol), flush=True)
    out = a.out or os.path.join(a.interim, 'dash')
    os.makedirs(out, exist_ok=True)
    write(os.path.join(out, 'landing.csv'), land)
    write(os.path.join(out, 'ingroup.csv'), ing)
    print(f'wrote {out}/landing.csv ({len(land)} rows) and {out}/ingroup.csv ({len(ing)} rows)')
    # summary: means over molecules
    for key in keys:
        L = [r for r in land if r['sampler'] == key]
        if not L:
            continue
        pct = lambda c: np.mean([100 * r[c] / max(1, r['rebuilt']) if r[c] != '' else np.nan for r in L])  # noqa: E731
        print(f'{key}: {len(L)} molecules; % of rebuilt draws: start in G {pct("start_in_4g"):.1f}, raw in G '
              f'{pct("raw_in_4g"):.1f}, relaxed in G {pct("relaxed_in_4g"):.1f}, P1 {pct("relaxed_p1"):.1f}, other '
              f'{pct("relaxed_other"):.1f}, undetected {pct("undetected"):.1f}')
        top = sorted(other.get(key, {}).items(), key=lambda t: -t[1])[:8]
        print(f'   landed outside G and P1 (pooled over molecules, group: draws): {top}')
        for v in ('all', 'all_inside', 'all_outside', '4g'):
            R = [r for r in ing if r['sampler'] == key and r['window'] == v]
            rr = [r['reach_all_draws'] for r in R if r['window_modes'] > 0]
            ri = [r['reach_ingroup_draws'] for r in R if r['window_modes'] > 0]
            print(f'   {v}: mean modes {np.mean([r["window_modes"] for r in R]):.1f}, mean found '
                  f'{np.mean([r["found_all_draws"] for r in R]):.1f}, mean reach all draws {np.mean(rr):.1f} '
                  f'({len(rr)} mols), in-group draws only {np.mean(ri):.1f}, found only by non-G draws '
                  f'{np.mean([r["found_all_draws"] - r["found_ingroup_draws"] for r in R]):.1f}')


if __name__ == '__main__':
    main()
