"""How big each molecule's landscape is in modes, why, and reach measures that do not grow with that size.

Why: reach (share of a molecule's modes found) runs from a few percent to over half across the small tier, and most of
that spread is the landscape, not the sampler: a molecule with 450 modes cannot be covered by 500 draws the way one
with 23 can. This module writes the per-molecule numbers that show where the mode count comes from (Day's minima in
the window against the identity tolerance and the spacing between minima), and two per-sampler reach measures that
remove most of the size dependence: reach on the K lowest modes (a fixed denominator) and the paired difference to
all-groups random search on the same molecule.

Definitions (as ``protocol_report``; all-groups view, the full landscape)
- Tolerance: the molecule's COMPACK identity tolerance at level 15/20 (RDF distance), from the snapshot calibration.
- Modes: complete-linkage clusters of Day's minima cut at the tolerance (``protocol_report.modes``); a mode is in the
  window when its lowest member is <= 8 kJ/mol above Day's lowest under FIT+DMA and under the Delta-ML correction
  where it has one (``protocol_report.mode_table``). "modes" below means modes in the window.
- Window minima: Day minima that pass the same window test individually.
- NN spacing: median over window minima of the RDF distance to the nearest other Day minimum (any energy; symmetric
  distance max(D_ij, D_ji), as ``modes``). tol/NN below 1 means most minima have no neighbour inside the tolerance,
  so merging is rare and modes ~ window minima.
- Found: a draw finds a mode when it is legit, rebuilt, not severe at the deepest depth (overlap >= 0.75) and within
  the tolerance of a member (``protocol_report.found_matrices``); reach = % of the modes found by >= 1 of the
  sampler's draws (all of them, 500 relaxation steps), as dash/reach.csv.
- Lowest K: the K modes with the lowest energy (Delta-ML corrected where the mode has it, else FIT+DMA, the mode's
  lowest member). A molecule with fewer than K modes uses all of them (``low_modes`` says how many).

Inputs (read only): SCORES/<mol>/score_all.npz (default INTERIM, the snapshot's copy), INTERIM/<mol>/<key>_refined/
refine_exp6_tuned.csv, INTERIM/<mol>/calibration/compack_calibration.csv, INTERIM/dash/molecules.csv (molecules with
status 'in draft' and their heavy-atom count). Samplers: ``protocol_report.SAMPLER_NAMES``; one with no scores or no
relaxation record for a molecule is skipped there.

Outputs
- INTERIM/dash/mode_size.csv, one row per molecule: molecule; heavy_atoms (count); day_minima (count, the whole
  landscape); window_minima (count); modes (count, in the window); all_modes (count, whole landscape);
  modes_per_window_minimum (ratio; 1 = no merging); tolerance (RDF distance); nn_spacing (RDF distance);
  tol_over_nn (ratio).
- INTERIM/dash/mode_reach.csv, one row per (molecule, sampler): sampler (score label); name (display name); molecule;
  draws (count of relaxation records); modes (count); reach (% of modes); low_modes (count, min(K, modes));
  reach_low (% of the low_modes lowest modes); reach_minus_random_all and reach_low_minus_random_all (percentage
  points, this sampler minus all-groups random search on the same molecule; blank when random_all has no scores
  there). K is ``--lowest`` (default 20) and is the same for every row.
Prints a check against dash/reach.csv (same reach, expect 0 mismatches) and medians over molecules.

usage (CPU, no torch; from energy_sampling/):
    python -m eval.day_bench.mode_size INTERIM [--scores DIR] [--lowest 20] [--mols a,b]
"""
import argparse
import csv
import os

import numpy as np

from eval.day_bench.protocol_report import SAMPLER_NAMES, found_matrices, mode_table, modes

WINDOW = 8.0  # kJ/mol
CLASH = 0.75
LOWEST = 20
BASELINE = 'random_all'


def read(path):
    with open(path, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def write(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def window_minima(fitdma_rel, corrected_rel, window=WINDOW):
    """Bool per Day minimum: within ``window`` of the lowest under FIT+DMA and, where corrected, under Delta-ML."""
    return (fitdma_rel <= window) & (~np.isfinite(corrected_rel) | (corrected_rel <= window))


def nn_spacing(D_ref, mask):
    """Median over the minima in ``mask`` of the distance to the nearest other minimum (any minimum), symmetric
    distance max(D_ij, D_ji). NaN when the landscape has a single minimum."""
    if len(D_ref) < 2 or not mask.any():
        return float('nan')
    D = np.maximum(D_ref, D_ref.T).astype(float)
    np.fill_diagonal(D, np.inf)
    return float(np.median(D.min(1)[mask]))


def mode_energy(mt):
    """Per mode: the corrected energy where the mode has one, else FIT+DMA (kJ/mol above the landscape's lowest)."""
    return np.where(np.isfinite(mt['corrected']), mt['corrected'], mt['fitdma'])


def lowest_modes(mt, k):
    """Indices of the ``k`` lowest window modes (all window modes when there are fewer), lowest first."""
    win = np.nonzero(mt['in_window'])[0]
    return win[np.argsort(mode_energy(mt)[win], kind='stable')][:k]


def reach(F, idx):
    """% of the modes ``idx`` found by >= 1 draw of the bool matrix F [draws, modes]."""
    if len(idx) == 0:
        return float('nan')
    return 100.0 * float(F[:, idx].any(0).mean()) if len(F) else 0.0


def molecule_row(mol, heavy, z, tol):
    """The per-molecule landscape-size row (mode_size.csv) and the mode labels and mode table it rests on."""
    lab_of = modes(z['D_ref'], tol)
    mt = mode_table(z, lab_of, WINDOW)
    wm = window_minima(z['ref_fitdma_rel'], z['ref_corrected_rel'])
    nn = nn_spacing(z['D_ref'], wm)
    n_modes = int(mt['in_window'].sum())
    row = dict(molecule=mol, heavy_atoms=heavy, day_minima=len(lab_of), window_minima=int(wm.sum()),
               modes=n_modes, all_modes=int(lab_of.max() + 1),
               modes_per_window_minimum=round(n_modes / max(1, int(wm.sum())), 4), tolerance=tol,
               nn_spacing=round(nn, 5), tol_over_nn=round(tol / nn, 4) if nn > 0 else '')
    return row, lab_of, mt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('interim')
    ap.add_argument('--scores', default=None, help='folder holding <mol>/score_all.npz (default INTERIM)')
    ap.add_argument('--lowest', type=int, default=LOWEST)
    ap.add_argument('--mols', default=None)
    a = ap.parse_args()
    mrows = read(os.path.join(a.interim, 'dash', 'molecules.csv'))
    heavy = {r['molecule']: r['heavy_atoms'] for r in mrows}
    mols = a.mols.split(',') if a.mols else [r['molecule'] for r in mrows if r['status'] == 'in draft']
    size, out = [], []
    for mol in mols:
        z = {k: v for k, v in np.load(os.path.join(a.scores or a.interim, mol, 'score_all.npz')).items()}
        for k in ('label', 'folder', 'fname'):
            z[k] = z[k].astype(str)
        cal = {r['level']: r for r in read(os.path.join(a.interim, mol, 'calibration', 'compack_calibration.csv'))}
        tol = float(cal['15/20']['tolerance'])
        row, lab_of, mt = molecule_row(mol, heavy.get(mol, ''), z, tol)
        size.append(row)
        deep = max(int(k) for k in z['depth'])
        win = np.nonzero(mt['in_window'])[0]
        low = lowest_modes(mt, a.lowest)
        labels = set(z['label'])
        here = []
        for key, name in SAMPLER_NAMES.items():
            p = os.path.join(a.interim, mol, f'{key}_refined', 'refine_exp6_tuned.csv')
            if key not in labels or not os.path.exists(p):
                continue
            rows = read(p)
            F = found_matrices(z, rows, [f'{key}_refined'] * len(rows), key, tol, lab_of, CLASH, [deep])[0][deep]
            here.append(dict(sampler=key, name=name, molecule=mol, draws=len(rows), modes=len(win),
                             reach=round(reach(F, win), 2), low_modes=len(low), reach_low=round(reach(F, low), 2)))
        base = {r['sampler']: r for r in here}.get(BASELINE)
        for r in here:
            r['reach_minus_random_all'] = round(r['reach'] - base['reach'], 2) if base else ''
            r['reach_low_minus_random_all'] = round(r['reach_low'] - base['reach_low'], 2) if base else ''
        out += here
        print(f'{mol}: {row["modes"]} modes from {row["window_minima"]} window minima, tolerance {tol}, '
              f'tol/NN {row["tol_over_nn"]}; ' + ', '.join(f'{r["sampler"]} {r["reach"]:.1f}% '
                                                           f'(lowest {len(low)}: {r["reach_low"]:.0f}%)' for r in here),
              flush=True)
    dash = os.path.join(a.interim, 'dash')
    write(os.path.join(dash, 'mode_size.csv'), size)
    write(os.path.join(dash, 'mode_reach.csv'), out)
    print(f'wrote {dash}/mode_size.csv ({len(size)} rows) and {dash}/mode_reach.csv ({len(out)} rows)')
    # check: the same reach as dash/reach.csv (display names there)
    rp = os.path.join(dash, 'reach.csv')
    if os.path.exists(rp):
        ref = {(r['sampler'], r['molecule']): float(r['reach']) for r in read(rp)}
        pairs = [(r, ref.get((r['name'], r['molecule']))) for r in out]
        bad = [(r['sampler'], r['molecule'], r['reach'], v) for r, v in pairs if v is None or abs(r['reach'] - v) > 0.06]
        print(f'check against dash/reach.csv: {len(pairs)} (sampler, molecule) pairs, {len(bad)} mismatches', bad[:5])
    else:
        print('check against dash/reach.csv: NOT RUN (no reach.csv)')
    for key in SAMPLER_NAMES:
        R = [r for r in out if r['sampler'] == key]
        if not R:
            continue
        med = lambda c: np.nanmedian([float(r[c]) if r[c] != '' else np.nan for r in R])  # noqa: E731
        print(f'{key}: {len(R)} molecules; median reach {med("reach"):.1f}%, lowest {a.lowest} {med("reach_low"):.1f}%,'
              f' minus random_all {med("reach_minus_random_all"):.1f} / {med("reach_low_minus_random_all"):.1f} points')


if __name__ == '__main__':
    main()
