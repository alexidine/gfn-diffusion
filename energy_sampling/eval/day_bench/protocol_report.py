"""The benchmark protocol's analysis (``docs/design/day_benchmark_scope.md``; protocol steps in
``generator_benchmark_protocol.md``): the coverage surface C(E, N) over optimisation effort and draws, coverage against
energy calls, the topline numbers and a per-source ledger, from ``protocol_score`` distances and ``protocol_refine``
records.

Modes: reference minima (Day's structures after ``protocol_refine``) merged by complete linkage at the identity
tolerance, so every mode's members lie within the tolerance of one another (``modes``). A mode's energies are its
members' lowest under each of Day's rankings, FIT+DMA and the Delta-ML correction, relative to the landscape's lowest;
it is in the window when both are at most ``--window`` kJ/mol (FIT+DMA alone for a mode the correction does not cover,
counted in the report). Weights for the Boltzmann-weighted coverage beside the headline are 300 K factors on the
corrected energy (FIT+DMA where none), summed over members.

A draw *finds* a mode at depth k when the draw is legit and rebuilt, its depth-k structure is not severe (its van der
Waals overlap, ``protocol_refine.overlap``, at least ``--clash``) and it lies within the tolerance of one of the mode's
members. A draw's cost to depth k is min(steps, k) energy-and-gradient calls (a row stops once converged); a draw that
was not rebuilt costs none and finds nothing. A depth-k structure ``protocol_score`` left out of the scored set (its
rebuild failed there) finds nothing at depth k and keeps its cost; a reference minimum it left out is absent. The
identity tolerance must be finite and positive; otherwise the report exits with an error naming its source.

Outputs, per source, medians over ``--orders`` random orders of its draws:
- the surface C(E, N): unweighted coverage of the window's modes after N draws, each optimised for E steps (E = the
  depths written by ``protocol_refine``; E = 0 is raw), as ``protocol_surface<tag>.csv`` and ``protocol_surface<tag>.png``;
- coverage against cumulative energy calls, one curve per depth and the best depth at each call count
  (``protocol_effort<tag>.png``), and against draws (``protocol_draws<tag>.png``);
- ``protocol_topline<tag>.csv``: raw coverage, reach (coverage at the deepest depth over all draws) over all modes and
  over the modes the source's cell sizes can represent (a mode with p molecules per primitive cell is representable
  when some draw's cell holds a multiple of p), calls to half coverage, clash rates, dropped modes (found at the deepest
  depth by another source, never by this one), and the effective number of modes among
  its hits (1 / sum of squared hit shares, each finding draw assigned to its nearest mode) beside the reference's
  Boltzmann effective number;
- ``protocol_ledger<tag>.csv``: draws, legit, rebuilt, and energy calls to each depth;
- ``protocol_modes<tag>.csv`` and ``.png``: every window mode (lowest first) with, per source, the draws that found
  it at the deepest depth and raw;
- ``protocol_effort<tag>.csv``: per source, the best-depth coverage (window modes and Boltzmann mass) at fixed
  cumulative call counts (``EFFORT_GRID``), for averaging over molecules.

Space-group views: ``--groups G`` keeps only the reference minima Day found in the groups G (``restrict``), the
landscape a sampler confined to G is compared on. ``--inside G`` keeps every minimum and adds, per source, the reach on
the window modes inside G (a member in G) and outside it, and the share of its window hits whose nearest mode lies
outside G: how much a sampler not confined to G finds beyond it.

usage:
    python -m eval.day_bench.protocol_report SCORE_NPZ OUT_DIR LABEL=DIR[+DIR...] [...] (--tolerance D | --calibration
        CSV --level 15/20) [--clash 0.75] [--window 8] [--orders 200] [--energy exp6] [--groups G | --inside G]
"""
import argparse
import csv
import os

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

KT = 0.0083144626 * 300  # kJ/mol
#: categorical colours in their fixed order (the dataviz reference palette, light surface; this order passes the
#: adjacent-pair colour-vision and normal-vision checks of its validator; four slots are under 3:1 contrast, so every
#: figure names its series in text as well)
PALETTE = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647')
#: a fixed slot per sampler, so a sampler keeps its colour in every figure: ours first (any arm of our model, by
#: its label's prefix), then the published generators; random search is neutral grey, outside the palette
SLOT = {'clari-m': 1, 'mcf': 2, 'molcrystalflow': 2, 'clari-h': 3, 'crystaf': 4, 'packora': 5, 'sala': 6,
        'packflow': 7}
#: every sampler of the small-tier benchmark, score label -> display name, in report order (ours, the random baselines,
#: the published generators). The report data modules loop over this and skip a sampler a molecule has no scores for.
SAMPLER_NAMES = {'long_ctl': 'MXtalGFlow', 'random': 'random search, four groups',
                 'random_all': 'random search, all groups', 'packflow': 'PackFlow', 'clari-m': 'Clari-M',
                 'clari-h': 'Clari-H', 'crystaf': 'CrystAF-UMA', 'packora': 'Packora-L', 'sala': 'SALA',
                 'mcf': 'MolCrystalFlow', 'oxtal': 'OXtal'}
OURS = ('long_', 'pv_', 'ours', 'mle', 'tb')
NEUTRAL = {'random': '#8a8a8a', 'pyxtal': '#5c5c5c'}


def colours(labels):
    """{label: colour}: grey for the random baselines, the first palette slot for the first arm of our model, a
    sampler's fixed SLOT otherwise, and for anything else (a second arm of ours, an unknown source) the next palette
    colour not already in use, in the order given."""
    out = {}
    for lab in labels:
        key = lab.lower()
        if key in NEUTRAL:
            out[lab] = NEUTRAL[key]
        elif key in SLOT and PALETTE[SLOT[key]] not in out.values():
            out[lab] = PALETTE[SLOT[key]]
        elif key.startswith(OURS) and PALETTE[0] not in out.values():
            out[lab] = PALETTE[0]
    free = [c for c in PALETTE if c not in out.values()]
    for lab in labels:
        if lab not in out:
            out[lab] = free.pop(0) if free else INK
    return out
INK, GRID = '#1f2328', '#c8ccd1'
N_GRID = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
#: cumulative energy-and-gradient calls at which ``protocol_effort<tag>.csv`` records the best-depth coverage
EFFORT_GRID = np.unique(np.round(np.geomspace(10, 1e7, 61)))


def modes(D_ref, tol):
    """Mode label per reference minimum: complete linkage on the minima's distances, cut at ``tol``."""
    if len(D_ref) == 1:
        return np.zeros(1, dtype=int)
    D = np.maximum(D_ref, D_ref.T)
    np.fill_diagonal(D, 0.0)
    return fcluster(linkage(squareform(D, checks=False), method='complete'), t=tol, criterion='distance') - 1


def restrict(z, groups):
    """``z`` with only the reference minima whose Day space group is in ``groups``: the per-minimum arrays, ``D_ref``
    and the reference columns of ``D``."""
    keep = np.isin(z['ref_sg'], list(groups))
    out = dict(z)
    for k, v in z.items():
        if (k.startswith('ref_') or k == 'D_ref') and len(v) == len(keep):
            out[k] = v[keep]
    out['D_ref'] = out['D_ref'][:, keep]
    out['D'] = z['D'][:, keep]
    return out


def modes_inside(z, lab_of, groups):
    """Bool per mode: some member's Day space group is in ``groups``."""
    n = lab_of.max() + 1
    inside = np.isin(z['ref_sg'], list(groups))
    return np.array([inside[lab_of == m].any() for m in range(n)])


def mode_table(z, lab_of, window):
    """Per mode: FIT+DMA and corrected energy (lowest member, kJ/mol above the landscape's lowest; NaN when no member
    is corrected), in-window flag, Boltzmann weight (300 K, corrected energy where present), molecules per primitive
    cell (smallest member's)."""
    n = lab_of.max() + 1
    fit, cor, zp = z['ref_fitdma_rel'], z['ref_corrected_rel'], z['ref_zprim']
    out = dict(fitdma=np.empty(n), corrected=np.empty(n), zprim=np.empty(n, dtype=int), weight=np.empty(n))
    for m in range(n):
        k = lab_of == m
        out['fitdma'][m] = fit[k].min()
        c = cor[k][np.isfinite(cor[k])]
        out['corrected'][m] = c.min() if len(c) else np.nan
        out['zprim'][m] = zp[k].min()
        e = np.where(np.isfinite(cor[k]), cor[k], fit[k])
        out['weight'][m] = np.exp(-e / KT).sum()
    out['in_window'] = (out['fitdma'] <= window) & (~np.isfinite(out['corrected']) | (out['corrected'] <= window))
    out['fitdma_only'] = out['in_window'] & ~np.isfinite(out['corrected'])
    return out


def representable(zprim, cell_sizes):
    """Bool per mode: some draw's cell holds a whole multiple of the mode's molecules per primitive cell."""
    return np.array([any(z % p == 0 for z in cell_sizes) for p in zprim], dtype=bool)


def draw_costs(rows, depths):
    """{depth: calls per draw}: min(steps, k) for a rebuilt draw, 0 otherwise."""
    st = np.array([int(r['steps']) if r['rebuilt'] == 'True' and r.get('steps', '') != '' else 0 for r in rows])
    return {k: np.minimum(st, k) for k in depths}


def found_matrices(z, rows, folders, lab, tol, lab_of, clash, depths):
    """{depth: bool [draws, modes]} and {depth: int [draws]} (the nearest found mode, -1 for none) for one source."""
    idx = {(f, fl, int(k)): i for i, (f, fl, k) in enumerate(zip(z['folder'], z['fname'], z['depth'])) if
           z['label'][i] == lab}
    n_modes = lab_of.max() + 1
    F, nearest = {}, {}
    for k in depths:
        Fk = np.zeros((len(rows), n_modes), dtype=bool)
        nk = np.full(len(rows), -1)
        for d, (folder, r) in enumerate(zip(folders, rows)):
            i = idx.get((folder, r['file'], k))
            if i is None or r['legit'] != 'True' or r['rebuilt'] != 'True':
                continue
            if f'ov_{k}' not in r:
                raise KeyError(f'{folder}/{r["file"]}: no ov_{k} column; rerun protocol_refine (overlap per depth)')
            if float(r[f'ov_{k}']) < clash:
                continue
            row = z['D'][i]
            near = row <= tol
            Fk[d, np.unique(lab_of[near])] = True
            if near.any():
                nk[d] = lab_of[np.argmin(row)]
        F[k], nearest[k] = Fk, nk
    return F, nearest


def orders_of(n, orders, rng):
    return [rng.permutation(n) for _ in range(orders)]


def coverage_runs(Fk, score, perms):
    """[orders, draws] coverage after each prefix of each order."""
    return np.stack([np.maximum.accumulate(Fk[p], axis=0) @ score for p in perms])


def at_calls(cov, cost, perms, grid):
    """[orders, len(grid)] coverage once cumulative calls reach each grid value (0 before the first draw)."""
    out = np.zeros((len(perms), len(grid)))
    for o, p in enumerate(perms):
        calls = np.cumsum(cost[p])
        i = np.searchsorted(calls, grid, side='right') - 1
        out[o] = np.where(i >= 0, cov[o][np.clip(i, 0, None)], 0.0)
    return out


def surface(runs, depths, n):
    """Median coverage [depths, N] at the draw counts of ``N_GRID`` up to ``n``."""
    ns = [m for m in N_GRID if m <= n] + ([n] if n not in N_GRID else [])
    return ns, np.array([[np.median(runs[k][:, m - 1]) for m in ns] for k in depths])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('score_npz')
    ap.add_argument('out_dir')
    ap.add_argument('sources', nargs='+')
    ap.add_argument('--tolerance', type=float)
    ap.add_argument('--calibration')
    ap.add_argument('--level', default='15/20')
    ap.add_argument('--clash', type=float, default=0.75,
                    help='severe below this smallest intermolecular heavy-atom distance / Bondi radii sum')
    ap.add_argument('--window', type=float, default=8.0)
    ap.add_argument('--orders', type=int, default=200)
    ap.add_argument('--energy', default='exp6')
    ap.add_argument('--groups', default=None, help='keep only the reference minima in these space groups, e.g. 2,14')
    ap.add_argument('--inside', default=None, help='report reach and hits inside / outside these space groups')
    a = ap.parse_args()
    if a.tolerance is None:
        cal = {r['level']: r for r in csv.DictReader(open(a.calibration))}
        if a.level not in cal:
            raise SystemExit(f'{a.calibration}: no level {a.level} (levels: {", ".join(cal)})')
        tol, tag = float(cal[a.level]['tolerance'] or 'nan'), '_' + a.level.replace('/', 'of')
        basis = f'COMPACK {a.level} at P 0.9'
        source = f'{a.calibration} level {a.level} (a calibration that failed to fit)'
    else:
        tol, tag, basis = a.tolerance, f'_tol{a.tolerance:g}', 'set by hand'
        source = '--tolerance'
    if not np.isfinite(tol) or tol <= 0:
        raise SystemExit(f'{source}: identity tolerance {tol} is not a positive finite RDF distance; no report written')
    z = {k: v for k, v in np.load(a.score_npz).items()}
    for k in ('label', 'folder', 'fname'):
        z[k] = z[k].astype(str)
    if 'drop_count' in z:  # protocol_score left these structures out: each finds nothing / is absent
        print(f'rebuild check ({a.score_npz}): {int((z["dropped_kind"].astype(str) == "ref").sum())} reference minima '
              f'and {int(z["drop_count"].sum())} of {int(z["drop_count_of"].sum())} sample structures left out of the '
              f'scored set', flush=True)
    if a.groups and a.inside:
        raise SystemExit('--groups and --inside are two views; give one')
    if a.groups:
        n_all = len(z['ref_sg'])
        z = restrict(z, [int(g) for g in a.groups.split(',')])
        print(f'space groups {a.groups}: {len(z["ref_sg"])} of {n_all} reference minima kept', flush=True)
    depths = sorted(set(int(k) for k in z['depth']))
    deep = max(depths)

    lab_of = modes(z['D_ref'], tol)
    mt = mode_table(z, lab_of, a.window)
    win = mt['in_window']
    inside = modes_inside(z, lab_of, [int(g) for g in a.inside.split(',')]) if a.inside else None
    score_win = win / win.sum()
    score_mass = mt['weight'] / mt['weight'].sum()
    w_win = mt['weight'][win] / mt['weight'][win].sum()
    neff_ref = 1.0 / (w_win ** 2).sum()
    print(f'identity tolerance {tol:.4f} ({basis}); {len(lab_of)} reference minima -> {len(mt["weight"])} modes '
          f'(complete linkage); {win.sum()} within {a.window:g} kJ/mol under both Day rankings '
          f'({mt["fitdma_only"].sum()} by FIT+DMA alone, no correction), holding {score_mass[win].sum():.0%} of the '
          f'Boltzmann weight (300 K); reference effective number of modes in the window {neff_ref:.1f}', flush=True)

    rng = np.random.default_rng(0)
    res, found_deep, info, hits_of = {}, {}, {}, {}
    for spec in a.sources:
        lab, dirs = spec.split('=', 1)
        rows, folders = [], []
        for d in dirs.split('+'):
            rr = list(csv.DictReader(open(os.path.join(d, f'refine_{a.energy}.csv'))))
            rows += rr
            folders += [os.path.basename(os.path.normpath(d))] * len(rr)
        F, nearest = found_matrices(z, rows, folders, lab, tol, lab_of, a.clash, depths)
        cost = draw_costs(rows, depths)
        perms = orders_of(len(rows), a.orders, rng)
        runs = {k: (coverage_runs(F[k], score_win, perms), coverage_runs(F[k], score_mass, perms)) for k in depths}
        res[lab] = dict(runs=runs, cost=cost, perms=perms, n=len(rows))
        found_deep[lab] = F[deep].any(0)
        hits_of[lab] = (F[deep].sum(0), F[0].sum(0))
        info[lab] = dict(rows=rows, nearest=nearest[deep], zs={int(r['z']) for r in rows if r.get('z', '') != ''})

    union = np.zeros_like(win)
    for f in found_deep.values():
        union |= f
    top, ledger = [], []
    e_ref = float(np.min(z['ref_e']))  # the lowest reference minimum under the benchmark energy, per molecule
    for lab, r in res.items():
        rows, n = info[lab]['rows'], r['n']
        ok = [x for x in rows if x['legit'] == 'True' and x['rebuilt'] == 'True']
        reach_mask = win & representable(mt['zprim'], info[lab]['zs'])
        cov_deep = found_deep[lab]
        total = int(r['cost'][deep].sum())
        grid = np.unique(np.geomspace(1, max(1, total), 400).round())
        env = envelope(r, depths, grid, 0)
        half = grid[np.argmax(env >= 0.5)] if (env >= 0.5).any() else np.inf
        hits = info[lab]['nearest']
        hits = hits[(hits >= 0) & win[np.clip(hits, 0, None)]]
        share = np.bincount(hits, minlength=len(win))[win] / max(1, len(hits))
        top.append({
            'source': lab, 'draws': n,
            'legit (%)': 100 * sum(x['legit'] == 'True' for x in rows) / n,
            'rebuilt (% of legit)': 100 * len(ok) / max(1, sum(x['legit'] == 'True' for x in rows)),
            'clash raw (% of rebuilt)': 100 * np.mean([float(x['ov_0']) < a.clash for x in ok]) if ok else np.nan,
            f'clash at {deep} steps (% of rebuilt)': 100 * np.mean([float(x[f'ov_{deep}']) < a.clash for x in ok])
            if ok else np.nan,
            'raw coverage (% of window modes)': 100 * np.median(r['runs'][0][0][:, -1]),
            f'reach at {deep} steps (% of window modes)': 100 * np.median(r['runs'][deep][0][:, -1]),
            'reachable window modes (count)': int(reach_mask.sum()),
            f'reach at {deep} steps (% of reachable)': 100 * (cov_deep & reach_mask).sum() / max(1, reach_mask.sum()),
            'calls to half the window modes': half,
            f'calls to {deep} steps, all draws': total,
            f'dropped (window modes others found, this source never)': int((union & win & ~cov_deep).sum()),
            'effective modes among hits': 1.0 / (share ** 2).sum() if share.sum() > 0 else 0.0,
            'reference effective modes (Boltzmann)': neff_ref,
            'median raw energy (above lowest reference minimum)': float(np.median([float(x['e_0']) for x in ok]) - e_ref)
            if ok else np.nan,
            'raw within 10 of lowest reference minimum (%)': 100 * np.mean([float(x['e_0']) - e_ref <= 10 for x in ok])
            if ok else np.nan,
            f'median energy at {deep} steps (above lowest reference minimum)':
            float(np.median([float(x[f'e_{deep}']) for x in ok]) - e_ref) if ok else np.nan,
            'raw mass (% Boltzmann)': 100 * np.median(r['runs'][0][1][:, -1]),
            f'mass at {deep} steps (% Boltzmann)': 100 * np.median(r['runs'][deep][1][:, -1]),
            **({} if inside is None else {
                f'reach at {deep} steps, window modes in {a.inside} (%)':
                100 * (cov_deep & win & inside).sum() / max(1, (win & inside).sum()),
                f'reach at {deep} steps, window modes outside {a.inside} (%)':
                100 * (cov_deep & win & ~inside).sum() / max(1, (win & ~inside).sum()),
                f'window hits outside {a.inside} (% of hits)': 100 * np.mean(~inside[hits]) if len(hits) else np.nan})})
        ledger.append({'source': lab, 'draws': n, 'legit': sum(x['legit'] == 'True' for x in rows),
                       'rebuilt': len(ok), **{f'calls to depth {k}': int(r['cost'][k].sum()) for k in depths},
                       'median FIRE steps (rebuilt)': float(np.median([int(x['steps']) for x in ok])) if ok else np.nan})
    os.makedirs(a.out_dir, exist_ok=True)
    for name, table in (('topline', top), ('ledger', ledger)):
        with open(os.path.join(a.out_dir, f'protocol_{name}{tag}.csv'), 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=list(table[0]))
            wr.writeheader()
            wr.writerows(table)
    with open(os.path.join(a.out_dir, f'protocol_surface{tag}.csv'), 'w', newline='') as fh:
        wr = csv.writer(fh)
        for lab, r in res.items():
            ns, S = surface({k: v[0] for k, v in r['runs'].items()}, depths, r['n'])
            wr.writerow([f'{lab}: rows E (optimisation steps per draw), columns N (draws)'] + ns)
            for k, row in zip(depths, S):
                wr.writerow([k] + [f'{v:.4f}' for v in row])
    with open(os.path.join(a.out_dir, f'protocol_effort{tag}.csv'), 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['source', 'share', 'raw (no calls)'] + [f'{int(g)}' for g in EFFORT_GRID])
        for lab, r in res.items():
            for q, name in enumerate(('window modes', 'Boltzmann mass')):
                wr.writerow([lab, name, f'{np.median(r["runs"][0][q][:, -1]):.4f}']
                            + [f'{v:.4f}' for v in envelope(r, depths, EFFORT_GRID, q)])
    print(f'topline: identity tolerance {tol:.4f} ({basis}); severe = van der Waals overlap below {a.clash:g}; '
          f'coverage = share of the {win.sum()} window modes found, medians over {a.orders} orders of the draws:')
    for t in top:
        print('  ' + '; '.join(f'{k} {v:.0f}' if isinstance(v, float) and np.isfinite(v) and v > 100 else
                               f'{k} {v:.1f}' if isinstance(v, float) else f'{k} {v}' for k, v in t.items()))
    title = (f'identity: RDF within {tol:.3f} ({basis}); found = legit, no van der Waals overlap below {a.clash:g}, '
             f'within tolerance;\n{win.sum()} modes within {a.window:g} kJ/mol of Day\'s lowest under FIT+DMA and the '
             f'Delta-ML correction; Boltzmann mass over all {len(win)} modes at 300 K')
    draw_surface(os.path.join(a.out_dir, f'protocol_surface{tag}.png'), res, depths, title, a.orders)
    draw_draws(os.path.join(a.out_dir, f'protocol_draws{tag}.png'), res, depths, title, a.orders)
    draw_effort(os.path.join(a.out_dir, f'protocol_effort{tag}.png'), res, depths, title, a.orders)
    e_mode = np.where(np.isfinite(mt['corrected']), mt['corrected'], mt['fitdma'])
    wmodes = np.nonzero(win)[0][np.argsort(e_mode[win])]
    with open(os.path.join(a.out_dir, f'protocol_modes{tag}.csv'), 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['mode', 'energy (kJ/mol above Day lowest; corrected, FIT+DMA where none)', 'molecules per primitive cell',
                     'in the --inside groups'] + [f'{lab}: draws finding it at {deep} steps' for lab in res]
                    + [f'{lab}: raw draws finding it' for lab in res])
        for mo in wmodes:
            wr.writerow([int(mo), f'{e_mode[mo]:.2f}', int(mt['zprim'][mo]), '' if inside is None else bool(inside[mo])]
                        + [int(hits_of[lab][0][mo]) for lab in res] + [int(hits_of[lab][1][mo]) for lab in res])
    draw_modes(os.path.join(a.out_dir, f'protocol_modes{tag}.png'), hits_of, wmodes, e_mode, inside, deep, title)


def draw_modes(path, hits_of, wmodes, e_mode, inside, deep, title):
    """Window modes (rows, lowest energy at top) against sources (columns): each cell the number of a source's draws
    that found the mode after up to ``deep`` steps, a ring where some raw draw already lay on it; with ``inside``, a
    marker for the modes outside those groups."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    labs = list(hits_of)
    if not len(wmodes) or not labs:
        return
    H = np.array([[hits_of[lab][0][mo] for lab in labs] for mo in wmodes], dtype=float)
    R = np.array([[hits_of[lab][1][mo] for lab in labs] for mo in wmodes])
    cmap = LinearSegmentedColormap.from_list('blue', ['#cce3fd', '#519ced', '#1b64be', '#0e3d7e'])
    h = max(2.5, 0.16 * len(wmodes) + 1.6)
    fig, ax = plt.subplots(figsize=(max(6.5, 2.6 + 0.75 * len(labs)), h), dpi=160)
    Hm = np.ma.masked_less(H, 1)
    im = ax.imshow(Hm, cmap=cmap, norm=LogNorm(vmin=1, vmax=max(2, H.max())), aspect='auto', interpolation='none')
    ax.set_facecolor('#f4f4f4')
    for x in np.arange(-0.5, len(labs), 1.0):  # white gaps between cells
        ax.axvline(x, color='white', lw=2)
    for y in np.arange(-0.5, len(wmodes), 1.0):
        ax.axhline(y, color='white', lw=1)
    yy, xx = np.nonzero(R > 0)
    ax.scatter(xx, yy, s=14, facecolors='none', edgecolors=INK, linewidths=0.7)
    ax.set_xticks(range(len(labs)), labs, fontsize=7.5, rotation=30, ha='right')
    ylab = [f'{e_mode[mo]:+.1f}' + ('  (other group)' if inside is not None and not inside[mo] else '') for mo in wmodes]
    ax.set_yticks(range(len(wmodes)), ylab, fontsize=6 if len(wmodes) > 40 else 7)
    ax.tick_params(length=0, colors=INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    from matplotlib.ticker import FixedLocator, FuncFormatter
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    top = max(2, int(H.max()))
    cb.ax.yaxis.set_major_locator(FixedLocator([v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500) if v <= top]))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0f}'))
    cb.ax.yaxis.set_minor_locator(FixedLocator([]))
    cb.ax.tick_params(labelsize=7)
    cb.set_label(f'draws finding the mode at {deep} steps (log)', fontsize=7.5)
    ax.set_ylabel('window modes, Day energy above Day\'s lowest (kJ/mol)', fontsize=7.5)
    ax.set_title(f'Which window modes each source finds\ngrey = never found at {deep} steps; ring = some raw draw '
                 f'already on it', fontsize=8, loc='left', color=INK)
    fig.text(0.01, 0.005, title, fontsize=5.5, color=INK, ha='left', va='bottom', wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, facecolor='white')
    plt.close(fig)
    print(f'figure: {path}')


def envelope(r, depths, grid, q):
    """Best median coverage over depths once cumulative calls reach each ``grid`` value; raw coverage of all draws
    costs no calls."""
    best = np.full(len(grid), np.median(r['runs'][0][q][:, -1]))
    for k in depths[1:]:
        best = np.maximum(best, np.median(at_calls(r['runs'][k][q], r['cost'][k], r['perms'], grid), 0))
    return best


def draw_surface(path, res, depths, title, orders):
    COLOURS = colours(list(res))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(res), figsize=(4.4 * len(res) + 0.8, 3.8), dpi=160, squeeze=False)
    for c, (lab, r) in enumerate(res.items()):
        ax = axes[0, c]
        ns, S = surface({k: v[0] for k, v in r['runs'].items()}, depths, r['n'])
        im = ax.imshow(S, origin='lower', aspect='auto', vmin=0, vmax=1, cmap='Blues')
        for i in range(len(depths)):
            for j in range(len(ns)):
                ax.text(j, i, f'{S[i, j]:.2f}', ha='center', va='center', fontsize=6,
                        color='white' if S[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(ns)), [str(m) for m in ns], fontsize=7)
        ax.set_yticks(range(len(depths)), [str(k) for k in depths], fontsize=7)
        ax.set_xlabel('N: draws', fontsize=8)
        if c == 0:
            ax.set_ylabel('E: optimisation steps per draw (0 = raw)', fontsize=8)
        ax.set_title(lab, fontsize=10, loc='left', color=INK)
    fig.colorbar(im, ax=axes[0, :].tolist(), fraction=0.02, label='window modes found (share)')
    fig.suptitle(f'coverage surface C(E, N); medians over {orders} random orders of the draws\n{title}', fontsize=7.5,
                 x=0.01, y=1.1, ha='left')
    fig.savefig(path, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print(f'figure: {path}')


def draw_draws(path, res, depths, title, orders):
    COLOURS = colours(list(res))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap('Blues')
    shade = {k: cmap(0.3 + 0.7 * i / max(1, len(depths) - 1)) for i, k in enumerate(depths)}
    fig, axes = plt.subplots(2, len(res), figsize=(4.6 * len(res), 7.4), dpi=160, squeeze=False)
    for c, (lab, r) in enumerate(res.items()):
        for q, name in ((0, 'window modes found (share)'), (1, 'Boltzmann mass found (share)')):
            ax = axes[q, c]
            for k in depths:
                y = r['runs'][k][q]
                x = np.arange(1, y.shape[1] + 1)
                ax.fill_between(x, np.percentile(y, 10, 0), np.percentile(y, 90, 0), color=shade[k], alpha=0.15, lw=0)
                ax.plot(x, np.median(y, 0), color=shade[k], lw=1.6, label='raw' if k == 0 else f'{k} steps')
            ax.set_xscale('log')
            ax.set_ylim(0, 1)
            ax.grid(color=GRID, lw=0.5)
            ax.tick_params(labelsize=7.5)
            ax.set_xlabel('draws (raw samples, log scale)', fontsize=8)
            if c == 0:
                ax.set_ylabel(name, fontsize=8.5)
            if q == 0:
                ax.set_title(lab, fontsize=10, loc='left', color=INK)
            if q == 0 and c == 0:
                ax.legend(title='optimisation depth', fontsize=7, title_fontsize=7.5, loc='upper left')
    fig.suptitle(f'coverage against draws at each optimisation depth; medians over {orders} random orders of the draws, '
                 f'bands 10-90%\n{title}', fontsize=8, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, facecolor='white')
    plt.close(fig)
    print(f'figure: {path}')


def draw_effort(path, res, depths, title, orders):
    COLOURS = colours(list(res))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)
    total = max(int(r['cost'][max(depths)].sum()) for r in res.values())
    grid = np.unique(np.geomspace(1, max(1, total), 300).round())
    for q, (ax, name) in enumerate(zip(axes, ('window modes found (share)', 'Boltzmann mass found (share)'))):
        for lab, r in res.items():
            col = COLOURS[lab]
            for k in depths[1:]:
                ax.plot(grid, np.median(at_calls(r['runs'][k][q], r['cost'][k], r['perms'], grid), 0), color=col,
                        lw=0.7, alpha=0.3)
            ax.plot(grid, envelope(r, depths, grid, q), color=col, lw=2.0,
                    label=f'{lab}: best depth at each call count (raw, all draws: '
                          f'{np.median(r["runs"][0][q][:, -1]):.2f})')
        ax.set_xscale('log')
        ax.set_ylim(0, 1)
        ax.grid(color=GRID, lw=0.5)
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel('energy-and-gradient calls, cumulative over draws (each draw min(steps, depth); log scale)',
                      fontsize=8)
        ax.set_ylabel(name, fontsize=8.5)
        ax.legend(fontsize=7, loc='upper left')
    fig.suptitle(f'coverage against optimisation effort; thin lines: one depth each, thick: the best depth at each '
                 f'call count; medians over {orders} random orders of the draws\n{title}', fontsize=8, x=0.01,
                 ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, facecolor='white')
    plt.close(fig)
    print(f'figure: {path}')


if __name__ == '__main__':
    main()
