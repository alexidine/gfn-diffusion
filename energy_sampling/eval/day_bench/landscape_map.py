"""Structure maps and potential-independent readouts for the Day benchmark panel.

``features`` (one molecule; GPU): every structure of the molecule -- Day's minima as Day gave them (depth 0 of the
reference folder: Day's geometry with the constant conformer, before any exp-6 step), the same minima relaxed under the
benchmark energy (the deepest depth, which define the modes), and every source's draws raw (depth 0) and relaxed (the
deepest depth) -- rebuilt as ``protocol_score`` rebuilds them and given envwise RDFs in one ``rdf_embed.rdfs`` call.
``crystal_rdf.compute_rdf_distance`` is the mean over active channels of the per-channel earth mover's distance, and a
1-D earth mover's distance is the L1 distance between cumulative distributions times the bin width; so the feature of a
structure is its per-channel normalised cumulative RDF times bin width / channels, flattened, and the Manhattan
distance between two features is the benchmark distance wherever both structures have every channel active (checked on
a sample of pairs and printed). Writes ``OUT_DIR/<mol>_map.npz``: a 2-D UMAP of the features (Manhattan metric), the
structure table, the features themselves (``feat``; Manhattan distance between two rows = the benchmark distance), and
the distance from every raw draw to every Day minimum as Day gave it (``D_raw_day``). ``--sources a,b`` keeps only
those sources' draws (default: every ``*_refined`` folder of the molecule).

``report`` (the panel; CPU): from each molecule's map file (``--map_dir``, default OUT_DIR), ``score_all.npz`` and
calibration, with the reference (modes, window) restricted to ``--groups`` (default ``all``: every Day group, the
benchmark's headline view, owner 2026-12-16; ``2,14,19,61`` = the four groups our models express, the development view),
- the space group each relaxed draw lands in (spglib on the deepest-depth structure, ``--symprec``) and the share in
  the four groups our models express (``GROUPS``, whatever ``--groups`` is);
- reach counting only draws that land in the four groups, and reach at a fixed number N of such draws (median over
  random orders), so a sampler that spends draws elsewhere is compared at an equal in-group budget;
- energy-free raw coverage: the share of window modes with a raw draw within r x the identity tolerance of some member
  as Day gave it, for several r, and each raw draw's distance to its nearest Day minimum in tolerance units -- no
  benchmark-energy step anywhere;
- the map points (CSV) for the results page and one PNG per molecule.

usage:
    python -m eval.day_bench.landscape_map features PILOT MOL OUT_DIR [--device cuda] [--energy exp6_tuned]
        [--sources a,b]
    python -m eval.day_bench.landscape_map report PILOT OUT_DIR [--mols ...] [--groups all|2,14,19,61] [--symprec 0.5]
        [--map_dir DIR] [--cal_root DIR]
"""
import argparse
import csv
import glob
import os
import re
import time
import warnings

import numpy as np

GROUPS = (2, 14, 19, 61)
RADII = (1.0, 1.5, 2.0, 3.0)
N_MATCH = (50, 100, 200)
TAG = '_15of20'


def sources_of(pilot, mol, energy):
    """{label: refined folder} for every source of ``mol`` with a refine CSV (smoke folders excluded)."""
    out = {}
    for d in sorted(glob.glob(os.path.join(pilot, mol, '*_refined'))):
        lab = os.path.basename(d)[:-len('_refined')]
        if 'smoke' in lab or not os.path.exists(os.path.join(d, f'refine_{energy}.csv')):
            continue
        out[lab] = d
    return out


def deepest(folder):
    return max(int(re.search(r'depth_(\d+)', p).group(1)) for p in glob.glob(os.path.join(folder, 'depth_*')))


def cdf_features(rdf, bins):
    """[n, channels * bins] float32: per-channel normalised cumulative RDF times bin width / channels, and the
    [n, channels] active mask (``compute_rdf_distance``'s rule: unnormalised channel sum above 1e-12)."""
    import torch
    active = rdf.sum(-1) > 1e-12
    p = rdf / (rdf.sum(-1, keepdim=True) + 1e-10)
    dr = float(bins[1] - bins[0])
    f = torch.cumsum(p, -1) * dr / rdf.shape[1]
    return f.reshape(len(f), -1).float().numpy(), active.numpy()


def features(a):
    import torch
    from ase.io import read
    from ccdc import io as ccdc_io
    from eval.day_bench.day_landscape import load_reference
    from eval.day_bench.p1_relax import p1_crystal
    from eval.day_bench.rdf_embed import rdfs
    from mxtaltools.analysis.crystal_rdf import compute_rdf_distance
    torch.set_num_threads(2)
    if str(a.device).startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(0.3)
    ref_dir = os.path.join(a.pilot, a.mol, 'ref_all')
    conformer = open(os.path.join(ref_dir, 'conformer.txt')).read().strip()
    ref = load_reference(a.mol.upper(), conformer, ccdc_io.EntryReader('CSD'))
    rebuilt = [r['file'] for r in csv.DictReader(open(os.path.join(ref_dir, f'refine_{a.energy}.csv')))
               if r['rebuilt'] == 'True']
    deep_ref = deepest(ref_dir)
    entries = [dict(kind='day', label='Day', depth=0, file=f, path=os.path.join(ref_dir, 'depth_0', f)) for f in rebuilt]
    entries += [dict(kind='ref', label='Day', depth=deep_ref, file=f, path=os.path.join(ref_dir, f'depth_{deep_ref}', f))
                for f in rebuilt]
    keep = set(a.sources.split(',')) if a.sources else None
    for lab, d in sources_of(a.pilot, a.mol, a.energy).items():
        if keep is not None and lab not in keep:
            continue
        k = deepest(d)
        for depth, kind in ((0, 'raw'), (k, 'relaxed')):
            for p in sorted(glob.glob(os.path.join(d, f'depth_{depth}', '*.extxyz'))):
                entries.append(dict(kind=kind, label=lab, depth=depth, file=os.path.basename(p), path=p))
    t0 = time.time()
    crystals = []
    for e in entries:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            c, why = p1_crystal(read(e['path']), ref, identifier=e['file'])
        assert c is not None, f'{e["path"]}: {why}'
        crystals.append(c)
    print(f'{a.mol}: {len(entries)} structures rebuilt in {time.time() - t0:.0f} s', flush=True)
    rdf, bins = rdfs(crystals, device=a.device, chunk=32 if str(a.device).startswith('cuda') else 4)
    assert torch.isfinite(rdf).all(), 'non-finite RDF'
    feat, active = cdf_features(rdf, bins)
    print(f'{a.mol}: features {feat.shape} in {time.time() - t0:.0f} s; structures with an inactive channel: '
          f'{int((~active.all(1)).sum())}', flush=True)

    kind = np.array([e['kind'] for e in entries])
    # check: Manhattan distance between features against the benchmark distance, on random pairs
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(entries), 400), rng.integers(0, len(entries), 400)
    exact = compute_rdf_distance(rdf[i], rdf[j], bins).numpy()
    l1 = np.abs(feat[i] - feat[j]).sum(1)
    both = active[i].all(1) & active[j].all(1)
    print(f'{a.mol}: feature L1 vs benchmark distance on {both.sum()} pairs with all channels active: largest '
          f'relative difference {np.max(np.abs(l1[both] - exact[both]) / np.maximum(exact[both], 1e-9)):.2e}',
          flush=True)

    day, raw = np.where(kind == 'day')[0], np.where(kind == 'raw')[0]
    dev = a.device if str(a.device).startswith('cuda') else 'cpu'
    r_day, b = rdf[day].to(dev), bins.to(dev)
    D_raw_day = np.empty((len(raw), len(day)), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(raw), 64):
            blk = rdf[raw[s:s + 64]].to(dev)
            D_raw_day[s:s + len(blk)] = compute_rdf_distance(blk[:, None], r_day[None], b).cpu().numpy()
        # each Day minimum against its own exp-6-relaxed version (same file order in both blocks)
        D_day_ref = compute_rdf_distance(rdf[day].to(dev), rdf[kind == 'ref'].to(dev), b).cpu().numpy()
    print(f'{a.mol}: raw-to-Day distances {D_raw_day.shape} in {time.time() - t0:.0f} s', flush=True)

    import umap
    xy = umap.UMAP(n_neighbors=30, min_dist=0.15, metric='manhattan', random_state=0).fit_transform(feat)
    print(f'{a.mol}: UMAP in {time.time() - t0:.0f} s', flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(a.out_dir, f'{a.mol}_map.npz'), xy=xy.astype(np.float32), kind=kind,
                        label=np.array([e['label'] for e in entries]), depth=np.array([e['depth'] for e in entries]),
                        fname=np.array([e['file'] for e in entries]), path=np.array([e['path'] for e in entries]),
                        all_active=active.all(1), D_raw_day=D_raw_day, D_day_ref=D_day_ref, feat=feat)
    print(f'{a.mol}: wrote {a.out_dir}/{a.mol}_map.npz', flush=True)


def landed_group(path, symprec):
    import spglib
    from ase.io import read
    at = read(path)
    try:
        ds = spglib.get_symmetry_dataset((at.cell[:], at.get_scaled_positions(), at.numbers), symprec=symprec,
                                         angle_tolerance=5.0)
    except Exception:
        return 0
    return int(ds.number) if ds is not None else 0


def report(a):
    from eval.day_bench import protocol_report as pr
    ref_groups = None if a.groups == 'all' else [int(g) for g in a.groups.split(',')]
    groups = list(GROUPS)  # landing: the groups our models express
    map_dir = a.map_dir or a.out_dir
    os.makedirs(a.out_dir, exist_ok=True)
    land, matched, radius, nearest = [], [], [], []
    for mol in a.mols.split(','):
        M = {k: v for k, v in np.load(os.path.join(map_dir, f'{mol}_map.npz')).items()}
        z = {k: v for k, v in np.load(os.path.join(a.pilot, mol, 'score_all.npz')).items()}
        for k in ('label', 'folder', 'fname'):
            z[k] = z[k].astype(str)
        cal = {r['level']: r for r in csv.DictReader(open(os.path.join(a.cal_root or a.pilot, mol, 'calibration',
                                                                       'compack_calibration.csv')))}
        tol = float(cal['15/20']['tolerance'])
        keep = np.ones(len(z['ref_sg']), dtype=bool) if ref_groups is None else np.isin(z['ref_sg'], ref_groups)
        z4 = z if ref_groups is None else pr.restrict(z, ref_groups)
        lab_of = pr.modes(z4['D_ref'], tol)
        win = pr.mode_table(z4, lab_of, 8.0)['in_window']
        score = win / win.sum()
        depths = sorted(set(int(k) for k in z['depth']))
        deep = max(depths)
        # the reference files in the map, in score order, to carry mode labels to the map's Day minima
        ref_files = z['ref_file'].astype(str)
        mode_of_file = {f: m for f, m in zip(ref_files[keep], lab_of)}
        sg_of_file = dict(zip(ref_files, z['ref_sg'].tolist()))
        srcs = sources_of(a.pilot, mol, a.energy)
        map_rows = []
        for lab, d in srcs.items():
            rows = list(csv.DictReader(open(os.path.join(d, f'refine_{a.energy}.csv'))))
            folder = os.path.basename(os.path.normpath(d))
            F, _ = pr.found_matrices(z4, rows, [folder] * len(rows), lab, tol, lab_of, 0.75, [0, deep])
            cost = pr.draw_costs(rows, [deep])[deep]
            sg = np.array([landed_group(os.path.join(d, f'depth_{deep}', r['file']), a.symprec)
                           if r['rebuilt'] == 'True' and os.path.exists(os.path.join(d, f'depth_{deep}', r['file']))
                           else 0 for r in rows])
            inside = np.isin(sg, groups)
            Fin = F[deep][inside]
            n_reb = int(sum(r['rebuilt'] == 'True' for r in rows))
            sg0 = np.array([landed_group(os.path.join(d, 'depth_0', r['file']), 0.1)
                            if r['rebuilt'] == 'True' and os.path.exists(os.path.join(d, 'depth_0', r['file']))
                            else 0 for r in rows])
            land.append(dict(sampler=lab, molecule=mol, draws=len(rows), rebuilt=n_reb,
                             start_in=round(100 * float(np.isin(sg0, groups).sum()) / max(1, n_reb), 1),
                             in_groups=int(inside.sum()), share_in=round(100 * float(inside.sum()) / max(1, n_reb), 1),
                             p1=int((sg == 1).sum()), other=int((~inside & (sg > 1)).sum()), undetected=int((sg == 0).sum()),
                             reach_all=round(100 * float(F[deep].any(0) @ score), 1),
                             reach_in_only=round(100 * float(Fin.any(0) @ score), 1) if len(Fin) else 0.0,
                             calls_all=int(cost.sum()), calls_in=int(cost[inside].sum())))
            rng = np.random.default_rng(0)
            for n in N_MATCH:
                if len(Fin) < n:
                    matched.append(dict(sampler=lab, molecule=mol, n=n, reach=''))
                    continue
                cov = [float(Fin[rng.permutation(len(Fin))[:n]].any(0) @ score) for _ in range(200)]
                matched.append(dict(sampler=lab, molecule=mol, n=n, reach=round(100 * float(np.median(cov)), 1)))
            # energy-free raw coverage against Day's minima as Day gave them
            kind, labm, files = M['kind'], M['label'], M['fname']
            raw_idx = np.where((kind == 'raw') & (labm == lab))[0]
            day_idx = np.where(kind == 'day')[0]
            raw_pos = {i: k for k, i in enumerate(np.where(kind == 'raw')[0])}
            Dr = M['D_raw_day'][[raw_pos[i] for i in raw_idx]]
            day_files = files[day_idx]
            day_mode = np.array([mode_of_file.get(f, -1) for f in day_files])
            for rmul in RADII:
                hit = np.zeros(len(win), dtype=bool)
                near = Dr <= rmul * tol
                for m in np.unique(day_mode[near.any(0) & (day_mode >= 0)]):
                    hit[m] = True
                radius.append(dict(sampler=lab, molecule=mol, radius=rmul, coverage=round(100 * float(hit @ score), 1)))
            in_day4 = day_mode >= 0
            dmin = Dr[:, in_day4].min(1) / tol if len(Dr) else np.array([np.nan])
            nearest.append(dict(sampler=lab, molecule=mol, draws=len(Dr), median=round(float(np.median(dmin)), 2),
                                p25=round(float(np.percentile(dmin, 25)), 2), p75=round(float(np.percentile(dmin, 75)), 2),
                                within_1=round(100 * float(np.mean(dmin <= 1)), 1),
                                within_2=round(100 * float(np.mean(dmin <= 2)), 1)))
            # map points of this source
            sel = np.where(labm == lab)[0]
            for i in sel:
                map_rows.append(dict(molecule=mol, sampler=lab, kind=kind[i], x=round(float(M['xy'][i, 0]), 3),
                                     y=round(float(M['xy'][i, 1]), 3), mode=-1, in_window='', in_groups=''))
            # hits per mode by this source (relaxed and raw draws), for shading the Day minima
            M.setdefault('_hits', {})[lab] = (F[deep].sum(0), F[0].sum(0))
        # Day minima (relaxed reference geometry defines the modes) with their mode, window flag and hit counts
        kind, files = M['kind'], M['fname']
        for i in np.where(kind == 'ref')[0]:
            m = mode_of_file.get(files[i], -1)
            row = dict(molecule=mol, sampler='Day', kind='ref', x=round(float(M['xy'][i, 0]), 3),
                       y=round(float(M['xy'][i, 1]), 3), mode=int(m), in_window=bool(m >= 0 and win[m]),
                       in_groups=bool(m >= 0 and sg_of_file.get(files[i]) in groups))
            map_rows.append(row)
        # reference row: how far exp-6 relaxation moves Day's own minima (the --groups minima), in tolerance units -- the
        # distance at which a perfect exp-6 sampler would sit from Day's minima as Day gave them
        day_files = files[kind == 'day']
        sel4 = np.array([mode_of_file.get(f, -1) >= 0 for f in day_files])
        dd = M['D_day_ref']
        shift = (np.diag(dd) if dd.ndim == 2 else dd)[sel4] / tol
        nearest.append(dict(sampler='Day minima relaxed under exp-6', molecule=mol, draws=int(sel4.sum()),
                            median=round(float(np.median(shift)), 2), p25=round(float(np.percentile(shift, 25)), 2),
                            p75=round(float(np.percentile(shift, 75)), 2),
                            within_1=round(100 * float(np.mean(shift <= 1)), 1),
                            within_2=round(100 * float(np.mean(shift <= 2)), 1)))
        hits = []
        for lab, (h_deep, h_raw) in M['_hits'].items():
            for m in np.where(win)[0]:
                hits.append(dict(molecule=mol, sampler=lab, mode=int(m), relaxed=int(h_deep[m]), raw=int(h_raw[m])))
        write(os.path.join(a.out_dir, f'map_{mol}.csv'), map_rows)
        write(os.path.join(a.out_dir, f'hits_{mol}.csv'), hits)
        draw_map(os.path.join(a.out_dir, f'map_{mol}.png'), mol, map_rows, hits)
        print(f'{mol}: done', flush=True)
    write(os.path.join(a.out_dir, 'landing.csv'), land)
    write(os.path.join(a.out_dir, 'matched.csv'), matched)
    write(os.path.join(a.out_dir, 'radius.csv'), radius)
    write(os.path.join(a.out_dir, 'nearest.csv'), nearest)
    panel(a.out_dir, land, matched, radius, nearest)


def panel(out_dir, land, matched, radius, nearest):
    """``panel_landscape.csv`` and ``panel_radius.csv``: per source, medians over a molecule set the compared sources
    share, so no median mixes molecules. Two sets: ``six`` (every molecule; Packora-L, run on fewer, is left out of it)
    and ``packora`` (the molecules Packora-L was run on, every source). Reach at N in-group draws uses, within a set,
    only the molecules where every compared source has at least N in-group draws (MolCrystalFlow, which rarely lands in
    the groups, is not a compared source there; its cells stay blank)."""
    med = lambda v: round(float(np.median(v)), 1) if len(v) else ''
    srcs = sorted({r['sampler'] for r in land})
    mols_of = {s: {r['molecule'] for r in land if r['sampler'] == s} for s in srcs}
    all_mols = set.union(*mols_of.values())
    short = [s for s in srcs if mols_of[s] != all_mols]
    sets = {'six': (sorted(all_mols), [s for s in srcs if s not in short])}
    for s in short:
        sets[s] = (sorted(mols_of[s]), srcs)
    rows, rrows = [], []
    for name, (mols, members) in sets.items():
        pick = lambda tab, s: [r for r in tab if r['sampler'] == s and r['molecule'] in mols]
        common = {}
        for n in N_MATCH:
            ok = [m for m in mols if all(any(r['sampler'] == s and r['molecule'] == m and r['n'] == n and r['reach'] != ''
                                             for r in matched) for s in members if s != 'mcf')]
            common[n] = ok
        for s in members:
            L = pick(land, s)
            row = dict(set=name, sampler=s, molecules=len(L), start_in=med([r['start_in'] for r in L]),
                       share_in=med([r['share_in'] for r in L]), reach_all=med([r['reach_all'] for r in L]),
                       reach_in_only=med([r['reach_in_only'] for r in L]))
            for n in N_MATCH:
                v = [r['reach'] for r in matched if r['sampler'] == s and r['n'] == n and r['molecule'] in common[n]
                     and r['reach'] != '']
                row[f'reach_at_{n}'] = med(v) if len(v) == len(common[n]) else ''
                row[f'molecules_at_{n}'] = len(common[n])
            row['raw_nearest'] = med([r['median'] for r in pick(nearest, s)])
            for rm in RADII:
                row[f'raw_cov_{rm:g}'] = med([r['coverage'] for r in pick(radius, s) if r['radius'] == rm])
                rrows.append(dict(set=name, sampler=s, radius=rm, molecules=len(L),
                                  coverage=med([r['coverage'] for r in pick(radius, s) if r['radius'] == rm])))
            rows.append(row)
        shift = [r['median'] for r in nearest if r['sampler'].startswith('Day minima') and r['molecule'] in mols]
        rows.append(dict(set=name, sampler='Day minima relaxed under exp-6', molecules=len(shift), raw_nearest=med(shift)))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    write(os.path.join(out_dir, 'panel_landscape.csv'), [{k: r.get(k, '') for k in keys} for r in rows])
    write(os.path.join(out_dir, 'panel_radius.csv'), rrows)


def write(path, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def draw_map(path, mol, rows, hits):
    """One panel per source, two rows (raw, relaxed): Day's minima in grey, window modes shaded by this source's hits
    (relaxed draws in the bottom row, raw draws in the top row), the source's draws as small dots."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from eval.day_bench.protocol_report import colours, INK
    srcs = sorted({r['sampler'] for r in rows if r['sampler'] != 'Day'})
    col = colours(srcs)
    refs = [r for r in rows if r['kind'] == 'ref']
    rx, ry = np.array([r['x'] for r in refs]), np.array([r['y'] for r in refs])
    rmode = np.array([r['mode'] for r in refs])
    rwin = np.array([r['in_window'] for r in refs], dtype=bool)
    fig, axes = plt.subplots(2, len(srcs), figsize=(2.3 * len(srcs), 4.9), dpi=140, squeeze=False)
    for j, s in enumerate(srcs):
        h = {(int(q['mode'])): q for q in hits if q['sampler'] == s}
        for i, (stage, kind) in enumerate((('raw', 'raw'), ('relaxed', 'relaxed'))):
            ax = axes[i, j]
            ax.scatter(rx, ry, s=5, c='#d0d4d8', marker='s', lw=0, zorder=1)
            pts = [r for r in rows if r['sampler'] == s and r['kind'] == kind]
            ax.scatter([r['x'] for r in pts], [r['y'] for r in pts], s=1.5, c=col[s], alpha=0.35, lw=0, zorder=2)
            n = np.array([h[m][stage] if m in h else 0 for m in rmode])
            found = rwin & (n > 0)
            miss = rwin & (n == 0)
            ax.scatter(rx[miss], ry[miss], s=14, facecolors='none', edgecolors=INK, lw=0.6, zorder=3)
            shade = plt.cm.Blues(0.4 + 0.6 * np.minimum(1.0, np.log1p(n[found]) / np.log1p(50)))
            ax.scatter(rx[found], ry[found], s=16, c=shade, edgecolors=INK, lw=0.6, zorder=4)
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color('#c8ccd1')
            if i == 0:
                ax.set_title(s, fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel(stage, fontsize=8, color=INK)
    fig.suptitle(f'{mol}: UMAP of RDF features (Manhattan = benchmark distance). Grey squares = Day minima; circles = window '
                 f'modes (open: not found, filled: found, darker = more draws, saturating at 50); dots = the source\'s draws',
                 fontsize=8, x=0.01, ha='left', color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, facecolor='white')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('features')
    f.add_argument('pilot'), f.add_argument('mol'), f.add_argument('out_dir')
    f.add_argument('--device', default='cuda'), f.add_argument('--energy', default='exp6_tuned')
    f.add_argument('--sources', default=None, help='comma list of source labels to keep (default: all)')
    r = sub.add_parser('report')
    r.add_argument('pilot'), r.add_argument('out_dir')
    r.add_argument('--mols', default='dihixl,dunven,fowbau,lijfug,mexcup,xdhurc')
    r.add_argument('--groups', default='all'), r.add_argument('--symprec', type=float, default=0.5)
    r.add_argument('--map_dir', default=None)
    r.add_argument('--cal_root', default=None, help='folder holding <mol>/calibration/compack_calibration.csv '
                   '(default: PILOT), e.g. a refit made outside the run folder')
    r.add_argument('--energy', default='exp6_tuned')
    a = ap.parse_args()
    features(a) if a.cmd == 'features' else report(a)


if __name__ == '__main__':
    main()
