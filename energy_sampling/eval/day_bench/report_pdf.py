"""Small-tier benchmark report as a PDF, from the CSVs ``interim_dash`` writes (no recomputation).

Reads DASH (``small_dec17_interim/dash``), writes OUT/report.html, OUT/fig_*.svg and OUT/report.pdf (Chrome headless
prints the HTML). Figures are matplotlib SVG with text kept as text, so the PDF stays vector.

usage (from energy_sampling/):
    python -m eval.day_bench.report_pdf DASH OUT [--date "18 Dec 2026"]
"""
import argparse
import csv
import html
import os
import subprocess

import numpy as np

OURS = 'MXtalGFlow'
#: fixed per-sampler colour and marker; colour follows the sampler, never its rank
STYLE = {OURS: ('#257de0', 'o'), 'PackFlow': ('#f47230', 's'), 'Clari-M': ('#00b894', 'D'),
         'Clari-H': ('#f2a600', 'v'), 'CrystAF-UMA': ('#ee7fac', 'P'), 'Packora-L': ('#008a17', 'X'),
         'SALA': ('#6a4ce2', '^'), 'MolCrystalFlow': ('#ec4647', '<'), 'OXtal': ('#8c564b', '>'),
         'random search, four groups': ('#881177', 'h'), 'random search, all groups': ('#dd00aa', 'p')}
SHORT = {'random search, four groups': 'random, four groups', 'random search, all groups': 'random, all groups'}
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
SG4 = 'P1&#772;, P2<sub>1</sub>/c, P2<sub>1</sub>2<sub>1</sub>2<sub>1</sub>, Pbca'


def read(path):
    with open(path, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def esc(s):
    return html.escape(str(s))


def pfmt(p):
    p = num(p)
    if not np.isfinite(p):
        return '&ndash;'
    if p >= 0.001:
        return f'{p:.3f}'
    m, e = f'{p:.1e}'.split('e')
    return f'{m}&times;10<sup>{int(e)}</sup>'


def mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype': 'none', 'font.family': 'Arial', 'font.size': 8,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666',
                         'axes.linewidth': 0.6, 'xtick.color': '#444444', 'ytick.color': '#444444',
                         'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.labelcolor': '#222222',
                         'axes.titlesize': 9, 'axes.titleweight': 'bold', 'legend.frameon': False,
                         'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})
    return plt


def save(fig, out, name):
    p = os.path.join(out, name)
    fig.savefig(p, bbox_inches='tight')
    return p


def fig_reach(out, panels, trained, samplers, mols, name='fig_reach.svg'):
    """per-molecule values, one panel per (title, {(sampler, molecule): value}); rows grouped by stratum, sorted by
    MXtalGFlow's value in the first panel; hollow marker: the sampler trained on the molecule"""
    plt = mpl()
    first = panels[0][1]
    order = []
    for st in ('unseen', 'seen'):
        ms = [m for m in mols if mols[m]['stratum'] == st]
        order += sorted(ms, key=lambda m: -num(first.get((OURS, m))))
    n_un = sum(mols[m]['stratum'] == 'unseen' for m in order)
    y = {m: i + (1 if i >= n_un else 0) for i, m in enumerate(order)}  # one blank row between strata
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 4.9), sharey=True)
    for ax, (title, vals) in zip(axes, panels):
        for m in order:
            ax.axhline(y[m], color='#f0f0f0', lw=0.6, zorder=0)
        for s in samplers:
            c, mk = STYLE.get(s, ('#000000', 'o'))
            for m in order:
                v = vals.get((s, m))
                if v is None or not np.isfinite(num(v)):
                    continue
                hollow = trained.get((s, m)) == 'yes'
                ax.scatter(num(v), y[m], s=22, marker=mk, zorder=3, linewidths=0.9,
                           facecolors='white' if hollow else c, edgecolors=c)
        ax.set_xlim(-2, 102)
        ax.set_xlabel('reach (% of window modes)')
        ax.set_title(title, loc='left')
        ax.grid(axis='x')
        ax.set_axisbelow(True)
    axes[0].set_yticks([y[m] for m in order])
    axes[0].set_yticklabels(order, fontsize=7)
    axes[0].set_ylim(len(order) + 0.5, -1.5)
    for ax in axes:
        ax.tick_params(axis='y', length=0)
    axes[0].text(-0.27, (n_un - 1) / 2, f'unseen (n = {n_un})', rotation=90, va='center', ha='center',
                 transform=axes[0].get_yaxis_transform(), fontsize=8, color='#444444')
    axes[0].text(-0.27, n_un + 1 + (len(order) - n_un - 1) / 2, f'seen (n = {len(order) - n_un})', rotation=90,
                 va='center', ha='center', transform=axes[0].get_yaxis_transform(), fontsize=8, color='#444444')
    hs = [plt.Line2D([], [], ls='', marker=STYLE[s][1], color=STYLE[s][0], ms=5, label=SHORT.get(s, s))
          for s in samplers]
    hs.append(plt.Line2D([], [], ls='', marker='o', mfc='white', mec='#666666', ms=5,
                         label='hollow: sampler trained on this molecule'))
    fig.legend(handles=hs, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=7.5, handletextpad=0.3)
    return save(fig, out, name)


def fig_effort(out, effort, samplers):
    plt = mpl()
    fig, ax = plt.subplots(figsize=(5.0, 2.5))
    ends = []
    for s in samplers:
        rows = [r for r in effort if r['sampler'] == s]
        if not rows:
            continue
        x = np.array([num(r['calls']) for r in rows])
        yv = np.array([num(r['coverage']) for r in rows])
        c, mk = STYLE.get(s, ('#000000', 'o'))
        ax.plot(x, yv, color=c, lw=2)
        ax.plot(x[-1], yv[-1], marker=mk, color=c, ms=5)
        ends.append([x[-1], yv[-1], SHORT.get(s, s), c])
    ends.sort(key=lambda e: e[1])
    for i in range(1, len(ends)):  # keep end labels apart
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 1.6)
    for x, yv, lab, c in ends:
        ax.text(x * 1.15, yv, lab, va='center', fontsize=7.5, color='#222222')
    ax.set_xscale('log')
    ax.set_xlim(300, 4e5)
    ax.set_ylim(0, None)
    ax.set_xlabel('cumulative energy-and-gradient calls per molecule')
    ax.set_ylabel('window modes found (%)')
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    return save(fig, out, 'fig_effort.svg')


def fig_energy(out, energy, samplers):
    plt = mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9), sharey=True)
    present = [s for s in samplers if any(r['sampler'] == s for r in energy)]
    for ax, stage, title, log in zip(axes, ('raw', '500 steps'), ('Raw draws', 'After relaxation'),
                                     (True, False)):
        for i, s in enumerate(present):
            r = next(r for r in energy if r['sampler'] == s and r['stage'] == stage)
            p5, p25, med, p75, p95 = (num(r[k]) for k in ('p5', 'p25', 'median', 'p75', 'p95'))
            c = STYLE.get(s, ('#000000', 'o'))[0]
            ax.plot([p5, p95], [i, i], color=c, lw=1)
            ax.add_patch(plt.Rectangle((p25, i - 0.28), p75 - p25, 0.56, facecolor=c, alpha=0.35, edgecolor=c,
                                       lw=0.8))
            ax.plot([med, med], [i - 0.28, i + 0.28], color=c, lw=2)
        if log:
            ax.set_xscale('log')
        else:
            ax.set_xlim(0, None)
        ax.set_title(title, loc='left')
        ax.set_xlabel('energy above lowest reference minimum (kJ/mol)')
        ax.grid(axis='x')
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(present)))
    axes[0].set_yticklabels([SHORT.get(s, s) for s in present])
    axes[0].set_ylim(len(present) - 0.5, -0.5)
    axes[0].tick_params(axis='y', length=0)
    return save(fig, out, 'fig_energy.svg')


def fig_dots(out, name, panels, samplers, ncols=2):
    """per panel (title, {sampler: per-molecule values}, x label, x max): mean over molecules with a 95% t-interval"""
    from scipy import stats
    plt = mpl()
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, nrows * (0.36 * len(samplers) + 0.75)), sharey=True,
                             squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax, (title, vals, xlabel, xmax) in zip(axes.flat, panels):
        for i, s in enumerate(samplers):
            v = np.array([num(x) for x in vals.get(s, [])])
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            m = v.mean()
            h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
            c, mk = STYLE.get(s, ('#000000', 'o'))
            ax.plot([m - h, m + h], [i, i], color=c, lw=2, solid_capstyle='butt')
            ax.plot(m, i, marker=mk, color=c, ms=6.5, mec='white', mew=1.1)
            ax.text(m + h + xmax / 70, i, f'{m:.1f}', va='center', fontsize=7.2, color='#222222')
        ax.set_xlim(0, xmax)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc='left', fontsize=8.5)
        ax.grid(axis='x')
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
    for row in axes:
        row[0].set_yticks(range(len(samplers)))
        row[0].set_yticklabels([SHORT.get(s, s) for s in samplers])
        row[0].set_ylim(len(samplers) - 0.5, -0.6)
    fig.tight_layout()
    return save(fig, out, name)


def cube_mean(cube, s, E, N, r, col='modes'):
    v = [num(x[col]) for x in cube if x['sampler'] == s and x['E'] == E and x['N'] == N and x['r'] == r]
    return np.mean(v) if v else np.nan


def fig_axes(out, cube, samplers):
    """the two topline axes, linear: coverage against draws N (each relaxed up to 500 steps) and against relaxation
    steps E (all 500 draws); identity radius; mean over molecules (exact expectation over draw subsets)"""
    plt = mpl()
    Ns = sorted({int(x['N']) for x in cube})
    Es = sorted({int(x['E']) for x in cube})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for s in samplers:
        c, mk = STYLE.get(s, ('#000000', 'o'))
        axes[0].plot(Ns, [cube_mean(cube, s, '500', str(n), '1.0') for n in Ns], color=c, lw=2, marker=mk, ms=4,
                     label=SHORT.get(s, s))
        axes[1].plot(Es, [cube_mean(cube, s, str(e), '500', '1.0') for e in Es], color=c, lw=2, marker=mk, ms=4)
    axes[0].set_xlabel('draws N')
    axes[1].set_xlabel('relaxation steps E (at most)')
    axes[0].set_ylabel('window modes found (%)')
    axes[0].set_title('Draws varied; each relaxed up to 500 steps', loc='left')
    axes[1].set_title('Relaxation varied; all 500 draws', loc='left')
    axes[0].set_ylim(0, None)
    for ax in axes:
        ax.set_xlim(0, 510)
        ax.grid(True)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=7.5, loc='upper left', handletextpad=0.3)
    return save(fig, out, 'fig_axes.svg')


def fig_EN(out, cube, samplers, Ns=(50, 100, 200, 500)):
    """one panel per sampler: coverage against relaxation steps, one line per draw count (lighter = fewer draws)"""
    import matplotlib.colors as mc
    plt = mpl()
    Es = sorted({int(x['E']) for x in cube})
    fig, axes = plt.subplots(1, len(samplers), figsize=(7.0, 2.2), sharey=True)
    for ax, s in zip(axes, samplers):
        c = STYLE.get(s, ('#000000', 'o'))[0]
        for j, n in enumerate(Ns):
            shade = mc.to_hex(np.array(mc.to_rgb(c)) * (0.35 + 0.65 * (j + 1) / len(Ns))
                              + np.ones(3) * (1 - (0.35 + 0.65 * (j + 1) / len(Ns))))
            y = [cube_mean(cube, s, str(e), str(n), '1.0') for e in Es]
            ax.plot(Es, y, color=shade, lw=1.8)
            ax.text(Es[-1] + 12, y[-1], f'N={n}', fontsize=6.5, va='center', color='#444444')
        ax.set_title(SHORT.get(s, s), loc='left', fontsize=8.5)
        ax.set_xlim(0, 600)
        ax.set_xticks([0, 250, 500])
        ax.set_xlabel('steps E (at most)')
        ax.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('window modes found (%)')
    axes[0].set_ylim(0, None)
    fig.tight_layout()
    return save(fig, out, 'fig_EN.svg')


def fig_radius_grid(out, cube, samplers, col, name, ylabel):
    """rows raw / after relaxation, columns match radius 1, 2, 3 tolerances; mean with 95% t-interval over molecules,
    all 500 draws"""
    from scipy import stats
    plt = mpl()
    radii = ('1.0', '2.0', '3.0')
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 2 * (0.32 * len(samplers) + 0.8)), sharey=True, sharex=True)
    for i, (E, stage) in enumerate((('0', 'Raw'), ('500', 'Relaxed'))):
        for j, r in enumerate(radii):
            ax = axes[i, j]
            for k, s in enumerate(samplers):
                v = np.array([num(x[col]) for x in cube if x['sampler'] == s and x['E'] == E and x['N'] == '500'
                              and x['r'] == r])
                m = v.mean()
                h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                c, mk = STYLE.get(s, ('#000000', 'o'))
                ax.plot([m - h, m + h], [k, k], color=c, lw=2, solid_capstyle='butt')
                ax.plot(m, k, marker=mk, color=c, ms=6, mec='white', mew=1.1)
                ax.text(m + h + 1.5, k, f'{m:.1f}', va='center', fontsize=7, color='#222222')
            ax.set_xlim(0, 100)
            ax.set_title(f'{stage}, {float(r):g} tolerance{"s" if r != "1.0" else ""}', loc='left', fontsize=8.5)
            ax.grid(axis='x')
            ax.set_axisbelow(True)
            ax.tick_params(axis='y', length=0)
            if i == 1:
                ax.set_xlabel(ylabel)
        axes[i, 0].set_yticks(range(len(samplers)))
        axes[i, 0].set_yticklabels([SHORT.get(s, s) for s in samplers])
        axes[i, 0].set_ylim(len(samplers) - 0.5, -0.6)
    fig.tight_layout()
    return save(fig, out, name)


def fig_map(out, land_dir, mol, names):
    """UMAP of one molecule's structures by RDF features: one column per sampler, raw draws (top) and relaxed draws
    (bottom); grey squares: Day's minima relaxed in our FF; circles: window modes, open when no draw of that
    stage matched them, filled when one did"""
    plt = mpl()
    rows = read(os.path.join(land_dir, f'map_{mol}.csv'))
    hits = read(os.path.join(land_dir, f'hits_{mol}.csv'))
    keys = [k for k in names if any(r['sampler'] == k for r in rows)]
    refs = [r for r in rows if r['kind'] == 'ref']
    rx, ry = np.array([num(r['x']) for r in refs]), np.array([num(r['y']) for r in refs])
    rmode = np.array([int(r['mode']) for r in refs])
    rwin = np.array([r['in_window'] == 'True' for r in refs])
    fig, axes = plt.subplots(2, len(keys), figsize=(7.0, 3.7), squeeze=False)
    for j, k in enumerate(keys):
        s = names[k]
        c = STYLE.get(s, ('#000000', 'o'))[0]
        h = {int(q['mode']): q for q in hits if q['sampler'] == k}
        for i, stage in enumerate(('raw', 'relaxed')):
            ax = axes[i, j]
            ax.scatter(rx, ry, s=4, c='#d9d9d9', marker='s', lw=0, zorder=1)
            pts = [r for r in rows if r['sampler'] == k and r['kind'] == stage]
            ax.scatter([num(r['x']) for r in pts], [num(r['y']) for r in pts], s=1.2, c=c, alpha=0.4, lw=0, zorder=2)
            n = np.array([int(h[m][stage]) if m in h else 0 for m in rmode])
            found, miss = rwin & (n > 0), rwin & (n == 0)
            ax.scatter(rx[miss], ry[miss], s=11, facecolors='white', edgecolors='#222222', lw=0.6, zorder=3)
            ax.scatter(rx[found], ry[found], s=11, c='#222222', edgecolors='#222222', lw=0.6, zorder=4)
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color('#cccccc')
            if i == 0:
                ax.set_title(SHORT.get(s, s), fontsize=8, fontweight='bold')
            if j == 0:
                ax.set_ylabel('raw draws' if stage == 'raw' else 'after relaxation', fontsize=8)
    hs = [plt.Line2D([], [], ls='', marker='s', color='#d9d9d9', ms=4, label='Day minimum (relaxed in our FF)'),
          plt.Line2D([], [], ls='', marker='o', mfc='white', mec='#222222', ms=4, label='window mode, not matched'),
          plt.Line2D([], [], ls='', marker='o', color='#222222', ms=4, label='window mode, matched'),
          plt.Line2D([], [], ls='', marker='o', color='#888888', ms=2.5, label='draw')]
    fig.legend(handles=hs, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.04), fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return save(fig, out, f'fig_map_{mol}.svg')


def fig_map_family(out, land_dir, run, interim, mol, names, R=3.0):
    """UMAP of one molecule's structures, with window modes merged into families (complete linkage at R tolerances):
    one circle per family at its heaviest mode's position, area by the family's share of the window's 300 K Boltzmann
    weight; black when a draw of that row lies within 1 tolerance of a member (relaxed row: non-severe draws, as reach),
    grey when one lies within R tolerances, open otherwise. One column per sampler; top row raw, bottom row relaxed."""
    from eval.day_bench.multiscale import clusters, mode_distances
    from eval.day_bench.protocol_report import found_matrices, mode_table, modes
    plt = mpl()
    rows = read(os.path.join(land_dir, f'map_{mol}.csv'))
    z = {k: v for k, v in np.load(os.path.join(run, mol, 'score_all.npz')).items()}
    for k in ('label', 'folder', 'fname'):
        z[k] = z[k].astype(str)
    cal = {r['level']: r for r in read(os.path.join(interim, mol, 'calibration', 'compack_calibration.csv'))}
    tol = float(cal['15/20']['tolerance'])
    lab_of = modes(z['D_ref'], tol)
    mt = mode_table(z, lab_of, 8.0)
    win = np.nonzero(mt['in_window'])[0]
    wgt = mt['weight'][win] / mt['weight'][win].sum()
    _, complete = mode_distances(z['D_ref'], lab_of)
    fam = clusters(complete[np.ix_(win, win)], R * tol, 'complete')
    refs = [r for r in rows if r['kind'] == 'ref']
    pos = {}
    for r in refs:
        pos.setdefault(int(r['mode']), []).append((num(r['x']), num(r['y'])))
    nf = fam.max() + 1
    fw = np.bincount(fam, weights=wgt, minlength=nf)
    fxy = np.zeros((nf, 2))
    for f in range(nf):
        heavy = win[fam == f][np.argmax(wgt[fam == f])]
        fxy[f] = np.mean(pos.get(int(heavy), [(np.nan, np.nan)]), 0)
    size = 6 + 260 * np.sqrt(fw / fw.max())
    keys = [k for k in names if any(r['sampler'] == k for r in rows)]
    depths = sorted(set(int(k) for k in z['depth']))
    rx, ry = np.array([num(r['x']) for r in refs]), np.array([num(r['y']) for r in refs])
    fig, axes = plt.subplots(2, len(keys), figsize=(7.0, 3.8), squeeze=False)
    for j, k in enumerate(keys):
        s = names[k]
        c = STYLE.get(s, ('#000000', 'o'))[0]
        recs = read(os.path.join(interim, mol, f'{k}_refined', 'refine_exp6_tuned.csv'))
        for i, (stage, depth, clash) in enumerate((('raw', 0, -1.0), ('relaxed', depths[-1], 0.75))):
            ax = axes[i, j]
            hit = {}
            for rad in (1.0, R):
                F, _ = found_matrices(z, recs, [f'{k}_refined'] * len(recs), k, rad * tol, lab_of, clash, [depth])
                hm = F[depth][:, win].any(0)
                hit[rad] = np.bincount(fam, weights=hm.astype(float), minlength=nf) > 0
            ax.scatter(rx, ry, s=3, c='#e3e3e3', marker='s', lw=0, zorder=1)
            pts = [r for r in rows if r['sampler'] == k and r['kind'] == stage]
            ax.scatter([num(r['x']) for r in pts], [num(r['y']) for r in pts], s=1.2, c=c, alpha=0.35, lw=0, zorder=2)
            face = np.where(hit[1.0], '#1a1a1a', np.where(hit[R], '#a8a8a8', 'white'))
            ax.scatter(fxy[:, 0], fxy[:, 1], s=size, c=face, edgecolors='#1a1a1a', lw=0.6, zorder=3, alpha=0.9)
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color('#cccccc')
            if i == 0:
                ax.set_title(SHORT.get(s, s), fontsize=8, fontweight='bold')
            if j == 0:
                ax.set_ylabel('raw draws' if stage == 'raw' else 'after relaxation', fontsize=8)
    hs = [plt.Line2D([], [], ls='', marker='s', color='#e3e3e3', ms=4, label='Day minimum'),
          plt.Line2D([], [], ls='', marker='o', mfc='white', mec='#1a1a1a', ms=6, label='family, no draw near'),
          plt.Line2D([], [], ls='', marker='o', mfc='#a8a8a8', mec='#1a1a1a', ms=6, label=f'draw within {R:g} tol.'),
          plt.Line2D([], [], ls='', marker='o', mfc='#1a1a1a', mec='#1a1a1a', ms=6, label='draw within 1 tol.'),
          plt.Line2D([], [], ls='', marker='o', color='#888888', ms=2.5, label='draw')]
    fig.legend(handles=hs, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.04), fontsize=7.2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return save(fig, out, f'fig_mapfam_{mol}.svg'), len(win), nf


def kmean(kern, s, stage, width, N, col):
    v = [num(x[col]) for x in kern if x['sampler'] == s and x['stage'] == stage and x['width'] == width
         and x['N'] == N]
    return np.mean(v) if v else np.nan


def fig_kernel_width(out, kern, samplers):
    """kernel coverage against kernel width, all draws; columns raw / relaxed, rows Boltzmann-weighted / uniform"""
    plt = mpl()
    widths = sorted({float(x['width']) for x in kern})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex=True, sharey=True)
    for i, (col, lab) in enumerate((('boltzmann', 'Boltzmann-weighted'), ('uniform', 'every minimum equal'))):
        for j, (stage, st) in enumerate((('raw', 'Raw draws'), ('relaxed', 'After relaxation'))):
            ax = axes[i, j]
            for s in samplers:
                c, mk = STYLE.get(s, ('#000000', 'o'))
                ax.plot(widths, [kmean(kern, s, stage, f'{w:g}' if w != int(w) else f'{w:.1f}', '500', col)
                                 for w in widths], color=c, lw=2, label=SHORT.get(s, s))
            ax.axvline(1.0, color='#888888', lw=0.8, ls=':')
            ax.set_title(f'{st}, {lab}', loc='left', fontsize=8.5)
            ax.set_xlim(0, 6)
            ax.set_ylim(0, 100)
            ax.grid(True)
            ax.set_axisbelow(True)
            if i == 1:
                ax.set_xlabel('kernel width (identity tolerances)')
            if j == 0:
                ax.set_ylabel('landscape covered (%)')
    axes[0, 0].legend(fontsize=7.2, loc='lower right', handletextpad=0.3)
    fig.tight_layout()
    return save(fig, out, 'fig_kernel_width.svg')


def fig_kernel_draws(out, kern, samplers, widths=('1.0', '3.0')):
    """Boltzmann-weighted kernel coverage against draws N, relaxed, at a short and a long kernel width"""
    plt = mpl()
    Ns = sorted({int(x['N']) for x in kern})
    fig, axes = plt.subplots(1, len(widths), figsize=(7.0, 2.5), sharey=True)
    for ax, wd in zip(axes, widths):
        for s in samplers:
            c, mk = STYLE.get(s, ('#000000', 'o'))
            ax.plot(Ns, [kmean(kern, s, 'relaxed', wd, str(n), 'boltzmann') for n in Ns], color=c, lw=2, marker=mk,
                    ms=3.5, label=SHORT.get(s, s))
        ax.set_title(f'Kernel width {float(wd):g} tolerance{"s" if wd != "1.0" else ""}, after relaxation', loc='left',
                     fontsize=8.5)
        ax.set_xlim(0, 510)
        ax.set_ylim(0, 100)
        ax.set_xlabel('draws N')
        ax.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('landscape covered (%)')
    axes[0].legend(fontsize=7.2, loc='lower right', handletextpad=0.3)
    fig.tight_layout()
    return save(fig, out, 'fig_kernel_draws.svg')


def mol_image(smiles, px=400):
    """RGBA array of an RDKit 2D drawing of ``smiles`` (transparent background, hydrogens implicit)"""
    import io
    from PIL import Image
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    d = rdMolDraw2D.MolDraw2DCairo(px, px)
    o = d.drawOptions()
    o.clearBackground = False
    o.bondLineWidth = 10
    o.scaleBondWidth = False
    o.baseFontSize = 1.0
    o.minFontSize = 56
    o.maxFontSize = 90
    o.annotationFontScale = 0.9
    o.padding = 0.12
    d.DrawMolecule(Chem.MolFromSmiles(smiles))
    d.FinishDrawing()
    return np.asarray(Image.open(io.BytesIO(d.GetDrawingText())).convert('RGBA'))


def fig_map_density(out, land_dir, run, interim, mol, names, style='refline'):
    """UMAP of one molecule's structures, densities only (no points). Left: the reference, a narrow-bandwidth density of
    the window minima (relaxed in our FF), each weighted by its 300 K Boltzmann factor, in filled bands. Right, one
    column per sampler, raw (top) and relaxed (bottom): the reference as dark outlines, with the density of the
    sampler's draws as filled bands in the sampler's colour. style (overlay panels only): 'bands' = light reference
    bands + draw lines; 'heavy' = the left panel's dark bands + draw lines; 'refline' = reference as dark grey lines,
    draws as filled colour; 'lines' = both as lines (reference grey, draws in colour)."""
    import matplotlib.colors as mpl_colors
    import matplotlib.patheffects as pe
    from scipy.stats import gaussian_kde
    from eval.day_bench.protocol_report import KT, mode_table, modes
    plt = mpl()
    M = {k: v for k, v in np.load(os.path.join(land_dir, f'{mol}_map.npz')).items()}
    z = {k: v for k, v in np.load(os.path.join(run, mol, 'score_all.npz')).items()}
    cal = {r['level']: r for r in read(os.path.join(interim, mol, 'calibration', 'compack_calibration.csv'))}
    tol = float(cal['15/20']['tolerance'])
    lab_of = modes(z['D_ref'], tol)
    win_modes = set(np.nonzero(mode_table(z, lab_of, 8.0)['in_window'])[0].tolist())
    e = np.where(np.isfinite(z['ref_corrected_rel']), z['ref_corrected_rel'], z['ref_fitdma_rel'])
    info = {f: (ei, lab_of[i] in win_modes) for i, (f, ei) in enumerate(zip(z['ref_file'].astype(str), e))}
    kind, label, fname, xy = M['kind'].astype(str), M['label'].astype(str), M['fname'].astype(str), M['xy']
    ri = np.where(kind == 'ref')[0]
    re_ = np.array([info.get(f, (np.nan, False))[0] for f in fname[ri]])
    rin = np.array([info.get(f, (np.nan, False))[1] for f in fname[ri]])
    w = np.exp(-(re_[rin] - np.nanmin(re_[rin])) / KT)
    lo, hi = xy.min(0), xy.max(0)
    pad = 0.04 * (hi - lo)
    gx, gy = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], 300), np.linspace(lo[1] - pad[1], hi[1] + pad[1], 300))
    grid = np.vstack([gx.ravel(), gy.ravel()])
    ref = gaussian_kde(xy[ri][rin].T, weights=w / w.sum(), bw_method=0.06)(grid).reshape(gx.shape)
    ref /= ref.max()
    lv = [0.01, 0.03, 0.08, 0.18, 0.35, 0.6, 1.01]
    dark = ['#ededed', '#d4d4d4', '#b4b4b4', '#8f8f8f', '#666666', '#333333']
    light = ['#f0f0f0', '#e2e2e2', '#cfcfcf', '#b8b8b8', '#9f9f9f', '#858585']
    box = lambda ax: (ax.set_xticks([]), ax.set_yticks([]), ax.set_xlim(gx.min(), gx.max()),  # noqa: E731
                      ax.set_ylim(gy.min(), gy.max()), [sp.set_color('#cccccc') for sp in ax.spines.values()])
    keys = [k for k in names if np.any(label == k)]
    fig = plt.figure(figsize=(7.0, 3.5))
    gs = fig.add_gridspec(2, len(keys) + 1, width_ratios=[2.0] + [1.0] * len(keys), wspace=0.06, hspace=0.06)
    ax = fig.add_subplot(gs[:, 0])
    ax.contourf(gx, gy, ref, levels=lv, colors=dark)
    box(ax)
    ax.set_title('Reference (Boltzmann-weighted)', fontsize=7.5, fontweight='bold')
    smi = {r['molecule']: r['smiles'] for r in read(os.path.join(interim, 'dash', 'molecules.csv'))}.get(mol)
    if smi:  # 2D drawing of the molecule in the reference panel's emptiest corner
        n, f = ref.shape[0], 0.34
        m = int(f * n)
        corners = {(0.0, 0.0): ref[:m, :m], (1 - f, 0.0): ref[:m, -m:], (0.0, 1 - f): ref[-m:, :m],
                   (1 - f, 1 - f): ref[-m:, -m:]}
        x0, y0 = min(corners, key=lambda k: corners[k].sum())
        ins = ax.inset_axes([x0 + 0.01, y0 + 0.01, f - 0.02, f - 0.02])
        ins.imshow(mol_image(smi))
        ins.set_axis_off()
    for j, k in enumerate(keys):
        s = names[k]
        c = STYLE.get(s, ('#000000', 'o'))[0]
        for i, stage in enumerate(('raw', 'relaxed')):
            ax = fig.add_subplot(gs[i, j + 1])
            if style in ('bands', 'heavy'):
                ax.contourf(gx, gy, ref, levels=lv, colors=dark if style == 'heavy' else light)
            pts = xy[(label == k) & (kind == stage)]
            d = None
            if len(pts) > 5:
                d = gaussian_kde(pts.T, bw_method=0.13)(grid).reshape(gx.shape)
                d /= d.max()
            if d is not None and style == 'refline':
                rgb = mpl_colors.to_rgb(c)
                ax.contourf(gx, gy, d, levels=[0.1, 0.35, 0.7, 1.01], colors=[(*rgb, a) for a in (0.25, 0.45, 0.7)])
            if style in ('refline', 'lines'):
                ax.contour(gx, gy, ref, levels=[0.03, 0.18, 0.6], colors=['#222222'], linewidths=[0.5, 0.8, 1.1])
            if d is not None and style != 'refline':
                cs = ax.contour(gx, gy, d, levels=[0.1, 0.35, 0.7], colors=[c], linewidths=[0.7, 1.1, 1.6])
                for coll in getattr(cs, 'collections', [cs]):
                    coll.set_path_effects([pe.Stroke(linewidth=2.6, foreground='white'), pe.Normal()])
            box(ax)
            if i == 0:
                ax.set_title({'random search, four groups': 'random, 4 groups',
                              'random search, all groups': 'random, all'}.get(s, s), fontsize=7.5, fontweight='bold')
            if j == 0:
                ax.set_ylabel('raw' if stage == 'raw' else 'relaxed', fontsize=7.5)
    return save(fig, out, f'fig_mapdens_{mol}.svg' if style == 'refline' else f'fig_mapdens_{mol}_{style}.svg'), int(rin.sum())


def svg(path):
    with open(path, encoding='utf-8') as fh:
        s = fh.read()
    return s[s.index('<svg'):]


def table(head, rows, cls=''):
    h = ''.join(head)
    b = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)
    return f'<table class="{cls}"><thead>{h}</thead><tbody>{b}</tbody></table>'


KEYNAME = {'long_f30': OURS, 'packflow': 'PackFlow', 'random': 'random search, four groups',
           'random_all': 'random search, all groups', 'clari-m': 'Clari-M', 'clari-h': 'Clari-H',
           'crystaf': 'CrystAF-UMA', 'packora': 'Packora-L', 'sala': 'SALA', 'mcf': 'MolCrystalFlow', 'oxtal': 'OXtal'}


def fig_modes(out, reach, mols, samplers):
    """per-molecule reach against the molecule's number of window modes"""
    plt = mpl()
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    for s in samplers:
        c, mk = STYLE.get(s, ('#000000', 'o'))
        pts = [(num(mols[r['molecule']]['window_modes']), num(r['reach'])) for r in reach if r['sampler'] == s]
        ax.scatter(*zip(*pts), s=16, marker=mk, color=c, lw=0, alpha=0.9, label=SHORT.get(s, s))
    ax.set_xscale('log')
    ax.set_xticks([20, 50, 100, 200, 500])
    ax.set_xticklabels(['20', '50', '100', '200', '500'])
    ax.minorticks_off()
    ax.set_xlabel('window modes of the molecule (count)')
    ax.set_ylabel('reach (% of window modes)')
    ax.set_ylim(0, None)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.5, loc='upper right', handletextpad=0.2)
    return save(fig, out, 'fig_modes.svg')


def fig_radius(out, rr, samplers):
    """share of window modes with a draw within r identity tolerances, raw and relaxed, mean over molecules"""
    plt = mpl()
    radii = (1, 1.5, 2, 3, 5)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, stage, title in zip(axes, ('raw', 'relaxed'), ('Raw draws', 'After relaxation')):
        for s in samplers:
            rows = [r for r in rr if KEYNAME.get(r['sampler']) == s and r['stage'] == stage]
            if not rows:
                continue
            y = [np.mean([num(r[f'cov_r{q:g}']) for r in rows]) for q in radii]
            c, mk = STYLE.get(s, ('#000000', 'o'))
            ax.plot(radii, y, color=c, lw=2, marker=mk, ms=4.5, label=SHORT.get(s, s))
        ax.set_xticks(radii)
        ax.set_xlabel('radius (identity tolerances)')
        ax.set_title(title, loc='left')
        ax.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('window modes with a draw\nwithin the radius (%)')
    axes[0].set_ylim(0, 102)
    axes[0].legend(fontsize=7.5, loc='upper left', handletextpad=0.3)
    return save(fig, out, 'fig_radius.svg')


def steps_of(interim, mols):
    """per sampler key: FIRE steps of every rebuilt draw and whether it converged before the 500-step cap"""
    out = {}
    for m in mols:
        for k in ('long_f30', 'packflow', 'random', 'random_all'):
            p = os.path.join(interim, m, f'{k}_refined', 'refine_exp6_tuned.csv')
            if not os.path.exists(p):
                continue
            for r in read(p):
                if r['rebuilt'] == 'True' and r['steps'] != '':
                    out.setdefault(KEYNAME[k], []).append(int(r['steps']))
    return {s: np.array(v) for s, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dash')
    ap.add_argument('out')
    ap.add_argument('--date', default='18 Dec 2026')
    ap.add_argument('--maps', default='dikpip,xuldud', help='molecules with a structure map in INTERIM/landscape')
    ap.add_argument('--run', default='artifacts/generator_scouting_oct19/small_dec17', help='run folder (score_all.npz)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    interim = os.path.dirname(os.path.abspath(a.dash))
    D = lambda f: read(os.path.join(a.dash, f))  # noqa: E731
    head = D('headline.csv')
    reach, effort, energy = D('reach.csv'), D('effort.csv'), D('energy.csv')
    sc, sc4, ledger = D('scorecard.csv'), D('scorecard_4g.csv'), D('ledger.csv')
    mols_all, smp = D('molecules.csv'), D('samplers.csv')
    rr = D('raw_relaxed.csv')
    samplers = [r['sampler'] for r in head]
    mols = {r['molecule']: r for r in mols_all if r['status'] == 'in draft'}
    n_mol = len(mols)
    n_in = sum(r['status'] == 'in draft' for r in smp)
    steps = steps_of(interim, mols)
    ms, ig, landing, surface = D('multiscale.csv'), D('ingroup.csv'), D('landing.csv'), D('surface.csv')
    trained = {(r['sampler'], r['molecule']): r['trained'] for r in reach}

    def per(rows_, cond, key='value', name_of=lambda r: r['sampler']):
        out = {}
        for r in rows_:
            if cond(r):
                out.setdefault(name_of(r), []).append(num(r[key]))
        return out

    def msv(measure, scale):  # multiscale, relaxed, per sampler
        return per(ms, lambda r: r['stage'] == 'relaxed' and r['measure'] == measure and r['scale'] == scale)

    igk = lambda r: KEYNAME.get(r['sampler'], r['sampler'])  # noqa: E731
    # equal in-group budget: molecules where every sampler has at least N draws landing in the four groups
    N_EQ = 100
    inside = [r for r in ig if r['window'] == 'all_inside']
    eq_mols = {m for m in mols if all(r['reach_at_%d' % N_EQ] != '' for r in inside if r['molecule'] == m)}
    cube = D('cube.csv')
    f_axes = fig_axes(a.out, cube, samplers)
    f_EN = fig_EN(a.out, cube, samplers)
    f_eff = fig_effort(a.out, effort, samplers)
    f_split = fig_dots(a.out, 'fig_split.svg', [
        ('All window modes', per(ig, lambda r: r['window'] == 'all', 'reach_all_draws', igk), 'reach (%)', 70),
        ('Modes inside the four groups', per(inside, lambda r: True, 'reach_all_draws', igk), 'reach (%)', 70),
        ('Modes outside the four groups', per(ig, lambda r: r['window'] == 'all_outside', 'reach_all_draws', igk),
         'reach (%)', 70),
        (f'Inside, {N_EQ} draws landing in the four groups',
         per(inside, lambda r: r['molecule'] in eq_mols, f'reach_at_{N_EQ}', igk), 'reach (%)', 70)],
        samplers, ncols=2)
    val = lambda w: {(igk(r), r['molecule']): r['reach_all_draws'] for r in ig if r['window'] == w}  # noqa: E731
    f_mol = fig_reach(a.out, [('Modes inside the four groups', val('all_inside')),
                              ('Modes outside the four groups', val('all_outside'))], trained, samplers, mols)
    f_modes = fig_modes(a.out, reach, mols, samplers)
    f_en = fig_energy(a.out, energy, samplers)
    land = os.path.join(interim, 'landscape')
    maps = [(m, fig_map_density(a.out, land, a.run, interim, m, KEYNAME)) for m in a.maps.split(',')
            if os.path.exists(os.path.join(land, f'{m}_map.npz'))]
    kern = D('kernel.csv')
    f_kw = fig_kernel_width(a.out, kern, samplers)
    f_kn = fig_kernel_draws(a.out, kern, samplers)
    n_out = np.mean([num(r['window_modes']) for r in ig if r['window'] == 'all_outside' and r['sampler'] == 'long_f30'])
    n_all = np.mean([num(r['window_modes']) for r in ig if r['window'] == 'all' and r['sampler'] == 'long_f30'])

    # Table 1: where draws start and land
    rows = []
    for s in samplers:
        L = [r for r in landing if KEYNAME.get(r['sampler']) == s]
        pc = lambda k: f"{np.mean([100 * num(r[k]) / max(1, num(r['rebuilt'])) for r in L]):.1f}"  # noqa: E731
        rows.append([esc(SHORT.get(s, s)), pc('start_in_4g'), pc('relaxed_in_4g'), pc('relaxed_p1'),
                     pc('relaxed_other')])
    t_land = table(['<tr><th>Sampler</th><th>Drawn in the four groups (%)</th><th>Relaxed, in the four groups (%)</th>'
                    '<th>Relaxed, in P1 (%)</th><th>Relaxed, in another group (%)</th></tr>'], rows, 'num')

    # Table 2: draws and relaxation
    led = {}
    for r in ledger:
        d = led.setdefault(r['sampler'], [0, 0, {}])
        d[0] += int(r['draws'])
        d[1] += int(r['rebuilt'])
        d[2][r['molecule']] = int(r['rebuilt'])
    scd = {r['sampler']: r for r in sc}
    rows = []
    for s in samplers:
        r, d, st = scd[s], led[s], steps.get(s, np.array([np.nan]))
        low = min(d[2], key=d[2].get)
        rows.append([esc(SHORT.get(s, s)), f'{100 * d[1] / d[0]:.1f}', f'{d[2][low]} ({low})', r['severe_raw'],
                     f'{np.median(st):.0f}', f'{100 * np.mean(st < 500):.1f}'])
    t_draws = table(['<tr><th>Sampler</th><th>Draws scored (%)</th><th>Fewest scored on one molecule</th>'
                     '<th>Severe overlap, raw draws (% of scored, median over molecules)</th><th>Median FIRE steps</th>'
                     '<th>Converged before 500 steps (%)</th></tr>'], rows, 'num')

    # Table 3: samplers
    rows = []
    for r in smp:
        st = {'in draft': 'in this draft'}.get(r['status'], r['status'].replace(
            'running locally (CPU), after the first pass', 'running locally').replace(
            'running on the cluster; local relax and score to follow', 'drawing on cluster').replace(
            'drawn on the cluster; scoring route still to build', 'drawn; scoring route to build'))
        kind = {'ours': 'this work'}.get(r['kind'], r['kind'])
        rows.append([esc(SHORT.get(r['sampler'], r['sampler'])), kind, esc(r['draws from']), st])
    t_smp = table(['<tr><th>Sampler</th><th>Type</th><th>Draws (500 per molecule)</th><th>Status</th></tr>'], rows,
                  'txt')

    # Table 4: molecules not in this draft
    why = lambda s: ('first pass running' if s.startswith('pending: first pass') else  # noqa: E731
                     'fewer than 3 heavy atoms (crystal frame undefined)' if s.startswith('excluded') else
                     'rerun pending after a frame-construction fix' if s.startswith('pending: rerun') else
                     'no identity tolerance (9 calibration pairs pass, 10 needed)' if s.startswith('no usable') else s)
    rows = [[esc(r['molecule']), r['stratum'], r['heavy_atoms'], why(r['status'])]
            for r in mols_all if r['status'] != 'in draft']
    t_mol = table(['<tr><th>Molecule</th><th>Stratum</th><th>Heavy atoms</th><th>Reason</th></tr>'], rows, 'txt')

    css = """
@page { size: Letter; margin: 15mm 15mm 15mm 15mm; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 9.3pt; color: #1a1a1a; line-height: 1.32; }
h1 { font-size: 16pt; margin: 0 0 2pt 0; }
.sub { color: #555; font-size: 9pt; margin-bottom: 8pt; }
h2 { font-size: 11pt; margin: 12pt 0 4pt 0; border-bottom: 0.6pt solid #bbb; padding-bottom: 2pt; }
dl { margin: 0; display: grid; grid-template-columns: 8.2em 1fr; column-gap: 8pt; row-gap: 3pt; font-size: 8.8pt; }
dt { font-weight: bold; } dd { margin: 0; }
table { border-collapse: collapse; width: 100%; font-size: 8.2pt; margin: 4pt 0 2pt 0; }
th, td { padding: 2.5pt 5pt; border-bottom: 0.5pt solid #ddd; vertical-align: top; }
thead th { border-bottom: 0.8pt solid #888; font-weight: bold; text-align: right; }
table.num td { text-align: right; white-space: nowrap; } td:first-child { white-space: nowrap; }
table.num td:first-child, table.num th:first-child { text-align: left; }
table.txt th, table.txt td { text-align: left; }
.cap { font-size: 8.4pt; color: #333; margin: 3pt 0 10pt 0; }
.cap b { color: #000; }
figure { margin: 6pt 0 0 0; break-inside: avoid; }
figure svg { max-width: 100%; height: auto; display: block; margin: 0 auto; }
.blk { break-inside: avoid; } .pb { break-before: page; }
"""
    fig_n = iter(range(1, 30))
    tab_n = iter(range(1, 30))
    cap = lambda title, text: f'<div class="cap"><b>Figure {next(fig_n)}. {title}</b> {text}</div>'  # noqa: E731
    tcap = lambda title, text: f'<div class="cap"><b>Table {next(tab_n)}. {title}</b> {text}</div>'  # noqa: E731
    B = '500 draws per sampler and molecule'
    caps = [
        cap('Window modes found against draws and against relaxation steps, identity radius, all space groups.',
            f'Mean over {n_mol} molecules; per molecule, the expected share over random subsets of the draws. {B}.'),
        cap('Window modes found against relaxation steps, one line per number of draws, identity radius.',
            f'Mean over {n_mol} molecules; lighter lines: fewer draws (N = 50, 100, 200, 500).'),
        cap('Landscape covered against kernel width, raw and after relaxation, all space groups.',
            f'All 500 draws per sampler; mean over {n_mol} molecules. Dotted line: one identity tolerance.'),
        cap('Landscape covered against draws, after relaxation, Boltzmann-weighted.',
            f'Mean over {n_mol} molecules; per molecule, the mean over 50 random subsets of N draws.'),
        cap('Window modes found against energy calls, after relaxation, identity radius, all space groups.',
            f'Median over {n_mol} molecules; at each call count, the relaxation depth (0&ndash;500 steps) with the '
            'highest coverage. Curves end at the calls the sampler spent on all 500 draws.'),
        cap('Reach on the all-groups window, split by space group, after relaxation.', f'Mean over {n_mol} molecules; '
            f'bars: 95% t-interval. Per molecule, {n_all:.0f} window modes on average, {n_out:.0f} of them outside the '
            f'four groups. Bottom right: {N_EQ} draws per sampler drawn at random from those whose relaxed structure '
            f'lands in the four groups (median over 200 orders), on the {len(eq_mols)} molecules where every sampler '
            f'has {N_EQ} such draws.'),
        cap('Reach per molecule inside and outside the four groups, after relaxation.', 'Rows sorted by MXtalGFlow '
            'reach inside the four groups within each stratum. Hollow marker: the sampler&rsquo;s training set '
            'contains that molecule&rsquo;s experimental crystal.'),
        cap('Reach against the number of window modes, after relaxation, all space groups.',
            f'One point per sampler and molecule ({n_mol} molecules).'),
        cap('Energy of draws above the lowest reference minimum, raw and after relaxation.', 'All molecules '
            'pooled. Box: 25th&ndash;75th percentile; line: median; whiskers: 5th&ndash;95th percentile. Raw panel '
            'on a log scale.')]
    tcaps = [
        tcap('Space group of draws.', f'Mean over {n_mol} molecules, % of scored draws. Drawn: the group the sampler '
             'generated in (PackFlow: P1 cells). Relaxed: spglib at 0.5 &Aring; on the relaxed structure.'),
        tcap('Draws and relaxation.', 'Scored: draws that parse to a valid crystal and rebuild with Day&rsquo;s '
             'conformer; unscored draws count as misses. FIRE steps and convergence pooled over scored draws of all '
             'molecules.')]
    maps_html = ''.join(
        f'<div class="blk"><figure>{svg(f)}</figure>'
        + cap(f'Structure map of {m}, raw and after relaxation.',
              'UMAP of RDF features (Manhattan distance between features equals the benchmark RDF distance). Left: '
              f'density of the {nw} window minima, each weighted by its 300 K Boltzmann factor (darker = more weight); '
              'inset: the molecule. '
              'Right: the same density as dark outlines, with the density of the sampler&rsquo;s draws as filled '
              'colour (darker = denser). One column per sampler.') + '</div>'
        for m, (f, nw) in maps)
    tcaps += [tcap('Samplers.', 'P1 cells of 2/4/8 molecules: 142/328/30 draws per molecule, no symmetry imposed. '
                   f'Four space groups: {SG4}.'), tcap('Molecules not in this draft.', '')]
    body = f"""
<h1>CSP generators on Day&rsquo;s landscapes: small tier, interim</h1>
<div class="sub">{a.date} &middot; {n_mol} of 38 molecules &middot; {n_in} of {len(smp)} samplers &middot; {B}
&middot; relaxation and scoring energy: our FF</div>

<h2>Definitions</h2>
<dl>
<dt>Our FF</dt><dd>Force field for all relaxation and scoring here (exp-6, parameter set tuned_v2). Buckingham pairs A&nbsp;e<sup>&minus;Br</sup>
&minus; C/r<sup>6</sup> on FIT atom types (switched off over 9&ndash;10 &Aring;, with a long-range dispersion tail)
plus shifted-force Coulomb between MMFF94 charges scaled by 0.849. Parameters refitted to MACE-CSP + D3(BJ) energies
and cell gradients on 104 Day molecules. kJ/mol per molecule.</dd>
<dt>FIT+DMA</dt><dd>Day&rsquo;s energy model: FIT empirical exp-6 repulsion&ndash;dispersion plus distributed-multipole
electrostatics from the molecular wavefunction (DMACRYS).</dd>
<dt>&Delta;-ML</dt><dd>Day&rsquo;s machine-learned correction of FIT+DMA energies toward periodic DFT (B86bPBE+XDM);
covers part of some landscapes.</dd>
<dt>MACE-CSP</dt><dd>Machine-learned interatomic potential for molecular crystals (MACE-CSP-25.2, with D3(BJ)
dispersion). Planned replacement for our FF as the relaxation and scoring energy; not used here.</dd>
<dt>Tolerance</dt><dd>Per molecule, the largest RDF distance at which the fitted probability that a structure and a
reference minimum match under COMPACK (at least 15 of a 20-molecule shell overlaid, 30% and 30&deg; tolerances) is at
least 0.9. Fitted on about 170 structure&ndash;minimum pairs spread over RDF distance.</dd>
<dt>Window mode</dt><dd>Day&rsquo;s minima relaxed in our FF and merged at the tolerance. A mode is in the window when it lies within 8 kJ/mol of
the landscape minimum under FIT+DMA and under &Delta;-ML (FIT+DMA alone where &Delta;-ML does not cover it).</dd>
<dt>Reach</dt><dd>Percentage of window modes within the identity tolerance of at least one relaxed draw free of severe
van der Waals overlap.</dd>
<dt>Landscape covered</dt><dd>Kernel coverage with no discrete modes: &Sigma;<sub>i</sub> w<sub>i</sub>
exp(&minus;d<sub>i</sub><sup>2</sup> / 2s<sup>2</sup>) over the Day minima i in window modes, with d<sub>i</sub> the RDF
distance from minimum i to its nearest draw and s the kernel width, both in tolerances. w<sub>i</sub>: 300 K Boltzmann
factor on Day&rsquo;s energy (&Delta;-ML, FIT+DMA where none), normalised; or 1 / (number of minima).</dd>
<dt>Inside / outside</dt><dd>A window mode is inside the four groups when one of its members is in {SG4}, the groups
MXtalGFlow and the four-group random search draw in.</dd>
</dl>

<h2>Coverage</h2>
<div class="blk"><figure>{svg(f_axes)}</figure>
{caps[0]}</div>
<div class="blk"><figure>{svg(f_EN)}</figure>
{caps[1]}</div>
<div class="blk"><figure>{svg(f_kw)}</figure>
{caps[2]}</div>
<div class="blk"><figure>{svg(f_kn)}</figure>
{caps[3]}</div>
<div class="blk"><figure>{svg(f_eff)}</figure>
{caps[4]}</div>

<h2 class="pb">Space groups</h2>
<div class="blk"><figure>{svg(f_split)}</figure>
{caps[5]}</div>
<div class="blk">{t_land}
{tcaps[0]}</div>
<div class="blk"><figure>{svg(f_mol)}</figure>
{caps[6]}</div>
<div class="blk"><figure>{svg(f_modes)}</figure>
{caps[7]}</div>

<h2>Draws and relaxation</h2>
<div class="blk"><figure>{svg(f_en)}</figure>
{caps[8]}</div>
<div class="blk">{t_draws}
{tcaps[1]}</div>

<h2 class="pb">Structure maps</h2>
{maps_html}

<h2>Coverage of this draft</h2>
<div class="blk">{t_smp}
{tcaps[2]}</div>
<div class="blk">{t_mol}
{tcaps[3]}</div>
"""
    hp = os.path.join(a.out, 'report.html')
    with open(hp, 'w', encoding='utf-8') as fh:
        fh.write(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Day benchmark, small tier</title>'
                 f'<style>{css}</style></head><body>{body}</body></html>')
    pdf = os.path.abspath(os.path.join(a.out, 'report.pdf'))
    subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--no-pdf-header-footer',
                    f'--print-to-pdf={pdf}', 'file:///' + os.path.abspath(hp).replace('\\', '/')], check=True,
                   capture_output=True)
    print(f'wrote {hp}\nwrote {pdf}')


if __name__ == '__main__':
    main()
