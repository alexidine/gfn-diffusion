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
         'random search, four groups': ('#4d4d4d', 'h'), 'random search, all groups': ('#a6a6a6', 'p')}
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


def fig_reach(out, reach, samplers, mols):
    """per-molecule reach, both views; rows grouped by stratum, sorted by our reach"""
    plt = mpl()
    by = {(r['sampler'], r['molecule']): r for r in reach}
    order = []
    for st in ('unseen', 'seen'):
        ms = [m for m in mols if mols[m]['stratum'] == st]
        order += sorted(ms, key=lambda m: -num(by[(OURS, m)]['reach']))
    n_un = sum(mols[m]['stratum'] == 'unseen' for m in order)
    y = {m: i + (1 if i >= n_un else 0) for i, m in enumerate(order)}  # one blank row between strata
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.9), sharey=True)
    for ax, col, title in zip(axes, ('reach', 'reach_4g'), ('All space groups', 'Four space groups')):
        for m in order:
            ax.axhline(y[m], color='#f0f0f0', lw=0.6, zorder=0)
        for s in samplers:
            c, mk = STYLE.get(s, ('#000000', 'o'))
            for m in order:
                r = by.get((s, m))
                if r is None:
                    continue
                trained = r['trained'] == 'yes'
                ax.scatter(num(r[col]), y[m], s=22, marker=mk, zorder=3, linewidths=0.9,
                           facecolors='white' if trained else c, edgecolors=c)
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
    return save(fig, out, 'fig_reach.svg')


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


def fig_mean(out, reach, samplers):
    """mean reach per sampler with a 95% t-interval over molecules, both views"""
    from scipy import stats
    plt = mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.42 * len(samplers) + 0.7), sharey=True)
    for ax, col, title in zip(axes, ('reach', 'reach_4g'), ('All space groups', 'Four space groups')):
        for i, s in enumerate(samplers):
            v = np.array([num(r[col]) for r in reach if r['sampler'] == s])
            v = v[np.isfinite(v)]
            m, h = v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            c, mk = STYLE.get(s, ('#000000', 'o'))
            ax.plot([m - h, m + h], [i, i], color=c, lw=2, solid_capstyle='butt')
            ax.plot(m, i, marker=mk, color=c, ms=7, mec='white', mew=1.2)
            ax.text(m + h + 1.2, i, f'{m:.1f}', va='center', fontsize=7.5, color='#222222')
        ax.set_xlim(0, 70)
        ax.set_xlabel('mean reach over molecules (%)')
        ax.set_title(title, loc='left')
        ax.grid(axis='x')
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(samplers)))
    axes[0].set_yticklabels([SHORT.get(s, s) for s in samplers])
    axes[0].set_ylim(len(samplers) - 0.5, -0.6)
    axes[0].tick_params(axis='y', length=0)
    return save(fig, out, 'fig_mean.svg')


def fig_map(out, land_dir, mol, names):
    """UMAP of one molecule's structures by RDF features: one column per sampler, raw draws (top) and relaxed draws
    (bottom); grey squares: Day's minima relaxed under exp-6; circles: window modes, open when no draw of that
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
    hs = [plt.Line2D([], [], ls='', marker='s', color='#d9d9d9', ms=4, label='Day minimum (exp-6 relaxed)'),
          plt.Line2D([], [], ls='', marker='o', mfc='white', mec='#222222', ms=4, label='window mode, not matched'),
          plt.Line2D([], [], ls='', marker='o', color='#222222', ms=4, label='window mode, matched'),
          plt.Line2D([], [], ls='', marker='o', color='#888888', ms=2.5, label='draw')]
    fig.legend(handles=hs, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.04), fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return save(fig, out, f'fig_map_{mol}.svg')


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

    f_mean = fig_mean(a.out, reach, samplers)
    f_mol = fig_reach(a.out, reach, samplers, mols)
    f_modes = fig_modes(a.out, reach, mols, samplers)
    f_eff = fig_effort(a.out, effort, samplers)
    f_rad = fig_radius(a.out, rr, samplers)
    f_en = fig_energy(a.out, energy, samplers)
    land = os.path.join(interim, 'landscape')
    maps = [(m, fig_map(a.out, land, m, KEYNAME)) for m in a.maps.split(',')
            if os.path.exists(os.path.join(land, f'map_{m}.csv'))]

    # Table 1: draw quality and relaxation effort
    led = {}
    for r in ledger:
        d = led.setdefault(r['sampler'], [0, 0, {}])
        d[0] += int(r['draws'])
        d[1] += int(r['rebuilt'])
        d[2][r['molecule']] = int(r['rebuilt'])
    scd, s4 = {r['sampler']: r for r in sc}, {r['sampler']: r for r in sc4}
    rows = []
    for s in samplers:
        r, d, st = scd[s], led[s], steps.get(s, np.array([np.nan]))
        low = min(d[2], key=d[2].get)
        rows.append([esc(SHORT.get(s, s)), f'{100 * d[1] / d[0]:.1f}', f'{d[2][low]} ({low})', r['severe_raw'],
                     f'{np.median(st):.0f}', f'{100 * np.mean(st < 500):.1f}', r['boltzmann_mass'],
                     s4[s]['boltzmann_mass'], r['effective_modes']])
    t1 = table(['<tr><th>Sampler</th><th>Draws scored (%)</th><th>Fewest scored on one molecule</th>'
                '<th>Severe overlap, raw draws (% of scored)</th><th>Median FIRE steps</th>'
                '<th>Converged before 500 steps (%)</th><th>Boltzmann mass found, all groups (%)</th>'
                '<th>Boltzmann mass found, four groups (%)</th><th>Effective modes among hits</th></tr>'], rows, 'num')

    # Table 2: samplers
    rows = []
    for r in smp:
        st = {'in draft': 'in this draft'}.get(r['status'], r['status'].replace(
            'running locally (CPU), after the first pass', 'running locally').replace(
            'running on the cluster; local relax and score to follow', 'drawing on cluster').replace(
            'drawn on the cluster; scoring route still to build', 'drawn; scoring route to build'))
        kind = {'ours': 'this work'}.get(r['kind'], r['kind'])
        rows.append([esc(SHORT.get(r['sampler'], r['sampler'])), kind, esc(r['draws from']), st])
    t2 = table(['<tr><th>Sampler</th><th>Type</th><th>Draws (500 per molecule)</th><th>Status</th></tr>'], rows, 'txt')

    # Table 3: molecules not in this draft
    why = lambda s: ('first pass running' if s.startswith('pending: first pass') else  # noqa: E731
                     'fewer than 3 heavy atoms (crystal frame undefined)' if s.startswith('excluded') else
                     'rerun pending after a frame-construction fix' if s.startswith('pending: rerun') else
                     'no identity tolerance (9 calibration pairs pass, 10 needed)' if s.startswith('no usable') else s)
    rows = [[esc(r['molecule']), r['stratum'], r['heavy_atoms'], why(r['status'])]
            for r in mols_all if r['status'] != 'in draft']
    t3 = table(['<tr><th>Molecule</th><th>Stratum</th><th>Heavy atoms</th><th>Reason</th></tr>'], rows, 'txt')

    css = """
@page { size: Letter; margin: 15mm 15mm 15mm 15mm; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 9.3pt; color: #1a1a1a; line-height: 1.32; }
h1 { font-size: 16pt; margin: 0 0 2pt 0; }
.sub { color: #555; font-size: 9pt; margin-bottom: 8pt; }
h2 { font-size: 11pt; margin: 12pt 0 4pt 0; border-bottom: 0.6pt solid #bbb; padding-bottom: 2pt; }
dl { margin: 0; display: grid; grid-template-columns: 7.2em 1fr; column-gap: 8pt; row-gap: 3pt; font-size: 8.8pt; }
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
    fig_n = iter(range(1, 20))
    cap = lambda title, text: f'<div class="cap"><b>Figure {next(fig_n)}. {title}</b> {text}</div>'  # noqa: E731
    caps = [cap('Mean reach per sampler, after relaxation.', f'{n_mol} molecules. Bars: 95% t-interval over molecules.'),
            cap('Reach per molecule, after relaxation.', 'Left: all space groups; right: four space groups. Rows sorted '
                'by MXtalGFlow reach within each stratum. Hollow marker: the sampler&rsquo;s training set contains that '
                'molecule&rsquo;s experimental crystal.'),
            cap('Reach against the number of window modes, after relaxation, all space groups.',
                f'One point per sampler and molecule ({n_mol} molecules).'),
            cap('Window modes found against energy calls, after relaxation, all space groups.',
                f'Median over {n_mol} molecules; at each call count, the relaxation depth (0&ndash;500 steps) with the '
                'highest coverage. Curves end at the calls the sampler spent on all 500 draws.'),
            cap('Window modes with a draw within a radius of RDF distance, raw and after relaxation, all space groups.',
                f'Mean over {n_mol} molecules. Radius in units of each molecule&rsquo;s identity tolerance; 1 tolerance '
                'after relaxation is reach. No severe-overlap filter.'),
            cap('Energy of draws above the lowest reference minimum, raw and after relaxation.', 'All molecules '
                'pooled. Box: 25th&ndash;75th percentile; line: median; whiskers: 5th&ndash;95th percentile. Raw panel '
                'on a log scale.')]
    maps_html = ''.join(
        f'<div class="blk"><figure>{svg(f)}</figure>'
        + cap(f'Structure map of {m} ({mols[m]["window_modes"]} window modes).',
              'UMAP of RDF features (Manhattan distance between features equals the benchmark RDF distance) of '
              'Day&rsquo;s minima and every draw. One column per sampler; top row raw draws, bottom row relaxed draws. '
              'A window mode is filled when a draw of that row is within the identity tolerance of it.') + '</div>'
        for m, f in maps)
    body = f"""
<h1>CSP generators on Day&rsquo;s landscapes: small tier, interim</h1>
<div class="sub">{a.date} &middot; {n_mol} of 38 molecules &middot; {n_in} of {len(smp)} samplers &middot;
relaxation and scoring energy: exp-6 (tuned_v2)</div>

<h2>Definitions</h2>
<dl>
<dt>Molecules</dt><dd>38 from Day&rsquo;s 1,007 rigid-molecule CSP landscapes: 19 <i>unseen</i> (absent from the
training data of the Clari line or of OXtal) and 19 <i>seen</i>, drawn at random.</dd>
<dt>Raw draw</dt><dd>A sampler&rsquo;s crystal with Day&rsquo;s rigid conformer fitted into its cell; no relaxation.
500 per sampler and molecule.</dd>
<dt>Relaxed draw</dt><dd>A raw draw after FIRE relaxation under exp-6: rigid molecules; cell lengths and angles,
molecule positions and orientations free; up to 500 steps, stopping once every force is at most 1.93 kJ/mol per
&Aring; (per radian for rotations and cell angles).</dd>
<dt>FIRE</dt><dd>Fast Inertial Relaxation Engine (Bitzek et al., 2006): damped-dynamics minimiser. Moves along the
force with inertia and steers the velocity toward the force; lengthens the step while motion stays aligned with the
force, and stops and halves the step when it turns against it.</dd>
<dt>exp-6 (tuned_v2)</dt><dd>Energy for all relaxation and scoring here. Buckingham pairs A&nbsp;e<sup>&minus;Br</sup>
&minus; C/r<sup>6</sup> on FIT atom types (switched off over 9&ndash;10 &Aring;, with a long-range dispersion tail)
plus shifted-force Coulomb between MMFF94 charges scaled by 0.849. Parameters refitted to MACE-CSP + D3(BJ) energies
and cell gradients on 104 Day molecules. kJ/mol per molecule.</dd>
<dt>FIT+DMA</dt><dd>Day&rsquo;s energy model: FIT empirical exp-6 repulsion&ndash;dispersion plus distributed-multipole
electrostatics from the molecular wavefunction (DMACRYS).</dd>
<dt>&Delta;-ML</dt><dd>Day&rsquo;s machine-learned correction of FIT+DMA energies toward periodic DFT (B86bPBE+XDM);
covers part of some landscapes.</dd>
<dt>MACE-CSP</dt><dd>Machine-learned interatomic potential for molecular crystals (MACE-CSP-25.2, with D3(BJ)
dispersion). Planned replacement for exp-6 as the relaxation and scoring energy; not used here.</dd>
<dt>Window mode</dt><dd>Day&rsquo;s minima relaxed under exp-6 and merged at a per-molecule identity tolerance (RDF
distance, calibrated against COMPACK at 15 of 20 molecules). A mode is in the window when it lies within 8 kJ/mol of
the landscape minimum under FIT+DMA and under &Delta;-ML (FIT+DMA alone where &Delta;-ML does not cover it).</dd>
<dt>Reach</dt><dd>Percentage of window modes within the identity tolerance of at least one relaxed draw free of severe
van der Waals overlap.</dd>
<dt>Views</dt><dd><i>All space groups</i>: every window mode. <i>Four space groups</i>: window modes in {SG4} only,
the groups MXtalGFlow and the four-group random search draw in.</dd>
</dl>

<h2>Coverage after relaxation</h2>
<figure>{svg(f_mean)}</figure>
{caps[0]}

<figure class="pb">{svg(f_mol)}</figure>
{caps[1]}

<div class="blk"><figure>{svg(f_modes)}</figure>
{caps[2]}</div>

<div class="blk"><figure>{svg(f_eff)}</figure>
{caps[3]}</div>

<h2>Raw and relaxed draws</h2>
<div class="blk"><figure>{svg(f_rad)}</figure>
{caps[4]}</div>

<div class="blk"><figure>{svg(f_en)}</figure>
{caps[5]}</div>

<div class="blk">{t1}
<div class="cap"><b>Table 1. Draws, relaxation and quality.</b> Scored: draws that parse to a valid crystal and
rebuild with Day&rsquo;s conformer; unscored draws count as misses. FIRE steps and convergence pooled over scored
draws of all molecules; other columns are medians over molecules. Boltzmann mass: share of the window&rsquo;s 300 K
Boltzmann weight in modes found after relaxation. Effective modes: 1 / &Sigma; (share of hits per mode)<sup>2</sup>.
</div></div>

<h2 class="pb">Structure maps</h2>
{maps_html}

<h2>Coverage of this draft</h2>
<div class="blk">{t2}
<div class="cap"><b>Table 2. Samplers.</b> P1 cells of 2/4/8 molecules: 142/328/30 draws per molecule, no symmetry
imposed. Four space groups: {SG4}.</div></div>
<div class="blk">{t3}
<div class="cap"><b>Table 3. Molecules not in this draft.</b></div></div>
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
