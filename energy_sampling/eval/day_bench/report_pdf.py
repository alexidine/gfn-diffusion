"""Small-tier benchmark report as a PDF, from the CSVs ``interim_dash`` writes (no recomputation).

Reads DASH (``small_dec17_clean/dash``), writes OUT/report.html, OUT/fig_*.svg and OUT/report.pdf (Chrome headless
prints the HTML). Figures are matplotlib SVG with text kept as text, so the PDF stays vector.

usage (from energy_sampling/):
    python -m eval.day_bench.report_pdf DASH OUT [--maps dikpip,jonsio,xuldud]
"""
import argparse
import csv
import html
import os
import re
import subprocess

import numpy as np

from eval.day_bench.protocol_report import SAMPLER_NAMES as KEYNAME  # score label -> display name
from eval.day_bench.report_stats import COUNTS, N_REF, N_WEIGHT, ideal

OURS = 'MXtalGFlow'
#: fixed per-sampler colour and marker; colour follows the sampler, never its rank. The eight generators take the
#: dataviz reference hues with three re-stepped (Clari-H ochre, SALA purple, MolCrystalFlow maroon) so that every pair
#: of the eight clears the normal-vision floor (worst pair 14.0, CrystAF-UMA vs PackFlow; the reference set's worst
#: was 9.4, MolCrystalFlow vs PackFlow); eight hues cannot all separate under colour-vision deficiency, so the marker
#: shape is the second encoding. Random search is grey (dark: four groups; light: all groups); OXtal (not scored yet)
#: is brown.
STYLE = {OURS: ('#257de0', 'o'), 'PackFlow': ('#f47230', 's'), 'Clari-M': ('#00b894', 'D'),
         'Clari-H': ('#c9b100', 'v'), 'CrystAF-UMA': ('#ee7fac', 'P'), 'Packora-L': ('#008a17', 'X'),
         'SALA': ('#8e3fbf', '^'), 'MolCrystalFlow': ('#a3162b', '<'), 'OXtal': ('#8c564b', '>'),
         'random search, four groups': ('#595959', 'h'), 'random search, all groups': ('#a6a6a6', 'p')}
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
    plt.rcParams.update({'svg.fonttype': 'none', 'font.family': 'Arial', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
                         'mathtext.default': 'regular', 'font.size': 8,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666',
                         'axes.linewidth': 0.6, 'xtick.color': '#444444', 'ytick.color': '#444444',
                         'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.labelcolor': '#222222',
                         'axes.titlesize': 9, 'axes.titleweight': 'bold', 'legend.frameon': False,
                         'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})
    return plt


def save(fig, out, name, letters=True):
    """write the figure; every panel gets a letter (reading order) unless there is one panel or ``letters`` is False"""
    axes = [ax for ax in fig.axes if ax.get_visible() and ax.get_subplotspec() is not None]
    if letters and len(axes) > 1:
        fig.canvas.draw()
        where = [ax.get_subplotspec() for ax in axes]
        order = sorted(range(len(axes)), key=lambda i: (-round(where[i].get_position(fig).y1, 2), where[i].get_position(fig).x0)
                       if where[i] is not None else (0, 0))
        for k, i in enumerate(order):
            axes[i].annotate(chr(65 + k) if k < 26 else 'A' + chr(65 + k - 26), xy=(0, 1), xycoords='axes fraction', textcoords='offset points',
                             xytext=(-24, 5) if any(t.get_visible() and t.get_text() for t in axes[i].get_yticklabels())
                             and not axes[i].get_title(loc='left') else (-7, 4),
                             fontsize=9, fontweight='bold', ha='right', va='bottom', color='#000000')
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
        ax.set_xlabel('modes found (%)')
        ax.set_title(title, loc='left')
        ax.grid(axis='x')
        ax.set_axisbelow(True)
    axes[0].set_yticks([y[m] for m in order])
    axes[0].set_yticklabels(order, fontsize=7)
    axes[0].set_ylim(len(order) + 0.5, -1.5)
    for ax in axes:
        ax.tick_params(axis='y', length=0)
    axes[0].text(-0.27, (n_un - 1) / 2, f'not in both ({n_un})', rotation=90, va='center', ha='center',
                 transform=axes[0].get_yaxis_transform(), fontsize=8, color='#444444')
    axes[0].text(-0.27, n_un + 1 + (len(order) - n_un - 1) / 2, f'Clari and OXtal trained on ({len(order) - n_un})', rotation=90,
                 va='center', ha='center', transform=axes[0].get_yaxis_transform(), fontsize=8, color='#444444')
    hs = [plt.Line2D([], [], ls='', marker=STYLE[s][1], color=STYLE[s][0], ms=5, label=SHORT.get(s, s))
          for s in samplers]
    hs.append(plt.Line2D([], [], ls='', marker='o', mfc='white', mec='#666666', ms=5,
                         label='hollow: sampler trained on this molecule'))
    fig.legend(handles=hs, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 0.03), fontsize=7.5, handletextpad=0.3)
    return save(fig, out, name)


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
            ax.set_xlim(0, 62)
            for i, s in enumerate(present):  # a whisker past the axis ends in an arrow
                if num(next(r for r in energy if r['sampler'] == s and r['stage'] == stage)['p95']) > 62:
                    ax.plot(61.2, i, marker='>', color=STYLE[s][0], ms=4, clip_on=False)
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
    """per panel (title, {row: per-molecule values}, x label, x max): mean over molecules with a 95% t-interval; a row is a
    sampler, or (sampler, label)"""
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
            c, mk = STYLE.get(s if isinstance(s, str) else s[0], ('#000000', 'o'))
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
        row[0].set_yticklabels([SHORT.get(s, s) if isinstance(s, str) else s[1] for s in samplers])
        row[0].set_ylim(len(samplers) - 0.5, -0.6)
    fig.tight_layout()
    return save(fig, out, name)


CUBE = {}  # (sampler, depth, draws) -> modes found (%) per molecule, at the identity radius; filled on first use


def cube_mean(cube, s, E, N, r):
    if not CUBE:
        for x in cube:
            if x['r'] == '1.0':
                CUBE.setdefault((x['sampler'], x['E'], x['N']), []).append(num(x['modes']))
    assert r == '1.0'
    return np.mean(CUBE[s, E, N]) if (s, E, N) in CUBE else np.nan


def legend_below(fig, plt, samplers, y=-0.02, ncol=4, **kw):
    hs = [plt.Line2D([], [], lw=2, marker=STYLE[s][1], color=STYLE[s][0], ms=4.5, label=SHORT.get(s, s))
          for s in samplers]
    fig.legend(handles=hs, loc='upper center', ncol=ncol, bbox_to_anchor=(0.5, y), fontsize=7.5, handletextpad=0.4, **kw)


def calls_curves(interim, mols):
    """{sampler: {molecule: (calls [k], modes found % [k], calls spent on all draws)}}: per molecule, the coverage at
    each cumulative call count with the best relaxation depth there (``protocol_report``'s effort table)"""
    out = {}
    for m in mols:
        d = os.path.join(interim, m, 'report_allgroups')
        spent = {r['source']: num(r['calls to depth 500']) for r in read(os.path.join(d, 'protocol_ledger_15of20.csv'))}
        for r in read(os.path.join(d, 'protocol_effort_15of20.csv')):
            if r['share'] != 'window modes':
                continue
            x = [k for k in r if k.isdigit()]
            out.setdefault(KEYNAME[r['source']], {})[m] = (np.array([float(k) for k in x]),
                                                           np.array([100 * num(r[k]) for k in x]), spent[r['source']])
    return out


def scored(curves, s, E, N):
    """mean over molecules of the coverage score (``report_stats``) of ``N`` draws relaxed at most ``E`` steps"""
    return np.mean([num(r['score']) for r in curves if r['sampler'] == s and r['depth'] == str(E) and r['draws'] == str(N)])


def fig_axes(out, cube, curves, calls, spend, samplers):
    """top row: % of modes found against draws (500 steps), relaxation steps (500 draws) and energy calls (best depth);
    bottom row: the size-corrected score against draws (500 steps), and at 100 draws against steps and energy calls"""
    plt = mpl()
    Ns = sorted({int(x['N']) for x in cube})
    Es = sorted({int(x['E']) for x in cube})
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.7))
    for s in samplers:
        c, mk = STYLE.get(s, ('#000000', 'o'))
        kw = dict(color=c, lw=1.8, marker=mk)
        axes[0, 0].plot(Ns, [cube_mean(cube, s, '500', str(n), '1.0') for n in Ns], ms=2.6, **kw)
        axes[0, 1].plot(Es, [cube_mean(cube, s, str(e), '500', '1.0') for e in Es], ms=4, **kw)
        got = list(calls[s].values())
        end = np.median([g[2] for g in got])
        x, y = got[0][0], np.mean([g[1] for g in got], 0)
        k = x <= end * 1.13  # the grid point next to the median spend
        axes[0, 2].plot(np.r_[0, x[k]] / 1000, np.r_[0, y[k]], color=c, lw=1.8)
        axes[0, 2].plot(x[k][-1] / 1000, y[k][-1], color=c, marker=mk, ms=4.5)
        axes[1, 0].plot(COUNTS, [scored(curves, s, 500, n) for n in COUNTS], ms=2.6, **kw)
        at = [scored(curves, s, e, N_REF) for e in Es]
        axes[1, 1].plot(Es, at, ms=4, **kw)
        axes[1, 2].plot([np.mean(spend[s][e]) * N_REF / 1000 for e in Es], at, ms=4, **kw)
    for ax, lab in zip(axes.flat, ('draws', 'relaxation steps (at most)', 'energy calls per molecule (thousands)', 'draws',
                                   'relaxation steps (at most)', 'energy calls for 100 draws (thousands)')):
        ax.set_xlabel(lab)
        ax.set_xlim(0, None)
        ax.set_ylim(0, 100)
        ax.grid(True)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylabel('modes found (%)')
    axes[1, 0].set_ylabel('coverage score (%)')
    fig.tight_layout(w_pad=1.4)
    legend_below(fig, plt, samplers)
    return save(fig, out, 'fig_axes.svg')


def fig_grid(out, curves, mols, samplers, ncols=6):
    """one panel per molecule: coverage score against draws, one line per sampler, the molecule drawn; fewest modes first"""
    plt = mpl()
    order = sorted(mols, key=lambda m: num(mols[m]['window_modes']))
    nrows = int(np.ceil(len(order) / ncols))
    val = {(r['sampler'], r['molecule'], int(r['draws'])): num(r['score']) for r in curves if r['depth'] == '500'}
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 1.36 * nrows), sharex=True, sharey=True)
    for ax in axes.flat[len(order):]:
        ax.set_visible(False)
    for i, m in enumerate(order):
        ax, K = axes.flat[i], int(mols[m]['window_modes'])
        for s in samplers:
            if (s, m, 1) in val:
                ax.plot(COUNTS, [val[s, m, n] for n in COUNTS], color=STYLE[s][0], lw=1.3)
        ins = ax.inset_axes([0.60, 0.60, 0.42, 0.42])
        ins.imshow(mol_image(mols[m]['smiles']), interpolation='none')
        ins.set_axis_off()
        ax.set_title(f'{m} ({K})', fontsize=7, fontweight='normal', loc='left', pad=2)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.set_xlim(0, 102)
        ax.set_xticks([0, 50, 100])
        ax.tick_params(labelsize=6.5)
        ax.grid(True)
        ax.set_axisbelow(True)
        if i + ncols >= len(order):
            ax.tick_params(labelbottom=True)
    fig.supylabel('coverage score (%)', fontsize=8)
    fig.supxlabel('draws', fontsize=8)
    fig.tight_layout(h_pad=0.5, w_pad=0.4)
    legend_below(fig, plt, samplers)
    return save(fig, out, 'fig_grid.svg', letters=False)


TOY_TOL, TOY_WINDOW = 0.55, 8.0


def toy_landscape():
    """(x grid, energy, minima x, minima energy, mode label per minimum, in-window flag per mode) of the 1D toy, with
    the benchmark's own merging (``protocol_report.modes``) on distance |x_i - x_j|"""
    from eval.day_bench.protocol_report import modes
    x = np.linspace(0, 10, 4001)
    wells = [(1.1, 6.0, 0.30), (2.75, 18.0, 0.36), (4.35, 13.6, 0.17), (4.80, 12.4, 0.17), (6.35, 5.0, 0.28), (7.75, 14.6, 0.34),
             (9.1, 5.6, 0.30)]
    e = 20.0 - sum(d * np.exp(-(x - c) ** 2 / (2 * w * w)) for c, d, w in wells) + 0.8 * np.sin(1.3 * x)
    i = np.where((e[1:-1] < e[:-2]) & (e[1:-1] < e[2:]))[0] + 1
    i = i[e[i] < 19.0]
    e = e - e[i].min()
    lab = modes(np.abs(x[i][:, None] - x[i][None]), TOY_TOL)
    ok = np.array([e[i][lab == m].min() <= TOY_WINDOW for m in range(lab.max() + 1)])
    return x, e, x[i], e[i], lab, ok


def fig_toy(out):
    """what a mode is, on a 1D landscape: minima, merging at the tolerance, the energy window"""
    plt = mpl()
    x, e, mx, me, lab, ok = toy_landscape()
    on, off = '#0b7285', '#9a9a9a'
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    ax.axhspan(0, TOY_WINDOW, color='#e3f1f3', lw=0)
    ax.axhline(TOY_WINDOW, color=on, lw=0.8, ls='--')
    ax.text(10.1, TOY_WINDOW / 2, 'energy window:\n8 kJ/mol above\nthe lowest minimum', fontsize=7.5, color=on, va='center')
    ax.plot(x, e, color='#333333', lw=1.4)
    n = 0
    for m in sorted(range(lab.max() + 1), key=lambda m: mx[lab == m].min()):
        k = lab == m
        c = on if ok[m] else off
        ax.scatter(mx[k], me[k], s=34, color=c if ok[m] else 'white', edgecolors=c, linewidths=1.2, zorder=4)
        if not ok[m]:
            ax.text(mx[k].mean(), me[k].min() - 0.9, 'outside\nthe window', fontsize=7, color='#6a6a6a', ha='center', va='top')
            continue
        n += 1
        near = (mx[k].min() - TOY_TOL, mx[k].max() + TOY_TOL)
        ax.plot(near, [-1.6, -1.6], color=c, lw=5, solid_capstyle='butt')
        ax.text(np.mean(near), -2.5, f'mode {n}', fontsize=7.5, ha='center', va='top', color='#222222', fontweight='bold')
        if k.sum() > 1:
            ax.annotate('two minima closer than\nthe tolerance: one mode', xy=(mx[k].mean(), me[k].max() + 0.6),
                        xytext=(mx[k].mean(), 19.6), fontsize=7.5, ha='center', va='bottom', color='#222222',
                        arrowprops=dict(arrowstyle='-', color='#777777', lw=0.7))
    ax.text(10.1, -1.6, 'within the tolerance', fontsize=7.5, color=on, va='center')
    ax.plot([8.85, 8.85 + TOY_TOL], [19.6, 19.6], color='#222222', lw=1.4, marker='|', ms=6)
    ax.text(8.85 + TOY_TOL / 2, 20.3, 'tolerance', fontsize=7.5, ha='center', va='bottom')
    ax.set_xlim(0, 10)
    ax.set_ylim(-4.6, 23)
    ax.set_yticks([0, 8, 16])
    ax.set_xticks([])
    ax.spines['bottom'].set_visible(False)
    ax.set_xlabel('structure (one coordinate stands in for RDF distance)')
    ax.set_ylabel('energy (kJ/mol)')
    return save(fig, out, 'fig_toy.svg')


def fig_size(out, size, stats, reach, samplers):
    """per molecule, against its number of modes: modes found (count and share), coverage score, density overlap,
    Wasserstein distance"""
    plt = mpl()
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.5))
    axes[1, 2].set_visible(False)
    ax = axes[0, 0]
    k = np.geomspace(15, 600, 60)
    ax.plot(k, ideal(500, k), color='#999999', lw=0.9, ls='--')
    ax.text(72, 97, '500 ideal\ndraws', fontsize=7, color='#777777', ha='right', va='top')
    for s in samplers:
        pts = [(num(r['modes']), num(r['found'])) for r in stats if r['sampler'] == s]
        ax.scatter(*zip(*pts), s=13, marker=STYLE[s][1], color=STYLE[s][0], lw=0, alpha=0.9)
    ax.set_ylim(0, 100)
    ax.set_xlabel('modes of the molecule')
    ax.set_ylabel('modes found, 500 draws (count)')
    K = {r['molecule']: num(r['modes']) for r in size}
    for ax, rows, col, lab, hi in ((axes[0, 1], reach, 'reach', 'modes found, 500 draws (%)', 100),
                                   (axes[0, 2], stats, 'score', f'coverage score, {N_REF} draws (%)', 100),
                                   (axes[1, 0], stats, 'overlap', 'density overlap (%)', 100),
                                   (axes[1, 1], stats, 'w', 'distance W (tolerances)', None)):
        for s in samplers:
            pts = [(K[r['molecule']], num(r[col])) for r in rows if r['sampler'] == s and r['molecule'] in K]
            ax.scatter(*zip(*pts), s=13, marker=STYLE[s][1], color=STYLE[s][0], lw=0, alpha=0.9)
        ax.set_xlabel('modes of the molecule')
        ax.set_ylabel(lab)
        ax.set_ylim(0, hi)
    for ax in axes.flat:
        ax.set_xscale('log')
        ax.set_xlim(15, 600)
        ax.set_xticks([20, 100, 500])
        ax.set_xticklabels(['20', '100', '500'])
        ax.minorticks_off()
        ax.grid(True)
        ax.set_axisbelow(True)
    fig.tight_layout()
    hs = [plt.Line2D([], [], ls='', marker=STYLE[s][1], color=STYLE[s][0], ms=5, label=SHORT.get(s, s)) for s in samplers]
    fig.legend(handles=hs, loc='center', bbox_to_anchor=(0.85, 0.27), fontsize=8, title='one point per molecule', title_fontsize=7.5)
    return save(fig, out, 'fig_size.svg')


def fig_moves(out, moves):
    """distance between each raw draw and its own relaxed structure, by whether relaxation changed the space group"""
    plt = mpl()
    fig, ax = plt.subplots(figsize=(4.6, 2.1))
    bins = np.arange(0, 12.01, 0.5)
    for flag, c, lab in (('False', '#0b7285', 'group kept'), ('True', '#d9480f', 'group changed')):
        v = np.array([num(r['distance']) for r in moves if r['changed'] == flag])
        ax.hist(np.minimum(v, 11.99), bins=bins, weights=np.full(len(v), 100 / len(v)), histtype='step', lw=1.8, color=c,
                label=f'{lab} ({len(v)} draws)')
        ax.axvline(np.median(v), color=c, lw=1.0, ls='--')
    ax.set_xlim(0, 12)
    ax.set_xlabel('distance from raw draw to its relaxed structure (tolerances)')
    ax.set_ylabel('draws (%)')
    ax.legend(fontsize=7.5)
    return save(fig, out, 'fig_moves.svg')



GROUP_TEX = {1: 'P1', 2: 'P-1', 4: 'P2$_1$', 5: 'C2', 7: 'Pc', 9: 'Cc', 14: 'P2$_1$/c', 15: 'C2/c', 18: 'P2$_1$2$_1$2', 19: 'P2$_1$2$_1$2$_1$',
             29: 'Pca2$_1$', 33: 'Pna2$_1$', 43: 'Fdd2', 56: 'Pccn', 60: 'Pbcn', 61: 'Pbca', 62: 'Pnma'}


def corr_rows(A, B):
    return np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(A, B)])


def fig_groups(out, gs, mass, top=10):
    """A: Boltzmann mass of Day's minima by space group, all groups, against CSD frequency. B: per molecule, the model's share
    of each of the four groups against Day's; C: the correlation of the two over the four groups"""
    plt = mpl()
    G = ['2', '14', '19', '61']
    at = {(r['molecule'], r['group']): r for r in gs}
    mols = sorted({r['molecule'] for r in gs})
    col = lambda k: np.array([[num(at[m, g][k]) for g in G] for m in mols])  # noqa: E731
    M, F, C = col('model'), col('ff'), col('csd')
    r = corr_rows(M, F)
    o = np.argsort(-r)
    fig = plt.figure(figsize=(7.0, 6.9))
    gsp = fig.add_gridspec(2, 5, height_ratios=[1.0, 3.4], hspace=0.3, wspace=0.12, width_ratios=[1, 1, 1, 1, 1.1])
    ax = fig.add_subplot(gsp[0, :])
    big = [q for i, q in enumerate(mass) if i < top or q['group'] in G]
    x = np.arange(len(big))
    ax.bar(x - 0.19, [100 * num(q['mass']) for q in big], 0.36, color=['#0b7285' if q['group'] in G else '#a5cdd3' for q in big])
    ax.bar(x + 0.19, [100 * num(q['csd']) for q in big], 0.36, color='#8a8a8a')
    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_TEX.get(int(q['group']), q['group']) for q in big])
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel('share (%)')
    hs = [plt.Rectangle((0, 0), 1, 1, color=c, label=t) for c, t in (
        ('#0b7285', "Boltzmann mass of Day's minima, groups MXtalGFlow draws in"), ('#a5cdd3', "Boltzmann mass of Day's minima, other groups"),
        ('#8a8a8a', 'CSD frequency'))]
    ax.legend(handles=hs, fontsize=7, loc='upper right')
    y = np.arange(len(mols))
    for j, g in enumerate(G):
        ax = fig.add_subplot(gsp[1, j])
        ax.hlines(y, 100 * M[o, j], 100 * F[o, j], color='#cccccc', lw=1.0, zorder=1)
        ax.axvline(100 * C[0, j], color='#8a8a8a', lw=0.9, ls='--', zorder=0)
        ax.scatter(100 * F[o, j], y, s=13, color='#0b7285', lw=0, zorder=2)
        ax.scatter(100 * M[o, j], y, s=13, color='#257de0', marker='D', lw=0, zorder=3)
        ax.set_xlim(-4, 104)
        ax.set_xticks([0, 50, 100])
        ax.set_title(GROUP_TEX[int(g)], fontsize=8.5, fontweight='normal')
        ax.set_yticks(y)
        ax.set_yticklabels([mols[i] for i in o] if j == 0 else [], fontsize=6.6)
        if j == 1:
            ax.set_xlabel('share of the group (%)', x=1.05)
    axr = fig.add_subplot(gsp[1, 4])
    axr.axvline(0, color='#bbbbbb', lw=0.8)
    axr.scatter(corr_rows(C, F)[o], y, s=13, facecolors='none', edgecolors='#8a8a8a', lw=0.9)
    axr.scatter(r[o], y, s=13, color='#257de0', marker='D', lw=0)
    axr.set_xlim(-1.08, 1.08)
    axr.set_title("correlation with Day", fontsize=8.5, fontweight='normal')
    axr.set_xlabel('r over the four groups')
    axr.set_yticks(y)
    axr.set_yticklabels([])
    for ax in fig.axes[1:]:
        ax.set_ylim(len(mols) - 0.4, -0.6)
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x')
        ax.set_axisbelow(True)
    hs = [plt.Line2D([], [], ls='', marker='o', color='#0b7285', ms=4.5, label="Day's minima, our FF"),
          plt.Line2D([], [], ls='', marker='D', color='#257de0', ms=4.5, label='model preference, centred'),
          plt.Line2D([], [], ls='--', color='#8a8a8a', lw=1, label='CSD frequency'),
          plt.Line2D([], [], ls='', marker='o', mfc='none', mec='#8a8a8a', ms=4.5, label='CSD frequency against Day')]
    fig.legend(handles=hs, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 0.06), fontsize=7.3, handletextpad=0.3)
    return save(fig, out, 'fig_groups.svg')


def fig_zsg(out, gs):
    """left: mean share of each group, the model's raw and centred preferences against CSD frequencies and Day's minima;
    right: per molecule and group, the model's departure from the CSD share against that of Day's minima in our FF"""
    from scipy.special import softmax
    plt = mpl()
    names = {'2': 'P-1', '14': 'P2$_1$/c', '19': 'P2$_1$2$_1$2$_1$', '61': 'Pbca'}
    G = list(names)
    mols = sorted({r['molecule'] for r in gs})
    at = {(r['molecule'], r['group']): r for r in gs}
    col = lambda k: np.array([[num(at[m, g][k]) for g in G] for m in mols])  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    bars = (('model, raw', softmax(col('level'), 1), '#a9cdf5'), ('model, centred', col('model'), '#257de0'),
            ('CSD frequency (used to draw)', col('csd'), '#8a8a8a'), ("Day's minima, our FF", col('ff'), '#0b7285'))
    for j, (lab, v, c) in enumerate(bars):
        x = np.arange(len(G)) + (j - 1.5) * 0.2
        axes[0].bar(x, 100 * v.mean(0), width=0.18, color=c, label=lab)
        for a, b in zip(x, 100 * v.mean(0)):
            axes[0].text(a, b + 1, f'{b:.0f}', fontsize=6.3, ha='center', va='bottom', color='#333333')
    axes[0].set_xticks(range(len(G)))
    axes[0].set_xticklabels([names[g] for g in G])
    axes[0].set_ylabel('share of the group (%, mean)')
    axes[0].set_ylim(0, 92)
    axes[0].legend(fontsize=6.8, loc='upper right', handlelength=1.0)
    axes[0].tick_params(axis='x', length=0)
    dx, dy = 100 * (col('ff') - col('csd')), 100 * (col('model') - col('csd'))
    for j, (g, c, mk) in enumerate((('2', '#5f3dc4', 'o'), ('14', '#0b7285', 's'), ('19', '#d9480f', '^'), ('61', '#7a7a7a', 'D'))):
        axes[1].scatter(dx[:, j], dy[:, j], s=15, color=c, marker=mk, lw=0, alpha=0.85, label=names[g])
    axes[1].text(0.97, 0.03, f'r = {np.corrcoef(dx.ravel(), dy.ravel())[0, 1]:.2f}', transform=axes[1].transAxes, ha='right',
                 va='bottom', fontsize=8.5, fontweight='bold')
    axes[1].plot([-60, 60], [-60, 60], color='#999999', lw=0.8, ls=':')
    axes[1].axhline(0, color='#bbbbbb', lw=0.7)
    axes[1].axvline(0, color='#bbbbbb', lw=0.7)
    axes[1].set_xlim(-60, 60)
    axes[1].set_ylim(-60, 60)
    axes[1].set_xlabel("Day's minima, our FF: share above CSD (points)")
    axes[1].set_ylabel('model: share above CSD (points)')
    axes[1].legend(fontsize=6.8, loc='lower left', handletextpad=0.1)
    axes[1].grid(True)
    axes[1].set_axisbelow(True)
    fig.tight_layout()
    return save(fig, out, 'fig_zsg.svg')


def fig_EN(out, cube, samplers, Ns=(50, 100, 200, 500), ncols=5):
    """one panel per sampler: modes found against relaxation steps, one line per draw count (lighter = fewer draws)"""
    import matplotlib.colors as mc
    plt = mpl()
    Es = sorted({int(x['E']) for x in cube})
    ncols = min(ncols, len(samplers))
    nrows = int(np.ceil(len(samplers) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 2.2 * nrows), sharey=True, squeeze=False)
    for ax in axes.flat[len(samplers):]:
        ax.set_visible(False)
    for ax, s in zip(axes.flat, samplers):
        c = STYLE.get(s, ('#000000', 'o'))[0]
        for j, n in enumerate(Ns):
            f = 0.35 + 0.65 * (j + 1) / len(Ns)
            shade = mc.to_hex(np.array(mc.to_rgb(c)) * f + np.ones(3) * (1 - f))
            ax.plot(Es, [cube_mean(cube, s, str(e), str(n), '1.0') for e in Es], color=shade, lw=1.6, marker='o', ms=2.6,
                    label=f'{n} draws')
        ax.set_title(SHORT.get(s, s).replace('four', '4'), loc='left', fontsize=8.5 if len(samplers) < 6 else 7.4)
        ax.set_xlim(0, 510)
        ax.set_xticks([0, 250, 500])
        ax.set_xlabel('relaxation steps')
        ax.set_ylim(0, 100)
        ax.legend(fontsize=6.8, loc='upper left', handletextpad=0.4, reverse=True)
        ax.grid(True)
        ax.set_axisbelow(True)
    for row in axes:
        row[0].set_ylabel('modes found (%)')
    fig.tight_layout()
    return save(fig, out, 'fig_EN.svg')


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


def fig_map_density(out, land_dir, interim, mol, names, order, stats, per_row=5):
    """UMAP of one molecule's structures as smoothed densities. Top left: Day's minima that belong to modes. Then per
    sampler, raw above relaxed: those minima as dark outlines, the sampler's draws as filled colour, and the Wasserstein
    distance between the two sets in RDF space (identity tolerances; not from the 2D picture)."""
    import matplotlib.colors as mpl_colors
    from scipy.stats import gaussian_kde
    from eval.day_bench.protocol_report import mode_table, modes
    plt = mpl()
    M = dict(np.load(os.path.join(land_dir, f'{mol}_map.npz')).items())
    z = dict(np.load(os.path.join(interim, mol, 'score_all.npz')).items())
    cal = {r['level']: r for r in read(os.path.join(interim, mol, 'calibration', 'compack_calibration.csv'))}
    tol = float(cal['15/20']['tolerance'])
    lab_of = modes(z['D_ref'], tol)
    member = mode_table(z, lab_of, 8.0)['in_window'][lab_of]
    wanted = set(z['ref_file'].astype(str)[member].tolist())
    kind, label, fname, xy = M['kind'].astype(str), M['label'].astype(str), M['fname'].astype(str), M['xy']
    rxy = xy[(kind == 'ref') & np.isin(fname, list(wanted))]
    lo, hi = xy.min(0), xy.max(0)
    pad = 0.09 * (hi - lo)
    gx, gy = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], 220), np.linspace(lo[1] - pad[1], hi[1] + pad[1], 220))
    grid = np.vstack([gx.ravel(), gy.ravel()])

    def density(pts):
        d = gaussian_kde(pts.T, bw_method=0.42 * len(pts) ** (-1 / 6))(grid).reshape(gx.shape)  # 0.42 x Scott's rule
        return d / d.max()

    def box(ax):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(gx.min(), gx.max())
        ax.set_ylim(gy.min(), gy.max())
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color('#cccccc')

    ref = density(rxy)
    keys = [k for k in order if np.any(label == k)]
    blocks = [keys[i:i + per_row] for i in range(0, len(keys), per_row)]
    lowest = z['ref_e'].min()
    e_ref = dict(zip(z['ref_file'].astype(str), z['ref_e'] - lowest))
    cmap, E_TOP = plt.get_cmap('viridis'), 20.0

    def by_energy(ax, pts, e):
        o = np.argsort(-e)  # lowest on top
        ax.scatter(pts[o, 0], pts[o, 1], s=3.2, c=np.minimum(e[o], E_TOP), cmap=cmap, vmin=0, vmax=E_TOP, lw=0, rasterized=True)
        ax.contour(gx, gy, ref, levels=[0.02], colors=['#555555'], linewidths=[0.6])

    fig = plt.figure(figsize=(7.0, 4.7 * len(blocks)))
    outer = fig.add_gridspec(len(blocks), 1, hspace=0.16)
    for b, block in enumerate(blocks):
        gs = outer[b].subgridspec(3, per_row + 1 if len(blocks) > 1 else len(keys) + 1,
                                  width_ratios=[2.0] + [1.0] * (per_row if len(blocks) > 1 else len(keys)), wspace=0.13,
                                  hspace=0.06)
        if b == 0:
            ax = fig.add_subplot(gs[2, 0])
            by_energy(ax, rxy, np.array([e_ref[f] for f in fname[(kind == 'ref') & np.isin(fname, list(wanted))]]))
            box(ax)
            q = int(0.42 * len(ref))
            cx, cy = min(((x0, y0) for x0 in (0, 1) for y0 in (0, 1)), key=lambda c: ref[-q:, :][:, -q:].sum() if c == (1, 1) else
                         ref[-q:, :q].sum() if c == (0, 1) else ref[:q, -q:].sum() if c == (1, 0) else ref[:q, :q].sum())
            cax = ax.inset_axes([0.58 if cx else 0.06, 0.80 if cy else 0.12, 0.36, 0.05])
            fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, E_TOP), cmap), cax=cax, orientation='horizontal', ticks=[0, 10, 20])
            cax.set_xticklabels(['0', '10', '20+'], fontsize=6)
            cax.tick_params(length=2, pad=1)
            cax.set_title('kJ/mol', fontsize=6, fontweight='normal', pad=2)
            ax = fig.add_subplot(gs[:2, 0])
            ax.contourf(gx, gy, ref, levels=[0.02, 0.08, 0.2, 0.4, 0.7, 1.01],
                        colors=['#e4e4e4', '#c6c6c6', '#9c9c9c', '#6d6d6d', '#3a3a3a'])
            ax.contour(gx, gy, ref, levels=[0.02], colors=['#777777'], linewidths=[0.6])
            box(ax)
            ax.set_title("Day's minima", fontsize=7.5, fontweight='bold')
            smi = {r['molecule']: r['smiles'] for r in read(os.path.join(interim, 'dash', 'molecules.csv'))}.get(mol)
            if smi:  # 2D drawing of the molecule in the panel's emptiest corner
                f = 0.34
                m = int(f * len(ref))
                corners = {(0.0, 0.0): ref[:m, :m], (1 - f, 0.0): ref[:m, -m:], (0.0, 1 - f): ref[-m:, :m],
                           (1 - f, 1 - f): ref[-m:, -m:]}
                x0, y0 = min(corners, key=lambda k: corners[k].sum())
                ins = ax.inset_axes([x0 + 0.01, y0 + 0.01, f - 0.02, f - 0.02])
                ins.imshow(mol_image(smi, 600), interpolation='none')  # 'none': embedded at its own resolution
                ins.set_axis_off()
        for j, k in enumerate(block):
            c = mpl_colors.to_rgb(STYLE.get(names[k], ('#000000', 'o'))[0])
            keep = (label == k) & (kind == 'relaxed')
            rec = {q['file']: num(q['e_500']) - lowest for q in read(os.path.join(interim, mol, f'{k}_refined', 'refine_exp6_tuned.csv'))}
            ax = fig.add_subplot(gs[2, j + 1])
            by_energy(ax, xy[keep], np.array([rec[f] for f in fname[keep]]))
            box(ax)
            if j == 0:
                ax.set_ylabel('relaxed, energy', fontsize=7.5, labelpad=1.5)
            for i, stage in enumerate(('raw', 'relaxed')):
                ax = fig.add_subplot(gs[i, j + 1])
                pts = xy[(label == k) & (kind == stage)]
                if len(pts) > 5:
                    ax.contourf(gx, gy, density(pts), levels=[0.05, 0.2, 0.5, 1.01],
                                colors=[(*c, 0.25), (*c, 0.48), (*c, 0.75)])
                ax.contour(gx, gy, ref, levels=[0.02, 0.2, 0.7], colors=['#222222'], linewidths=[0.6, 0.8, 1.1])
                r = next(r for r in stats if r['molecule'] == mol and r['sampler'] == names[k])
                ax.text(0.03, 0.03, f"W = {num(r['w_raw' if stage == 'raw' else 'w']):.1f}", transform=ax.transAxes, fontsize=7, color='#111111', zorder=9,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.0))
                box(ax)
                if i == 0:
                    ax.set_title({'random search, four groups': 'random, 4', 'random search, all groups': 'random, all',
                                  'MolCrystalFlow': 'MolCrystFlow'}.get(names[k], names[k]),
                                 fontsize=7.5 if len(keys) < 6 else 6.4, fontweight='bold')
                if j == 0:
                    ax.set_ylabel('raw' if stage == 'raw' else 'relaxed', fontsize=7.5, labelpad=1.5)
    return save(fig, out, f'fig_mapdens_{mol}.svg'), int(member.sum())


def math(body):
    """a displayed equation, MathML (Chrome typesets it)"""
    return f'<div class="eq"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML">{body}</math></div>'


def mi(*names):
    return ''.join(f'<mi>{n}</mi>' if len(n) == 1 or n.startswith('&') else f'<mi mathvariant="normal">{n}</mi>' for n in names)


def mo(op):
    return f'<mo>{op}</mo>'


def mrow(*parts):
    return '<mrow>' + ''.join(parts) + '</mrow>'


def frac(a, b):
    return f'<mfrac>{mrow(a)}{mrow(b)}</mfrac>'


def sup(a, b):
    return f'<msup>{mrow(a)}{mrow(b)}</msup>'


def msub(a, b):
    return f'<msub>{mrow(a)}{mrow(b)}</msub>'


def msum(under):
    return f'<munder><mo>&sum;</mo>{mrow(under)}</munder>'


def paren(x):
    return mrow('<mo>(</mo>', x, '<mo>)</mo>')


def equations():
    """the report's displayed equations by name"""
    one, eq, minus, comma = '<mn>1</mn>', mo('='), mo('&minus;'), '<mo separator="true">,</mo>'
    gap = '<mspace width="2em"/>'
    L = lambda g: mrow(mi('L'), paren(mi('m') + comma + mi(g) if g == 'g' else mi('m') + comma + g))  # noqa: E731
    gp = '<msup><mi>g</mi><mo>&prime;</mo></msup>'
    Lbar = lambda g: mrow('<mover accent="true"><mi>L</mi><mo stretchy="false">&#x2013;</mo></mover>', paren(g))  # noqa: E731
    p = lambda name: mrow(msub(mi('p'), f'<mtext>{name}</mtext>'), paren(mi('g') + mo('|') + mi('m')))  # noqa: E731
    boltz = sup(mi('e'), minus + msub(mi('E'), mi('i')) + mo('/') + mi('k', 'T'))
    return dict(
        score=math(mrow(mi('score'), paren(mi('n')), eq, frac(
            mi('E') + mrow('<mo>[</mo>', '<mtext>modes found by&nbsp;</mtext>', mi('n'), '<mtext>&nbsp;draws</mtext>', '<mo>]</mo>'),
            mi('K') + mrow('<mo>[</mo>', one, minus, sup(paren(one + minus + frac(one, mi('K'))), mi('N')), '<mo>]</mo>')),
            comma, gap, mi('n'), mo('&le;'), mi('N'), eq, f'<mn>{N_REF}</mn>')),
        raw=math(mrow(p('raw'), eq, frac(sup(mi('e'), L('g')), msum(gp) + sup(mi('e'), L(gp))))),
        centred=math(mrow(p('model'), eq, frac(
            mi('b') + paren(mi('g')) + sup(mi('e'), L('g') + minus + Lbar(mi('g'))),
            msum(gp) + mi('b') + paren(gp) + sup(mi('e'), L(gp) + minus + Lbar(gp))))),
        day=math(mrow(p('Day'), eq, frac(msum(mi('i') + mo('&isin;') + mi('g')) + boltz, msum(mi('i')) + boltz), comma, gap,
                      mi('k', 'T'), eq, '<mn>2.5</mn><mtext>&nbsp;kJ/mol</mtext>')),
        overlap=math(mrow(mi('overlap'), eq, mo('&int;'), mi('min'), paren(mi('p') + comma + mi('q')), '<mspace width="0.2em"/>', mi('d', 'x'),
                          mo('&asymp;'), frac(one, mi('M')), msum(mi('j')), mi('min'),
                          mrow('<mo>(</mo>', one, comma, frac(mi('q') + paren(msub(mi('x'), mi('j'))), mi('p') + paren(msub(mi('x'), mi('j')))),
                               '<mo>)</mo>'))),
        w=math(mrow(mi('W'), eq, f'<munder><mi mathvariant="normal">min</mi>{mrow(mi("T"))}</munder>', msum(mi('i') + comma + mi('j')),
                    msub(mi('T'), mi('i', 'j')), msub(mi('d'), mi('i', 'j')), comma, gap, msum(mi('j')), msub(mi('T'), mi('i', 'j')), eq,
                    frac(one, mi('N')), comma, gap, msum(mi('i')), msub(mi('T'), mi('i', 'j')), eq, frac(one, mi('M')))))


def svg(path):
    with open(path, encoding='utf-8') as fh:
        s = fh.read()
    return s[s.index('<svg'):]


def table(head, rows, cls=''):
    h = ''.join(head)
    b = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)
    return f'<table class="{cls}"><thead>{h}</thead><tbody>{b}</tbody></table>'


def steps_of(interim, mols):
    """per sampler key: FIRE steps of every rebuilt draw and whether it converged before the 500-step cap"""
    out = {}
    for m in mols:
        for k in KEYNAME:
            p = os.path.join(interim, m, f'{k}_refined', 'refine_exp6_tuned.csv')
            if not os.path.exists(p):
                continue
            for r in read(p):
                if r['rebuilt'] == 'True' and r['steps'] != '':
                    out.setdefault(KEYNAME[k], []).append(int(r['steps']))
    return {s: np.array(v) for s, v in out.items()}


#: how each sampler works: (how it draws the molecule, how it draws the crystal, what it learned from). Every draw is then
#: relaxed with Day's rigid conformer, whatever the sampler drew.
FACTS = {OURS: ('rigid molecule', 'space group', 'energies (our FF)'),
         'random search, four groups': ('rigid molecule', 'space group', '&ndash;'),
         'random search, all groups': ('rigid molecule', 'space group', '&ndash;'),
         'SALA': ('heavy atoms', 'space group', 'crystal structures'),
         'PackFlow': ('heavy atoms', 'P1 cell', 'CSD crystals, then energies'),
         'Clari-M': ('all atoms', 'P1 cell', 'CSD crystals'), 'Clari-H': ('all atoms', 'P1 cell', 'CSD crystals'),
         'CrystAF-UMA': ('all atoms', 'P1 cell', 'Clari-M, then energies'),
         'Packora-L': ('all atoms', 'P1 cell', 'CSD crystals'),
         'MolCrystalFlow': ('rigid molecule', 'P1 cell', 'OMC25 crystals'),
         'OXtal': ('heavy atoms', 'cluster, no cell', 'CSD crystals')}
TINT = {'rigid molecule': '#dbeafe', 'heavy atoms': '#fde9d0', 'all atoms': '#f6d5e4', 'space group': '#d3efe9',
        'P1 cell': '#ece6fa', 'cluster, no cell': '#e6e6e6'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dash')
    ap.add_argument('out')
    ap.add_argument('--maps', default='dikpip,jonsio,xuldud,tetraz,facfaq,benzen', help='molecules with a structure map in INTERIM/landscape')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    interim = os.path.dirname(os.path.abspath(a.dash))
    CUBE.clear()
    D = lambda f: read(os.path.join(a.dash, f))  # noqa: E731
    head = D('headline.csv')
    reach, energy = D('reach.csv'), D('energy.csv')
    sc, ledger = D('scorecard.csv'), D('ledger.csv')
    mols_all, smp = D('molecules.csv'), D('samplers.csv')
    by = {}
    for r in D('stats.csv'):
        by.setdefault(r['sampler'], []).append(num(r['score']))
    samplers = sorted((r['sampler'] for r in head), key=lambda s: (s.startswith('random'), -np.mean(by[s])))
    mols = {r['molecule']: r for r in mols_all if r['status'] == 'in draft'}
    n_mol = len(mols)
    steps = steps_of(interim, mols)
    ig, landing = D('ingroup.csv'), D('landing.csv')
    size, by_size = D('mode_size.csv'), D('mode_reach.csv')
    curves = D('curves.csv')
    mass = D('mass.csv')
    stats, scores, gs, gw = D('stats.csv'), D('scores.csv'), D('group_stats.csv'), D('group_weights.csv')
    sgd, hits, moves = D('sg_draws.csv'), D('sg_hits.csv'), D('sg_moves.csv')
    trained = {(r['sampler'], r['molecule']): r['trained'] for r in reach}

    def per(rows_, cond, key='value', name_of=lambda r: r['sampler']):
        out = {}
        for r in rows_:
            if cond(r):
                out.setdefault(name_of(r), []).append(num(r[key]))
        return out

    igk = lambda r: KEYNAME.get(r['sampler'], r['sampler'])  # noqa: E731
    cube = D('cube.csv')
    calls = calls_curves(interim, mols)
    f_toy = fig_toy(a.out)
    spend = {}  # energy calls per draw, by sampler and relaxation depth, one value per molecule
    for m in mols:
        for r in read(os.path.join(interim, m, 'report_allgroups', 'protocol_ledger_15of20.csv')):
            for e in (0, 10, 30, 100, 300, 500):
                spend.setdefault(KEYNAME[r['source']], {}).setdefault(e, []).append(num(r[f'calls to depth {e}']) / num(r['draws']))
    f_size = fig_size(a.out, size, stats, reach, samplers)
    f_axes = fig_axes(a.out, cube, curves, calls, spend, samplers)
    f_grid = fig_grid(a.out, curves, mols, samplers)
    f_EN = fig_EN(a.out, cube, samplers)
    sco = lambda k: per(scores, lambda r: r['subset'] == k, 'score')  # noqa: E731
    f_split = fig_dots(a.out, 'fig_split.svg', [
        ('All modes', sco('all'), 'coverage score (%)', 45),
        ('Modes inside the four groups', sco('inside'), 'coverage score (%)', 45),
        ('Modes outside the four groups', sco('outside'), 'coverage score (%)', 45),
        ("Distance to Day's minima, W", per(stats, lambda r: True, 'w'), 'W (tolerances), lower is closer', 8)],
        samplers, ncols=2)
    val = lambda w: {(igk(r), r['molecule']): r['reach_all_draws'] for r in ig if r['window'] == w}  # noqa: E731
    f_mol = fig_reach(a.out, [('Modes inside the four groups', val('all_inside')),
                              ('Modes outside the four groups', val('all_outside'))], trained, samplers, mols)
    f_moves, f_zsg = fig_moves(a.out, moves), fig_zsg(a.out, gs)
    f_groups = fig_groups(a.out, gs, mass)
    f_en = fig_energy(a.out, energy, samplers)
    land = os.path.join(interim, 'landscape')
    order = [k for s in samplers for k in KEYNAME if KEYNAME[k] == s]
    maps = [(m, fig_map_density(a.out, land, interim, m, KEYNAME, order, stats)) for m in a.maps.split(',')
            if os.path.exists(os.path.join(land, f'{m}_map.npz'))]
    n_out = np.mean([num(r['window_modes']) for r in ig if r['window'] == 'all_outside' and r['sampler'] == 'long_ctl'])
    n_all = np.mean([num(r['window_modes']) for r in ig if r['window'] == 'all' and r['sampler'] == 'long_ctl'])

    # where draws start and land
    rows = []
    for s in samplers:
        L = [r for r in landing if KEYNAME.get(r['sampler']) == s]
        pc = lambda k: ('100.0' if s == 'SALA' and k == 'start_in_4g' else '&ndash;' if any(r[k] == '' for r in L) else  # noqa: E731
                        f"{np.mean([100 * num(r[k]) / max(1, num(r['rebuilt'])) for r in L]):.1f}")
        rows.append([esc(SHORT.get(s, s)), pc('start_in_4g'), pc('relaxed_in_4g'), pc('relaxed_p1'),
                     pc('relaxed_other')])
    t_land = table(['<tr><th>Sampler</th><th>Drawn in the four groups (%)</th><th>Relaxed, in the four groups (%)</th>'
                    '<th>Relaxed, in P1 (%)</th><th>Relaxed, in another group (%)</th></tr>'], rows, 'num')

    # draws and relaxation
    scd = {r['sampler']: r for r in sc}
    avg = lambda s, k: np.mean([num(r[k]) for r in stats if r['sampler'] == s])  # noqa: E731
    rows = [[esc(SHORT.get(s, s)), scd[s]['severe_raw'], f'{np.median(steps[s]):.0f}', f"{avg(s, 'matched_1tol'):.0f}",
             f"{avg(s, 'unmatched'):.0f}", f"{avg(s, 'unmatched_low'):.1f}", f"{avg(s, 'below_day'):.2f}"] for s in samplers]
    t_draws = table(['<tr><th>Sampler</th><th>Severe overlap, raw draws (%)</th><th>Relaxation steps (median)</th>'
                     '<th>Relaxed onto a Day minimum (%)</th><th>Far from every Day minimum (%)</th><th>Far, and low in energy '
                     '(%)</th><th>Below Day&rsquo;s lowest minimum (%)</th></tr>'], rows, 'num')
    far = sorted((r for r in stats if r['sampler'] == OURS), key=lambda r: -num(r['unmatched_low']))[:3]

    # samplers, grouped by how they draw the crystal
    cell = lambda t: f'<span class="tint" style="background:{TINT[t]}">{t}</span>'  # noqa: E731
    rows = []
    for crystal in ('space group', 'P1 cell', 'cluster, no cell'):
        for s in sorted((s for s in FACTS if FACTS[s][1] == crystal), key=lambda s: ('rigid molecule', 'heavy atoms',
                                                                                      'all atoms').index(FACTS[s][0])):
            r = [x for x in stats if x['sampler'] == s]
            rows.append([esc(SHORT.get(s, s)), cell(crystal), cell(FACTS[s][0]), FACTS[s][2], len(r)] + (
                [f"{avg(s, 'mean_energy'):.1f} ({avg(s, 'median_energy'):.1f})", f"{avg(s, 'lattice_energy'):.0f}", f"{avg(s, 'distinct'):.0f}",
                 f"{avg(s, 'score'):.0f}"] if r else ['&ndash;'] * 4))
    t_smp = table(['<tr><th>Sampler</th><th>Crystal drawn as</th><th>Molecule drawn as</th><th>Learned from</th><th>Molecules '
                   'done</th><th>Energy above Day&rsquo;s lowest</th><th>Lattice energy</th><th>Distinct structures</th><th>Coverage score (%)</th></tr>'],
                  rows, 'smp')

    # molecules not in this draft
    def reason(r):  # interim_dash writes the reason from the data
        if r['status'].startswith('no usable'):
            return f"no tolerance: {r['passing_pairs']} of the 10 COMPACK matches needed to fit one"
        if r['status'].startswith('excluded'):
            return 'too small: with 2 heavy atoms no reference minimum can be rebuilt (0.1 &Aring;)'
        return esc(r['status'])
    rows = [[esc(r['molecule']), r['stratum'], r['heavy_atoms'], reason(r)]
            for r in mols_all if r['status'] != 'in draft']
    t_mol = table(['<tr><th>Molecule</th><th>Stratum</th><th>Heavy atoms</th><th>Reason</th></tr>'], rows, 'txt')

    # how modes outside the four groups are reached
    n_hit_modes = len({(r['molecule'], r['mode']) for r in hits})
    rank = {'genuine': 0, 'label only': 1, 'near match': 2}
    best = {}
    for r in hits:
        k = (r['molecule'], r['mode'])
        best[k] = min(best.get(k, 9), rank[r['kind']])
    rows = []
    for k, text in (('genuine', 'Relaxed into the mode&rsquo;s own space group, outside the four'),
                    ('label only', 'In one of the four groups, and so are the mode&rsquo;s minima once relaxed in our FF'),
                    ('near match', 'Different space group, but within the tolerance')):
        h = [r for r in hits if r['kind'] == k]
        rows.append([text, f'{100 * len(h) / len(hits):.0f}',
                     f'{100 * sum(v == rank[k] for v in best.values()) / n_hit_modes:.0f}',
                     f"{np.median([num(r['distance']) for r in h]):.2f}"])
    t_hits = table(['<tr><th>Relaxed draw against the mode it matches</th><th>Matching draws (%)</th><th>Modes (%)</th><th>Median '
                    'distance (tolerances)</th></tr>'], rows, 'num wrap')
    raw_hits = sum(r['raw_hit'] == 'True' for r in hits)

    changed = [r for r in sgd if r['drawn'] != r['relaxed_0.5']]
    n_known = len(changed)
    kinds = {k: 100 * sum(r['relation'] == k for r in changed) / n_known for k in ('loss', 'gain', 'same', 'unrelated')}
    pct_changed = 100 * n_known / len(sgd)
    out4 = {p: 100 * np.mean([r[f'relaxed_{p}'] not in ('2', '14', '19', '61') for r in sgd]) for p in ('0.1', '0.5', '1.0')}
    med = {f: np.median([num(r['distance']) for r in moves if r['changed'] == f]) for f in ('False', 'True')}

    # space-group statistics
    SG = {'2': 'P1&#772;', '14': 'P2<sub>1</sub>/c', '19': 'P2<sub>1</sub>2<sub>1</sub>2<sub>1</sub>', '61': 'Pbca'}
    ga = lambda g, k: np.mean([num(r[k]) for r in gs if r['group'] == g])  # noqa: E731
    rows = [[SG[g], f"{ga(g, 'draws'):.0f}", f"{ga(g, 'mean_energy'):.1f}", f"{ga(g, 'finds_mode'):.0f}", f"{ga(g, 'kept_group'):.0f}",
             f"{100 * ga(g, 'model'):.0f}", f"{100 * ga(g, 'ff'):.0f}"] for g in SG]
    t_sg = table(['<tr><th>Space group</th><th>Draws per molecule</th><th>Mean energy (kJ/mol)</th><th>Draws that find a mode '
                  '(%)</th><th>Still in the group after relaxation (%)</th><th>Model preference (%)</th><th>Share among '
                  'Day&rsquo;s minima, our FF (%)</th></tr>'], rows, 'num')
    wa = lambda k, c: np.mean([num(r[c]) for r in gw if r['weighting'] == k])  # noqa: E731
    rows = [[lab, f"{wa(k, 'score'):.1f}", f"{wa(k, 'mean_energy'):.2f}"] for k, lab in (
        ('csd', 'CSD frequency (as drawn)'), ('model', 'Model preference'), ('ff', 'Share among Day&rsquo;s minima, our FF'))]
    t_gw = table(['<tr><th>Draws divided over the four groups by</th><th>Coverage score, 60 draws (%)</th><th>Mean energy '
                  '(kJ/mol)</th></tr>'], rows, 'num')
    at = {(r['molecule'], r['group']): r for r in gs}
    ms_g = sorted({r['molecule'] for r in gs})
    PM, PD, PC = (np.array([[num(at[m, g][k]) for g in SG] for m in ms_g]) for k in ('model', 'ff', 'csd'))
    r_mod, r_csd = corr_rows(PM, PD), corr_rows(PC, PD)
    r_oth = np.median([np.corrcoef(PM[i], PD[j])[0, 1] for i in range(len(PM)) for j in range(len(PD)) if i != j])
    mass4 = 100 * sum(num(r['mass']) for r in mass if r['group'] in SG)

    # energy tails
    en = {(r['sampler'], r['stage']): r for r in energy}
    # per-molecule modes and tolerances
    rows = [[esc(r['molecule']), mols[r['molecule']]['stratum'], r['heavy_atoms'], r['window_minima'], r['modes'],
             f"{num(r['tolerance']):.3f}", f"{num(r['nn_spacing']):.3f}",
             f"{num(next(x['reach'] for x in reach if x['sampler'] == OURS and x['molecule'] == r['molecule'])):.0f}"]
            for r in sorted(size, key=lambda r: int(r['modes'])) if r['molecule'] in mols]
    t_size = table(['<tr><th>Molecule</th><th>Stratum</th><th>Heavy atoms</th><th>Day minima in the energy window</th>'
                    '<th>Modes</th><th>Tolerance (RDF distance)</th><th>Median distance to the nearest other minimum (RDF '
                    'distance)</th><th>Modes found by MXtalGFlow (%)</th></tr>'], rows, 'num')
    kept = np.median([num(r['modes_per_window_minimum']) for r in size])

    css = """
@page { size: Letter; margin: 15mm 15mm 15mm 15mm; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 9.3pt; color: #1a1a1a; line-height: 1.32; }
h1 { font-size: 16pt; margin: 0 0 2pt 0; }
h2 { break-after: avoid; font-size: 11pt; margin: 12pt 0 4pt 0; border-bottom: 0.6pt solid #bbb; padding-bottom: 2pt; }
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
table.wrap td { white-space: normal; }
table.smp th:nth-child(-n+4), table.smp td:nth-child(-n+4) { text-align: left; }
table.smp td:nth-child(n+5) { text-align: right; white-space: nowrap; }
table.smp { font-size: 8pt; } table.smp th, table.smp td { padding-left: 4pt; padding-right: 4pt; }
.tint { padding: 1pt 4pt; border-radius: 2pt; white-space: nowrap; }
.eq { margin: 5pt 0 5pt 0; font-size: 10.5pt; } .eq math { font-family: 'Cambria Math', math; }
.blk { break-inside: avoid; } .pb { break-before: page; }
"""
    fig_n = iter(range(1, 30))
    tab_n = iter(range(1, 30))
    cap = lambda title, text: f'<div class="cap"><b>Figure {next(fig_n)}. {title}</b> {text}</div>'  # noqa: E731
    tcap = lambda title, text: f'<div class="cap"><b>Table {next(tab_n)}. {title}</b> {text}</div>'  # noqa: E731
    B = '500 draws per sampler and molecule'
    n_modes = [int(r['modes']) for r in size]
    n_of = {s: len({r['molecule'] for r in stats if r['sampler'] == s}) for s in samplers}
    fewer = '; '.join(f'{SHORT.get(s, s)} on {n}' for s, n in n_of.items() if n < n_mol)
    fewer = f' ({fewer})' if fewer else ''
    blk = lambda f, title, text: f'<div class="blk"><figure>{svg(f)}</figure>{cap(title, text)}</div>'  # noqa: E731
    tab = lambda t, title, text: f'<div class="blk">{t}{tcap(title, text)}</div>'  # noqa: E731
    EQ = equations()
    parts = [
        '<h1>CSP Benchmark on Day Landscapes</h1>',
        '<h2>Modes and samplers</h2>',
        blk(f_toy, 'What counts as a mode, on a one-dimensional toy landscape.',
            'Minima closer than the tolerance merge into one mode. A mode counts when its lowest minimum lies in the energy '
            'window. In the benchmark, distance is between radial distribution functions (RDFs), the tolerance is set per '
            'molecule from COMPACK packing matches, and the window uses Day&rsquo;s energies (Appendix A).'),
        tab(t_smp, 'Samplers.', f'{B}. Molecules done: relaxed, scored and in this draft (of 38, 4 of which cannot be scored). '
            'Energies: relaxed draws, kJ/mol per molecule in our FF, mean (median) of the draws, then mean over molecules. Day&rsquo;s lowest minimum has a lattice energy of '
            f'{avg(OURS, "day_lowest"):.0f} on average; raw MXtalGFlow draws have a median of {avg(OURS, "raw_lattice_energy"):.0f}. Distinct structures: '
            'effective number of different Day minima the relaxed draws are nearest to. Coverage score: Figure 2. Whatever a '
            'sampler draws, its draws are relaxed with Day&rsquo;s rigid conformer.'),
        '<h2>Coverage</h2>',
        blk(f_size, 'Five measures of coverage against landscape size.', f'One point per sampler and molecule ({n_mol} molecules, '
            f'{min(n_modes)} to {max(n_modes)} modes). A: number of modes found; dashed, what 500 draws of an '
            'ideal sampler find. B: share of modes found, which falls with landscape size for every sampler. C: coverage score, the '
            f'modes found against the target of {N_REF} ideal draws, each landing on one of the K modes with equal chance (a draw '
            'counts for its nearest mode only):' + EQ['score']
            + 'D: overlap of two smoothed densities in RDF space, with no matching threshold and no count of modes: p of the Day minima '
            'that belong to modes, q of the relaxed draws, both with a Gaussian kernel of half a tolerance:' + EQ['overlap']
            + f'averaged over the M minima j; 500 draws taken from Day&rsquo;s own minima score about 78%. '
            'E: Wasserstein distance W in RDF space between all 500 relaxed draws of a molecule and all its Day minima that belong '
            'to modes; no matching threshold (equation under Figure {wfig}).'),
        blk(f_axes, 'Coverage against draws, relaxation steps and energy calls.', f'Mean over {n_mol} molecules{fewer}. Top, share of '
            'modes found: A, against draws, each relaxed for up to 500 steps; B, against relaxation steps, all 500 draws; C, '
            'against total energy-and-gradient calls, at each count with the relaxation depth that finds most. Bottom, coverage '
            f'score, always against the same target of {N_REF} ideal draws: D, against draws; E and F, of {N_REF} draws, against '
            'relaxation steps and the energy calls they cost.'),
        blk(f_EN, 'Modes found against relaxation steps, by number of draws.', f'Mean over {n_mol} molecules{fewer}. Markers: the '
            'relaxation depths stored (0, 10, 30, 100, 300, 500 steps).'),
        '<h2>Space groups</h2>',
        blk(f_split, 'Coverage inside and outside the four space groups MXtalGFlow draws in.', f'Mean over {n_mol} molecules{fewer} with '
            f'95% t-interval, after relaxation. A to C: coverage score, {N_REF} draws, against an ideal sampler of the same '
            f'modes. On average {n_all:.0f} modes per molecule, {n_out:.0f} of them outside. D: Wasserstein distance in RDF space, per '
            'molecule over all 500 relaxed draws and all Day minima that belong to modes, in and outside the four groups.'),
        tab(t_hits, 'How MXtalGFlow reaches modes outside its four groups.', f'{len(hits)} matches between a relaxed draw and one '
            f'of {n_hit_modes} such modes, {n_mol} molecules. Matching draws: share of those matches. Modes: share of the '
            f'{n_hit_modes} modes; a mode matched in several ways counts once, in the highest row that applies. '
            + ('No draw was' if not raw_hits else f'{raw_hits} draws were') + ' within the tolerance before relaxation.'),
        tab(t_land, 'Space group of draws before and after relaxation.', f'Mean over {n_mol} molecules, % of scored draws. '
            'Drawn: the group the sampler generated in (P1-cell samplers: none; SALA: the group it was given). Relaxed: spglib at 0.5 &Aring;.'),
        blk(f_moves, 'How far MXtalGFlow draws move on relaxation, by whether the space group changed.',
            f'RDF distance between a raw draw and its own relaxed structure, {len(moves)} draws from {n_mol} molecules; dashed: '
            f'medians ({med["False"]:.1f} kept, {med["True"]:.1f} changed). Neighbouring Day minima are '
            f'{np.median([num(r["nn_spacing"]) / num(r["tolerance"]) for r in size]):.1f} tolerances apart (median), and {avg(OURS, "same_nearest"):.0f}% of draws keep the same nearest Day minimum. Over all '
            f'{len(sgd)} draws, {pct_changed:.0f}% change '
            f'group; of these {kinds["loss"]:.0f}% lose symmetry (subgroup), {kinds["gain"]:.0f}% gain it, {kinds["same"]:.0f}% '
            f'keep their rotations, {kinds["unrelated"]:.0f}% are unrelated.'),
        blk(f_mol, 'Modes found per molecule, inside and outside the four groups.', f'After relaxation, {B}. Rows sorted by '
            'MXtalGFlow inside the four groups. Lower block: molecules whose experimental crystal is in the training sets of both '
            'Clari and OXtal; upper block: the others. Hollow marker: that sampler was trained on that molecule. MXtalGFlow was trained on none of them.'),
        '<h2>Space-group preferences of MXtalGFlow</h2>',
        blk(f_zsg, 'Learned space-group preferences.', f'{len(ms_g)} molecules m, four groups g. The model learns a level '
            'L(m, g), its estimate of log Z, the log partition function. Its preference for a group, raw and centred, and the same '
            'share for Day&rsquo;s minima:' + EQ['raw'] + EQ['centred'] + EQ['day']
            + 'b: CSD frequency; L&#772;: mean over molecules; E: Day&rsquo;s minima relaxed in our FF. Raw levels contain a '
            'constant per lattice type (from the number of free cell angles) that favours orthorhombic groups, here Pbca and '
            'P2<sub>1</sub>2<sub>1</sub>2<sub>1</sub>; centring removes it and sets the averages to CSD by construction, so A does '
            f'not test the centred bars. B: one point per molecule and group; r: Pearson correlation of all {4 * len(ms_g)} points.'),
        tab(t_sg, 'MXtalGFlow draws by space group.', f'Mean over {n_mol} molecules. Energy: relaxed draws above Day&rsquo;s '
            'lowest minimum. Model preference: p<sub>model</sub>(g|m) of Figure {zfig}, the centred share of the group, mean over '
            'molecules. Last column: p<sub>Day</sub>(g|m), mean over molecules.'),
        tab(t_gw, 'What other space-group weightings would give.', f'The draws already made, divided differently: {N_WEIGHT} draws, '
            f'{n_mol} molecules, exact expectation over which draws are taken; the score here is against {N_WEIGHT} ideal draws.'),
        blk(f_groups, 'Space groups on Day&rsquo;s landscapes, and per molecule against the model.', 'A: share of the Boltzmann mass '
            f'of Day&rsquo;s minima (our FF, kT = 2.5 kJ/mol) in the ten heaviest groups and P1&#772;, mean over {n_mol} molecules; the four groups '
            f'MXtalGFlow draws in hold {mass4:.0f}% in total. B to E: shares within those four groups, one row per molecule, sorted by '
            'F. F: correlation over the four groups between Day&rsquo;s shares and the model&rsquo;s, and between Day&rsquo;s and the '
            f'CSD frequencies. Median r: {np.median(r_mod):.2f} for the model, {np.median(r_csd):.2f} for CSD frequencies (the same for '
            f'every molecule), {r_oth:.2f} for the model&rsquo;s preferences for a different molecule.'),
        '<h2>Draws and relaxation</h2>',
        blk(f_en, 'Energy of draws above the lowest reference minimum, raw and after relaxation.', 'All molecules pooled. Box: '
            '25th&ndash;75th percentile; line: median; whiskers: 5th&ndash;95th percentile. A on a log scale; arrow in B: whisker runs past the axis. 95th percentile, '
            'raw / relaxed (kJ/mol): ' + '; '.join(f'{SHORT.get(s, s)} {num(en[s, "raw"]["p95"]):,.0f} / '
                                                    f'{num(en[s, "500 steps"]["p95"]):.0f}' for s in samplers if (s, 'raw') in en) + '.'),
        tab(t_draws, 'What the draws are, and where they relax to.', f'Mean over {n_mol} molecules{fewer} (overlap: median). Severe '
            'overlap: some pair of heavy atoms in different molecules is closer than 75% of the sum of their van der Waals radii. '
            'Last four columns: relaxed, converged draws without severe overlap. Onto a Day minimum: within one tolerance. Far: more '
            'than three tolerances from every Day minimum, in or out of the energy window. Low in energy: within 8 kJ/mol of '
            'Day&rsquo;s lowest minimum in our FF. For MXtalGFlow the far, low-energy share is largest on '
            + ', '.join(f"{r['molecule']} ({num(r['unmatched_low']):.0f}%)" for r in far) + '.'),
        '<h2 class="pb">Structure maps</h2>']
    parts += [blk(f, f'Structure map of {m}.', f'UMAP of RDFs, smoothed densities. A: the {nw} Day minima that belong to modes '
                  '(darker = denser). Rows raw and relaxed: the same minima as outlines, the sampler&rsquo;s draws as colour. Bottom row: '
                  'each relaxed structure as a point coloured by its energy above Day&rsquo;s lowest minimum in our FF, lowest on top; far '
                  'left, Day&rsquo;s minima the same way. W: defined under '
                  f'Figure {{first}}. Relaxed MXtalGFlow draws far from every Day minimum: {num(r["unmatched"]):.0f}%, of them '
                  f'within 8 kJ/mol of Day&rsquo;s lowest: {100 * num(r["unmatched_low"]) / max(num(r["unmatched"]), 1e-9):.0f}%.')
              for m, (f, nw) in maps for r in stats if r['molecule'] == m and r['sampler'] == OURS]
    first = re.search(r'Figure (\d+)\. Structure map', ''.join(parts)).group(1)
    zfig = re.search(r'Figure (\d+)\. Learned space-group', ''.join(parts)).group(1)
    parts = [p.replace('W: defined under Figure {first}.', 'W: as in Figure ' + first + '.').replace('{wfig}', first)
             .replace('{zfig}', zfig) for p in parts]
    k = next(i for i, p in enumerate(parts) if f'Figure {first}. Structure map' in p)
    parts[k] = parts[k].replace(f'W: as in Figure {first}.', 'W: Wasserstein (earth mover&rsquo;s) distance between the N draws '
                                'and the M minima, in tolerances, computed on RDF distances d and not on the map:'
                                + EQ['w']
                                + 'T moves the draws onto the minima. All draws and all minima weigh the same. Weighting the minima '
                                f'by e<sup>&minus;E/kT</sup> at 300 K instead gives {avg(OURS, "w_boltzmann"):.1f} against '
                                f'{avg(OURS, "w"):.1f} for MXtalGFlow, averaged over {n_mol} molecules.')
    parts += ['<h2>Appendix A: definitions</h2>', f"""<dl>
<dt>Our FF</dt><dd>Force field for all relaxation and scoring here (exp-6, parameter set tuned_v2). Buckingham pairs A&nbsp;e<sup>&minus;Br</sup>
&minus; C/r<sup>6</sup> on FIT atom types (switched off over 9&ndash;10 &Aring;, with a long-range dispersion tail)
plus shifted-force Coulomb between MMFF94 charges scaled by 0.849. Parameters refitted to MACE-CSP + D3(BJ) energies
and cell gradients on 104 Day molecules. kJ/mol per molecule.</dd>
<dt>FIT+DMA</dt><dd>Day&rsquo;s energy model: FIT empirical exp-6 repulsion&ndash;dispersion plus distributed-multipole
electrostatics from the molecular wavefunction (DMACRYS).</dd>
<dt>&Delta;-ML</dt><dd>Day&rsquo;s machine-learned correction of FIT+DMA energies toward periodic DFT (B86bPBE+XDM);
covers part of some landscapes.</dd>
<dt>MACE-CSP</dt><dd>Machine-learned interatomic potential for molecular crystals (MACE-CSP-25.2, with D3(BJ)
dispersion); the source of the energies our FF was fitted to.</dd>
<dt>Tolerance</dt><dd>Per molecule, the largest RDF distance at which the fitted probability that a structure and a
reference minimum match under COMPACK (at least 15 of a 20-molecule shell overlaid, 30% and 30&deg; tolerances) is at
least 0.9. Fitted on about 170 structure&ndash;minimum pairs spread over RDF distance.</dd>
<dt>Mode</dt><dd>Day&rsquo;s minima relaxed in our FF and merged at the tolerance (complete linkage). A mode counts when its
lowest minimum lies within 8 kJ/mol of the landscape minimum under FIT+DMA and under &Delta;-ML (FIT+DMA alone where
&Delta;-ML does not cover it).</dd>
<dt>Modes found</dt><dd>Percentage of a molecule&rsquo;s modes within the tolerance of at least one relaxed draw free of severe
van der Waals overlap.</dd>
<dt>Coverage score</dt><dd>Modes found by n draws (expected over which n of the draws are taken) divided by the number 100 draws of
an ideal sampler find, each landing on one of the K modes with equal chance. n = 100 unless stated.</dd>
<dt>Density overlap</dt><dd>Shared area of the smoothed RDF-space densities of the relaxed draws and of the Day minima that belong
to modes (Gaussian kernel, half a tolerance). 100% = identical densities.</dd>
<dt>W</dt><dd>Wasserstein distance between the draws and the Day minima that belong to modes, on RDF distances, in
tolerances.</dd>
<dt>Inside / outside</dt><dd>A mode is inside the four groups when Day lists one of its minima in {SG4}.</dd>
<dt>Seen / unseen</dt><dd>Seen: the molecule&rsquo;s experimental crystal is in the training sets of both Clari and OXtal.
Unseen: missing from at least one of them.</dd>
</dl>"""]
    fig_n, tab_n = iter(['A1']), iter(['A1', 'A2'])
    parts += [tab(t_mol, 'Molecules left out.', 'Of the 38 in the set.'),
              '<h2 class="pb">Appendix B: per molecule</h2>']
    parts.append(blk(f_grid, 'Coverage score against draws, per molecule.', f'Title: molecule and its number of modes; '
                     f'fewest modes first. Draws relaxed for up to 500 steps; target: {N_REF} ideal draws.'))
    parts += [tab(t_size, 'Modes and tolerance per molecule.', f'{len(size)} molecules, fewest modes first.')]
    body = '\n'.join(parts)
    hp = os.path.join(a.out, 'report.html')
    with open(hp, 'w', encoding='utf-8') as fh:
        fh.write(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>CSP Benchmark on Day Landscapes</title>'
                 f'<style>{css}</style></head><body>{body}</body></html>')
    pdf = os.path.abspath(os.path.join(a.out, 'report.pdf'))
    subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--no-pdf-header-footer',
                    f'--print-to-pdf={pdf}', 'file:///' + os.path.abspath(hp).replace('\\', '/')], check=True,
                   capture_output=True)
    print(f'wrote {hp}\nwrote {pdf}')


if __name__ == '__main__':
    main()
