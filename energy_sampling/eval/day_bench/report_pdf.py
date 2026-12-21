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
        ax.set_xlabel('modes found (%)')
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


def calls_axis(ax):
    ax.set_xscale('log')
    ax.set_xlim(300, 2e5)
    ax.set_xticks([1e3, 1e4, 1e5])
    ax.set_xticklabels(['1k', '10k', '100k'])
    ax.minorticks_off()


def fig_axes(out, cube, calls, samplers):
    """modes found against draws (each relaxed up to 500 steps), relaxation steps (all 500 draws) and energy calls (best
    depth at each count); mean over molecules"""
    plt = mpl()
    Ns = sorted({int(x['N']) for x in cube})
    Es = sorted({int(x['E']) for x in cube})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
    for s in samplers:
        c, mk = STYLE.get(s, ('#000000', 'o'))
        axes[0].plot(Ns, [cube_mean(cube, s, '500', str(n), '1.0') for n in Ns], color=c, lw=1.8, marker=mk, ms=3)
        axes[1].plot(Es, [cube_mean(cube, s, str(e), '500', '1.0') for e in Es], color=c, lw=1.8, marker=mk, ms=4)
        got = list(calls[s].values())
        end = np.median([g[2] for g in got])
        x = got[0][0]
        y = np.mean([g[1] for g in got], 0)
        k = x <= end * 1.13  # the grid point next to the median spend
        axes[2].plot(x[k], y[k], color=c, lw=1.8)
        axes[2].plot(x[k][-1], y[k][-1], color=c, marker=mk, ms=4.5)
    axes[0].set_xlabel('draws')
    axes[1].set_xlabel('relaxation steps (at most)')
    axes[2].set_xlabel('energy calls per molecule')
    axes[0].set_ylabel('modes found (%)')
    axes[0].set_ylim(0, 100)
    for ax in axes[:2]:
        ax.set_xlim(0, 510)
    calls_axis(axes[2])
    for ax in axes:
        ax.grid(True)
        ax.set_axisbelow(True)
    fig.tight_layout()
    legend_below(fig, plt, samplers)
    return save(fig, out, 'fig_axes.svg')


def fig_grid(out, calls, mols, samplers, ncols=6):
    """one panel per molecule: modes found against energy calls, one line per sampler; fewest modes first"""
    plt = mpl()
    order = sorted(mols, key=lambda m: num(mols[m]['window_modes']))
    nrows = int(np.ceil(len(order) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 1.32 * nrows), sharex=True, sharey=True)
    for ax in axes.flat[len(order):]:
        ax.set_visible(False)
    for i, m in enumerate(order):
        ax = axes.flat[i]
        for s in samplers:
            if m in calls.get(s, {}):
                x, y, end = calls[s][m]
                k = x <= end * 1.13
                ax.plot(x[k], y[k], color=STYLE[s][0], lw=1.3)
        ax.set_title(f"{m} ({mols[m]['window_modes']})", fontsize=7, fontweight='normal', loc='left', pad=2)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        calls_axis(ax)
        ax.tick_params(labelsize=6.5)
        ax.grid(True)
        ax.set_axisbelow(True)
        if i + ncols >= len(order):
            ax.tick_params(labelbottom=True)
    fig.supylabel('modes found (%)', fontsize=8)
    fig.supxlabel('energy calls per molecule', fontsize=8)
    fig.tight_layout(h_pad=0.5, w_pad=0.4)
    legend_below(fig, plt, samplers)
    return save(fig, out, 'fig_grid.svg')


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
    """what a mode is, on a 1D landscape: minima, merging at the tolerance, the energy window, found and missed"""
    plt = mpl()
    x, e, mx, me, lab, ok = toy_landscape()
    on, off = '#0b7285', '#9a9a9a'
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    ax.axhspan(0, TOY_WINDOW, color='#e3f1f3', lw=0)
    ax.axhline(TOY_WINDOW, color=on, lw=0.8, ls='--')
    ax.text(10.1, TOY_WINDOW / 2, 'energy window:\n8 kJ/mol above\nthe lowest minimum', fontsize=7.5, color=on, va='center')
    ax.plot(x, e, color='#333333', lw=1.4)
    draws = [2.62, 2.95, 4.52, 6.05, 1.25, 8.6]
    n = 0
    for m in sorted(range(lab.max() + 1), key=lambda m: mx[lab == m].min()):
        k = lab == m
        c = on if ok[m] else off
        ax.scatter(mx[k], me[k], s=34, color=c if ok[m] else 'white', edgecolors=c, linewidths=1.2, zorder=4)
        if not ok[m]:
            ax.text(mx[k].mean(), me[k].min() - 0.9, 'outside\nthe window', fontsize=7, color='#6a6a6a', ha='center', va='top')
            continue
        n += 1
        lo, hi = mx[k].max() - TOY_TOL, mx[k].min() + TOY_TOL
        found = any(np.abs(mx[k] - d).min() <= TOY_TOL for d in draws)
        near = (mx[k].min() - TOY_TOL, mx[k].max() + TOY_TOL)
        ax.plot(near, [-1.6, -1.6], color=c, lw=5, solid_capstyle='butt', alpha=1.0 if found else 0.28)
        ax.text(np.mean(near), -2.5, f'mode {n}: ' + ('found' if found else 'missed'), fontsize=7.5, ha='center', va='top',
                color='#222222', fontweight='bold' if found else 'normal')
        if k.sum() > 1:
            ax.annotate('two minima closer than\nthe tolerance: one mode', xy=(mx[k].mean(), me[k].max() + 0.6),
                        xytext=(mx[k].mean(), 19.6), fontsize=7.5, ha='center', va='bottom', color='#222222',
                        arrowprops=dict(arrowstyle='-', color='#777777', lw=0.7))
    ax.scatter(draws, [-1.6] * len(draws), marker='|', s=90, color='#d9480f', linewidths=1.6, zorder=5)
    ax.text(10.1, -1.6, 'relaxed draws', fontsize=7.5, color='#d9480f', va='center')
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


def fig_size(out, size, reach, samplers):
    """left: modes against Day minima in the window, one point per molecule; right: reach against the number of modes"""
    plt = mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    ax.plot([15, 600], [15, 600], color='#999999', lw=0.8, ls=':')
    ax.text(330, 420, 'no merging', fontsize=7, color='#777777', rotation=39, ha='center', va='center')
    ax.scatter([num(r['window_minima']) for r in size], [num(r['modes']) for r in size], s=18, color='#0b7285', lw=0)
    ax.set_yscale('log')
    ax.set_yticks([20, 50, 100, 200, 500])
    ax.set_yticklabels(['20', '50', '100', '200', '500'])
    ax.set_ylim(15, 600)
    ax.set_xlabel('Day minima in the energy window (count)')
    ax.set_ylabel('modes (count)')
    modes = {r['molecule']: num(r['modes']) for r in size}
    ax = axes[1]
    for s in samplers:
        c, mk = STYLE[s]
        pts = [(modes[r['molecule']], num(r['reach'])) for r in reach if r['sampler'] == s and r['molecule'] in modes]
        ax.scatter(*zip(*pts), s=16, marker=mk, color=c, lw=0, alpha=0.9)
    ax.set_xlabel('modes of the molecule (count)')
    ax.set_ylabel('modes found (%)')
    ax.set_ylim(0, 100)
    for ax in axes:
        ax.set_xscale('log')
        ax.set_xlim(15, 600)
        ax.set_xticks([20, 50, 100, 200, 500])
        ax.set_xticklabels(['20', '50', '100', '200', '500'])
        ax.minorticks_off()
        ax.grid(True)
        ax.set_axisbelow(True)
    fig.tight_layout()
    legend_below(fig, plt, samplers)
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


def fig_zsg(out, zsg):
    """per molecule and group: the model's share against Day's (left); per molecule: distance from Day's shares, model
    against CSD frequencies (right)"""
    plt = mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axes[0]
    names = {'2': 'P-1', '14': 'P2$_1$/c', '19': 'P2$_1$2$_1$2$_1$', '61': 'Pbca'}
    for g, c, mk in (('2', '#5f3dc4', 'o'), ('14', '#0b7285', 's'), ('19', '#d9480f', '^'), ('61', '#7a7a7a', 'D')):
        r = [x for x in zsg if x['group'] == g]
        ax.scatter([100 * num(x['day']) for x in r], [100 * num(x['model']) for x in r], s=15, color=c, marker=mk, lw=0,
                   alpha=0.85, label=names[g])
    ax.set_xlabel("Day's landscape: share of the group (%)")
    ax.set_ylabel('MXtalGFlow: share of the group (%)')
    ax.legend(fontsize=7, loc='upper left', handletextpad=0.1)
    one = {x['molecule']: x for x in zsg}.values()
    axes[1].scatter([num(x['tv_csd']) for x in one], [num(x['tv_model']) for x in one], s=16, color='#257de0', lw=0)
    axes[1].set_xlabel('CSD frequencies: distance from Day (0 to 1)')
    axes[1].set_ylabel('MXtalGFlow: distance from Day (0 to 1)')
    axes[1].text(0.05, 0.93, 'CSD frequencies closer', fontsize=7, color='#666666')
    axes[1].text(0.97, 0.04, 'MXtalGFlow closer', fontsize=7, color='#666666', ha='right')
    for ax, hi in zip(axes, (100, 1)):
        ax.plot([0, hi], [0, hi], color='#999999', lw=0.8, ls=':')
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect('equal')
        ax.grid(True)
        ax.set_axisbelow(True)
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
        ax.set_title(SHORT.get(s, s), loc='left', fontsize=8.5)
        ax.set_xlim(0, 510)
        ax.set_xticks([0, 250, 500])
        ax.set_xlabel('relaxation steps (at most)')
        ax.set_ylim(0, 100)
        ax.legend(fontsize=6.8, loc='upper left', handletextpad=0.4, reverse=True)
        ax.grid(True)
        ax.set_axisbelow(True)
    for row in axes:
        row[0].set_ylabel('modes found (%)')
    fig.tight_layout()
    return save(fig, out, 'fig_EN.svg')


def kmean(kern, s, stage, width, N, col):
    v = [num(x[col]) for x in kern if x['sampler'] == s and x['stage'] == stage and x['width'] == width
         and x['N'] == N]
    return np.mean(v) if v else np.nan


def fig_kernel_width(out, kern, samplers):
    """kernel coverage against kernel width, all draws, raw and relaxed; every minimum counts equally"""
    plt = mpl()
    widths = sorted({float(x['width']) for x in kern})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, (stage, title) in zip(axes, (('raw', 'Raw draws'), ('relaxed', 'After relaxation'))):
        for s in samplers:
            ax.plot(widths, [kmean(kern, s, stage, f'{w:g}' if w != int(w) else f'{w:.1f}', '500', 'uniform')
                             for w in widths], color=STYLE.get(s, ('#000000', 'o'))[0], lw=2)
        ax.axvline(1.0, color='#888888', lw=0.8, ls=':')
        ax.set_title(title, loc='left', fontsize=8.5)
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 100)
        ax.set_xlabel('kernel width (tolerances)')
        ax.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('landscape covered (%)')
    fig.tight_layout()
    legend_below(fig, plt, samplers)
    return save(fig, out, 'fig_kernel_width.svg')


def fig_kernel_draws(out, kern, samplers, widths=('1.0', '3.0')):
    """kernel coverage (every minimum equal) against draws, relaxed, at a short and a long kernel width"""
    plt = mpl()
    Ns = sorted({int(x['N']) for x in kern})
    fig, axes = plt.subplots(1, len(widths), figsize=(7.0, 2.5), sharey=True)
    for ax, wd in zip(axes, widths):
        for s in samplers:
            c, mk = STYLE.get(s, ('#000000', 'o'))
            ax.plot(Ns, [kmean(kern, s, 'relaxed', wd, str(n), 'uniform') for n in Ns], color=c, lw=2, marker=mk,
                    ms=3.5, label=SHORT.get(s, s))
        ax.set_title(f'Kernel width {float(wd):g} tolerance{"s" if wd != "1.0" else ""}, after relaxation', loc='left',
                     fontsize=8.5)
        ax.set_xlim(0, 510)
        ax.set_ylim(0, 100)
        ax.set_xlabel('draws')
        ax.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('landscape covered (%)')
    fig.tight_layout()
    legend_below(fig, plt, samplers)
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


def rdf_wasserstein(D):
    """exact 1-Wasserstein distance between draws and minima, each set equally weighted, on their RDF distances ``D``
    [draws, minima]"""
    import ot
    return float(ot.emd2(np.full(len(D), 1 / len(D)), np.full(D.shape[1], 1 / D.shape[1]), D.astype(float),
                         numItermax=1_000_000))


def fig_map_density(out, land_dir, interim, mol, names, order, per_row=5):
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
    gx, gy = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], 300), np.linspace(lo[1] - pad[1], hi[1] + pad[1], 300))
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
    fig = plt.figure(figsize=(7.0, 3.5 * len(blocks)))
    outer = fig.add_gridspec(len(blocks), 1, hspace=0.16)
    slab, stage_of, deep = z['label'].astype(str), z['depth'].astype(int), int(z['depth'].max())
    for b, block in enumerate(blocks):
        gs = outer[b].subgridspec(2, per_row + 1 if len(blocks) > 1 else len(keys) + 1,
                                  width_ratios=[2.0] + [1.0] * (per_row if len(blocks) > 1 else len(keys)), wspace=0.13,
                                  hspace=0.06)
        if b == 0:
            ax = fig.add_subplot(gs[:, 0])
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
            for i, (stage, depth) in enumerate((('raw', 0), ('relaxed', deep))):
                ax = fig.add_subplot(gs[i, j + 1])
                pts = xy[(label == k) & (kind == stage)]
                if len(pts) > 5:
                    ax.contourf(gx, gy, density(pts), levels=[0.05, 0.2, 0.5, 1.01],
                                colors=[(*c, 0.25), (*c, 0.48), (*c, 0.75)])
                ax.contour(gx, gy, ref, levels=[0.02, 0.2, 0.7], colors=['#222222'], linewidths=[0.6, 0.8, 1.1])
                w = rdf_wasserstein(z['D'][(slab == k) & (stage_of == depth)][:, member]) / tol
                ax.text(0.03, 0.03, f'W = {w:.1f}', transform=ax.transAxes, fontsize=7, color='#111111', zorder=9,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.0))
                box(ax)
                if i == 0:
                    ax.set_title({'random search, four groups': 'random, 4 groups', 'random search, all groups': 'random, all'}
                                 .get(names[k], names[k]), fontsize=7.5, fontweight='bold')
                if j == 0:
                    ax.set_ylabel('raw' if stage == 'raw' else 'relaxed', fontsize=7.5, labelpad=1.5)
    return save(fig, out, f'fig_mapdens_{mol}.svg'), int(member.sum())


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dash')
    ap.add_argument('out')
    ap.add_argument('--maps', default='dikpip,jonsio,xuldud', help='molecules with a structure map in INTERIM/landscape')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    interim = os.path.dirname(os.path.abspath(a.dash))
    D = lambda f: read(os.path.join(a.dash, f))  # noqa: E731
    head = D('headline.csv')
    reach, energy = D('reach.csv'), D('energy.csv')
    sc, ledger = D('scorecard.csv'), D('ledger.csv')
    mols_all, smp = D('molecules.csv'), D('samplers.csv')
    samplers = [r['sampler'] for r in head]
    mols = {r['molecule']: r for r in mols_all if r['status'] == 'in draft'}
    n_mol = len(mols)
    steps = steps_of(interim, mols)
    ig, landing = D('ingroup.csv'), D('landing.csv')
    size, by_size, zsg = D('mode_size.csv'), D('mode_reach.csv'), D('zsg.csv')
    sgd, hits, moves = D('sg_draws.csv'), D('sg_hits.csv'), D('sg_moves.csv')
    trained = {(r['sampler'], r['molecule']): r['trained'] for r in reach}

    def per(rows_, cond, key='value', name_of=lambda r: r['sampler']):
        out = {}
        for r in rows_:
            if cond(r):
                out.setdefault(name_of(r), []).append(num(r[key]))
        return out

    igk = lambda r: KEYNAME.get(r['sampler'], r['sampler'])  # noqa: E731
    # equal in-group budget: molecules where every sampler has at least N draws landing in the four groups
    N_EQ = 100
    inside = [r for r in ig if r['window'] == 'all_inside']
    eq_mols = {m for m in mols if all(r['reach_at_%d' % N_EQ] != '' for r in inside if r['molecule'] == m)}
    cube = D('cube.csv')
    calls = calls_curves(interim, mols)
    f_toy = fig_toy(a.out)
    f_size = fig_size(a.out, size, reach, samplers)
    f_axes = fig_axes(a.out, cube, calls, samplers)
    f_grid = fig_grid(a.out, calls, mols, samplers)
    f_EN = fig_EN(a.out, cube, samplers)
    f_split = fig_dots(a.out, 'fig_split.svg', [
        ('All modes', per(by_size, lambda r: True, 'reach', lambda r: r['name']), 'modes found (%)', 70),
        ('Modes inside the four groups', per(inside, lambda r: True, 'reach_all_draws', igk), 'modes found (%)', 70),
        ('Modes outside the four groups', per(ig, lambda r: r['window'] == 'all_outside', 'reach_all_draws', igk),
         'modes found (%)', 70),
        (f'Inside the four groups, equal budget: {N_EQ} in-group draws',
         per(inside, lambda r: r['molecule'] in eq_mols, f'reach_at_{N_EQ}', igk), 'modes found (%)', 70)],
        samplers, ncols=2)
    val = lambda w: {(igk(r), r['molecule']): r['reach_all_draws'] for r in ig if r['window'] == w}  # noqa: E731
    f_mol = fig_reach(a.out, [('Modes inside the four groups', val('all_inside')),
                              ('Modes outside the four groups', val('all_outside'))], trained, samplers, mols)
    f_moves, f_zsg = fig_moves(a.out, moves), fig_zsg(a.out, zsg)
    f_en = fig_energy(a.out, energy, samplers)
    land = os.path.join(interim, 'landscape')
    order = [k for s in samplers for k in KEYNAME if KEYNAME[k] == s]
    maps = [(m, fig_map_density(a.out, land, interim, m, KEYNAME, order)) for m in a.maps.split(',')
            if os.path.exists(os.path.join(land, f'{m}_map.npz'))]
    kern = D('kernel.csv')
    f_kw = fig_kernel_width(a.out, kern, samplers)
    f_kn = fig_kernel_draws(a.out, kern, samplers)
    n_out = np.mean([num(r['window_modes']) for r in ig if r['window'] == 'all_outside' and r['sampler'] == 'long_ctl'])
    n_all = np.mean([num(r['window_modes']) for r in ig if r['window'] == 'all' and r['sampler'] == 'long_ctl'])

    # where draws start and land
    rows = []
    for s in samplers:
        L = [r for r in landing if KEYNAME.get(r['sampler']) == s]
        pc = lambda k: ('&ndash;' if any(r[k] == '' for r in L) else  # noqa: E731
                        f"{np.mean([100 * num(r[k]) / max(1, num(r['rebuilt'])) for r in L]):.1f}")
        rows.append([esc(SHORT.get(s, s)), pc('start_in_4g'), pc('relaxed_in_4g'), pc('relaxed_p1'),
                     pc('relaxed_other')])
    t_land = table(['<tr><th>Sampler</th><th>Drawn in the four groups (%)</th><th>Relaxed, in the four groups (%)</th>'
                    '<th>Relaxed, in P1 (%)</th><th>Relaxed, in another group (%)</th></tr>'], rows, 'num')

    # draws and relaxation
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

    # samplers
    rows = []
    for r in smp:
        st = r['status']  # computed from the data by interim_dash
        kind = {'ours': 'this work'}.get(r['kind'], r['kind'])
        how = re.sub(r'^(local CPU|cluster GPU),? ?', '', r['draws from']).replace(' (142/328/30)', '')
        rows.append([esc(SHORT.get(r['sampler'], r['sampler'])), kind,
                     esc('clusters of 30 molecules, no unit cell' if r['sampler'] == 'OXtal' else how), st])
    t_smp = table(['<tr><th>Sampler</th><th>Type</th><th>Draws from</th><th>Status</th></tr>'], rows,
                  'txt')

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

    # reach on all modes, on the lowest 20, and against random search on the same molecule
    rows = []
    for s in samplers:
        r = [x for x in by_size if x['name'] == s]
        v = {k: np.array([num(x[k]) for x in r]) for k in ('reach', 'reach_low', 'reach_minus_random_all')}
        q = np.nanpercentile(v['reach_minus_random_all'], [25, 50, 75])
        rows.append([esc(SHORT.get(s, s)), len(r), f"{v['reach'].mean():.1f}", f"{v['reach_low'].mean():.1f}",
                     '&ndash;' if s == 'random search, all groups' else f'{q[1]:+.1f} ({q[0]:+.1f} to {q[2]:+.1f})'])
    t_views = table(['<tr><th>Sampler</th><th>Molecules</th><th>Modes found, all modes (%, mean)</th><th>Modes found, 20 '
                     'lowest-energy modes (%, mean)</th><th>Minus random search on the same molecule (points, median and '
                     'quartiles)</th></tr>'], rows, 'num')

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
    t_hits = table(['<tr><th>How the mode was reached</th><th>Hits (%)</th><th>Modes, by their best hit (%)</th><th>Median '
                    'distance to the mode (tolerances)</th></tr>'], rows, 'num wrap')
    raw_hits = sum(r['raw_hit'] == 'True' for r in hits)

    changed = [r for r in sgd if r['drawn'] != r['relaxed_0.5']]
    n_known = len(changed)
    kinds = {k: 100 * sum(r['relation'] == k for r in changed) / n_known for k in ('loss', 'gain', 'same', 'unrelated')}
    pct_changed = 100 * n_known / len(sgd)
    out4 = {p: 100 * np.mean([r[f'relaxed_{p}'] not in ('2', '14', '19', '61') for r in sgd]) for p in ('0.1', '0.5', '1.0')}
    med = {f: np.median([num(r['distance']) for r in moves if r['changed'] == f]) for f in ('False', 'True')}

    one = {x['molecule']: x for x in zsg}.values()
    tvm, tvc = (np.array([num(x[k]) for x in one]) for k in ('tv_model', 'tv_csd'))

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
.blk { break-inside: avoid; } .pb { break-before: page; }
"""
    fig_n = iter(range(1, 30))
    tab_n = iter(range(1, 30))
    cap = lambda title, text: f'<div class="cap"><b>Figure {next(fig_n)}. {title}</b> {text}</div>'  # noqa: E731
    tcap = lambda title, text: f'<div class="cap"><b>Table {next(tab_n)}. {title}</b> {text}</div>'  # noqa: E731
    B = '500 draws per sampler and molecule'
    mean = f'Mean over {n_mol} molecules; {B}.'
    n_modes = [int(r['modes']) for r in size]
    blk = lambda f, title, text: f'<div class="blk"><figure>{svg(f)}</figure>{cap(title, text)}</div>'  # noqa: E731
    tab = lambda t, title, text: f'<div class="blk">{t}{tcap(title, text)}</div>'  # noqa: E731
    parts = [
        '<h1>CSP Benchmark on Day Landscapes</h1>',
        '<h2>Modes and tolerances</h2>',
        blk(f_toy, 'What counts as a mode, on a one-dimensional toy landscape.',
            'Minima closer than the tolerance merge into one mode. A mode counts when its lowest minimum lies in the energy '
            'window. A mode is found when a relaxed draw lies within the tolerance of one of its minima. In the benchmark, '
            'distance is between radial distribution functions (RDFs), the tolerance is set per molecule from COMPACK '
            'packing matches, and the window uses Day&rsquo;s energies (Appendix A).'),
        tab(t_smp, 'Samplers.', '500 draws per molecule. P1 cells of 2/4/8 molecules: 142/328/30 draws, no symmetry imposed. '
            f'Four space groups: {SG4}.'),
        blk(f_size, 'Landscape size, and its effect on the share of modes found.',
            f'One point per molecule ({n_mol} molecules). Left: modes against the Day minima they are merged from; the median '
            f'molecule keeps {kept:.2f} modes per minimum, so the count follows the size of the landscape rather than the '
            f'tolerance. Right: modes found with 500 relaxed draws, against the number of modes ({min(n_modes)} to '
            f'{max(n_modes)} per molecule).'),
        tab(t_views, 'Modes found, three ways of comparing across molecules.', f'{B}, up to 500 relaxation steps. The 20 '
            'lowest-energy modes give every molecule the same denominator. The last column compares each sampler with '
            'all-groups random search on the same molecule, then takes the median over molecules.'),
        '<h2>Coverage</h2>',
        blk(f_axes, 'Modes found against draws, relaxation steps and energy calls.',
            f'Mean over {n_mol} molecules. Left: draws, each relaxed for up to 500 steps. Middle: relaxation steps, all 500 '
            'draws. Right: total energy-and-gradient calls, using at each count the relaxation depth that finds most; lines end '
            'at the median number of calls spent on all 500 draws. Figure A1 shows the right panel per molecule.'),
        blk(f_EN, 'Modes found against relaxation steps, by number of draws.', f'Mean over {n_mol} molecules. Markers: the '
            'relaxation depths stored (0, 10, 30, 100, 300, 500 steps).'),
        blk(f_kw, 'Landscape covered against kernel width.', f'{mean} Every minimum counts equally: a minimum at distance d '
            'from the nearest draw scores exp(&minus;d<sup>2</sup>/2s<sup>2</sup>) for kernel width s. Dotted line: one '
            'tolerance.'),
        blk(f_kn, 'Landscape covered against draws, after relaxation.', f'Mean over {n_mol} molecules; per molecule, the mean '
            'over 50 random subsets of the draws. Every minimum counts equally.'),
        '<h2 class="pb">Space groups</h2>',
        blk(f_split, 'Modes found inside and outside the four space groups MXtalGFlow draws in.', f'Mean over {n_mol} '
            f'molecules with 95% t-interval, after relaxation. On average {n_all:.0f} modes per molecule, {n_out:.0f} of them '
            f'outside. Bottom right: each sampler gets the same number of draws in the right groups, {N_EQ} picked at random '
            f'from those whose relaxed structure is in the four groups ({len(eq_mols)} molecules where every sampler has '
            f'{N_EQ}).'),
        tab(t_hits, 'How MXtalGFlow reaches modes outside its four groups.', f'{len(hits)} hits on {n_hit_modes} modes '
            f'(a hit: one relaxed draw within the tolerance of one mode), {n_mol} molecules. '
            + ('No hit was' if not raw_hits else f'{raw_hits} hits were') + ' within the tolerance before relaxation.'),
        tab(t_land, 'Space group of draws before and after relaxation.', f'Mean over {n_mol} molecules, % of scored draws. '
            'Drawn: the group the sampler generated in (PackFlow: P1 cells). Relaxed: spglib at 0.5 &Aring;.'),
        blk(f_moves, 'How far MXtalGFlow draws move on relaxation, by whether the space group changed.',
            f'RDF distance between a raw draw and its own relaxed structure, {len(moves)} draws from {n_mol} molecules; dashed: '
            f'medians ({med["False"]:.1f} kept, {med["True"]:.1f} changed). Over all {len(sgd)} draws, {pct_changed:.0f}% change '
            f'group; of these {kinds["loss"]:.0f}% lose symmetry (subgroup), {kinds["gain"]:.0f}% gain it, {kinds["same"]:.0f}% '
            f'keep their rotations, {kinds["unrelated"]:.0f}% are unrelated. Draws outside the four groups at spglib tolerance '
            f'0.1 / 0.5 / 1.0 &Aring;: {out4["0.1"]:.0f} / {out4["0.5"]:.0f} / {out4["1.0"]:.0f}%.'),
        blk(f_mol, 'Modes found per molecule, inside and outside the four groups.', 'After relaxation. Rows sorted by '
            'MXtalGFlow inside the four groups within each stratum. Hollow marker: the sampler&rsquo;s training set contains '
            'that molecule&rsquo;s experimental crystal.'),
        '<h2>Space-group preferences of MXtalGFlow</h2>',
        blk(f_zsg, 'Learned space-group preferences against Day&rsquo;s landscapes.', f'{len(tvm)} molecules. Left: share of '
            'each group per molecule, from the model&rsquo;s learned log partition function (group averages set to CSD '
            'frequencies) and from Day&rsquo;s minima (sum of Boltzmann factors at 2.5 kJ/mol, basin widths ignored, FIT+DMA '
            f'energies). Right: total variation distance from Day, 0 = same shares; mean {tvm.mean():.2f} for the model, '
            f'{tvc.mean():.2f} for CSD frequencies, model closer on {int((tvm < tvc).sum())} molecules. The benchmark draws '
            'groups by CSD frequency, so these preferences do not enter the other results.'),
        '<h2>Draws and relaxation</h2>',
        blk(f_en, 'Energy of draws above the lowest reference minimum, raw and after relaxation.', 'All molecules pooled. Box: '
            '25th&ndash;75th percentile; line: median; whiskers: 5th&ndash;95th percentile. Raw panel on a log scale. 95th percentile, raw / relaxed '
            '(kJ/mol): ' + '; '.join(f'{SHORT.get(s, s)} {num(en[s, "raw"]["p95"]):,.0f} / {num(en[s, "500 steps"]["p95"]):.0f}'
                                     for s in samplers if (s, 'raw') in en) + '.'),
        tab(t_draws, 'Draws and relaxation.', 'Scored: draws that parse to a valid crystal and rebuild with Day&rsquo;s '
            'conformer; unscored draws count as misses. FIRE steps and convergence pooled over scored draws of all molecules.'),
        '<h2 class="pb">Structure maps</h2>']
    parts += [blk(f, f'Structure map of {m}.', f'UMAP of RDFs, smoothed densities. Left: the {nw} Day minima that belong to '
                  'modes, equally weighted (darker = denser). Others: the same minima as outlines, the sampler&rsquo;s draws as '
                  'colour. W: Wasserstein distance between draws and minima, computed on RDF distances rather than on the map, '
                  'in tolerances (lower = closer).') for m, (f, nw) in maps]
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
<dt>Landscape covered</dt><dd>Mean over the Day minima i that belong to modes of exp(&minus;d<sub>i</sub><sup>2</sup> /
2s<sup>2</sup>), with d<sub>i</sub> the RDF distance from minimum i to its nearest draw and s the kernel width, both in
tolerances.</dd>
<dt>Inside / outside</dt><dd>A mode is inside the four groups when Day lists one of its minima in {SG4}.</dd>
<dt>Seen / unseen</dt><dd>Seen: the molecule&rsquo;s experimental crystal is in the training sets of both Clari and OXtal.
Unseen: missing from at least one of them.</dd>
</dl>"""]
    fig_n, tab_n = iter(['A1']), iter(['A1', 'A2'])
    parts += [tab(t_mol, 'Molecules left out.', 'Of the 38 in the set.'),
              '<h2 class="pb">Appendix B: per molecule</h2>']
    parts.append(blk(f_grid, 'Modes found against energy calls, per molecule.', f'Title: molecule and its number of modes; '
                     f'fewest modes first. {B}; the relaxation depth that finds most at each call count.'))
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
