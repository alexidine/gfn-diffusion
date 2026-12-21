"""Small-tier benchmark report as a PDF, from the CSVs ``interim_dash``, ``report_stats``, ``recall`` and
``sg_all`` write (no recomputation).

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
#: samplers held out of the report (owner 2026-12-21)
HELD = ('MolCrystalFlow',)
SHORT = {'random search, four groups': 'random, four groups', 'random search, all groups': 'random, all groups'}
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
SG4 = 'P<span style="text-decoration:overline">1</span>, P2<sub>1</sub>/c, P2<sub>1</sub>2<sub>1</sub>2<sub>1</sub>, Pbca'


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
        ax.set_xlabel("energy above Day's lowest minimum (kJ/mol)")
        ax.grid(axis='x')
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(present)))
    axes[0].set_yticklabels([SHORT.get(s, s) for s in present])
    axes[0].set_ylim(len(present) - 0.5, -0.5)
    axes[0].tick_params(axis='y', length=0)
    return save(fig, out, 'fig_energy.svg')


def fig_dots(out, name, panels, samplers, ncols=2):
    """per panel (title, {row: per-molecule values}, x label, x max or (x min, x max)): mean over molecules with a 95% t-interval; a row is a
    sampler, or (sampler, label)"""
    from scipy import stats
    plt = mpl()
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, nrows * (0.2 * len(samplers) + 0.72)), sharey=True,
                             squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax, (title, vals, xlabel, span) in zip(axes.flat, panels):
        lo, hi = span if isinstance(span, tuple) else (0, span)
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
            ax.text(m + max(h, (hi - lo) / 40) + (hi - lo) / 60, i, f'{m:+.1f}' if lo < 0 else f'{m:.1f}', va='center', fontsize=7.2, color='#222222')
        ax.set_xlim(lo, hi)
        if lo < 0:
            ax.axvline(0, color='#777777', lw=0.9)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc='left', fontsize=8.5 if ncols < 4 else 7.6)
        ax.grid(axis='x')
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
    for row in axes:
        row[0].set_yticks(range(len(samplers)))
        row[0].set_yticklabels([SHORT.get(s, s) if isinstance(s, str) else s[1] for s in samplers])
        row[0].set_ylim(len(samplers) - 0.5, -0.6)
    fig.tight_layout(w_pad=1.08 if ncols < 4 else 0.7)
    return save(fig, out, name)


def legend_below(fig, plt, samplers, y=-0.02, ncol=4, **kw):
    hs = [plt.Line2D([], [], lw=2, marker=STYLE[s][1], color=STYLE[s][0], ms=4.5, label=SHORT.get(s, s))
          for s in samplers]
    fig.legend(handles=hs, loc='upper center', ncol=ncol, bbox_to_anchor=(0.5, y), fontsize=7.5, handletextpad=0.4, **kw)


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


GROUP_TEX = {1: 'P1', 2: 'P-1', 4: 'P2$_1$', 5: 'C2', 7: 'Pc', 9: 'Cc', 14: 'P2$_1$/c', 15: 'C2/c', 18: 'P2$_1$2$_1$2', 19: 'P2$_1$2$_1$2$_1$',
             29: 'Pca2$_1$', 33: 'Pna2$_1$', 43: 'Fdd2', 56: 'Pccn', 60: 'Pbcn', 61: 'Pbca', 62: 'Pnma'}


def draw_toy(ax):
    """what a mode is, on a 1D landscape: minima, merging at the tolerance, the energy window"""
    x, e, mx, me, lab, ok = toy_landscape()
    on, off = '#0b7285', '#9a9a9a'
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
    ax.text(10.1, -1.6, 'a draw here\nmatches the mode', fontsize=7.5, color=on, va='center')
    ax.plot([8.85, 8.85 + TOY_TOL], [19.6, 19.6], color='#222222', lw=1.4, marker='|', ms=6)
    ax.text(8.85 + TOY_TOL / 2, 20.3, 'tolerance', fontsize=7.5, ha='center', va='bottom')
    ax.set_xlim(0, 10)
    ax.set_ylim(-4.6, 23)
    ax.set_yticks([0, 8, 16])
    ax.set_xticks([])
    ax.spines['bottom'].set_visible(False)
    ax.set_xlabel('structure (one coordinate stands in for RDF distance)')
    ax.set_ylabel('energy (kJ/mol)')


def fitted(rows):
    """a molecule's calibration pairs: (RDF distance, molecules matched, sorted distances, fitted match probability, tolerance)"""
    from eval.day_bench.protocol_compack import isotonic_decreasing
    d, n = np.array([num(r['rdf']) for r in rows]), np.array([num(r['matched']) for r in rows])
    u, p = isotonic_decreasing(d, (n >= 15).astype(float))
    return d, n, u, p, num(rows[0]['tolerance'])


MATCH, MISS = '#0b7285', '#d9480f'


def fig_method(out, cal, example='imazol', top=0.35, bins=12):
    """A: the toy landscape; B: one molecule's COMPACK comparisons against RDF distance, with its tolerance; C: the
    same molecule's calibration curve, the share of matches in equal-count bins of distance and the fit"""
    plt = mpl()
    fig = plt.figure(figsize=(7.0, 4.55))
    g = fig.add_gridspec(2, 2, height_ratios=[1.12, 1], hspace=0.36, wspace=0.3)
    draw_toy(fig.add_subplot(g[0, :]))
    ax = fig.add_subplot(g[1, 0])
    d, n, u, p, tol = fitted(cal[example])
    ax.axvspan(0, tol, color='#e3f1f3', lw=0)
    ax.axhline(14.5, color='#777777', lw=0.8, ls='--')
    for k, c, lab in ((n >= 15, MATCH, 'yes'), (n < 15, MISS, 'no')):
        ax.scatter(d[k], n[k], s=11, color=c, lw=0, alpha=0.75, label=lab)
    ax.axvline(tol, color='#222222', lw=1.1)
    ax.text(tol + 0.006, 22.6, f'tolerance {tol:.3f}', fontsize=7.5, va='center')
    ax.text(top * 1.01, 14.5, '15', fontsize=7, color='#555555', ha='left', va='center')
    ax.set_ylim(0, 23.5)
    ax.set_yticks([0, 5, 10, 20])
    ax.set_ylabel('molecules overlaid\nby COMPACK, of 20')
    ax.set_xlabel(f'RDF distance, {example}')
    ax.legend(fontsize=7, loc='lower left', bbox_to_anchor=(0.0, 0.02), handletextpad=0.1, title='same crystal?', title_fontsize=7)
    ax = fig.add_subplot(g[1, 1])
    edge = np.quantile(d, np.linspace(0, 1, bins + 1))
    of = np.clip(np.searchsorted(edge, d, side='right') - 1, 0, bins - 1)
    ax.axvspan(0, tol, color='#e3f1f3', lw=0)
    ax.step(np.r_[0, u], np.r_[p[0], p], where='post', color='#222222', lw=1.6, label='fit')
    ax.plot([d[of == k].mean() for k in range(bins)], [(n[of == k] >= 15).mean() for k in range(bins)], 'o', ms=4.6, color=MATCH, mec='white',
            mew=0.6, label='share matched')
    ax.plot([0, tol], [0.9, 0.9], color='#777777', lw=0.8, ls='--')
    ax.axvline(tol, color='#222222', lw=1.1)
    ax.text(tol + 0.006, 1.06, f'tolerance {tol:.3f}', fontsize=7.5, va='center')
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 0.9])
    ax.set_ylabel('probability of a match')
    ax.set_xlabel(f'RDF distance, {example}')
    ax.legend(fontsize=7, loc='upper right', bbox_to_anchor=(1.03, 0.92))
    for ax in fig.axes[1:]:
        ax.set_xlim(0, top)
        ax.grid(True)
        ax.set_axisbelow(True)
    return save(fig, out, 'fig_method.svg')


def fig_fits(out, cal, ncols=6, top=0.35):
    """every molecule's COMPACK comparisons against RDF distance with its tolerance, smallest tolerance first"""
    plt = mpl()
    order = sorted(cal, key=lambda m: num(cal[m][0]['tolerance']))
    nrows = int(np.ceil(len(order) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 1.3 * nrows), sharex=True, sharey=True)
    for ax in axes.flat[len(order):]:
        ax.set_visible(False)
    for i, m in enumerate(order):
        ax = axes.flat[i]
        d, n, _, _, tol = fitted(cal[m])
        ax.axvspan(0, tol, color='#e3f1f3', lw=0)
        ax.axvline(tol, color='#222222', lw=0.8)
        ax.scatter(d, n, s=3.5, color=np.where(n >= 15, MATCH, MISS), lw=0, alpha=0.8)
        ax.set_title(f'{m} {tol:.3f}', fontsize=7, fontweight='normal', loc='left', pad=2)
        ax.set_xlim(0, top)
        ax.set_ylim(0, 21)
        ax.set_yticks([0, 15, 20])
        ax.set_xticks([0, 0.1, 0.2, 0.3])
        ax.set_xticklabels(['0', '0.1', '0.2', '0.3'])
        ax.tick_params(labelsize=6.5)
        if i + ncols >= len(order):
            ax.tick_params(labelbottom=True)
    fig.supylabel('molecules overlaid by COMPACK, of 20', fontsize=8)
    fig.supxlabel('RDF distance between structure and Day minimum', fontsize=8)
    fig.tight_layout(h_pad=0.5, w_pad=0.4)
    return save(fig, out, 'fig_fits.svg', letters=False)


def mean_at(curves, s, col, depth, draws):
    """mean over molecules of a recall_curves.csv column"""
    v = curves.get((s, int(depth), int(draws)))
    return np.mean([num(r[col]) for r in v]) if v else np.nan


YLAB = {'overlap': "overlap with Day's\nlandscape (%)", 'low10': 'recall, 10 most\nstable modes (%)', 'distinct': 'different low-energy\nstructures found (count)',
        'all': 'recall, all low-\nenergy modes (%)'}


def fig_recall(out, curves, samplers, rows=('overlap', 'low10')):
    """rows of measures against draws (500 steps), relaxation steps (500 draws) and energy calls (500 steps)"""
    plt = mpl()
    Ns = sorted({k[2] for k in curves})
    Es = sorted({k[1] for k in curves})
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.0, 1.9 * len(rows)), sharey='row', squeeze=False)
    for i, col in enumerate(rows):
        for s in samplers:
            kw = dict(color=STYLE[s][0], marker=STYLE[s][1], lw=1.7, ms=3.6)
            y = [mean_at(curves, s, col, 500, n) for n in Ns]
            axes[i, 0].plot(Ns, y, **kw)
            axes[i, 1].plot(Es, [mean_at(curves, s, col, e, 500) for e in Es], **kw)
            axes[i, 2].plot([mean_at(curves, s, 'calls', 500, n) * n / 1000 for n in Ns], y, **kw)
        axes[i, 0].set_ylabel(YLAB[col])
        for ax in axes[i]:
            ax.set_ylim(0, 100 if col != 'overlap' else 20)
    for j, lab in enumerate(('draws, fully relaxed', 'relaxation steps allowed, 500 draws', 'energy evaluations to relax (thousands)')):
        axes[-1, j].set_xlabel(lab)
    for ax in axes.flat:
        ax.set_xlim(0, None)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.tick_params(labelleft=True)
    fig.tight_layout(w_pad=1.2)
    legend_below(fig, plt, samplers)
    return save(fig, out, 'fig_recall.svg')


OUTCOME = (('on_mode', "one of Day's low-energy modes", '#0b7285'), ('on_other', "another Day minimum, higher in energy", '#8cc5cf'),
           ('low_near', 'low in energy, 1 to 3 tolerances from a Day minimum: match uncertain', '#f3c26b'),
           ('low_new', 'low in energy, more than 3 tolerances from every minimum compared', '#d9480f'),
           ('rest', 'high in energy, clashing, not converged or not rebuilt', '#dcdcdc'))


def fig_outcome(out, rec, energy, samplers):
    """A: overlap by the energy of the mode, 1 kJ/mol bins; B: where 500 relaxed draws end, in % of the draws"""
    plt = mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw=dict(width_ratios=[1, 1.5], wspace=0.62))
    ax = axes[0]
    for s in samplers:
        E = sorted({num(r['energy']) for r in energy})
        y = [np.nanmean([num(r['overlap']) for r in energy if r['sampler'] == s and num(r['energy']) == e]) for e in E]
        ax.plot(np.array(E) + 0.5, y, color=STYLE[s][0], lw=1.7, marker=STYLE[s][1], ms=3.6)
    ax.set_xlim(0, 8)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_ylim(0, 60)
    ax.set_xlabel("energy of the mode above\nDay's lowest (kJ/mol)")
    ax.set_ylabel("overlap with Day's\nlandscape (%)")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax = axes[1]
    for i, s in enumerate(samplers):
        left = 0
        for k, _, c in OUTCOME:
            v = np.mean([num(r[k]) for r in rec if r['sampler'] == s])
            ax.barh(i, v, 0.72, left=left, color=c, edgecolor='white', lw=0.8)
            if v >= 2.5:
                ax.text(left + v / 2, i, f'{v:.0f}', ha='center', va='center', fontsize=7, color='white' if k in ('on_mode', 'low_new') else '#222222')
            left += v
    ax.set_yticks(range(len(samplers)))
    ax.set_yticklabels([SHORT.get(s, s) for s in samplers])
    ax.set_ylim(len(samplers) - 0.5, -0.5)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 100)
    ax.set_xlabel('draws (%)')
    hs = [plt.Rectangle((0, 0), 1, 1, color=c, label=lab) for _, lab, c in OUTCOME]
    legend_below(fig, plt, samplers, y=-0.13, ncol=4)
    fig.legend(handles=hs, loc='upper center', ncol=2, bbox_to_anchor=(0.5, -0.27), fontsize=7.5, handlelength=1.0)
    return save(fig, out, 'fig_outcome.svg')


def fig_width(out, widths, samplers):
    """the overlap of all draws against the kernel's width"""
    plt = mpl()
    fig, ax = plt.subplots(figsize=(4.6, 2.3))
    W = sorted({num(r['width']) for r in widths})
    for s in samplers:
        ax.plot(W, [np.mean([num(r['overlap']) for r in widths if r['sampler'] == s and num(r['width']) == w]) for w in W], color=STYLE[s][0],
                marker=STYLE[s][1], ms=4, lw=1.7, label=SHORT.get(s, s))
    ax.axvline(0.5, color='#777777', lw=0.8, ls='--')
    ax.set_xscale('log')
    ax.set_xticks(W)
    ax.set_xticklabels([f'{w:g}' for w in W])
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_xlabel('width of the kernel (tolerances)')
    ax.set_ylabel("overlap with Day's landscape (%)")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, loc='center left', bbox_to_anchor=(1.02, 0.5))
    return save(fig, out, 'fig_width.svg')


def fig_steps(out, curves, samplers, Ns=(50, 100, 200, 500), ncols=4):
    """one panel per sampler: recall of the 10 most stable modes against relaxation steps, one line per draw count (lighter = fewer)"""
    import matplotlib.colors as mc
    plt = mpl()
    Es = sorted({k[1] for k in curves})
    nrows = int(np.ceil(len(samplers) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 2.05 * nrows), sharey=True, sharex=True, squeeze=False)
    for ax in axes.flat[len(samplers):]:
        ax.set_visible(False)
    for i, (ax, s) in enumerate(zip(axes.flat, samplers)):
        for j, n in enumerate(Ns):
            f = 0.3 + 0.7 * (j + 1) / len(Ns)
            shade = mc.to_hex(np.array(mc.to_rgb(STYLE[s][0])) * f + np.ones(3) * (1 - f))
            y = [mean_at(curves, s, 'low10', e, n) for e in Es]
            ax.plot(Es, y, color=shade, lw=1.6, marker='o', ms=2.6, label=f'{n} draws')
        ax.set_title(SHORT.get(s, s), loc='left', fontsize=8.5)
        ax.set_xlim(0, 510)
        ax.set_xticks([0, 250, 500])
        ax.set_ylim(0, 100)
        ax.legend(fontsize=6.8, loc='upper left', handletextpad=0.4, reverse=True)
        ax.grid(True)
        ax.set_axisbelow(True)
        if i + ncols >= len(samplers):
            ax.set_xlabel('relaxation steps')
            ax.tick_params(labelbottom=True)
    for row in axes:
        row[0].set_ylabel(YLAB['low10'])
    fig.tight_layout()
    return save(fig, out, 'fig_steps.svg')


#: the groups drawn as their own segment, in stacking order, with a colour; the four our model draws in are the strong ones
SEG = {2: '#5f3dc4', 14: '#0b7285', 19: '#d9480f', 61: '#c29100', 15: '#8fb8de', 4: '#a9d18e', 33: '#f2b8c6', 29: '#cdb7ea', 1: '#4d4d4d'}


def fig_sg(out, sg, day, csd, samplers):
    """space groups as drawn and after relaxation, one stacked bar per sampler (mean over molecules), Day's low-energy modes and CSD
    frequencies on top; right of each bar, the % shared with Day's modes of the same molecule"""
    plt = mpl()
    mols = sorted(day)
    share = {}
    for r in sg:
        share.setdefault((r['sampler'], r['stage']), {}).setdefault(r['molecule'], {})[int(r['group'])] = num(r['share'])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.27 * (len(samplers) + 2) + 0.75), sharey=True)
    avg = lambda per: {g: np.mean([v.get(g, 0.0) for v in per.values()]) for g in {g for v in per.values() for g in v}}  # noqa: E731
    for ax, stage, title in zip(axes, ('raw', 'relaxed'), ('As drawn', 'After relaxation')):
        bars = [("Day's low-energy modes", avg(day), None), ('CSD frequency', csd, None)]
        bars += [(SHORT.get(s, s), avg(share[s, stage]), np.mean([sum(min(v, day[m].get(g, 0.0)) for g, v in p.items())
                                                                  for m, p in share[s, stage].items()])) for s in samplers]
        for i, (lab, v, same) in enumerate(bars):
            y, left = i + (0.45 if i >= 2 else 0), 0.0
            for g, c in SEG.items():
                w = v.get(g, 0.0)
                ax.barh(y, w, 0.76, left=left, color=c, edgecolor='white', lw=0.7)
                if w >= 7:
                    ax.text(left + w / 2, y, f'{w:.0f}', ha='center', va='center', fontsize=6.6,
                            color='white' if g in (2, 14, 19, 61, 1) else '#222222')
                left += w
            ax.barh(y, 100 - left, 0.76, left=left, color='#e4e4e4', edgecolor='white', lw=0.7)
            if same is not None:
                ax.text(103, y, f'{same:.0f}', fontsize=7.2, va='center', ha='left', fontweight='bold')
        ax.text(103, 1.55, 'overlap\nwith Day', fontsize=6.2, va='bottom', ha='left', color='#444444', linespacing=0.95)
        ax.set_title(title, loc='left')
        ax.set_xlim(0, 100)
        ax.set_xlabel('structures (%)')
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks([i + (0.45 if i >= 2 else 0) for i in range(len(bars))])
    axes[0].set_yticklabels([b[0] for b in bars])
    axes[0].set_ylim(len(bars) - 0.05, -0.55)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c, label=GROUP_TEX[g]) for g, c in SEG.items()]
    hs.append(plt.Rectangle((0, 0), 1, 1, color='#e4e4e4', label='other groups'))
    fig.subplots_adjust(wspace=0.24)
    fig.legend(handles=hs, loc='upper center', ncol=10, bbox_to_anchor=(0.5, -0.03), fontsize=7.3, handlelength=0.9, columnspacing=1.0,
               handletextpad=0.4)
    return save(fig, out, 'fig_sg.svg')


def fig_molecules(out, rec, trained, samplers, mols, panels):
    """heatmaps, one row per molecule and one column per sampler; a corner dot: the sampler was trained on the molecule. Rows sorted
    by the mean of the first panel within the two strata"""
    plt = mpl()
    at = {(r['sampler'], r['molecule']): r for r in rec}
    M = [np.array([[num(at[s, m][k]) if (s, m) in at else np.nan for s in samplers] for m in mols]) for k, _, _ in panels]
    names = list(mols)
    order, n_un = [], 0
    for st in ('unseen', 'seen'):
        ms = [i for i, m in enumerate(names) if mols[m]['stratum'] == st]
        order += sorted(ms, key=lambda i: -np.nanmean(M[0][i]))
        n_un = n_un or len(ms)
    y = [i + (0.7 if i >= n_un else 0) for i in range(len(order))]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 5.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, V, (k, title, hi) in zip(axes, M, panels):
        cmap = plt.get_cmap('Blues')
        for a, i in enumerate(order):
            for j, s in enumerate(samplers):
                v = V[i, j]
                f = min(v / hi, 1.0) if np.isfinite(v) else 0
                ax.add_patch(plt.Rectangle((j - 0.5, y[a] - 0.5), 1, 1, facecolor=cmap(0.04 + 0.86 * f) if np.isfinite(v) else '#f1f1f1',
                                           edgecolor='white', lw=0.8))
                ax.text(j, y[a], f'{v:.0f}' if np.isfinite(v) else '–', fontsize=6.4, ha='center', va='center',
                        color='white' if f > 0.62 else '#222222')
                if trained.get((s, names[i])) == 'yes':
                    ax.plot(j + 0.36, y[a] - 0.3, 'o', ms=2.1, color='#e8590c', mec='white', mew=0.25, zorder=6)
        ax.set_xlim(-0.5, len(samplers) - 0.5)
        ax.set_ylim(y[-1] + 0.5, -0.5)
        ax.set_xticks(range(len(samplers)))
        ax.set_xticklabels([SHORT.get(s, s) for s in samplers], rotation=40, ha='left', rotation_mode='anchor', fontsize=7)
        ax.tick_params(length=0, top=False, labeltop=True, labelbottom=False, pad=2)
        ax.set_xlabel(title, fontsize=8.5, fontweight='bold')
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([names[i] for i in order], fontsize=7)
    for a, b, t in ((0, n_un - 1, f'not in both training sets ({n_un})'), (n_un, len(order) - 1, f'Clari and OXtal trained on ({len(order) - n_un})')):
        axes[0].text(-0.21, (y[a] + y[b]) / 2, t, rotation=90, va='center', ha='center', transform=axes[0].get_yaxis_transform(), fontsize=8,
                     color='#444444')
    return save(fig, out, 'fig_molecules.svg', letters=False)


def fig_grid(out, curves, mols, samplers, ncols=6):
    """one panel per molecule: recall of the 10 most stable modes against draws, one line per sampler, the molecule drawn; fewest modes
    first"""
    plt = mpl()
    order = sorted(mols, key=lambda m: num(mols[m]['window_modes']))
    nrows = int(np.ceil(len(order) / ncols))
    val = {(r['sampler'], r['molecule'], int(r['draws'])): num(r['low10']) for v in curves.values() for r in v if r['depth'] == '500'}
    Ns = sorted({k[2] for k in curves})
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 1.36 * nrows), sharex=True, sharey=True)
    for ax in axes.flat[len(order):]:
        ax.set_visible(False)
    for i, m in enumerate(order):
        ax, K = axes.flat[i], int(mols[m]['window_modes'])
        for s in samplers:
            if (s, m, 1) in val:
                ax.plot(Ns, [val[s, m, n] for n in Ns], color=STYLE[s][0], lw=1.2)
        ins = ax.inset_axes([0.02, 0.62, 0.38, 0.38])
        ins.imshow(mol_image(mols[m]['smiles']), interpolation='none')
        ins.set_axis_off()
        ax.set_title(f'{m} ({K})', fontsize=7, fontweight='normal', loc='left', pad=2)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.set_xlim(0, 505)
        ax.set_xticks([0, 250, 500])
        ax.tick_params(labelsize=6.5)
        ax.grid(True)
        ax.set_axisbelow(True)
        if i + ncols >= len(order):
            ax.tick_params(labelbottom=True)
    fig.supylabel("recall of Day's 10 most stable modes (%)", fontsize=8)
    fig.supxlabel('draws', fontsize=8)
    fig.tight_layout(h_pad=0.5, w_pad=0.4)
    legend_below(fig, plt, samplers)
    return save(fig, out, 'fig_grid.svg', letters=False)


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


E_TOP = 100.0  # kJ/mol, top of the maps' colour scale


def fig_map(out, land_dir, interim, mol, names, order, curves):
    """UMAP of one molecule's structures, every one a point coloured by its energy above Day's lowest minimum in our FF. Left: Day's
    minima that belong to modes. Then per sampler its raw draws above the same draws relaxed, over the outline of Day's minima, with
    the overlap (``recall``) of that stage."""
    from matplotlib.colors import PowerNorm
    from scipy.stats import gaussian_kde
    from eval.day_bench.protocol_report import mode_table, modes
    plt = mpl()
    M = dict(np.load(os.path.join(land_dir, f'{mol}_map.npz')).items())
    z = dict(np.load(os.path.join(interim, mol, 'score_all.npz')).items())
    cal = {r['level']: r for r in read(os.path.join(interim, mol, 'calibration', 'compack_calibration.csv'))}
    lab_of = modes(z['D_ref'], float(cal['15/20']['tolerance']))
    member = mode_table(z, lab_of, 8.0)['in_window'][lab_of]
    lowest = z['ref_e'].min()
    e_ref = dict(zip(z['ref_file'].astype(str)[member], z['ref_e'][member] - lowest))
    kind, label, fname, xy = M['kind'].astype(str), M['label'].astype(str), M['fname'].astype(str), M['xy']
    isref = (kind == 'ref') & np.isin(fname, list(e_ref))
    lo, hi = xy.min(0), xy.max(0)
    pad = 0.06 * (hi - lo)
    gx, gy = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], 220), np.linspace(lo[1] - pad[1], hi[1] + pad[1], 220))
    ref = gaussian_kde(xy[isref].T, bw_method=0.42 * isref.sum() ** (-1 / 6))(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ref /= ref.max()
    norm, cmap = PowerNorm(0.4, 0, E_TOP), plt.get_cmap('viridis')

    def draw(ax, pts, e, size):
        ax.contour(gx, gy, ref, levels=[0.02], colors=['#777777'], linewidths=[0.6], zorder=1)
        o = np.argsort(-e)  # lowest on top
        ax.scatter(pts[o, 0], pts[o, 1], s=size, c=np.clip(e[o], 0, E_TOP), cmap=cmap, norm=norm, lw=0, rasterized=True, zorder=2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(gx.min(), gx.max())
        ax.set_ylim(gy.min(), gy.max())
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color('#cccccc')

    keys = [k for k in order if np.any(label == k)]
    per_row = int(np.ceil(len(keys) / 2))
    fig = plt.figure(figsize=(7.0, 5.0))
    outer = fig.add_gridspec(2, 1, hspace=0.13)
    grids = [outer[b].subgridspec(2, per_row + 1, width_ratios=[1.75] + [1.0] * per_row, wspace=0.09, hspace=0.05) for b in (0, 1)]
    day = fig.add_subplot(grids[0][:, 0])
    draw(day, xy[isref], np.array([e_ref[f] for f in fname[isref]]), 7)
    day.set_title("Day's minima", fontsize=7.5, fontweight='bold')
    marks = [(day, 'A')]
    side = fig.add_subplot(grids[1][:, 0])
    side.set_axis_off()
    smi = {r['molecule']: r['smiles'] for r in read(os.path.join(interim, 'dash', 'molecules.csv'))}.get(mol)
    ins = side.inset_axes([0.14, 0.42, 0.6, 0.5])
    ins.imshow(mol_image(smi, 600), interpolation='none')  # 'none': embedded at its own resolution
    ins.set_axis_off()
    cax = side.inset_axes([0.06, 0.2, 0.76, 0.045])
    fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=cax, orientation='horizontal', ticks=[0, 2, 10, 30, 100])
    cax.set_xticklabels(['0', '2', '10', '30', '100+'], fontsize=6.5)
    cax.tick_params(length=2, pad=1.5)
    cax.set_title("energy above Day's\nlowest minimum (kJ/mol)", fontsize=7, fontweight='normal', pad=3)
    for i, k in enumerate(keys):
        g, j = grids[i // per_row], i % per_row + 1
        rec = {q['file']: q for q in read(os.path.join(interim, mol, f'{k}_refined', 'refine_exp6_tuned.csv'))}
        for row, (stage, depth) in enumerate((('raw', 0), ('relaxed', 500))):
            ax = fig.add_subplot(g[row, j])
            q = (label == k) & (kind == stage)
            draw(ax, xy[q], np.array([num(rec[f][f'e_{depth}']) for f in fname[q]]) - lowest, 3.2)
            r = next(r for r in curves[names[k], depth, 500] if r['molecule'] == mol)
            ax.text(0.03, 0.03, f"{num(r['overlap']):.0f}%", transform=ax.transAxes, fontsize=7, fontweight='bold', color='#111111', zorder=9,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=0.8))
            if row == 0:
                ax.set_title({'random search, four groups': 'random, 4', 'random search, all groups': 'random, all'}.get(names[k], names[k]),
                             fontsize=7.5, fontweight='bold', pad=3)
            if j == 1:
                ax.set_ylabel(stage, fontsize=7.5, labelpad=1.5)
                if i == 0:
                    marks.append((ax, 'BC'[row]))
    for ax, t in marks:
        ax.annotate(t, xy=(0, 1), xycoords='axes fraction', textcoords='offset points', xytext=(-3, 2), fontsize=9, fontweight='bold', ha='right',
                    va='bottom')
    return save(fig, out, f'fig_map_{mol}.svg', letters=False), int(member.sum())


def svg(path):
    with open(path, encoding='utf-8') as fh:
        s = fh.read()
    return s[s.index('<svg'):]


def table(head, rows, cls=''):
    h = ''.join(head)
    b = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)
    return f'<table class="{cls}"><thead>{h}</thead><tbody>{b}</tbody></table>'


#: how each sampler works: (how it draws the molecule, how it draws the crystal, what it learned from). Every draw is then
#: relaxed with Day's rigid conformer, whatever the sampler drew.
FACTS = {OURS: ('rigid molecule', 'space group', 'searched crystals, then energies (our FF)'),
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


#: the overlap's equation (MathML; Chrome typesets it)
_AVG = '<mfrac><mn>1</mn><mi>K</mi></mfrac><munder><mo>&sum;</mo><mi>j</mi></munder>'
_SUB = lambda a, b: f'<msub><mi>{a}</mi><mi>{b}</mi></msub>'  # noqa: E731
_DENS = lambda f, n, i: (f'<msub><mi>{f}</mi><mi>j</mi></msub><mo>=</mo><mfrac><mn>1</mn><mi>{n}</mi></mfrac><munder><mo>&sum;</mo><mi>{i}</mi></munder>'  # noqa: E731
                            f'<mi>k</mi><mo stretchy="false">(</mo>{_SUB("d", i + "j")}<mo stretchy="false">)</mo>')
_CAP = f'<mi mathvariant="normal">min</mi><mrow><mo>(</mo><mn>1</mn><mo>,</mo><mfrac>{_SUB("q", "j")}{_SUB("p", "j")}</mfrac><mo>)</mo></mrow>'
OVERLAP = ('<div class="eq"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi mathvariant="normal">overlap</mi><mo>=</mo>'
           f'<mfrac><mrow>{_AVG}{_CAP}</mrow><mrow><mtext>the same for 500 picks from the modes</mtext></mrow></mfrac><mo>,</mo><mspace width="1.6em"/>'
           f'{_DENS("p", "K", "i")}<mo>,</mo><mspace width="1.6em"/>{_DENS("q", "N", "y")}</mrow></math></div>')


def raw_energies(interim, mols, samplers):
    """{sampler: (mean, median)} of its raw draws' energy above Day's lowest minimum (kJ/mol per molecule), each taken per molecule and
    then averaged over molecules"""
    out = {}
    for m in mols:
        lowest = np.load(os.path.join(interim, m, 'score_all.npz'))['ref_e'].min()
        for k, s in KEYNAME.items():
            p = os.path.join(interim, m, f'{k}_refined', 'refine_exp6_tuned.csv')
            if s in samplers and os.path.exists(p):
                e = np.array([num(r['e_0']) for r in read(p) if r['e_0']]) - lowest
                out.setdefault(s, []).append((e.mean(), np.median(e)))
    return {s: np.mean(v, 0) for s, v in out.items()}


def groups_by_mode(interim, mols):
    """{molecule: {space group: % of its low-energy modes}}, a mode's group being Day's label of its lowest minimum in our FF"""
    from eval.day_bench.protocol_report import mode_table, modes
    out = {}
    for m in mols:
        z = dict(np.load(os.path.join(interim, m, 'score_all.npz')).items())
        cal = {r['level']: r for r in read(os.path.join(interim, m, 'calibration', 'compack_calibration.csv'))}
        of = modes(z['D_ref'], float(cal['15/20']['tolerance']))
        win = np.nonzero(mode_table(z, of, 8.0)['in_window'])[0]
        g = [int(z['ref_sg'][of == k][np.argmin(z['ref_e'][of == k])]) for k in win]
        out[m] = {x: 100 * g.count(x) / len(g) for x in set(g)}
    return out


def main():
    from eval.day_bench.protocol_random import csd_frequencies
    ap = argparse.ArgumentParser()
    ap.add_argument('dash')
    ap.add_argument('out')
    ap.add_argument('--maps', default='dikpip,jonsio,xuldud,tetraz,facfaq,benzen', help='molecules with a structure map in INTERIM/landscape')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    interim = os.path.dirname(os.path.abspath(a.dash))
    D = lambda f: read(os.path.join(a.dash, f))  # noqa: E731
    rec, stats, size, mols_all = D('recall.csv'), D('stats.csv'), D('mode_size.csv'), D('molecules.csv')
    of = lambda s, k: [num(r[k]) for r in rec if r['sampler'] == s]  # noqa: E731
    samplers = sorted({r['sampler'] for r in rec}, key=lambda s: (s.startswith('random'), -np.mean(of(s, 'overlap'))))
    energy = [r for r in D('energy.csv') if r['sampler'] in samplers]
    mols = {r['molecule']: r for r in mols_all if r['status'] == 'in draft'}
    n_mol = len(mols)
    trained = {(r['sampler'], r['molecule']): r['trained'] for r in D('reach.csv')}
    curves, cal = {}, {}
    for r in D('recall_curves.csv'):
        curves.setdefault((r['sampler'], int(r['depth']), int(r['draws'])), []).append(r)
    for r in D('calibration.csv'):
        cal.setdefault(r['molecule'], []).append(r)
    day = groups_by_mode(interim, mols)
    csd = {g: 100 * v for g, v in csd_frequencies('CHNOF_zp1').items()}

    per = lambda k: {s: of(s, k) for s in samplers}  # noqa: E731
    matched = {s: [x + y for x, y in zip(of(s, 'on_mode'), of(s, 'on_other'))] for s in samplers}
    f_method, f_fits = fig_method(a.out, cal), fig_fits(a.out, cal)
    f_energy = fig_energy(a.out, energy, samplers)
    f_draws = fig_dots(a.out, 'fig_draws.svg', [
        ('Clash, raw', per('severe_raw'), 'draws (%)', 135), ('Relaxation', per('steps'), 'steps, median', 260),
        ('Low in energy', per('low'), 'draws (%)', 135), ('On Day minima', matched, 'draws (%)', 85),
        ('Different structures', per('distinct'), 'count in C', 190)], samplers, ncols=5)
    f_recall = fig_recall(a.out, curves, samplers)
    f_outcome = fig_outcome(a.out, rec, D('overlap_energy.csv'), samplers)
    f_width = fig_width(a.out, D('overlap_width.csv'), samplers)
    f_steps = fig_steps(a.out, curves, samplers)
    f_sg = fig_sg(a.out, D('sg_all.csv'), day, csd, samplers)
    ours = {r['molecule']: num(r['overlap']) for r in rec if r['sampler'] == OURS}
    gap = {s: [num(r['overlap']) - ours[r['molecule']] for r in rec if r['sampler'] == s] for s in samplers if s != OURS}
    f_split = fig_dots(a.out, 'fig_split.svg', [
        ('All modes', per('overlap'), 'overlap (%)', 26), ('A minus MXtalGFlow', gap, 'difference (points)', (-13, 8)),
        ('Inside four groups', per('overlap_inside'), 'overlap (%)', 42), ('Outside', per('overlap_outside'), 'overlap (%)', 26)],
        samplers, ncols=4)
    f_mol = fig_molecules(a.out, rec, trained, samplers, mols, (
        ('overlap', "overlap with Day's landscape (%)", 50), ('low10', 'recall, 10 most stable modes (%)', 100)))
    f_grid = fig_grid(a.out, curves, mols, samplers)
    land = os.path.join(interim, 'landscape')
    order = [k for s in samplers for k in KEYNAME if KEYNAME[k] == s]
    maps = [(m, fig_map(a.out, land, interim, m, KEYNAME, order, curves))
            for m in a.maps.split(',') if os.path.exists(os.path.join(land, f'{m}_map.npz'))]

    raw_e = raw_energies(interim, mols, samplers)
    # samplers, grouped by how they draw the crystal
    cell = lambda t: f'<span class="tint" style="background:{TINT[t]}">{t}</span>'  # noqa: E731
    avg = lambda s, k: np.mean([num(r[k]) for r in stats if r['sampler'] == s])  # noqa: E731
    rows = []
    for crystal in ('space group', 'P1 cell', 'cluster, no cell'):
        for s in sorted((s for s in FACTS if FACTS[s][1] == crystal and s not in HELD), key=lambda s: (
                'rigid molecule', 'heavy atoms', 'all atoms').index(FACTS[s][0])):
            n = len(of(s, 'low10'))
            if not n:
                continue
            rows.append([esc(SHORT.get(s, s)) + (' (ours)' if s == OURS else ''), cell(crystal), cell(FACTS[s][0]), FACTS[s][2]] + (
                [n, f'{raw_e[s][0]:,.0f}', f'{raw_e[s][1]:,.0f}']))
    t_smp = table(['<tr><th>Sampler</th><th>Crystal drawn as</th><th>Molecule drawn as</th><th>Learned from</th><th>Molecules '
                   'scored</th><th>Raw energy, mean (kJ/mol)</th><th>Raw energy, median (kJ/mol)</th></tr>'], rows, 'smp')

    YES = {'seen': 'both', 'unseen': 'not both'}
    # molecules not in this draft
    def reason(r):  # interim_dash writes the reason from the data
        if r['status'].startswith('no usable'):
            return f"no tolerance: {r['passing_pairs']} of the 10 COMPACK matches needed to fit one"
        if r['status'].startswith('excluded'):
            return 'too small: with 2 heavy atoms no reference minimum can be rebuilt (0.1 &Aring;)'
        return esc(r['status'])
    t_mol = table(['<tr><th>Molecule</th><th>Clari and OXtal trained on it</th><th>Heavy atoms</th><th>Reason</th></tr>'],
                  [[esc(r['molecule']), YES[r['stratum']], r['heavy_atoms'], reason(r)] for r in mols_all if r['status'] != 'in draft'], 'txt')
    rows = [[esc(r['molecule']), YES[mols[r['molecule']]['stratum']], r['heavy_atoms'], r['window_minima'], r['modes'],
             f"{num(r['tolerance']):.3f}", f"{num(r['nn_spacing']):.3f}"]
            for r in sorted(size, key=lambda r: int(r['modes'])) if r['molecule'] in mols]
    t_size = table(['<tr><th>Molecule</th><th>Clari and OXtal trained on it</th><th>Heavy atoms</th><th>Day minima in the energy window</th>'
                    '<th>Modes</th><th>Tolerance (RDF distance)</th><th>Median distance to the nearest other minimum (RDF '
                    'distance)</th></tr>'], rows, 'num')

    css = """
@page { size: Letter; margin: 15mm 15mm 15mm 15mm; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 9.3pt; color: #1a1a1a; line-height: 1.32; }
h1 { font-size: 16pt; margin: 0 0 2pt 0; }
h2 { break-after: avoid; font-size: 11pt; margin: 12pt 0 4pt 0; border-bottom: 0.6pt solid #bbb; padding-bottom: 2pt; }
dl { margin: 0; display: grid; grid-template-columns: 8.2em 1fr; column-gap: 8pt; row-gap: 3pt; font-size: 8.8pt; }
dl.top { margin: 6pt 0 4pt 0; row-gap: 1.5pt; } dt { font-weight: bold; } dd { margin: 0; }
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
table.smp th:nth-child(-n+4), table.smp td:nth-child(-n+4) { text-align: left; }
table.smp td:nth-child(n+5) { text-align: right; }
table.smp td:nth-child(4) { white-space: nowrap; } table.smp { font-size: 8pt; } table.smp th, table.smp td { padding: 2pt 4pt; }
.tint { padding: 1pt 4pt; border-radius: 2pt; white-space: nowrap; }
.eq { margin: 4pt 0; font-size: 10pt; } .eq math { font-family: 'Cambria Math', math; } .blk { break-inside: avoid; } .pb { break-before: page; }
"""
    fig_n, tab_n = iter(range(1, 40)), iter(range(1, 40))
    cap = lambda title, text: f'<div class="cap"><b>Figure {next(fig_n)}. {title}</b> {text}</div>'  # noqa: E731
    tcap = lambda title, text: f'<div class="cap"><b>Table {next(tab_n)}. {title}</b> {text}</div>'  # noqa: E731
    blk = lambda f, title, text: f'<div class="blk"><figure>{svg(f)}</figure>{cap(title, text)}</div>'  # noqa: E731
    tab = lambda t, title, text: f'<div class="blk">{t}{tcap(title, text)}</div>'  # noqa: E731
    n_of = {s: len(of(s, 'low10')) for s in samplers}
    fewer = '; '.join(f'{SHORT.get(s, s)}: {n}' for s, n in n_of.items() if n < n_mol)
    mean = f'Mean over {n_mol} molecules' + (f' ({fewer})' if fewer else '')
    pairs = [len(v) for v in cal.values()]
    n_modes = [int(r['modes']) for r in size]
    allp = [(num(r['tolerances']), num(r['matched']) >= 15) for v in cal.values() for r in v]
    rate = lambda lo, hi: 100 * np.mean([y for d, y in allp if lo < d <= hi])  # noqa: E731
    tols = [num(v[0]['tolerance']) for v in cal.values()]
    heavy = [int(r['heavy_atoms']) for r in mols.values()]
    n_day = max(int(float(r['n_heavy'])) for r in read(os.path.join(os.path.dirname(__file__), 'panel', 'day_census.csv')) if r['n_heavy'])
    near = D('compack_near_misses.csv')
    sample = ('The tolerance is strict, so recall is a low estimate: of ' + f'{len(near)} sampled cases where a sampler came within three tolerances of one of the 10 most stable '
              f'modes without matching it, COMPACK matched {sum(num(r["matched"]) >= 15 for r in near)}.')
    asked = f'MXtalGFlow, SALA and random search (four groups) were run in {SG4} only, in CSD proportions'
    parts = [
        '<h1>CSP Benchmark on Day Landscapes</h1>',
        f"""<dl class="top">
<dt>Day landscapes</dt><dd>Predicted low-energy crystal structures of 1,007 rigid organic molecules (C, H, N, O and F, no rotatable bonds, up to {n_day} heavy
atoms), from quasi-random search in the 26 most common space groups with one molecule in the asymmetric unit (Taylor, Butler and Day, Faraday Discuss. 2025).</dd>
<dt>Our subset</dt><dd>{len(mols_all)} molecules with at most 8 heavy atoms and 20 to 500 structures within 8 kJ/mol of the lowest; {n_mol} can be scored ({min(heavy)} to {max(heavy)}
heavy atoms, Table A1).</dd>
</dl>""",
        '<h2>What counts as a match</h2>',
        blk(f_method, 'Modes, and the tolerance fitted for each molecule.',
            'A: a toy landscape. A mode is one distinct low-energy structure: Day&rsquo;s minima merged when closer than the tolerance, the lowest of them within 8 kJ/mol '
            'of the landscape&rsquo;s lowest. B: how the tolerance is set, for one molecule. Each point compares one structure with one Day minimum in two ways: across, '
            'the distance between their radial distribution functions (RDF); up, how many molecules of a 20-molecule cluster COMPACK can overlay '
            '(30%, 30&deg;). COMPACK decides what is the same crystal; the RDF distance is fast enough for every draw and every minimum. C: the calibration '
            'curve of the same molecule; points: share matched in bins of equal count. The tolerance is the largest RDF distance where the fitted probability of a COMPACK match is still 0.9. '
            f'Fitted per molecule: {min(tols):.3f} to {max(tols):.3f}, {min(pairs)} to {max(pairs)} comparisons each (Figure A1).'),
        '<h2>Samplers and their draws</h2>',
        tab(t_smp, 'Samplers.', f'{asked}; the P1-cell samplers were given 2, 4 or 8 molecules per cell. Molecules scored: of the {n_mol} that can be. Raw energy: of the '
            'draws before relaxation, per molecule, above Day&rsquo;s lowest minimum; taken for each molecule, then averaged over molecules. In our force field (FF), which is also the energy MXtalGFlow learned from. Not scored: Clari-H (draws pending), OXtal (its clusters have no unit cell).'),
        blk(f_energy, 'Energy of the draws, raw and relaxed.', f'All molecules pooled{" (" + fewer + ")" if fewer else ""}. Box: middle half of the draws; line: median; whiskers: '
            '5th to 95th percentile. Raw: after the drawn molecule is replaced by Day&rsquo;s rigid molecule, before relaxation. A is on a log scale.'),
        blk(f_draws, 'What the draws are, and what they relax to.', f'{mean}; bars: 95% t-interval over molecules. A: raw draws with heavy atoms of neighbouring molecules '
            'closer than 75% of their van der Waals distance. B: optimiser steps until the largest force on a molecule or the cell falls below 1.93 kJ/mol per &Aring; or radian, median draw; the energy may still be creeping down, and 500 steps is the limit. C: converged, no clash, within 8 kJ/mol of Day&rsquo;s lowest minimum; repeats of one structure all count. '
            'D: within the tolerance of any Day minimum. E: the draws in C with repeats removed: draws within one tolerance of each other count once.'),
        '<h2>Coverage of the low-energy landscape</h2>',
        blk(f_recall, 'Coverage against draws, relaxation and energy evaluations.', f'{mean}. A to C, overlap with Day&rsquo;s landscape: at each of Day&rsquo;s low-energy modes, the '
            'density of draws divided by the density of modes, capped at 1; averaged over the modes, and given as a percentage of what 500 random picks from Day&rsquo;s own '
            'list score on that molecule (Appendix A). A molecule with many modes is therefore not marked down for having them. D to F, recall: share of the 10 modes Day ranks most '
            'stable that at least one draw matches. Energy evaluations: one per relaxation step, over all draws; the cost of drawing and training is not included.'),
        blk(f_outcome, 'Overlap by energy, and where the draws end.', f'{mean}; 500 draws. A: the overlap of Figure 4 taken over the modes in each 1 kJ/mol bin of energy. B: every draw, in one of five outcomes, against Day&rsquo;s minima up to 10 kJ/mol. ' + sample),
        blk(f_steps, 'Recall against relaxation steps, by number of draws.', f'{mean}. Markers: the depths stored (0, 10, 30, 100, 300, 500 steps).'),
        '<h2>Space groups</h2>',
        blk(f_sg, 'Space groups of the samplers and of Day&rsquo;s low-energy modes.', f'{mean}. {asked}. As drawn: the group asked for (MXtalGFlow, random) or the '
            'symmetry found in the draw (the others); after relaxation: the symmetry found (spglib, 0.5 &Aring;). Bold, overlap with Day: for each space group take the smaller of the sampler&rsquo;s share and '
            'Day&rsquo;s share, and add these up; 100% when the two distributions are identical. Per molecule, then averaged.'),
        blk(f_split, 'Overlap with Day&rsquo;s landscape, and inside and outside four space groups.', f'{mean}; 500 draws; bars: 95% t-interval over molecules. B: difference to MXtalGFlow on the '
            f'same molecules. C and D: a molecule has {np.mean(n_modes):.0f} modes on average, '
            f'{np.mean([num(r["modes_inside"]) for r in rec if r["sampler"] == OURS]):.0f} of them in {SG4}, the only groups MXtalGFlow, SALA and random (four groups) were run in.'),
                blk(f_mol, 'Overlap and recall per molecule and sampler.', '500 draws. Rows sorted by the mean of the left panel. Orange dot: trained on that molecule&rsquo;s crystal. SALA&rsquo;s '
            f'training set is not public, so it has no dots; MXtalGFlow was trained on none of these molecules. Landscapes hold {min(n_modes)} to {max(n_modes)} modes.'),
        '<h2 class="pb">Structure maps</h2>']
    for m, (f, nw) in maps:
        parts.append(blk(f, f'Structure map of {m}.', f'Each point is one structure; similar structures lie close together (UMAP of RDFs). A: the {nw} Day minima that '
                         'belong to low-energy modes. B: raw draws. C: the same draws relaxed. Outline: where Day&rsquo;s minima lie. Colour: energy in our FF, lowest on top. '
                         'Bold: overlap with Day&rsquo;s landscape (Figure 4).'))
    parts += ['<h2>Appendix A: definitions</h2>', f"""<dl>
<dt>Our FF</dt><dd>Force field for all relaxation and scoring here (exp-6, parameter set tuned_v2). Buckingham pairs A&nbsp;e<sup>&minus;Br</sup>
&minus; C/r<sup>6</sup> on FIT atom types (switched off over 9&ndash;10 &Aring;, with a long-range dispersion tail)
plus shifted-force Coulomb between MMFF94 charges scaled by 0.849. Parameters refitted to MACE-CSP + D3(BJ) energies
and cell gradients on 104 other small molecules, none of them in Day&rsquo;s set. kJ/mol per molecule.</dd>
<dt>FIT+DMA</dt><dd>Day&rsquo;s energy model: FIT empirical exp-6 repulsion&ndash;dispersion plus distributed-multipole
electrostatics from the molecular wavefunction (DMACRYS).</dd>
<dt>&Delta;-ML</dt><dd>Day&rsquo;s machine-learned correction of FIT+DMA energies toward periodic DFT (B86bPBE+XDM);
covers part of some landscapes.</dd>
<dt>MACE-CSP</dt><dd>Machine-learned interatomic potential for molecular crystals (MACE-CSP-25.2, with D3(BJ)
dispersion); the source of the energies our FF was fitted to.</dd>
<dt>Tolerance</dt><dd>Per molecule, the largest RDF distance at which the fitted probability of a COMPACK match (at least 15 of a
20-molecule shell overlaid, 30% and 30&deg;) is at least 0.9. The fit is the best non-increasing curve through the matches (isotonic regression).</dd>
<dt>Mode</dt><dd>Day&rsquo;s minima relaxed in our FF and merged at the tolerance (complete linkage). A mode counts, and is low in energy, when its
lowest FIT+DMA energy and its lowest &Delta;-ML energy, possibly of two different members, are both within 8 kJ/mol of the landscape&rsquo;s lowest (FIT+DMA alone where
&Delta;-ML does not cover it). Modes are ranked by &Delta;-ML energy, or FIT+DMA where there is none. Only Day&rsquo;s minima up to 10 kJ/mol are used.</dd>
<dt>Overlap</dt><dd>K modes (i, j), N draws (y), d the RDF distance between two of them in tolerances, and k(d) = e<sup>&minus;d&sup2;/2w&sup2;</sup>, w = 0.5:""" + OVERLAP + f"""p corrects
for crowding; the denominator, the same average for 500 random picks from the modes, corrects for the number of modes. A clashing draw adds nothing but counts in N. Other widths: Figure A3.</dd>
<dt>Recall</dt><dd>Share of a set of modes matched by at least one draw. A draw matches a mode when it is within the tolerance of one of the mode&rsquo;s minima and does not clash. For n draws: the expected value over which n of the 500 are taken.</dd>
<dt>Clash</dt><dd>Two heavy atoms of neighbouring molecules closer than 75% of the sum of their van der Waals radii.</dd>
<dt>Low in energy (draws)</dt><dd>Converged, no clash, and within 8 kJ/mol of Day&rsquo;s lowest minimum in our FF.</dd>
<dt>Different structures</dt><dd>Low-energy draws grouped at one tolerance. Two draws count as different only if their distances to some Day minimum differ
by more than a tolerance, which guarantees an RDF distance above one tolerance; COMPACK may still call some of them the same crystal.</dd>
<dt>Inside / outside</dt><dd>A mode is inside the four groups when Day lists one of its minima in {SG4}.</dd>
</dl>"""]
    fig_n, tab_n = iter(['A1', 'A2', 'A3']), iter(['A1', 'A2'])
    parts += [tab(t_mol, 'Molecules left out.', 'Of the 38 in the set.'), '<h2 class="pb">Appendix B: per molecule</h2>',
              blk(f_fits, 'The tolerance fit of every molecule.', 'As Figure 1B; smallest tolerance first, the value beside the name. Blue: COMPACK match (15 or more of 20); orange: no match.'),
              blk(f_grid, 'Recall against draws, per molecule.', 'Title: molecule and its number of modes; fewest modes first. Fully relaxed draws.'),
              blk(f_width, 'Overlap against the width of the kernel.', f'{mean}; 500 relaxed draws. Dashed: the width used in the report.'),
              tab(t_size, 'Modes and tolerance per molecule.', f'{len(size)} molecules, fewest modes first.')]
    hp = os.path.join(a.out, 'report.html')
    with open(hp, 'w', encoding='utf-8') as fh:
        fh.write(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>CSP Benchmark on Day Landscapes</title>'
                 f'<style>{css}</style></head><body>' + '\n'.join(parts) + '</body></html>')
    pdf = os.path.abspath(os.path.join(a.out, 'report.pdf'))
    subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--no-pdf-header-footer',
                    f'--print-to-pdf={pdf}', 'file:///' + os.path.abspath(hp).replace('\\', '/')], check=True,
                   capture_output=True)
    print(f'wrote {hp}\nwrote {pdf}')


if __name__ == '__main__':
    main()
