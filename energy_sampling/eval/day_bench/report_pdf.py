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
    for ax, stage, title, log in zip(axes, ('raw', '500 steps'), ('Raw draws', 'After 500 relaxation steps'),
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


def svg(path):
    with open(path, encoding='utf-8') as fh:
        s = fh.read()
    return s[s.index('<svg'):]


def table(head, rows, cls=''):
    h = ''.join(head)
    b = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)
    return f'<table class="{cls}"><thead>{h}</thead><tbody>{b}</tbody></table>'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dash')
    ap.add_argument('out')
    ap.add_argument('--date', default='18 Dec 2026')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = lambda f: read(os.path.join(a.dash, f))  # noqa: E731
    head, head4 = D('headline.csv'), D('headline_4g.csv')
    reach, effort, energy = D('reach.csv'), D('effort.csv'), D('energy.csv')
    sc, sc4, ledger = D('scorecard.csv'), D('scorecard_4g.csv'), D('ledger.csv')
    mols_all, smp = D('molecules.csv'), D('samplers.csv')
    samplers = [r['sampler'] for r in head]
    mols = {r['molecule']: r for r in mols_all if r['status'] == 'in draft'}
    n_mol = len(mols)
    n_un = sum(r['stratum'] == 'unseen' for r in mols.values())
    n_in = sum(r['status'] == 'in draft' for r in smp)

    f1 = fig_reach(a.out, reach, samplers, mols)
    f2 = fig_effort(a.out, effort, samplers)
    f3 = fig_energy(a.out, energy, samplers)

    # Table 1: primary endpoint, both views
    h4 = {r['sampler']: r for r in head4}
    leak = {r['sampler']: r['leak'] for r in sc}
    rows = []
    for r in head:
        s, r4 = r['sampler'], h4[r['sampler']]
        tr = leak.get(s, '')
        tr = '&ndash;' if tr.startswith('n/a') else tr.replace('trained on ', '').replace(' of ', ' / ')
        if s == OURS:
            rows.append([f'<b>{s}</b>', tr, f"<b>{r['mean']}</b>", '', '', '', f"<b>{r4['mean']}</b>", '', '', ''])
            continue
        iv = lambda x: x['interval'].replace(' to ', '&ndash;')  # noqa: E731
        rows.append([esc(SHORT.get(s, s)), tr, r['mean'], f"{num(r['diff']):+.1f} ({iv(r)})", esc(r['wtl']),
                     pfmt(r['p_holm']), r4['mean'], f"{num(r4['diff']):+.1f} ({iv(r4)})", esc(r4['wtl']),
                     pfmt(r4['p_holm'])])
    t1 = table(['<tr><th rowspan="2">Sampler</th><th rowspan="2">Trained on<br>(molecules)</th>'
                '<th colspan="4" class="grp">All space groups</th><th colspan="4" class="grp">Four space groups</th></tr>',
                '<tr>' + ('<th>Mean reach (%)</th><th>Difference (95% CI)</th>'
                          '<th>Higher / tied / lower</th><th>p</th>') * 2 + '</tr>'], rows, 'num')

    # Table 2: strata
    rows = []
    for s in samplers:
        cells = [esc(SHORT.get(s, s))]
        for col in ('reach', 'reach_4g'):
            for st in ('unseen', 'seen'):
                v = [num(r[col]) for r in reach if r['sampler'] == s and r['stratum'] == st]
                cells.append(f'{np.mean(v):.1f}' if v else '&ndash;')
        tr = [r['trained'] for r in reach if r['sampler'] == s]
        cells.insert(1, '&ndash;' if 'n/a' in tr else
                     f"{sum(r['trained'] == 'yes' for r in reach if r['sampler'] == s and r['stratum'] == 'unseen')}"
                     f" / {sum(r['trained'] == 'yes' for r in reach if r['sampler'] == s and r['stratum'] == 'seen')}")
        rows.append(cells)
    t2 = table(['<tr><th rowspan="2">Sampler</th><th rowspan="2">Trained on<br>(unseen / seen)</th>'
                '<th colspan="2" class="grp">All space groups</th><th colspan="2" class="grp">Four space groups</th></tr>',
                f'<tr><th>Unseen (n = {n_un})</th><th>Seen (n = {n_mol - n_un})</th>'
                f'<th>Unseen (n = {n_un})</th><th>Seen (n = {n_mol - n_un})</th></tr>'], rows, 'num')

    # Table 3: draw quality (medians over molecules), all groups
    led = {}
    for r in ledger:
        d = led.setdefault(r['sampler'], [0, 0, []])
        d[0] += int(r['draws'])
        d[1] += int(r['rebuilt'])
        d[2].append(int(r['rebuilt']) / int(r['draws']))
    rows = []
    s4 = {r['sampler']: r for r in sc4}
    scd = {r['sampler']: r for r in sc}
    for s in samplers:
        r = scd[s]
        d = led[s]
        rows.append([esc(SHORT.get(s, s)), f'{100 * d[1] / d[0]:.1f} ({100 * min(d[2]):.1f})', r['severe_raw'],
                     r['raw_energy'], r['deep_energy'], r['boltzmann_mass'], s4[s]['boltzmann_mass'],
                     r['effective_modes']])
    t3 = table(['<tr><th>Sampler</th><th>Draws scored, % (lowest molecule)</th><th>Severe overlap, raw (% of scored)</th>'
                '<th>Median energy, raw (kJ/mol)</th><th>Median energy, 500 steps (kJ/mol)</th>'
                '<th>Boltzmann mass found, all groups (%)</th><th>Boltzmann mass found, four groups (%)</th>'
                '<th>Effective modes among hits</th></tr>'], rows, 'num')

    # Table 4: samplers
    st_short = {'in draft': 'in this draft'}
    rows = []
    for r in smp:
        st = st_short.get(r['status'], r['status'].replace('running locally (CPU), after the first pass',
                                                           'running locally')
                          .replace('running on the cluster; local relax and score to follow', 'drawing on cluster')
                          .replace('drawn on the cluster; scoring route still to build', 'drawn; scoring route to build'))
        kind = {'ours': 'this work'}.get(r['kind'], r['kind'])
        rows.append([esc(SHORT.get(r['sampler'], r['sampler'])), kind, esc(r['draws from']), st])
    t4 = table(['<tr><th>Sampler</th><th>Type</th><th>Draws (500 per molecule)</th><th>Status</th></tr>'], rows, 'txt')

    # Table 5: molecules not in this draft
    why = lambda s: ('first pass running' if s.startswith('pending: first pass') else  # noqa: E731
                     'fewer than 3 heavy atoms (crystal frame undefined)' if s.startswith('excluded') else
                     'rerun pending after a frame-construction fix' if s.startswith('pending: rerun') else
                     'no identity tolerance (9 calibration pairs pass, 10 needed)' if s.startswith('no usable') else s)
    rows = [[esc(r['molecule']), r['stratum'], r['heavy_atoms'], why(r['status'])]
            for r in mols_all if r['status'] != 'in draft']
    t5 = table(['<tr><th>Molecule</th><th>Stratum</th><th>Heavy atoms</th><th>Reason</th></tr>'], rows, 'txt')

    css = """
@page { size: Letter; margin: 16mm 15mm 16mm 15mm; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 9.5pt; color: #1a1a1a; line-height: 1.35; }
h1 { font-size: 16pt; margin: 0 0 2pt 0; }
.sub { color: #555; font-size: 9pt; margin-bottom: 10pt; }
h2 { font-size: 11pt; margin: 14pt 0 4pt 0; border-bottom: 0.6pt solid #bbb; padding-bottom: 2pt; }
ul { margin: 2pt 0 0 0; padding-left: 14pt; } li { margin: 1.5pt 0; }
table { border-collapse: collapse; width: 100%; font-size: 8.3pt; margin: 4pt 0 2pt 0; }
th, td { padding: 2.5pt 5pt; border-bottom: 0.5pt solid #ddd; vertical-align: top; }
thead th { border-bottom: 0.8pt solid #888; font-weight: bold; text-align: right; }
thead th.grp { text-align: center; border-bottom: 0.5pt solid #bbb; }
table.num td { text-align: right; white-space: nowrap; } td:first-child { white-space: nowrap; } table.num td:first-child, table.num th:first-child { text-align: left; }
table.txt th, table.txt td { text-align: left; }
.cap { font-size: 8.5pt; color: #333; margin: 3pt 0 10pt 0; }
.cap b { color: #000; }
figure { margin: 6pt 0 0 0; break-inside: avoid; } figure svg { max-width: 100%; height: auto; display: block; margin: 0 auto; }
.blk { break-inside: avoid; } .pb { break-before: page; }
"""
    body = f"""
<h1>CSP generators on Day&rsquo;s landscapes: small tier, interim</h1>
<div class="sub">{a.date} &middot; {n_mol} of 38 molecules &middot; {n_in} of {len(smp)} samplers &middot;
energy: exp-6 (tuned_v2)</div>

<h2>Setup</h2>
<ul>
<li><b>Molecules.</b> 38 from Day&rsquo;s 1,007 rigid-molecule CSP landscapes: 19 <i>unseen</i> (absent from the
training data of the Clari line or of OXtal) and 19 <i>seen</i>, drawn at random.</li>
<li><b>Draws.</b> 500 per sampler and molecule, each relaxed by FIRE under exp-6 for up to 500 steps.</li>
<li><b>Window modes.</b> Day&rsquo;s minima relaxed under exp-6 and merged at a per-molecule identity tolerance (RDF
distance); a mode is in the window when it lies within 8 kJ/mol of the landscape minimum under FIT+DMA and under the
&Delta;-ML correction.</li>
<li><b>Reach.</b> Percentage of window modes matched by at least one relaxed draw free of severe van der Waals overlap.
Primary endpoint: mean reach over molecules.</li>
<li><b>Views.</b> <i>All space groups</i>: every window mode. <i>Four space groups</i>: window modes in {SG4} only, the
groups MXtalGFlow samples (window still set by the lowest minimum over all groups).</li>
</ul>

<div class="blk">
<h2>Primary endpoint</h2>
{t1}
<div class="cap"><b>Table 1. Mean reach per sampler.</b> {n_mol} molecules. Difference: MXtalGFlow minus sampler, in points of
mean reach, with a paired 95% t-interval over molecules. Higher / tied / lower: molecules where MXtalGFlow reach is
above, equal to or below the sampler&rsquo;s. p: paired sign-flip test on per-molecule differences (200,000 random flips), Holm-adjusted over the three
comparisons in each view. Trained on: molecules whose experimental crystal is in the sampler&rsquo;s training set.</div>
</div>

<div class="blk">
{t2}
<div class="cap"><b>Table 2. Mean reach (%) by training-data stratum.</b> Unseen: absent from the Clari-line or OXtal
training data; seen: present in both.</div>
</div>

<figure class="pb">{svg(f1)}</figure>
<div class="cap"><b>Figure 1. Reach per molecule.</b> Left: all space groups; right: four space groups. Rows sorted by
MXtalGFlow reach within each stratum. Hollow marker: the sampler&rsquo;s training set contains that molecule&rsquo;s
experimental crystal.</div>

<div class="blk">
<figure style="margin-top:10pt">{svg(f2)}</figure>
<div class="cap"><b>Figure 2. Window modes found against energy calls, all space groups.</b> Median over {n_mol}
molecules; at each call count, the relaxation depth (0&ndash;500 steps) with the highest coverage. Curves end at the
calls the sampler spent on all 500 draws.</div>
</div>

<div class="blk">
<h2>Draw quality</h2>
<figure>{svg(f3)}</figure>
<div class="cap"><b>Figure 3. Energy of draws above the lowest reference minimum, all molecules pooled.</b>
Box: 25th&ndash;75th percentile; line: median; whiskers: 5th&ndash;95th percentile. Raw panel on a log scale.</div>
{t3}
<div class="cap"><b>Table 3. Draw quality, medians over molecules.</b> Scored: draws that parse to a valid crystal and
rebuild with Day&rsquo;s conformer; unscored draws count as misses. Boltzmann mass: share of the window&rsquo;s 300 K
Boltzmann weight in modes found. Effective modes: 1 / &Sigma; (share of hits per mode)<sup>2</sup>.</div>
</div>

<div class="blk">
<h2>Coverage of this draft</h2>
{t4}
<div class="cap"><b>Table 4. Samplers.</b> P1 cells of 2/4/8 molecules: 142/328/30 draws per molecule. Four space groups:
{SG4}.</div>
</div>
<div class="blk">
{t5}
<div class="cap"><b>Table 5. Molecules not in this draft.</b></div>
</div>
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
