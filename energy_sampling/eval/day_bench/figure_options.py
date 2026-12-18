"""Candidate layouts for one figure carrying draws N, relaxation steps E and match radius r together (for the owner
to choose from; not part of the report). Reads INTERIM/dash/cube.csv (coverage_cube) and the interim refine records.

Option A: heat maps of coverage C(E, N), one per sampler (columns) and radius (rows).
Option B: cost frontier: every (E, N) pair as a point at its energy calls (N draws x mean calls per draw to depth E)
and coverage, the upper envelope drawn per sampler; one panel per radius. Mean over molecules of both coordinates.

usage (from energy_sampling/): python -m eval.day_bench.figure_options INTERIM OUT
"""
import os
import sys

import numpy as np

from eval.day_bench.report_pdf import CHROME, KEYNAME, SHORT, STYLE, mpl, num, read, save, svg

RADII = ('1.0', '2.0', '3.0')


def main(interim, out):
    os.makedirs(out, exist_ok=True)
    cube = read(os.path.join(interim, 'dash', 'cube.csv'))
    samplers = list(dict.fromkeys(x['sampler'] for x in cube))
    Es = sorted({int(x['E']) for x in cube})
    Ns = sorted({int(x['N']) for x in cube})
    mean = {}
    for x in cube:
        mean.setdefault((x['sampler'], int(x['E']), int(x['N']), x['r']), []).append(num(x['modes']))
    mean = {k: np.mean(v) for k, v in mean.items()}
    plt = mpl()

    # A: heat maps
    fig, axes = plt.subplots(len(RADII), len(samplers), figsize=(7.0, 5.4), sharex=True, sharey=True)
    for i, r in enumerate(RADII):
        for j, s in enumerate(samplers):
            NL = [n for n in Ns if n % 25 == 0]
            Z = np.array([[mean.get((s, e, n, r), np.nan) for n in NL] for e in Es])
            ax = axes[i, j]
            im = ax.pcolormesh(np.r_[0, np.array(NL) + 12.5], np.arange(len(Es) + 1) - 0.5, Z, cmap='Blues', vmin=0,
                               vmax=100, shading='flat')
            ax.set_xticks([0, 250, 500])
            ax.set_xlim(0, 512.5)
            ax.set_yticks(range(len(Es)))
            ax.set_yticklabels([str(e) for e in Es], fontsize=6.5)
            for (a_, b_), v in np.ndenumerate(Z):
                if NL[b_] in (100, 300, 500):
                    ax.text(NL[b_], a_, f'{v:.0f}', ha='center', va='center', fontsize=5.5,
                            color='white' if v > 55 else '#222222')
            if i == 0:
                ax.set_title(SHORT.get(s, s), fontsize=8)
            if j == 0:
                ax.set_ylabel(f'{float(r):g} tol.: steps E', fontsize=7.5)
            if i == len(RADII) - 1:
                ax.set_xlabel('draws N', fontsize=7.5)
    fig.colorbar(im, ax=axes, shrink=0.6, label='window modes found (%)')
    fa = save(fig, out, 'option_A.svg')

    # B: cost frontier
    calls = {}  # (sampler, E) -> mean over molecules of mean calls per draw to depth E
    mols = sorted({x['molecule'] for x in cube})
    for key, s in KEYNAME.items():
        per = {e: [] for e in Es}
        for m in mols:
            p = os.path.join(interim, m, f'{key}_refined', 'refine_exp6_tuned.csv')
            if not os.path.exists(p):
                continue
            st = np.array([int(r['steps']) if r['rebuilt'] == 'True' and r['steps'] != '' else 0 for r in read(p)])
            for e in Es:
                per[e].append(np.minimum(st, e).mean())
        for e in Es:
            if per[e]:
                calls[(s, e)] = np.mean(per[e])
    fig, axes = plt.subplots(1, len(RADII), figsize=(7.0, 2.6), sharey=True)
    for ax, r in zip(axes, RADII):
        for s in samplers:
            c, mk = STYLE.get(s, ('#000000', 'o'))
            pts = sorted((n * calls[(s, e)], mean[(s, e, n, r)]) for e in Es for n in Ns if e > 0)
            xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
            ax.scatter(xs, ys, s=5, color=c, alpha=0.35, lw=0)
            env = np.maximum.accumulate(ys)
            ax.plot(xs, env, color=c, lw=2, label=SHORT.get(s, s))
        ax.set_xscale('log')
        ax.set_xlim(1e2, 1.2e5)
        ax.set_title(f'{float(r):g} tolerance{"s" if r != "1.0" else ""}', loc='left')
        ax.set_xlabel('energy calls per molecule')
        ax.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('window modes found (%)')
    axes[0].set_ylim(0, 100)
    axes[0].legend(fontsize=7, loc='upper left')
    fb = save(fig, out, 'option_B.svg')

    body = (f'<h2>Option A. Coverage over relaxation steps E and draws N, per sampler and radius</h2><figure>{svg(fa)}'
            '</figure><p class="cap">Mean over 26 molecules of the share of window modes found (%). Rows: match radius '
            '(1, 2, 3 tolerances); columns: samplers; within a panel, rows E = 0 (raw) to 500 steps, columns N = 25 '
            'to 500 draws in steps of 25 (linear); numbers at N = 100, 300, 500.</p>'
            f'<h2>Option B. Coverage against energy calls, every (E, N) pair, per radius</h2><figure>{svg(fb)}</figure>'
            '<p class="cap">Each point: one (E, N) pair, at N draws &times; mean calls per draw to depth E, and the '
            'share of window modes found; mean over 26 molecules. Line: the best coverage reachable at or below '
            'each call count.</p>')
    css = ('@page { size: Letter; margin: 15mm; } body { font-family: Arial; font-size: 9pt; } h2 { font-size: 11pt; } '
           '.cap { font-size: 8.4pt; color: #333; } figure { margin: 0; } figure svg { max-width: 100%; height: auto; }')
    hp = os.path.join(out, 'options.html')
    with open(hp, 'w', encoding='utf-8') as fh:
        fh.write(f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{css}</style></head><body>{body}</body></html>')
    import subprocess
    pdf = os.path.abspath(os.path.join(out, 'figure_options.pdf'))
    subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={pdf}',
                    'file:///' + os.path.abspath(hp).replace('\\', '/')], check=True, capture_output=True)
    print('wrote', pdf)


if __name__ == '__main__':
    main(*sys.argv[1:3])
