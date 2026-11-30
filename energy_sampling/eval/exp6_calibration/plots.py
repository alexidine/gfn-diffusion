"""Figures for the exp-6 calibration (docs/design/exp6_calibration_plan.md).

parity   held-out molecules (collect.py --role panel): exp-6 energy against MACE-CSP energy at every usable frame,
         published FIT and tuned side by side, pooled over molecules. Each energy relative to its molecule's lowest
         MACE-CSP frame; the exp-6 axis shifted per molecule by the weighted mean residual (fit.molecule_terms'
         weights), since a molecule's constant offset is not fitted. Top row: 0-40 kJ/mol; bottom row: 0-10 kJ/mol.
         Reads the energies evaluate.py baseline cached (OUT/eval_panel_energies.pt).

usage: python -m eval.exp6_calibration.plots OUT
Writes OUT/fig_parity.png.
"""
import argparse
import json
import os

import numpy as np
import torch

from eval.exp6_calibration import fit as F

INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
SOURCES = {'exp6_traj': ('#2a78d6', 'o', 'exp-6 search state'), 'exp6_min': ('#eb6834', 's', 'exp-6 minimum'),
           'mace_csp_min': ('#1baf7a', 'D', 'MACE-CSP minimum')}


def style(ax):
    ax.set_facecolor(SURF)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def parity(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    frames = F.Frames(os.path.join(out, 'frames_panel.pt'), 'cpu', 0.0)
    cache = torch.load(os.path.join(out, 'eval_panel_energies.pt'))
    base = json.load(open(os.path.join(out, 'eval_baseline.json')))
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 8.0), facecolor=SURF)
    for c, (field, label) in enumerate((('FIT', 'published FIT exp-6'), ('tuned', 'tuned exp-6'))):
        e6 = cache['fields'][field][0]
        xs, ys, ss = [], [], []
        for mol in frames.emin:
            idx = frames.of(mol)
            em = frames.e_mlip[idx].numpy() - frames.emin[mol]
            d = e6[idx].numpy() - frames.e_mlip[idx].numpy()
            w = np.maximum(np.exp(-em / F.T_W), F.W_FLOOR)
            xs.append(em)
            ys.append(em + d - (w * d).sum() / w.sum())
            ss.append(frames.source[idx].astype(str))
        x, y, s = np.concatenate(xs), np.concatenate(ys), np.concatenate(ss)
        rms_low = np.median([r[f'{field}_rms_low_kJ'] for r in base.values() if r[f'{field}_rms_low_kJ'] is not None])
        for r, lim in enumerate((40.0, 10.0)):
            ax = axes[r, c]
            style(ax)
            for src, (col, mk, _) in SOURCES.items():
                k = (s == src) & (x <= lim)
                ax.scatter(x[k], y[k], s=10 if r == 0 else 16, c=col, marker=mk, linewidths=0.3, edgecolors=SURF,
                           zorder=3)
            ax.plot([0, lim], [0, lim], color=INK2, linewidth=1, linestyle='--', zorder=2)
            ax.set_xlim(-0.5, lim)
            ax.set_ylim(-0.25 * lim, 1.25 * lim)
            ax.set_title(f'{label}, 0-{lim:g} kJ/mol', fontsize=9, color=INK, loc='left')
            if r == 1:
                ax.text(0.98, 0.04, f'RMS below 10 kJ/mol: {rms_low:.1f} kJ/mol (median over {len(base)} molecules)',
                        transform=ax.transAxes, ha='right', fontsize=7.5, color=INK2)
                ax.set_xlabel('MACE-CSP energy above the molecule\'s lowest frame (kJ/mol)', fontsize=8, color=INK2)
            if c == 0:
                ax.set_ylabel('exp-6 energy, aligned (kJ/mol)', fontsize=8, color=INK2)
    hand = [Line2D([], [], marker=mk, linestyle='', color=col, label=name) for col, mk, name in SOURCES.values()]
    fig.legend(handles=hand, loc='upper center', ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f'Exp-6 against MACE-CSP on {len(base)} held-out molecules (scaffolds not in the fit)', fontsize=10,
                 color=INK, y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = os.path.join(out, 'fig_parity.png')
    fig.savefig(p, dpi=150, bbox_inches='tight', facecolor=SURF)
    print('wrote', p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    a = ap.parse_args()
    parity(a.out)


if __name__ == '__main__':
    main()
