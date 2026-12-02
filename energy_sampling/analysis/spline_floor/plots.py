"""Figure for REPORT.md: the toys' summed floor KL against bins, best start vs the NF's uniform start, h_min 1e-7, with
the m1 training ends on U-Base (MLE on fresh exact draws, 20000 steps; D:/crystal_datasets/local_runs/toy_ladder/m1,
summary values copied below).

    python analysis/spline_floor/plots.py
"""
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from summarise import rows  # noqa: E402

BLUE, ORANGE, INK, INK2 = '#257de0', '#f47230', '#191919', '#666666'
# m1 battery end KL(p||q) (train set, final eval) on U-Base, crystal NF settings, h_min 1e-7: bins -> [seeds]
M1_END = {16: [0.0891], 32: [0.0106, 0.0114], 64: [0.0104]}


def summed(R, p, h, key):
    out = {}
    N = max(r['row'] for r in R if r['problem'] == p) + 1
    for K in sorted({r['bins'] for r in R}):
        per = defaultdict(list)
        for r in R:
            if r['problem'] == p and r['bins'] == K and r['h_min'] == h:
                per[r['row']].append(r[key])
        if len(per) == N:
            out[K] = sum(np.mean(v) for v in per.values())
    return out


def main():
    R = rows('toy_*.jsonl')
    probs = ['UBase', 'UMany', 'UStr', 'UDim8']
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, p in zip(axs, probs):
        for key, col, lab in (('kl', BLUE, 'best start (representational floor)'),
                              ('kl_uniform_init', ORANGE, 'uniform start (NF init), local descent')):
            s = summed(R, p, 1e-7, key)
            if s:
                ks = sorted(s)
                ax.plot(ks, [max(s[k], 1e-5) for k in ks], '-o', color=col, lw=2, ms=5, label=lab)
        if p == 'UBase':
            for K, v in M1_END.items():
                ax.plot([K] * len(v), v, 'x', color=INK, ms=8, mew=2, label='m1 training end (20k MLE steps)' if K == 16 else None)
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xticks([8, 16, 32, 64])
        ax.set_xticklabels(['8', '16', '32', '64'])
        ax.set_title(p, color=INK)
        ax.set_xlabel('spline bins per row', color=INK2)
        ax.grid(True, which='major', color='#e6e6e6', lw=0.8)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel('KL(p||q) summed over rows (nats)', color=INK2)
    axs[0].legend(fontsize=8, frameon=False, loc='lower left')
    fig.suptitle('One-block spline flow, unlimited conditioner: floor KL vs bins (h_min 1e-7, tied 2.0)', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'toy_floor_vs_bins.png'), dpi=110)
    print('wrote toy_floor_vs_bins.png')


if __name__ == '__main__':
    main()
