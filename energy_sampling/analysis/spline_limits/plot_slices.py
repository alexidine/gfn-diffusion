"""Figure: the slice densities of the MIPCAS energy scans (Part C), one panel per latent row, every anchor overlaid
(each normalised to its own maximum), on the full row interval [-1, 1].

    python plot_slices.py    # -> fig/C_slices.png
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ['a', 'b', 'c', 'alpha', 'beta', 'gamma', 'centroid x', 'centroid y', 'centroid z', 'orient. 1', 'orient. 2',
         'orient. 3']


def main():
    S = torch.load(os.path.join(HERE, 'out', 'partC_scans.pt'), weights_only=False)
    T = S['T']
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(S['anchors'])))
    fig, axs = plt.subplots(3, 4, figsize=(12, 7), sharey=True)
    for j, ax in enumerate(axs.flat):
        for A, c in zip(S['anchors'], cols):
            sc = A['scans'][j]
            x, E = np.asarray(sc['x']), np.asarray(sc['E'])
            p = np.exp(-(E - E.min()) / T)
            ax.plot(x, p, color=c, lw=0.8)
        ax.set_title(f'row {j} ({NAMES[j]}){" circular" if S["circular"][j] else ""}', fontsize=8)
        ax.set_xlim(-1, 1)
        ax.tick_params(labelsize=7)
    for ax in axs[-1]:
        ax.set_xlabel('latent value', fontsize=8)
    for ax in axs[:, 0]:
        ax.set_ylabel('exp(-(E - E_min)/kT)', fontsize=8)
    fig.suptitle('MIPCAS 1-D energy slices through 8 anchors (eLJ, mk_dev scoring, kT 2.5 kJ/mol); '
                 'all other rows held at the anchor', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'fig', 'C_slices.png'), dpi=150)


if __name__ == '__main__':
    main()
