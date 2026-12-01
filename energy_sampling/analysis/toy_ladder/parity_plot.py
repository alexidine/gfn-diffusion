"""Parity plots of one ladder arm from its parity.jsonl (written at every eval, on 8 training conditions): q's own draws
and the stored rows, each row's log q(x) against its exact log p(x) = log R(x) - log Z (q = p puts every row on the
diagonal). Columns: the last MLE eval, the middle of TB, the last TB eval. Rows: log q vs log p; the residual
log q - log p vs log p (how the loss distributes over reward); the distribution of log p by source.

    python analysis/toy_ladder/parity_plot.py <out.png> <rung>/<arm>     (from energy_sampling/)"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = 'D:/crystal_datasets/local_runs/toy_ladder'
SRC = [('q', "q's own draws", '#2a78d6'), ('st', 'stored rows (noised anchors)', '#eb6834')]


def main(dest, spec):
    P = [json.loads(line) for line in open(f'{ROOT}/{spec}/parity.jsonl') if line.strip()]
    mle = [p for p in P if p['phase'] == 'mle']
    tb = [p for p in P if p['phase'] == 'tb']
    picks = [('MLE end', mle[-1])] + ([('TB middle', tb[len(tb) // 2]), ('TB end', tb[-1])] if tb else [])
    fig, axes = plt.subplots(3, len(picks), figsize=(5.2 * len(picks), 13), squeeze=False)
    allp = [v for _, p in picks for k in ('q_logp', 'st_logp') for v in p[k]]
    lo, hi = max(min(allp), -60), max(allp) + 1
    for j, (name, p) in enumerate(picks):
        a0, a1, a2 = axes[0, j], axes[1, j], axes[2, j]
        for key, lab, col in SRC:
            x, y = p[f'{key}_logp'], p[f'{key}_logq']
            a0.scatter(x, y, s=4, alpha=0.35, color=col, label=lab, lw=0)
            a1.scatter(x, [b - a for a, b in zip(x, y)], s=4, alpha=0.35, color=col, lw=0)
            a2.hist([v for v in x if v >= lo], bins=60, range=(lo, hi), histtype='step', color=col, lw=1.6, label=lab)
        a0.plot([lo, hi], [lo, hi], color='#6b6b66', lw=1, ls='--')
        a1.axhline(0, color='#6b6b66', lw=1, ls='--')
        a0.set_xlim(lo, hi)
        a0.set_ylim(lo - 10, hi + 10)
        a1.set_xlim(lo, hi)
        a0.set_title(f'{name} (step {p["step"]})', fontsize=11)
        a0.set_xlabel('log p(x) = log R - log Z (nats)')
        a0.set_ylabel('log q(x) (nats)')
        a1.set_xlabel('log p(x) (nats)')
        a1.set_ylabel('residual log q - log p (nats)')
        a2.set_xlabel('log p(x) (nats)')
        a2.set_ylabel('rows')
        for a in (a0, a1, a2):
            a.grid(alpha=0.25, lw=0.6)
            for s in ('top', 'right'):
                a.spines[s].set_visible(False)
    axes[0, 0].legend(loc='upper left', fontsize=9, markerscale=3, frameon=False)
    fig.suptitle(f'{spec}: parity on 8 training conditions (up to 128 draws of q and all stored rows of each); '
                 f'q = p puts every row on the dashed line', fontsize=11)
    fig.tight_layout()
    fig.savefig(dest, dpi=105)
    print(dest)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
