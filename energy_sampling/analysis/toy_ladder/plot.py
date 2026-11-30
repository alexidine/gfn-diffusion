"""Time series of ladder arms, one line per arm, one panel per readout (x = training step, MLE then TB).

    python analysis/toy_ladder/plot.py <out.png> <rung>/<arm> [<rung>/<arm> ...]     (or <rung> for all its arms)

Reads D:/crystal_datasets/local_runs/toy_ladder/<rung>/<arm>/metrics.jsonl (live: a running arm plots to its latest
eval). The open circle on each KL curve marks the MLE -> TB switch."""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import ticker  # noqa: E402

ROOT = 'D:/crystal_datasets/local_runs/toy_ladder'
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
PANELS = [('KL(p||q) median, train conditions (nats)', lambda r: r['train']['kl_med'], True),
          ('KL(p||q) median, held-out conditions (nats)', lambda r: r['held']['kl_med'], True),
          ('KL(p||q) 90th pct, held-out (nats)', lambda r: r['held']['kl_p90'], True),
          ('modes lost, train (count of p-mass > 5% modes)', lambda r: r['train']['lost_modes'], False),
          ('|log Z error|, importance estimate, held-out (nats)', lambda r: r['held']['logz_is_err'], True),
          ('ESS share of q draws, held-out (median)', lambda r: r['held']['ess_med'], False),
          ('learning rate', lambda r: r.get('lr'), True)]


def load(spec):
    rung, _, arm = spec.partition('/')
    arms = [arm] if arm else sorted(d for d in os.listdir(f'{ROOT}/{rung}') if os.path.isdir(f'{ROOT}/{rung}/{d}'))
    out = []
    for a in arms:
        f = f'{ROOT}/{rung}/{a}/metrics.jsonl'
        if os.path.exists(f):
            out.append((a, [json.loads(line) for line in open(f) if line.strip()]))
    return out


def main(dest, specs):
    runs = [r for s in specs for r in load(s)]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.5))
    axes = axes.ravel()
    for (title, fn, logy), ax in zip(PANELS, axes):
        for i, (name, recs) in enumerate(runs):
            pts = [(r['step'], fn(r)) for r in recs if fn(r) is not None]
            if not pts:
                continue
            x, y = zip(*pts)
            if logy:
                y = [max(v, 1e-5) for v in y]
            ax.plot(x, y, color=COLORS[i % 8], lw=1.6, label=name)
            sw = [r['step'] for r in recs if str(r.get('event', '')).startswith('mle_end')]
            if sw and 'KL' in title:
                ax.plot(sw[0], max(fn([r for r in recs if r['step'] == sw[0]][-1]), 1e-5), 'o', ms=8, mfc='white',
                        mec=COLORS[i % 8], mew=1.6)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('step')
        if logy:
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
            ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        else:
            ax.set_ylim(bottom=min(ax.get_ylim()[0], 0) - 0.02 * max(ax.get_ylim()[1], 1))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(6, integer='lost' in title))
        ax.grid(alpha=0.25, lw=0.6)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[-1].axis('off')
    h, l = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, l, loc='center', frameon=False, fontsize=11, title='arm (open circle on KL: MLE -> TB)')
    fig.suptitle(f"toy ladder: {', '.join(specs)} (one seed; KL from 1,024 exact draws per condition, "
                 f"64 train / 32 held-out conditions)", fontsize=11)
    fig.tight_layout()
    fig.savefig(dest, dpi=110)
    print(dest)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
