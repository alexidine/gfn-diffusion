"""Time series of ladder arms, one line per arm, one panel per readout. x = steps since the MLE -> TB switch, so every
arm's switch sits at 0: the shaded side (x < 0) is MLE, the white side TB.

    python analysis/toy_ladder/plot.py <out.png> <rung>/<arm> [<rung>/<arm> ...]     (or <rung> for all its arms)

The first arm named is the reference: every other arm's legend entry lists the settings where it differs from it.
Reads D:/crystal_datasets/local_runs/toy_ladder/<rung>/<arm>/ metrics.jsonl (evals), trace.jsonl (LR every 10 steps,
when the run wrote one) and config.json or summary.json (settings); a running arm plots to its latest eval."""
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
          ('modes lost, train (of p-mass > 5% modes)', lambda r: r['train']['lost_modes'], False),
          ('|log Z error|, importance estimate, held-out (nats)', lambda r: r['held']['logz_is_err'], True),
          ('ESS share of q draws, held-out (median)', lambda r: r['held']['ess_med'], False),
          ('learning rate', None, True),
          ('TB loss per batch (rolling median of 9 traced points, 10 steps apart)', 'tb_loss', True)]
SHORT = {'N': 'N', 'kinds': 'rows', 'M': 'M', 'sigma': 'sigma', 'noise': 'anchor noise', 'tb_lr': 'TB LR',
         'mle_lr': 'MLE LR', 'hidden': 'width', 'blocks': 'blocks', 'bins': 'bins', 'loss': 'loss'}
SKIP = {'name', 'battery'}


def _jsonl(f):
    return [json.loads(line) for line in open(f) if line.strip()] if os.path.exists(f) else []


def _log_config(f):
    """The settings run.py prints as its first JSON line (arms that predate config.json and have not finished)."""
    for line in open(f, errors='replace') if os.path.exists(f) else []:
        if line.startswith('{"seed"'):
            return json.loads(line)
    return {}


def load(spec):
    rung, _, arm = spec.partition('/')
    arms = [arm] if arm else sorted(d for d in os.listdir(f'{ROOT}/{rung}') if os.path.isdir(f'{ROOT}/{rung}/{d}'))
    out = []
    for a in arms:
        d = f'{ROOT}/{rung}/{a}'
        recs = _jsonl(f'{d}/metrics.jsonl')
        if not recs:
            continue
        cfg = (json.load(open(f'{d}/config.json')) if os.path.exists(f'{d}/config.json')
               else json.load(open(f'{d}/summary.json'))['config'] if os.path.exists(f'{d}/summary.json')
               else _log_config(f'{ROOT}/{rung}/{a}.log'))
        sw = [r['step'] for r in recs if str(r.get('event', '')).startswith('mle_end')]
        out.append(dict(name=a, recs=recs, trace=_jsonl(f'{d}/trace.jsonl'), cfg=cfg, switch=sw[0] if sw else None))
    return out


def label(run, ref):
    if run is ref:
        return f"{run['name']} (reference)"
    diff = [f"{SHORT.get(k, k)} {v}" for k, v in run['cfg'].items()
            if k not in SKIP and ref['cfg'].get(k) != v]
    return f"{run['name']}: " + (', '.join(diff) if diff else 'same settings')


def main(dest, specs):
    runs, seen = [], set()
    for r in (r for s in specs for r in load(s)):
        if r['name'] not in seen:
            seen.add(r['name'])
            runs.append(r)
    fig, axes = plt.subplots(3, 3, figsize=(18, 13))
    axes = axes.ravel()
    for (title, fn, logy), ax in zip(PANELS, axes):
        lo = 0
        for i, run in enumerate(runs):
            x0 = run['switch'] if run['switch'] is not None else 0   # still in MLE: x = step
            if fn == 'tb_loss':   # the TB phase of the trace, rolling median against single-batch noise
                tr = [(t['step'], t['loss']) for t in run['trace'] if t['phase'] == 'tb' and t['loss'] > 0]   # (a tween
                #                                         arm's early loss blends in MLE's NLL, which can be negative)
                pts = [(tr[k][0], sorted(v for _, v in tr[max(0, k - 4):k + 5])[len(tr[max(0, k - 4):k + 5]) // 2])
                       for k in range(len(tr))]
            elif fn is None:   # LR: the trace, else the evals' LR
                pts = [(t['step'], t['lr']) for t in run['trace']] or \
                      [(r['step'], r['lr']) for r in run['recs'] if r.get('lr') is not None]
            else:
                pts = [(r['step'], fn(r)) for r in run['recs'] if fn(r) is not None]
            if not pts:
                continue
            x, y = zip(*pts)
            x = [v - x0 for v in x]
            lo = min(lo, min(x))
            if logy:
                y = [max(v, 1e-7 if fn is None else 1e-5) for v in y]
            ax.plot(x, y, color=COLORS[i % 8], lw=1.6, label=label(run, runs[0]))
        ax.axvspan(lo, 0, color='#9a9a94', alpha=0.13, lw=0)
        ax.axvline(0, color='#6b6b66', lw=1.0, ls='--')
        ax.text(0.02, 0.98, 'MLE', transform=ax.transAxes, va='top', ha='left', fontsize=9, color='#55554f')
        ax.text(0.98, 0.98, 'TB', transform=ax.transAxes, va='top', ha='right', fontsize=9, color='#55554f')
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('steps since MLE -> TB switch')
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
    axes[-1].legend(h, l, loc='center', frameon=False, fontsize=9, title='arm: what differs from the reference')
    fig.suptitle(f"toy ladder: {', '.join(specs)} (one seed; KL from 1,024 exact draws per condition, "
                 f"64 train / 32 held-out conditions)", fontsize=11)
    fig.tight_layout()
    fig.savefig(dest, dpi=110)
    print(dest)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
