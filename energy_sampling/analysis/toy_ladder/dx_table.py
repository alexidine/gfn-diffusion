"""Tables of the diagnosis battery (ladder.py dx1-dx6): one row per arm, its TB seeds side by side, each value the mean
over the last 4 TB evals (steadier than one eval: lost-mode counts swing by tens between evals at high LR).

    python analysis/toy_ladder/dx_table.py dx1 [dx2 ...] [--md]     (from energy_sampling/)

Columns: forward KL(p||q) and reverse KL(q||p) medians over conditions (nats), lost modes (p-mass > 5% modes where q
holds < 10% of it, of 256 train / 128 held-out), mean |q - p| mode-mass error on modes the condition's anchors covered
and did not cover, the core stored-row deficit share; train and held-out separately. Seeds are shown as a/b."""
import json
import os
import sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ladder  # noqa: E402

COLS = [('KL tr', 'train', 'kl_med', 2), ('KL held', 'held', 'kl_med', 2), ('rKL tr', 'train', 'rkl_med', 1),
        ('lost tr', 'train', 'lost_modes', 0), ('lost held', 'held', 'lost_modes', 0),
        ('mass err cov', 'train', 'mass_err_cov', 3), ('mass err unc', 'train', 'mass_err_unc', 3),
        ('deficit tr', 'train', 'st_core_deficit', 2)]


def window(arm_dir, n=4):
    f = os.path.join(arm_dir, 'metrics.jsonl')
    if not os.path.exists(f):
        return None
    R = [json.loads(line) for line in open(f) if line.strip()]
    tb = [r for r in R if r['phase'] == 'tb'][-n:]
    if not tb:
        return None
    out = {}
    for _, s, k, _ in COLS:
        v = [r[s].get(k) for r in tb if r[s].get(k) is not None]
        out[(s, k)] = sum(v) / len(v) if v else None
    out['tb_steps'] = tb[-1]['step'] - [r for r in R if str(r.get('event', '')).startswith('mle_end')][0]['step']
    mle = [r for r in R if str(r.get('event', '')).startswith('mle_end')][0]
    out['mle'] = {(s, k): mle[s].get(k) for _, s, k, _ in COLS}
    return out


def fmt(v, d):
    if v is None:
        return '-'
    return f'{v:.{d}f}' if d else f'{v:.0f}'


def main(rungs, md):
    for rung in rungs:
        groups = OrderedDict()
        for name in ladder.RUNGS[rung]:
            base, _, seed = name.rpartition('_s')
            groups.setdefault(base, []).append(name)
        head = ['arm', 'TB steps'] + [c[0] for c in COLS]
        rows = []
        seen_start = set()
        for base, names in groups.items():
            ws = [window(f'{ladder.ROOT}/{rung}/{n}') for n in names]
            if not any(ws):
                rows.append([base, 'not run'] + [''] * len(COLS))
                continue
            done = [w for w in ws if w]
            start = os.path.basename(ladder.RUNGS[rung][names[0]].get('init_from', '')).replace('.pt', '') or base
            if start not in seen_start:   # each start's MLE end, once, above its first arm
                seen_start.add(start)
                rows.append([f'({start} MLE end)', '0'] + [fmt(done[0]['mle'][(s, k)], d) for _, s, k, d in COLS])
            rows.append([base, '/'.join(str(w['tb_steps']) for w in done)] +
                        ['/'.join(fmt(w[(s, k)], d) for w in done) for _, s, k, d in COLS])
        print(f'\n## {rung}\n')
        if md:
            print('| ' + ' | '.join(head) + ' |')
            print('|' + '---|' * len(head))
            for r in rows:
                print('| ' + ' | '.join(r) + ' |')
        else:
            w = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
            for r in [head] + rows:
                print('  '.join(str(x).rjust(w[i]) for i, x in enumerate(r)))


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    main(args, '--md' in sys.argv)
