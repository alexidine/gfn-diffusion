"""Block-1 tables (docs/design/toy_ladder_push2.md section 4: E1 starts, E2 stored-row width x knee x share, E4 level),
from each arm's summary.json; seeds shown a/b.

    python analysis/toy_ladder/b1_table.py [--md out.md]      (from energy_sampling/)

Values: 'end' = mean of the last 4 TB evals (inside the cosine decay); 'hold' = mean of the evals at the held TB LR
(>= 500 steps past the ramp, before the decay). KL(p||q) is the median over the 64 training (or 32 held-out) conditions
of a 1024-draw estimate; width t = q's within-mode width over p's (1 = right; read from exact draws, section B of the
plan); small-5 = q's mass over p's on modes holding < 5% of p (1 = right); calls = q's draws scored in TB (the toy's
energy calls; stored rows are precomputed).
Mastery bar (owner, 2026-12-01): crystal-form rows from a crystal-like start reach the oracle's KL within ~0.1 nats,
0 lost modes, small-basin masses within ~1.2x of p, on two MLE seeds, inside a stated call budget, without relying on the
LR decay (so the hold columns count)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ladder  # noqa: E402

ROOT = f'{ladder.ROOT}/b1'
COLS = [  # (header, key path into summary, format)
    ('KL tr end (nats)', ('window4', 'train_kl_med'), '{:.2f}'),
    ('KL held end (nats)', ('window4', 'held_kl_med'), '{:.2f}'),
    ('KL tr hold (nats)', ('hold', 'train_kl_med'), '{:.2f}'),
    ('lost tr end', ('window4', 'train_lost_modes'), '{:.0f}'),
    ('mass err end', ('window4', 'train_mass_err_cov'), '{:.3f}'),
    ('width t end', ('window4', 'train_width_t_med'), '{:.2f}'),
    ('width t hold', ('hold', 'train_width_t_med'), '{:.2f}'),
    ('small-5 q/p end', ('window4', 'train_small5_ratio'), '{:.2f}'),
    ('rKL trimmed end (nats)', ('window4', 'train_rkl_trim_med'), '{:.2f}'),
    ('stored pull hold (nats)', ('hold', 'pull_b'), '{:.2f}'),
    ('level - logZ hold (nats)', ('hold', 'lvl_err'), '{:.2f}'),
    ('calls to end (M)', ('end', 'calls'), '{:.2f}'),
]


def load(name):
    f = f'{ROOT}/{name}/summary.json'
    return json.load(open(f)) if os.path.exists(f) else None


def cell(s, path, fmt):
    if s is None:
        return '-'
    v = s
    for k in path:
        v = v.get(k) if isinstance(v, dict) else None
        if v is None:
            return '-'
    if path == ('end', 'calls'):
        v = v / 1e6
    return fmt.format(v) if isinstance(v, (int, float)) else str(v)


def rows(names):
    """One row per arm (seed suffix stripped), cells 'seed0/seed1'."""
    base = []
    for n in names:
        b = n.rsplit('_s', 1)[0]
        if b not in base:
            base.append(b)
    out = []
    for b in base:
        ss = [load(f'{b}_s{t}') for t in (0, 1)]
        out.append([b] + ['/'.join(cell(s, p, f) for s in ss) for _, p, f in COLS])
    return out


def mle_row(start):
    """The start's own MLE end (the first eval of any arm from it)."""
    for n in ladder.RUNGS['b1']:
        if n.startswith(start + '_'):
            f = f'{ROOT}/{n}/metrics.jsonl'
            if os.path.exists(f):
                for line in open(f):
                    r = json.loads(line)
                    if r.get('event', '').startswith('mle_end'):
                        t, h = r['train'], r['held']
                        return (f'({start} MLE end): KL tr {t["kl_med"]:.2f}, held {h["kl_med"]:.2f}, width t '
                                f'{t.get("width_t_med") or float("nan"):.2f}, lost {t["lost_modes"]}, mass err '
                                f'{t["mass_err_cov"]:.3f}, small-5 {t.get("small5_ratio") or float("nan"):.2f}')
    return f'({start}: no run yet)'


def section(title, caption, names):
    hdr = ['arm (start_rows_knee_storedrows_centre)'] + [h for h, _, _ in COLS]
    lines = [f'### {title}', '', caption, '', '| ' + ' | '.join(hdr) + ' |', '|' + '---|' * len(hdr)]
    lines += ['| ' + ' | '.join(r) + ' |' for r in rows(names)]
    return '\n'.join(lines) + '\n'


def main(md=None):
    names = list(ladder.RUNGS['b1'])
    starts = ('S_B', 'S_c', 'S_k033', 'S_k1', 'S_B_m1', 'S_c_m1')
    out = ['## Block 1 (toy push 2)', '', *[mle_row(s) for s in starts], '']
    pick = lambda pred: [n for n in names if pred(n)]
    e1 = pick(lambda n: n.rsplit('_s', 1)[0].endswith(('ex_k10_b4_fk', 'mle_k10_b4_fk', 'cw1.0_k10_b4_fk',
                                                       'cf_k10_b4_fk', 'cf_cs_mean', 'cf_cs_fk')))
    out.append(section('E1: starts x {oracle, MLE rows, centres at w = sigma, crystal-law rows; crystal-shape pair}',
                       'Each start (rows above) with the recipe settings (fwd_mean, first-side knee 2, knee 10, 4 '
                       'stored rows per condition) on four stored-row types, and the crystal-shape pair (2 + 2 per '
                       'condition, share 0.25, knee 40; centre mean vs fwd_mean + knee 2) on crystal-law rows. Two TB '
                       'seeds a/b, one MLE start each (S_B_m1, S_c_m1 are second MLE seeds).', e1))
    for st in ('S_B', 'S_c'):
        e2 = pick(lambda n, st=st: n.startswith(st + '_') and not n.startswith(st + '_m1') and '_fk_s' in n
                  and n.count('_k') >= 1 and '_b' in n)
        out.append(section(f'E2 on {st}: stored-row width x stored knee x stored rows per condition',
                           'Rows: ex = exact anchors, exk1 = exact re-kicked at sigma, mle = MLE rows, cw<w> = found-'
                           'mode centres kicked at width w x sigma (32 per mode), cf = crystal law (log-uniform radii '
                           '0.05-2.15 sigma, the crystal child-kick scale). k = stored knee, b = stored rows per condition (4 = share 0.2, 16 = 0.5). '
                           'All with fwd_mean + first-side knee 2. Oracle = ex_k10_b4.', e2))
    for st in ('S_B', 'S_c'):
        e4 = pick(lambda n, st=st: n.startswith(st + '_') and not n.startswith(st + '_m1')
                  and n.rsplit('_s', 1)[0].split('_')[-1] in ('nolift', 'z0', 'zm1', 'zm5', 'med', 'lme', 'head2', 'fk')
                  and '_k10_b4_' in n and ('_ex_' in n or '_cf_' in n))
        out.append(section(f'E4 on {st}: the level', 'Level L (u units) against which every row is scored: nolift = '
                           'log Z + the stored rows\' mean (log p - log q) (no systematic lift), z0/zm1/zm5 = log Z + 0 '
                           '/ -1 / -5, med / lme = median / log-mean-exp of the draws\' log w this step, head2 = the '
                           'learned head fitted on 2 draws per condition, fk = fwd_mean (the recipe). Rows ex (exact) and '
                           'cf (crystal law); knee 10, first-side knee 2, 4 stored rows per condition.', e4))
    text = '\n'.join(out)
    print(text)
    if md:
        open(md, 'w', encoding='utf-8').write(text)


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--md') + 1] if '--md' in sys.argv else None)
