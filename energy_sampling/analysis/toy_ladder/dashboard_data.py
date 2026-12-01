"""Data files for the push-2 progress dashboard (docs/design/toy_ladder_push2.md): one row per block-1 arm and seed
from each arm's summary.json (or its run state if unfinished), and one row per start from its MLE end.

    python analysis/toy_ladder/dashboard_data.py --out <dir>      (from energy_sampling/)

Writes <dir>/arms.json and <dir>/starts.json, each {rows, meta}, meta carrying this script's own text."""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ladder  # noqa: E402

ROOT = f'{ladder.ROOT}/b1'
STARTS = ('S_c_m1', 'S_B_m1', 'S_c42', 'S_k033', 'S_k1', 'S_c', 'S_B')   # longest prefix first
LEVELS = ('nolift', 'z0', 'zm1', 'zm5', 'med', 'lme', 'head2', 'fmh')
ROW_LABEL = {'ex': 'exact draws (oracle)', 'exk1': 'exact draws kicked at sigma', 'mle': "MLE's own rows",
             'cw0.5': 'centres + kicks at 0.5 sigma', 'cw0.75': 'centres + kicks at 0.75 sigma',
             'cw1.0': 'centres + kicks at 1.0 sigma', 'cw1.25': 'centres + kicks at 1.25 sigma',
             'cw1.5': 'centres + kicks at 1.5 sigma', 'cf': 'crystal kick law (0.05-2.15 sigma)'}
CENTRE_LABEL = {'fk': 'fwd_mean', 'mean': 'mean', 'nolift': 'log Z + stored mean(log p - log q)', 'z0': 'log Z', 'zm1': 'log Z - 1',
                'zm5': 'log Z - 5', 'med': 'draw median', 'lme': 'draw log-mean-exp', 'head2': 'head on 2 draws',
                'fmh': 'fwd_mean (harness copy)'}


def num(v, nd=4):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(float(v), nd)


def parse(name):
    base, seed = name.rsplit('_s', 1)
    start = next(s for s in STARTS if base.startswith(s + '_'))
    rest = base[len(start) + 1:]
    lr = None
    if '_lr' in rest:
        rest, lr = rest.split('_lr')
    toks = rest.split('_')
    rows = toks[0]
    if toks[1] == 'cs':   # crystal-shape pair: 2 fresh + 2 stored per condition, share 0.25, knee 40
        knee, nb, centre, shape = 40, 2, toks[2], 'crystal shape (2+2, stored share 0.2)'
    else:
        knee, nb, centre, shape = int(toks[1][1:]), int(toks[2][1:]), toks[3], 'recipe shape (16 fresh + stored)'
    if lr:
        exp = 'E1'
    elif centre in LEVELS:
        exp = 'E4'
    elif toks[1] == 'cs' or start not in ('S_c', 'S_B'):
        exp = 'E1'
    elif rows in ('ex', 'cf', 'mle', 'cw1.0') and knee == 10 and nb == 4 and centre == 'fk':
        exp = 'E1'   # also E2's knee-10, 4-row cell
    else:
        exp = 'E2'
    return dict(arm=base, seed=int(seed), start=start, rows=rows, rows_label=ROW_LABEL.get(rows, rows),
                stored_knee=knee, stored_per_cond=nb, centre=CENTRE_LABEL.get(centre, centre), shape=shape,
                tb_lr=float(lr) if lr else 3e-4, experiment=exp)


def arm_row(name):
    r = parse(name)
    d = f'{ROOT}/{name}'
    f = f'{d}/summary.json'
    if os.path.exists(f):
        s = json.load(open(f))
        w, h, e = s.get('window4', {}), s.get('hold', {}), s.get('end', {})
        bf = s.get('config', {}).get('beta_fwd')
        r.update(status='finished' if s.get('stopped') == 'done' else 'stopped on time',
                 first_side_knee=num(bf, 1) if bf else 'none (stored knee on both sides)',
                 kl_end=num(w.get('train_kl_med')), kl_held_end=num(w.get('held_kl_med')),
                 kl_hold=num(h.get('train_kl_med')), lost_end=num(w.get('train_lost_modes'), 1),
                 lost_held_end=num(w.get('held_lost_modes'), 1), mass_err_end=num(w.get('train_mass_err_cov')),
                 width_end=num(w.get('train_width_t_med')), width_hold=num(h.get('train_width_t_med')),
                 rkl_trim_end=num(w.get('train_rkl_trim_med')), pull_hold=num(h.get('pull_b')),
                 level_minus_logz_hold=num(h.get('lvl_err')), no_stored_frac=num(w.get('no_stored_frac')),
                 calls_m=num((e.get('calls') or 0) / 1e6), small5_end=num(w.get('train_small5_ratio')))
    else:
        r['status'] = 'running' if os.path.isdir(d) else 'queued'
    return r


START_LABEL = {'S_B': 'too wide: exact draws kicked by 2.5 sigma (MLE seed 0)',
               'S_B_m1': 'too wide: exact draws kicked by 2.5 sigma (MLE seed 1)',
               'S_c': 'crystal-like: mode centres kicked log-uniformly 0.05-2.15 sigma (MLE seed 0)',
               'S_c_m1': 'crystal-like: mode centres kicked log-uniformly 0.05-2.15 sigma (MLE seed 1)',
               'S_c42': 'mode centres kicked log-uniformly 0.1-4.2 sigma',
               'S_k033': 'exact draws kicked by 0.33 sigma', 'S_k1': 'exact draws kicked by 1 sigma'}


def start_rows():
    out = []
    for st in ('S_B', 'S_B_m1', 'S_c', 'S_c_m1', 'S_c42', 'S_k033', 'S_k1'):
        row = {'start': st, 'built_from': START_LABEL[st]}
        for n in ladder.RUNGS['b1']:
            if not n.startswith(st + '_') or any(n.startswith(o + '_') for o in STARTS if o != st and o.startswith(st)):
                continue
            f = f'{ROOT}/{n}/metrics.jsonl'
            if os.path.exists(f):
                for line in open(f):
                    m = json.loads(line)
                    if m.get('event', '').startswith('mle_end'):
                        t, h = m['train'], m['held']
                        row.update(mle_kl=num(t['kl_med']), mle_kl_held=num(h['kl_med']),
                                   mle_width=num(t.get('width_t_med')), mle_lost=t['lost_modes'])
                        break
            if 'mle_kl' in row:
                break
        out.append(row)
    return out


def main(out):
    os.makedirs(out, exist_ok=True)
    code = open(os.path.abspath(__file__), encoding='utf-8').read()
    meta = [{'label': 'dashboard_data.py', 'value': code, 'type': 'code', 'lang': 'python'},
            {'label': 'Input', 'value': f'{ROOT}/<arm>/summary.json and metrics.jsonl'},
            {'label': 'Written', 'value': time.strftime('%Y-%m-%d %H:%M')}]
    arms = [arm_row(n) for n in ladder.RUNGS['b1']]
    json.dump({'rows': arms, 'meta': meta}, open(f'{out}/arms.json', 'w'), indent=0)
    json.dump({'rows': start_rows(), 'meta': meta}, open(f'{out}/starts.json', 'w'), indent=0)
    print(len(arms), 'arms;', sum(a['status'] == 'finished' for a in arms), 'finished')


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--out') + 1])
