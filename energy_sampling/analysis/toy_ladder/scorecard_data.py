"""Data files for the mastery scorecard (one card per test problem, one bar per evaluation dimension and setting).

    python analysis/toy_ladder/scorecard_data.py --out <dir>      (from energy_sampling/)

Writes <dir>/problems.json (one row per problem: what it is, with descriptors measured on the toy target itself) and
<dir>/scores.json (one row per problem x setting x dimension: the raw value, averaged over the runs' TB seeds, with the
runs it came from). Scoring the values (0-4) is the page's job; this file only gathers them.

Values are means of the last 4 TB evals (`window4` in each run's summary.json). The haze share is the eval's
`train_ghost_frac` where the run has it (block 1), else the share of the last 4 TB evals' parity draws (8 training
conditions x 128 draws each) with log q - log p > 20 nats (dx batteries)."""
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ladder  # noqa: E402
from target import MixtureTarget, _wrap  # noqa: E402

R = ladder.ROOT

# --------------------------------------------------------------------------- settings and their runs per problem
SETTINGS = {
    'exact': 'Exact target draws (the ceiling): MLE on exact draws widened by kicks; TB stores exact draws; fresh draws clipped',
    'minima': 'From basin minima only, best found: MLE on small-kick children; TB stores minima kicked by one basin width; fresh draws clipped',
    'live': "Your live runs' settings: MLE and TB on small-kick children; 2 fresh + 2 stored per condition; level = mean of all rows; no clipping",
}
PROBLEMS = [
    dict(id='P1', short='Base', name='Sharp round basins, equal weights', base=True,
         runs={'exact': ['b1/S_B_ex_k10_b4_fk_s0', 'b1/S_B_ex_k10_b4_fk_s1'],
               'minima': ['b1/S_c_cw1.0_k10_b4_fk_s0', 'b1/S_c_cw1.0_k10_b4_fk_s1'],
               'live': ['b1/S_c_cf_cs_mean_s0', 'b1/S_c_cf_cs_mean_s1']}),
    dict(id='P2', short='Relaid', name='Same kind, another random layout',
         runs={'exact': ['dx8/S_B_t1_fwdknee2_exact_s0']}),
    dict(id='P3', short='Broad', name='Broader basins (2.5x wider)',
         runs={'exact': ['dx8/S_s05_fwdknee2_exact_s0']}),
    dict(id='P4', short='Unequal', name='Unequal basin weights',
         runs={'exact': ['dx8/S_w_fwdknee2_exact_s0']}),
    dict(id='P5', short='Half-anchored', name='Half the basins have no examples',
         runs={'exact': ['dx7/S_sub_exact_tail20_s0']},
         note={'exact': 'bound on fresh draws = drop draws more than 20 nats below the median (no clip run on exact draws)'}),
]
# not run: descriptors as planned (docs/design/toy_ladder_mastery_map.md section 3); none measured
PLANNED = [
    dict(id='N1', short='Dim-8/12', name='More dimensions', N='8 or 12', M='4', weights='equal', shape='round', cond='1 variable, smooth',
         conds='64 / 32', examples='every basin', differs=['N']),
    dict(id='N2', short='Stretched', name='Stretched basins', N='4', M='4', weights='equal', shape='stretched, stiff/soft width ratio 10',
         cond='1 variable, smooth', conds='64 / 32', examples='every basin', differs=['shape']),
    dict(id='N3', short='Many-small', name='Many basins, most of them small', N='4', M='16', weights='most basins under 1% of the mass',
         shape='round', cond='1 variable, smooth', conds='64 / 32', examples='every basin', differs=['M', 'weights']),
    dict(id='N4', short='Rough-cond', name='Rough, sparse conditions', N='4', M='4', weights='equal', shape='round',
         cond='4 variables, rough', conds='16-256 / 32', examples='1-4 basins found per condition; some none',
         differs=['cond', 'conds', 'examples']),
    dict(id='X', short='Crystal', name='Real crystal problem (top rung)', N='~12 per molecule (orientation, position, cell)',
         M='many', weights='a few dominant, many small', shape='stretched', cond='molecule x space group, rough',
         conds='sparse', examples='minima with small-kick children; some conditions none',
         differs=['N', 'M', 'weights', 'shape', 'cond', 'conds', 'examples']),
]


def load(run):
    s = json.load(open(f'{R}/{run}/summary.json'))
    return s, s['window4'], s['config']


def haze(run, w):
    if w.get('train_ghost_frac') is not None:
        return w['train_ghost_frac']
    evs = [json.loads(x) for x in open(f'{R}/{run}/parity.jsonl')]
    evs = [e for e in evs if e['phase'] == 'tb'][-4:]
    n = k = 0
    for e in evs:
        for lq, lp in zip(e['q_logq'], e['q_logp']):
            if lq is None or lp is None or not (math.isfinite(lq) and math.isfinite(lp)):
                continue
            n += 1
            k += (lq - lp) > 20
    return k / n


MLE_DIMS = {  # the same readouts at the MLE hand-over (summary['mle_end']); None where that run did not record one
    'kl': lambda e: e['train'].get('kl_med'),
    'lost': lambda e: e['train'].get('lost_modes'),
    'temp': lambda e: None if e['train'].get('width_t_med') is None else e['train']['width_t_med'] ** 2,
    'weights': lambda e: e['train'].get('mass_err_cov'),
    'heldout': lambda e: e['held']['kl_med'] - e['train']['kl_med'],
    'haze': lambda e: e['train'].get('ghost_frac'),
}

DIMS = [  # key, how it is read from a run
    ('kl', lambda run, w: w['train_kl_med']),
    ('lost', lambda run, w: w['train_lost_modes']),
    ('temp', lambda run, w: None if w.get('train_width_t_med') is None else w['train_width_t_med'] ** 2),
    ('weights', lambda run, w: w['train_mass_err_cov']),
    ('heldout', lambda run, w: w['held_kl_med'] - w['train_kl_med']),
    ('haze', haze),
]


# --------------------------------------------------------------------------- target descriptors (measured)
@torch.no_grad()
def describe(c):
    t = MixtureTarget(N=c['N'], kinds=c['kinds'], d_c=c['d_c'], M=c['M'], sigma=c['sigma'], smooth=c['smooth'],
                      mode_amp=c['mode_amp'], weight_spread=c['weight_spread'], level_amp=c['level_amp'],
                      n_feat=c['n_feat'], seed=c['target_seed'], aniso=c.get('aniso', 1.0))
    C = t.sample_conditions(c['n_cond'], seed=1000 + c['target_seed'])
    g = torch.Generator().manual_seed(0)
    mass = t.mode_mass(C)                                                     # [n, M]
    mu = t.mu(C)                                                              # [n, M, N]
    fill, barrier = [], []
    ts = torch.linspace(0, 1, 401, dtype=torch.float64)
    for i in range(C.shape[0]):
        ci = C[i:i + 1]
        x, _ = t.sample(ci.expand(4096, -1), gen=g)
        H = -(t.log_r(x, ci.expand(4096, -1)) - t.log_z(ci)).mean()
        fill.append(float(H) - c['N'] * math.log(2.0))                      # log(share of the space the basins fill)
        best = math.inf
        for a in range(c['M']):
            for b in range(a + 1, c['M']):
                d = mu[i, b] - mu[i, a]
                d = torch.where(t.circ, _wrap(d), d)
                path = t.fold(mu[i, a][None] + ts[:, None] * d[None])
                lr = t.log_r(path, ci.expand(len(ts), -1))
                best = min(best, float(torch.minimum(lr[0], lr[-1]) - lr.min()))
        barrier.append(best)
    fill, barrier = torch.tensor(fill), torch.tensor(barrier)
    small = mass.min(-1).values
    # how far basin centres move with the condition, in basin widths: path length over the whole condition range
    # (c from -1 to 1, d_c 1) and the shift between neighbouring training conditions (sorted)
    if c['d_c'] == 0:   # unconditional: one target, nothing moves
        return dict(fill_1_in=float(torch.exp(-fill.median())), barrier_med_kT=float(barrier.median()),
                    barrier_p10_kT=float(barrier.quantile(0.1)), smallest_share_med=float(small.median()),
                    smallest_share_min=float(small.min()), travel_med_sigma=None, neighbour_shift_med_sigma=None)
    grid = torch.linspace(-1, 1, 801, dtype=torch.float64)[:, None]

    def step(m):   # [k, M, N] consecutive centre differences, wrapped on circular rows -> [k-1, M] lengths in sigma
        dm = m[1:] - m[:-1]
        return torch.where(t.circ, _wrap(dm), dm).norm(dim=-1) / c['sigma']
    travel = step(t.mu(grid)).sum(0)                                          # [M]
    Cs = C[C[:, 0].argsort()]
    neigh = step(t.mu(Cs))                                                    # [n-1, M]
    return dict(fill_1_in=float(torch.exp(-fill.median())), barrier_med_kT=float(barrier.median()),
                barrier_p10_kT=float(barrier.quantile(0.1)), smallest_share_med=float(small.median()),
                smallest_share_min=float(small.min()), travel_med_sigma=float(travel.median()),
                neighbour_shift_med_sigma=float(neigh.median()))


def examples(c):
    """Exact-draw examples per basin in the training conditions, from the saved MLE start's anchor counts."""
    st = torch.load(c['init_from'], map_location='cpu', weights_only=False)
    n = st['ancnt'].flatten()
    txt = (f"{c['m_s']} exact draws per condition, picked by basin mass" if c['anchor_mode'] == 'p' else
           f"{c['m_s']} exact draws per condition, split evenly over {c['anchor_modes']} of its {c['M']} basins")
    txt += f"; per basin {int(n.min())}-{int(n.max())} (median {int(n.median())})"
    z, few = int((n == 0).sum()), int(((n > 0) & (n < 3)).sum())
    txt += f"; {z} of {n.numel()} basins have none" if z else '; every basin has some'
    if few:
        txt += f", {few} have 1-2"
    return txt, z


def main(out):
    os.makedirs(out, exist_ok=True)
    probs, scores = [], []
    for p in PROBLEMS:
        first = next(iter(p['runs'].values()))[0]
        c = load(first)[2]
        d = describe(c)
        probs.append(dict(
            id=p['id'], name=p['name'], run=True, base=p.get('base', False), N=str(c['N']), M=str(c['M']),
            weights='equal' if c['weight_spread'] == 0 else
            f"unequal: smallest basin {100 * d['smallest_share_med']:.0f}% (median), {100 * d['smallest_share_min']:.1f}% (least)",
            shape='round', sigma=c['sigma'],
            sharp=f"basins fill 1/{d['fill_1_in']:,.0f} of the space",
            barrier=f"{d['barrier_med_kT']:,.0f} kT (lowest pair, median; 10% of conditions under {d['barrier_p10_kT']:,.0f})",
            conds=f"{c['n_cond']} / {c['n_held']}",
            examples=examples(c)[0], unexampled=examples(c)[1], short=p['short'],
            cond='none (unconditional)' if c['d_c'] == 0 else
            f"{c['d_c']} variable, smooth: basin centres travel ~{d['travel_med_sigma']:,.0f} basin widths over its range; "
            f"neighbouring training conditions ~{d['neighbour_shift_med_sigma']:.1f} apart",
            target_seed=c['target_seed'], **{k: v for k, v in d.items()}))
        for st, runs in p['runs'].items():
            for key, f in DIMS:
                vals = []
                for run in runs:
                    v = f(run, load(run)[1])
                    if v is not None:
                        vals.append(float(v))
                mvals = []
                for run in runs:
                    e = load(run)[0].get('mle_end') or {}
                    try:
                        v = MLE_DIMS[key](e) if e else None
                    except (KeyError, TypeError):
                        v = None
                    if v is not None:
                        mvals.append(float(v))
                scores.append(dict(problem=p['id'], setting=st, dim=key,
                                   mle_value=round(sum(mvals) / len(mvals), 5) if mvals else None,
                                   value=round(sum(vals) / len(vals), 5) if vals else None,
                                   seeds=len(vals), runs=', '.join(r.split('/')[-1] for r in runs),
                                   note=p.get('note', {}).get(st, '')))
    for q in PLANNED:
        probs.append(dict(q, run=False, unexampled=None, base=False, sharp='not set' if q['id'] != 'X' else 'not measured',
                          barrier='not set' if q['id'] != 'X' else 'not measured'))
    # P1 descriptors that differ from P1, for highlighting
    base = probs[0]
    for q in probs[1:]:
        if q['run']:
            q['differs'] = [k for k in ('N', 'M', 'weights', 'shape', 'conds') if q[k] != base[k]]
            if q['sigma'] != base['sigma']:
                q['differs'] += ['sharp']
            if q['unexampled'] != base['unexampled'] or 'evenly' in q['examples']:
                q['differs'] += ['examples']
            if q['target_seed'] != base['target_seed']:
                q['differs'].append('layout')
    base['differs'] = []
    code = open(os.path.abspath(__file__), encoding='utf-8').read()
    meta = [{'label': 'scorecard_data.py', 'value': code, 'type': 'code', 'lang': 'python'},
            {'label': 'Input', 'value': f'{R}/<battery>/<run>/summary.json, parity.jsonl, and the toy target'},
            {'label': 'Settings', 'value': json.dumps(SETTINGS)},
            {'label': 'Written', 'value': time.strftime('%Y-%m-%d %H:%M')}]
    json.dump({'rows': probs, 'meta': meta}, open(f'{out}/problems.json', 'w'), indent=0)
    json.dump({'rows': scores, 'meta': meta}, open(f'{out}/scores.json', 'w'), indent=0)
    for q in probs:
        print(q['id'], q['short'], '|', q.get('cond'), '|', q.get('examples'), '|', q.get('sharp'), '|', q.get('barrier'), '|', q.get('weights'), '|', q.get('differs'))
    for s in scores:
        print(s['problem'], s['setting'], s['dim'], s['value'], 'mle', s['mle_value'], s['seeds'])


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--out') + 1])
