"""Results table for the unconditional (d_c 0) stages: one row per finished arm, seed-averaged by arm family.

    python analysis/toy_ladder/u_table.py <battery> [<battery> ...] [--floor <KL nats>] [--sort kl_end]

Columns: end = mean of the last 4 TB evals (inside the LR decay); hold = mean of the evals at the held TB LR, 500+ steps
past the ramp (before the decay). KL = KL(p||q) in nats (one condition, 16384 draws per eval); gap = KL end minus the
MLE floor (--floor: the fresh-draw MLE KL of the same flow on the same target); lost = basins over 5% of p's mass with
q under 10% of it; T = (q width / p width)^2 within basins; massE = mean |q - p| basin mass; small = q/p mass on basins
under 5% of p (1 = right; '-' where no such basin); haze = share of q's draws with log q - log p > 20; lvl = level
minus log Z in the hold (nats); calls = q draws scored (millions); min = wall minutes."""
import json
import math
import os
import sys
from collections import defaultdict

R = 'D:/crystal_datasets/local_runs/toy_ladder'


def rows(bat):
    out = []
    d = f'{R}/{bat}'
    if not os.path.isdir(d):
        return out
    for n in sorted(os.listdir(d)):
        f = f'{d}/{n}/summary.json'
        if not os.path.exists(f):
            continue
        s = json.load(open(f))
        if s.get('stopped') != 'done':
            continue
        w, h = s.get('window4', {}), s.get('hold', {})
        fam = n.rsplit('_s', 1)[0]
        out.append(dict(fam=f'{bat}:{fam}', kl=w.get('train_kl_med'), klh=h.get('train_kl_med'),
                        lost=w.get('train_lost_modes'), T=(w.get('train_width_t_med') or float('nan')) ** 2,
                        massE=w.get('train_mass_err_cov'), small=w.get('train_small5_ratio'),
                        haze=w.get('train_ghost_frac'), lvl=h.get('lvl_err', w.get('lvl_err')),
                        calls=(s.get('end', {}).get('calls') or 0) / 1e6, mins=s.get('wall_s', 0) / 60))
    return out


def main(argv):
    floor = float(argv[argv.index('--floor') + 1]) if '--floor' in argv else None
    key = argv[argv.index('--sort') + 1] if '--sort' in argv else 'kl'
    bats = [a for i, a in enumerate(argv) if not a.startswith('--') and (i == 0 or argv[i - 1] not in ('--floor', '--sort'))]
    fams = defaultdict(list)
    for b in bats:
        for r in rows(b):
            fams[r['fam']].append(r)
    cols = ['kl', 'klh', 'lost', 'T', 'massE', 'small', 'haze', 'lvl', 'calls', 'mins']

    def mean(rs, k):
        v = [r[k] for r in rs if r[k] is not None and not (isinstance(r[k], float) and math.isnan(r[k]))]
        return sum(v) / len(v) if v else None

    table = [(f, len(rs), {k: mean(rs, k) for k in cols}, [r['kl'] for r in rs]) for f, rs in fams.items()]
    table.sort(key=lambda t: (t[2][key] is None, t[2][key] if t[2][key] is not None else 0))
    print(f"{'arm family':42s} n  {'KL end':>7s} {'(seeds)':>15s} {'gap':>6s} {'KL hold':>7s} {'lost':>5s} {'T':>5s} "
          f"{'massE':>6s} {'small':>5s} {'haze%':>6s} {'lvl':>6s} {'Mcalls':>6s} {'min':>5s}")
    f2 = lambda v, fmt: (fmt.format(v) if v is not None else '-')
    for f, n, m, kls in table:
        gap = m['kl'] - floor if (floor is not None and m['kl'] is not None) else None
        print(f"{f:42s} {n}  {f2(m['kl'], '{:7.3f}')} {('/'.join(f'{k:.2f}' for k in kls if k is not None)):>15s} "
              f"{f2(gap, '{:+6.3f}')} {f2(m['klh'], '{:7.3f}')} {f2(m['lost'], '{:5.1f}')} {f2(m['T'], '{:5.2f}')} "
              f"{f2(m['massE'], '{:6.3f}')} {f2(m['small'], '{:5.2f}')} {f2(None if m['haze'] is None else 100 * m['haze'], '{:6.2f}')} "
              f"{f2(m['lvl'], '{:6.1f}')} {f2(m['calls'], '{:6.2f}')} {f2(m['mins'], '{:5.1f}')}")


if __name__ == '__main__':
    main(sys.argv[1:])
