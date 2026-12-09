"""Tables from dw.py mcd trajectories (product of d double wells, factorized flow): per (d, LR, start, loss arm), how
fast the WORST coordinate reaches p's in-basin temperature and basin mass.

  python readd.py out/mcd_h4_lr3e-3.json [more.json ...]
"""
import json
import statistics
import sys

# thermal: |T_eff - 1| <= 0.10 in both basins of every coordinate (T_eff = the T whose p_T has the coordinate's core
# width); mass: |m_L - p's m_L| <= 0.02 on every coordinate; solved: both at the same readout
T_TOL, M_TOL = 0.10, 0.02


def first(traj, ok):
    for e in traj:
        if ok(e):
            return e['step']
    return None


def stats(traj):
    worst_T = lambda e: max(e['aTL_max'], e['aTR_max'])
    thermal = lambda e: worst_T(e) <= T_TOL
    massok = lambda e: e['amL_max'] <= M_TOL
    end = traj[-1]
    mean_T = lambda e: max(e['aTL_mean'], e['aTR_mean'])
    return dict(t_T=first(traj, thermal), t_Tm=first(traj, lambda e: mean_T(e) <= T_TOL), t_mp=first(traj, massok),
                t_both=first(traj, lambda e: thermal(e) and massok(e)),
                kl_end=end['kl'], wT_end=worst_T(end), wm_end=end['amL_max'], wdm_end=end['adm_max'],
                skip=end.get('skipped', 0), steps=end['step'])


def fmt(v, w=6, p=None):
    if v is None:
        return '-'.rjust(w)
    if isinstance(v, str):
        return v.rjust(w)
    if isinstance(v, int) or (p is None and isinstance(v, float) and v.is_integer()):
        return str(int(v)).rjust(w)
    return (f'{v:.{p}f}' if p is not None else f'{v:.3g}').rjust(w)


def med(v, k):
    """Median over seeds, a seed that never reached the bar counting as never (above every finite time): None ('-')
    when that median is 'never'."""
    xs = sorted((x[k] for x in v), key=lambda t: (t is None, t if t is not None else 0))
    if len(xs) % 2:
        return xs[len(xs) // 2]
    a, b = xs[len(xs) // 2 - 1], xs[len(xs) // 2]
    return None if a is None or b is None else (a + b) / 2


def ratio(a, b, steps):
    """This arm's solved time / TB's: '<x' when only this arm solved (x = bound from the run length), '>x' when only
    TB did."""
    if a is None and b is None:
        return None
    if b is None:
        return f'<{a / steps:.2f}'
    if a is None:
        return f'>{steps / b:.2f}'
    return f'{a / b:.2f}'


def main():
    for fn in sys.argv[1:]:
        d = json.load(open(fn))
        tg = d['target']
        by = {}
        for r in d['runs']:
            by.setdefault((r['d'], r['lr'], r['start'], r['arm']), []).append(stats(r['traj']))
        nseed = max(len(v) for v in by.values())
        print(f"\n{fn}: product of d double wells, each barrier h={tg['h']:g} kT, tilt c={tg['c']:g}, p's left-basin "
              f"mass per coordinate m_L = {tg['mL']:.3f}; factorized RQ-spline flow; minibatch training ({d['cfg']['n_fresh']} "
              f"fresh + {d['cfg']['n_stored']} stored rows per step), Adam (0.9, 0.99) at constant LR; {nseed} seeds, "
              f"medians; readouts every {d['every']} steps, exact per coordinate.")
        print(f"Columns (steps): until the WORST coordinate is thermal, |T_eff - 1| <= {T_TOL:.2f} in both basins (t_T); "
              f"until the MEAN over coordinates of |T_eff - 1| is (t_Tm: the per-coordinate speed, free of the worst-of-d "
              f"spread); until the worst coordinate's |m_L - p's| <= {M_TOL} (t_mp; not read.py's t_m, which uses the "
              f"mass error at q's own temperature); until worst thermal and worst mass hold at one readout (t_both, "
              f"'solved'); medians over seeds with a seed that never got there counted as never; '-' = the median is never. 'vs TB' = t_both / TB's t_both in the "
              f"same (d, LR, start), below 1 = faster ('<x' / '>x': only one of the two solved, bound from the run "
              f"length). End: joint KL(p||q) = sum of per-coordinate KLs (nats); worst |T_eff - 1| (unitless); worst "
              f"|m_L - p| and worst |dm| (mass error at the coordinate's own effective temperature), both in units of "
              f"probability mass; 'skip' = steps skipped for non-finite gradients (max over seeds).")
        for key in dict.fromkeys(k[:3] for k in by):
            dim, lr, sname = key
            rows = [(k[3], v) for k, v in by.items() if k[:3] == key]
            r0 = next(r for r in d['runs'] if (r['d'], r['lr'], r['start']) == key)
            s0, steps = r0['traj'][0], r0['steps']
            tb = dict(rows).get('tb')
            tb_both = med(tb, 't_both') if tb else None
            print(f"\nd={dim}, LR {lr:g}, start {sname} ({steps} steps): at step 0 worst |T_eff - 1| "
                  f"{max(s0['aTL_max'], s0['aTR_max']):.2f}, worst |m_L - p| {s0['amL_max']:.3f}, joint KL "
                  f"{s0['kl']:.3f}")
            print(f"{'loss arm':11} {'t_T':>6} {'t_Tm':>6} {'t_mp':>6} {'t_both':>6} {'vs TB':>6} {'KL end':>8} {'|T-1| w':>8} "
                  f"{'|mL-p| w':>8} {'|dm| w':>7} {'skip':>5}")
            for arm, v in rows:
                tbo = med(v, 't_both')
                rt = ratio(tbo, tb_both, steps) if tb else None
                print(f"{arm:11} {fmt(med(v, 't_T'))} {fmt(med(v, 't_Tm'))} {fmt(med(v, 't_mp'))} {fmt(tbo)} {fmt(rt)} "
                      f"{fmt(med(v, 'kl_end'), 8, 4)} {fmt(med(v, 'wT_end'), 8, 3)} {fmt(med(v, 'wm_end'), 8, 3)} "
                      f"{fmt(med(v, 'wdm_end'), 7, 3)} {fmt(max(x['skip'] for x in v), 5)}")


if __name__ == '__main__':
    main()
