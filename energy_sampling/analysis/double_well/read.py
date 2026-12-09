"""Tables from dw.py's trajectories: per start x loss arm, how fast in-basin temperature and basin mass reach p's.

  python read.py out/exact_h4.json [more.json ...]
"""
import json
import math
import statistics
import sys

# thermal: |T_eff - 1| <= 0.10 in both basins (T_eff = the T whose p_T has q's core width); mass: |dm| <= 0.02, dm =
# m_L minus p_T's m_L at q's own effective temperature (a mass error that pure heating or cooling does not make)
T_TOL, M_TOL = 0.10, 0.02


def first(traj, ok):
    for e in traj:
        if ok(e):
            return e['step']
    return None


def stats(traj, mL_p):
    thermal = lambda e: abs(e['TeL'] - 1) <= T_TOL and abs(e['TeR'] - 1) <= T_TOL
    massok = lambda e: abs(e['dm']) <= M_TOL
    done = lambda e: thermal(e) and abs(e['mL'] - mL_p) <= M_TOL
    end = traj[-1]
    # mass drift: how far the mass error at q's own temperature grew beyond its start (0 when it only shrinks)
    away = max(0.0, max(abs(e['dm']) for e in traj) - abs(traj[0]['dm']))
    return dict(t_T=first(traj, thermal), t_m=first(traj, massok), t_both=first(traj, done),
                mL_end=end['mL'], dm_end=end['dm'], TL_end=end['TeL'], TR_end=end['TeR'], kl_end=end['kl'], away=away,
                skip=end.get('skipped', 0), steps=end['step'])


def fmt(v, w=6, p=None):
    if v is None:
        return '-'.rjust(w)
    if isinstance(v, int) or (p is None and isinstance(v, float) and v.is_integer()):
        return str(int(v)).rjust(w)
    return (f'{v:.{p}f}' if p is not None else f'{v:.3g}').rjust(w)


def main():
    for fn in sys.argv[1:]:
        d = json.load(open(fn))
        tg = d['target']
        mL_p = tg['mL']
        steps = d['cfg']['steps']
        by = {}
        for r in d['runs']:
            by.setdefault((r['start'], r['arm']), []).append(stats(r['traj'], mL_p))
        nseed = max(len(v) for v in by.values())
        print(f"\n{fn}: barrier h={tg['h']:g} kT, tilt c={tg['c']:g}, p's left-basin mass m_L = {mL_p:.3f}; {d['mode']} "
              f"gradients ({'no sampling noise' if d['mode'] == 'exact' else f'{nseed} seeds, medians'}), Adam LR "
              f"{d['cfg']['lr']:g}, {steps} steps, readouts every {d['cfg']['every']} steps.")
        print(f"Columns: steps until q's effective temperature (the T whose p_T has q's core width) is within "
              f"{T_TOL:.0%} of 1 in both basins (t_T); until the mass error at q's own temperature |dm| <= {M_TOL} (t_m); "
              f"until both basins are thermal AND m_L is within {M_TOL} of p's (t_both, 'solved'); '-' = never in "
              f"{steps} steps. End: m_L, dm, T_eff left / right, KL(p||q) (nats); 'away' = growth of |dm| beyond its "
              f"start (mass moved by the loss, not by heating or cooling); 'skip' = steps skipped for non-finite "
              f"gradients.")
        for sname in dict.fromkeys(k[0] for k in by):
            rows = [(k[1], v) for k, v in by.items() if k[0] == sname]
            s0 = next(r for r in d['runs'] if r['start'] == sname)['traj'][0]
            print(f"\nstart {sname}: m_L {s0['mL']:.3f} (dm {s0['dm']:+.3f}), T_eff {s0['TeL']:.2f} / {s0['TeR']:.2f}, "
                  f"KL {s0['kl']:.3f}")
            print(f"{'loss arm':11} {'t_T':>6} {'t_m':>6} {'t_both':>6} {'m_L end':>7} {'dm end':>7} {'T_L end':>7} "
                  f"{'T_R end':>7} {'KL end':>8} {'away':>6} {'skip':>5}")
            for arm, v in rows:
                med = lambda k: (statistics.median([x[k] for x in v if x[k] is not None])
                                 if sum(x[k] is not None for x in v) * 2 > len(v) else None)
                print(f"{arm:11} {fmt(med('t_T'))} {fmt(med('t_m'))} {fmt(med('t_both'))} {fmt(med('mL_end'), 7, 3)} "
                      f"{fmt(med('dm_end'), 7, 3)} {fmt(med('TL_end'), 7, 2)} {fmt(med('TR_end'), 7, 2)} "
                      f"{fmt(med('kl_end'), 8, 4)} {fmt(med('away'), 6, 3)} {fmt(max(x['skip'] for x in v), 5)}")


if __name__ == '__main__':
    main()
