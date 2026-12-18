"""Panel average of the coverage surface C(E, N): coverage of window modes after N draws, each optimised for E steps,
averaged over the molecules in the small-tier draft (no recomputation of distances or relaxations).

Inputs (INTERIM = ``small_dec17_interim``):
  INTERIM/dash/molecules.csv                         the molecules with status 'in draft'
  INTERIM/<mol>/report_<view>/protocol_surface<tag>.csv  per sampler: rows E (0 = raw, then the depth ladder),
                                                     columns N; each cell the median over 200 random orders of the
                                                     draws of the share of window modes found (``protocol_report``)
  INTERIM/<mol>/report_<view>/protocol_modes<tag>.csv    per window mode: its energy (kJ/mol above Day's lowest;
                                                     Delta-ML corrected, FIT+DMA where none) and, per sampler, the
                                                     number of draws finding it at the deepest depth and raw
  INTERIM/<mol>/report_<view>/protocol_ledger<tag>.csv   draws per sampler
  INTERIM/dash/reach.csv, INTERIM/dash/scorecard*.csv     only for the consistency checks printed at the end

Views: ``allgroups`` (every window mode) and ``4groups`` (a window built from Day's minima in groups 2, 14, 19, 61).

Measures (all in percent, one value per molecule, then mean and median over molecules):
  'window modes (median over orders)'   C(E, N) as written by protocol_report, every E on the depth ladder.
  'window modes (expected)'             exact rarefaction from per-mode hit counts: the mean over random orders of
                                        the share of window modes found, sum_m [1 - C(n - h_m, N) / C(n, N)] / M,
                                        with n draws and h_m draws finding mode m. Only E = 0 and E = deepest, the two
                                        depths whose hit counts protocol_modes writes. Equals the median column at N = n.
  'Boltzmann share of window (expected)' the same rarefaction with mode weights exp(-e_m / kT) at 300 K, normalised over
                                        the window modes; e_m is the mode's listed (lowest-member) energy. This differs
                                        from protocol_report's 'Boltzmann mass' (weights summed over a mode's members,
                                        normalised over all modes, window or not), so the two are not interchangeable.

Output: INTERIM/dash/surface.csv with columns sampler, view, measure, E (optimisation steps per draw), N (draws),
mean, median (percent over molecules), molecules.

usage (from energy_sampling/):
    python -m eval.day_bench.surface_panel INTERIM [--tag _15of20]
"""
import argparse
import csv
import math
import os
from collections import defaultdict

import numpy as np

from eval.day_bench.interim_dash import name

KT = 0.0083144626 * 300  # kJ/mol, as in protocol_report
VIEWS = ('allgroups', '4groups')
M_MED = 'window modes (median over orders)'
M_EXP = 'window modes (expected)'
M_BZ = 'Boltzmann share of window (expected)'


def read(path):
    with open(path, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def read_surface(path):
    """{sampler key: (Ns, Es, array [E, N])} from a protocol_surface csv (blocks headed 'key: rows E ...')."""
    out, key, ns, es, rows = {}, None, None, [], []
    with open(path, encoding='utf-8') as fh:
        for rec in csv.reader(fh):
            if 'rows E' in rec[0]:
                if key is not None:
                    out[key] = (ns, es, np.array(rows))
                key, ns, es, rows = rec[0].split(':')[0], [int(x) for x in rec[1:]], [], []
            else:
                es.append(int(rec[0]))
                rows.append([float(x) for x in rec[1:]])
    if key is not None:
        out[key] = (ns, es, np.array(rows))
    return out


def unfound_prob(n, h, N):
    """P(none of the h hitting draws is among N drawn without replacement from n) = C(n-h, N) / C(n, N)."""
    if h <= 0:
        return 1.0
    if n - h < N:
        return 0.0
    return math.exp(math.lgamma(n - h + 1) - math.lgamma(n - h - N + 1) - math.lgamma(n + 1) + math.lgamma(n - N + 1))


def expected_cov(hits, w, n, N):
    return float(sum(wi * (1.0 - unfound_prob(n, h, N)) for h, wi in zip(hits, w)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('interim')
    ap.add_argument('--tag', default='_15of20')
    a = ap.parse_args()
    mols = [r['molecule'] for r in read(os.path.join(a.interim, 'dash', 'molecules.csv')) if r['status'] == 'in draft']
    vals = defaultdict(dict)  # (sampler key, view, measure, E, N) -> {mol: percent}
    for m in mols:
        for v in VIEWS:
            d = os.path.join(a.interim, m, f'report_{v}')
            surf = read_surface(os.path.join(d, f'protocol_surface{a.tag}.csv'))
            for k, (ns, es, S) in surf.items():
                for i, e in enumerate(es):
                    for j, nn in enumerate(ns):
                        vals[(k, v, M_MED, e, nn)][m] = 100 * S[i, j]
            draws = {r['source']: int(r['draws']) for r in read(os.path.join(d, f'protocol_ledger{a.tag}.csv'))}
            modes = read(os.path.join(d, f'protocol_modes{a.tag}.csv'))
            ecol = [c for c in modes[0] if c.startswith('energy')][0]
            e = np.array([float(r[ecol]) for r in modes])
            wb = np.exp(-(e - e.min()) / KT)
            wb /= wb.sum()
            wu = np.full(len(modes), 1.0 / len(modes))
            for k, (ns, es, _) in surf.items():
                deep = max(es)
                for E, col in ((0, f'{k}: raw draws finding it'), (deep, f'{k}: draws finding it at {deep} steps')):
                    hits = [int(r[col]) for r in modes]
                    for nn in ns:
                        vals[(k, v, M_EXP, E, nn)][m] = 100 * expected_cov(hits, wu, draws[k], nn)
                        vals[(k, v, M_BZ, E, nn)][m] = 100 * expected_cov(hits, wb, draws[k], nn)
    out_rows = []
    for (k, v, meas, E, nn), per in sorted(vals.items(), key=lambda t: (t[0][0], t[0][1], t[0][2], t[0][3], t[0][4])):
        x = np.array(list(per.values()))
        out_rows.append({'sampler': name(k), 'view': v, 'measure': meas, 'E': E, 'N': nn,
                         'mean': f'{x.mean():.2f}', 'median': f'{np.median(x):.2f}', 'molecules': len(x)})
    path = os.path.join(a.interim, 'dash', 'surface.csv')
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        wr.writeheader()
        wr.writerows(out_rows)
    print(f'wrote {path}: {len(out_rows)} rows over {len(mols)} molecules')

    # checks: C(500, 500) mean against dash/reach.csv; C(0, 500) against the scorecards' raw coverage;
    # expected == median at N = n; largest |expected - median| over N at the deepest depth
    reach = read(os.path.join(a.interim, 'dash', 'reach.csv'))
    get = {(r['sampler'], r['view'], r['measure'], int(r['E']), int(r['N'])): float(r['mean']) for r in out_rows}
    print('check: sampler | view | mean C(500,500) | mean reach in dash/reach.csv | mean C(0,500)')
    for s in sorted({r['sampler'] for r in reach}):
        for v, col in (('allgroups', 'reach'), ('4groups', 'reach_4g')):
            ref = np.mean([float(r[col]) for r in reach if r['sampler'] == s])
            print(f'  {s} | {v} | {get[(s, v, M_MED, 500, 500)]:.2f} | {ref:.2f} | {get[(s, v, M_MED, 0, 500)]:.2f}')
    gap = max(abs(per_e - per_m) for key, per_m in [(kk, vv) for kk, vv in get.items() if kk[2] == M_MED and kk[3] == 500]
              for per_e in [get[(key[0], key[1], M_EXP, 500, key[4])]])
    end = max(abs(get[(s, v, M_EXP, 500, 500)] - get[(s, v, M_MED, 500, 500)]) for (s, v, mm, E, nn) in get
              if mm == M_MED and E == 500 and nn == 500)
    print(f'check: expected minus median, panel means at E = 500: largest over N {gap:.2f} points; at N = 500 {end:.4f}')


if __name__ == '__main__':
    main()
