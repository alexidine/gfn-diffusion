"""Dashboard CSVs of the Day benchmark for one reference view, from the view's analysis outputs (no recomputation).

A view is one folder, ``PANEL_DIR`` (e.g. ``panel_dec16/view_allgroups``), holding:
  dash/                      ``panel_summary --view V --dash`` output (scorecard, reach, effort, energy, groups, modes)
  landscape/                 ``landscape_map report --groups G`` output (map_<mol>, hits_<mol>, panel_landscape,
                             panel_radius) and ``distribution_fom --groups G`` output (distribution_fom.csv,
                             coverage_fom.csv)
  headline.csv               ``headline_stats --view V`` output
This writes into ``PANEL_DIR/dash/``: map, hits, landscape, radius, w1, coverage, draws (coverage against number of
draws: the median over molecules of ``report_<V>/protocol_surface`` at the deepest depth) and headline, with display
names for samplers, sets and stages. The all-groups view (default since owner 2026-12-16) is the headline; the
four-group view is the parallel development view.

usage:
    python -m eval.day_bench.dash_views PILOT PANEL_DIR --view allgroups|4groups
"""
import argparse
import csv
import os

import numpy as np

from eval.day_bench.panel_summary import NAMES, ORDER

MOLS = ('dihixl', 'dunven', 'fowbau', 'lijfug', 'mexcup', 'xdhurc')
STAGES = {'raw vs Day': "Raw draws vs Day's minima as given (no exp-6)",
          'raw vs exp-6 minima': 'Raw draws vs exp-6-relaxed minima',
          'relaxed vs exp-6 minima': 'Relaxed draws vs exp-6-relaxed minima'}


def read(path):
    with open(path, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def write(path, rows, keys=None):
    keys = keys or list(rows[0])
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: r.get(k, '') for k in keys} for r in rows])


def name(s):
    return NAMES.get(s, s)


def order(s):
    return ORDER.index(s) if s in ORDER else len(ORDER)


def set_name(s, rows):
    if s == 'six':
        return 'All six molecules (Packora-L not run on three)'
    mols = sorted({r['molecule'] for r in rows if r['sampler'] == s})
    return f"{name(s)}'s three molecules ({', '.join(mols)})" if len(mols) == 3 else f"{name(s)}'s molecules ({', '.join(mols)})"


def med(v, nd):
    v = [float(x) for x in v if x != '']
    return round(float(np.median(v)), nd) if v else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pilot')
    ap.add_argument('panel_dir')
    ap.add_argument('--view', required=True, choices=('allgroups', '4groups'))
    ap.add_argument('--tag', default='_15of20')
    a = ap.parse_args()
    L, D = os.path.join(a.panel_dir, 'landscape'), os.path.join(a.panel_dir, 'dash')
    os.makedirs(D, exist_ok=True)

    mp, hits = [], []
    for m in MOLS:
        for r in read(os.path.join(L, f'map_{m}.csv')):
            r['sampler'] = name(r['sampler'])
            mp.append(r)
        for r in read(os.path.join(L, f'hits_{m}.csv')):
            r['sampler'] = name(r['sampler'])
            hits.append(r)
    hits.sort(key=lambda r: (order(next((k for k, v in NAMES.items() if v == r['sampler']), r['sampler'])),))
    write(os.path.join(D, 'map.csv'), mp)
    write(os.path.join(D, 'hits.csv'), hits)

    land = read(os.path.join(L, 'panel_landscape.csv'))
    by_set = lambda rows: sorted(rows, key=lambda r: (r['set'] != 'six', order(r['sampler'])
                                                      if r['sampler'] in ORDER else len(ORDER)))
    land_src = [r for r in read(os.path.join(L, 'landing.csv'))]
    for r in land:
        r['set'] = set_name(r['set'], land_src)
        r['sampler'] = name(r['sampler'])
    write(os.path.join(D, 'landscape.csv'), land)
    rad = read(os.path.join(L, 'panel_radius.csv'))
    for r in rad:
        r['set'] = set_name(r['set'], land_src)
        r['sampler'] = name(r['sampler'])
    write(os.path.join(D, 'radius.csv'), rad)

    fom = read(os.path.join(L, 'distribution_fom.csv'))
    w1 = [dict(molecule=r['molecule'], sampler=name(r['sampler']), stage=STAGES[r['stage']], w1=r['w1'],
               precision=r['precision'], recall=r['recall']) for r in fom]
    write(os.path.join(D, 'w1.csv'), w1)

    cov = read(os.path.join(L, 'coverage_fom.csv'))
    rows = []
    for s in sorted({r['sampler'] for r in cov}, key=order):
        c = [r for r in cov if r['sampler'] == s]
        f = [r for r in fom if r['sampler'] == s]
        stage = lambda st: [r for r in f if r['stage'] == st]
        rows.append(dict(sampler=name(s), molecules=len(c),
                         precision=med([r['precision'] for r in stage('relaxed vs exp-6 minima')], 1),
                         recall=med([r['recall'] for r in stage('relaxed vs exp-6 minima')], 1),
                         reach=med([r['reach'] for r in c], 1), reach_inf=med([r['reach_inf'] for r in c], 1),
                         reach_inf_lo=med([r['reach_inf_lo'] for r in c], 1),
                         w1_raw=med([r['w1'] for r in stage('raw vs Day')], 2),
                         w1_relaxed=med([r['w1'] for r in stage('relaxed vs exp-6 minima')], 2),
                         raw_miss=med([r['raw_miss_median'] for r in c], 2)))
    write(os.path.join(D, 'coverage.csv'), rows)

    # coverage against number of draws: median over molecules of the deepest-depth row of each surface
    surf = {}
    for m in MOLS:
        p = os.path.join(a.pilot, m, f'report_{a.view}', f'protocol_surface{a.tag}.csv')
        with open(p, encoding='utf-8') as fh:
            lines = list(csv.reader(fh))
        i = 0
        while i < len(lines):
            head = lines[i]
            lab, ns = head[0].split(':')[0], [int(x) for x in head[1:]]
            j = i + 1
            while j < len(lines) and not lines[j][0].endswith('columns N (draws)'):
                j += 1
            deep = lines[j - 1]
            surf.setdefault(lab, {})[m] = dict(zip(ns, [float(x) for x in deep[1:]]))
            i = j
    dr = []
    for lab in sorted(surf, key=order):
        per = surf[lab]
        ns = sorted({n for v in per.values() for n in v})
        for n in ns:
            v = [100 * per[m][n] for m in per if n in per[m]]
            dr.append(dict(sampler=name(lab), draws=n, coverage=round(float(np.median(v)), 1), molecules=len(v)))
    write(os.path.join(D, 'draws.csv'), dr)

    keys = {'source': 'sampler', 'molecules': 'molecules', 'mean reach (%)': 'mean', 'median reach (%)': 'median',
            'ours on the same molecules, mean reach (%)': 'ours_same',
            'ours minus this, mean reach (points)': 'diff', '95% t-interval over molecules': 'interval',
            'molecules ours higher / tied / lower': 'wtl', 'molecule-level p (sign-flip)': 'p_sign', 'sign-flip method': 'p_method',
            'molecule-level p, Holm-adjusted': 'p_holm', 'modes only ours found': 'only_ours',
            'modes only this found': 'only_this', 'mode-level p (McNemar; these molecules and draws only)': 'p_mode'}
    hl = [{keys[k]: (name(v) if k == 'source' else v) for k, v in r.items() if k in keys}
          for r in read(os.path.join(a.panel_dir, 'headline.csv'))]
    write(os.path.join(D, 'headline.csv'), hl, list(keys.values()))
    print(f'{a.view}: wrote map, hits, landscape, radius, w1, coverage, draws, headline to {D}')


if __name__ == '__main__':
    main()
