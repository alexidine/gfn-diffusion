"""Data files for the small-tier report draft page, from ``runs_small/interim_report.sh`` outputs (no recomputation).

Reads INTERIM (``small_dec17_interim``: per molecule ``report_allgroups`` / ``report_4groups`` and ``calibration``;
``panel_allgroups/dash`` and ``panel_4groups/dash`` from ``panel_summary --dash``; ``headline_allgroups.csv`` and
``headline_4groups.csv`` from ``headline_stats``), the frozen set ``panel/small_random_set.csv`` and the run folder RUN
(for each molecule's status). Writes INTERIM/dash/:
  headline.csv, headline_4g.csv   primary endpoint per sampler (all of Day's groups; the four groups), display names
  reach.csv                       reach per sampler and molecule in both views, with the molecule's stratum ('unseen': at
                                  least one of the Clari line and OXtal did not train on it; 'seen': both did) and whether this sampler trained on it
  scorecard.csv, scorecard_4g.csv quality and coverage per sampler (medians over molecules), from panel_summary
  effort.csv                      median coverage of window modes against cumulative energy calls (all groups)
  energy.csv                      raw and relaxed energy quantiles per sampler (all groups)
  groups.csv                      all-group view: reach inside and outside the four groups
  ledger.csv                      per sampler and molecule: draws, legit, rebuilt (the rebuilt share is a caveat)
  molecules.csv                   all 38 molecules: stratum, heavy atoms, status in the draft, identity tolerance,
                                  passing pairs, window modes in each view, and the trained-on flag per generator
  samplers.csv                    every planned sampler: status in the draft and where its draws come from

usage (from energy_sampling/):
    python -m eval.day_bench.interim_dash INTERIM RUN
"""
import argparse
import csv
import os

from eval.day_bench.panel_summary import NAMES as PANEL_NAMES

SET = os.path.join(os.path.dirname(__file__), 'panel', 'small_random_set.csv')
TAG = '_15of20'
#: which column of small_random_set.csv says whether a sampler trained on the molecule
TRAINED = {'long_f30': 'trained_ours', 'packflow': 'trained_packflow', 'clari-m': 'trained_clari_line',
           'clari-h': 'trained_clari_line', 'crystaf': 'trained_clari_line', 'packora': 'trained_clari_line',
           'sala': 'trained_sala', 'mcf': 'trained_molcrystalflow', 'oxtal': 'trained_oxtal'}
#: every planned sampler: (key, kind, where its draws come from, draws per molecule)
SAMPLERS = [('long_f30', 'ours', 'local CPU, four space groups (CSD split)', 500),
            ('random', 'baseline', 'local CPU, random search in the same four groups and split', 500),
            ('random_all', 'baseline', "local CPU, random search over all of Day's groups (CSD split)", 500),
            ('packflow', 'published', 'local CPU, P1 cells of 2/4/8 molecules (142/328/30)', 500),
            ('clari-m', 'published', 'local CPU, P1 cells of 2/4/8 molecules (142/328/30)', 500),
            ('clari-h', 'published', 'local CPU, P1 cells of 2/4/8 molecules (142/328/30)', 500),
            ('crystaf', 'published', 'cluster GPU, P1 cells of 2/4/8 molecules (142/328/30)', 500),
            ('packora', 'published', 'cluster GPU, P1 cells of 2/4/8 molecules (142/328/30)', 500),
            ('sala', 'published', 'cluster GPU, four space groups (CSD split)', 500),
            ('mcf', 'published', 'cluster GPU, P1 cells of 2/4/8 molecules (142/328/30)', 500),
            ('oxtal', 'published', 'cluster GPU (structure scoring by RDF of cluster cores still to build)', 500)]
EXCLUDED = {'ethlen': 'excluded: fewer than 3 heavy atoms, crystal frame undefined (owner decision pending)',
            'kemzil': 'excluded: fewer than 3 heavy atoms, crystal frame undefined (owner decision pending)',
            'cychex': 'pending: rerun after the tied-farthest-atom fix (no usable identity tolerance either)',
            'trizin': 'pending: rerun after the tied-farthest-atom fix'}
NAMES = dict(PANEL_NAMES, long_f30='MXtalGFlow', random_all='random search, all groups', random='random search, four groups', oxtal='OXtal')
KIND = {'long_f30': 'ours', 'random': 'baseline', 'random_all': 'baseline'}   # every other sampler: published


def read(path):
    with open(path, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def write(path, rows, keys=None):
    keys = keys or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: r.get(k, '') for k in keys} for r in rows])
    print(f'wrote {path}: {len(rows)} rows')


def name(s):
    return NAMES.get(s, s)


def key_of(label):
    """sampler key from a key, a panel_summary display name or one of ours"""
    for table in (NAMES, PANEL_NAMES):
        inv = {v: k for k, v in table.items()}
        if label in inv:
            return inv[label]
    return label


def canon(rows):
    """every row's sampler as this page's display name"""
    for r in rows:
        r['sampler'] = name(key_of(r['sampler']))
    return rows


def headline(src):
    ren = {'source': 'sampler', 'molecules': 'molecules', 'mean reach (%)': 'mean', 'median reach (%)': 'median',
           'ours on the same molecules, mean reach (%)': 'ours_same', 'ours minus this, mean reach (points)': 'diff',
           '95% t-interval over molecules': 'interval', 'molecules ours higher / tied / lower': 'wtl',
           'molecule-level p (sign-flip)': 'p_sign', 'sign-flip method': 'p_method',
           'molecule-level p, Holm-adjusted': 'p_holm', 'modes only ours found': 'only_ours',
           'modes only this found': 'only_this', 'mode-level p (McNemar; these molecules and draws only)': 'p_mode'}
    rows = []
    for r in read(src):
        o = {ren[k]: v for k, v in r.items() if k in ren}
        o['sampler'] = name(key_of(o['sampler']))
        rows.append(o)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('interim')
    ap.add_argument('run')
    a = ap.parse_args()
    out = os.path.join(a.interim, 'dash')
    os.makedirs(out, exist_ok=True)
    mset = read(SET)
    info = {r['refcode']: r for r in mset}
    done = [m for m in info if os.path.exists(os.path.join(a.interim, m, 'report_allgroups', f'protocol_topline{TAG}.csv'))]

    write(os.path.join(out, 'headline.csv'), headline(os.path.join(a.interim, 'headline_allgroups.csv')))
    write(os.path.join(out, 'headline_4g.csv'), headline(os.path.join(a.interim, 'headline_4groups.csv')))
    for v, suf in (('allgroups', ''), ('4groups', '_4g')):
        d = os.path.join(a.interim, f'panel_{v}', 'dash')
        sc = canon(read(os.path.join(d, 'scorecard.csv')))
        for r in sc:  # kind and training data from this panel, not panel_summary's pilot labels
            k = key_of(r['sampler'])
            r['kind'] = KIND.get(k, 'published')
            flags = [info[m][TRAINED[k]] for m in done] if k in TRAINED else []
            r['leak'] = (f"trained on {flags.count('yes')} of {len(flags)}" + (f", unknown on {flags.count('unknown')}"
                         if 'unknown' in flags else '')) if flags else 'n/a (no training)'
        write(os.path.join(out, f'scorecard{suf}.csv'), sc)
    d = os.path.join(a.interim, 'panel_allgroups', 'dash')
    for f in ('effort.csv', 'energy.csv', 'groups.csv'):
        write(os.path.join(out, f), canon(read(os.path.join(d, f))))

    # reach per sampler and molecule, both views, with stratum and the trained-on flag
    r4 = {(r['sampler'], r['molecule']): r['reach'] for r in read(os.path.join(a.interim, 'panel_4groups', 'dash',
                                                                                  'reach.csv'))}
    reach = []
    for r in read(os.path.join(d, 'reach.csv')):
        m, k = r['molecule'], key_of(r['sampler'])
        reach.append({'sampler': name(k), 'molecule': m, 'reach': r['reach'],
                      'reach_4g': r4.get((r['sampler'], m), ''), 'stratum': info[m]['stratum'],
                      'trained': info[m][TRAINED[k]] if k in TRAINED else 'n/a'})
    write(os.path.join(out, 'reach.csv'), reach)

    # ledger and per-molecule status
    ledger, mols = [], []
    for m in info:
        md = os.path.join(a.interim, m)
        rep = os.path.join(md, 'report_allgroups')
        in_draft = os.path.exists(os.path.join(rep, f'protocol_topline{TAG}.csv'))
        if in_draft:
            for r in read(os.path.join(rep, f'protocol_ledger{TAG}.csv')):
                ledger.append({'sampler': name(key_of(r['source'])), 'molecule': m, 'draws': r['draws'], 'legit': r['legit'],
                               'rebuilt': r['rebuilt']})
        cal = os.path.join(md, 'calibration', 'compack_calibration.csv')
        c = next((r for r in read(cal) if r['level'] == '15/20'), {}) if os.path.exists(cal) else {}
        nmodes = {}
        for v in ('allgroups', '4groups'):
            p = os.path.join(md, f'report_{v}', f'protocol_modes{TAG}.csv')
            nmodes[v] = len(read(p)) if os.path.exists(p) else ''
        if in_draft:
            status = 'in draft'
        elif m in EXCLUDED:
            status = EXCLUDED[m]
        elif c and not c.get('tolerance', '').replace('.', '', 1).isdigit():
            status = f"no usable identity tolerance at 15/20 ({c.get('nan_reason') or 'fit failed'}; 10 needed)"
        else:
            status = 'pending: first pass still running'
        row = {'molecule': m, 'stratum': info[m]['stratum'], 'leak_stratum': info[m]['leak_stratum'],
               'heavy_atoms': int(float(info[m]['n_heavy'])), 'smiles': info[m]['smiles'], 'status': status,
               'tolerance': c.get('tolerance', ''), 'passing_pairs': c.get('n_pass', ''), 'pairs': c.get('pairs', ''),
               'window_modes': nmodes['allgroups'], 'window_modes_4g': nmodes['4groups']}
        for k in ('long_f30', 'packflow', 'clari-m', 'sala', 'mcf', 'oxtal'):
            row['trained_' + k.replace('-', '_')] = info[m][TRAINED[k]]
        mols.append(row)
    write(os.path.join(out, 'ledger.csv'), ledger)
    write(os.path.join(out, 'molecules.csv'), mols)

    have = {key_of(r['sampler']) for r in reach}
    rows = []
    for k, kind, where, n in SAMPLERS:
        if k in have:
            st = 'in draft'
        elif k in ('clari-m', 'clari-h'):
            st = 'running locally (CPU), after the first pass'
        elif k == 'oxtal':
            st = 'drawn on the cluster; scoring route still to build'
        else:
            st = 'running on the cluster; local relax and score to follow'
        rows.append({'sampler': name(k), 'kind': kind, 'status': st, 'draws per molecule': n, 'draws from': where,
                     'trained-on flag from': TRAINED.get(k, 'n/a (no training)')})
    write(os.path.join(out, 'samplers.csv'), rows)


if __name__ == '__main__':
    main()
