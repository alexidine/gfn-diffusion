"""Panel summary of the Day benchmark: every sampler over every panel molecule, from each molecule's
``protocol_report`` outputs (``report_allgroups``: all of Day's groups, with reach inside and outside the four;
``report_4groups``: the reference restricted to the four groups our models express) and ``protocol_refine`` records.
``--view`` picks the view behind the scorecard, reach and effort outputs: ``allgroups`` (the default: the benchmark's
headline, owner 2026-12-16) or ``4groups`` (the parallel development view of our models' reachable set).

Writes OUT_DIR/
  panel_scorecard.csv and .md  one row per sampler: molecules scored, then medians over molecules of the --view
                               topline (reach and raw coverage of window modes, severe-overlap share, energy of
                               raw and relaxed draws above the lowest reference minimum, effective modes among hits,
                               Boltzmann mass reached, calls to half the window modes), and the leak flag;
  panel_reach.csv              reach at the deepest depth per sampler and molecule (--view);
  fig_reach.png                that matrix as a heat map, numbers in the cells;
  fig_effort.png               median over molecules of window-mode coverage against cumulative energy calls;
  fig_energy.png               raw and relaxed energies above the lowest reference minimum, every draw of every molecule;
  fig_groups.png               all-group view: reach inside and outside the four groups, and the share of window hits
                               outside them.

usage:
    python -m eval.day_bench.panel_summary PILOT_DIR OUT_DIR [--mols a,b,...] [--tag _15of20] [--energy exp6_tuned]
"""
import argparse
import csv
import glob
import os

import numpy as np

#: the view behind the scorecard, reach and effort outputs; set from --view in main
VIEW = 'allgroups'
VIEW_LABEL = {'allgroups': "all of Day's groups", '4groups': 'four-group view'}

from eval.day_bench.protocol_report import INK, GRID, colours

#: the order samplers are listed in: ours first, then the published generators, then the random baselines
ORDER = ('long_f30', 'long_ctl', 'long_T5_wall', 'pv_r25_decay', 'packora', 'crystaf', 'clari-h', 'clari-m', 'mcf',
         'sala', 'packflow', 'random', 'pyxtal')
NAMES = {'long_f30': 'ours: long_f30', 'long_ctl': 'ours: long_ctl', 'long_T5_wall': 'ours: long_T5_wall',
         'pv_r25_decay': 'ours (eLJ): pv_r25_decay', 'packora': 'Packora-L', 'crystaf': 'CrystAF-UMA',
         'clari-h': 'Clari-H', 'clari-m': 'Clari-M', 'mcf': 'MolCrystalFlow', 'sala': 'SALA', 'packflow': 'PackFlow',
         'random': 'random search', 'pyxtal': 'PyXtal random'}
#: training data against Day's experimental crystals, from the published split files (scope doc D7; generator survey
#: 2026-12-15): 'yes' = the Clari split keeps every CSD crystal up to May 2025, so Day's crystals were trained on
#: (bar the held-out families); 'no' = none of Day's molecules in our pool; 'unknown' = no split list released
LEAK = {'long_f30': 'no', 'long_ctl': 'no', 'long_T5_wall': 'no', 'pv_r25_decay': 'no', 'packora': 'yes (Clari split)',
        'crystaf': 'yes (Clari split, inferred)', 'clari-h': 'yes (Clari split)', 'clari-m': 'yes (Clari split)',
        'mcf': 'unknown', 'sala': 'unknown (no split list)', 'packflow': 'yes on 4 of 6 (fowbau, xdhurc held out; data/refcodes)',
        'random': 'n/a', 'pyxtal': 'n/a'}


def read_csv(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def order_key(lab):
    return (ORDER.index(lab) if lab in ORDER else len(ORDER), lab)


def load(pilot, mols, tag, energy):
    """{view: {mol: {sampler: topline row}}}, {mol: {sampler: effort rows}}, {mol: {sampler: (raw dE, deep dE)}}."""
    top = {'4groups': {}, 'allgroups': {}}
    effort, energies = {}, {}
    for m in mols:
        for view in top:
            p = os.path.join(pilot, m, f'report_{view}', f'protocol_topline{tag}.csv')
            if os.path.exists(p):
                top[view][m] = {r['source']: r for r in read_csv(p)}
        p = os.path.join(pilot, m, f'report_{VIEW}', f'protocol_effort{tag}.csv')
        if os.path.exists(p):
            effort[m] = {(r['source'], r['share']): r for r in read_csv(p)}
            led = os.path.join(pilot, m, f'report_{VIEW}', f'protocol_ledger{tag}.csv')
            if os.path.exists(led):  # the calls each source spent at its deepest depth: where its effort curve ends
                for r in read_csv(led):
                    k = max((c for c in r if c.startswith('calls to depth ')), key=lambda c: int(c.split()[-1]))
                    for share in ('window modes', 'Boltzmann mass'):
                        if (r['source'], share) in effort[m]:
                            effort[m][(r['source'], share)][BUDGET] = num(r[k])
        ref = read_csv(os.path.join(pilot, m, 'ref_all', f'refine_{energy}.csv'))
        deep_ref = max(int(k[2:]) for k in ref[0] if k.startswith('e_') and k[2:].isdigit())
        e_ref = min(num(r[f'e_{deep_ref}']) for r in ref if r['rebuilt'] == 'True')
        energies[m] = {}
        for d in glob.glob(os.path.join(pilot, m, '*_refined')):
            lab = os.path.basename(d)[:-len('_refined')]
            f = os.path.join(d, f'refine_{energy}.csv')
            if not os.path.exists(f):
                continue
            rows = [r for r in read_csv(f) if r['rebuilt'] == 'True']
            if not rows:
                continue
            deep = max(int(k[2:]) for k in rows[0] if k.startswith('e_') and k[2:].isdigit())
            energies[m][lab] = (np.array([num(r['e_0']) for r in rows]) - e_ref,
                                np.array([num(r[f'e_{deep}']) for r in rows]) - e_ref)
    return top, effort, energies


def scorecard(top4, samplers, mols):
    def col(lab, key):
        v = [num(top4[m][lab][key]) for m in mols if lab in top4.get(m, {}) and key in top4[m][lab]]
        v = [x for x in v if not np.isnan(x)]
        return (float(np.median(v)) if v else np.nan), len(v)
    keys = None
    for m in mols:
        for r in top4.get(m, {}).values():
            keys = list(r)
            break
        if keys:
            break
    deep_key = next(k for k in keys if k.startswith('reach at') and k.endswith('(% of window modes)'))
    deep = deep_key.split('reach at ')[1].split(' steps')[0]
    spec = [  # (column, topline key)
        (f'reach at {deep} steps (% of window modes)', deep_key),
        ('raw coverage (% of window modes)', 'raw coverage (% of window modes)'),
        (f'Boltzmann mass at {deep} steps (%)', f'mass at {deep} steps (% Boltzmann)'),
        ('severe overlap, raw (% of rebuilt)', 'clash raw (% of rebuilt)'),
        ('raw within 10 kJ/mol of lowest reference (%)', 'raw within 10 of lowest reference minimum (%)'),
        ('median raw energy above lowest reference (kJ/mol)', 'median raw energy (above lowest reference minimum)'),
        (f'median energy at {deep} steps above lowest reference (kJ/mol)',
         f'median energy at {deep} steps (above lowest reference minimum)'),
        ('effective modes among hits', 'effective modes among hits'),
        ('energy calls to half the window modes', 'calls to half the window modes'),
    ]
    rows = []
    for lab in samplers:
        row = {'sampler': NAMES.get(lab, lab)}
        n = 0
        for name, key in spec:
            v, k = col(lab, key)
            row[name] = v
            n = max(n, k)
        row['molecules'] = int(n)
        row['trained on Day crystals'] = LEAK.get(lab, 'unknown')
        rows.append(row)
    return rows, deep


def write_tables(out, rows, reach, samplers, mols, deep):
    os.makedirs(out, exist_ok=True)
    keys = ['sampler', 'molecules'] + [k for k in rows[0] if k not in ('sampler', 'molecules')]
    with open(os.path.join(out, 'panel_scorecard.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)

    def fmt(v):
        if isinstance(v, (str, int)) and not isinstance(v, bool):
            return str(v)
        if isinstance(v, str):
            return v
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return '–'
        if isinstance(v, float) and np.isinf(v):
            return 'not reached'
        return f'{v:,.0f}' if abs(v) >= 100 else f'{v:.1f}'
    lines = ['| ' + ' | '.join(keys) + ' |', '|' + '---|' * len(keys)]
    lines += ['| ' + ' | '.join(fmt(r[k]) for k in keys) + ' |' for r in rows]
    scope = ('four-group view: Day\'s minima in P-1, P2_1/c, P2_12_12_1 and Pbca' if VIEW == '4groups'
             else 'all of Day\'s space groups')
    caption = (f'*Medians over the panel molecules each sampler has been scored on (column "molecules"), {scope}, '
               f'minima relaxed under tuned exp-6; window = within 8 '
               f'kJ/mol of Day\'s lowest under both of Day\'s rankings; identity = RDF distance at the COMPACK-calibrated '
               f'tolerance per molecule (15 of 20 molecules matched, P = 0.9). Reach = share of window modes found by '
               f'any draw after up to {deep} optimisation steps; raw = before any step. Energies are per molecule, '
               f'relative to the lowest relaxed reference minimum. 500 draws per sampler and molecule unless the ledger '
               f'says otherwise.*')
    open(os.path.join(out, 'panel_scorecard.md'), 'w', encoding='utf-8').write(caption + '\n\n' + '\n'.join(lines) + '\n')
    with open(os.path.join(out, 'panel_reach.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow([f'reach at {deep} steps (% of window modes, {VIEW_LABEL[VIEW]})'] + mols)
        for lab in samplers:
            w.writerow([NAMES.get(lab, lab)] + [('' if np.isnan(reach[lab][m]) else f'{reach[lab][m]:.1f}') for m in mols])


def fig_reach(out, reach, samplers, mols, deep):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('blue', ['#f4f8fd', '#9dc8f7', '#257de0', '#0e3d7e'])
    M = np.array([[reach[lab][m] for m in mols] for lab in samplers])
    fig, ax = plt.subplots(figsize=(1.2 + 0.95 * len(mols), 0.9 + 0.42 * len(samplers)), dpi=160)
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=100, aspect='auto')
    for i in range(len(samplers)):
        for j in range(len(mols)):
            v = M[i, j]
            txt = '–' if np.isnan(v) else f'{v:.0f}'
            ax.text(j, i, txt, ha='center', va='center', fontsize=8,
                    color='white' if (not np.isnan(v) and v > 55) else INK)
    ax.set_xticks(range(len(mols)), mols, fontsize=8)
    ax.set_yticks(range(len(samplers)), [NAMES.get(s, s) for s in samplers], fontsize=8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    cb.set_label('% of window modes', fontsize=7.5)
    ax.set_title(f'Reach at {deep} steps: share of Day\'s window modes found ({VIEW_LABEL[VIEW]}; – = not scored)',
                 fontsize=8.5, loc='left', color=INK)
    fig.tight_layout()
    p = os.path.join(out, 'fig_reach.png')
    fig.savefig(p, facecolor='white')
    plt.close(fig)
    return p


BUDGET = '_budget'
NOT_CALLS = ('source', 'share', 'raw (no calls)', BUDGET)


def effort_curve(effort, lab, mols):
    """Median over molecules of best-depth window-mode coverage against cumulative calls, ending at the most calls any
    molecule spent (deepest depth, all draws): (calls, coverage share, raw share, molecules, median calls spent) or
    None. Past its own spend a molecule holds its final coverage, so the end value is the median final coverage, the
    scorecard's reach."""
    rows = [effort[m][(lab, 'window modes')] for m in mols if (lab, 'window modes') in effort.get(m, {})]
    if not rows:
        return None
    cols = [k for k in rows[0] if k not in NOT_CALLS]
    grid = np.array([float(k) for k in cols])
    cov = np.median(np.array([[num(r[k]) for k in cols] for r in rows]), 0)
    raw = float(np.median([num(r['raw (no calls)']) for r in rows]))
    spent = [r.get(BUDGET, np.nan) for r in rows]
    if not np.all(np.isfinite(spent)):  # no ledger: the whole grid
        return grid, cov, raw, len(rows), np.nan
    end = float(np.max(spent))
    keep = grid < end
    # each molecule's final coverage: its value at the first grid point at or past its own spend
    at_end = np.median([num(r[cols[min(len(cols) - 1, int(np.searchsorted(grid, sp)))]]) for r, sp in zip(rows, spent)])
    return np.append(grid[keep], end), np.append(cov[keep], at_end), raw, len(rows), float(np.median(spent))


def fig_effort(out, effort, samplers, mols):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = colours(samplers)
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
    ends = []
    for lab in samplers:
        c = effort_curve(effort, lab, mols)
        if c is None:
            continue
        grid, cov, raw, n, mid = c
        ax.plot(grid, 100 * cov, color=col[lab], lw=2.0)
        if np.isfinite(mid):
            ax.plot([mid], [100 * np.interp(np.log(mid), np.log(grid), cov)], marker='|', ms=9, mew=2.0,
                    color=col[lab])
        ax.plot([6], [100 * raw], marker='o', ms=5, color=col[lab], mec='white', mew=1.0)
        ends.append((100 * cov[-1], lab, n, grid[-1]))
    if not ends:  # no molecule has an effort file yet (reports written before protocol_effort<tag>.csv existed)
        plt.close(fig)
        return None
    # direct labels at the right end, nudged apart
    ends.sort()
    right = max(e[3] for e in ends) * 2.5
    last = -10
    for v, lab, n, x in ends:
        y = max(v, last + 4.5)
        ax.text(right * 1.1, y, f'{NAMES.get(lab, lab)} ({n})', fontsize=7.5, va='center', color=INK)
        ax.plot([x * 1.15, right], [v, y], color=GRID, lw=0.6)
        last = y
    ax.set_xscale('log')
    ax.set_xlim(3, right * 12)
    ax.set_ylim(0, 100)
    ax.grid(color=GRID, lw=0.5)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=7.5, colors=INK)
    ax.set_xlabel('energy-and-gradient calls, cumulative over draws (log scale)\ndot at left = raw draws, no calls; '
                  'bar = median calls spent over molecules; line ends at the most any molecule spent', fontsize=8)
    ax.set_ylabel('window modes found (% , median over molecules)', fontsize=8)
    ax.set_title(f'Coverage against optimisation effort, {VIEW_LABEL[VIEW]}; best depth at each call count; '
                 '(n) = molecules', fontsize=8.5, loc='left', color=INK)
    fig.tight_layout()
    p = os.path.join(out, 'fig_effort.png')
    fig.savefig(p, facecolor='white')
    plt.close(fig)
    return p


def fig_energy(out, energies, samplers, mols):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = colours(samplers)
    labs = [s for s in samplers if any(s in energies.get(m, {}) for m in mols)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.8 + 0.42 * len(labs)), dpi=160, sharey=True)
    for q, (ax, name) in enumerate(zip(axes, ('raw draws', 'after relaxation (deepest depth)'))):
        for i, lab in enumerate(labs):
            v = np.concatenate([energies[m][lab][q] for m in mols if lab in energies.get(m, {})])
            v = v[np.isfinite(v)]
            lo, q1, md, q3, hi = np.percentile(v, [5, 25, 50, 75, 95])
            y = len(labs) - 1 - i
            ax.plot([lo, hi], [y, y], color=col[lab], lw=1.2, solid_capstyle='round')
            ax.plot([q1, q3], [y, y], color=col[lab], lw=6, solid_capstyle='round', alpha=0.85)
            ax.plot([md], [y], marker='|', ms=12, mew=2, color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        ax.axvline(10, color=GRID, lw=0.8, ls='--')
        ax.set_xscale('symlog', linthresh=10)
        ax.grid(axis='x', color=GRID, lw=0.5)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=7.5, colors=INK)
        ax.set_title(name, fontsize=8.5, loc='left', color=INK)
        ax.set_xlabel('kJ/mol per molecule above the lowest reference minimum', fontsize=7.5)
        ax.set_ylim(-0.7, len(labs) - 0.3)
    axes[0].set_yticks(range(len(labs)), [NAMES.get(s, s) for s in labs[::-1]], fontsize=8)
    fig.suptitle('Energy quality: every rebuilt draw of every scored molecule; thick bar 25–75%, thin 5–95%, tick = '
                 'median; dashed line = 10 kJ/mol; x symlog, linear within ±10', fontsize=8.5, x=0.01, ha='left',
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9 if len(labs) > 2 else 0.8))
    p = os.path.join(out, 'fig_energy.png')
    fig.savefig(p, facecolor='white')
    plt.close(fig)
    return p


def fig_groups(out, topall, samplers, mols):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys = None
    for m in mols:
        for r in topall.get(m, {}).values():
            keys = list(r)
            break
        if keys:
            break
    if not keys:
        return None
    k_in = next(k for k in keys if k.startswith('reach at') and ', window modes in ' in k)
    k_out = next(k for k in keys if k.startswith('reach at') and ', window modes outside ' in k)
    k_hit = next(k for k in keys if k.startswith('window hits outside'))
    labs = [s for s in samplers if any(s in topall.get(m, {}) for m in mols)]
    med = lambda lab, k: np.nanmedian([num(topall[m][lab][k]) for m in mols if lab in topall.get(m, {})])
    fig, ax = plt.subplots(figsize=(8.2, 0.9 + 0.42 * len(labs)), dpi=160)
    blue, orange = '#257de0', '#f47230'
    for i, lab in enumerate(labs):
        y = len(labs) - 1 - i
        a, b, h = med(lab, k_in), med(lab, k_out), med(lab, k_hit)
        ax.plot([min(a, b), max(a, b)], [y, y], color=GRID, lw=1.5)
        ax.plot([a], [y], 'o', ms=7, color=blue, mec='white', mew=1)
        ax.plot([b], [y], 'D', ms=6, color=orange, mec='white', mew=1)
        ax.text(101, y, f'{h:.0f}% of hits outside' if np.isfinite(h) else '–', fontsize=7.5, va='center', color=INK)
    ax.set_yticks(range(len(labs)), [NAMES.get(s, s) for s in labs[::-1]], fontsize=8)
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis='x', color=GRID, lw=0.5)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=7.5, colors=INK)
    ax.set_xlabel('reach at the deepest depth (% of window modes; median over molecules)', fontsize=8)
    ax.plot([], [], 'o', color=blue, label='modes in the four groups')
    ax.plot([], [], 'D', color=orange, label='modes in Day\'s other groups')
    ax.legend(fontsize=7.5, loc='upper left', bbox_to_anchor=(0, -0.45 / (0.9 + 0.42 * len(labs)) - 0.08), ncol=2,
              frameon=False)
    ax.set_title('All-group view: what each sampler finds inside and outside the four groups our models express',
                 fontsize=8.5, loc='left', color=INK)
    fig.tight_layout()
    p = os.path.join(out, 'fig_groups.png')
    fig.savefig(p, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    return p


def write_dash(out, pilot, mols, tag, rows, top, effort, energies, samplers, deep):
    """Long-form CSVs for the results dashboard (OUT_DIR/dash/): one file per dataset, keyed by readable names."""
    d = os.path.join(out, 'dash')
    os.makedirs(d, exist_ok=True)

    def put(name, keys, recs):
        with open(os.path.join(d, name), 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            for r in recs:
                w.writerow({k: ('' if isinstance(r.get(k), float) and not np.isfinite(r[k]) else r.get(k, ''))
                            for k in keys})

    def f(v, nd=1):
        return '' if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), nd)

    sc = []
    for lab, r in zip(samplers, rows):
        sc.append(dict(sampler=NAMES.get(lab, lab), kind=('ours' if LEAK.get(lab) == 'no' else 'baseline'
                                                           if lab in ('random', 'pyxtal') else 'published'),
                       molecules=r['molecules'], reach=f(r[f'reach at {deep} steps (% of window modes)']),
                       raw_coverage=f(r['raw coverage (% of window modes)']),
                       boltzmann_mass=f(r[f'Boltzmann mass at {deep} steps (%)']),
                       severe_raw=f(r['severe overlap, raw (% of rebuilt)']),
                       raw_within_10=f(r['raw within 10 kJ/mol of lowest reference (%)']),
                       raw_energy=f(r['median raw energy above lowest reference (kJ/mol)']),
                       deep_energy=f(r[f'median energy at {deep} steps above lowest reference (kJ/mol)']),
                       effective_modes=f(r['effective modes among hits']),
                       calls_half=('' if not np.isfinite(r['energy calls to half the window modes'])
                                   else int(r['energy calls to half the window modes'])),
                       leak=r['trained on Day crystals']))
    put('scorecard.csv', list(sc[0]) if sc else ['sampler'], sc)

    key = f'reach at {deep} steps (% of window modes)'
    rr = [dict(sampler=NAMES.get(lab, lab), molecule=m, reach=f(num(top[VIEW][m][lab][key])))
          for lab in samplers for m in mols if lab in top[VIEW].get(m, {})]
    put('reach.csv', ['sampler', 'molecule', 'reach'], rr)

    er = []
    for lab in samplers:
        c = effort_curve(effort, lab, mols)
        if c is None:
            continue
        grid, cov, _, n, _ = c
        er += [dict(sampler=NAMES.get(lab, lab), calls=int(g), coverage=f(100 * v), molecules=n)
               for g, v in zip(grid, cov)]
    put('effort.csv', ['sampler', 'calls', 'coverage', 'molecules'], er)

    en = []
    for lab in samplers:
        for q, stage in enumerate(('raw', f'{deep} steps')):
            v = [energies[m][lab][q] for m in mols if lab in energies.get(m, {})]
            if not v:
                continue
            v = np.concatenate(v)
            v = v[np.isfinite(v)]
            p = np.percentile(v, [5, 25, 50, 75, 95])
            en.append(dict(sampler=NAMES.get(lab, lab), stage=stage, draws=len(v), p5=f(p[0]), p25=f(p[1]),
                           median=f(p[2]), p75=f(p[3]), p95=f(p[4])))
    put('energy.csv', ['sampler', 'stage', 'draws', 'p5', 'p25', 'median', 'p75', 'p95'], en)

    gr = []
    for lab in samplers:
        recs = [top['allgroups'][m][lab] for m in mols if lab in top['allgroups'].get(m, {})]
        if not recs:
            continue
        k_in = next((k for k in recs[0] if ', window modes in ' in k), None)
        k_out = next((k for k in recs[0] if ', window modes outside ' in k), None)
        k_hit = next((k for k in recs[0] if k.startswith('window hits outside')), None)
        if not k_in:
            continue
        gr.append(dict(sampler=NAMES.get(lab, lab), molecules=len(recs),
                       reach_inside=f(np.nanmedian([num(r[k_in]) for r in recs])),
                       reach_outside=f(np.nanmedian([num(r[k_out]) for r in recs])),
                       hits_outside=f(np.nanmedian([num(r[k_hit]) for r in recs]))))
    put('groups.csv', ['sampler', 'molecules', 'reach_inside', 'reach_outside', 'hits_outside'], gr)

    mo = []
    for m in mols:
        p = os.path.join(pilot, m, 'report_allgroups', f'protocol_modes{tag}.csv')
        if not os.path.exists(p):
            continue
        for rank, r in enumerate(read_csv(p)):
            for lab in samplers:
                kd = f'{lab}: draws finding it at {deep} steps'
                if kd not in r:
                    continue
                mo.append(dict(molecule=m, rank=rank + 1, energy=r[next(k for k in r if k.startswith('energy'))],
                               inside=r['in the --inside groups'], sampler=NAMES.get(lab, lab), found=int(r[kd]),
                               raw=int(r[f'{lab}: raw draws finding it'])))
    put('modes.csv', ['molecule', 'rank', 'energy', 'inside', 'sampler', 'found', 'raw'], mo)

    p = os.path.join(pilot, 'exp6_sanity_all', 'exp6_sanity.csv')
    if os.path.exists(p):
        ex = [dict(molecule=r['molecule'], checked=r['real_checked'], kept=r['real_kept'],
                   lost=int(r['real_checked']) - int(r['real_kept']), fake_basins=r['fake_candidates'],
                   lowest_below_reference=f(num(r['lowest_endpoint_below_reference']), 2), verdict=r['verdict'])
              for r in read_csv(p)]
        put('exp6.csv', ['molecule', 'checked', 'kept', 'lost', 'fake_basins', 'lowest_below_reference', 'verdict'], ex)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pilot')
    ap.add_argument('out_dir')
    ap.add_argument('--mols', default='dihixl,dunven,fowbau,lijfug,mexcup,xdhurc')
    ap.add_argument('--tag', default='_15of20')
    ap.add_argument('--energy', default='exp6_tuned')
    ap.add_argument('--dash', action='store_true', help='also write the dashboard CSVs to OUT_DIR/dash')
    ap.add_argument('--view', default='allgroups', choices=('allgroups', '4groups'))
    a = ap.parse_args()
    global VIEW
    VIEW = a.view
    mols = a.mols.split(',')
    top, effort, energies = load(a.pilot, mols, a.tag, a.energy)
    samplers = sorted({s for m in mols for s in top[VIEW].get(m, {})}, key=order_key)
    rows, deep = scorecard(top[VIEW], samplers, mols)
    deep_key = f'reach at {deep} steps (% of window modes)'
    reach = {lab: {m: num(top[VIEW].get(m, {}).get(lab, {}).get(deep_key)) for m in mols} for lab in samplers}
    write_tables(a.out_dir, rows, reach, samplers, mols, deep)
    for p in (fig_reach(a.out_dir, reach, samplers, mols, deep), fig_effort(a.out_dir, effort, samplers, mols),
              fig_energy(a.out_dir, energies, samplers, mols), fig_groups(a.out_dir, top['allgroups'], samplers, mols)):
        if p:
            print(f'figure: {p}')
    if a.dash:
        print(f'dashboard files: {write_dash(a.out_dir, a.pilot, mols, a.tag, rows, top, effort, energies, samplers, deep)}')
    print(open(os.path.join(a.out_dir, 'panel_scorecard.md'), encoding='utf-8').read())


if __name__ == '__main__':
    main()
