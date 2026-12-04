"""Convert a toy-ladder run-zoo export (analysis/toy_ladder/zoo_data.py, any level) to run_dashboard/1 (render.py).

    python analysis/run_dashboard/from_zoo.py zoo.json out.json        (from energy_sampling/)
    python analysis/run_dashboard/render.py out.json page.html

The texts (metric labels, menu entries, reading guide, table caption, solved rule, level links) are the zoo page's own,
copied from its template, adapted to the level exactly as that page adapts them (TB wording when the export has an
energy-calls axis); units the zoo left blank are named, and the reading guide speaks of the chosen metric.  The log
axes keep the zoo's cap at 30 (ceil), except the grad norm.  Diff keys that are not zoo knobs (level 9: aniso,
tb_steps, max_minutes) become knobs, since the format needs every diff key declared; their baseline value is the one
the zoo code fixes (aniso 1.0; tb_steps = the baseline's budget minus its hand-off step), else unrecorded (null).
Each config's first run start (t0, in exports from 2026-12-04 on) passes through, so the page lists configs oldest
first, as the zoo page does.
"""
import argparse
import importlib.util
import json
import math
import os
import re
import sys

# render.py by path (another 'render' module exists in docs/workvis)
_spec = importlib.util.spec_from_file_location('run_dashboard_render', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'render.py'))
_render = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_render)
validate, clean = _render.validate, _render.clean

# the zoo page's level links (its template, 2026-12-03)
NAV = [('1', 'Level 1: base problems, one-knob changes', 'https://claude.ai/artifact/6yKVFwNDmzHUgyCUN4zSUQ'),
       ('2', 'Level 2: harder problems, optimizer regimes (local GPU)', 'https://claude.ai/artifact/69aJjgxC9uztL5ZmZGWn4m'),
       ('3', 'Level 3: wide random search (cluster A100)', 'https://claude.ai/artifact/5qLPj29knss6ibJbVJHXYV'),
       ('4', 'Level 4: spline start test (cluster)', 'https://claude.ai/artifact/PUqTu89UrijJRZcnkyVL2z'),
       ('5', 'Level 5: recipe + harder problems (4 GPUs, overnight)', 'https://claude.ai/artifact/JmPD6CkexoH7JsZmbsNDh2'),
       ('6', 'Level 6: crystal-like rugged ladder (local GPU)', 'https://claude.ai/artifact/2smzzReuk6wp34hrFJKBLJ'),
       ('9', 'Level 9: TB tricks on simple problems (local GPU)', 'https://claude.ai/artifact/4RgyuYC4eXT19uTj4sAnbU'),
       ('fx', 'Knob effects, all levels', 'https://claude.ai/artifact/1NpYLJ8Ea7UFNy1Evk56E7')]

# the zoo page's metric table: label, unit, short, scale, better, src ('line' = from the training trace only), menu text
# (the zoo's own menu entries).  Units the zoo left blank are named here.  Every log metric but the grad norm is capped
# at 30 on the y axis, as the zoo page draws it (the grad norm runs to 1e6 and is drawn uncapped)
METRICS = {
    'kl': ('KL(p‖q)', 'nats', 'KL', 'log', 'lower', 'points', 'KL(p‖q) (nats)'),
    'pop': ('worst basin population error', 'kT', 'pop. err (kT)', 'log', 'lower', 'points', 'worst basin population error (kT)'),
    'terr': ('worst core in-basin temperature error |ln T|', 'dimensionless', '|ln T|', 'log', 'lower', 'points',
             'worst core in-basin temperature error |ln T|'),
    'hot': ('high-energy mass (share of draws above the target 99.9th energy percentile)', 'fraction of draws', 'hot mass',
            'log', 'lower', 'points', 'high-energy mass (thermal 0.001)'),
    'score': ('score error on exact draws of p: |sigma (grad log q - grad log p)| per row, in basin widths', 'basin widths',
              'score error', 'log', 'lower', 'points', 'score (force) error on exact draws of p'),
    'jf': ('log Z - J_f, J_f = mean of log R - log q over q draws (= KL(q‖p))', 'nats', 'log Z - J_f', 'log', 'lower', 'points',
           'log Z − J_f (reverse KL, nats)'),
    'uncov': ('uncovered share of p, 1 - E_p[min(1, q/p)] (density)', 'fraction of p', 'uncovered (density)', 'log', 'lower',
              'points', 'uncovered share of p (density)'),
    'uncov_b': ('uncovered basin mass, 1 - sum_m min(p_m, q_m)', "fraction of p's mass", 'uncovered (basins)', 'log', 'lower',
                'points', 'uncovered basin mass'),
    'ovf_tb': ('overfit sensor, TB stored rows: log q - log p on a row minus on its mirror (0 = none)', 'nats',
               'overfit (TB rows)', 'linear', None, 'points', 'overfit sensor: TB stored rows (nats)'),
    'ovf_mle': ('overfit sensor, MLE rows: log q - log p on a row minus on its mirror (0 = none)', 'nats',
                'overfit (MLE rows)', 'linear', None, 'points', 'overfit sensor: MLE rows (nats)'),
    'tbloss': ('raw training loss (200-step mean; MLE NLL, then the TB loss)', 'MLE: nats; TB: squared or Huber log-ratio', 'training loss',
               'symlog', None, 'line', 'raw training loss (MLE then TB; symmetric log axis)'),
    'gn': ('largest TB grad norm in each 200-step window (before any clip)', 'L2 norm, no unit', 'grad norm', 'log', None,
           'line', 'TB grad norm (largest per 200 steps)'),
}
CEIL = 30          # the zoo page's log-axis cap
UNCAPPED = {'gn'}
LINE_LABEL = {'kl': 'running KL estimate from the training loss'}   # what the dashed line is, where it is not the loss
TOOLTIP = [{'key': 'pop', 'label': 'pop. err', 'unit': 'kT'}, {'key': 'tlo', 'key2': 'thi', 'label': 'in-basin T'},
           {'key': 'hot', 'label': 'hot mass'}, {'key': 'ok', 'label': 'solved', 'flag': True}]
# diff keys the zoo does not declare as knobs: readable labels, and the baseline value where the zoo code fixes it
EXTRA_KNOBS = {'tb_steps': 'TB steps', 'max_minutes': 'run time limit (min)', 'aniso': 'basin anisotropy'}
EXTRA_BASE = {'aniso': 1.0}   # zoo_data.py: aniso=c.get('aniso') or 1.0
HANDOFF = 'MLE → TB'
SOLVED = ("**Solved** = every basin holding at least 1e-3 of the target mass is covered, every basin's population is "
          "within 0.5 kT of thermal, the core in-basin temperature (median of q's squared offsets over the target's, per "
          "coordinate) is within 0.8–1.25 in every basin q holds at least 1000 draws of, and at most 1% of q's draws lie "
          "above the target's 99.9th energy percentile (thermal: 0.1%). The column gives the problems solved at the "
          "run's end and the step by which all of them first passed.")
TABLE_NOTE = "Runs started before about 15:45 on 2026-12-02 lack the full readout and show 'not judged'."


def note(z):
    """The zoo page's reading guide, as it reads at this level."""
    mid = ('Dotted: MLE-phase evaluations; solid: TB phase; the vertical rule marks the MLE to TB hand-off (the same '
           'step in every run).' if z.get('has_calls') else
           '**Faint dashed lines** are the training loss minus the exact target entropy, a running KL estimate of the raw '
           'weights (200-step mean).')
    return ('**Solid lines and dots** are evaluations of the chosen metric on 16,384 draws (KL(p||q) by default; with '
            'weight averaging on, these read the averaged weights). ' + mid + ' **Grey** is the baseline (two seeds), '
            'drawn on every panel. The '
            '**shaded band** (step axis only) is the final LR decay window of the baseline, or of the last selected '
            'config. A value is budget-limited unless its curve has flattened.'
            + (f" Budget: {z['budget_note']}." if z.get('budget_note') else ''))


def colour(cid):
    """The zoo page's colour rule: the digits of the cid as a number n, colour (n - 1) mod 10 + 1."""
    dg = re.sub(r'\D', '', cid)
    return (int(dg) - 1) % 10 + 1 if dg else 1


def thresholds(z):
    sr = z.get('solved_rule') or {'pop_kt': 0.5, 't_lo': 0.8, 't_hi': 1.25}
    return {'pop': sr['pop_kt'], 'terr': max(math.log(sr['t_hi']), -math.log(sr['t_lo'])), 'hot': sr.get('hot') or 0.01}


def base_of(k, z):
    """The baseline's value of a diff key the zoo does not declare as a knob, where the zoo fixes it; else None.
    tb_steps: the baseline runs' budget minus their MLE-to-TB hand-off step, if every baseline run agrees."""
    if k in EXTRA_BASE:
        return EXTRA_BASE[k]
    if k == 'tb_steps':
        v = {r['budget'] - r['handoff'] for r in z.get('runs') or []
             if r.get('cid') == 'z000' and r.get('budget') is not None and r.get('handoff') is not None}
        return v.pop() if len(v) == 1 else None
    return None


def convert(z):
    level = z.get('level', 1)
    calls = bool(z.get('has_calls'))
    thr = thresholds(z)
    mids = ['kl', 'pop', 'terr', 'hot'] + [m for m in z.get('extra_metrics') or [] if m in METRICS]
    metrics = []
    for m in mids:
        lab, unit, short, scale, better, _, menu = METRICS[m]
        d = {'id': m, 'label': lab, 'short': short, 'unit': unit, 'menu': menu, 'scale': scale, 'better': better}
        if scale == 'log' and m not in UNCAPPED:
            d['ceil'] = CEIL
        if m in LINE_LABEL:
            d['line_label'] = LINE_LABEL[m]
        if m in thr:
            d['lines'] = [{'y': thr[m], 'label': 'solved below'}]
        metrics.append(d)
    xs = [{'id': 'step', 'label': z.get('x_label') or 'step', 'fmt': 'count'}]
    if calls:
        xs.append({'id': 'calls', 'label': 'energy calls (TB phase)', 'fmt': 'count'})
    xs.append({'id': 'wall', 'label': 'wall time (min)', 'fmt': 'num'})
    x_ids = {x['id'] for x in xs}
    tip_keys = {t[k] for t in TOOLTIP for k in ('key', 'key2') if k in t}

    knobs = [{'name': k['name'], 'label': k.get('label') or k['name'], 'base': k.get('base'), 'values': k.get('values') or []}
             for k in z.get('knobs') or []]
    known = {k['name'] for k in knobs}
    for c in z.get('configs') or []:
        for k in c.get('diff') or {}:
            if k not in known:
                b = base_of(k, z)
                lab = EXTRA_KNOBS.get(k, k) + ('' if b is not None else ' (no baseline value recorded)')
                knobs.append({'name': k, 'label': lab, 'base': b, 'values': []})
                known.add(k)
    configs = []
    for c in z.get('configs') or []:
        d = {'cid': c['cid'], 'label': c.get('label') or c['cid'], 'diff': c.get('diff') or {}}
        if 't0' in c:   # the first run's start (epoch s; null = not started): the page lists configs oldest first
            d['t0'] = c['t0']
        if c['cid'] != 'z000':
            d['color'] = colour(c['cid'])
        configs.append(d)
    cids = {c['cid'] for c in configs}

    runs = []
    for r in z.get('runs') or []:
        ev, ln = r.get('evals') or {}, r.get('line') or {}
        n_ev = len(ev.get('step') or [])
        pts = {k: v for k, v in ev.items() if (k in x_ids or k in mids or k in tip_keys) and len(v) == n_ev
               and METRICS.get(k, ('',) * 7)[5] != 'line'}
        if 'ph' in ev and len(ev['ph']) == n_ev:
            pts['phase'] = ev['ph']
        n_ln = len(ln.get('step') or [])
        line = {k: v for k, v in ln.items() if (k in x_ids or k in mids) and len(v) == n_ln}
        if not n_ln or not any(k in mids for k in line):   # empty, or an x array alone: draws nothing
            line = {}
        o = {'name': r['name'], 'cid': r['cid'], 'panel': r['problem'], 'seed': r.get('seed'), 'status': r['status']}
        if r.get('error'):
            o['error'] = r['error']
        if n_ev and any(k in mids for k in pts):
            o['points'] = pts
        if line:
            o['line'] = line
        if r.get('kl_end') is not None:
            o['end'] = {'kl': r['kl_end']}
        ext = {}
        if r.get('budget') is not None:
            ext['step'] = r['budget']
        if calls and r.get('budget_calls') is not None:
            ext['calls'] = r['budget_calls']
        if ext:
            o['extent'] = ext
        bands = []
        if r.get('decay_from') is not None and r.get('budget') is not None:
            bands.append({'x': 'step', 'from': r['decay_from'], 'to': r['budget']})
        if calls and r.get('decay_calls') is not None and r.get('budget_calls') is not None:
            bands.append({'x': 'calls', 'from': r['decay_calls'], 'to': r['budget_calls']})
        if bands:
            o['bands'] = bands
        if r.get('handoff') is not None:
            mk = [{'x': 'step', 'at': r['handoff'], 'label': HANDOFF}]
            st, wl = ev.get('step') or [], ev.get('wall') or []
            if r['handoff'] in st:   # the wall time of the (first) evaluation at the hand-off step
                w = wl[st.index(r['handoff'])]
                if isinstance(w, (int, float)) and math.isfinite(w):
                    mk.append({'x': 'wall', 'at': w, 'label': HANDOFF})
            o['marks'] = mk
        # solved: judged only on runs with the full readout (zoo: has_temp)
        o['pass_end'] = bool(r.get('solved_end')) if r.get('has_temp') else None
        o['pass_at'] = r.get('solved_step')
        runs.append(o)

    stores = z.get('stores') or {}
    details = {cid: [{'title': 'Phase 1, MLE', 'lines': [{'label': 'data', 'items': st['mle']['data']},
                                                          {'label': 'training', 'items': st['mle']['train']}]},
                     {'title': 'Phase 2, TB', 'lines': [{'label': 'data', 'items': st['tb']['data']},
                                                        {'label': 'training', 'items': st['tb']['train']}]}]
               for cid, st in stores.items() if cid in cids and isinstance(st.get('mle'), dict)}

    out = {'schema': 'run_dashboard/1', 'title': z.get('title') or 'run zoo', 'note': note(z), 'updated': z.get('updated'),
           'nav': [{'label': lab, 'href': href, 'here': l == str(level)} for l, lab, href in NAV],
           'x_axes': xs, 'metrics': metrics,
           'panels': [{'id': p['name'], 'name': p['name'], 'desc': p.get('desc') or ''} for p in z.get('problems') or []],
           'baseline': 'z000' if 'z000' in cids else None, 'knobs': knobs, 'configs': configs,
           'terms': {'points': 'evaluations', 'line': 'training loss'}, 'tooltip': TOOLTIP,
           'pass': {'label': 'solved: problems, by step', 'rule': SOLVED, 'x': 'step'}, 'table_note': TABLE_NOTE,
           'runs': runs}
    if details:
        out['details'] = details
    if any('phase' in (r.get('points') or {}) for r in runs):
        out['phases'] = [{'name': 'MLE'}, {'name': 'TB'}]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('zoo', help='zoo_data.py export (JSON)')
    ap.add_argument('out', help='run_dashboard/1 JSON to write')
    a = ap.parse_args()
    with open(a.zoo, encoding='utf-8') as fh:
        d = convert(json.load(fh))
    problems = validate(clean(d))
    if problems:
        sys.exit('converted data invalid:\n  ' + '\n  '.join(problems))
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(clean(d), fh, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    print(f"{a.out}: {len(d['configs'])} configs, {len(d['runs'])} runs, {os.path.getsize(a.out) // 1024} kB")


if __name__ == '__main__':
    main()
