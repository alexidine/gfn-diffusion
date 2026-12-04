"""render.py (schema run_dashboard/1): a valid dataset embeds exactly and safely; each class of invalid input is reported.
Also pins from_zoo.py's mapping on a tiny synthetic zoo export.  No torch.

    python -m pytest -q analysis/run_dashboard/test_render.py      (from energy_sampling/)
"""
import copy
import importlib.util
import json
import math
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, file):   # by path: another 'render' module exists in docs/workvis
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load('run_dashboard_render', 'render.py')
FZ = _load('run_dashboard_from_zoo', 'from_zoo.py')


def valid():
    return {
        'schema': 'run_dashboard/1', 'title': 'toy </script> & "quotes"', 'note': '**bold** guide',
        'x_axes': [{'id': 'step', 'label': 'step', 'fmt': 'count'}, {'id': 'wall', 'label': 'wall time (min)', 'fmt': 'num'}],
        'metrics': [{'id': 'kl', 'label': 'KL', 'short': 'KL', 'unit': 'nats', 'scale': 'log', 'better': 'lower',
                     'lines': [{'y': 0.1, 'label': 'target'}]},
                    {'id': 'loss', 'label': 'loss', 'short': 'loss', 'scale': 'linear'}],
        'panels': [{'id': 'A', 'name': 'A </script>', 'lines': {'kl': [{'y': 0.05, 'label': 'A target'}]}}],
        'baseline': 'b0',
        'knobs': [{'name': 'lr', 'label': 'learning rate', 'base': 1e-3, 'values': [1e-3, 1e-4]}],
        'configs': [{'cid': 'b0', 'label': 'baseline', 'diff': {}},
                    {'cid': 'c1', 'label': 'lr 1e-4 </script>', 'diff': {'lr': 1e-4}, 'color': 3}],
        'details': {'b0': [{'title': 'training', 'lines': [{'label': 'opt', 'items': [['lr', 'LR 1e-3']]}]}]},
        'tooltip': [{'key': 'ok', 'label': 'passes', 'flag': True}],
        'pass': {'label': 'passes: panels, by step', 'rule': '**passes** = KL below 0.1', 'x': 'step'},
        'runs': [{'name': 'b0_A', 'cid': 'b0', 'panel': 'A', 'seed': 0, 'status': 'done',
                  'points': {'step': [0, 100], 'wall': [0.0, 1.5], 'kl': [1.0, float('nan')], 'ok': [False, True]},
                  'line': {'step': [50, 100], 'loss': [2.0, float('inf')]},
                  'end': {'kl': float('inf')}, 'extent': {'step': 200}, 'bands': [{'x': 'step', 'from': 150, 'to': 200}],
                  'marks': [{'x': 'step', 'at': 100, 'label': 'switch'}], 'pass_end': True, 'pass_at': 100},
                 {'name': 'c1_A', 'cid': 'c1', 'panel': 'A', 'status': 'running', 'points': {'step': [0], 'kl': [2.0]}}],
    }


def split_template():
    with open(R.TEMPLATE, encoding='utf-8') as fh:
        tpl = fh.read()
    assert tpl.count('__DATA__') == 1
    return tpl.split('__DATA__')


def test_valid_dataset_validates_and_embeds_exactly(tmp_path):
    d = valid()
    assert R.validate(R.clean(d)) == []
    out = R.render(d, str(tmp_path / 'page.html'))
    html = open(out, encoding='utf-8').read()
    pre, post = split_template()
    assert html.startswith(pre) and html.endswith(post) and '__DATA__' not in html   # exactly the one placeholder
    payload = html[len(pre):len(html) - len(post)]
    assert '<' not in payload and '>' not in payload and '&' not in payload            # no markup can end or re-state the data script
    back = json.loads(payload)
    assert back == R.clean(d)                                                          # parses back to the cleaned input
    assert back['runs'][0]['points']['kl'] == [1.0, None]                             # nan -> null
    assert back['runs'][0]['line']['loss'] == [2.0, None] and back['runs'][0]['end']['kl'] is None   # inf -> null
    assert back['title'] == valid()['title']


def test_comment_then_script_in_text_cannot_swallow_the_app_script(tmp_path):
    # '<!--' then '<script' in the data puts an HTML tokenizer into the double-escaped state, where the template's own
    # '</script>' no longer ends the data element: the page would be blank.  The payload must carry no '<' at all.
    d = valid()
    d['title'] = 'before <!--<script> after'
    d['configs'][1]['label'] = '<!-- x <script>y</script> -->'
    html = open(R.render(d, str(tmp_path / 'p.html')), encoding='utf-8').read()
    pre, post = split_template()
    payload = html[len(pre):len(html) - len(post)]
    assert '<' not in payload and json.loads(payload)['title'] == 'before <!--<script> after'
    assert html.count('<script') == 2 and html.count('</script>') == 2                # data element + app script, nothing else


def test_failed_render_leaves_the_previous_page(tmp_path):
    out = str(tmp_path / 'page.html')
    R.render(valid(), out)
    before = open(out, 'rb').read()
    d = valid()
    d['title'] = 'lone surrogate \udc80'                                               # not encodable as UTF-8
    with pytest.raises(UnicodeEncodeError):
        R.render(d, out)
    assert open(out, 'rb').read() == before and not os.path.exists(out + '.tmp')


def test_clean_turns_nonfinite_into_none():
    assert R.clean({'a': [float('nan'), float('-inf'), 1.5, None, True, 'x']}) == {'a': [None, None, 1.5, None, True, 'x']}


def _bad(mutate):
    d = valid()
    mutate(d)
    return R.validate(R.clean(d))


INVALID = {
    'unknown cid': (lambda d: d['runs'][1].update(cid='nope'), "cid 'nope' is not a config"),
    'unknown panel': (lambda d: d['runs'][1].update(panel='Z'), "panel 'Z' is not a panel"),
    'unknown key in points': (lambda d: d['runs'][1]['points'].update(bogus=[1]), "points: unknown key 'bogus'"),
    'unknown key in line': (lambda d: d['runs'][0]['line'].update(ok=[1, 2]), "line: unknown key 'ok'"),
    'unknown key in end': (lambda d: d['runs'][0]['end'].update(bogus=1.0), "end: unknown key 'bogus'"),
    'unknown key in extent': (lambda d: d['runs'][0]['extent'].update(kl=5), "extent: unknown key 'kl'"),
    'unequal array lengths': (lambda d: d['runs'][0]['points'].update(kl=[1.0]), 'arrays of different lengths'),
    'bad status': (lambda d: d['runs'][1].update(status='crashed'), 'status must be one of'),
    'bad scale': (lambda d: d['metrics'][0].update(scale='log10'), 'metrics[0].scale'),
    'duplicate metric id': (lambda d: d['metrics'][1].update(id='kl'), "duplicate id 'kl'"),
    'duplicate cid': (lambda d: d['configs'][1].update(cid='b0'), "duplicate cid 'b0'"),
    'duplicate panel id': (lambda d: d['panels'].append({'id': 'A', 'name': 'again'}), "duplicate id 'A'"),
    'duplicate run name': (lambda d: d['runs'][1].update(name='b0_A'), 'duplicate run name'),
    'baseline without runs': (lambda d: [r.update(cid='c1') for r in d['runs']], "baseline 'b0' has no runs"),
    'diff key not a knob': (lambda d: d['configs'][1]['diff'].update(bs=64), "diff key 'bs' is not a knob"),
    # wrong container types: listed, never raised
    'metric lines not a list': (lambda d: d['metrics'][0].update(lines=5), 'metrics[0].lines: expected a list'),
    'panel lines a list': (lambda d: d['panels'][0].update(lines=[]), 'panels[0].lines: expected an object'),
    'bands not a list': (lambda d: d['runs'][0].update(bands=5), 'bands: expected a list'),
    'end not an object': (lambda d: d['runs'][0].update(end=5), 'end: expected an object'),
    'details not an object': (lambda d: d.update(details=5), 'details: expected an object'),
    'knobs not a list': (lambda d: d.update(knobs=5), 'knobs: expected a list'),
    # shapes the page would show unlabelled or wrong
    'tooltip without label': (lambda d: d['tooltip'][0].pop('label'), "tooltip[0]: missing 'label'"),
    'reference line without label': (lambda d: d['metrics'][0]['lines'][0].pop('label'), 'needs a label'),
    'bool y': (lambda d: d['metrics'][0]['lines'][0].update(y=True), 'needs a numeric y'),
    'bool colour': (lambda d: d['configs'][1].update(color=True), 'color: an integer 1..10'),
    'text pass_at': (lambda d: d['runs'][0].update(pass_at='soon'), 'pass_at: a number or null'),
    'text metric value': (lambda d: d['runs'][1]['points'].update(kl=['2.0']), 'values must be numbers or null'),
    'phase without phases': (lambda d: d['runs'][1]['points'].update(phase=[0]), "need a top-level 'phases'"),
    'phase index out of range': (lambda d: (d.update(phases=[{'name': 'only'}]), d['runs'][1]['points'].update(phase=[1])), 'indices into phases'),
    'javascript href': (lambda d: d.update(nav=[{'label': 'x', 'href': 'javascript:alert(1)'}]), 'nav[0].href'),
    'tab-split javascript href': (lambda d: d.update(nav=[{'label': 'x', 'href': 'java\tscript:alert(1)'}]), 'nav[0].href'),
    'control-char javascript href': (lambda d: d.update(nav=[{'label': 'x', 'href': '\x01javascript:alert(1)'}]), 'nav[0].href'),
    'ratio on symlog': (lambda d: d['metrics'][1].update(scale='symlog', ratio=True), 'not allowed on a symlog'),
    'reserved knob name': (lambda d: d['knobs'].append({'name': 'config', 'base': 1}), "the name 'config' is reserved"),
    'unknown run key': (lambda d: d['runs'][0].update(end_at={'step': 100}), "unknown keys ['end_at']"),
    'non-positive log ceil': (lambda d: d['metrics'][0].update(ceil=0), 'must be > 0 on a log scale'),
    'ceil below floor': (lambda d: d['metrics'][0].update(floor=1.0, ceil=0.5), 'floor must be below ceil'),
    'unknown color_by': (lambda d: d.update(color_by='nope'), "color_by 'nope' is not a knob"),
    'guide not text': (lambda d: d.update(guide=['a']), 'guide'),
    'bad details item': (lambda d: d['details']['b0'][0]['lines'][0]['items'].append(['k']), 'expected [key, text]'),
    't0 as text': (lambda d: d['configs'][1].update(t0='2026-12-04 12:00'), 'configs[1].t0: expected int or float, got str'),
    't0 as bool': (lambda d: d['configs'][1].update(t0=True), 'configs[1].t0: expected int or float, got bool'),
}


@pytest.mark.parametrize('case', sorted(INVALID))
def test_invalid_input_is_reported(case, tmp_path):
    mutate, expect = INVALID[case]
    problems = _bad(mutate)
    assert any(expect in p for p in problems), f'{case}: {problems}'
    d = valid()
    mutate(d)
    with pytest.raises(ValueError):
        R.render(d, str(tmp_path / 'never.html'))
    assert not (tmp_path / 'never.html').exists()


def test_optional_contract_fields_validate():
    d = valid()
    d['metrics'][0].update(ceil=30, menu='KL (nats)', line_label='running estimate', end_only=False)
    d['metrics'][1].update(floor=-10, ceil=10)                          # linear bounds
    d['tooltip'].append({'key': 'lo', 'key2': 'hi', 'label': 'range'})
    d['runs'][1]['points'].update(lo=[0.8], hi=[1.2])
    d['configs'][1]['short'] = 'lr 1e-4'
    d['guide'] = '**Terms.** a = b\n\nsecond paragraph'
    d['details']['b0'][0]['compare'] = False
    d.update(color_by='lr', nav=[{'label': 'rel', 'href': 'page2.html'}, {'label': 'web', 'href': 'https://example.org/x'},
                                 {'label': 'file', 'href': 'file:///C:/x.html', 'here': True}])
    assert R.validate(R.clean(d)) == []


@pytest.mark.parametrize('t0', [1796315588, 1796315588.25, None, float('nan')])
def test_config_t0_is_a_number_or_null(t0):
    # t0 = the config's first run start (epoch s); null (or nan, cleaned to null) = not started yet
    d = valid()
    d['configs'][1]['t0'] = t0
    assert R.validate(R.clean(d)) == []
    assert R.clean(d)['configs'][1]['t0'] == (None if t0 is None or t0 != t0 else t0)


def tiny_zoo():
    ev = {'step': [0, 3000, 3000, 3500], 'wall': [0.0, 2.6, 2.7, 3.1], 'kl': [9.0, 2.0, 2.0, 0.5], 'ph': [0, 0, 0, 1],
          'calls': [None, 0, 0, 1000], 'pop': [1.0, 0.5, 0.5, 0.1], 'lost': [0, 0, 0, 0], 'tlo': [0.5, 0.9, 0.9, 0.95],
          'thi': [2.0, 1.1, 1.1, 1.05], 'hot': [0.1, 0.02, 0.02, 0.005], 'ok': [False, False, False, True],
          'terr': [0.69, 0.1, 0.1, 0.05], 'score': [None, None, None, 0.3], 'ovf_tb': [None, None, None, -0.02]}
    run = {'name': 'z000_P_s0', 'cid': 'z000', 'problem': 'P', 'seed': 0, 'budget': 4000, 'decay_from': 3500,
           'handoff': 3000, 'budget_calls': 2000, 'decay_calls': 1000, 'evals': ev,
           'line': {'step': [200, 400], 'wall': [0.1, 0.2], 'kl': [], 'tbloss': [3.0, -1.0], 'gn': [None, 5.0]},
           'kl_end': 0.5, 'solved_step': 3500, 'solved_end': True, 'has_temp': True, 'error': None, 'status': 'done'}
    q = {'name': 'z012_P_s0', 'cid': 'z012', 'problem': 'P', 'seed': 0, 'budget': 4000, 'decay_from': 3500,
         'handoff': 3000, 'budget_calls': 2000, 'decay_calls': 1000, 'evals': {'step': [], 'wall': [], 'kl': []},
         'line': {'step': [], 'wall': [], 'kl': []}, 'kl_end': None, 'solved_step': None, 'solved_end': None,
         'has_temp': False, 'error': None, 'status': 'queued'}
    st = {'mle': {'data': [['rows', '2 rows']], 'train': [['lr', 'LR 1']]}, 'tb': {'data': [['fresh', '4']], 'train': [['lr', 'LR 2']]}}
    return {'updated': '2026-12-04 09:00', 'level': 9, 'title': 'TB zoo', 'x_label': 'step', 'has_calls': True,
            'extra_metrics': ['score', 'ovf_tb', 'tbloss', 'gn'], 'budget_note': 'tiny',
            'solved_rule': {'pop_kt': 0.5, 't_lo': 0.8, 't_hi': 1.25, 'hot': 0.01},
            'problems': [{'name': 'P', 'desc': 'one problem'}],
            'knobs': [{'name': 'tb_lr', 'label': 'TB LR', 'base': 3e-4, 'values': [1e-4, 3e-4]}],
            'configs': [{'cid': 'z000', 'diff': {}, 'label': 'baseline'}, {'cid': 'z012', 'diff': {'aniso': 3}, 'label': 'aniso 3'}],
            'stores': {'z000': st, 'z012': st}, 'runs': [run, q]}


def test_from_zoo_passes_t0_through():
    z = tiny_zoo()
    z['configs'][0]['t0'], z['configs'][1]['t0'] = 1796315588, None   # z012 not started yet
    d = FZ.convert(z)
    assert [c.get('t0', 'absent') for c in d['configs']] == [1796315588, None]
    assert R.validate(R.clean(d)) == []
    assert all('t0' not in c for c in FZ.convert(tiny_zoo())['configs'])       # older exports: no t0, none invented


def test_from_zoo_derives_the_tb_step_baseline():
    z = tiny_zoo()
    z['configs'][1]['diff'] = {'tb_steps': 18000, 'max_minutes': 120.0}
    K = {k['name']: k for k in FZ.convert(z)['knobs']}
    assert K['tb_steps']['base'] == 1000                                             # budget 4000 - hand-off 3000
    assert K['max_minutes']['base'] is None and 'no baseline value recorded' in K['max_minutes']['label']


def test_from_zoo_maps_a_level9_export_to_a_valid_dataset():
    d = FZ.convert(tiny_zoo())
    assert R.validate(R.clean(d)) == []
    assert [x['id'] for x in d['x_axes']] == ['step', 'calls', 'wall']
    assert [m['id'] for m in d['metrics']] == ['kl', 'pop', 'terr', 'hot', 'score', 'ovf_tb', 'tbloss', 'gn']
    M = {m['id']: m for m in d['metrics']}
    assert M['ovf_tb']['scale'] == 'linear' and M['tbloss']['scale'] == 'symlog'
    assert M['pop']['lines'] == [{'y': 0.5, 'label': 'solved below'}] and math.isclose(M['terr']['lines'][0]['y'], math.log(1.25))
    r0, r1 = d['runs']
    assert 'lost' not in r0['points'] and r0['points']['phase'] == [0, 0, 0, 1]
    assert set(r0['line']) == {'step', 'wall', 'tbloss', 'gn'}           # the empty kl trace is dropped
    assert r0['marks'] == [{'x': 'step', 'at': 3000, 'label': FZ.HANDOFF}, {'x': 'wall', 'at': 2.6, 'label': FZ.HANDOFF}]
    assert r0['bands'] == [{'x': 'step', 'from': 3500, 'to': 4000}, {'x': 'calls', 'from': 1000, 'to': 2000}]
    assert r0['extent'] == {'step': 4000, 'calls': 2000} and r0['end'] == {'kl': 0.5}
    assert (r0['pass_end'], r0['pass_at'], r1['pass_end']) == (True, 3500, None)
    assert 'points' not in r1 and 'line' not in r1
    assert {c['cid']: c.get('color') for c in d['configs']} == {'z000': None, 'z012': 2}   # (12 - 1) mod 10 + 1
    K = {k['name']: k for k in d['knobs']}
    assert K['aniso']['base'] == 1.0                                                 # undeclared diff key -> knob, zoo default
    assert all(m.get('unit') for m in d['metrics'])                                  # every metric names a unit
    assert all(m.get('menu') for m in d['metrics'])                                  # the zoo's short menu texts
    assert {m['id'] for m in d['metrics'] if m.get('ceil') == 30} == {'kl', 'pop', 'terr', 'hot', 'score'}   # not gn
    assert M['kl']['line_label'] and 'line_label' not in M['tbloss']
    assert {'key': 'tlo', 'key2': 'thi', 'label': 'in-basin T'} in d['tooltip']
    assert d['details']['z012'][1]['lines'][1] == {'label': 'training', 'items': [['lr', 'LR 2']]}
    assert d['phases'] == [{'name': 'MLE'}, {'name': 'TB'}]
    assert [n['here'] for n in d['nav']].count(True) == 1 and d['nav'][6]['here']
