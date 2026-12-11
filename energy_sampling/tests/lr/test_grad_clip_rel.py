"""grad_clip_guard.mode 'rel': the toy ladder's relative gradient clip (analysis/toy_ladder/run.py, knobs
tb_clip_rel / tb_clip_decay / tb_clip_warm) in grad_clip_guard.py::GradClipGuard.

Pinned here, torch-free:
  * the bar, clip flags and reference over a synthetic norm series (spikes and non-finite norms included) equal the
    toy's loop, written out below from run.py's code, exactly (==), at the default decay and at another one;
  * no clip during the warm-up, while the reference accumulates;
  * refresh (every stage entry) resets the reference and the warm-up count;
  * the config block: unknown mode, out-of-range values, keys the mode does not read set away from their defaults,
    mode rel with enabled false are refused, by the constructor and by config_invariants.grad_clip_guard_is_well_formed;
  * state round trip, and mode 'quantile' state unchanged (no 'rel' record).
  * a norm <= 0 is counted and does not feed the reference (fed, an opening run of zeros pins the bar at 0);
  * the stage key grad_clip (protocol.STAGE_GRAD_CLIPS) parses to guard / static / none and refuses anything else.

The trainer side (train.py::Modeller._relative_clip: the level head is not clipped) is in
tests/infra/test_relative_clip_trainer.py.

    python -m pytest -q tests/lr/test_grad_clip_rel.py
"""
import argparse
import math
import os
import random
import sys

import pytest
import yaml

_here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # energy_sampling/
if _here not in sys.path:
    sys.path.insert(0, _here)

import config_invariants
from grad_clip_guard import CHANNELS, DEFAULTS, GradClipGuard

INF = float('inf')


def _rel(**kw):
    kw.setdefault('static_clip', 10.0)
    kw.setdefault('enabled', True)
    kw.setdefault('mode', 'rel')
    return GradClipGuard(**kw)


def _toy(norms, rel, decay, warm):
    """The toy's loop (analysis/toy_ladder/run.py, TB phase), the clip lines verbatim but for names: per step the bar
    it compares against (inf when it cannot clip), whether it clipped, and gn_ref after the step."""
    gn_ref, s_tb, out = None, 0, []
    for gn in norms:
        bar = rel * gn_ref if (gn_ref is not None and s_tb >= warm) else INF
        gn_used, clipped = gn, False
        if rel > 0 and math.isfinite(gn):
            if gn_ref is not None and s_tb >= int(warm) and gn > rel * gn_ref:
                gn_used = rel * gn_ref
                clipped = True
            cd_ = float(decay)
            cw_ = 0.01 if cd_ == 0.99 else 1.0 - cd_
            gn_ref = gn_used if gn_ref is None else cd_ * gn_ref + cw_ * gn_used
        out.append((bar, clipped, gn_ref))
        s_tb += 1
    return out


def _series(n=400, seed=7):
    rng = random.Random(seed)
    xs = []
    for i in range(n):
        x = math.exp(rng.gauss(0.0, 0.4)) * (1.0 + 0.002 * i)   # a slow drift
        if rng.random() < 0.06:
            x *= rng.choice([5.0, 30.0, 600.0])                  # spikes
        if i in (3, 77, 150):
            x = float('nan') if i != 77 else INF                 # non-finite steps
        xs.append(x)
    return xs


def _drive(g, norms, channel='fused'):
    out = []
    for x in norms:
        bar = g.threshold(channel)
        fired_before = g._branches[channel].n_fired
        g.observe(channel, x)
        out.append((bar, g._branches[channel].n_fired > fired_before, g._rel_ref))
    return out


@pytest.mark.parametrize('rel,decay,warm', [(2.0, 0.99, 50), (1.5, 0.9, 10), (3.0, 0.0, 0)])
def test_the_bar_sequence_is_the_toys(rel, decay, warm):
    norms = _series()
    got = _drive(_rel(rel=rel, rel_decay=decay, rel_warm=warm), norms)
    want = _toy(norms, rel, decay, warm)
    assert got == want   # exact: the same arithmetic in the same order
    assert sum(c for _, c, _ in got) > 5, 'the series must make the clip bind'


def test_channels_share_one_reference():
    """The toy has one reference over its live and replay steps; the guard has one over every channel."""
    norms = _series(200)
    g = _rel(rel_warm=5)
    chans = [CHANNELS[i % len(CHANNELS)] for i in range(len(norms))]
    got = []
    for c, x in zip(chans, norms):
        got.append(g.threshold(c))
        g.observe(c, x)
    assert got == [b for b, _, _ in _toy(norms, 2.0, 0.99, 5)]


def test_no_clip_during_the_warm_up_while_the_reference_accumulates():
    g = _rel(rel_warm=20)
    for i in range(20):
        assert g.threshold('fused') == INF
        assert not g.is_calibrated('fused')
        g.observe('fused', 1.0 if i else 1.0e6)   # a spike on the first step: R starts there, nothing clips
    assert g._branches['fused'].n_fired == 0
    assert g._rel_ref == pytest.approx(1.0e6 * 0.99 ** 19 + sum(0.01 * 0.99 ** k for k in range(19)))
    assert g.is_calibrated('fused') and g.threshold('fused') == 2.0 * g._rel_ref


def test_the_reference_starts_at_the_first_finite_norm():
    g = _rel(rel_warm=0)
    g.observe('fwd', float('nan'))
    assert g._rel_ref is None and g._rel_seen == 1 and g.threshold('fwd') == INF
    g.observe('fwd', 3.0)
    assert g._rel_ref == 3.0 and g.threshold('fwd') == 6.0
    g.observe('fwd', 100.0)   # clipped to 6: R = 0.99 * 3 + 0.01 * 6
    assert g._rel_ref == 0.99 * 3.0 + 0.01 * 6.0
    assert g.report()['gradclip/nonfinite'] == 1.0


def test_a_zero_norm_does_not_feed_the_reference():
    """Fed, an opening run of zero norms would set R = 0: the bar 0, every later gradient scaled by 0, R pinned at
    min(g, 0) = 0 for the rest of the stage. A norm <= 0 is counted (gradclip/nonpositive) and R is left alone."""
    g = _rel(rel_warm=50)
    for _ in range(50):
        g.observe('bwd', 0.0)
    assert g._rel_ref is None and g._rel_seen == 50 and g.threshold('bwd') == INF
    assert g.report()['gradclip/nonpositive'] == 50.0
    for _ in range(5000):
        g.observe('bwd', 5.0)
    assert g._rel_ref == pytest.approx(5.0) and g.threshold('bwd') == pytest.approx(10.0)
    assert g._branches['bwd'].n_fired == 0
    g.observe('bwd', 0.0)   # mid-stage: R does not move, nothing fires
    assert g._rel_ref == pytest.approx(5.0) and g._branches['bwd'].n_fired == 0
    assert g.report()['gradclip/nonpositive'] == 1.0


@pytest.mark.parametrize('value,want', [(None, 'guard'), ('guard', 'guard'), ('static', 'static'), ('none', 'none')])
def test_the_stage_grad_clip_key(value, want):
    from protocol import Stage
    spec = {'name': 'a'} if value is None else {'name': 'a', 'grad_clip': value}
    assert Stage(spec, 0).grad_clip == want
    assert Stage({'name': 'a', 'grad_clip': None}, 0).grad_clip == 'guard'


@pytest.mark.parametrize('value', ['off', False, 'rel', 0, 'Guard'])
def test_the_stage_grad_clip_key_refuses_other_values(value):
    """'off' included: YAML reads a bare off as false, so the closed set spells it 'none'."""
    from protocol import Stage
    with pytest.raises(ValueError, match='grad_clip'):
        Stage({'name': 'a', 'grad_clip': value}, 0)


def test_stage_entry_resets_the_reference_and_the_warm_up():
    g = _rel(rel_warm=5)
    for _ in range(30):
        g.observe('fused', 1.0)
    assert g.threshold('fused') == pytest.approx(2.0)
    assert g.refresh(reason='stage mle -> tb') is True
    assert g._rel_ref is None and g._rel_seen == 0
    for _ in range(5):   # the new stage runs rel_warm unclipped steps from a reference of its own norms
        assert g.threshold('fused') == INF
        g.observe('fused', 100.0)
    assert g.threshold('fused') == pytest.approx(200.0)
    assert g._branches['fused'].n_fired == 0


def test_report_names():
    g = _rel(rel_warm=2)
    r = g.report()
    assert r['gradclip/rel_warming'] == 1.0 and 'gradclip/rel_ref' not in r and 'gradclip/fused_tau' not in r
    for x in (1.0, 1.0, 1.0, 50.0):
        g.observe('fused', x)
    r = g.report()
    assert r['gradclip/rel_warming'] == 0.0
    assert r['gradclip/fused_tau'] == pytest.approx(2.0 * g._rel_ref)
    assert r['gradclip/fused_fire_rate'] == 0.25 and r['gradclip/fused_n'] == 4.0
    assert (r['gradclip/rel_pre_clip'], r['gradclip/rel_clipped']) == (50.0, 1.0)
    assert 'gradclip/fwd_n' not in r   # a channel that never ran is omitted
    assert g.report()['gradclip/fused_n'] == 0.0   # windowed counters drain


def test_state_round_trip_and_quantile_state_unchanged():
    g = _rel(rel_warm=3)
    for x in (1.0, 2.0, 3.0, 4.0):
        g.observe('fused', x)
    h = _rel(rel_warm=3)
    assert h.load_state_dict(g.state_dict())
    assert (h._rel_ref, h._rel_seen) == (g._rel_ref, g._rel_seen)
    q = GradClipGuard(static_clip=10.0, enabled=True)
    assert 'rel' not in q.state_dict()
    fresh = _rel()
    assert fresh.load_state_dict(q.state_dict()) and fresh._rel_ref is None and fresh._rel_seen == 0


def test_disabled_and_quantile_ignore_the_rel_state():
    q = GradClipGuard(static_clip=10.0, enabled=True, warmup_steps=30)
    assert q.mode == 'quantile' and not q.relative
    assert q.threshold('fused') == 10.0   # the quantile warm-up bar, as before
    off = GradClipGuard(static_clip=10.0)
    assert not off.relative and off.threshold('fused') == 10.0


# -------------------------------------------------------------------- config

@pytest.mark.parametrize('kw', [
    {'mode': 'relative'}, {'rel': 0.0}, {'rel': -1.0}, {'rel': INF}, {'rel_decay': 1.0}, {'rel_decay': -0.1},
    {'rel_warm': -1}, {'rel_warm': 2.5}, {'rel_warm': True},
    {'p': 0.95}, {'warmup_clip': 'off'}, {'refresh_on_stage': False},   # quantile keys, unread in mode rel
    {'enabled': False},                                                 # mode rel never read
])
def test_invalid_rel_settings_are_refused(kw):
    with pytest.raises(ValueError):
        _rel(**kw)


@pytest.mark.parametrize('kw', [{'rel': 3.0}, {'rel_decay': 0.9}, {'rel_warm': 10}])
def test_rel_keys_are_refused_in_quantile_mode(kw):
    with pytest.raises(ValueError, match='not read'):
        GradClipGuard(static_clip=10.0, enabled=True, **kw)


def test_rel_mode_does_not_need_a_static_bar():
    assert _rel(static_clip=INF).threshold('fused') == INF


def test_from_config_reads_the_rel_keys():
    cfg = argparse.Namespace(enabled=True, mode='rel', rel=2.5, rel_decay=0.95, rel_warm=40,
                             p=DEFAULTS['p'], eta=DEFAULTS['eta'], warmup_steps=DEFAULTS['warmup_steps'],
                             warmup_clip='static', max_ratio=100.0, refresh_on_stage=True)
    g = GradClipGuard.from_config(10.0, cfg)
    assert (g.mode, g.rel, g.rel_decay, g.rel_warm, g.relative) == ('rel', 2.5, 0.95, 40, True)


def _mk_dev():
    with open(os.path.join(_here, 'configs', 'mk_dev.yaml'), encoding='utf-8') as f:
        return yaml.safe_load(f)


def _rule(cfg):
    return config_invariants.grad_clip_guard_is_well_formed(config_invariants.canonical_model_section(cfg))


def test_the_invariant_accepts_mk_dev_and_a_rel_block():
    cfg = _mk_dev()
    assert _rule(cfg) == []
    cfg['grad_clip_guard'] = dict(cfg['grad_clip_guard'], mode='rel', rel=2.0, rel_decay=0.99, rel_warm=50)
    assert _rule(cfg) == []   # mk_dev's quantile keys sit at their defaults, so they may stay


@pytest.mark.parametrize('block', [
    {'enabled': True, 'mode': 'ema'},
    {'enabled': True, 'mode': 'rel', 'p': 0.9},
    {'enabled': True, 'rel': 3.0},
    {'enabled': False, 'mode': 'rel'},
    {'enabled': True, 'mode': 'rel', 'rel_warm': -5},
    {'enabled': True, 'mode': 'rel', 'rel_typo': 1},
])
def test_the_invariant_refuses_bad_blocks(block):
    cfg = _mk_dev()
    cfg['grad_clip_guard'] = block
    vs = _rule(cfg)
    assert vs and vs[0].severity == config_invariants.ERROR


def test_the_invariant_reports_rel_on_the_conformer_route():
    """An ERROR violation, printed at load by utils.preflight_config; not a refusal (the run proceeds)."""
    cfg = {'energy_function': 'conformer_torsions', 'gradient_norm_clip': 10.0,
           'grad_clip_guard': {'enabled': True, 'mode': 'rel'}}
    assert _rule(cfg) and 'conformer' in _rule(cfg)[0].detail
