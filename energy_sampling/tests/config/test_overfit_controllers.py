"""stage.replay_tether, stage.twin_readout, stage.store_refresh and buffers.store.growth_per_step: the values
protocol.Stage refuses (store_refresh's keys of its earlier version by name), and the pairings
config_invariants.overfit_controller_problems and
config_invariants.growth_per_step_is_well_formed refuse (which train.py::Modeller.init_row_store raises on). Each
refusal is a mutation of one clean store-route TB stage, which must stay clean.

    python -m pytest -q tests/config/test_overfit_controllers.py
"""
import pytest

from energy_sampling import config_invariants as ci
from energy_sampling.protocol import REPLAY_TETHER_DEFAULTS, STORE_REFRESH_DEFAULTS, TWIN_READOUT_DEFAULTS, Stage

pytestmark = pytest.mark.fast

TETHER = {'floor': -0.1, 'floor_rel': 0.1}
TWIN = {'rows': 4096}
REFRESH = {'n': 0.0, 'target': 0.1, 'n_max': 400.0}


def _stage(**over):
    st = {'name': 'tb', 'train_mode': 'fused', 'bwd_sampling_mode': 'prior',
          'fracs': {'fwd': 0.0, 'bwd': 0.2, 'replay': 0.8}, 'fwd_rollout_every': 20, 'max_steps': 1000,
          'replay_tether': dict(TETHER), 'twin_readout': dict(TWIN)}
    st.update(over)
    return st


def _cfg(stage=None, **top):
    cfg = {'protocol': 'p', 'protocols': {'p': {'stages': [stage or _stage()]}},
           'buffers': {'store': {'enabled': True, 'ram_gb': 8}}, 'policy': {'kind': 'nf'}, 'eval_period': 100}
    cfg.update(top)
    return cfg


def test_the_clean_stage_parses_and_passes():
    st = Stage(_stage(), 0)
    assert st.replay_tether == {**REPLAY_TETHER_DEFAULTS, **TETHER}
    assert st.twin_readout == {**TWIN_READOUT_DEFAULTS, **TWIN}
    assert ci.overfit_controller_problems(_cfg()) == []
    assert not [v for v in ci.check(_cfg()) if v.rule == 'overfit_controllers_are_well_formed']


def test_the_ceiling_parses_and_defaults_off():
    assert Stage(_stage(), 0).replay_tether['ceiling'] == 0.0
    st = Stage(_stage(replay_tether={'floor': -0.1, 'floor_rel': 0.15, 'ceiling': 0.5}), 0)
    assert st.replay_tether == {'floor': -0.1, 'floor_rel': 0.15, 'ceiling': 0.5}


def test_absent_or_null_blocks_are_off():
    st = Stage(_stage(replay_tether=None, twin_readout=None), 0)
    assert st.replay_tether is None and st.twin_readout is None
    spec = _stage()
    del spec['replay_tether'], spec['twin_readout']
    st = Stage(spec, 0)
    assert st.replay_tether is None and st.twin_readout is None
    assert ci.overfit_controller_problems(_cfg(spec, buffers={}, policy={'kind': 'sde'}, eval_period=0)) == []


def test_store_refresh_parses_null_is_off_and_the_clean_config_passes():
    st = Stage(_stage(store_refresh=dict(REFRESH)), 0)
    assert st.store_refresh == {**STORE_REFRESH_DEFAULTS, **REFRESH}
    assert ci.overfit_controller_problems(_cfg(_stage(store_refresh=dict(REFRESH)))) == []
    assert Stage(_stage(store_refresh=None), 0).store_refresh is None
    assert Stage(_stage(), 0).store_refresh is None
    assert ci.overfit_controller_problems(_cfg(_stage(store_refresh=None))) == []


@pytest.mark.parametrize('old', [{'sensor_rows': 4096}, {'target_rel': 0.1}, {'sensor_rows': 64, 'target_rel': 0.1}])
def test_store_refresh_keys_of_the_earlier_version_are_refused_by_name(old):
    with pytest.raises(ValueError, match='RETIRED.*twin_readout'):
        Stage(_stage(store_refresh={**REFRESH, **old}), 0)
    msgs = ci.overfit_controller_problems(_cfg(_stage(store_refresh={**REFRESH, **old})))
    assert any('RETIRED' in m for m in msgs), msgs


@pytest.mark.parametrize('over, match', [
    ({'replay_tether': {'floor': 0.1}}, 'must be <= 0'),
    ({'replay_tether': {'floor': 0.0, 'floor_rel': 0.1}}, 'floor_rel'),
    ({'replay_tether': {'floor': -0.1, 'floor_rel': -0.1}}, 'floor_rel'),
    ({'replay_tether': {'floor': -0.1, 'gap': 1}}, 'unknown keys'),
    ({'replay_tether': {'floor': -0.1, 'floor_rel': 0.15, 'ceiling': -0.5}}, 'ceiling'),
    ({'replay_tether': {'floor': -0.1, 'floor_rel': 0.0, 'ceiling': 0.5}}, 'ceiling'),
    ({'replay_tether': {'floor': -0.6, 'floor_rel': 0.15, 'ceiling': 0.5}}, 'ceiling'),
    ({'replay_tether': {'floor': -0.5, 'floor_rel': 0.15, 'ceiling': 0.5}}, 'ceiling'),
    ({'replay_tether': {'floor': True}}, 'finite number'),
    ({'replay_tether': [-0.1]}, 'mapping'),
    ({'replay_tether': TETHER, 'fwd_rollout_every': 1}, 'pinned at 1'),
    ({'fwd_rollout_every': 0}, 'fwd_rollout_every > 0'),
    ({'temperatures': [2.5, 5.0]}, 'temperatures'),
    ({'replay_tether': None, 'temperatures': [2.5, 5.0]}, 'twin_readout with temperatures'),
    ({'twin_readout': {'rows': 32}}, 'never arrive'),
    ({'twin_readout': {'rows': 63}}, 'never arrive'),
    ({'twin_readout': {'rows': 0}}, 'set it null'),
    ({'twin_readout': {}}, 'set it null'),
    ({'twin_readout': {'rows': 64.5}}, 'integer'),
    ({'twin_readout': {'rows': 64, 'n': 3}}, 'unknown keys'),
    ({'twin_readout': None, 'store_refresh': REFRESH}, 'set twin_readout'),
    ({'store_refresh': {**REFRESH, 'target': 0.0}}, 'target=0 must be > 0'),
    ({'store_refresh': {'n': 1.0, 'n_max': 10.0}}, 'target=0 must be > 0'),
    ({'store_refresh': {**REFRESH, 'target': -0.1}}, 'must be > 0'),
    ({'store_refresh': {**REFRESH, 'n': -1.0}}, 'n=-1 must be >= 0'),
    ({'store_refresh': {**REFRESH, 'n_max': 0.0}}, 'n_max=0 must be > 0'),
    ({'store_refresh': {**REFRESH, 'n': 5.0, 'n_max': 4.0}}, '>= n'),
    ({'store_refresh': {**REFRESH, 'gain': 2}}, 'unknown keys'),
    ({'store_refresh': [0.1]}, 'mapping'),
    ({'store_refresh': REFRESH, 'replay_tether': None, 'fwd_rollout_every': 0}, 'store_refresh pays'),
    ({'store_refresh': REFRESH, 'replay_tether': None, 'twin_readout': None, 'temperatures': [2.5, 5.0]},
     'store_refresh with temperatures'),
])
def test_stage_refuses(over, match):
    with pytest.raises(ValueError, match=match):
        Stage(_stage(**over), 0)
    assert any(match in m for m in ci.overfit_controller_problems(_cfg(_stage(**over))))


def test_twin_readout_needs_no_cadence():
    st = Stage(_stage(replay_tether=None, fwd_rollout_every=0, twin_readout={'rows': 64}), 0)
    assert st.twin_readout == {'rows': 64}


@pytest.mark.parametrize('stage_over, top, match', [
    ({}, {'buffers': {'store': {'enabled': False}}}, 'act on the row store'),
    ({}, {'policy': {'kind': 'sde'}}, 'act on the row store'),
    ({}, {'eval_period': 1000}, 'only at evaluations'),
    ({}, {'eval_period': 0}, 'only at evaluations'),
    ({'max_steps': None}, {'epochs': 100}, 'only at evaluations'),
    ({'replay_tether': None, 'twin_readout': {'rows': 64}}, {'eval_period': 0}, 'only at evaluations'),
    ({'train_mode': 'bwd'}, {}, 'train_mode fused'),
    ({'fracs': {'fwd': 0.0, 'bwd': 1.0, 'replay': 0.0}, 'twin_readout': None}, {}, 'needs fracs.replay > 0'),
    ({'fracs': {'fwd': 0.0, 'bwd': 0.0, 'replay': 1.0}, 'replay_tether': None}, {}, 'fracs.bwd > 0'),
    ({'bwd_sampling_mode': 'dataset', 'replay_tether': None}, {}, 'bwd_sampling_mode prior'),
    ({'replay_tether': None, 'store_refresh': REFRESH, 'train_mode': 'bwd'}, {}, 'store_refresh runs in the fused'),
    ({'replay_tether': None, 'store_refresh': REFRESH}, {'policy': {'kind': 'sde'}}, 'twin_readout and store_refresh '
                                                                                    'act on the row store'),
    ({'replay_tether': None, 'store_refresh': REFRESH}, {'eval_period': 0}, 'only at evaluations'),
])
def test_config_refuses(stage_over, top, match):
    msgs = ci.overfit_controller_problems(_cfg(_stage(**stage_over), **top))
    assert any(match in m for m in msgs), msgs


def test_the_twin_readout_alone_runs_outside_the_fused_step():
    assert ci.overfit_controller_problems(_cfg(_stage(replay_tether=None, train_mode='bwd'))) == []


def test_sensor_only_tether_is_accepted():
    sensor = _stage(replay_tether={'floor': 0.0}, twin_readout={'rows': 64})
    st = Stage(sensor, 0)
    assert st.replay_tether['floor'] == 0.0
    assert ci.overfit_controller_problems(_cfg(sensor)) == []


def test_a_stage_without_max_steps_runs_until_the_epochs_and_is_accepted():
    """max_steps null: the stage runs until the epochs are spent (the canonical mk_dev TB stages)."""
    spec = _stage(max_steps=None)
    assert ci.overfit_controller_problems(_cfg(spec)) == []
    assert ci.overfit_controller_problems(_cfg(spec, epochs=20000)) == []


def test_fracs_carried_from_an_earlier_stage_count():
    """protocol.Stage carries fracs across a stage that omits them: the pairing rules read the carried ones."""
    first = _stage(name='mle', replay_tether=None, twin_readout=None, fracs={'fwd': 0.0, 'bwd': 0.2, 'replay': 0.8})
    second = _stage(name='tb')
    del second['fracs']
    cfg = _cfg()
    cfg['protocols']['p']['stages'] = [first, second]
    assert ci.overfit_controller_problems(cfg) == []
    first['fracs'] = {'fwd': 0.0, 'bwd': 0.0, 'replay': 1.0}
    assert any('fracs.bwd > 0' in m for m in ci.overfit_controller_problems(cfg))


# ---- buffers.store.growth_per_step --------------------------------------------------------------------------------

def _growth(value, **store):
    cfg = _cfg()
    cfg['buffers']['store'].update(store)
    if value is not ...:
        cfg['buffers']['store']['growth_per_step'] = value
    return ci.growth_per_step_is_well_formed(cfg)


@pytest.mark.parametrize('value', [..., None, 0, 0.0, 100.0, 2])
def test_growth_per_step_absent_null_or_nonnegative_passes(value):
    assert _growth(value) == []
    assert ci.row_store_settings(_cfg())['growth_per_step'] is None


@pytest.mark.parametrize('value, store, match', [
    (-1.0, {}, 'finite number >= 0'),
    (float('nan'), {}, 'finite number >= 0'),
    (True, {}, 'finite number >= 0'),
    ('100', {}, 'finite number >= 0'),
    (100.0, {'enabled': False}, 'needs buffers.store.enabled true'),
    (100.0, {'growth_every': 2}, 'growth_every'),
])
def test_growth_per_step_refusals(value, store, match):
    v = _growth(value, **store)
    assert len(v) == 1 and v[0].severity == ci.ERROR and match in v[0].detail, v


def test_growth_per_step_off_the_nf_policy_is_refused():
    cfg = _cfg(policy={'kind': 'sde'})
    cfg['buffers']['store']['growth_per_step'] = 10.0
    assert any('model.kind nf' in v.detail for v in ci.growth_per_step_is_well_formed(cfg))
    assert any(v.rule == 'growth_per_step_is_well_formed' for v in ci.check(cfg))
