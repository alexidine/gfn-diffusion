"""stage.replay_tether and stage.store_refresh (overfit_control.py): the values protocol.Stage refuses, and the
pairings config_invariants.overfit_controller_problems refuses (which train.py::Modeller.init_row_store raises on). Each
refusal is a mutation of one clean store-route TB stage, which must stay clean.

    python -m pytest -q tests/config/test_overfit_controllers.py
"""
import copy

import pytest

from energy_sampling import config_invariants as ci
from energy_sampling.protocol import STORE_REFRESH_DEFAULTS, REPLAY_TETHER_DEFAULTS, Stage

pytestmark = pytest.mark.fast

TETHER = {'floor': -0.1, 'floor_rel': 0.1}
REFRESH = {'sensor_rows': 4096, 'n': 32.0, 'target': 1.0, 'target_rel': 1.0}


def _stage(**over):
    st = {'name': 'tb', 'train_mode': 'fused', 'bwd_sampling_mode': 'prior',
          'fracs': {'fwd': 0.0, 'bwd': 0.2, 'replay': 0.8}, 'fwd_rollout_every': 20, 'max_steps': 1000,
          'replay_tether': dict(TETHER), 'store_refresh': dict(REFRESH)}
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
    assert st.store_refresh == {**STORE_REFRESH_DEFAULTS, **REFRESH}
    assert ci.overfit_controller_problems(_cfg()) == []
    assert not [v for v in ci.check(_cfg()) if v.rule == 'overfit_controllers_are_well_formed']


def test_absent_or_null_blocks_are_off():
    st = Stage(_stage(replay_tether=None, store_refresh=None), 0)
    assert st.replay_tether is None and st.store_refresh is None
    spec = _stage()
    del spec['replay_tether'], spec['store_refresh']
    st = Stage(spec, 0)
    assert st.replay_tether is None and st.store_refresh is None
    assert ci.overfit_controller_problems(_cfg(spec, buffers={}, policy={'kind': 'sde'}, eval_period=0)) == []


@pytest.mark.parametrize('over, match', [
    ({'replay_tether': {'floor': 0.1}}, 'must be <= 0'),
    ({'replay_tether': {'floor': 0.0, 'floor_rel': 0.1}}, 'floor_rel'),
    ({'replay_tether': {'floor': -0.1, 'floor_rel': -0.1}}, 'floor_rel'),
    ({'replay_tether': {'floor': -0.1, 'gap': 1}}, 'unknown keys'),
    ({'replay_tether': {'floor': True}}, 'finite number'),
    ({'replay_tether': [-0.1]}, 'mapping'),
    ({'replay_tether': TETHER, 'fwd_rollout_every': 1}, 'pinned at 1'),
    ({'fwd_rollout_every': 0}, 'fwd_rollout_every > 0'),
    ({'temperatures': [2.5, 5.0]}, 'temperatures'),
    ({'store_refresh': {'n': -1.0}}, '>= 0'),
    ({'store_refresh': {'sensor_rows': 32, 'target': 1.0}}, 'sensor_rows >= 64'),
    ({'store_refresh': {'sensor_rows': 32}}, 'never arrive'),
    ({'store_refresh': {'sensor_rows': 64, 'target_rel': 1.0}}, 'needs target > 0'),
    ({'store_refresh': {'n': 4.0, 'n_max': 10}}, 'n_max bounds'),
    ({'store_refresh': {'sensor_rows': 64.5}}, 'integer'),
    ({'store_refresh': {}}, 'does nothing'),
])
def test_stage_refuses(over, match):
    with pytest.raises(ValueError, match=match):
        Stage(_stage(**over), 0)
    assert any(match in m for m in ci.overfit_controller_problems(_cfg(_stage(**over))))


@pytest.mark.parametrize('stage_over, top, match', [
    ({}, {'buffers': {'store': {'enabled': False}}}, 'act on the row store'),
    ({}, {'policy': {'kind': 'sde'}}, 'act on the row store'),
    ({}, {'eval_period': 1000}, 'move only at evaluations'),
    ({}, {'eval_period': 0}, 'move only at evaluations'),
    ({'max_steps': None}, {'epochs': 100}, 'move only at evaluations'),
    ({'train_mode': 'bwd'}, {}, 'train_mode fused'),
    ({'fracs': {'fwd': 0.0, 'bwd': 1.0, 'replay': 0.0}, 'store_refresh': None}, {}, 'needs fracs.replay > 0'),
    ({'fracs': {'fwd': 0.0, 'bwd': 0.0, 'replay': 1.0}, 'replay_tether': None}, {}, 'fracs.bwd > 0'),
    ({'bwd_sampling_mode': 'dataset', 'replay_tether': None}, {}, 'bwd_sampling_mode prior'),
])
def test_config_refuses(stage_over, top, match):
    msgs = ci.overfit_controller_problems(_cfg(_stage(**stage_over), **top))
    assert any(match in m for m in msgs), msgs


def test_sensor_only_blocks_are_accepted():
    sensor = _stage(replay_tether={'floor': 0.0}, store_refresh={'sensor_rows': 4096})
    st = Stage(sensor, 0)
    assert st.replay_tether['floor'] == 0.0 and st.store_refresh['target'] == 0.0
    assert ci.overfit_controller_problems(_cfg(sensor)) == []


def test_a_stage_without_max_steps_runs_until_the_epochs_and_is_accepted():
    """max_steps null: the stage runs until the epochs are spent (the canonical mk_dev TB stages)."""
    spec = _stage(max_steps=None)
    assert ci.overfit_controller_problems(_cfg(spec)) == []
    assert ci.overfit_controller_problems(_cfg(spec, epochs=20000)) == []


def test_fracs_carried_from_an_earlier_stage_count():
    """protocol.Stage carries fracs across a stage that omits them: the pairing rules read the carried ones."""
    first = _stage(name='mle', replay_tether=None, store_refresh=None, fracs={'fwd': 0.0, 'bwd': 0.2, 'replay': 0.8})
    second = _stage(name='tb')
    del second['fracs']
    cfg = _cfg()
    cfg['protocols']['p']['stages'] = [first, second]
    assert ci.overfit_controller_problems(cfg) == []
    first['fracs'] = {'fwd': 0.0, 'bwd': 0.0, 'replay': 1.0}
    assert any('fracs.bwd > 0' in m for m in ci.overfit_controller_problems(cfg))
