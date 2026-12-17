"""optimizer: schedule_free -- schedulefree_adamw.AdamWScheduleFree (vendored, facebookresearch/schedule_free 1.4.1)
through the real Modeller.init_schedulers_optimizers, the eval swap (utils.schedule_free_at_average, through
Modeller.eval_weights) and Checkpointer (stub modeller of test_nf_checkpoint).

  * the factory builds AdamWScheduleFree, in train mode, on fwd / bwd / replay / fused and torch Adam on flow;
  * the eval swap puts x = (y - (1 - b1) z) / b1 in the parameters and gives back y bit for bit, nested uses
    included;
  * a checkpoint holds x while the live run keeps y; load_full restores y and the optimizer state, and the restored
    run continues the saved one; the divergence rewind (load_model_only with its optimizers) restores the same
    state; load_model_only without the optimizers is refused; a weights-only load starts from x;
  * a stage rebuild makes the outgoing x the live weights;
  * an Adam checkpoint is not loaded into a schedule_free run, nor the reverse;
  * the external LR ramp sets the average's weights: weight_sum = sum of (running max of lr)^2;
  * ema_decay, L2 weight decay and a fused stage are refused (factory and config rule).

    python -m pytest -q tests/infra/test_schedule_free_optimizer.py
"""
import types

import pytest
import torch

from energy_sampling import config_invariants as ci
from energy_sampling.schedulefree_adamw import AdamWScheduleFree
from energy_sampling.tests.infra.test_nf_checkpoint import _modeller, _rows
from energy_sampling.train import Modeller
from energy_sampling.utils import schedule_free_at_average
from models.nf_policy import build_policy

pytestmark = pytest.mark.fast

POLICY = ('fwd', 'bwd', 'replay', 'fused')
SF = dict(optimizer='schedule_free')


def _stub(tmp_path, **cfg):
    m = _modeller(tmp_path, conditional=True)
    for k, v in {**SF, **cfg}.items():
        setattr(m.args, k, v)
    for name in ('eval_weights', 'eval_average_kind'):
        setattr(m, name, types.MethodType(getattr(Modeller, name), m))
    return m


def _built(tmp_path, **cfg):
    m = _stub(tmp_path, **cfg)
    m.gfn_config = m._build_gfn_config()
    torch.manual_seed(0)
    m.gfn_model = build_policy(m.gfn_config)
    m.ema_model = m.gfn_model
    m.init_schedulers_optimizers()
    return m


def _bwd_steps(m, n, seed=2):
    """The MLE stage's step pattern (train_mode bwd: optimizers bwd and flow)."""
    x, c = _rows(True, seed=seed)
    for _ in range(n):
        for opt in m.optimizers.values():
            opt.zero_grad(set_to_none=True)
        _, log_pfs, _, log_flow = m.gfn_model.get_traj_bwd(x, None, c, None)
        (-log_pfs.mean() + (log_flow[:, 0] - 1.0).pow(2).mean()).backward()
        m.optimizers['bwd'].step()
        m.optimizers['flow'].step()


def _has_state(opt):
    """Any per-parameter state (upstream's train()/eval() touch self.state[p], leaving empty entries)."""
    return any(st for st in opt.state.values())


def _params(m):
    return [p.detach().clone() for p in m.gfn_model.parameters()]


def _x_of(m):
    """x per parameter from the bwd optimizer's state; the head (no z) stays where it is."""
    opt = m.optimizers['bwd']
    b1 = opt.param_groups[0]['betas'][0]
    return [((p - (1 - b1) * opt.state[p]['z']) / b1).detach() if 'z' in opt.state.get(p, {}) else p.detach().clone()
            for p in m.gfn_model.parameters()]


def _close(a, b, tol=1e-6):
    for x, y in zip(a, b):
        assert torch.allclose(x, y, rtol=tol, atol=tol), (x - y).abs().max()


def _equal(a, b):
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_the_factory_builds_schedule_free_on_the_policy_and_adam_on_the_head(tmp_path, capsys):
    m = _built(tmp_path)
    assert 'AdamWScheduleFree on the policy groups' in capsys.readouterr().out
    for name in POLICY:
        assert type(m.optimizers[name]).__name__ == 'AdamWScheduleFree', name
        assert all(g['train_mode'] and g['warmup_steps'] == 0 and g['weight_lr_power'] == 2.0
                   for g in m.optimizers[name].param_groups)
    assert type(m.optimizers['flow']) is torch.optim.Adam
    assert m.eval_average_kind() == 'schedule_free'
    _bwd_steps(m, 3)
    stepped = [k for k, o in m.optimizers.items() if _has_state(o)]
    assert stepped == ['bwd', 'flow'], stepped


def test_the_eval_swap_reads_x_and_restores_y_exactly(tmp_path):
    m = _built(tmp_path)
    _bwd_steps(m, 4)
    y, x = _params(m), _x_of(m)
    assert any(not torch.allclose(a, b) for a, b in zip(x, y)), 'x and y differ after steps'
    with m.eval_weights():
        _close(_params(m), x)
        assert not m.optimizers['bwd'].param_groups[0]['train_mode']
        with schedule_free_at_average(m):   # nested (a save inside an evaluation): no further move
            _close(_params(m), x)
        _close(_params(m), x)
    _equal(_params(m), y)
    assert all(g['train_mode'] for o in m.optimizers.values() if isinstance(o, AdamWScheduleFree)
               for g in o.param_groups)
    with pytest.raises(RuntimeError, match='boom'):
        with m.eval_weights():
            raise RuntimeError('boom')
    _equal(_params(m), y)
    _bwd_steps(m, 1)   # step() refuses eval mode: the swap left train mode on


def test_a_checkpoint_holds_x_and_load_full_restores_y_and_continues_the_run(tmp_path):
    saved = _built(tmp_path)
    _bwd_steps(saved, 3)
    saved.step_ind = 3
    y, x = _params(saved), _x_of(saved)
    saved.checkpointer.save('running')
    _equal(_params(saved), y)   # the save gave the live run its y back, bit for bit
    path = saved.checkpointer.path_for('running')
    ck = torch.load(path, weights_only=False)
    _close([ck['model_train'][n] for n, _ in saved.gfn_model.named_parameters()], x)
    assert ck['optimizers']['bwd']['param_groups'][0]['train_mode'] is False

    m = _stub(tmp_path)
    m.checkpointer.load_full(path)
    _close(_params(m), y)
    want, got = saved.optimizers['bwd'].state_dict(), m.optimizers['bwd'].state_dict()
    assert want['state'].keys() == got['state'].keys()
    for i, e in want['state'].items():
        for k, v in e.items():
            assert torch.equal(v, got['state'][i][k]), (i, k)
    for gw, gg in zip(want['param_groups'], got['param_groups']):
        assert {k: v for k, v in gw.items() if k != 'params'} == {k: v for k, v in gg.items() if k != 'params'}
    _bwd_steps(saved, 2)
    _bwd_steps(m, 2)
    _close(_params(saved), _params(m), tol=1e-5)
    _close(_x_of(saved), _x_of(m), tol=1e-5)


def test_the_divergence_rewind_restores_weights_and_optimizer_state(tmp_path):
    m = _built(tmp_path)
    _bwd_steps(m, 3)
    y, k = _params(m), m.optimizers['bwd'].param_groups[0]['k']
    m.checkpointer.save('running')
    path = m.checkpointer.path_for('running')
    _bwd_steps(m, 3, seed=7)
    with pytest.raises(ValueError, match='load_optimizers=True'):
        m.checkpointer.load_model_only(path)
    m.checkpointer.load_model_only(path, load_optimizers=True)   # train.py::Modeller.fire_loss_spike's call
    _close(_params(m), y)
    assert m.optimizers['bwd'].param_groups[0]['k'] == k and m.optimizers['bwd'].param_groups[0]['train_mode']


def test_a_weights_only_load_starts_from_x(tmp_path):
    saved = _built(tmp_path)
    _bwd_steps(saved, 3)
    x = _x_of(saved)
    saved.checkpointer.save('running')
    m = _stub(tmp_path)
    m.checkpointer.load_weights_only(saved.checkpointer.path_for('running'))
    m.init_schedulers_optimizers()
    _close(_params(m), x)
    assert not any(_has_state(o) for o in m.optimizers.values())


def test_a_stage_rebuild_makes_the_outgoing_average_the_live_weights(tmp_path, capsys):
    m = _built(tmp_path)
    _bwd_steps(m, 3)
    x = _x_of(m)
    capsys.readouterr()
    m.init_schedulers_optimizers()   # protocol.StageProtocol.advance's rebuild
    assert 'the live weights are now the outgoing average x' in capsys.readouterr().out
    _close(_params(m), x)
    assert not any(_has_state(o) for o in m.optimizers.values())
    _bwd_steps(m, 1)


def test_an_adam_checkpoint_is_not_loaded_into_schedule_free_nor_the_reverse(tmp_path, capsys):
    adam = _built(tmp_path, optimizer='adam')
    _bwd_steps(adam, 2)
    adam.checkpointer.save('running')
    path = adam.checkpointer.path_for('running')
    capsys.readouterr()
    m = _stub(tmp_path)
    m.checkpointer.load_full(path)
    assert "holds non-schedule-free state and this run's optimizer is AdamWScheduleFree" in capsys.readouterr().out
    assert not any(_has_state(m.optimizers[k]) for k in POLICY)

    sf = _built(tmp_path)
    _bwd_steps(sf, 2)
    sf.checkpointer.save('running')
    a = _stub(tmp_path, optimizer='adam')
    a.checkpointer.load_full(path)
    assert "holds schedule-free state and this run's optimizer is Adam" in capsys.readouterr().out
    assert not any(_has_state(a.optimizers[k]) for k in POLICY)


def test_the_external_ramp_sets_the_averaging_weights(tmp_path):
    """No internal warmup: the LR controller's ramp writes group['lr'] and the average weights step t by
    (max lr so far)^2 (weight_lr_power 2, r 0)."""
    m = _built(tmp_path)
    opt = m.optimizers['bwd']
    lrs = [1e-4, 2e-4, 4e-4, 8e-4, 8e-4, 4e-4]
    want, top = 0.0, 0.0
    for lr in lrs:
        for g in opt.param_groups:
            g['lr'] = lr
        _bwd_steps(m, 1)
        top = max(top, lr)
        want += top ** 2
    for g in opt.param_groups:
        assert g['k'] == len(lrs) and g['lr_max'] == 8e-4 and g['weight_sum'] == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize('cfg, match', [
    ({'ema_decay': 0.999}, 'set ema_decay null'),
    ({'use_weight_decay': True, 'weight_decay': 0.1}, 'no L2 weight decay'),
    ({'soap': {'precondition_frequency': 10}}, 'read by nothing'),
])
def test_the_factory_refuses(tmp_path, cfg, match):
    with pytest.raises(ValueError, match=match):
        _built(tmp_path, **cfg)


def _cfg(**over):
    base = {'optimizer': 'schedule_free', 'model': {'kind': 'nf'},
            'protocol': 'p', 'protocols': {'p': {'stages': [{'name': 'train_prior', 'train_mode': 'bwd'}]}}}
    base.update(over)
    return base


@pytest.mark.parametrize('cfg, bad', [
    (_cfg(), False),
    (_cfg(use_weight_decay=True, weight_decay=0.1, weight_decay_kind='decoupled'), False),
    (_cfg(ema_decay=0.999), True),
    (_cfg(use_weight_decay=True, weight_decay=0.1), True),
    (_cfg(model={'kind': 'sde'}), True),
    (_cfg(energy_function='conformer_torsions'), True),
    (_cfg(protocols={'p': {'stages': [{'name': 'train_prior', 'train_mode': 'bwd'}, {'name': 'tb'}]}}), True),
    (_cfg(protocols={'p': {'stages': [{'name': 'tb', 'train_mode': 'fused'}]}}), True),
    (_cfg(soap={'refresh': 'eigh'}), True),
])
def test_config_rule(cfg, bad):
    assert bool(ci.optimizer_is_well_formed(cfg)) is bad, ci.optimizer_is_well_formed(cfg)
