"""optimizer: soap -- soap_optim.SOAP against the toy ladder's SOAP, and through the real
Modeller.init_schedulers_optimizers, LRController._apply_lrs and Checkpointer (stub modeller of test_nf_checkpoint).

  * SOAP steps equal the toy's (analysis/toy_ladder/soap.py::SOAP, imported by path) bit for bit, on one group, for
    both refresh methods, with and without 1-D preconditioning, with a side above max_precond_dim;
  * several groups and a precondition-False group: the SOAP groups match the toy over their union, the plain group
    matches torch Adam bit for bit;
  * param_group['lr'] is read at every step;
  * state_dict / load_state_dict continue a run bit for bit (a late-starting parameter included); an Adam state is
    refused; a load keeps the constructed SOAP settings and prints the saved ones that differ;
  * a step with gradients on the plain (Z head) group only leaves every SOAP batch untouched, directly and through
    the built fused optimizer;
  * the factory builds SOAP on fwd / bwd / replay / fused with the Z head as fused's last, plain group (Adam betas,
    lr_flow) and torch Adam on flow; the LR controller scales the policy groups and pins the head; optimizer adam and
    an absent key build the same torch Adam path; invalid settings raise;
  * a checkpoint written under soap restores the SOAP state through Checkpointer.load_full; an Adam run refuses it;
  * the config rule config_invariants.optimizer_is_well_formed.

    python -m pytest -q tests/infra/test_soap_optimizer.py
"""
import copy
import importlib.util
import io
from pathlib import Path

import pytest
import torch

from energy_sampling import config_invariants as ci
from energy_sampling.controller import LRController
from energy_sampling.soap_optim import SOAP
from energy_sampling.tests.infra.test_nf_checkpoint import _modeller, _rows
from models.nf_policy import build_policy

pytestmark = pytest.mark.fast

_TOY = Path(__file__).resolve().parents[2] / 'analysis' / 'toy_ladder' / 'soap.py'


def _toy():
    spec = importlib.util.spec_from_file_location('toy_ladder_soap', _TOY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _params(seed=0):
    """Two linear layers, a layer norm and a 3-D tensor: 2-D, 1-D and higher-rank views, two shared shapes."""
    g = torch.Generator().manual_seed(seed)
    shapes = [(5, 6), (5,), (5, 6), (5,), (3, 5), (3,), (4, 3, 2), (7,)]
    return [torch.nn.Parameter(torch.randn(*s, generator=g)) for s in shapes]


def _grads(params, seed, skip=()):
    g = torch.Generator().manual_seed(seed)
    for i, p in enumerate(params):
        p.grad = None if i in skip else torch.randn(p.shape, generator=g)


def _equal(a, b):
    for x, y in zip(a, b):
        assert torch.equal(x.detach(), y.detach())


@pytest.mark.parametrize('kw', [
    dict(refresh='qr', precondition_1d=False, precondition_frequency=2),
    dict(refresh='eigh', precondition_1d=True, precondition_frequency=3),
    dict(refresh='qr', precondition_1d=True, precondition_frequency=2, max_precond_dim=5),
])
def test_steps_equal_the_toy_soap(kw):
    toy = _toy()
    a, b = _params(), _params()
    oa = toy.SOAP(a, lr=1e-2, betas=(0.95, 0.95), eps=1e-8, **kw)
    ob = SOAP(b, lr=1e-2, betas=(0.95, 0.95), eps=1e-8, **kw)
    for s in range(7):
        _grads(a, s)
        _grads(b, s)
        oa.step()
        ob.step()
    _equal(a, b)
    assert not all(torch.equal(x, y) for x, y in zip(a, _params())), 'the parameters moved'


def test_groups_match_the_toy_over_their_union_and_the_plain_group_is_torch_adam():
    toy = _toy()
    a, b = _params(), _params()
    head_a, head_b = torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))
    kw = dict(refresh='qr', precondition_1d=False, precondition_frequency=2)
    oa = toy.SOAP(a, lr=1e-2, **kw)
    ha = torch.optim.Adam([head_a], lr=5e-2)
    ob = SOAP([{'params': b[:4]}, {'params': b[4:]},
               {'params': [head_b], 'lr': 5e-2, 'precondition': False}], lr=1e-2, **kw)
    assert ob.param_groups[-1]['betas'] == (0.9, 0.999)   # Adam's default, not SOAP's
    for s in range(6):
        _grads(a + [head_a], s)
        _grads(b + [head_b], s)
        oa.step()
        ha.step()
        ob.step()
    for x, y in zip(a, b):
        torch.testing.assert_close(x.detach(), y.detach(), rtol=1e-6, atol=1e-7)
    assert torch.equal(head_a.detach(), head_b.detach())


def test_the_learning_rate_is_read_at_every_step():
    p = _params()
    head = torch.nn.Parameter(torch.ones(1))
    opt = SOAP([{'params': p}, {'params': [head], 'lr': 1e-2, 'precondition': False}], lr=1e-2)
    _grads(p + [head], 0)
    opt.step()                                    # SOAP's first call: statistics only
    for g in opt.param_groups:
        g['lr'] = 0.0
    before = [x.detach().clone() for x in p + [head]]
    _grads(p + [head], 1)
    opt.step()
    _equal(before, p + [head])
    for g in opt.param_groups:
        g['lr'] = 1e-2
    _grads(p + [head], 2)
    opt.step()
    assert all(not torch.equal(x, y) for x, y in zip(before, p + [head]))


def _build(params, head):
    return SOAP([{'params': params[:4]}, {'params': params[4:]},
                 {'params': [head], 'lr': 5e-2, 'precondition': False}],
                lr=1e-2, refresh='qr', precondition_1d=False, precondition_frequency=2)


def test_state_dict_continues_the_run_bit_for_bit():
    p, head = _params(), torch.nn.Parameter(torch.zeros(1))
    opt = _build(p, head)
    for s in range(3):   # parameter 6 has no gradient at the first step: it starts its own batch at step 2
        _grads(p + [head], s, skip=(6,) if s == 0 else ())
        opt.step()
    assert not torch.equal(p[6].detach(), _params()[6])
    buf = io.BytesIO()
    torch.save(opt.state_dict(), buf)
    q = [torch.nn.Parameter(x.detach().clone()) for x in p]
    head_q = torch.nn.Parameter(head.detach().clone())
    opt_q = _build(q, head_q)
    buf.seek(0)
    opt_q.load_state_dict(torch.load(buf, weights_only=False))
    assert len(opt_q.batches) == len(opt.batches)
    for s in range(3, 8):
        _grads(p + [head], s)
        _grads(q + [head_q], s)
        opt.step()
        opt_q.step()
    _equal(p + [head], q + [head_q])


def test_state_dict_is_copied_to_the_cpu():
    """The per-parameter slices are CPU copies, not clones on the parameter's device: a clone of every slice doubled
    the state on the GPU at each checkpoint save (2026-12-12: an OOM under cuda_memory_fraction 0.4)."""
    p, head = _params(), torch.nn.Parameter(torch.zeros(1))
    opt = _build(p, head)
    _grads(p + [head], 0)
    opt.step()
    sd = opt.state_dict()
    soap = [e for e in sd['state'].values() if 'soap_step' in e]
    assert soap and all(t.device.type == 'cpu' for e in soap for t in e.values() if torch.is_tensor(t))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
def test_a_cpu_state_of_a_gpu_run_continues_it_bit_for_bit():
    dev = torch.device('cuda')
    p = [torch.nn.Parameter(x.detach().to(dev)) for x in _params()]
    head = torch.nn.Parameter(torch.zeros(1, device=dev))

    def grads(params, seed):
        g = torch.Generator().manual_seed(seed)
        for x in params:
            x.grad = torch.randn(x.shape, generator=g).to(dev)
    opt = _build(p, head)
    for s in range(3):
        grads(p + [head], s)
        opt.step()
    buf = io.BytesIO()
    torch.save(opt.state_dict(), buf)
    q = [torch.nn.Parameter(x.detach().clone()) for x in p]
    head_q = torch.nn.Parameter(head.detach().clone())
    opt_q = _build(q, head_q)
    buf.seek(0)
    opt_q.load_state_dict(torch.load(buf, weights_only=False))
    assert all(G['exp_avg'].device.type == 'cuda' for G in opt_q.batches)
    for s in range(3, 8):
        grads(p + [head], s)
        grads(q + [head_q], s)
        opt.step()
        opt_q.step()
    _equal(p + [head], q + [head_q])


def test_an_adam_state_is_refused():
    p = _params()
    adam = torch.optim.Adam(p, lr=1e-2)
    _grads(p, 0)
    adam.step()
    with pytest.raises(ValueError, match='not a SOAP state'):
        SOAP(p, lr=1e-2).load_state_dict(adam.state_dict())


def _batch_state(opt):
    return [(G['t'], [G[k].clone() if G[k] is not None else None
                      for k in ('exp_avg', 'exp_avg_sq', 'L', 'R', 'QL', 'QR')]) for G in opt.batches]


def test_a_head_only_step_leaves_the_policy_and_its_clocks_unchanged():
    """A step where only the plain (Z head) group has gradients -- train.py's z_calibration steps on
    optimizers['fused'] -- moves the head and leaves every SOAP batch as it was: parameters, clock, moments and
    statistics (torch Adam's grad=None rule, batch-wise)."""
    p, head = _params(), torch.nn.Parameter(torch.zeros(1))
    opt = _build(p, head)
    for s in range(5):
        _grads(p + [head], s)
        opt.step()
    before, state = [x.detach().clone() for x in p], _batch_state(opt)
    assert state and all(t > 0 for t, _ in state)
    head_before = head.detach().clone()
    _grads(p + [head], 5, skip=range(len(p)))
    opt.step()
    _equal(before, p)
    for (t0, xs0), (t1, xs1) in zip(state, _batch_state(opt)):
        assert t0 == t1
        _equal([x for x in xs0 if x is not None], [x for x in xs1 if x is not None])
    assert not torch.equal(head_before, head.detach())


def test_a_load_keeps_this_runs_soap_settings(capsys):
    """torch's load would replace the group settings with the saved ones; SOAP keeps its own (the run's soap
    block) and prints each saved value that differs."""
    p = _params()
    saved = SOAP(p, lr=1e-2, betas=(0.9, 0.99), refresh='eigh', precondition_frequency=2)
    for s in range(3):
        _grads(p, s)
        saved.step()
    q = [torch.nn.Parameter(x.detach().clone()) for x in p]
    live = SOAP(q, lr=1e-2, betas=[0.95, 0.95], refresh='qr', precondition_frequency=50)
    capsys.readouterr()
    live.load_state_dict(copy.deepcopy(saved.state_dict()))
    g = live.param_groups[0]
    assert (g['precondition_frequency'], g['refresh'], tuple(g['betas'])) == (50, 'qr', (0.95, 0.95))
    out = capsys.readouterr().out
    assert 'precondition_frequency 2 -> 50' in out and "refresh 'eigh' -> 'qr'" in out and 'betas' in out
    same = SOAP([torch.nn.Parameter(x.detach().clone()) for x in p], lr=1e-2, betas=(0.9, 0.99), refresh='eigh',
                precondition_frequency=2)
    same.load_state_dict(copy.deepcopy(saved.state_dict()))
    assert 'SOAP load' not in capsys.readouterr().out


# -- through the trainer ---------------------------------------------------------------------------------------------

POLICY = ('fwd', 'bwd', 'replay', 'fused')


def _built(tmp_path, **cfg):
    m = _modeller(tmp_path, conditional=True)
    for k, v in cfg.items():
        setattr(m.args, k, v)
    m.gfn_config = m._build_gfn_config()
    torch.manual_seed(0)
    m.gfn_model = build_policy(m.gfn_config)
    m.ema_model = m.gfn_model
    m.init_schedulers_optimizers()
    return m


def _fused_steps(m, n):
    x, c = _rows(True, seed=2)
    for _ in range(n):
        for opt in m.optimizers.values():
            opt.zero_grad(set_to_none=True)
        _, log_pfs, _, log_flow = m.gfn_model.get_traj_bwd(x, None, c, None)
        (-log_pfs.mean() + (log_flow[:, 0] - 1.0).pow(2).mean()).backward()
        m.optimizers['fused'].step()


def test_soap_on_the_policy_groups_adam_on_the_z_head(tmp_path, capsys):
    m = _built(tmp_path, optimizer='soap')
    assert 'SOAP on the policy groups' in capsys.readouterr().out
    flow = {id(p) for p in m.gfn_model.flow_model.parameters()}
    for name in POLICY:
        opt = m.optimizers[name]
        assert type(opt).__name__ == 'SOAP', name
        groups = opt.param_groups[:-1] if name == 'fused' else opt.param_groups
        for g in groups:
            assert g['precondition'] is True and not any(id(p) in flow for p in g['params'])
            assert (g['precondition_frequency'], g['refresh'], g['precondition_1d'], g['betas'], g['eps'],
                    g['max_precond_dim']) == (50, 'qr', False, (0.95, 0.95), 1e-8, 2048)
            assert g['lr'] == {'fwd': 1e-3, 'bwd': 1e-3, 'replay': 1e-3, 'fused': 1e-3}[name]
    head = m.optimizers['fused'].param_groups[-1]
    assert head['precondition'] is False and {id(p) for p in head['params']} == flow
    assert head['betas'] == (0.9, 0.999) and head['lr'] == m.args.lr_flow
    assert type(m.optimizers['flow']) is torch.optim.Adam


def test_a_z_only_step_on_fused_moves_only_the_head(tmp_path):
    """The z_calibration steps' gradient pattern (flow_model only) through the built fused optimizer."""
    m = _built(tmp_path, optimizer='soap')
    _fused_steps(m, 3)
    opt = m.optimizers['fused']
    for o in m.optimizers.values():
        o.zero_grad(set_to_none=True)
    flow = list(m.gfn_model.flow_model.parameters())
    flow_ids = {id(p) for p in flow}
    policy = [p for p in m.gfn_model.parameters() if id(p) not in flow_ids]
    before, state = [p.detach().clone() for p in policy], _batch_state(opt)
    assert state and all(t > 0 for t, _ in state), 'the policy batches are built and stepping'
    flow_before = [p.detach().clone() for p in flow]
    for p in flow:
        p.grad = torch.ones_like(p)
    opt.step()
    _equal(before, policy)
    assert [t for t, _ in state] == [t for t, _ in _batch_state(opt)]
    assert any(not torch.equal(a, b.detach()) for a, b in zip(flow_before, flow))


def test_the_lr_controller_scales_the_policy_groups_and_pins_the_head(tmp_path):
    m = _built(tmp_path, optimizer='soap', lr_servo_managed=['lr_fused'], min_lr=0.0)
    ctl = LRController.__new__(LRController)
    ctl.modeller = m
    ctl._apply_lrs({'scale': 0.25})
    fused = m.optimizers['fused'].param_groups
    assert all(g['lr'] == 0.25 * m.args.lr_fused for g in fused[:-1])
    assert fused[-1]['lr'] == m.args.lr_flow
    before = [p.detach().clone() for p in m.gfn_model.parameters()]
    _fused_steps(m, 3)
    assert any(not torch.equal(a, p) for a, p in zip(before, m.gfn_model.parameters()))


def test_optimizer_adam_and_an_absent_key_are_the_same_torch_adam(tmp_path):
    runs = []
    for cfg in ({}, {'optimizer': 'adam'}):
        m = _built(tmp_path, **cfg)
        assert all(type(m.optimizers[k]) is torch.optim.Adam for k in POLICY + ('flow',))
        assert all('precondition' not in g for g in m.optimizers['fused'].param_groups)
        _fused_steps(m, 2)
        runs.append([p.detach().clone() for p in m.gfn_model.parameters()])
    _equal(*runs)


@pytest.mark.parametrize('cfg, match', [
    ({'optimizer': 'sgd'}, 'optimizer must be one of'),
    ({'optimizer': 'soap', 'use_weight_decay': True, 'weight_decay': 0.1}, 'no L2 weight decay'),
    ({'optimizer': 'soap', 'soap': {'refresh': 'power'}}, 'soap.refresh'),
    ({'optimizer': 'soap', 'soap': {'frequency': 10}}, 'unknown keys'),
    ({'soap': {'precondition_frequency': 10}}, 'read by nothing'),
])
def test_invalid_settings_raise(tmp_path, cfg, match):
    with pytest.raises(ValueError, match=match):
        _built(tmp_path, **cfg)


def test_soap_takes_decoupled_weight_decay_on_the_policy_only(tmp_path):
    m = _built(tmp_path, optimizer='soap', use_weight_decay=True, weight_decay=0.05, weight_decay_kind='decoupled')
    fused = m.optimizers['fused'].param_groups
    assert all(g['weight_decay'] == 0.05 for g in fused[:-1]) and fused[-1]['weight_decay'] == 0.0


def test_a_soap_checkpoint_round_trips_and_an_adam_run_refuses_it(tmp_path, capsys):
    saved = _built(tmp_path, optimizer='soap')
    _fused_steps(saved, 3)
    saved.step_ind = 3
    saved.checkpointer.save('running')
    path = saved.checkpointer.path_for('running')

    m = _modeller(tmp_path, conditional=True)
    m.args.optimizer = 'soap'
    m.checkpointer.load_full(path)
    want, got = saved.optimizers['fused'].state_dict(), m.optimizers['fused'].state_dict()
    assert want['state'].keys() == got['state'].keys() and len(m.optimizers['fused'].batches) > 0
    for i, e in want['state'].items():
        for k, v in e.items():
            assert (torch.equal(v, got['state'][i][k]) if torch.is_tensor(v) else v == got['state'][i][k]), (i, k)
    _fused_steps(saved, 2)
    _fused_steps(m, 2)
    _equal(list(saved.gfn_model.parameters()), list(m.gfn_model.parameters()))

    capsys.readouterr()
    a = _modeller(tmp_path, conditional=True)
    a.checkpointer.load_full(path)
    out = capsys.readouterr().out
    assert "the checkpoint holds SOAP state and this run's optimizer is Adam" in out
    assert not any(a.optimizers[k].state for k in POLICY)


@pytest.mark.parametrize('cfg, bad', [
    ({}, False),
    ({'optimizer': 'adam'}, False),
    ({'optimizer': 'soap'}, False),
    ({'optimizer': 'soap', 'soap': {'precondition_frequency': 10, 'refresh': 'eigh', 'precondition_1d': True,
                                    'betas': [0.9, 0.99], 'eps': 1e-7, 'max_precond_dim': 1024}}, False),
    ({'optimizer': 'soap', 'use_weight_decay': True, 'weight_decay': 0.1, 'weight_decay_kind': 'decoupled'}, False),
    ({'optimizer': 'soap', 'use_weight_decay': True, 'weight_decay': 0.1}, True),
    ({'optimizer': 'soap', 'energy_function': 'conformer_torsions'}, True),
    ({'optimizer': 'Soap'}, True),
    ({'optimizer': None}, True),
    ({'optimizer': 'soap', 'soap': {'betas': [0.95]}}, True),
    ({'optimizer': 'soap', 'soap': {'precondition_1d': 0}}, True),
    ({'optimizer': 'soap', 'soap': {'precondition_frequency': 0}}, True),
    ({'optimizer': 'soap', 'soap': {'eps': 0}}, True),
    ({'optimizer': 'soap', 'soap': {'shampoo_beta': 0.9}}, True),
    ({'optimizer': 'soap', 'soap': [1]}, True),
    ({'soap': {'refresh': 'qr'}}, False),      # at its default: not inert
    ({'soap': {'refresh': 'eigh'}}, True),     # away from its default under adam: inert
])
def test_config_rule(cfg, bad):
    assert bool(ci.optimizer_is_well_formed(cfg)) is bad
