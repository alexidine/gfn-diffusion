"""The weight average on model.kind nf (`ema_decay`; utils.WeightAverage), the toy ladder's weight averaging
(analysis/toy_ladder/run.py mle_ema / tb_ema / tb_from_ema) ported to the crystal trainer.

Pinned here, on a small flow policy on the CPU (the fixtures of tests/infra/test_nf_checkpoint.py):
  * the warm-up: the k-th update (k = 0, 1, ...) averages at min(decay, (1 + k) / (10 + k)), and the level head
    (flow_model, log Z(c)) is not averaged;
  * Modeller.step_loss updates the average once per optimizer step, not mid-accumulation; the live weights stay raw;
  * Modeller.evaluation runs its readouts (_eval_readouts) on the averaged weights and its wrap-up (_eval_wrapup:
    the Z fill, the transition, the admissions) on the raw ones, which are back on a raise too; a checkpoint save
    while the average is swapped in is refused, and a transition fired in the wrap-up saves its snapshots;
  * under the average the eval rows are never trained on: the store writes them undrawn and non-durable, the
    replay buffer does not take them;
  * the on_enter action start_from_ema (first on_enter action only) makes the live weights the average, and a
    stage transition restarts the average from the live weights at 0 updates, before the stage_start snapshot;
  * Checkpointer.save / load_full / load_weights_only / load_model_only (the divergence rewind) carry the average and
    its update count; a checkpoint without one starts it from the loaded weights;
  * Modeller.init_gfn accepts ema_decay on model.kind nf and refuses it on the SDE policy.

The conformer route's EMA copy is pinned by tests/infra/test_no_ema_off_conformer_route.py and
tests/conformer/test_set_policy_resume.py.

    python -m pytest -q tests/infra/test_nf_weight_average.py
"""
import ast
import inspect
import textwrap
import types
from types import SimpleNamespace

import pytest
import torch

from energy_sampling.train import Modeller
from protocol import Stage, StageProtocol, fresh_stage_ctrl
from test_nf_checkpoint import _fresh_run, _modeller, _rows
from utils import MetricTracker, WeightAverage, weight_average_decay

pytestmark = pytest.mark.fast

DECAY = 0.9


def _params(model):
    return {n: p.detach().clone() for n, p in WeightAverage.averaged(model)}


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _step(m, opt_key='bwd'):
    """One optimizer step of the policy on fixed rows (the loss of tests/infra/test_nf_checkpoint.py)."""
    x, c = _rows(m.gfn_model.conditional, seed=2)
    for opt in m.optimizers.values():
        opt.zero_grad(set_to_none=True)
    _, log_pfs, _, log_flow = m.gfn_model.get_traj_bwd(x, None, c, None)
    return -log_pfs.mean() + (log_flow[:, 0] - 1.0).pow(2).mean()


def _guard():
    """grad_clip_guard stand-in: no clip, and the state hooks Checkpointer.save / load read."""
    return SimpleNamespace(threshold=lambda step_type: 1e9, observe=lambda step_type, v: None,
                           state_dict=lambda: None, load_state_dict=lambda s: None, relative=False,
                           static_clip=1e9)


def _nf_run(tmp_path, conditional=True, decay=DECAY):
    m = _fresh_run(tmp_path, conditional)
    m.args.ema_decay = decay
    m.weight_avg = WeightAverage(m.gfn_model, decay)
    return m


# ------------------------------------------------------------------ the average itself

def test_the_warm_up_decay_sequence_and_the_average_it_makes():
    lin = torch.nn.Linear(3, 2)
    wa = WeightAverage(lin, 0.999)
    ref = {n: p.detach().clone() for n, p in lin.named_parameters()}
    rates = []
    for k in range(40):
        with torch.no_grad():
            for p in lin.parameters():
                p.add_(0.1 * (k + 1))
        rates.append(wa.rate())
        b = min(0.999, (1.0 + k) / (10.0 + k))
        for n, p in lin.named_parameters():
            ref[n] = b * ref[n] + (1 - b) * p.detach()
        wa.update(lin)
    assert rates[:3] == pytest.approx([0.1, 2 / 11, 3 / 12])
    assert wa.steps == 40
    for n in ref:
        assert torch.allclose(wa.average[n], ref[n], atol=1e-6)
    # the cap binds once (1 + s) / (10 + s) passes the decay
    wa2 = WeightAverage(lin, 0.5)
    wa2.steps = 100
    assert wa2.rate() == 0.5


@pytest.mark.parametrize('decay', [0.0, 1.0, -0.5, 1.5])
def test_a_decay_outside_the_open_unit_interval_is_refused(decay):
    with pytest.raises(ValueError, match='ema_decay'):
        WeightAverage(torch.nn.Linear(2, 2), decay)


@pytest.mark.parametrize('conditional', [False, True])
def test_the_level_head_is_not_averaged(tmp_path, conditional):
    m = _fresh_run(tmp_path, conditional)
    head = {id(p) for p in m.gfn_model.flow_model.parameters()}
    names = [n for n, _ in WeightAverage.averaged(m.gfn_model)]
    assert head and names
    assert not head & {id(p) for _, p in WeightAverage.averaged(m.gfn_model)}
    assert len(names) == sum(1 for p in m.gfn_model.parameters() if id(p) not in head)


def test_weight_average_decay_reads_the_route():
    nf = SimpleNamespace(args=SimpleNamespace(ema_decay=0.99, policy=SimpleNamespace(kind='nf')))
    assert weight_average_decay(nf) == 0.99
    assert weight_average_decay(SimpleNamespace(args=SimpleNamespace(ema_decay=None, policy=nf.args.policy))) is None
    assert weight_average_decay(SimpleNamespace(args=SimpleNamespace(ema_decay=0.99))) is None   # SDE: no policy
    sde = SimpleNamespace(args=SimpleNamespace(ema_decay=0.99, policy=SimpleNamespace(kind='sde')))
    assert weight_average_decay(sde) is None


# ------------------------------------------------------------------ the trainer

def _bind(m, *names):
    for name in names:
        setattr(m, name, types.MethodType(getattr(Modeller, name), m))


def _step_loss_modeller(tmp_path):
    m = _nf_run(tmp_path)
    m.step_ind = 1
    m.grad_guard = _guard()
    _bind(m, 'step_loss')
    return m


def test_step_loss_updates_the_average_once_per_optimizer_step_and_trains_the_raw_weights(tmp_path):
    m = _step_loss_modeller(tmp_path)
    start = _params(m.gfn_model)
    m.step_loss('bwd', _step(m))
    assert m.weight_avg.steps == 1
    raw = _params(m.gfn_model)
    assert not _same(raw, start), 'the step moved the live weights'
    for n in raw:   # k = 0: average = 0.1 start + 0.9 raw
        assert torch.allclose(m.weight_avg.average[n], 0.1 * start[n] + 0.9 * raw[n], atol=1e-6)
    # mid-accumulation: no optimizer step, no update
    m.step_loss('bwd', _step(m), do_step=False)
    assert m.weight_avg.steps == 1
    assert _same(_params(m.gfn_model), raw)


def test_evaluation_reads_the_average_and_gives_the_raw_weights_back(tmp_path):
    m = _step_loss_modeller(tmp_path)
    for _ in range(3):
        m.step_loss('bwd', _step(m))
    raw, avg = _params(m.gfn_model), {k: v.clone() for k, v in m.weight_avg.average.items()}
    assert not _same(raw, avg)
    seen = {}

    def readouts(override_do_figs=False):
        seen['weights'] = _params(m.gfn_model)
        x, c = _rows(True, seed=5)
        seen['log_q'] = m.gfn_model.log_density(x, c, None)
        with pytest.raises(RuntimeError, match='swapped'):
            m.checkpointer.save('running')   # model_train would hold the averaged weights
        return {'eval/x': 1.0}, 'fwd', 'batch', 'fresh'

    def wrapup(metrics, fwd_stats, sample_batch, fresh_rows):
        seen['wrapup'] = _params(m.gfn_model)
        seen['args'] = (fwd_stats, sample_batch, fresh_rows)
        m.checkpointer.save('running')       # the raw weights are back: a save is allowed
        return metrics

    m._eval_readouts, m._eval_wrapup = readouts, wrapup
    _bind(m, 'evaluation')
    assert m.evaluation() == {'eval/x': 1.0}
    assert _same(seen['weights'], avg) and _same(seen['wrapup'], raw)
    assert seen['args'] == ('fwd', 'batch', 'fresh')
    assert _same(_params(m.gfn_model), raw) and not m.weight_avg.is_swapped
    x, c = _rows(True, seed=5)
    assert not torch.equal(seen['log_q'], m.gfn_model.log_density(x, c, None))

    def boom(override_do_figs=False):
        raise RuntimeError('eval died')

    seen.clear()
    m._eval_readouts = boom
    with pytest.raises(RuntimeError, match='eval died'):
        m.evaluation()
    assert 'wrapup' not in seen
    assert _same(_params(m.gfn_model), raw) and not m.weight_avg.is_swapped


def _calls_in(fn):
    """The attribute names called anywhere in Modeller method `fn` (self.x(...), self.a.b(...))."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(Modeller, fn))))
    return {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}


def test_the_swap_covers_the_readouts_and_not_the_wrap_up():
    """The swap window's end, pinned on the real methods: evaluation swaps around _eval_readouts alone, the readouts
    touch no training state, and the wrap-up holds the Z fill, the transition and the admissions."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(Modeller.evaluation)))
    withs = [n for n in ast.walk(tree) if isinstance(n, ast.With)]
    assert len(withs) == 1
    inside = {n.func.attr for n in ast.walk(ast.Module(body=withs[0].body, type_ignores=[]))
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert inside == {'_eval_readouts'}
    training = {'maybe_advance', '_eval_z_fill', '_admit_eval_rollout', 'save', 'save_buffers', 'step_loss',
                'swap_out', 'swap_in'}
    assert not _calls_in('_eval_readouts') & training
    assert {'maybe_advance', '_eval_z_fill', '_admit_eval_rollout'} <= _calls_in('_eval_wrapup')
    assert 'density_readouts' in _calls_in('_eval_readouts')


def test_a_transition_fired_in_the_eval_wrap_up_saves_on_the_raw_weights(tmp_path):
    m = _nf_run(tmp_path)
    m.step_ind = 1
    m.grad_guard = _guard()
    _bind(m, 'step_loss')
    for _ in range(4):
        m.step_loss('bwd', _step(m))
    raw, avg = _params(m.gfn_model), {k: v.clone() for k, v in m.weight_avg.average.items()}
    calls = []
    phase1 = {k: v for k, v in PHASE1.items() if k != 'skip_if'}
    phase1.update(exit=[{'metric': 'eval/x', 'above': 0.5, 'patience': 1}], on_exit=['snapshot:phase1_exit'])
    p = _engine(m, [phase1, {**EQ, 'on_enter': ['start_from_ema']}], calls)

    def save(tag, with_buffers=False):
        m.weight_avg.state_dict(m.gfn_model)   # what Checkpointer.save writes; raises while the average is swapped in
        calls.append((tag, m.weight_avg.steps, _same(_params(m.gfn_model), raw)))

    m.checkpointer = SimpleNamespace(save=save, save_buffers=lambda: calls.append('buffers'))
    m.protocol = p
    p.begin()
    assert m.stage == 'train_prior'
    m.step_ind = 5
    seen = {}

    def readouts(override_do_figs=False):
        seen['readouts'] = _params(m.gfn_model)
        return {'x': 1.0}, None, None, None   # the exit term eval/x reads the eval metric 'x'

    def wrapup(metrics, *rest):
        seen['wrapup'] = _params(m.gfn_model)
        assert m.protocol.maybe_advance(metrics)
        return metrics

    m._eval_readouts, m._eval_wrapup = readouts, wrapup
    _bind(m, 'evaluation')
    m.evaluation()
    assert _same(seen['readouts'], avg) and _same(seen['wrapup'], raw)
    assert m.stage == 'tb'
    saves = [c for c in calls if isinstance(c, tuple)]
    assert saves[0] == ('phase1_exit', 4, True), 'the on_exit snapshot: the raw weights and the MLE average'
    assert ('stage_start', 0, False) in saves, 'stage_start: the weights start_from_ema loaded, the restarted average'
    assert _same(_params(m.gfn_model), avg) and m.weight_avg.steps == 0 and not m.weight_avg.is_swapped


# ------------------------------------------------------------------ eval rows under the average

def _admitter(averaged, store):
    rec = {}
    m = SimpleNamespace(
        weight_avg=object() if averaged else None, row_store=object() if store else None,
        args=SimpleNamespace(buffers=SimpleNamespace(replay_buffer=SimpleNamespace(admit_from_eval=True))),
        harvest_scored_rows=lambda *a: rec.setdefault('harvest', True),
        _store_admit=lambda *a, **k: rec.update(store=k),
        manage_prior_buffer=lambda *a: rec.update(prior=True),
        manage_replay_buffer=lambda *a, **k: rec.update(replay=True))
    _bind(m, '_admit_eval_rollout')
    return m, rec


@pytest.mark.parametrize('averaged', [False, True])
def test_under_the_average_eval_rows_are_never_trained_on(averaged):
    m, rec = _admitter(averaged, store=True)
    m._admit_eval_rollout('fwd', 'batch', drawable=True)   # a TB stage scored them
    assert rec['store']['drawable'] is (not averaged) and rec['store']['durable'] is (not averaged)
    assert rec['store']['eval_row'] is True and rec['harvest']
    m, rec = _admitter(averaged, store=True)
    m._admit_eval_rollout('fwd', 'batch', drawable=False)
    assert rec['store']['drawable'] is False and rec['store']['durable'] is False
    m, rec = _admitter(averaged, store=False)   # the legacy buffers: the prior takes them, replay only without
    m._admit_eval_rollout('fwd', 'batch')
    assert rec['prior'] and rec.get('replay', False) is (not averaged)


def test_without_an_average_evaluation_is_readouts_then_wrap_up(tmp_path):
    m = _fresh_run(tmp_path, True)
    m.weight_avg = None
    m._eval_readouts = lambda override_do_figs=False: ({'eval/x': 2.0}, 'fwd', 'batch', None)
    m._eval_wrapup = lambda metrics, fwd_stats, sample_batch, fresh_rows: {**metrics, 'fwd': fwd_stats}
    _bind(m, 'evaluation')
    assert m.evaluation() == {'eval/x': 2.0, 'fwd': 'fwd'}


def test_init_gfn_refuses_ema_decay_on_the_sde_policy_and_out_of_range_on_nf():
    m = object.__new__(Modeller)
    m.args = SimpleNamespace(ema_decay=0.99, checkpoint_name=None, policy=SimpleNamespace(kind='sde'))
    with pytest.raises(ValueError, match='SDE policy'):
        m.init_gfn()
    m.args = SimpleNamespace(ema_decay=1.5, checkpoint_name=None, policy=SimpleNamespace(kind='nf'))
    with pytest.raises(ValueError, match=r'\(0, 1\)'):
        m.init_gfn()


# ------------------------------------------------------------------ stage transitions

EQ = {'name': 'tb', 'train_mode': 'fused', 'bwd_sampling_mode': 'prior'}


def test_start_from_ema_parses_as_the_first_on_enter_action_only_and_bare():
    assert Stage({**EQ, 'on_enter': ['start_from_ema']}, 1).on_enter == [('start_from_ema', '')]
    assert Stage({**EQ, 'on_enter': ['start_from_ema', 'bootstrap_z:rollout:4000']}, 1).on_enter[0] == (
        'start_from_ema', '')
    for bad in ({'on_exit': ['start_from_ema']}, {'on_enter': ['start_from_ema:1']},
                {'on_enter': ['bootstrap_z:rollout:4000', 'start_from_ema']}):
        with pytest.raises(ValueError, match='start_from_ema'):
            Stage({**EQ, **bad}, 1)


PHASE1 = {'name': 'train_prior', 'train_mode': 'bwd', 'bwd_sampling_mode': 'dataset', 'skip_if': 'weights_loaded',
          'exit': [{'metric': 'gates/progress_done', 'above': 0.5, 'patience': 1}]}


def _engine(m, stages, calls):
    """tests/protocol/test_weights_loaded_skip.py's recorded engine, on a modeller carrying a real average."""
    m.args.protocol = 'p'
    m.args.grow_batch_size = False
    m.args.protocols = SimpleNamespace(p=SimpleNamespace(stages=stages))
    for k, v in dict(stage=None, stage_ctrl=fresh_stage_ctrl(), metric_tracker=MetricTracker(period=25.0),
                     step_ind=0, combo_loss_record=[], batch_sizer=None, batch_size_oom_ceiling=None,
                     batch_size_oom_ceiling_at=None, batch_size_oom_min=None, _runaway_last_cut=None,
                     _runaway_unresponsive_stage=None, _accum_floor_warned_stage=None, batch_size_last_grow=0,
                     fwd_frac=0.0, bwd_frac=1.0, replay_frac=0.0, weights_only_loaded=True).items():
        setattr(m, k, v)
    m.init_schedulers_optimizers = lambda: calls.append('init_optimizers')
    m.set_loss_coeffs = lambda: None
    m.lr_controller = SimpleNamespace(on_stage_change=lambda: 0)
    m.grad_guard = SimpleNamespace(refresh=lambda reason=None: None)
    m.checkpointer = SimpleNamespace(save=lambda tag: calls.append(
        (f'save:{tag}', m.weight_avg.steps, _same(m.weight_avg.average, _params(m.gfn_model)))))
    _bind(m, 'restart_weight_average', 'start_from_weight_average')
    return StageProtocol(m)


@pytest.mark.parametrize('start_from_ema', [True, False])
def test_a_transition_restarts_the_average_and_start_from_ema_loads_it_first(tmp_path, start_from_ema):
    m = _nf_run(tmp_path)
    m.step_ind = 1
    m.grad_guard = _guard()
    _bind(m, 'step_loss')
    for _ in range(4):
        m.step_loss('bwd', _step(m))
    raw, avg = _params(m.gfn_model), {k: v.clone() for k, v in m.weight_avg.average.items()}
    assert m.weight_avg.steps == 4 and not _same(raw, avg)
    calls = []
    phase2 = {**EQ, 'name': 'tb', 'on_enter': ['start_from_ema'] if start_from_ema else []}
    p = _engine(m, [PHASE1, phase2], calls)
    p.begin()   # the weights-only skip: advance() into 'tb'
    assert m.stage == 'tb'
    live = _params(m.gfn_model)
    assert _same(live, avg if start_from_ema else raw)
    assert m.weight_avg.steps == 0 and _same(m.weight_avg.average, live)
    assert calls[-1] == ('save:stage_start', 0, True), 'the stage_start snapshot carries the restarted average'


def test_start_from_ema_without_an_average_raises():
    m = SimpleNamespace(weight_avg=None)
    _bind(m, 'start_from_weight_average')
    with pytest.raises(ValueError, match='ema_decay'):
        m.start_from_weight_average()


# ------------------------------------------------------------------ checkpoints

def _trained(tmp_path, n=3):
    m = _step_loss_modeller(tmp_path)
    for _ in range(n):
        m.step_loss('bwd', _step(m))
    return m


@pytest.mark.parametrize('loader', ['load_full', 'load_weights_only'])
def test_a_checkpoint_round_trip_keeps_the_average_and_its_count(tmp_path, loader):
    a = _trained(tmp_path)
    a.checkpointer.save('running')
    path = a.checkpointer.path_for('running')
    stored = torch.load(path, weights_only=False)['weight_average']
    assert stored['steps'] == 3 and stored['decay'] == DECAY

    b = _modeller(tmp_path, True)
    b.args.ema_decay = DECAY
    getattr(b.checkpointer, loader)(path)
    assert b.weight_avg is not None and b.weight_avg.steps == 3
    assert _same(b.weight_avg.average, a.weight_avg.average)
    assert _same(_params(b.gfn_model), _params(a.gfn_model))


def test_a_checkpoint_without_an_average_starts_it_from_the_loaded_weights(tmp_path):
    a = _fresh_run(tmp_path, True)   # ema_decay null: no average stored
    a.checkpointer.save('running')
    path = a.checkpointer.path_for('running')
    assert 'weight_average' not in torch.load(path, weights_only=False)
    b = _modeller(tmp_path, True)
    b.args.ema_decay = DECAY
    b.checkpointer.load_full(path)
    assert b.weight_avg.steps == 0 and _same(b.weight_avg.average, _params(b.gfn_model))
    c = _modeller(tmp_path, True)   # and with the key null a stored average is not read
    c.checkpointer.load_full(path)
    assert getattr(c, 'weight_avg', None) is None


def test_the_divergence_rewind_restores_the_average(tmp_path):
    m = _trained(tmp_path)
    m.checkpointer.save('last_ok')
    saved_avg = {k: v.clone() for k, v in m.weight_avg.average.items()}
    saved_raw = _params(m.gfn_model)
    for _ in range(3):
        m.step_loss('bwd', _step(m))
    assert m.weight_avg.steps == 6 and not _same(m.weight_avg.average, saved_avg)
    m.checkpointer.load_model_only(m.checkpointer.path_for('last_ok'), load_optimizers=True)
    assert m.weight_avg.steps == 3 and _same(m.weight_avg.average, saved_avg)
    assert _same(_params(m.gfn_model), saved_raw)
