"""grad_clip_guard.mode 'rel' in the crystal trainer: train.py::Modeller.step_loss -> Modeller._relative_clip, on a
small flow policy (model.kind nf) on the CPU (the fixtures of tests/infra/test_nf_checkpoint.py).

Pinned here:
  * the level head (gfn_model.flow_model) is not clipped: its gradient reaches the optimizer step unchanged, while
    every other policy parameter is multiplied by bar / g, g the norm over the policy minus the head;
  * the guard is fed g, and last_grad_norm_pre_clip is the whole model's norm sqrt(g^2 + g_head^2);
  * a non-finite head gradient takes crystal's existing non-finite path (step skipped, the rewind flag set) and does
    not move the reference;
  * the disabled guard and mode quantile (the default) still clip the whole model, head included;
  * the stage key grad_clip: 'none' steps on the raw gradient and 'static' clips the whole model at the static bar,
    neither feeding the guard.

The guard's own arithmetic is pinned against the toy in tests/lr/test_grad_clip_rel.py.

    python -m pytest -q tests/infra/test_relative_clip_trainer.py
"""
import math
import types
from types import SimpleNamespace

import pytest
import torch

from energy_sampling.grad_clip_guard import GradClipGuard
from energy_sampling.train import Modeller
from test_nf_checkpoint import _fresh_run, _rows

pytestmark = pytest.mark.fast


def _loss(m):
    x, c = _rows(m.gfn_model.conditional, seed=2)
    _, log_pfs, _, log_flow = m.gfn_model.get_traj_bwd(x, None, c, None)
    return -log_pfs.mean() + (log_flow[:, 0] - 1.0).pow(2).mean()


def _raw_grads(m):
    for q in m.gfn_model.parameters():
        q.grad = None
    _loss(m).backward()
    g = {id(q): q.grad.detach().clone() for q in m.gfn_model.parameters() if q.grad is not None}
    for q in m.gfn_model.parameters():
        q.grad = None
    return g


def _capturing_modeller(tmp_path, guard):
    """The real step_loss on the stub modeller; the optimizers record the gradients they would step on."""
    m = _fresh_run(tmp_path, True)
    m.step_ind = 1
    m.grad_guard = guard
    seen = {}

    def capture(key):
        def step():
            seen[key] = {id(q): q.grad.detach().clone() for q in m.gfn_model.parameters() if q.grad is not None}
        return SimpleNamespace(step=step)

    m.optimizers = {'bwd': capture('bwd'), 'flow': capture('flow')}
    m._grad_nonfinite = 0
    for name in ('step_loss', '_relative_clip'):
        setattr(m, name, types.MethodType(getattr(Modeller, name), m))
    return m, seen


def _binding_rel_guard():
    g = GradClipGuard(static_clip=10.0, enabled=True, mode='rel', rel=2.0, rel_warm=0)
    g.observe('bwd', 1e-4)   # R = 1e-4: the bar 2e-4 binds on this policy's gradient
    return g


def test_rel_mode_leaves_the_level_head_unclipped(tmp_path):
    guard = _binding_rel_guard()
    m, seen = _capturing_modeller(tmp_path, guard)
    head = {id(q) for q in m.gfn_model.flow_model.parameters()}
    raw = _raw_grads(m)
    assert head & raw.keys(), 'the loss must give the level head a gradient'
    g = math.sqrt(sum(float(v.pow(2).sum()) for k, v in raw.items() if k not in head))
    g_head = math.sqrt(sum(float(v.pow(2).sum()) for k, v in raw.items() if k in head))
    bar = guard.threshold('bwd')
    assert g > bar
    m.step_loss('bwd', _loss(m))
    got = seen['bwd']
    for k, v in raw.items():
        if k in head:
            assert torch.equal(got[k], v), 'the level head gradient is untouched'
        else:
            assert torch.allclose(got[k], v * (bar / g), rtol=1e-5, atol=1e-12)
    assert guard._rel_last_pre == pytest.approx(g, rel=1e-5)   # the guard reads the clipped set's norm
    assert guard._rel_last_clipped == 1.0
    assert m.last_grad_norm_pre_clip == pytest.approx(math.hypot(g, g_head), rel=1e-5)


def test_rel_mode_warm_up_steps_on_the_raw_gradient(tmp_path):
    guard = GradClipGuard(static_clip=10.0, enabled=True, mode='rel', rel_warm=50)
    m, seen = _capturing_modeller(tmp_path, guard)
    raw = _raw_grads(m)
    m.step_loss('bwd', _loss(m))
    for k, v in raw.items():
        assert torch.allclose(seen['bwd'][k], v, rtol=1e-6, atol=0)
    assert guard._rel_seen == 1 and guard._rel_ref == pytest.approx(guard._rel_last_pre)


def test_a_non_finite_head_gradient_takes_the_existing_skip_and_leaves_the_reference(tmp_path):
    guard = _binding_rel_guard()
    m, seen = _capturing_modeller(tmp_path, guard)
    ref, seen_n = guard._rel_ref, guard._rel_seen
    _loss(m).backward()
    next(iter(m.gfn_model.flow_model.parameters())).grad.fill_(float('nan'))
    full = m._relative_clip('bwd')
    assert not math.isfinite(full)
    assert guard._rel_ref == ref and guard._rel_seen == seen_n + 1
    assert guard.report()['gradclip/nonfinite'] == 1.0


def test_step_loss_skips_a_non_finite_step_in_rel_mode(tmp_path):
    guard = _binding_rel_guard()
    m, seen = _capturing_modeller(tmp_path, guard)
    loss = _loss(m) * float('nan')
    m.step_loss('bwd', loss)
    assert 'bwd' not in seen, 'no optimizer step on a non-finite gradient'
    assert m._nonfinite_pending is True and m._grad_nonfinite == 1


def _assert_whole_model_clipped(raw, got, bar):
    total = math.sqrt(sum(float(v.pow(2).sum()) for v in raw.values()))
    assert total > bar
    for k, v in raw.items():
        assert torch.allclose(got[k], v * (bar / (total + 1e-6)), rtol=1e-5, atol=1e-14)
    return total


def test_the_disabled_guard_still_clips_the_whole_model(tmp_path):
    guard = GradClipGuard(static_clip=1e-4, enabled=False)   # disabled: the static bar on every parameter
    m, seen = _capturing_modeller(tmp_path, guard)
    raw = _raw_grads(m)
    m.step_loss('bwd', _loss(m))
    total = _assert_whole_model_clipped(raw, seen['bwd'], 1e-4)
    assert m.last_grad_norm_pre_clip == pytest.approx(total, rel=1e-5)


def test_quantile_mode_still_clips_the_whole_model(tmp_path):
    guard = GradClipGuard(static_clip=1e-4, enabled=True)   # quantile, warming: the bar is the static clip
    m, seen = _capturing_modeller(tmp_path, guard)
    raw = _raw_grads(m)
    m.step_loss('bwd', _loss(m))
    total = _assert_whole_model_clipped(raw, seen['bwd'], 1e-4)
    assert m.last_grad_norm_pre_clip == pytest.approx(total, rel=1e-5)
    assert guard._branches['bwd'].n_total == 1, 'the guard is fed the whole-model norm'


def test_stage_grad_clip_none_steps_on_the_raw_gradient(tmp_path):
    guard = _binding_rel_guard()
    m, seen = _capturing_modeller(tmp_path, guard)
    m.protocol = SimpleNamespace(stage=SimpleNamespace(grad_clip='none'))
    ref, seen_n = guard._rel_ref, guard._rel_seen
    raw = _raw_grads(m)
    m.step_loss('bwd', _loss(m))
    for k, v in raw.items():
        assert torch.allclose(seen['bwd'][k], v, rtol=1e-6, atol=0)
    assert guard._rel_ref == ref and guard._rel_seen == seen_n, 'the guard is not fed'
    total = math.sqrt(sum(float(v.pow(2).sum()) for v in raw.values()))
    assert m.last_grad_norm_pre_clip == pytest.approx(total, rel=1e-5)


def test_stage_grad_clip_static_clips_the_whole_model_at_the_static_bar(tmp_path):
    guard = GradClipGuard(static_clip=1e-4, enabled=True, mode='rel', rel_warm=0)
    guard.observe('bwd', 1e6)   # a rel bar of 2e6 that would not bind
    m, seen = _capturing_modeller(tmp_path, guard)
    m.protocol = SimpleNamespace(stage=SimpleNamespace(grad_clip='static'))
    raw = _raw_grads(m)
    m.step_loss('bwd', _loss(m))
    _assert_whole_model_clipped(raw, seen['bwd'], 1e-4)   # the level head included
    assert guard._rel_seen == 1, 'the guard is not fed'
