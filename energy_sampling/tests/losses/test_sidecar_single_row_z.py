"""Forward Z sidecar at forward repeats 1 (2026-12-15).

The sidecar's standalone emp_z regresses Z(c) onto a condition-grouped log w.
At repeats 1 every forward group is one row; before this change those rows were
masked and Z(c) got no forward gradient. With the policy frozen the forward
branch now passes min_group_count=1, so each row's own log w is the target:
same fixed point as the group mean (quadratic regime), twice the variance.

1. Helper contract: at min_group_count 1 a singleton row is live and its target
   is its own log ratio; at the default 2 it is masked.
2. Same fixed point: the summed Z gradient over one condition's rows equals the
   group-mean form's at repeats 2 (quadratic regime).
3. Wiring: the standalone branch of get_gfn_forward_loss passes
   min_group_count=1 only when freeze_policy holds (AST), so a live policy keeps
   the masked behaviour.
"""
import ast
import inspect
import os
import sys

import torch
import torch.nn.functional as F

_here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (_here, os.path.dirname(_here)):
    if p not in sys.path:
        sys.path.insert(0, p)

import gflownet_losses  # noqa: E402
from gflownet_losses import condition_grouped_empirical_z  # noqa: E402


def _ratio_parts(n):
    g = torch.Generator().manual_seed(0)
    log_pb = torch.randn(n, generator=g, dtype=torch.double)
    log_pf = torch.randn(n, generator=g, dtype=torch.double)
    log_r = torch.randn(n, generator=g, dtype=torch.double)
    return log_pb, log_pf, log_r


def test_singletons_live_at_min_group_count_one():
    log_pb, log_pf, log_r = _ratio_parts(5)
    cond = torch.arange(5)
    est, mask, _ = condition_grouped_empirical_z(log_pb, log_pf, log_r, cond, min_group_count=1)
    assert bool(mask.all())
    assert torch.allclose(est, log_r + log_pb - log_pf)
    _, mask2, _ = condition_grouped_empirical_z(log_pb, log_pf, log_r, cond)
    assert not bool(mask2.any())


def test_per_row_target_has_the_group_mean_fixed_point():
    # one condition, two draws: R2 regresses both rows onto their mean, R1 (two
    # separate batches of one row) onto each row; the summed quadratic gradient
    # on Z is the same, so the fixed point is the same
    log_pb, log_pf, log_r = _ratio_parts(2)
    beta = 1e6                                   # quadratic regime
    z = torch.tensor([0.3], dtype=torch.double, requires_grad=True)
    est2, m2, _ = condition_grouped_empirical_z(log_pb, log_pf, log_r, torch.zeros(2, dtype=torch.long))
    l2 = (beta * F.smooth_l1_loss(est2, z.expand(2), reduction='none', beta=beta) * m2).sum()
    g2, = torch.autograd.grad(l2, z)
    g1 = torch.zeros(1, dtype=torch.double)
    for i in range(2):
        e1, m1, _ = condition_grouped_empirical_z(log_pb[i:i + 1], log_pf[i:i + 1], log_r[i:i + 1],
                                                  torch.zeros(1, dtype=torch.long), min_group_count=1)
        l1 = (beta * F.smooth_l1_loss(e1, z.expand(1), reduction='none', beta=beta) * m1).sum()
        g1 = g1 + torch.autograd.grad(l1, z)[0]
    assert torch.allclose(g1, g2)
    assert float(g1.abs()) > 0


def test_standalone_branch_passes_one_only_under_a_frozen_policy():
    tree = ast.parse(inspect.getsource(gflownet_losses.get_gfn_forward_loss))
    found = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'condition_grouped_empirical_z'):
            for kw in node.keywords:
                if kw.arg == 'min_group_count':
                    found.append(ast.unparse(kw.value))
    assert found == ['1 if freeze_policy else 2'], found
