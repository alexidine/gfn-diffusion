"""eval_panels.panel_rows, the one rule that picks every stored-crystal eval list: equal space-group shares, each drawn
uniformly over the group's rows with a finite energy. CPU, synthetic rows.

    python -m pytest -q tests/infra/test_eval_panels.py
"""
import collections

import pytest
import torch

from energy_sampling.eval_panels import HELDOUT_FRAC, heldout_rows, panel_rows

pytestmark = pytest.mark.fast


def _rows(n=4000, seed=0):
    g = torch.Generator().manual_seed(seed)
    sg = torch.randint(0, 4, (n,), generator=g)
    return torch.rand(n, generator=g) * 10, sg


def test_equal_group_shares_and_the_full_energy_range():
    e, sg = _rows()
    rows, info = panel_rows(e, sg, max_rows=800, seed=1)
    assert collections.Counter(sg[rows].tolist()) == {0: 200, 1: 200, 2: 200, 3: 200}
    assert info['rows'] == 800 and info['per_group'] == 200
    assert float(e[rows].min()) < 0.5 and float(e[rows].max()) > 9.5        # a uniform draw, not the lowest rows
    assert abs(float(e[rows].mean()) - 5.0) < 0.5


def test_deterministic_and_skips_nonfinite_rows():
    e, sg = _rows()
    e[::7] = float('nan')
    a, _ = panel_rows(e, sg, 400, seed=3)
    b, _ = panel_rows(e, sg, 400, seed=3)
    assert torch.equal(a, b) and bool(torch.isfinite(e[a]).all())


def test_smallest_group_limits_every_group():
    e, sg = _rows()
    keep = (sg != 3) | (torch.arange(sg.numel()) < 40)
    rows, info = panel_rows(e[keep], sg[keep], 10_000, seed=0)
    assert info['limiting_group'] == 3 and info['rows'] == 4 * info['per_group']
    assert info['per_group'] == int((sg[keep] == 3).sum())


def test_eligibility_keeps_molecules_with_rows_in_every_group():
    mol = torch.arange(40).repeat_interleave(10)
    sg = torch.arange(4).repeat(100)
    sg[mol == 3] = 0                                                   # molecule 3 only in group 0
    rows, info = panel_rows(torch.rand(400), sg, 1000, seed=0, molecule=mol)
    assert info['eligible_molecules'] == 39 and not bool((mol[rows] == 3).any())


def test_heldout_rows_share_and_never_a_conditions_lowest():
    g = torch.Generator().manual_seed(0)
    c = torch.randint(0, 50, (100_000,), generator=g)
    e = torch.randn(100_000, generator=g)
    h = heldout_rows(c, e, HELDOUT_FRAC, seed=1)
    assert abs(float(h.float().mean()) - HELDOUT_FRAC) < 0.005
    for k in range(50):
        i = torch.nonzero(c == k).flatten()
        assert not bool(h[i[e[i].argmin()]])
    assert torch.equal(h, heldout_rows(c, e, HELDOUT_FRAC, seed=1))
    assert not bool(heldout_rows(torch.zeros(100, dtype=torch.long), torch.randn(100), 0.5, 0).any())   # one condition
