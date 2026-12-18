"""
CPU tests for energies/prior_flow.py::knot_jump_sq and collect_knot_jumps (the closed-form score jumps of the RQ
spline, used as a smoothness penalty / readout).

WHAT THIS FILE IS FOR. The RQ spline matches f and f' at a knot but not f'', so the score d/dx log f'(x) jumps there.
knot_jump_sq computes those jumps from the spline parameters in closed form; if its formula or its knot indexing were
wrong, a penalty built on it would smooth the wrong thing and nothing else would fail. So the contract checked here is
against autograd: the closed-form jump at each knot equals the difference of the autograd score just right and just
left of the knot, for free and tied derivatives, on linear and circular dims (circular: the seam knot too). Negative
control: a jump of 0 everywhere must fail the comparison (the splines here do have jumps).

    python test_knot_jumps.py
"""
import os
import sys

import torch

_here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (_here, os.path.dirname(_here)):
    p = os.path.abspath(p)
    if p not in sys.path:
        sys.path.insert(0, p)

from energies.prior_flow import _rq_spline, _spline_knots, collect_knot_jumps, knot_jump_sq  # noqa: E402

K = 8
CIRC = torch.tensor([False, True])
BOUND = torch.tensor([1.0, 1.0], dtype=torch.float64)
EPS = 1e-9


def _score(x, params, tied):
    """autograd d/dx log f'(x) per dim, x [n, 2]."""
    x = x.clone().requires_grad_(True)
    _, ld = _rq_spline(x, params.expand(x.shape[0], -1, -1, -1), BOUND, CIRC, tied=tied)
    return torch.autograd.grad(ld.sum(), x)[0]


def _autograd_jumps(params, tied):
    """[2, K] per dim: score(knot + eps) - score(knot - eps) at knots 1..K-1, and at the seam (index 0; NaN on the
    linear dim)."""
    cumw = _spline_knots(params, BOUND, CIRC, tied=tied)[0][0]       # [2, K + 1]
    out = torch.full((2, K), float('nan'), dtype=torch.float64)
    for k in range(1, K):
        xr, xl = cumw[:, k] + EPS, cumw[:, k] - EPS
        out[:, k] = _score(xr[None], params, tied)[0] - _score(xl[None], params, tied)[0]
    # seam of the circular dim: just right of -bound (bin 0) minus just left of +bound (bin K-1)
    xr = torch.tensor([[0.0, -1.0 + EPS]], dtype=torch.float64)
    xl = torch.tensor([[0.0, 1.0 - EPS]], dtype=torch.float64)
    out[1, 0] = _score(xr, params, tied)[0, 1] - _score(xl, params, tied)[0, 1]
    return out


def _expected_sq(J):
    lin = (J[0, 1:] ** 2).mean()
    circ = (J[1] ** 2).mean()          # K - 1 interior knots + the seam
    return float(lin + circ)


def test_closed_form_matches_autograd():
    for tied in (False, 2.0):
        for seed in range(5):
            g = torch.Generator().manual_seed(seed)
            params = torch.randn(1, 2, 3, K, generator=g, dtype=torch.float64)
            J = _autograd_jumps(params, tied)
            assert float(J[:, 1:].abs().min()) > 1e-3, 'negative control: these splines must have jumps'
            _, _, w, h, d, _ = _spline_knots(params, BOUND, CIRC, tied=tied)
            got = float(knot_jump_sq(w, h, d, CIRC)[0])
            want = _expected_sq(J)
            assert abs(got - want) <= 1e-4 * want, (tied, seed, got, want)
            assert abs(0.0 - want) > 1e-4 * want   # a zero penalty would fail the comparison above


def test_collect_is_inert_outside_and_records_inside():
    g = torch.Generator().manual_seed(3)
    params = torch.randn(4, 2, 3, K, generator=g, dtype=torch.float64, requires_grad=True)
    x = torch.rand(4, 2, generator=g, dtype=torch.float64) * 2 - 1
    y0, ld0 = _rq_spline(x, params, BOUND, CIRC, tied=2.0)
    with collect_knot_jumps() as acc:
        y1, ld1 = _rq_spline(x, params, BOUND, CIRC, tied=2.0)
    assert len(acc) == 1 and acc[0].shape == (4,)
    assert torch.equal(y0, y1) and torch.equal(ld0, ld1)        # the forward map is unchanged
    gp = torch.autograd.grad(acc[0].sum(), params)[0]
    assert torch.isfinite(gp).all() and float(gp.abs().max()) > 0  # the penalty has a gradient
    with collect_knot_jumps() as acc2:
        pass
    assert acc2 == [] and len(acc) == 1                          # nothing leaks between blocks


if __name__ == '__main__':
    test_closed_form_matches_autograd()
    test_collect_is_inert_outside_and_records_inside()
    print('ok')
