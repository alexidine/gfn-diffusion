"""
CPU tests for the monotone C2 cubic B-spline transform (energies/bspline.py: cubic_bspline, cubic_bspline_inverse,
bspline_readouts), a candidate drop-in for the rational-quadratic spline of energies/prior_flow.py::_rq_spline.

WHAT THIS FILE IS FOR. The transform exists for two properties the RQ spline lacks: the score d/dx log f'(x) is
continuous (f is C2: no jump at a knot, at a circular row's seam, or where a linear row meets its identity tails), and
the density inside any knot interval is at most 3 x that interval's mean (no knot spike). A wrong knot value, a wrong
seam or end condition, or a wrong mass normalisation would leave the map monotone and invertible, so nothing else would
fail. The checks are therefore quantitative and made on the forward map itself (autograd scores just left and right of
each knot, the log-derivative on a dense grid), not only on the closed-form readouts, and each bound is paired with a
NEGATIVE CONTROL: the RQ spline on the same parameter tensor must violate it, or the measurement could pass vacuously.
Also: the head's initial output is the identity, the map is onto [-b, b], the inverse round-trips (float64 to 1e-8 on
extreme parameters; float32 to the conditioning limit), the log-derivative equals autograd's, and the inverse's
autograd derivative is the implicit-function one.

    python test_bspline.py
"""
import os
import sys

import torch

_here = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))   # tests/<area>/x.py -> energy_sampling/
for p in (_here, os.path.dirname(_here)):
    p = os.path.abspath(p)
    if p not in sys.path:
        sys.path.insert(0, p)

from energies.bspline import (_bspline_knots, bspline_readouts, cubic_bspline,  # noqa: E402
                              cubic_bspline_inverse)
from energies.prior_flow import _SOFTPLUS_ONE, _rq_spline, _spline_knots, rq_spline_inverse  # noqa: E402

K = 32
CIRC = torch.tensor([False, False, True, True, False, False])
BND = torch.tensor([False, False, False, False, True, True])
LIN = ~CIRC & ~BND
BOUND = torch.tensor([5.0, 5.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float64)
FLOORS = (None, torch.full((6,), 1e-5, dtype=torch.float64), torch.full((6,), 1e-7, dtype=torch.float64))


def _params(n, scale=3.0, seed=0, empty=False):
    """Random params; `empty` drives a quarter of the coefficient logits to -30 (intervals at the mass floor) and
    makes the widths very uneven."""
    g = torch.Generator().manual_seed(seed)
    params = torch.randn(n, 6, 3, K, generator=g, dtype=torch.float64) * scale
    if empty:
        kill = torch.rand(n, 6, 2, K, generator=g, dtype=torch.float64) < 0.25
        params[:, :, 1:] = torch.where(kill, torch.full_like(params[:, :, 1:], -30.0), params[:, :, 1:])
        params[:, :, 0] = params[:, :, 0] * 3.0
    x = (torch.rand(n, 6, generator=g, dtype=torch.float64) * 2 - 1) * BOUND
    return params, x


def _cases():
    for scale in (0.01, 1.0, 3.0, 8.0):
        for floor in FLOORS:
            yield scale, False, floor
    for floor in FLOORS:
        yield 3.0, True, floor


def test_identity_at_the_heads_initial_output():
    # zero width and coefficient logits with the derivative-slot bias _SOFTPLUS_ONE (the RQ head's initialisation)
    params = torch.zeros(64, 6, 3, K, dtype=torch.float64)
    params[:, :, 2] = _SOFTPLUS_ONE
    x = (torch.rand(64, 6, dtype=torch.float64) * 2 - 1) * BOUND
    y, ld = cubic_bspline(x, params, BOUND, CIRC, BND)
    assert float((y - x).abs().max()) < 1e-12 and float(ld.abs().max()) < 1e-12
    xo = x.clone()
    xo[:, LIN] = xo[:, LIN] + torch.sign(xo[:, LIN]) * BOUND[LIN]   # linear rows: identity outside the box too
    xo[:, BND] = torch.sign(xo[:, BND]) * 1.2         # bounded rows: no mass outside
    yo, lo = cubic_bspline(xo, params, BOUND, CIRC, BND)
    assert torch.equal(yo[:, LIN], xo[:, LIN]) and torch.equal(lo[:, LIN], torch.zeros_like(lo[:, LIN]))
    assert bool(torch.isneginf(lo[:, BND]).all())


def _on_grid(fn, params, xs):
    """fn on every row of `params` [n, 6, 3, K] at the points `xs` [n, m, 6]; chunks of rows keep memory small.
    Returns y, logdet [n, m, 6]."""
    n, m = xs.shape[:2]
    ys, lds = [], []
    for i in range(n):
        y, ld = fn(xs[i], params[i:i + 1].expand(m, -1, -1, -1))
        ys.append(y)
        lds.append(ld)
    return torch.stack(ys), torch.stack(lds)


def test_monotone_and_onto():
    params, _ = _params(16, scale=8.0, empty=True)
    t = torch.linspace(-1, 1, 2001, dtype=torch.float64)
    xs = (t[:, None] * BOUND).unsqueeze(0).expand(16, -1, -1)
    for floor in FLOORS:
        y, ld = _on_grid(lambda x, p: cubic_bspline(x, p, BOUND, CIRC, BND, min_height=floor), params, xs)
        assert bool((y[:, 1:] > y[:, :-1]).all()) and bool(torch.isfinite(ld).all())
        assert float((y[:, 0] + BOUND).abs().max()) < 1e-12 and float((y[:, -1] - BOUND).abs().max()) < 1e-12


def test_inverse_round_trip_float64():
    """|x - inv(f(x))| < 1e-8 wherever f'(x) >= 1e-6, and everywhere within a few ulp(y) / f'(x) + ulp(x): with the
    1e-7 mass floor f' reaches ~1e-7, where an exact inverse misses x by ~1e-16 / 1e-7."""
    worst, worst_ok = 0.0, 0.0
    eps = torch.finfo(torch.float64).eps
    for scale, empty, floor in _cases():
        params, x = _params(2048, scale, seed=1, empty=empty)
        x[:256, LIN] = x[:256, LIN] * 1.5             # some linear-row inputs outside the box (identity)
        y, ld = cubic_bspline(x, params, BOUND, CIRC, BND, min_height=floor)
        xi = cubic_bspline_inverse(y, params, BOUND, CIRC, BND, min_height=floor)
        err, fp = (xi - x).abs(), ld.exp()
        ok = fp >= 1e-6
        worst, worst_ok = max(worst, float(err.max())), max(worst_ok, float(err[ok].max()))
        assert float(err[ok].max()) < 1e-8, (scale, empty)
        assert bool((err * fp <= 16 * eps * BOUND * (1.0 + fp)).all()), (scale, empty)
    print(f'  float64 round trip, worst |x - inv(f(x))|: {worst:.1e} (where f\' >= 1e-6: {worst_ok:.1e})')


def test_inverse_float32_to_the_conditioning_limit():
    """In float32 the output y carries rounding ~ulp(b); an exact inverse then misses x by that over f'(x). The checks:
    the backward error |f(inv(y)) - y| is a few ulp, |x - inv(f(x))| is a few ulp(y) / f'(x) + ulp(x), and where
    f' >= 0.05 the x error is below 1e-4 x b."""
    b32 = BOUND.float()
    for scale, empty in ((1.0, False), (3.0, False), (3.0, True)):
        params, x = _params(8192, scale, seed=2, empty=empty)
        p32, x32 = params.float(), x.float()
        y, ld = cubic_bspline(x32, p32, b32, CIRC, BND)
        xi = cubic_bspline_inverse(y, p32, b32, CIRC, BND)
        y2, _ = cubic_bspline(xi, p32, b32, CIRC, BND)
        fp = ld.exp()
        tol = 8 * 1.2e-7 * b32
        assert bool(((y2 - y).abs() <= tol).all()), float((y2 - y).abs().max())
        assert bool(((xi - x32).abs() * fp <= tol * (1.0 + fp)).all())   # ulp(y) / f' + ulp(x)
        ok = fp >= 0.05
        rel = (xi - x32).abs() / b32
        assert float(rel[ok].max()) < 1e-4
        print(f'  float32 round trip, scale {scale} empty {empty}: worst x err / b {float(rel.max()):.1e}'
              f' (where f\' >= 0.05: {float(rel[ok].max()):.1e});'
              f' share above 1e-4: {float((rel > 1e-4).double().mean()):.1e}')


def test_logdet_matches_autograd():
    for scale, empty, floor in _cases():
        params, x = _params(1024, scale, seed=3, empty=empty)
        xr = x.clone().requires_grad_(True)
        y, ld = cubic_bspline(xr, params, BOUND, CIRC, BND, min_height=floor)
        slope = torch.autograd.grad(y.sum(), xr)[0]
        assert float((ld.detach() - torch.log(slope)).abs().max()) < 1e-8, (scale, empty)


def _score_jumps(fn, params, knots, seam=None, lin_ends=False):
    """Per row and knot, score(knot+) - score(knot-) of the forward map `fn` by autograd, Richardson-extrapolated
    from offsets +-d, +-2d (d = 1e-9 x the smaller adjacent interval), which cancels the O(d) term. `knots`
    [n, 6, M + 1]; interior knots 1..M-1 on every dim; on circular dims also the seam (right of -b, left of +b); with
    `lin_ends` also a linear dim's two box ends against the identity tails. Returns [n, 6, M + 1] (NaN where unused)."""
    n, D, M1 = knots.shape
    wk = knots[..., 1:] - knots[..., :-1]
    d = torch.full_like(knots, float('nan'))
    d[..., 1:-1] = 1e-9 * torch.minimum(wk[..., :-1], wk[..., 1:])
    d[..., 0] = 1e-9 * torch.minimum(wk[..., 0], wk[..., -1])
    d[..., -1] = d[..., 0]

    def score_at(off):   # off [n, 6, M + 1] absolute offsets; returns autograd score at knots + off
        xs = (knots + off).permute(2, 0, 1).reshape(-1, D).clone().requires_grad_(True)
        pr = params.unsqueeze(0).expand(M1, -1, -1, -1, -1).reshape(-1, D, 3, params.shape[-1])
        _, ld = fn(xs, pr)
        g = torch.autograd.grad(ld.sum(), xs)[0]
        return g.view(M1, n, D).permute(1, 2, 0)

    def jump(m):
        right = score_at(m * d)
        left = score_at(-m * d)
        # circular seam: right of knot 0 (-b) minus left of knot M (+b)
        circ = CIRC.view(1, -1)
        left0 = left[..., -1]
        out = right - left
        out[..., 0] = torch.where(circ, right[..., 0] - left0, out[..., 0])
        return out

    J = 2.0 * jump(1.0) - jump(2.0)
    keep = torch.zeros(n, D, M1, dtype=torch.bool)
    keep[..., 1:-1] = True
    if seam is not None:
        keep[:, CIRC, 0] = True
    if lin_ends:
        keep[:, LIN, 0] = True
        keep[:, LIN, -1] = True
    return torch.where(keep, J, torch.full_like(J, float('nan')))


def test_score_continuous_at_every_knot_with_negative_control():
    params, _ = _params(24, scale=3.0, seed=4)
    xk = _bspline_knots(params, BOUND, CIRC, BND)[0]
    J = _score_jumps(lambda x, p: cubic_bspline(x, p, BOUND, CIRC, BND), params, xk, seam=True, lin_ends=True)
    worst = float(J.nan_to_num(0.0).abs().max())
    n_checked = int((~torch.isnan(J)).sum())
    assert n_checked == 24 * (6 * 63 + 2 + 2 * 2)          # interior knots, 2 circular seams, 2 x 2 linear box ends
    assert worst < 1e-6, worst
    assert float(bspline_readouts(params, BOUND, CIRC, BND)['score_jump'].max()) < 1e-9
    # negative control: the RQ spline on the same parameter tensor, same measurement at its own knots
    cumw = _spline_knots(params, BOUND, CIRC)[0]
    Jrq = _score_jumps(lambda x, p: _rq_spline(x, p, BOUND, CIRC), params, cumw, seam=True)
    assert float(Jrq.nan_to_num(0.0).abs().max()) > 1.0
    print(f'  score jump: B-spline worst {worst:.1e}; RQ (control) worst {float(Jrq.nan_to_num(0.0).abs().max()):.1e}')


def test_density_within_three_times_interval_mean_with_negative_control():
    n = 16
    params, _ = _params(n, scale=8.0, seed=5, empty=True)
    xs = torch.linspace(0, 1, 41, dtype=torch.float64)
    worst = {}
    for kind in ('bspline', 'rq'):
        if kind == 'bspline':
            xk, yk = _bspline_knots(params, BOUND, CIRC, BND)[:2]
            fn = lambda x, p: cubic_bspline(x, p, BOUND, CIRC, BND)                     # noqa: E731
        else:
            xk, yk = _spline_knots(params, BOUND, CIRC)[:2]
            fn = lambda x, p: _rq_spline(x, p, BOUND, CIRC)                             # noqa: E731
        w, h = xk[..., 1:] - xk[..., :-1], yk[..., 1:] - yk[..., :-1]                     # [n, 6, M]
        M = w.shape[-1]
        pts = (xk[..., :-1].unsqueeze(-1) + w.unsqueeze(-1) * xs)                        # [n, 6, M, 41]
        _, ld = _on_grid(fn, params, pts.permute(0, 2, 3, 1).reshape(n, -1, 6))
        ratio = ld.exp().view(n, M, xs.numel(), 6) / (h / w).permute(0, 2, 1).unsqueeze(2)
        worst[kind] = float(ratio.max())
        if kind == 'bspline':
            ro = bspline_readouts(params, BOUND, CIRC, BND)['density_ratio']
            grid = ratio.amax((1, 2))
            assert float(ro.max()) <= 3.0 * (1 + 1e-9)
            assert bool((grid <= ro * (1 + 1e-9)).all()) and float((ro - grid).max()) < 0.05
    assert worst['bspline'] <= 3.0 * (1 + 1e-9), worst
    assert worst['bspline'] > 2.5, worst     # the bound is approached: the grid does reach steep intervals
    assert worst['rq'] > 1e2, worst          # negative control: free RQ derivatives spike far above the bin mean
    print(f"  max density / interval mean: B-spline {worst['bspline']:.3f}; RQ (control) {worst['rq']:.1e}")


def test_gradients_finite_and_inverse_derivative_is_implicit():
    for scale, empty, floor in ((3.0, False, None), (8.0, True, FLOORS[2])):
        params, x = _params(512, scale, seed=6, empty=empty)
        pr = params.clone().requires_grad_(True)
        y, ld = cubic_bspline(x, pr, BOUND, CIRC, BND, min_height=floor)
        xi = cubic_bspline_inverse(y.detach(), pr, BOUND, CIRC, BND, min_height=floor)
        ro = bspline_readouts(pr, BOUND, CIRC, BND, min_height=floor)
        loss = y.sum() + ld.sum() + xi.sum() + ro['score_jump'].sum() + ro['density_ratio'].sum()
        g = torch.autograd.grad(loss, pr)[0]
        assert bool(torch.isfinite(g).all()), (scale, empty)

        # inverse: dx/dy = 1/f'(x), and dx/dtheta = -(df/dtheta at fixed x) / f'(x)
        yr = y.detach().clone().requires_grad_(True)
        pr2 = params.clone().requires_grad_(True)
        xi = cubic_bspline_inverse(yr, pr2, BOUND, CIRC, BND, min_height=floor)
        u = torch.randn_like(xi)
        gy, gp = torch.autograd.grad((xi * u).sum(), (yr, pr2))
        ref = u / ld.detach().exp()
        assert float(((gy - ref).abs() / ref.abs()).max()) < 1e-6
        pr3 = params.clone().requires_grad_(True)
        yf, ldf = cubic_bspline(xi.detach(), pr3, BOUND, CIRC, BND, min_height=floor)
        gf = torch.autograd.grad((yf * (-u / ldf.detach().exp())).sum(), pr3)[0]
        assert float((gp - gf).abs().max()) < 1e-6 * float(gf.abs().max()), (scale, empty)


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
