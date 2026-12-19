"""
Monotone C2 cubic B-spline transform: a candidate drop-in for the rational-quadratic spline of
energies/prior_flow.py::_rq_spline (same params tensor, same per-dim row kinds, same return shapes).

WHY. The RQ spline matches f and f' at a knot but not f'', so the score d/dx log f'(x) jumps at every knot. Here the
DERIVATIVE f' is a quadratic B-spline with positive coefficients on simple knots: f' is C1, f is C2, and the score
f''/f' is continuous everywhere f' > 0 (interior knots, a circular row's seam, a linear row's box ends). Forward, log-det
and inverse are closed form; the inverse is an analytic cubic root plus a FIXED number of polish steps (no
data-dependent loop). Reference design: Hong & Chun 2023, Neural Diffeomorphic Non-uniform B-spline Flows
(arXiv 2304.04555); derived here from first principles.

THE SPLINE IN ONE INTERVAL. With N knot intervals of widths w_i, the derivative on interval i, xi = (x - x_i)/w_i, is
the quadratic Bernstein form
    f'(xi) = v_i (1 - xi)^2 + 2 c_i xi (1 - xi) + v_{i+1} xi^2,
c_i > 0 the interval's B-spline coefficient (its Bezier middle point) and v_k the knot value. f' is C1 at knot k iff
    v_k = (w_k c_{k-1} + w_{k-1} c_k) / (w_{k-1} + w_k),
which is how v is computed (so continuity of the score holds by construction, up to rounding). Integrating,
    f(x) = y_i + w_i [ v_i (xi - xi^2 + xi^3/3) + c_i (xi^2 - 2 xi^3/3) + v_{i+1} xi^3/3 ],
and the interval's output height is H_i = w_i (v_i + c_i + v_{i+1}) / 3.

DENSITY BOUND. On any interval f' is a non-negative quadratic, and any non-negative quadratic on an interval has
max <= 3 x its mean (equality for xi^2). So f'(x) <= 3 H_i / w_i inside every interval, for every row kind and every
parameter value: no knot spike is possible. (The RQ spline with free derivatives has no such bound.)

PARAMS [B, D, 3, K] -> N = 2K intervals.
  slot 0 (K): width logits of K MAJOR intervals, softmax + _MIN_BIN floor as _bin_fractions; each major interval is
              split at its midpoint, giving the N = 2K spline intervals.
  slot 1 (K): log-coefficient logits of the even intervals 2i;
  slot 2 (K): log-coefficient logits of the odd intervals 2i + 1, offset by -_SOFTPLUS_ONE so the existing head
              initialisation (zero weights, bias _SOFTPLUS_ONE on the derivative slot) gives the identity.
  Coefficient i carries the mass M_i = c_i L_i / 3 (L_i its support length: w_{i-1} + w_i + w_{i+1}); the masses are
  a softmax of (logit_i + log L_i) with a per-coefficient floor, so equal logits give equal c_i (the identity map) for
  any widths, and the logits are log density levels up to normalisation.
  Floor: each free coefficient's mass fraction is at least min_height / 2 (min_height per dim, default _MIN_BIN), so
  the floors fix at most K x min_height of the mass, as the RQ height floor does.

ROW KINDS (per-dim masks, as _rq_spline).
  circular: periodic B-spline on [-b, b]; all N coefficients free; v_0 = v_N from c_{N-1}, c_0 across the seam;
            f(-b) = -b, f(b) = b, f' periodic and C1 across the seam.
  linear:   identity outside [-b, b]; c_0 = c_{N-1} = v_0 = v_N = 1 pinned, so f' = 1 and f'' = 0 at both box ends
            (C2 join to the identity tails); N - 2 free coefficients share the remaining mass (slot 1 entry 0 and
            slot 2 entry K-1 unread).
  bounded:  diffeomorphism of [-b, b] onto itself, log-det -inf outside; v_0 = c_0 and v_N = c_{N-1} (flat density at
            the closed ends), all N coefficients free. `end_raw` is accepted for the RQ signature and not read.

INVERSE. Per element: searchsorted on the output knots, then the in-interval cubic in normalised form
P(xi) = a1 xi + a2 xi^2 + a3 xi^3 = u (P increasing on [0, 1], P(0) = 0, P(1) = 1) solved in float64 without grad by
_monotone_cubic_root (closed-form candidates, the smallest residual kept, then _N_POLISH fixed second-order polish
steps), then ONE Newton step in the working dtype with the graph kept: at the root it leaves the value unchanged and
its autograd derivative is the implicit-function one (dx/dy = 1/f', dx/dtheta = -(df/dtheta) / f'). Accuracy is
limited only by conditioning: where f' is tiny the inverse is steep and |x error| ~ ulp(y) / f'.

LAYOUT. Every array is kept per MAJOR interval ([B, D, K]; halves 2i and 2i + 1 side by side), and the output knots
come from two [K, N + 1] prefix-sum matmuls, so no [B, D, 2K] tensor is ever built or interleaved.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from energies.prior_flow import _MIN_BIN, _SOFTPLUS_ONE, _cumsum_last

_ROOT_SWITCH = 1e-3   # |cubic coefficient| below which the in-interval inverse starts from the quadratic root
_N_POLISH = 2         # fixed polish steps (float64, no grad) after the analytic root; then one differentiable Newton step


def _masks(circular, bounded):
    circ = circular.view(1, -1, 1)
    lin = ~circ if bounded is None else (~circ & ~bounded.view(1, -1, 1))
    return circ, lin


_PREFIX_CACHE = {}


def _prefix_mats(K, device, dtype):
    """[K, N + 1] matrices E_even, E_odd with (H_even @ E_even + H_odd @ E_odd)[m] = sum of the heights of intervals
    j < m (j = 2i + s): exclusive prefix sums of the interleaved layout, total at m = N, with no interleaving copy."""
    key = (K, device, dtype)
    mats = _PREFIX_CACHE.get(key)
    if mats is None:
        m = torch.arange(2 * K + 1, device=device).view(1, -1)
        i = torch.arange(K, device=device).view(-1, 1)
        mats = ((m > 2 * i).to(dtype), (m > 2 * i + 1).to(dtype))
        _PREFIX_CACHE[key] = mats
    return mats


def _spline_core(params, bound, circular, bounded=None, min_height=None):
    """The spline of each row, every array per MAJOR interval i (its two halves are intervals j = 2i and 2i + 1):
    X [B, D, K + 1] major knots on [-b, b]; hw [B, D, K] half widths (the width of both halves); ce, co [B, D, K] the
    coefficients of the even and odd halves; ve, vo, vn [B, D, K] the knot values of f' at knots 2i, 2i + 1, 2i + 2;
    Yx [B, D, N + 1] exclusive cumulative output heights (Yx[..., N] the total, 2b up to rounding)."""
    K = params.shape[-1]
    N = 2 * K
    dt = params.dtype
    b = bound.to(dt).view(1, -1, 1)
    circ, lin = _masks(circular, bounded)
    any_lin = bool(lin.any())

    W = _MIN_BIN + (1.0 - _MIN_BIN * K) * F.softmax(params[..., 0, :], dim=-1)
    X = _cumsum_last(W)
    X = F.pad(X / X[..., -1:], (1, 0))
    X = (2.0 * b) * X - b                                                  # K + 1 major knots, exactly -b and b
    hw = 0.5 * (X[..., 1:] - X[..., :-1])

    # support length of each coefficient (w_{j-1} + w_j + w_{j+1}): cyclic on circular rows; at a closed end the end
    # coefficient also carries the clamped end value (v_0 = c_0), so its support counts the end interval twice
    hp = torch.cat([torch.where(circ, hw[..., -1:], hw[..., :1]), hw[..., :-1]], -1)
    hn = torch.cat([hw[..., 1:], torch.where(circ, hw[..., :1], hw[..., -1:])], -1)
    Le, Lo = hp + 2.0 * hw, 2.0 * hw + hn
    ze = params[..., 1, :] + torch.log(Le)
    zo = params[..., 2, :] - _SOFTPLUS_ONE + torch.log(Lo)
    if any_lin:   # linear rows: the end coefficients c_0 = c_{N-1} = 1 are pinned
        first = torch.zeros(1, lin.shape[1], K, dtype=torch.bool, device=params.device)
        first[:, :, 0] = lin.view(1, -1)
        last = first.flip(-1)
        ze = ze.masked_fill(first, -float('inf'))
        zo = zo.masked_fill(last, -float('inf'))
    zmax = torch.maximum(ze.amax(-1, keepdim=True), zo.amax(-1, keepdim=True)).detach()
    ee, eo = torch.exp(ze - zmax), torch.exp(zo - zmax)
    tot = ee.sum(-1, keepdim=True) + eo.sum(-1, keepdim=True)              # softmax over all N coefficients
    h = (0.5 * _MIN_BIN if min_height is None else 0.5 * min_height.to(dt).view(1, -1, 1))
    if any_lin:
        n_free = N - 2.0 * lin.to(dt)
        R = 2.0 * b - torch.where(lin, (Le[..., :1] + Lo[..., -1:]) / 3.0, 0.0)   # mass left to the free ones
    else:
        n_free, R = float(N), 2.0 * b
    g = (1.0 - n_free * h) / tot
    ce = (h + g * ee) * (3.0 * R / Le)
    co = (h + g * eo) * (3.0 * R / Lo)
    if any_lin:
        ce = torch.where(first, 1.0, ce)
        co = torch.where(last, 1.0, co)

    vo = 0.5 * (ce + co)                                                   # knot 2i + 1: two halves of equal width
    hwp = torch.roll(hw, 1, -1)
    ve = (hw * torch.roll(co, 1, -1) + hwp * ce) / (hwp + hw)              # knot 2i: major i - 1 (cyclic) and i
    v0 = torch.where(circ, ve[..., :1], ce[..., :1])
    ve = torch.cat([v0, ve[..., 1:]], -1)
    vn = torch.cat([ve[..., 1:], torch.where(circ, v0, co[..., -1:])], -1)
    He = (hw / 3.0) * (ve + ce + vo)
    Ho = (hw / 3.0) * (vo + co + vn)
    Ee, Eo = _prefix_mats(K, params.device, dt)
    Yx = He @ Ee + Ho @ Eo
    return X, hw, ce, co, ve, vo, vn, Yx


def _bspline_knots(params, bound, circular, bounded=None, min_height=None):
    """Knots and coefficients of each row's spline in the flat layout: xk, yk [B, D, N + 1] (input and output knots
    on [-b, b]), w [B, D, N] (interval widths), c [B, D, N] (interval coefficients), v [B, D, N + 1] (knot values of
    f'). For readouts and tests; the forward and inverse read _spline_core directly."""
    X, hw, ce, co, ve, vo, vn, Yx = _spline_core(params, bound, circular, bounded, min_height)
    b = bound.to(params.dtype).view(1, -1, 1)
    xk = torch.cat([torch.stack((X[..., :-1], X[..., :-1] + hw), -1).flatten(-2), X[..., -1:]], -1)
    w = hw.repeat_interleave(2, -1)
    yk = (2.0 * b) * (Yx / Yx[..., -1:]) - b
    c = torch.stack((ce, co), -1).flatten(-2)
    v = torch.cat([torch.stack((ve, vo), -1).flatten(-2), vn[..., -1:]], -1)
    return xk, yk, w, c, v


def _outside(inputs, x, y, logdet, circular, bounded):
    outside = (~circular).view(1, -1) & (inputs != x)
    if bounded is None:
        y = torch.where(outside, inputs, y)
        logdet = torch.where(outside, 0.0, logdet)
    else:
        bnd = bounded.view(1, -1)
        tails = outside & ~bnd
        y = torch.where(tails, inputs, y)
        logdet = torch.where(tails, 0.0, logdet)
        logdet = torch.where(outside & bnd, -float('inf'), logdet)
    return y, logdet


def _take(t, j):
    return t.gather(-1, j.unsqueeze(-1)).squeeze(-1)


def cubic_bspline(inputs, params, bound, circular, bounded=None, end_raw=None, min_height=None):
    """Monotone C2 cubic B-spline; returns (outputs, log|dy/dx|), shapes and per-dim conventions as _rq_spline.
    `inputs` [B, D]; `params` [B, D, 3, K] (slot mapping in the module docstring); `bound`, `circular` [D];
    `bounded` optional [D] mask; `end_raw` unused; `min_height` optional [D] mass floor."""
    X, hw, ce, co, ve, vo, vn, Yx = _spline_core(params, bound, circular, bounded, min_height)
    K = hw.shape[-1]
    bb = bound.to(inputs.dtype).view(1, -1)
    x = torch.maximum(torch.minimum(inputs, bb), -bb)
    i = torch.searchsorted(X.detach().contiguous(), x.unsqueeze(-1).contiguous(), right=True).squeeze(-1)
    i = (i - 1).clamp_(0, K - 1)
    X0, wk = _take(X, i), _take(hw, i)
    odd = x >= X0 + wk                                        # which half of the major interval
    x0 = torch.where(odd, X0 + wk, X0)
    y0 = bb * (2.0 * _take(Yx, 2 * i + odd.long()) / Yx[..., -1] - 1.0)
    vm = _take(vo, i)
    v0 = torch.where(odd, vm, _take(ve, i))
    ck = torch.where(odd, _take(co, i), _take(ce, i))
    v1 = torch.where(odd, _take(vn, i), vm)

    xi = ((x - x0) / wk).clamp(0.0, 1.0)
    om = 1.0 - xi
    fp = v0 * om * om + 2.0 * ck * xi * om + v1 * xi * xi
    y = y0 + wk * xi * (v0 * (1.0 - xi + xi * xi / 3.0) + ck * xi * (1.0 - 2.0 * xi / 3.0) + v1 * xi * xi / 3.0)
    logdet = torch.log(fp.clamp_min(1e-30))
    return _outside(inputs, x, y, logdet, circular, bounded)


def _monotone_cubic_root(a1, a2, a3, u):
    """xi in [0, 1] with a1 xi + a2 xi^2 + a3 xi^3 = u, for a cubic increasing on [0, 1] with value 0 at 0 and 1 at 1
    (so a1 > 0, |a2| < 3, -2 < a3 < 1) and u in [0, 1]. Call in float64 without grad. No data-dependent loop.

    Candidates, all closed form and clamped to [0, 1]: the stable root of the quadratic part (exact when a3 = 0);
    and, when |a3| >= _ROOT_SWITCH, the depressed cubic's roots: with one real root (Cardano) that root AND the real
    part of the complex pair, with three real roots (trigonometric form) all three. The candidate with the smallest
    residual |P(xi) - u| is kept. The extra candidates cover the fragile case, a root at a near-flat end of the
    interval (P' ~ 0 there): it is then a near-double root, rounding can turn it into a complex pair, and the one real
    root Cardano returns lies outside [0, 1]; the pair's real part is the wanted root to ~sqrt(eps). Then _N_POLISH
    second-order polish steps (root of the cubic's Taylor expansion to second order, which unlike a Newton step stays
    accurate where P' ~ 0), each kept only if it lowers the residual."""
    one = torch.ones_like(a1)

    def resid(x):
        return (((a3 * x + a2) * x + a1) * x - u).abs()

    disc = (a1 * a1 + 4.0 * a2 * u).clamp_min(0.0)
    cands = [2.0 * u / (a1 + disc.sqrt())]

    big = a3.abs() >= _ROOT_SWITCH
    a3s = torch.where(big, a3, one)
    bq, cq, dq = a2 / a3s, a1 / a3s, -u / a3s
    p = cq - bq * bq / 3.0
    q = 2.0 * bq * bq * bq / 27.0 - bq * cq / 3.0 + dq
    delta = 0.25 * q * q + p * p * p / 27.0
    one_real = delta > 0
    sgn = torch.where(q >= 0, one, -one)
    A = -sgn * (0.5 * q.abs() + delta.clamp_min(0.0).sqrt()).pow(1.0 / 3.0)
    A0 = A == 0
    t1 = torch.where(A0, torch.zeros_like(A), A - p / (3.0 * torch.where(A0, one, A)))
    pn = (-p).clamp_min(1e-300)
    r = 2.0 * torch.sqrt(pn / 3.0)
    arg = (-1.5 * q / pn * torch.sqrt(3.0 / pn)).clamp(-1.0, 1.0)
    phi = torch.acos(arg) / 3.0
    shift = bq / 3.0
    for k in range(3):
        tk = r * torch.cos(phi - 2.0 * math.pi * k / 3.0)
        if k == 0:
            tk = torch.where(one_real, t1, tk)
        elif k == 1:
            tk = torch.where(one_real, -0.5 * t1, tk)        # real part of the complex pair
        cands.append(torch.where(big, tk - shift, cands[0]))

    xi, best = None, None
    for x in cands:
        x = torch.where(torch.isfinite(x), x, u).clamp(0.0, 1.0)
        rx = resid(x)
        if xi is None:
            xi, best = x, rx
        else:
            take = rx < best
            xi, best = torch.where(take, x, xi), torch.where(take, rx, best)
    for _ in range(_N_POLISH):
        # second-order step: root nearest 0 of r + g1 d + g2 d^2 (the cubic's exact Taylor expansion at xi, less its
        # a3 d^3 term), in the stable form; unlike a Newton step it stays accurate where P' ~ 0
        r = ((a3 * xi + a2) * xi + a1) * xi - u
        g1 = (3.0 * a3 * xi + 2.0 * a2) * xi + a1
        g2 = 3.0 * a3 * xi + a2
        den = g1.clamp_min(0.0) + (g1 * g1 - 4.0 * g2 * r).clamp_min(0.0).sqrt()
        xn = (xi - 2.0 * r / den.clamp_min(1e-300)).clamp(0.0, 1.0)
        rn = resid(xn)
        take = rn < best
        xi, best = torch.where(take, xn, xi), torch.where(take, rn, best)
    return xi


def cubic_bspline_inverse(y, params, bound, circular, bounded=None, end_raw=None, min_height=None):
    """x with cubic_bspline(x)[0] == y. Per element: find the output interval, solve the in-interval cubic in closed
    form (_monotone_cubic_root, float64, no grad), then one differentiable Newton step in the working dtype, which
    leaves the value at the root and gives autograd the implicit-function derivative (dx/dy = 1/f')."""
    X, hw, ce, co, ve, vo, vn, Yx = _spline_core(params, bound, circular, bounded, min_height)
    N = Yx.shape[-1] - 1
    bb = bound.to(y.dtype).view(1, -1)
    yc = torch.maximum(torch.minimum(y, bb), -bb)
    yk = (2.0 * bb.unsqueeze(-1)) * (Yx / Yx[..., -1:]) - bb.unsqueeze(-1)     # output knots, the last exactly b
    j = torch.searchsorted(yk.detach().contiguous(), yc.unsqueeze(-1).contiguous(), right=True).squeeze(-1)
    j = (j - 1).clamp_(0, N - 1)
    i, odd = j // 2, (j % 2) == 1
    wk = _take(hw, i)
    X0 = _take(X, i)
    x0 = torch.where(odd, X0 + wk, X0)
    y0 = _take(yk, j)
    vm = _take(vo, i)
    v0 = torch.where(odd, vm, _take(ve, i))
    ck = torch.where(odd, _take(co, i), _take(ce, i))
    v1 = torch.where(odd, _take(vn, i), vm)

    S = (v0 + ck + v1) / 3.0                                   # interval mean of f' (H / w)
    a1, a2, a3 = v0 / S, (ck - v0) / S, (v0 - 2.0 * ck + v1) / (3.0 * S)
    u = ((yc - y0) / (wk * S)).clamp(0.0, 1.0)
    with torch.no_grad():
        xi0 = _monotone_cubic_root(a1.double(), a2.double(), a3.double(), u.double()).to(y.dtype)
    P = ((a3 * xi0 + a2) * xi0 + a1) * xi0 - u
    dP = (3.0 * a3 * xi0 + 2.0 * a2) * xi0 + a1
    xi = (xi0 - P / dP.clamp_min(1e-30)).clamp(0.0, 1.0)
    x = x0 + xi * wk

    outside = (~circular).view(1, -1) & (y != yc)
    if bounded is not None:   # a bounded dim's base point is inside its interval by construction
        outside = outside & ~bounded.view(1, -1)
    return torch.where(outside, y, x)


def bspline_readouts(params, bound, circular, bounded=None, min_height=None):
    """Closed-form smoothness readouts per [B, D]:
      'score_jump': max over knots of |score(x_k+) - score(x_k-)|, score = f''/f' (interior knots; a circular row's
                    seam; a linear row's two box ends against the identity tails). ~0 up to rounding by construction.
      'density_ratio': max over intervals of (max f' on the interval) / (mean f' on the interval); <= 3 always.
    """
    xk, yk, w, c, v = _bspline_knots(params, bound, circular, bounded, min_height)
    circ, lin = _masks(circular, bounded)
    vk = v[..., :-1]
    wl, cl = torch.roll(w, 1, -1), torch.roll(c, 1, -1)
    f2r = 2.0 * (c - vk) / w                        # f'' just right of knot k (interval k at xi = 0)
    f2l = 2.0 * (vk - cl) / wl                      # f'' just left of knot k (interval k-1, cyclic, at xi = 1)
    J = (f2r - f2l) / vk                            # [B, D, N]; index 0 is the seam / left box end
    J0 = torch.where(circ, J[..., :1], torch.where(lin, f2r[..., :1] / vk[..., :1], torch.zeros_like(J[..., :1])))
    vN = v[..., -1:]
    JN = torch.where(lin, -2.0 * (vN - c[..., -1:]) / w[..., -1:] / vN, torch.zeros_like(vN))   # right box end
    jump = torch.cat([J0, J[..., 1:], JN], -1).abs().amax(-1)

    v1 = v[..., 1:]
    mean = (vk + c + v1) / 3.0
    alpha = vk - 2.0 * c + v1
    concave = alpha < 0
    xs = torch.where(concave, (vk - c) / torch.where(concave, alpha, torch.ones_like(alpha)), torch.zeros_like(alpha))
    inside = concave & (xs > 0) & (xs < 1)
    vert = torch.where(inside, vk - (c - vk) ** 2 / torch.where(concave, alpha, torch.ones_like(alpha)),
                       torch.zeros_like(alpha))
    peak = torch.maximum(torch.maximum(vk, v1), vert)
    return {'score_jump': jump, 'density_ratio': (peak / mean).amax(-1)}
