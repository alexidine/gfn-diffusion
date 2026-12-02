"""One RQ spline of the NF policy, as a 1-D flow from a uniform base on its row's interval, fitted directly to a 1-D
density. This is the representational floor of one autoregressive row of a one-block flow whose conditioner is
unlimited: whatever the conditioner outputs, the row's conditional is one spline of this family.

The spline is energies/prior_flow.py::_rq_spline itself (called, not reimplemented), with the row's settings as the
crystal NF sets them (models/nf_policy.py): a bounded row (closed [-1, 1], no tails, its last knot derivative read from
the shift slot) or a circular row (period 2, a learned rotation `shift` before the spline), bin-height floor
`min_height` per row (the width floor stays prior_flow._MIN_BIN), knot derivatives tied with factor `tied` (False =
free derivatives). Base: uniform on [-1, 1], so log q(x) = -log 2 + log|dz/dx|.

Parameters theta [3K + 1]: widths, heights, derivative slots (K each), then the shift slot."""
import math

import numpy as np
import torch

from energies.prior_flow import _rq_spline, _wrap, _SOFTPLUS_ONE, _MIN_BIN

torch.set_default_dtype(torch.float64)


def log_q(x, theta, K, circular, h_min, tied=2.0):
    """[n] log q(x) of the 1-D spline flow; x [n] on [-1, 1]."""
    n = x.shape[0]
    sp = theta[:3 * K].view(1, 1, 3, K).expand(n, 1, 3, K)
    shift = theta[3 * K].view(1, 1).expand(n, 1)
    bound = torch.ones(1)
    circ = torch.tensor([bool(circular)])
    bnd = torch.tensor([not circular])
    mh = None if h_min is None else torch.tensor([float(h_min)])
    z = x.view(n, 1)
    if circular:
        z = _wrap(z + shift)
    _, ld = _rq_spline(z, sp, bound, circ, bnd, shift, mh, tied if tied else False)
    return ld.view(n) - math.log(2.0)


def log_q_fast(x, theta, K, circular, h_min, tied=2.0):
    """log_q with the knots built once (energies/prior_flow.py::_spline_knots, the library's own knot builder) and
    only the per-point rational-quadratic evaluation done here, as _rq_spline does it. parity() checks it against
    log_q (which calls _rq_spline itself) to float64 precision; the fits use this one because _rq_spline rebuilds
    the knots for every input point (~30x slower on a grid)."""
    from energies.prior_flow import _spline_knots
    n = x.shape[0]
    sp = theta[:3 * K].view(1, 1, 3, K)
    shift = theta[3 * K].view(1, 1)
    bound = torch.ones(1)
    circ = torch.tensor([bool(circular)])
    bnd = torch.tensor([not circular])
    mh = None if h_min is None else torch.tensor([float(h_min)])
    cumw, cumh, w, h, d, _ = _spline_knots(sp, bound, circ, bnd, shift, mh, tied if tied else False)
    cumw, cumh, w, h, d = cumw[0, 0], cumh[0, 0], w[0, 0], h[0, 0], d[0, 0]
    z = _wrap(x + shift.view(())) if circular else x
    z = z.clamp(-1.0, 1.0)
    idx = (torch.searchsorted(cumw.detach().contiguous(), z.contiguous(), right=True) - 1).clamp(0, K - 1)
    xk, wk, hk, dk, dk1 = cumw[:-1][idx], w[idx], h[idx], d[:-1][idx], d[1:][idx]
    s = hk / wk
    xi = ((z - xk) / wk).clamp(0.0, 1.0)
    xi1 = xi - xi * xi
    den = s + (dk + dk1 - 2.0 * s) * xi1
    dnum = s * s * (dk1 * xi * xi + 2.0 * s * xi1 + dk * (1.0 - xi) ** 2)
    return torch.log(dnum.clamp_min(1e-30)) - 2.0 * torch.log(den.clamp_min(1e-30)) - math.log(2.0)


def parity(n_trials=20, K=16):
    """Max |log_q_fast - log_q| over random parameters, both row kinds, both floors, tied and free."""
    g = torch.Generator().manual_seed(0)
    x = torch.rand(4001, generator=g) * 2 - 1
    worst = 0.0
    for t in range(n_trials):
        th = torch.randn(3 * K + 1, generator=g) * 3
        for circ in (False, True):
            for hm in (1e-3, 1e-7, None):
                for td in (2.0, False):
                    a = log_q(x, th, K, circ, hm, td)
                    b = log_q_fast(x, th, K, circ, hm, td)
                    worst = max(worst, float((a - b).abs().max()))
    return worst


def bin_layout(theta, K, h_min):
    """(widths, heights) as fractions of the interval, as _rq_spline builds them."""
    from energies.prior_flow import _bin_fractions
    mh = None if h_min is None else torch.tensor([float(h_min)])
    wh = _bin_fractions(theta[:3 * K].view(1, 1, 3, K), K, mh)
    wh = wh / wh.sum(-1, keepdim=True)
    return wh[0, 0, 0].detach(), wh[0, 0, 1].detach()


def theta_from_knots(xk, cdf_at, K, h_min, circular, shift=0.0):
    """Parameters whose bins have knots xk [K + 1] on [-1, 1] (x side) and heights = the target's mass between them
    (cdf_at(xk)), floored. Derivative slots at the identity value (factor 1 for tied, slope 1 for free)."""
    w = np.diff(xk) / 2.0
    h = np.diff(cdf_at(xk))
    lo_w, lo_h = _MIN_BIN, (_MIN_BIN if h_min is None else h_min)
    w = np.maximum(w, lo_w * 1.0001)
    h = np.maximum(h, lo_h * 1.5)
    w, h = w / w.sum(), h / h.sum()
    # softmax(a) = (frac - lo) / (1 - lo K)
    aw = np.log(np.maximum(w - lo_w, 1e-300))
    ah = np.log(np.maximum(h - lo_h, 1e-300))
    aw -= aw.max()
    ah -= ah.max()
    aw = np.maximum(aw, -700.0)
    ah = np.maximum(ah, -700.0)
    th = np.concatenate([aw, ah, np.full(K, _SOFTPLUS_ONE), [shift if circular else 0.0]])
    return torch.tensor(th)


def fit(xg, pg, dx, K, circular, h_min, tied=2.0, inits=(), **kw):
    """Minimise KL(p || q) on the grid (xg [G] midpoints, pg [G] the target density, normalised so sum pg dx = 1).
    Returns fit_weighted's dict with 'kl' = KL(p||q) in nats."""
    keep = pg > 0
    xg, pg = xg[keep], pg[keep]
    w = pg * dx
    ent = float((w * torch.log(pg)).sum())          # sum p log p dx
    return fit_weighted(xg, w, ent, K, circular, h_min, tied, inits, **kw)


def fit_samples(x, K, circular, h_min, tied=2.0, inits=(), **kw):
    """Maximum likelihood on samples x [n]: returns fit_weighted's dict with 'kl' = the training NLL (nats/row)."""
    return fit_weighted(x, torch.full_like(x, 1.0 / x.shape[0]), 0.0, K, circular, h_min, tied, inits, **kw)


def fit_weighted(xg, w, ent, K, circular, h_min, tied=2.0, inits=(), adam_steps=200, lbfgs_iter=2000, n_polish=3,
                 verbose=False):
    """Minimise ent - sum_i w_i log q(x_i) over the spline's parameters.
    inits: list of (name, theta). Every init gets adam_steps of Adam; the n_polish best, and the 'uniform' init (the
    NF's zero-initialised layout) whatever its rank, then run LBFGS to convergence.
    Returns the best objective ('kl'), each init's objective after its last stage, the gradient norm at the best, and
    its theta."""

    def ce(th):
        return -(w * log_q_fast(xg, th, K, circular, h_min, tied)).sum()

    stage1 = []
    for name, th0 in inits:
        th = th0.clone().requires_grad_(True)
        opt = torch.optim.Adam([th], lr=0.03)
        last = th.detach().clone()
        for _ in range(adam_steps):
            opt.zero_grad()
            l = ce(th)
            if not torch.isfinite(l):
                break
            last = th.detach().clone()
            l.backward()
            opt.step()
        with torch.no_grad():
            l = ce(last)
        stage1.append((ent + float(l), name, last))
    stage1.sort(key=lambda r: r[0])
    per_init = {n: k for k, n, _ in stage1}
    best = (math.inf, None, None, math.nan)
    polish = stage1[:n_polish] + [r for r in stage1[n_polish:] if r[1] == 'uniform']   # the NF's own start, always
    for _, name, th0 in polish:
        th = th0.clone().requires_grad_(True)
        lb = torch.optim.LBFGS([th], lr=1.0, max_iter=lbfgs_iter, tolerance_grad=1e-11, tolerance_change=1e-14,
                               history_size=50, line_search_fn='strong_wolfe')

        def closure():
            lb.zero_grad()
            l = ce(th)
            l.backward()
            return l
        try:
            lb.step(closure)
        except Exception as e:  # a failed line search keeps the last iterate
            if verbose:
                print('lbfgs', name, e)
        th.grad = None
        l = ce(th)
        l.backward()
        kl = ent + float(l.detach())
        per_init[name] = kl
        if kl < best[0]:
            best = (kl, name, th.detach().clone(), float(th.grad.norm()))
    return dict(kl=best[0], best_init=best[1], theta=best[2], per_init=per_init, grad=best[3])


def _knots_from_density(xe, ce_, K):
    k = np.interp(np.linspace(0, 1, K + 1), ce_, xe)
    k[0], k[-1] = -1.0, 1.0
    return np.maximum.accumulate(k)


def standard_inits(xg, pg, dx, K, h_min, circular):
    """Starting layouts, heights from the target's own CDF: uniform knots (the NF's zero-initialised layout), and
    knots at the quantiles of a flattened target (1 - a) p^b / Z + a / 2 for b in {1, 1/2, 1/4, 1/8}, a in {0, 0.05, 0.2}
    (b < 1 and a > 0 move knots out of the modes into their flanks and the gaps). On a circular row the spline's
    seam (a fixed knot at z = +-1) is rotated to the target's emptiest grid point (shift = 1 - x_gap)."""
    s = 0.0
    zg, pz = xg, pg
    if circular:
        s = 1.0 - float(xg[torch.argmin(pg)])
        zg = _wrap(xg + s)
        o = torch.argsort(zg)
        zg, pz = zg[o], pg[o]
    ze = np.concatenate([[-1.0], (zg + dx / 2).numpy()])
    cz = np.concatenate([[0.0], torch.cumsum(pz * dx, 0).numpy()])
    cz = cz / cz[-1]

    def cdf_at(z):
        return np.interp(z, ze, cz)

    inits = [('uniform', theta_from_knots(np.linspace(-1, 1, K + 1), cdf_at, K, h_min, circular, s))]
    for b in (1.0, 0.5, 0.25, 0.125):
        for a in (0.0, 0.05, 0.2):
            pb = pz ** b
            pb = (1 - a) * pb / (pb.sum() * dx) + a / 2.0
            cb = np.concatenate([[0.0], torch.cumsum(pb * dx, 0).numpy()])
            cb = cb / cb[-1]
            inits.append((f'q_b{b:g}_a{a:g}', theta_from_knots(_knots_from_density(ze, cb, K), cdf_at, K, h_min,
                                                               circular, s)))
    return inits
