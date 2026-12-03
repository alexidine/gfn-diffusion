"""Shared pieces for the spline-limit maps: path setup, the 1-D spline fitter of analysis/spline_floor (the library's
own RQ spline, energies/prior_flow.py, with the crystal NF's row settings), and fit variants used to settle where the
narrow-basin floor comes from.

Crystal NF row settings (models/nf_policy.py UNCONDITIONAL_DEFAULTS, configs/mk_dev.yaml model.nf): 32 bins, bin-height
floor 1e-7, knot derivatives tied with factor 2, bin-width floor prior_flow._MIN_BIN = 1e-3 (fraction of the interval).

Variants (all read-only on library code):
  tied=False        free knot slopes (prior_flow._knot_derivatives) instead of tied (_tied_derivatives)
  tied=F            tied with factor F (the library accepts any F >= 1)
  min_bin=m         the width floor: prior_flow._bin_fractions reads the module global _MIN_BIN at call time, so it is
                    set for the duration of one fit (min_bin_ctx) and restored after. No library file is edited.
  effort='high'     more starts (13 standard + 16 jittered copies of 8 quantile layouts), 500 Adam steps,
                    LBFGS up to 5000 iterations on the best 6 starts.
Every KL returned is KL(p || q) in nats on the grid: an UPPER BOUND on the spline family's floor for that target.
"""
import contextlib
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ES = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (os.path.abspath(os.path.join(ES, '..', '..', 'MXtalTools')), os.path.abspath(os.path.join(ES, '..')), ES,
          os.path.join(ES, 'analysis', 'spline_floor')):
    if p not in sys.path:
        sys.path.insert(0, p)

import energies.prior_flow as PF  # noqa: E402
import spline1d as S1  # noqa: E402
from spline1d import fit_weighted, standard_inits, log_q_fast  # noqa: E402

torch.set_default_dtype(torch.float64)

THRESH = (0.005, 0.001)   # nats per row


@contextlib.contextmanager
def min_bin_ctx(m):
    """Set the spline's bin-width floor (prior_flow._MIN_BIN, read at call time by _bin_fractions; spline1d imported
    a copy for its starting layouts) for the block, then restore it."""
    if m is None:
        yield
        return
    old_pf, old_s1 = PF._MIN_BIN, S1._MIN_BIN
    PF._MIN_BIN, S1._MIN_BIN = float(m), float(m)
    try:
        yield
    finally:
        PF._MIN_BIN, S1._MIN_BIN = old_pf, old_s1


def grid(G):
    dx = 2.0 / G
    return -1 + dx * (torch.arange(G) + 0.5), dx


def normalise(p, dx):
    p = torch.as_tensor(p, dtype=torch.float64).clamp_min(0)
    return p / (p.sum() * dx)


def _inv_softplus(y):
    y = np.maximum(y, 1e-12)
    return np.where(y > 30, y, np.log(np.expm1(np.minimum(y, 30))))


def free_slopes_from_tied(th, K, circular, h_min):
    """A tied start re-expressed for free derivatives: each knot slope set to the value the tied rule (factor 1)
    gives on the same layout, so a free-slope fit starts from the same density instead of from slope 1 everywhere."""
    th = th.clone()
    mh = None if h_min is None else torch.tensor([float(h_min)])
    wh = PF._bin_fractions(th[:3 * K].view(1, 1, 3, K), K, mh)
    wh = wh / wh.sum(-1, keepdim=True)
    w, h = wh[0, 0, 0].numpy(), wh[0, 0, 1].numpy()
    s = h / w
    prev = np.roll(s, 1)
    d = 2 * prev * s / (prev + s)
    if circular:
        dk = d                              # d_0 .. d_{K-1}; d_K = d_0
        th[2 * K:3 * K] = torch.tensor(_inv_softplus(dk - PF._MIN_DERIV))
    else:                                   # bounded: ends are the end bins' own slopes
        dk = np.concatenate([[s[0]], d[1:]])
        th[2 * K:3 * K] = torch.tensor(_inv_softplus(dk - PF._MIN_DERIV))
        th[3 * K] = float(_inv_softplus(np.array([s[-1] - PF._MIN_DERIV]))[0] - PF._SOFTPLUS_ONE)
    return th


def all_inits(xg, pg, dx, K, h_min, circular, tied, effort):
    inits = standard_inits(xg, pg, dx, K, h_min, circular)
    if effort == 'high':
        g = torch.Generator().manual_seed(K)
        quant = [r for r in inits if r[0] != 'uniform']
        extra = []
        for name, th in quant[:4] + quant[6:8] + quant[9:11]:
            for j in range(2):
                t = th.clone()
                t[:2 * K] = t[:2 * K] + 0.3 * torch.randn(2 * K, generator=g)
                extra.append((f'{name}_j{j}', t))
        inits = inits + extra
    if tied is False:
        inits = [(n, free_slopes_from_tied(t, K, circular, h_min)) for n, t in inits]
    return inits


def fit_grid(xg, pg, dx, K, circular=False, h_min=1e-7, tied=2.0, min_bin=None, effort='std'):
    """Best KL(p || q) (nats) of one spline row of K bins to the grid density pg (sum pg dx = 1), as spline1d.fit
    with the variant settings. Returns spline1d's dict plus 'kl_uniform_init'."""
    with min_bin_ctx(min_bin):
        keep = pg > 0
        inits = all_inits(xg, pg, dx, K, h_min, circular, tied, effort)
        x, p = xg[keep], pg[keep]
        w = p * dx
        ent = float((w * torch.log(p)).sum())
        kw = dict(adam_steps=200, lbfgs_iter=2000, n_polish=3) if effort == 'std' else \
            dict(adam_steps=500, lbfgs_iter=5000, n_polish=6)
        r = fit_weighted(x, w, ent, K, circular, h_min, tied, inits, **kw)
        r['kl_fine'] = kl_fine(x, p, dx, r['theta'], K, circular, h_min, tied)
    r['kl_uniform_init'] = r['per_init'].get('uniform')
    return r


@torch.no_grad()
def kl_fine(x, p, dx, theta, K, circular, h_min, tied, sub=8):
    """KL(p || q) re-evaluated on a grid `sub` times finer than the fitting grid (log p interpolated linearly between
    the fitting grid's points, which is exact enough for the smooth targets here). A fit that exploits the fitting
    grid (q peaked between grid points) shows up as kl_fine >> kl. Call inside the fit's min_bin_ctx."""
    off = (torch.arange(sub, dtype=torch.float64) + 0.5) / sub - 0.5          # in units of dx
    lp = torch.log(p)
    xs = (x[:, None] + off[None, :] * dx).reshape(-1)
    # linear interpolation of log p from neighbours (same-grid-cell ends use the end value)
    lpn = torch.cat([lp[:1], lp, lp[-1:]])
    left, mid, right = lpn[:-2], lpn[1:-1], lpn[2:]
    contiguous_l = torch.cat([torch.tensor([False]), (x[1:] - x[:-1]) < 1.5 * dx])
    contiguous_r = torch.cat([(x[1:] - x[:-1]) < 1.5 * dx, torch.tensor([False])])
    o = off[None, :]
    slope = torch.where(o < 0, torch.where(contiguous_l, mid - left, torch.zeros_like(mid))[:, None],
                        torch.where(contiguous_r, right - mid, torch.zeros_like(mid))[:, None])
    lps = (mid[:, None] + slope * o).reshape(-1)
    ps = torch.exp(lps)
    ws = ps * dx / sub
    ws = ws / ws.sum()
    lq = log_q_fast(xs.clamp(-1 + 1e-15, 1 - 1e-15), theta, K, circular, h_min, tied)
    lpn_ = lps - math.log(float((ps * dx / sub).sum()))
    return float((ws * (lpn_ - lq)).sum())


def gauss_mix(xg, centres, sigmas, weights, circular=False):
    """Density on the grid of a Gaussian mixture (bounded row: restricted to [-1, 1]; circular: wrapped, period 2)."""
    c = torch.as_tensor(centres, dtype=torch.float64)
    s = torch.as_tensor(sigmas, dtype=torch.float64).expand_as(c)
    wt = torch.as_tensor(weights, dtype=torch.float64).expand_as(c)
    d = xg[:, None] - c[None, :]
    if circular:
        d = torch.remainder(d + 1, 2) - 1
    lp = -0.5 * (d / s) ** 2 - torch.log(s) + torch.log(wt)
    lp = torch.logsumexp(lp, -1)
    p = torch.exp(lp - lp.max())
    return p


def bins_needed(rows, thr, key='bins'):
    """Smallest bin count in `rows` (dicts with key and 'kl') whose floor is <= thr; None if none is. Floors are
    upper bounds, so this is an upper bound on the bins needed (at the swept resolution)."""
    ok = sorted(r[key] for r in rows if r['kl'] <= thr)
    return ok[0] if ok else None
