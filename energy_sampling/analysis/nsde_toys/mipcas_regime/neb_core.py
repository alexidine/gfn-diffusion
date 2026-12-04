"""Climbing-image NEB in whitened covering-space chart coordinates (scratch, 2026-12-03). The same algorithm as the
inline loop of s4_neb.py, as a function of the energy object, for s4b_neb_trainer.py.

Per pair: y = L^T x with L L^T = Href (thermal metric); x unwrapped; the energy object's fg(x, wrap=True) wraps
into the chart and returns the gradient through the wrap. Improved tangent (Henkelman and Jonsson 2000), spring
k nats per unit^2, FIRE per pair with the per-image step capped at STEP_CAP thermal units, climbing image from
CI_START. A pair stops when its largest image force is below TOL (after CI_START), at max_it, or at the budget.
"""
import time

import numpy as np
import torch
from scipy.signal import find_peaks

from mlib import log, wrap_chart


def band_minima(V, prom=0.05):
    """interior local minima of each band profile V [p, m] with topographic prominence >= prom (nats), as a list of
    image-index arrays. Prominence (scipy find_peaks on -V) also catches a minimum that falls between two near-equal
    images, which a test against both neighbours misses."""
    V = np.asarray(V, dtype=np.float64)
    return [find_peaks(-v, prominence=prom)[0] for v in V]


def neb(Pobj, xA, xB, Href, n_img=24, max_it=1200, budget=900_000, k_spring=1.0, ci_start=150, tol=0.05,
        step_cap=0.2, dt0=0.05, dt_max=0.3, n_min=5, f_inc=1.1, f_dec=0.5, a0=0.1, f_a=0.99):
    npair = len(xA)
    L = torch.linalg.cholesky(Href)
    LTinv = torch.linalg.inv(L.transpose(1, 2))
    Linv = torch.linalg.inv(L)
    yA = torch.einsum('pji,pj->pi', L, xA)      # L^T x
    yB = torch.einsum('pji,pj->pi', L, xB)
    ts = torch.linspace(0, 1, n_img + 2, dtype=torch.float64)
    Y = yA[:, None] + ts[None, :, None] * (yB - yA)[:, None]
    V = torch.zeros(npair, n_img + 2, dtype=torch.float64)
    V[:, 0], V[:, -1] = Pobj.f(wrap_chart(xA)), Pobj.f(wrap_chart(xB))   # xB may lie outside the chart box
    n0 = Pobj.n_g

    def to_x(Yi, p_idx):
        return torch.einsum('nij,nj->ni', LTinv[p_idx], Yi)

    def energy_grad(act):
        pa = torch.nonzero(act).flatten()
        p_idx = pa.repeat_interleave(n_img)
        F, Gx = Pobj.fg(to_x(Y[pa, 1:-1].reshape(-1, 12), p_idx), wrap=True)
        Gy = torch.einsum('nij,nj->ni', Linv[p_idx], Gx)
        return pa, F.reshape(len(pa), n_img), Gy.reshape(len(pa), n_img, 12)

    def tangents(Yp, Vp_):
        tp = Yp[:, 2:] - Yp[:, 1:-1]
        tm = Yp[:, 1:-1] - Yp[:, :-2]
        Vp, V0, Vm = Vp_[:, 2:], Vp_[:, 1:-1], Vp_[:, :-2]
        up = (Vp > V0) & (V0 > Vm)
        dn = (Vp < V0) & (V0 < Vm)
        dmax = torch.maximum((Vp - V0).abs(), (Vm - V0).abs())
        dmin = torch.minimum((Vp - V0).abs(), (Vm - V0).abs())
        mix = torch.where((Vp > Vm)[..., None], tp * dmax[..., None] + tm * dmin[..., None],
                          tp * dmin[..., None] + tm * dmax[..., None])
        tau = torch.where(up[..., None], tp, torch.where(dn[..., None], tm, mix))
        return tau / tau.norm(dim=-1, keepdim=True).clamp_min(1e-12), tp.norm(dim=-1), tm.norm(dim=-1)

    def forces(pa, G, ci):
        tau, ltp, ltm = tangents(Y[pa], V[pa])
        gpar = (G * tau).sum(-1, keepdim=True)
        Fn = -(G - gpar * tau) + k_spring * (ltp - ltm)[..., None] * tau
        if ci:
            imax = V[pa, 1:-1].argmax(1)
            r = torch.arange(len(pa))
            Fn[r, imax] = -G[r, imax] + 2 * gpar[r, imax] * tau[r, imax]
        return Fn

    vel = torch.zeros(npair, n_img, 12, dtype=torch.float64)
    dt = torch.full((npair,), dt0, dtype=torch.float64)
    alpha = torch.full((npair,), a0, dtype=torch.float64)
    npos = torch.zeros(npair, dtype=torch.long)
    act = torch.ones(npair, dtype=torch.bool)
    conv_it = torch.full((npair,), -1, dtype=torch.long)
    t0 = time.time()
    it = 0
    for it in range(max_it):
        if not act.any() or Pobj.n_g - n0 + int(act.sum()) * n_img > budget:
            break
        pa, F, G = energy_grad(act)
        V[pa, 1:-1] = F
        Fn = forces(pa, G, it >= ci_start)
        fmax = Fn.norm(dim=-1).max(1).values
        done = (fmax < tol) & (it >= ci_start)
        v = vel[pa]
        Pw = (Fn * v).sum((1, 2))
        fn_norm = Fn.reshape(len(pa), -1).norm(dim=1).clamp_min(1e-12)
        v_norm = v.reshape(len(pa), -1).norm(dim=1)
        v = (1 - alpha[pa])[:, None, None] * v + (alpha[pa] * v_norm / fn_norm)[:, None, None] * Fn
        pos = Pw > 0
        npos[pa] = torch.where(pos, npos[pa] + 1, torch.zeros_like(npos[pa]))
        grow = pos & (npos[pa] > n_min)
        dt[pa] = torch.where(grow, (dt[pa] * f_inc).clamp(max=dt_max), torch.where(pos, dt[pa], dt[pa] * f_dec))
        alpha[pa] = torch.where(grow, alpha[pa] * f_a, torch.where(pos, alpha[pa], torch.full_like(alpha[pa], a0)))
        v = torch.where(pos[:, None, None], v, torch.zeros_like(v))
        v = v + dt[pa][:, None, None] * Fn
        step = dt[pa][:, None, None] * v
        step = step * (step_cap / step.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
        vel[pa] = v
        upd = ~done
        Y[pa[upd], 1:-1] += step[upd]
        conv_it[pa[done]] = it
        act[pa[done]] = False
        if it % 50 == 0:
            bh = V[:, 1:-1].max(1).values - torch.maximum(V[:, 0], V[:, -1])
            log(f'it {it}: active {int(act.sum())}/{npair}; image force max p50 {float(fmax.median()):.3f}, max '
                f'{float(fmax.max()):.3f}; band barrier above higher end p50 {float(bh.clamp_min(0).median()):.2f}; '
                f'gradient rows {Pobj.n_g - n0}; {time.time() - t0:.0f} s')
    allp = torch.ones(npair, dtype=torch.bool)
    pa, F, G = energy_grad(allp)
    V[:, 1:-1] = F
    fmax_final = forces(pa, G, True).norm(dim=-1).max(1).values
    Xband = torch.stack([to_x(Y[p], torch.full((n_img + 2,), p)) for p in range(npair)])
    return dict(Y=Y, V=V, Xband=Xband, conv_it=conv_it, fmax_final=fmax_final, iterations=it + 1,
                gradient_rows=Pobj.n_g - n0)
