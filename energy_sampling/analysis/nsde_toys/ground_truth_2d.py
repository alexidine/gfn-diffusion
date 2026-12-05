"""Exact finite-horizon half-bridge tables on a 2D grid (segment memo docs/design/nsde_segment_losses.md, Stage 0a).

Grown from the design-agent prototype SCRATCH/nsde_design_dec04/tests/fh2d.py.  No training.

Physics: dX = b dt + sigma dW, b = -grad U, sigma^2 = 2 / beta.  Discretisation: square-root approximation (SqRA)
generator on a node grid anchored on the start A (A is a node), reflecting walls at the box edge; time by
Crank-Nicolson with a Rannacher start (two implicit-Euler half steps for each of the first two steps), step
ds = dt / sub, recorded on the trainer's grid t_k = k dt, k = 0..N.

Per variant (the exact object, or a killed one with the nodes of one channel's cut column made absorbing):
  p_t(.|A)       forward Kolmogorov from a point mass at A (killed: sub-probability)
  h(x, t)        backward Kolmogorov with terminal g = pi_kept / p_T (the minimum-bias h; h(A, 0) = 1 when exact)
  q(x, t)        backward Kolmogorov with terminal 1_B (finite-horizon committor to B under physics; exact only)
  u(x, t)        sigma^2 grad log h            (the exact control; for a killed variant, the collapsed forward)
  rev(x, t)      b + sigma^2 grad log(p_t / pi)  (the physical reversal: the exact helper), NaN where
                 p_t / pi < r_floor or p_t < p_floor at the node or a stencil neighbour
  split          expected net crossings of the cut per channel among B-landing paths of the half-bridge (QA) and of
                 physics (phys), as fh2d.py
  KL_pi_pT       the exact bias cost KL(pi_kept || p_T) (killed: of the collapsed object)
Gradients are central differences on the node grid, one-sided next to a killed node, NaN on killed nodes.
Lookups are bilinear over the finite corners of the cell (renormalised), clamped at the box; leaving the box is
counted.

Toys (tests.md section 1.1):
  sep   the rotated separable well of the 2D trainer (half_bridge_2d.py): U = U1(e.x) + (kappa/2)(f.x)^2,
        U1(s) = (s^2 - 1)^2 + 0.25 s, angle 30 deg, kappa 4, beta 5; validated against the 1D table
  R     symmetric ring U = 5 (r^2 - 1)^2 + 2 y^2 + 0.5 x, beta 3, T 2; split 0.5 by symmetry
  Rc    R + 0.3 y
  H     three-hole (Metzner-Schuette-Vanden-Eijnden), beta 3, T 5
"""
import argparse
import json
import math
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ----------------------------------------------------------------------------------------------- potentials
def _3h(X, Y):
    e1 = np.exp(-X ** 2 - (Y - 1 / 3) ** 2); e2 = np.exp(-X ** 2 - (Y - 5 / 3) ** 2)
    e3 = np.exp(-(X - 1) ** 2 - Y ** 2); e4 = np.exp(-(X + 1) ** 2 - Y ** 2)
    U = 3 * e1 - 3 * e2 - 5 * e3 - 5 * e4 + 0.2 * X ** 4 + 0.2 * (Y - 1 / 3) ** 4
    Ux = -6 * X * e1 + 6 * X * e2 + 10 * (X - 1) * e3 + 10 * (X + 1) * e4 + 0.8 * X ** 3
    Uy = -6 * (Y - 1 / 3) * e1 + 6 * (Y - 5 / 3) * e2 + 10 * Y * e3 + 10 * Y * e4 + 0.8 * (Y - 1 / 3) ** 3
    return U, Ux, Uy


def _ring(X, Y, kap=5.0, bq=2.0, c=0.0, e=0.0):
    r2m1 = X ** 2 + Y ** 2 - 1
    U = kap * r2m1 ** 2 + bq * Y ** 2 + c * Y + e * X
    return U, 4 * kap * r2m1 * X + e, 4 * kap * r2m1 * Y + 2 * bq * Y + c


def _sep(X, Y, angle=30.0, kappa=4.0, tilt=0.25):
    co, sn = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    s = X * co + Y * sn; y = -X * sn + Y * co
    U = (s ** 2 - 1) ** 2 + tilt * s + 0.5 * kappa * y ** 2
    Us = 4 * s * (s ** 2 - 1) + tilt; Uy = kappa * y
    return U, Us * co - Uy * sn, Us * sn + Uy * co


# name: potential, beta, T, dt, box, A (a point in A's basin; refined to the minimum), B point, cut x, kill names
TOYS = {
    "sep": dict(pot=_sep, beta=5.0, T=2.0, dt=2e-3, box=[(-2.3, 2.3), (-2.3, 2.3)],
                A=(-1.0299 * math.cos(math.radians(30)), -1.0299 * math.sin(math.radians(30))),
                Bpt=(0.96 * math.cos(math.radians(30)), 0.96 * math.sin(math.radians(30))), cut_x=None),
    "R": dict(pot=_ring, kw=dict(e=0.5), beta=3.0, T=2.0, dt=2e-3, box=[(-1.6, 1.6), (-1.6, 1.6)],
              A=(-1.0123, 0.0), Bpt=(0.9873, 0.0), cut_x=0.125),
    "Rc": dict(pot=_ring, kw=dict(c=0.3, e=0.5), beta=3.0, T=2.0, dt=2e-3, box=[(-1.6, 1.6), (-1.6, 1.6)],
               A=(-1.0101, -0.0667), Bpt=(0.9835, -0.0859), cut_x=0.125),
    "H": dict(pot=_3h, beta=3.0, T=5.0, dt=5e-3, box=[(-2.6, 2.6), (-2.2, 3.0)],      # tests.md used (-2,2)x(-1.5,2.5);
              # widened so force-scaled hot paths (beta_hot = 1.67) stay on the grid
              A=(-1.0481, -0.0421), Bpt=(1.0481, -0.0421), cut_x=0.0),
}


def potential(toy):
    cfg = TOYS[toy]
    kw = cfg.get("kw", {})
    return lambda X, Y: cfg["pot"](X, Y, **kw)


def refine_min(pot, x0, iters=200):
    """Newton-free descent to the nearby minimum (A and B as exact minima of the continuous potential)."""
    x = np.array(x0, float)
    for _ in range(iters):
        _, gx, gy = pot(x[0], x[1])
        x = x - 0.01 * np.array([gx, gy])
    for _ in range(50):          # Newton polish with a numerical Hessian
        _, gx, gy = pot(x[0], x[1]); g = np.array([gx, gy])
        H = hessian(pot, x)
        x = x - np.linalg.solve(H, g)
    return x


def hessian(pot, x, eps=1e-5):
    H = np.zeros((2, 2))
    for j in range(2):
        d = np.zeros(2); d[j] = eps
        _, ax, ay = pot(*(x + d)); _, bx, by = pot(*(x - d))
        H[:, j] = (np.array([ax, ay]) - np.array([bx, by])) / (2 * eps)
    return 0.5 * (H + H.T)


# ----------------------------------------------------------------------------------------------- grid pieces
def generator(U, h, beta):
    nx, ny = U.shape
    idx = np.arange(U.size).reshape(U.shape)
    c = 1.0 / (beta * h * h)
    rows, cols, vals = [], [], []
    for ax in (0, 1):
        sl_i = [slice(None)] * 2; sl_j = [slice(None)] * 2
        sl_i[ax] = slice(0, -1); sl_j[ax] = slice(1, None)
        i = idx[tuple(sl_i)].ravel(); j = idx[tuple(sl_j)].ravel()
        dU = (U[tuple(sl_j)] - U[tuple(sl_i)]).ravel()
        rows += [i, j]; cols += [j, i]
        vals += [c * np.exp(-beta * dU / 2), c * np.exp(beta * dU / 2)]
    Loff = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(U.size, U.size))
    d = -np.asarray(Loff.sum(axis=1)).ravel()
    return (Loff + sp.diags(d)).tocsr()


def basins(U):
    """Discrete steepest descent on the 8-neighbourhood: index of the local minimum each node flows to."""
    nx, ny = U.shape
    P = np.pad(U, 1, constant_values=np.inf)
    bestU = U.copy()
    I, J = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    tgt = I * ny + J
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            Un = P[1 + di:1 + di + nx, 1 + dj:1 + dj + ny]
            m = Un < bestU
            bestU = np.where(m, Un, bestU)
            tgt = np.where(m, (I + di) * ny + (J + dj), tgt)
    nxt = tgt.ravel()
    for _ in range(200):
        nn = nxt[nxt]
        if np.array_equal(nn, nxt):
            break
        nxt = nn
    return nxt.reshape(U.shape)


class CN:
    """Crank-Nicolson steps of size ds for dv/dt = M v; half_ie is one implicit-Euler step of size ds/2 (same matrix)."""

    def __init__(self, M, ds):
        Id = sp.identity(M.shape[0], format="csc")
        self.lu = spla.splu((Id - 0.5 * ds * M).tocsc())
        self.R = (Id + 0.5 * ds * M).tocsr()

    def half_ie(self, v):
        return self.lu.solve(v)

    def step(self, v):
        return self.lu.solve(self.R @ v)


def propagate(M, v0, ds, nsteps, record):
    """v at steps 0..nsteps of size ds under dv/dt = M v (Rannacher start); record(j, v) at every step."""
    s = CN(M, ds)
    v = v0.copy()
    record(0, v)
    for j in range(1, nsteps + 1):
        v = s.half_ie(s.half_ie(v)) if j <= 2 else s.step(v)
        record(j, v)
    return v


def grad_nan(F, h):
    """Central-difference gradient of F (..., nx, ny) along the last two axes; one-sided where a neighbour is NaN;
    NaN where F is NaN or both neighbours are."""
    out = []
    for ax in (-2, -1):
        n = F.shape[ax]
        def sl(a, b):
            s = [slice(None)] * F.ndim; s[ax] = slice(a, b); return tuple(s)
        fp = np.full_like(F, np.nan); fm = np.full_like(F, np.nan)
        fp[sl(0, n - 1)] = F[sl(1, n)]          # f(i+1)
        fm[sl(1, n)] = F[sl(0, n - 1)]          # f(i-1)
        c = (fp - fm) / (2 * h)
        fwd = (fp - F) / h
        bwd = (F - fm) / h
        g = np.where(np.isfinite(c), c, np.where(np.isfinite(fwd), fwd, bwd))
        g[~np.isfinite(F)] = np.nan
        out.append(g.astype(np.float32))
    return np.stack(out, -1)


# ----------------------------------------------------------------------------------------------- the solve
class Grid2D:
    """Grid, potential and the tables of the requested variants.  Variants: 'exact' and 'kill_<channel>'."""

    def __init__(self, toy, h=0.02, dt=None, T=None, beta=None, sub=1, box=None, variants=("exact",),
                 r_floor=1e-8, p_floor=1e-13, keep=("u", "rev", "logh"), force_scale=1.0, verbose=True):
        cfg = TOYS[toy]
        self.toy, self.h, self.sub = toy, float(h), int(sub)
        self.beta = float(beta if beta is not None else cfg["beta"])
        self.T = float(T if T is not None else cfg["T"])
        self.dt = float(dt if dt is not None else cfg["dt"])
        self.N = int(round(self.T / self.dt))
        self.sig2 = 2.0 / self.beta
        self.force_scale = float(force_scale)
        pot0 = potential(toy)
        self.pot = (lambda X, Y: tuple(force_scale * v for v in pot0(X, Y))) if force_scale != 1.0 else pot0
        box = box if box is not None else cfg["box"]
        A = refine_min(pot0, cfg["A"])
        self.Bmin = refine_min(pot0, cfg["Bpt"])
        kx0 = int(np.floor((A[0] - box[0][0]) / h)); kx1 = int(np.floor((box[0][1] - A[0]) / h))
        ky0 = int(np.floor((A[1] - box[1][0]) / h)); ky1 = int(np.floor((box[1][1] - A[1]) / h))
        self.xs = A[0] + h * np.arange(-kx0, kx1 + 1); self.ys = A[1] + h * np.arange(-ky0, ky1 + 1)
        self.A = np.array([self.xs[kx0], self.ys[ky0]])
        self.iA = kx0 * self.ys.size + ky0
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        self.X, self.Y = X, Y
        self.nx, self.ny = X.shape
        U, Ux, Uy = self.pot(X, Y)
        self.U = U
        self.b = np.stack([-Ux, -Uy], -1)
        self.L = generator(U, h, self.beta)
        pi = np.exp(-self.beta * (U - U.min())).ravel()
        self.pi = pi / pi.sum()
        self.logpi = np.log(self.pi).reshape(U.shape)
        lab = basins(U).ravel()
        labB = lab[np.argmin((X.ravel() - self.Bmin[0]) ** 2 + (Y.ravel() - self.Bmin[1]) ** 2)]
        labA = lab[self.iA]
        self.inB = (lab == labB).reshape(U.shape)
        self.inA = (lab == labA).reshape(U.shape)
        self.piB = float(self.pi[self.inB.ravel()].sum())
        self.wall_kT = float(self.beta * (min(U[0, :].min(), U[-1, :].min(), U[:, 0].min(), U[:, -1].min()) - U.min()))
        self.HA = hessian(pot0, self.A)
        # the cut and the channel split (rings and three-hole)
        self.cut = None
        if cfg.get("cut_x") is not None:
            ic = int(np.searchsorted(self.xs, cfg["cut_x"])) - 1
            if toy == "H":
                yy = np.linspace(-0.5, 1.3, 20001)
                ysplit = float(yy[np.argmax(pot0(np.zeros_like(yy), yy)[0])])
            else:
                ysplit = 0.0
            self.cut = dict(ic=ic, x=float(self.xs[ic] + h / 2), ysplit=ysplit)
        self.r_floor, self.p_floor = r_floor, p_floor
        self.keep = set(keep)
        self.tab = {}
        self.info = dict(toy=toy, beta=self.beta, T=self.T, dt=self.dt, N=self.N, h=self.h, sub=self.sub,
                         nodes=int(U.size), nx=int(self.nx), ny=int(self.ny), A=self.A.tolist(),
                         Bmin=self.Bmin.tolist(), piB=self.piB, wall_kT=self.wall_kT,
                         HA_eig=np.linalg.eigvalsh(self.HA).tolist(), cut=self.cut, force_scale=self.force_scale,
                         r_floor=r_floor, p_floor=p_floor)
        self.verbose = verbose
        for v in variants:
            self.solve(v)

    def kill_mask(self, variant):
        if variant == "exact":
            return None
        ch = variant.split("_", 1)[1]
        ic, ys = self.cut["ic"], self.ys
        up = ys > self.cut["ysplit"]
        rows = up if ch == "upper" else ~up
        m = np.zeros((self.nx, self.ny), bool)
        m[ic, rows] = True
        return m

    def solve(self, variant):
        t0 = time.perf_counter()
        N, sub, ds = self.N, self.sub, self.dt / self.sub
        nodes = self.U.size
        km = self.kill_mask(variant)
        keep = np.ones(nodes, bool) if km is None else ~km.ravel()
        kidx = np.flatnonzero(keep)
        LK = self.L[kidx][:, kidx].tocsr()
        inB = self.inB.ravel()[kidx]
        # forward
        logp = np.full((N + 1, nodes), np.nan, np.float32)
        p_raw_min = [np.inf]

        def rec_f(j, v):
            if j % sub == 0:
                full = np.zeros(nodes); full[kidx] = v
                p_raw_min[0] = min(p_raw_min[0], float(v.min()))
                with np.errstate(divide="ignore", invalid="ignore"):
                    lp = np.log(np.where(full > 0, full, np.nan))
                lp[~keep] = np.nan
                logp[j // sub] = lp
        pos = -np.ones(nodes, np.int64); pos[kidx] = np.arange(kidx.size)
        p0 = np.zeros(kidx.size); p0[pos[self.iA]] = 1.0
        pT = propagate(LK.T.tocsr(), p0, ds, N * sub, rec_f)
        t_f = time.perf_counter() - t0
        # backward: terminals g = pi_kept / p_T (floored), g 1_B (Q_A's B-landing paths) and 1_B (physics)
        piK = self.pi[kidx]
        floor = 1e-30 * piK
        g = piK / np.maximum(pT, floor)
        capped = float(piK[pT < floor].sum())
        HT = np.stack([g, g * inB, inB.astype(float)], 1)
        logh = np.full((N + 1, nodes), np.nan, np.float32)
        logq = np.full((N + 1, nodes), np.nan, np.float32) if (variant == "exact" and "logq" in self.keep) else None
        cutrec = None
        if self.cut is not None:
            ic, ny = self.cut["ic"], self.ny
            left = ic * ny + np.arange(ny); right = (ic + 1) * ny + np.arange(ny)
            cutrec = dict(left=left, right=right, hl=np.zeros((N + 1, ny, 3)), hr=np.zeros((N + 1, ny, 3)))
        h_raw_min = [np.inf]
        mart = {}
        chk = {0, N // 2, N}

        def rec_b(j, v):
            if j % sub:
                return
            k = N - j // sub
            h_raw_min[0] = min(h_raw_min[0], float(v[:, 0].min()))
            full = np.full((nodes, 3), np.nan); full[kidx] = v
            with np.errstate(divide="ignore", invalid="ignore"):
                logh[k] = np.log(np.where(full[:, 0] > 0, full[:, 0], np.nan))
                if logq is not None:
                    logq[k] = np.log(np.where(full[:, 2] > 0, full[:, 2], np.nan))
            if cutrec is not None:
                cutrec["hl"][k] = np.nan_to_num(full[cutrec["left"]], nan=0.0)
                cutrec["hr"][k] = np.nan_to_num(full[cutrec["right"]], nan=0.0)
            if k in chk:
                pk = np.exp(np.nan_to_num(logp[k].astype(np.float64), nan=-np.inf))
                mart[k] = float(np.nansum(pk * full[:, 0]))
        t1 = time.perf_counter()
        H0 = propagate(LK, HT, ds, N * sub, rec_b)
        t_b = time.perf_counter() - t1
        pin = piK / piK.sum()
        m_ = pin > 0
        res = dict(t_forward_s=t_f, t_backward_s=t_b, h_A0=float(H0[pos[self.iA], 0]),
                   martingale_sum_p_h=[mart[k] for k in sorted(mart)], p_raw_min=p_raw_min[0],
                   h_raw_min=h_raw_min[0], capped_pi_mass=capped, pT_mass=float(pT.sum()),
                   pT_B=float(pT[inB].sum()), killed_pi_mass=float(1.0 - piK.sum()),
                   KL_pi_pT=float(np.sum(pin[m_] * (np.log(pin[m_]) - np.log(np.maximum(pT[m_], 1e-30 * pin[m_]))))))
        if cutrec is not None:
            res.update(self.split_at_cut(logp, cutrec))
        shp = (N + 1, self.nx, self.ny)
        logp = logp.reshape(shp); logh = logh.reshape(shp)
        T = {}
        if "logh" in self.keep:
            T["logh"] = logh
        if "logp" in self.keep:
            T["logp"] = logp
        if logq is not None:
            T["logq"] = logq.reshape(shp)
        if "u" in self.keep:
            T["u"] = self.sig2 * grad_nan(logh, self.h)
        if "rev" in self.keep:
            logr = logp - self.logpi[None].astype(np.float32)
            bad = ~np.isfinite(logp) | (logr < np.log(self.r_floor)) | (logp < np.log(self.p_floor))
            logr = np.where(bad, np.nan, logr).astype(np.float32)
            T["rev"] = (self.b[None].astype(np.float32) + self.sig2 * grad_nan(logr, self.h)).astype(np.float32)
        if "gradlogq" in self.keep and logq is not None:
            T["gradlogq"] = grad_nan(logq.reshape(shp), self.h)
        self.tab[variant] = T
        res["t_total_s"] = time.perf_counter() - t0
        self.info[variant] = res
        if self.verbose:
            print(f"[{self.toy} {variant}] solved in {res['t_total_s']:.1f} s; KL {res['KL_pi_pT']:.4f}; "
                  f"h(A,0) {res['h_A0']:.6f}; mart {[round(m, 7) for m in res['martingale_sum_p_h']]}; "
                  f"p_raw_min {p_raw_min[0]:.2e}; h_raw_min {h_raw_min[0]:.2e}", flush=True)

    def split_at_cut(self, logp, cutrec):
        """Net crossings of the cut per channel among B-landing paths of Q_A (terminal g 1_B) and of physics
        (terminal 1_B): F_c = int sum_{cut edges in c} [p_t(i) L_ij h(j, t) - p_t(j) L_ji h(i, t)] dt, trapezoid on
        the trainer's time grid (fh2d.py integrated on the CN grid; equal when sub = 1)."""
        left, right = cutrec["left"], cutrec["right"]
        up = self.ys > self.cut["ysplit"]
        L_lr = np.asarray(self.L[left, right]).ravel(); L_rl = np.asarray(self.L[right, left]).ravel()
        pl = np.exp(np.nan_to_num(logp[:, left].astype(np.float64), nan=-np.inf))
        pr = np.exp(np.nan_to_num(logp[:, right].astype(np.float64), nan=-np.inf))
        out = {}
        for col, tag in ((1, "QA"), (2, "phys")):
            f = pl * L_lr[None] * cutrec["hr"][:, :, col] - pr * L_rl[None] * cutrec["hl"][:, :, col]
            F = np.trapezoid(f, dx=self.dt, axis=0)
            tot = F.sum()
            out[f"{tag}_net_total"] = float(tot)
            out[f"{tag}_upper_share"] = float(F[up].sum() / tot) if tot != 0 else float("nan")
        return out

    # ------------------------------------------------------------------------------------------- lookups
    def lookup(self, name, variant, k, P, count=None):
        """Bilinear value of table[name] at slice k (int or int array matching P's rows) and points P (n, 2),
        over the finite corners of each cell.  Points outside the box are clamped; count['out'] counts them."""
        tab = self.tab[variant][name]
        fx = (P[:, 0] - self.xs[0]) / self.h; fy = (P[:, 1] - self.ys[0]) / self.h
        if count is not None:
            count["out"] = count.get("out", 0) + int(np.sum((fx < 0) | (fx > self.nx - 1) | (fy < 0) | (fy > self.ny - 1)))
            count["n"] = count.get("n", 0) + P.shape[0]
        fx = np.clip(fx, 0, self.nx - 1 - 1e-9); fy = np.clip(fy, 0, self.ny - 1 - 1e-9)
        i = fx.astype(np.int64); j = fy.astype(np.int64)
        wx = fx - i; wy = fy - j
        flat = tab.reshape(tab.shape[0], self.nx * self.ny, -1)
        kk = np.broadcast_to(np.asarray(k), i.shape)
        base = i * self.ny + j
        vals = [flat[kk, base], flat[kk, base + self.ny], flat[kk, base + 1], flat[kk, base + self.ny + 1]]
        ws = [(1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy]
        num = 0.0; den = 0.0
        for v, w in zip(vals, ws):
            ok = np.isfinite(v).all(-1)
            wv = np.where(ok, w, 0.0)
            num = num + wv[:, None] * np.where(ok[:, None], v, 0.0)
            den = den + wv
        with np.errstate(invalid="ignore", divide="ignore"):
            out = num / den[:, None]
        out[den == 0] = np.nan
        return out if tab.ndim == 4 else out[:, 0]

    def force(self, P):
        _, gx, gy = self.pot(P[:, 0], P[:, 1])
        return np.stack([-gx, -gy], -1)

    def energy(self, P):
        return self.pot(P[:, 0], P[:, 1])[0]

    def in_B(self, P):
        i = np.clip(np.rint((P[:, 0] - self.xs[0]) / self.h).astype(np.int64), 0, self.nx - 1)
        j = np.clip(np.rint((P[:, 1] - self.ys[0]) / self.h).astype(np.int64), 0, self.ny - 1)
        return self.inB[i, j]

    def pin(self, P, t):
        """The OU pin: the true force plus the exact reversal of the harmonic A well (Hessian eigenbasis)."""
        w, V = np.linalg.eigh(self.HA)
        d = P - self.A
        out = self.force(P)
        for a in range(2):
            proj = d @ V[:, a]
            out = out - (2 * w[a] * proj / np.expm1(2 * w[a] * t))[:, None] * V[:, a][None]
        return out


# ----------------------------------------------------------------------------------------------- validation 0a
def check_sep(h, sub=1):
    """Compare the 2D grid's u* and log h with the 1D table on the rotated separable well, weighted by the
    half-bridge marginal q_t = p_t h_t at every 50th slice."""
    import os
    G = Grid2D("sep", h=h, sub=sub, keep=("u", "logh", "logp"))
    d = np.load(os.path.join(os.path.dirname(__file__), "../../SCRATCH/nsde_toys/out/gt_adw_b5_T2.npz"))
    x1 = d["x"]; us1 = d["ustar_a1"]; lh1 = d["logH_a1"]
    co, sn = math.cos(math.radians(30)), math.sin(math.radians(30))
    S = G.X * co + G.Y * sn; Yf = -G.X * sn + G.Y * co
    rows = []
    for k in range(50, G.N + 1, 50):
        lp = G.tab["exact"]["logp"][k].astype(np.float64); lh = G.tab["exact"]["logh"][k].astype(np.float64)
        q = np.exp(np.nan_to_num(lp + lh, nan=-np.inf)); q /= q.sum()
        u = G.tab["exact"]["u"][k].astype(np.float64)
        us2 = u[..., 0] * co + u[..., 1] * sn; uy2 = -u[..., 0] * sn + u[..., 1] * co
        us_ref = np.interp(S, x1, us1[k]); lh_ref = np.interp(S, x1, lh1[k])
        ok = np.isfinite(us2) & np.isfinite(lh) & (q > 0)
        w = q[ok]
        e_s = math.sqrt(np.sum(w * (us2[ok] - us_ref[ok]) ** 2)); n_s = math.sqrt(np.sum(w * us_ref[ok] ** 2))
        e_y = math.sqrt(np.sum(w * uy2[ok] ** 2))
        dl = lh[ok] - lh_ref[ok]; e_l = math.sqrt(np.sum(w * (dl - np.sum(w * dl)) ** 2))
        bar = ok & (np.abs(S - float(d["x_saddle"])) < 0.5)          # the barrier region, where B-landing paths cross
        wb = q[bar] / q[bar].sum()
        eb = math.sqrt(np.sum(wb * (us2[bar] - us_ref[bar]) ** 2)); nb = math.sqrt(np.sum(wb * us_ref[bar] ** 2))
        rows.append(dict(t=k * G.dt, rms_us_err=e_s, rms_us=n_s, rms_uy=e_y, rms_logh_err=e_l, logh_offset=float(np.sum(w * dl)),
                         barrier_rms_us_err=eb, barrier_rms_us=nb, barrier_q_mass=float(q[bar].sum())))
    return G.info, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sep", "split"])
    ap.add_argument("--toy", default="R")
    ap.add_argument("--h", type=float, default=0.02)
    ap.add_argument("--sub", type=int, default=1)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--kill", default="")
    ap.add_argument("--box", default="", help="x0,x1,y0,y1 (default: the toy's)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.what == "sep":
        info, rows = check_sep(a.h, a.sub)
        print(json.dumps(info, indent=1))
        print("t; q-weighted RMS of u_s error, of u_s, of u_f; RMS log h error about its mean; same u_s pair on the barrier region "
              "|s - s_saddle| < 0.5 and its q mass")
        for r in rows:
            print(f"{r['t']:6.2f} {r['rms_us_err']:10.5f} {r['rms_us']:8.4f} {r['rms_uy']:9.5f} {r['rms_logh_err']:9.5f} | "
                  f"{r['barrier_rms_us_err']:9.5f} {r['barrier_rms_us']:8.4f} {r['barrier_q_mass']:.2e}")
        res = dict(info=info, rows=rows)
    else:
        variants = ("exact",) + tuple(f"kill_{c}" for c in a.kill.split(",") if c)
        box = None
        if a.box:
            b = [float(v) for v in a.box.split(",")]; box = [(b[0], b[1]), (b[2], b[3])]
        G = Grid2D(a.toy, h=a.h, sub=a.sub, dt=a.dt, T=a.T, variants=variants, keep=("logq",), box=box)
        res = G.info
        print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
