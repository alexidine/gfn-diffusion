"""Start-conditioned half-bridge in 2D: the rotated separable well (design note section 3.19, rung O1 in 2D).

The method, flags, loss, helper refit, rounds and outputs are those of half_bridge_1d.py (read its docstring);
only the state space changes.  The question this toy asks: does the learned bias point along e?

System: rotation angle --angle (30 degrees), e = (cos, sin), f = (-sin, cos), s = e.x, y = f.x,
    U(x) = U1(s) + (kappa / 2) y^2,   U1(s) = (s^2 - 1)^2 + 0.25 s (the 1D toy's),   kappa = --kappa (4),
beta = 5, sigma^2 = 2 / beta, start A = s_A e (s_A = the 1D A), B = {s > s_saddle}, T and dt of the 1D tables.

Ground truth.  The noise is isotropic and U separates in the orthonormal (s, y) frame, so overdamped Langevin
and its Euler-Maruyama step decouple exactly into the 1D s-process (the 1D grid tables apply verbatim, at the
same dt) and an OU process in y started at 0.  pi, p_T(.|A), the terminal weight and h all factorise:
    u*_a(x, t) = u*_s(s, t) e + u*_y(y, t) f,      u*_s = the 1D table ustar_a{a}
    u*_y(y, t) = sigma^2 a a_y m^2 y / (1 - a a_y w),   m = exp(-kappa (T - t)),  w = v_inf (1 - m^2),
        a_y = 1 / v_T - 1 / v_inf,  v_t = v_inf (1 - exp(-2 kappa t)),  v_inf = sigma^2 / (2 kappa)
      (the y terminal weight (pi_y / p_T(y|0))^a is proportional to exp(a a_y y^2 / 2); h_y is its Gaussian
       expectation given Y_t = y, and u*_y = sigma^2 d/dy log h_y)
    rev*(x, t) = rev*_s(s, t) e + rev*_y(y, t) f,  rev*_s = the 1D table rev_star,  rev*_y = kappa y - sigma^2 y / v_t.
With kappa = 4 and T = 2, a_y v_inf ~ 1e-7: u*_y ~ 0 and the exact bias points along e.

2D specifics:
  D_theta = sum_k [e_k . u_k - |u_k|^2 dt / 2] / sigma^2,   e_k = x_{k+1} - x_k - b(x_k) dt (vectors).
  Helper backward noise is isotropic, variance k / (k+1) sigma^2 dt per component.  Its refit loss is the
  per-component mean of the weighted squared residual, so the noise floor is 1, as in 1D.
  That variance is exact for the Brownian bridge, not for the OU in y: with the exact u* and the exact helper,
  delta keeps a y part that no forward drift removes (std 0.073 nats on 4096 exact-control paths; 0.003 with the
  EM chain's exact backward variance), so the 2D loss at u* sits about 0.005 nats^2 above the 1D one.
  The y closed forms are continuous-time, like the 1D tables: the EM chain's stationary y variance is
  v_inf / (1 - kappa dt / 2), 0.4% above v_inf.
  --pin ou:  pin(x, t) = b(x) - sum_{d in (e, f)} 2 H_d (d.(x - A)) d / expm1(2 H_d t),  H_e = U1''(s_A), H_f = kappa
  (its f part equals rev*_y exactly).
  Data endpoints from pi: s from the 1D grid pi (inverse CDF + jitter within a cell), y ~ N(0, v_inf);
  --data_B_share restricts s.

Readouts: the 1D ones with B on s; the endpoint-regressed log w spread uses 40 quantile bins of s_T plus a
linear term in y_T^2; KL to target and KL_fwd use the factorised u*.  Direction of the bias near the barrier,
over the points (x_k, t_k), k < N, of the scored paths with |s - s_saddle| < 0.5:
  orth_frac = E[(u.f)^2] / E[|u|^2]                                   (exact: about 0)
  angle_deg = direction of the principal axis of sum_i u_i u_i^T / |u_i| (the |u|-weighted axis of the u
              directions), in degrees within (-90, 90]                (exact: --angle)
  orth_frac_exact, angle_deg_exact: the same for the exact u*_a on the same points (the reference).
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)

BETA = 5.0
TILT = 0.25
SIG2 = 2.0 / BETA
SIG = math.sqrt(SIG2)
GEO = dict(angle=30.0, kappa=4.0, cos=math.cos(math.radians(30.0)), sin=math.sin(math.radians(30.0)))


def set_geometry(angle_deg, kappa):
    GEO.update(angle=float(angle_deg), kappa=float(kappa),
               cos=math.cos(math.radians(angle_deg)), sin=math.sin(math.radians(angle_deg)))


def to_sy(x):
    """(..., 2) -> (s, y) = (e.x, f.x)."""
    c, sn = GEO["cos"], GEO["sin"]
    return x[..., 0] * c + x[..., 1] * sn, -x[..., 0] * sn + x[..., 1] * c


def from_sy(s, y):
    """s e + y f as (..., 2)."""
    c, sn = GEO["cos"], GEO["sin"]
    return torch.stack([s * c - y * sn, s * sn + y * c], -1)


def U1(s):
    return (s ** 2 - 1) ** 2 + TILT * s


def b1(s):
    return -(4 * s * (s ** 2 - 1) + TILT)


def U(x):
    s, y = to_sy(x)
    return U1(s) + 0.5 * GEO["kappa"] * y ** 2


def bfun(x):
    s, y = to_sy(x)
    return from_sy(b1(s), -GEO["kappa"] * y)


class Net(nn.Module):
    """MLP f(x1, x2, t) -> R^2, float32 inside, zero output at initialisation.  tfeat > 0 adds sin/cos(pi j t / T)."""

    def __init__(self, width, depth, T, tfeat=0, act="silu"):
        super().__init__()
        self.tfeat = tfeat
        layers, d = [], 3 + 2 * tfeat
        A = {"silu": nn.SiLU, "tanh": nn.Tanh, "gelu": nn.GELU}[act]
        for _ in range(depth):
            layers += [nn.Linear(d, width), A()]
            d = width
        last = nn.Linear(d, 2)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*layers, last).float()
        self.T = T

    def forward(self, x, t):
        s = t / self.T
        feats = [x[..., 0], x[..., 1], s]
        for j in range(1, self.tfeat + 1):
            feats += [torch.sin(math.pi * j * s), torch.cos(math.pi * j * s)]
        z = torch.stack(feats, -1).float()
        return self.net(z).double()


class Net1(nn.Module):
    """g_psi(x_T) for the certificate penalty."""

    def __init__(self, width=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 1)).float()

    def forward(self, x):
        return self.net(x.float()).squeeze(-1).double()


class GT:
    """1D grid tables for the s-part, closed-form OU for the y-part."""

    def __init__(self, path, dev):
        d = np.load(path)
        self.dev = dev
        self.x = torch.tensor(d["x"], device=dev)
        self.x0, self.hx, self.M = float(d["x"][0]), float(d["x"][1] - d["x"][0]), d["x"].size
        self.pi = torch.tensor(d["pi"], device=dev)
        self.pT = torch.tensor(d["pT"], device=dev)
        self.A, self.xs = float(d["A"]), float(d["x_saddle"])
        self.T, self.dt = float(d["T"]), float(d["dt"])
        self.tabs = {k: torch.tensor(d[k], device=dev) for k in d.files if k.startswith(("ustar_", "rev_star"))}
        kap = GEO["kappa"]
        self.vinf = SIG2 / (2 * kap)
        self.vT = self.vinf * -math.expm1(-2 * kap * self.T)
        self.ay = 1.0 / self.vT - 1.0 / self.vinf

    def has(self, name):
        return name in self.tabs

    def interp(self, name, xs, ks):
        """Linear interpolation in s of table[name][k, :]; xs and ks broadcast to the same shape."""
        tab = self.tabs[name]
        s = ((xs - self.x0) / self.hx).clamp(0, self.M - 1 - 1e-9)
        i = s.floor().long()
        w = s - i
        flat = tab.reshape(-1)
        base = ks.expand_as(i) * self.M
        return flat[base + i] * (1 - w) + flat[base + i + 1] * w

    def uy(self, a, y, t):
        kap = GEO["kappa"]
        tau = self.T - t
        Ap = a * self.ay
        m2 = torch.exp(-2 * kap * tau)
        w = self.vinf * -torch.expm1(-2 * kap * tau)
        return SIG2 * Ap * m2 * y / (1 - Ap * w)

    def ustar(self, name, X, ks):
        """Exact control u*_a at points X (..., 2) and steps ks (broadcast to X[..., 0])."""
        s, y = to_sy(X)
        a = float(name[len("ustar_a"):])
        return from_sy(self.interp(name, s, ks), self.uy(a, y, ks.double() * self.dt))

    def revy(self, y, t):
        kap = GEO["kappa"]
        return kap * y - SIG2 * y / (self.vinf * -torch.expm1(-2 * kap * t))

    def rev(self, X, ks):
        """Physical reversal in the (e, f) frame: (rev*_s, rev*_y); rev*_s is NaN where the 1D table is masked."""
        s, y = to_sy(X)
        return self.interp("rev_star", s, ks), self.revy(y, ks.double() * self.dt)


class ExactHelper(nn.Module):
    """Helper correction that makes the helper the physical reversal: r = rev* - pin per (e, f) component
    (NaN -> 0)."""

    def __init__(self, run):
        super().__init__()
        self.run = run
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x, t):
        R = self.run
        k = (t / R.dt).round().long()
        rs, ry = R.gt.rev(x, k)
        ps, py = to_sy(R.pin(x, t))
        r_s, r_y = rs - ps, ry - py
        r_s = torch.where(torch.isfinite(r_s), r_s, torch.zeros_like(r_s))
        r_y = torch.where(torch.isfinite(r_y), r_y, torch.zeros_like(r_y))
        return from_sy(r_s, r_y)


def _dir_acc(dev):
    return dict(uf2=0.0, uu=0.0, M=torch.zeros(2, 2, device=dev), n=0)


def _dir_add(acc, u):
    """u: (m, 2) bias vectors at the near-barrier points."""
    _, uf = to_sy(u)
    acc["uf2"] += float((uf ** 2).sum())
    acc["uu"] += float((u ** 2).sum())
    nrm = u.norm(dim=-1).clamp_min(1e-300)
    acc["M"] += (u[:, :, None] * u[:, None, :] / nrm[:, None, None]).sum(0)
    acc["n"] += u.shape[0]


def _dir_finish(acc):
    orth = acc["uf2"] / acc["uu"] if acc["uu"] > 0 else float("nan")
    M = acc["M"].cpu()
    if float(torch.trace(M)) <= 0:
        return orth, float("nan")
    _, V = torch.linalg.eigh(M)
    v = V[:, -1]
    ang = math.degrees(math.atan2(float(v[1]), float(v[0])))
    if ang > 90:
        ang -= 180
    elif ang <= -90:
        ang += 180
    return orth, ang


class Run:
    def __init__(self, gt, args):
        self.gt, self.a = gt, args
        self.dev = gt.dev
        self.A, self.T, self.dt = gt.A, gt.T, gt.dt
        self.N = int(round(self.T / self.dt))
        self.tk = self.dt * torch.arange(self.N + 1, dtype=torch.float64, device=self.dev)
        self.calls_train = 0
        self.pin_kind = getattr(args, "pin", "bb")
        self.H = 12 * self.A ** 2 - 4          # U1''(s_A)
        self.Avec = from_sy(torch.tensor(self.A, device=self.dev), torch.tensor(0.0, device=self.dev))

    def pin(self, x, t):
        """Helper's default backward drift: Brownian bridge pinned at A ('bb'), or the exact reversal of the
        harmonic A well (curvatures U1''(s_A) along e, kappa along f) with the true force b(x) in place of the
        harmonic one ('ou')."""
        if self.pin_kind == "bb":
            return -(x - self.Avec) / t[..., None]
        s, y = to_sy(x)
        kap = GEO["kappa"]
        return bfun(x) - from_sy(2 * self.H * (s - self.A) / torch.expm1(2 * self.H * t),
                                 2 * kap * y / torch.expm1(2 * kap * t))

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample_forward(self, drift, n, chunk=8192):
        """drift(x, k) -> learned part of the drift at step k; returns paths (n, N+1, 2) and b (n, N, 2).
        Chunks write into preallocated outputs, so no concatenated copy is made (the draws are those of
        concatenating the chunks)."""
        N, dt, dev = self.N, self.dt, self.dev
        xs = torch.empty(n, N + 1, 2, device=dev)
        bs = torch.empty(n, N, 2, device=dev)
        for s in range(0, n, chunk):
            m = min(chunk, n - s)
            x = self.Avec.expand(m, 2).clone()
            xs[s:s + m, 0] = x
            for k in range(N):
                bk = bfun(x)
                bs[s:s + m, k] = bk
                x = x + (bk + drift(x, k)) * dt + SIG * math.sqrt(dt) * torch.randn(m, 2, device=dev)
                xs[s:s + m, k + 1] = x
        return xs, bs

    @torch.no_grad()
    def sample_endpoints(self, n, B_share=-1.0):
        gt = self.gt
        if B_share < 0:
            idx = torch.multinomial(gt.pi, n, replacement=True)
        else:
            inB = (gt.x > gt.xs).double()
            nB = int(round(B_share * n))
            parts = []
            if nB > 0:
                parts.append(torch.multinomial(gt.pi * inB, nB, replacement=True))
            if n - nB > 0:
                parts.append(torch.multinomial(gt.pi * (1 - inB), n - nB, replacement=True))
            idx = torch.cat(parts)
        s = gt.x[idx] + gt.hx * (torch.rand(n, device=self.dev) - 0.5)
        y = math.sqrt(gt.vinf) * torch.randn(n, device=self.dev)
        return from_sy(s, y)

    @torch.no_grad()
    def sample_bridge(self, n, helper=None, B_share=-1.0):
        """Backward from x_T ~ pi to A: the Brownian bridge pinned at A, plus the helper's correction r_phi
        (with the helper's pin) when a helper is given."""
        N, dt = self.N, self.dt
        x = self.sample_endpoints(n, B_share)
        xs = torch.empty(n, N + 1, 2, device=self.dev)
        xs[:, N] = x
        for k in range(N - 1, 0, -1):
            t1 = torch.full((n,), (k + 1) * dt, device=self.dev)
            drift = self.pin(x, t1) if helper is not None else -(x - self.Avec) / t1[:, None]
            if helper is not None:
                drift = drift + helper(x, t1)
            x = x + drift * dt + math.sqrt(k / (k + 1) * SIG2 * dt) * torch.randn(n, 2, device=self.dev)
            xs[:, k] = x
        xs[:, 0] = self.Avec
        return xs, bfun(xs[:, :N])

    # ------------------------------------------------------------------ path log-densities
    def log_phys(self, xs, bs):
        e = xs[:, 1:] - xs[:, :-1] - bs * self.dt
        v = SIG2 * self.dt
        return (-(e ** 2) / (2 * v) - 0.5 * math.log(2 * math.pi * v)).sum((1, 2))

    @torch.no_grad()
    def log_PB(self, helper, xs, chunk=128):
        N, dt = self.N, self.dt
        k = torch.arange(1, N, dtype=torch.float64, device=self.dev)
        t1 = (k + 1) * dt
        var = ((k / (k + 1)) * SIG2 * dt)[:, None]
        out = torch.empty(xs.shape[0], device=self.dev)
        for s in range(0, xs.shape[0], chunk):
            X = xs[s:s + chunk]
            xk1, xk = X[:, 2:], X[:, 1:N]
            tt = t1.expand(X.shape[0], N - 1)
            mean = xk1 + (self.pin(xk1, tt) + helper(xk1, tt)) * dt
            out[s:s + chunk] = (-(xk - mean) ** 2 / (2 * var) - 0.5 * torch.log(2 * math.pi * var)).sum((1, 2))
        return out

    def K(self, helper, xs, bs):
        with torch.no_grad():
            return self.log_phys(xs, bs) + BETA * U(xs[:, -1]) - self.log_PB(helper, xs)

    def D(self, fwd, xs, bs):
        """log P_F - log P_phys per path (differentiable in theta; paths detached)."""
        N = self.N
        u = fwd(xs[:, :N], self.tk[:N].expand(xs.shape[0], N))
        e = xs[:, 1:] - xs[:, :-1] - bs * self.dt
        return (((e * u).sum(-1) - 0.5 * (u * u).sum(-1) * self.dt) / SIG2).sum(1), u

    @torch.no_grad()
    def D_nograd(self, drift_tab, xs, bs, chunk=128):
        """(D, u) as in half_bridge_1d.py; unused here (readouts and kl_paths work chunk by chunk)."""
        Ds, Us = [], []
        for s in range(0, xs.shape[0], chunk):
            X, B = xs[s:s + chunk], bs[s:s + chunk]
            u = drift_tab(X[:, :self.N])
            e = X[:, 1:] - X[:, :-1] - B * self.dt
            Ds.append((((e * u).sum(-1) - 0.5 * (u * u).sum(-1) * self.dt) / SIG2).sum(1))
            Us.append(u)
        return torch.cat(Ds), torch.cat(Us)

    @torch.no_grad()
    def kl_paths(self, drift_tab, xs, name, chunk=128):
        """(beta/4) E sum_k |u - u*_name|^2 dt on the given paths."""
        N = self.N
        kk = torch.arange(N, device=self.dev)
        tot = []
        for s in range(0, xs.shape[0], chunk):
            X = xs[s:s + chunk, :N]
            tot.append(((drift_tab(X) - self.gt.ustar(name, X, kk)) ** 2).sum((1, 2)))
        return float((BETA / 4) * torch.cat(tot).mean() * self.dt)

    # ------------------------------------------------------------------ helper refit
    def fit_helper(self, helper, opt, xs, steps, m, lr_fn=None, curve=None, probe=None, probe_every=200):
        """curve: list that receives every step's loss; probe(it): called every probe_every steps."""
        n, N, dt = xs.shape[0], self.N, self.dt
        last = []
        for it in range(steps):
            if probe is not None and it % probe_every == 0:
                probe(it)
            if lr_fn is not None:
                for g in opt.param_groups:
                    g["lr"] = lr_fn(it, steps)
            p = torch.randint(n, (m,), device=self.dev)
            k = torch.randint(1, N, (m,), device=self.dev)
            xk1, xk = xs[p, k + 1], xs[p, k]
            t1 = (k + 1).double() * dt
            y = (xk - xk1) / dt - self.pin(xk1, t1)
            w = (k + 1).double() / k.double()
            loss = (w * ((y - helper(xk1, t1)) ** 2).mean(-1)).mean() * dt / SIG2
            opt.zero_grad()
            loss.backward()
            opt.step()
            if curve is not None:
                curve.append(loss.item())
            if it >= steps - 50:
                last.append(loss.item())
        if probe is not None:
            probe(steps)
        return float(np.mean(last)) if last else float("nan")

    @torch.no_grad()
    def helper_err(self, helper, xs, chunk=128):
        """(beta/4) E sum_k |rev_phi - rev*|^2 dt on the given paths, at (x_{k+1}, t_{k+1}), k = 1..N-1."""
        N, dt = self.N, self.dt
        kk = torch.arange(2, N + 1, device=self.dev)
        tt = kk.double() * dt
        tot, nmask, ntot = [], 0, 0
        for s in range(0, xs.shape[0], chunk):
            X = xs[s:s + chunk, 2:]
            T2 = tt.expand(X.shape[0], N - 1)
            rev_phi = self.pin(X, T2) + helper(X, T2)
            rs, ry = self.gt.rev(X, kk)
            ok = torch.isfinite(rs) & torch.isfinite(ry)
            rev_st = from_sy(torch.where(ok, rs, torch.zeros_like(rs)), torch.where(ok, ry, torch.zeros_like(ry)))
            d2 = torch.where(ok, ((rev_phi - rev_st) ** 2).sum(-1), torch.zeros_like(rs))
            tot.append(d2.sum(1) * dt * BETA / 4)
            nmask += int((~ok).sum())
            ntot += ok.numel()
        return float(torch.cat(tot).mean()), nmask / ntot

    # ------------------------------------------------------------------ readouts
    @torch.no_grad()
    def readouts(self, drift_tab, xs, bs, a_target, chunk=128):
        """drift_tab(X) -> u on X[:, :N] (no grad).  a_target picks the exact control to compare to."""
        gt, N, dt, dev = self.gt, self.N, self.dt, self.dev
        kk = torch.arange(N, device=dev)
        name = f"ustar_a{a_target:g}"
        have = gt.has(name)
        n = xs.shape[0]
        Ds, cost, kl = [], [], []
        acc, acc_x = _dir_acc(dev), _dir_acc(dev)
        for s in range(0, n, chunk):
            X, B = xs[s:s + chunk], bs[s:s + chunk]
            u = drift_tab(X[:, :N])
            e = X[:, 1:] - X[:, :-1] - B * dt
            Ds.append((((e * u).sum(-1) - 0.5 * (u * u).sum(-1) * dt) / SIG2).sum(1))
            cost.append((u * u).sum((1, 2)))
            sv, _ = to_sy(X[:, :N])
            near = (sv - gt.xs).abs() < 0.5
            _dir_add(acc, u[near])
            if have:
                us = gt.ustar(name, X[:, :N], kk)
                kl.append(((u - us) ** 2).sum((1, 2)))
                _dir_add(acc_x, us[near])
        logw = -torch.cat(Ds)
        sT, yT = to_sy(xs[:, -1])
        inB = (sT > gt.xs).double()
        isw = inB * torch.exp(logw)
        # endpoint regression: 40 quantile bins of s_T plus a linear term in y_T^2 (exact least squares by
        # within-bin demeaning, then one slope)
        q = torch.quantile(sT.contiguous(), torch.linspace(0, 1, 41, device=dev, dtype=torch.float64))
        bins = torch.bucketize(sT.contiguous(), q[1:-1])
        cnt = torch.bincount(bins, minlength=40).clamp(min=1)

        def demean(v):
            return v - (torch.zeros(40, device=dev).index_add_(0, bins, v) / cnt)[bins]
        lw_d, y2_d = demean(logw), demean(yT ** 2)
        slope = (lw_d * y2_d).sum() / (y2_d * y2_d).sum().clamp_min(1e-300)
        resid = lw_d - slope * y2_d
        orth, ang = _dir_finish(acc)
        out = dict(
            n=n,
            B_frac=float(inB.mean()), B_frac_se=float(inB.std() / math.sqrt(n)),
            IS_pTB=float(isw.mean()), IS_pTB_se=float(isw.std() / math.sqrt(n)),
            bias_cost=float((BETA / 4) * torch.cat(cost).mean() * dt),
            logw_spread=float(resid.std()),
            logw_y2_slope=float(slope),
            mean_logw=float(logw.mean()),
            orth_frac=orth, angle_deg=ang, n_dir=acc["n"],
        )
        if have:
            out["KL_to_target"] = float((BETA / 4) * torch.cat(kl).mean() * dt)
            out["orth_frac_exact"], out["angle_deg_exact"] = _dir_finish(acc_x)
        else:
            out["KL_to_target"] = float("nan")
            out["orth_frac_exact"], out["angle_deg_exact"] = float("nan"), float("nan")
        return out


def parse_c_sched(args):
    if args.c_sched:
        vals = [s.strip() for s in args.c_sched.split(",")]
        return [math.inf if v == "inf" else float(v) for v in vals]
    return [args.c] * (args.rounds - 1) + [math.inf]


def a_of(c):
    return 1.0 if math.isinf(c) else c / (1 + c)


def make_lr_fn(sched, lr, lr_min, warmup):
    def f(s, total):
        if sched == "const":
            return lr
        w = min(1.0, (s + 1) / max(1, warmup))
        cosv = lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))
        return max(lr / 50, cosv * w)
    return f


def y_scalars(gt):
    """Closed-form y-part of the grid scalars: KL(pi_y || p_T(y|0)) is the y share of the minimum bias cost."""
    r = gt.vinf / gt.vT
    return dict(angle_deg=GEO["angle"], kappa=GEO["kappa"], v_inf=gt.vinf, v_T=gt.vT, a_y=gt.ay,
                KL_pi_pT_y=0.5 * (r - 1 - math.log(r)))


def main():
    ap = argparse.ArgumentParser()
    base = "C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/SCRATCH/nsde_toys/out/"
    ap.add_argument("--gt", default=base + "gt_adw_b5_T2.npz")
    ap.add_argument("--out", default=base + "run_o1_2d.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--c_sched", default="", help="comma list per round, e.g. 1,1,3,9,inf; overrides --c/--rounds")
    ap.add_argument("--fwd_steps", type=int, default=400)
    ap.add_argument("--mb_on", type=int, default=64)
    ap.add_argument("--mb_off", type=int, default=64)
    ap.add_argument("--refresh_every", type=int, default=100)
    ap.add_argument("--n_refresh", type=int, default=512)
    ap.add_argument("--n_off", type=int, default=2048)
    ap.add_argument("--max_off", type=int, default=8192)
    ap.add_argument("--noise", choices=["bb", "helper"], default="bb")
    ap.add_argument("--data_B_share", type=float, default=-1.0)
    ap.add_argument("--n_fit", type=int, default=4096)
    ap.add_argument("--helper_steps", type=int, default=2000)
    ap.add_argument("--pairs", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr_min", type=float, default=0.0)
    ap.add_argument("--sched", choices=["const", "warmcos"], default="const")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the forward; >0 loads EMA weights at round end")
    ap.add_argument("--reset_opt", type=int, default=0)
    ap.add_argument("--helper_lr", type=float, default=-1.0)
    ap.add_argument("--helper_sched", choices=["const", "warmcos"], default="const")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--tfeat", type=int, default=0)
    ap.add_argument("--act", default="silu")
    ap.add_argument("--helper_width", type=int, default=-1)
    ap.add_argument("--helper_depth", type=int, default=-1)
    ap.add_argument("--cert", type=float, default=0.0)
    ap.add_argument("--n_eval", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--floors", type=int, default=1)
    ap.add_argument("--pin", choices=["bb", "ou"], default="bb", help="helper's default backward drift")
    ap.add_argument("--helper_exact", type=int, default=0, help="1: helper = the physical reversal, never fitted")
    ap.add_argument("--prefit", type=int, default=0, help="1: fit the helper on the initial physics paths before round 1")
    ap.add_argument("--helper_beta2", type=float, default=-1.0, help="helper Adam beta2; -1 = --beta2")
    ap.add_argument("--angle", type=float, default=30.0, help="rotation of the well's slow axis e, degrees")
    ap.add_argument("--kappa", type=float, default=4.0, help="curvature of the fast (y) direction")
    args = ap.parse_args()
    set_geometry(args.angle, args.kappa)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    dev = torch.device(args.device)

    gt = GT(args.gt, dev)
    R = Run(gt, args)
    N = R.N
    csched = parse_c_sched(args)
    nR = len(csched)
    hw = args.width if args.helper_width < 0 else args.helper_width
    hd = args.depth if args.helper_depth < 0 else args.helper_depth
    fwd = Net(args.width, args.depth, R.T, args.tfeat, args.act).to(dev)
    helper = ExactHelper(R).to(dev) if args.helper_exact else Net(hw, hd, R.T, args.tfeat, args.act).to(dev)
    gnet = Net1().to(dev)
    fparams = list(fwd.parameters()) + (list(gnet.parameters()) if args.cert > 0 else [])
    opt_f = torch.optim.Adam(fparams, lr=args.lr, betas=(0.9, args.beta2))
    hlr = args.lr if args.helper_lr < 0 else args.helper_lr
    hb2 = args.beta2 if args.helper_beta2 < 0 else args.helper_beta2
    opt_h = torch.optim.Adam(helper.parameters(), lr=hlr, betas=(0.9, hb2))
    # an OU pin evaluates b at x_N (and at x_1 when noising) beyond what scoring already needs
    extra = 1 if args.pin == "ou" else 0
    lr_f = make_lr_fn(args.sched, args.lr, args.lr_min, args.warmup)
    lr_h = make_lr_fn(args.helper_sched, hlr, hlr / 20, max(1, args.helper_steps // 10))
    ema = copy.deepcopy(fwd) if args.ema > 0 else None
    log = dict(args=vars(args), c_sched=[str(c) for c in csched], rounds=[])

    def drift_of(net):
        def step(x, k):
            return net(x, torch.full_like(x[..., 0], k * R.dt))

        def tab(X):
            return net(X, R.tk[:N].expand(X.shape[0], N))
        return step, tab

    curves = dict(fwd_loss=[], fwd_std_on=[], fwd_std_off=[], fwd_round=[], cert_loss=[], helper_loss=[],
                  helper_round=[], probes=[], helper_probes=[])
    log["curves"] = curves
    probe_keys = ("B_frac", "bias_cost", "KL_to_target", "orth_frac", "angle_deg", "orth_frac_exact",
                  "angle_deg_exact")
    gstep = 0
    t0 = time.time()
    step_f, _ = drift_of(fwd)
    on_x, on_b = R.sample_forward(step_f, args.n_fit)
    R.calls_train += args.n_fit * (N + extra)
    off_x = torch.empty(0, N + 1, 2, device=dev)
    off_b = torch.empty(0, N, 2, device=dev)
    if args.prefit and not args.helper_exact:
        log["prefit_loss"] = R.fit_helper(helper, opt_h, on_x, args.helper_steps, args.pairs)

    for r in range(1, nR + 1):
        c = csched[r - 1]
        a = a_of(c)
        if args.reset_opt and r > 1:
            opt_f = torch.optim.Adam(fparams, lr=args.lr, betas=(0.9, args.beta2))
        nx, nb = R.sample_bridge(args.n_off, helper if args.noise == "helper" else None, args.data_B_share)
        R.calls_train += args.n_off * (N + extra)
        off_x, off_b = torch.cat([off_x, nx])[-args.max_off:], torch.cat([off_b, nb])[-args.max_off:]
        K_on, K_off = R.K(helper, on_x, on_b), R.K(helper, off_x, off_b)
        losses = []
        step_f, tab_f = drift_of(fwd)
        for s in range(args.fwd_steps):
            if s > 0 and s % args.refresh_every == 0:
                fx, fb = R.sample_forward(step_f, args.n_refresh)
                R.calls_train += args.n_refresh * (N + extra)
                on_x = torch.cat([on_x[args.n_refresh:], fx])
                on_b = torch.cat([on_b[args.n_refresh:], fb])
                K_on = torch.cat([K_on[args.n_refresh:], R.K(helper, fx, fb)])
                pr = R.readouts(tab_f, fx, fb, a)
                curves["probes"].append(dict(step=gstep, round=r, a=a, calls_train=R.calls_train,
                                             **{k: pr[k] for k in probe_keys}))
            for g in opt_f.param_groups:
                g["lr"] = lr_f(s, args.fwd_steps)
            i_on = torch.randint(on_x.shape[0], (args.mb_on,), device=dev)
            i_off = torch.randint(off_x.shape[0], (args.mb_off,), device=dev)
            X = torch.cat([on_x[i_on], off_x[i_off]])
            Bv = torch.cat([on_b[i_on], off_b[i_off]])
            Kv = torch.cat([K_on[i_on], K_off[i_off]])
            Dv, _ = R.D(fwd, X, Bv)
            delta = Dv + a * Kv
            loss = ((delta - delta.mean()) ** 2).mean()
            if args.cert > 0:
                cl = ((-Dv - gnet(X[:, -1])) ** 2).mean()
                loss = loss + args.cert * cl
                curves["cert_loss"].append(cl.item())
            opt_f.zero_grad()
            loss.backward()
            opt_f.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), fwd.parameters()):
                        pe.mul_(args.ema).add_(p, alpha=1 - args.ema)
            losses.append(loss.item())
            with torch.no_grad():
                curves["fwd_loss"].append(loss.item())
                curves["fwd_std_on"].append(float(delta[:args.mb_on].std()))
                curves["fwd_std_off"].append(float(delta[args.mb_on:].std()))
                curves["fwd_round"].append(r)
            gstep += 1
        if ema is not None:
            fwd.load_state_dict(ema.state_dict())
        step_f, tab_f = drift_of(fwd)
        xs, bs = R.sample_forward(step_f, args.n_fit)
        R.calls_train += args.n_fit * (N + extra)
        rec = dict(round=r, c=("inf" if math.isinf(c) else c), a=a,
                   logvar_loss_last50=float(np.mean(losses[-50:])),
                   **R.readouts(tab_f, xs, bs, a))
        curves["probes"].append(dict(step=gstep, round=r, a=a, calls_train=R.calls_train,
                                     **{k: rec[k] for k in probe_keys}))
        rec["helper_err_before"], rec["helper_masked_frac"] = R.helper_err(helper, xs)
        if r < nR and not args.helper_exact:
            hstart = len(curves["helper_loss"])

            def hprobe(it, r=r, hstart=hstart):
                curves["helper_probes"].append(dict(step=hstart + it, round=r,
                                                    helper_err=R.helper_err(helper, xs[:512])[0]))

            rec["helper_fit_loss"] = R.fit_helper(helper, opt_h, xs, args.helper_steps, args.pairs,
                                                  lr_fn=lr_h if args.helper_sched != "const" else None,
                                                  curve=curves["helper_loss"], probe=hprobe)
            curves["helper_round"] += [r] * args.helper_steps
            rec["helper_err_after"], _ = R.helper_err(helper, xs)
        on_x, on_b = xs, bs
        rec["calls_train"] = R.calls_train
        rec["wall_s"] = time.time() - t0
        log["rounds"].append(rec)
        print(json.dumps(rec), flush=True)

    # final evaluation and floors (exact controls through the same evaluator); eval calls not counted
    step_f, tab_f = drift_of(fwd)
    xs, bs = R.sample_forward(step_f, args.n_eval)
    log["final"] = R.readouts(tab_f, xs, bs, 1.0)
    log["final"]["helper_err"], _ = R.helper_err(helper, xs[:4096])
    del xs, bs  # each (n_eval, N, 2) path pair is released before the next is drawn (results unchanged)
    F = log["final"]
    with torch.no_grad():
        # wall and barrier probes at t = 1, along e at y = 0 and y = +-0.3: learned drift and helper reversal
        # against the exact ones, in the (e, f) frame
        k1 = int(round(1.0 / R.dt))
        s_list, y_list = [-1.6, -1.3, -0.25, 0.5, 1.3, 1.6], [0.0, 0.3, -0.3]
        ps = torch.tensor(s_list * len(y_list), device=dev)
        py = torch.tensor([y for y in y_list for _ in s_list], device=dev)
        px = from_sy(ps, py)
        pk = torch.full_like(ps, k1, dtype=torch.long)
        pt = torch.full_like(ps, k1 * R.dt)
        F["probe_s"], F["probe_y"], F["probe_x"] = ps.tolist(), py.tolist(), px.tolist()
        for key, vec in (("u", fwd(px, pt)), ("ustar", gt.ustar("ustar_a1", px, pk)),
                         ("rev", R.pin(px, pt) + helper(px, pt))):
            ve, vf = to_sy(vec)
            F[f"probe_{key}_e"], F[f"probe_{key}_f"] = ve.tolist(), vf.tolist()
        rs, ry = gt.rev(px, pk)
        F["probe_revstar_e"], F["probe_revstar_f"] = rs.tolist(), ry.tolist()
        if args.cert > 0:
            # g learns log p_T(x|A) - log pi(x) + const = log(pT_s / pi_s)(s) - a_y y^2 / 2 + const:
            # pi-weighted RMS against it after the best constant, on the s grid x 41 y nodes
            yg = torch.linspace(-4, 4, 41, device=dev) * math.sqrt(gt.vinf)
            S, Y = torch.meshgrid(gt.x, yg, indexing="ij")
            gx = gnet(from_sy(S, Y))
            tgt = torch.log(gt.pT / gt.pi)[:, None] - 0.5 * gt.ay * Y ** 2
            w = gt.pi[:, None] * torch.exp(-Y ** 2 / (2 * gt.vinf))
            w = w / w.sum()
            dlt = gx - tgt
            cst = (w * dlt).sum()
            F["g_rms"] = float(torch.sqrt((w * (dlt - cst) ** 2).sum()))
            inB = S > gt.xs
            F["g_rms_B"] = float(torch.sqrt((w[inB] * (dlt[inB] - cst) ** 2).sum() / w[inB].sum()))
    if args.floors:
        for a in (1.0, 0.5):
            name = f"ustar_a{a:g}"

            def exact_step(x, k, name=name):
                return gt.ustar(name, x, torch.tensor(k, device=dev))

            def exact_tab(X, name=name):
                return gt.ustar(name, X, torch.arange(N, device=dev))

            ex, eb = R.sample_forward(exact_step, args.n_eval)
            log[f"floor_a{a:g}"] = R.readouts(exact_tab, ex, eb, a)
            if a == 1.0:
                with torch.no_grad():
                    # forward KL(Q || P_F) on exact-control paths (mass-covering), and the helper's error on
                    # exact paths split by endpoint basin
                    F["KL_fwd"] = R.kl_paths(tab_f, ex, name)
                    eB = to_sy(ex[:, -1])[0] > gt.xs
                    F["helper_err_exact_B"] = R.helper_err(helper, ex[eB][:4096])[0] if eB.any() else float("nan")
                    F["helper_err_exact_A"] = R.helper_err(helper, ex[~eB][:4096])[0]
            del ex, eb
    with open(os.path.join(os.path.dirname(args.gt), os.path.basename(args.gt).replace(".npz", ".json"))) as f:
        log["grid"] = json.load(f)
    log["grid_y"] = y_scalars(gt)
    log["calls_train"] = R.calls_train
    log["wall_s"] = time.time() - t0
    with open(args.out, "w") as f:
        json.dump(log, f, indent=1)
    torch.save(dict(fwd=fwd.state_dict(), helper=helper.state_dict(), gnet=gnet.state_dict()),
               args.out.replace(".json", ".pt"))
    keys = ["final", "calls_train", "wall_s"] + (["floor_a1"] if args.floors else [])
    print(json.dumps({k: log[k] for k in keys}, indent=1))
    print(json.dumps(dict(grid_piB=log["grid"]["piB"], grid_pTB=log["grid"]["pTB"],
                          grid_KL_pi_pT_s=log["grid"]["KL_pi_pT"], grid_KL_pi_pT_y=log["grid_y"]["KL_pi_pT_y"])))


if __name__ == "__main__":
    main()
