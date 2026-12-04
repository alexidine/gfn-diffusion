"""Start-conditioned half-bridge in d dimensions: the 2D rotated separable well plus d - 2 non-reactive OU
directions.  half_bridge_2d.py with --dim; at --dim 2 it makes that script's draws and readouts.

The method, flags, loss, helper refit, rounds and outputs are those of half_bridge_2d.py (read its docstring and
half_bridge_1d.py's); only the state space changes.  The question this toy asks: does the method's accuracy
(endpoint mass in B, KL to the exact drift) degrade as non-reactive dimensions are added?

System: x in R^d, d = --dim >= 2.  e = (cos, sin, 0, ..., 0) at --angle in the (x1, x2) plane, s = e.x.  The
complement of e is spanned by f = (-sin, cos, 0, ..., 0) and the unit vectors of x3..xd; y = (f.x, x3, ..., xd)
in R^(d-1), and
    U(x) = U1(s) + (kappa / 2) |y|^2,
so every complement direction is the 2D script's y: an independent OU process with curvature kappa started at 0.
Ground truth: the 2D formulas, with u*_y, rev*_y and the y terminal weight applied per complement component (they
factorise across the d - 1 directions):
    u*_a(x, t) = u*_s(s, t) e + sum_j u*_y(y_j, t) f_j,     rev*(x, t) = rev*_s(s, t) e + sum_j rev*_y(y_j, t) f_j.
--pin ou:  pin(x, t) = b(x) - 2 H_e (s - s_A) e / expm1(2 H_e t) - sum_j 2 kappa y_j f_j / expm1(2 kappa t),
  H_e = U1''(s_A).  Its complement part, -kappa y_j - 2 kappa y_j / expm1(2 kappa t), equals
  rev*_y(y_j, t) = kappa y_j - sigma^2 y_j / v_t identically (sigma^2 / v_t = 2 kappa / (1 - exp(-2 kappa t))),
  so the helper has only the e part to learn.
--pin bb:  the Brownian bridge to A in all d dims; the helper must learn the OU reversal in every complement
  direction.
--helper_var bb:  the helper's backward step x_k | x_{k+1} has the Brownian-bridge variance k/(k+1) sigma^2 dt in
  every dimension (the 1D script's).
--helper_var ou:  the exact step variance of the Euler-Maruyama harmonic chain started at the pin,
  sigma^2 dt v_k / v_{k+1} with v_k = sum_{j<k} (1 - c dt)^(2j), c = U1''(s_A) along e (the OU pin's curvature) and
  c = kappa on every complement direction (axis-aligned in the (e, complement) frame).  Used by the helper sampler
  (noised data paths), log_PB and the refit's regression weights, with either pin; the Brownian-bridge noising
  (--noise bb) keeps k/(k+1).  The bb width adds about 0.70 kappa dt to Var delta per harmonic direction, which no
  drift can cancel (var_floor_check.py).  The exact helper's mean stays the continuous-time reversal for both.
Data endpoints: s from the 1D grid pi, y ~ N(0, v_inf I_(d-1)).  Networks take and return d-vectors.

Readouts (every KL and helper-error readout uses the exact quantities in all d dims):
  the 2D ones; the endpoint regression's linear term is in |y_T|^2 (the exact log w's y part is a_y |y_T|^2 / 2
  for every d);
  orth_frac   = E|u - (u.e) e|^2 / E|u|^2, the whole complement                            (exact: about 0)
  angle_deg   = the 2D readout on the in-plane components p = (u1, u2): principal axis of
                sum_i p_i p_i^T / |p_i|, in degrees within (-90, 90]                        (exact: --angle)
  axis_cos    = |cos| between e and the principal axis of the d-dim sum_i u_i u_i^T / |u_i|   (exact: 1)
  u_extra_rms = RMS of u over the components x3..xd, per component                         (exact: about 0;
                NaN at d = 2)
  each with an _exact twin on the same near-barrier points.
  helper_err_e / helper_err_perp (round records, before and after the refit, and final): the helper error split
  into its e part and its complement part (they sum to helper_err).
  With --cert: g_rms and g_rms_B stay on the (s, f) slice with x3..xd = 0; g_rms_mc is g against
  log p_T(x|A) - log pi(x) + const over 2e4 endpoint draws from pi in all d dims (own generator; pi-weighted RMS
  after the best constant).
  probe_{u,ustar,rev}_xrms (d > 2): RMS over x3..xd at the wall and barrier probe points (which sit at x3..xd = 0).
  Round records carry fwd_step_s: wall time per forward optimiser step, refresh draws and their probes excluded.

Memory: a path tensor is n x (N + 1) x d float64, 8 kB per path per dimension at N = 1000.  The final evaluation
and the floors stream their n_eval paths in chunks of 8192 * 2 / d paths (8192 at d = 2, as in the 2D script)
and keep per-path scalars only.  Training holds n_fit + max_off paths (plus n_fit at a round end) with their
b(x): about 10240 x 1001 x d x 16 bytes at the production recipe (0.3 GB at d = 2, 5.2 GB at d = 32; 3.1 GB at
d = 32 with wave 9's --max_off 2048).  log_phys works in chunks of 128 paths, the bridge sampler's b(x) in sampling
chunks, and the data-path set drops its evicted paths before each draw.  On CPU, this repo env's torch (2.8, Windows)
did not reuse freed ~1 GB tensors under multi-threaded ops, so each refresh's rebuilt on-policy pool adds about
its size to the process: the wave-9 recipe at d = 32 passed 6 GB within round 1 on CPU (2026-12-03).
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
    """(..., d) -> (s, y): s = e.x (...), y = (f.x, x3, ..., xd) (..., d - 1)."""
    c, sn = GEO["cos"], GEO["sin"]
    yf = -x[..., 0] * sn + x[..., 1] * c
    return x[..., 0] * c + x[..., 1] * sn, torch.cat([yf[..., None], x[..., 2:]], -1)


def from_sy(s, y):
    """s e + y_1 f + sum_{j > 1} y_j e_{j+1} as (..., d), d = y.shape[-1] + 1."""
    c, sn = GEO["cos"], GEO["sin"]
    x12 = torch.stack([s * c - y[..., 0] * sn, s * sn + y[..., 0] * c], -1)
    rest = y[..., 1:]
    return torch.cat([x12, rest.expand(x12.shape[:-1] + rest.shape[-1:])], -1)


def from_s_f(s, yf, d):
    """s e + yf f in R^d with x3..xd = 0 (s and yf broadcast)."""
    s, yf = torch.broadcast_tensors(torch.as_tensor(s), torch.as_tensor(yf))
    return from_sy(s, torch.cat([yf[..., None], torch.zeros(yf.shape + (d - 2,), device=yf.device)], -1))


def U1(s):
    return (s ** 2 - 1) ** 2 + TILT * s


def b1(s):
    return -(4 * s * (s ** 2 - 1) + TILT)


def U(x):
    s, y = to_sy(x)
    return U1(s) + 0.5 * GEO["kappa"] * (y ** 2).sum(-1)


def bfun(x):
    s, y = to_sy(x)
    return from_sy(b1(s), -GEO["kappa"] * y)


class Net(nn.Module):
    """MLP f(x1..xd, t) -> R^d, float32 inside, zero output at initialisation.  tfeat > 0 adds sin/cos(pi j t / T)."""

    def __init__(self, width, depth, T, tfeat=0, act="silu", dim=2):
        super().__init__()
        self.tfeat, self.dim = tfeat, dim
        layers, din = [], dim + 1 + 2 * tfeat
        A = {"silu": nn.SiLU, "tanh": nn.Tanh, "gelu": nn.GELU}[act]
        for _ in range(depth):
            layers += [nn.Linear(din, width), A()]
            din = width
        last = nn.Linear(din, dim)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*layers, last).float()
        self.T = T

    def forward(self, x, t):
        s = t / self.T
        feats = [x[..., i] for i in range(self.dim)] + [s]
        for j in range(1, self.tfeat + 1):
            feats += [torch.sin(math.pi * j * s), torch.cos(math.pi * j * s)]
        z = torch.stack(feats, -1).float()
        return self.net(z).double()


class Net1(nn.Module):
    """g_psi(x_T) for the certificate penalty."""

    def __init__(self, width=32, dim=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 1)).float()

    def forward(self, x):
        return self.net(x.float()).squeeze(-1).double()


class GT:
    """1D grid tables for the s-part, closed-form OU per complement component for the y-part."""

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
        """u*_y per component; t broadcasts against y (callers give it a trailing axis)."""
        kap = GEO["kappa"]
        tau = self.T - t
        Ap = a * self.ay
        m2 = torch.exp(-2 * kap * tau)
        w = self.vinf * -torch.expm1(-2 * kap * tau)
        return SIG2 * Ap * m2 * y / (1 - Ap * w)

    def ustar(self, name, X, ks):
        """Exact control u*_a at points X (..., d) and steps ks (broadcast to X[..., 0])."""
        s, y = to_sy(X)
        a = float(name[len("ustar_a"):])
        return from_sy(self.interp(name, s, ks), self.uy(a, y, (ks.double() * self.dt)[..., None]))

    def revy(self, y, t):
        kap = GEO["kappa"]
        return kap * y - SIG2 * y / (self.vinf * -torch.expm1(-2 * kap * t))

    def rev(self, X, ks):
        """Physical reversal in the (e, complement) frame: (rev*_s (...), rev*_y (..., d - 1)); rev*_s is NaN
        where the 1D table is masked."""
        s, y = to_sy(X)
        return self.interp("rev_star", s, ks), self.revy(y, (ks.double() * self.dt)[..., None])


class ExactHelper(nn.Module):
    """Helper correction that makes the helper the physical reversal: r = rev* - pin per (e, complement)
    component (NaN -> 0)."""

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


def _dir_acc(d, dev):
    return dict(uf2=0.0, uu=0.0, ux2=0.0, M=torch.zeros(d, d, device=dev), Mp=torch.zeros(2, 2, device=dev), n=0)


def _dir_add(acc, u):
    """u: (m, d) bias vectors at the near-barrier points."""
    _, uy = to_sy(u)
    acc["uf2"] += float((uy ** 2).sum())
    acc["uu"] += float((u ** 2).sum())
    acc["ux2"] += float((u[:, 2:] ** 2).sum())
    nrm = u.norm(dim=-1).clamp_min(1e-300)
    acc["M"] += (u / nrm[:, None]).T @ u
    p = u[:, :2]
    nrm_p = p.norm(dim=-1).clamp_min(1e-300)
    acc["Mp"] += (p[:, :, None] * p[:, None, :] / nrm_p[:, None, None]).sum(0)
    acc["n"] += u.shape[0]


def _dir_finish(acc):
    d = acc["M"].shape[0]
    out = dict(orth_frac=acc["uf2"] / acc["uu"] if acc["uu"] > 0 else float("nan"), angle_deg=float("nan"),
               axis_cos=float("nan"),
               u_extra_rms=math.sqrt(acc["ux2"] / (acc["n"] * (d - 2))) if d > 2 and acc["n"] > 0 else float("nan"))
    Mp, M = acc["Mp"].cpu(), acc["M"].cpu()
    if float(torch.trace(Mp)) > 0:
        _, V = torch.linalg.eigh(Mp)
        v = V[:, -1]
        ang = math.degrees(math.atan2(float(v[1]), float(v[0])))
        if ang > 90:
            ang -= 180
        elif ang <= -90:
            ang += 180
        out["angle_deg"] = ang
    if float(torch.trace(M)) > 0:
        _, V = torch.linalg.eigh(M)
        v = V[:, -1]
        out["axis_cos"] = abs(float(v[0]) * GEO["cos"] + float(v[1]) * GEO["sin"])
    return out


def _herr_combine(parts):
    """Combines helper_err_sums outputs over chunks: (total, masked fraction, e part, complement part)."""
    tot = torch.cat([p[0] for p in parts])
    nm, nt = sum(p[3] for p in parts), sum(p[4] for p in parts)
    return float(tot.mean()), nm / nt, float(torch.cat([p[1] for p in parts]).mean()), \
        float(torch.cat([p[2] for p in parts]).mean())


class Run:
    def __init__(self, gt, args):
        self.gt, self.a = gt, args
        self.dev = gt.dev
        self.A, self.T, self.dt = gt.A, gt.T, gt.dt
        self.N = int(round(self.T / self.dt))
        self.d = int(getattr(args, "dim", 2))
        assert self.d >= 2, "--dim must be at least 2"
        self.tk = self.dt * torch.arange(self.N + 1, dtype=torch.float64, device=self.dev)
        self.calls_train = 0
        self.pin_kind = getattr(args, "pin", "bb")
        self.hvar = getattr(args, "helper_var", "bb")
        self.H = 12 * self.A ** 2 - 4          # U1''(s_A)
        self.Avec = from_sy(torch.tensor(self.A, device=self.dev), torch.zeros(self.d - 1, device=self.dev))
        # paths per sampling chunk: 8192 at d = 2 (the 2D script's), the same memory per chunk at larger d
        self.chunk = max(128, (8192 * 2 // self.d) // 128 * 128)

    def pin(self, x, t):
        """Helper's default backward drift: Brownian bridge pinned at A ('bb'), or the exact reversal of the
        harmonic A well (curvature U1''(s_A) along e, kappa on the whole complement) with the true force b(x) in
        place of the harmonic one ('ou')."""
        if self.pin_kind == "bb":
            return -(x - self.Avec) / t[..., None]
        s, y = to_sy(x)
        kap = GEO["kappa"]
        return bfun(x) - from_sy(2 * self.H * (s - self.A) / torch.expm1(2 * self.H * t),
                                 2 * kap * y / torch.expm1(2 * kap * t)[..., None])

    def hfac(self, k):
        """Helper step variance of x_k | x_{k+1} over sigma^2 dt, (e part, complement part), for float tensor k:
        k / (k + 1) ('bb'), or v_k / v_{k+1} of the harmonic Euler chain from the pin ('ou')."""
        if self.hvar == "bb":
            return k / (k + 1), k / (k + 1)

        def f(c):
            l2 = 2 * math.log1p(-c * self.dt)
            return torch.expm1(k * l2) / torch.expm1((k + 1) * l2)
        return f(self.H), f(GEO["kappa"])

    def hnoise(self, z, k):
        """The helper's step noise at step k from standard normals z (..., d), per (e, complement) component."""
        ce, cy = self.hfac(torch.tensor(float(k), device=self.dev))
        zs, zy = to_sy(z)
        return from_sy(torch.sqrt(ce * SIG2 * self.dt) * zs, torch.sqrt(cy * SIG2 * self.dt) * zy)

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def _draw(self, drift, xs, bs):
        """Fills xs (m, N+1, d) and bs (m, N, d) with one batch of forward paths from A."""
        m, dt = xs.shape[0], self.dt
        x = self.Avec.expand(m, self.d).clone()
        xs[:, 0] = x
        for k in range(self.N):
            bk = bfun(x)
            bs[:, k] = bk
            x = x + (bk + drift(x, k)) * dt + SIG * math.sqrt(dt) * torch.randn(m, self.d, device=self.dev)
            xs[:, k + 1] = x

    @torch.no_grad()
    def sample_forward(self, drift, n, chunk=None):
        """drift(x, k) -> learned part of the drift at step k; returns paths (n, N+1, d) and b (n, N, d).
        Chunks write into preallocated outputs, so no concatenated copy is made."""
        chunk = chunk or self.chunk
        xs = torch.empty(n, self.N + 1, self.d, device=self.dev)
        bs = torch.empty(n, self.N, self.d, device=self.dev)
        for s in range(0, n, chunk):
            m = min(chunk, n - s)
            self._draw(drift, xs[s:s + m], bs[s:s + m])
        return xs, bs

    @torch.no_grad()
    def forward_chunks(self, drift, n, chunk=None):
        """Yields the chunks of sample_forward(drift, n) one at a time (the same draws), never holding all n."""
        chunk = chunk or self.chunk
        for s in range(0, n, chunk):
            m = min(chunk, n - s)
            xs = torch.empty(m, self.N + 1, self.d, device=self.dev)
            bs = torch.empty(m, self.N, self.d, device=self.dev)
            self._draw(drift, xs, bs)
            yield xs, bs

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
        y = math.sqrt(gt.vinf) * torch.randn(n, self.d - 1, device=self.dev)
        return from_sy(s, y)

    @torch.no_grad()
    def sample_bridge(self, n, helper=None, B_share=-1.0):
        """Backward from x_T ~ pi to A: the Brownian bridge pinned at A, plus the helper's correction r_phi
        (with the helper's pin) when a helper is given."""
        N, dt = self.N, self.dt
        x = self.sample_endpoints(n, B_share)
        xs = torch.empty(n, N + 1, self.d, device=self.dev)
        xs[:, N] = x
        for k in range(N - 1, 0, -1):
            t1 = torch.full((n,), (k + 1) * dt, device=self.dev)
            drift = self.pin(x, t1) if helper is not None else -(x - self.Avec) / t1[:, None]
            if helper is not None:
                drift = drift + helper(x, t1)
            if helper is None or self.hvar == "bb":
                x = x + drift * dt + math.sqrt(k / (k + 1) * SIG2 * dt) * torch.randn(n, self.d, device=self.dev)
            else:
                x = x + drift * dt + self.hnoise(torch.randn(n, self.d, device=self.dev), k)
            xs[:, k] = x
        xs[:, 0] = self.Avec
        bs = torch.empty(n, N, self.d, device=self.dev)
        for s in range(0, n, self.chunk):      # chunked: b(x) makes several path-sized temporaries
            bs[s:s + self.chunk] = bfun(xs[s:s + self.chunk, :N])
        return xs, bs

    # ------------------------------------------------------------------ path log-densities
    def log_phys(self, xs, bs, chunk=128):
        v = SIG2 * self.dt
        out = torch.empty(xs.shape[0], device=self.dev)
        for s in range(0, xs.shape[0], chunk):
            e = xs[s:s + chunk, 1:] - xs[s:s + chunk, :-1] - bs[s:s + chunk] * self.dt
            out[s:s + chunk] = (-(e ** 2) / (2 * v) - 0.5 * math.log(2 * math.pi * v)).sum((1, 2))
        return out

    @torch.no_grad()
    def log_PB(self, helper, xs, chunk=128):
        N, dt = self.N, self.dt
        k = torch.arange(1, N, dtype=torch.float64, device=self.dev)
        t1 = (k + 1) * dt
        var = ((k / (k + 1)) * SIG2 * dt)[:, None]
        ve, vy = (c * SIG2 * dt for c in self.hfac(k))
        out = torch.empty(xs.shape[0], device=self.dev)
        for s in range(0, xs.shape[0], chunk):
            X = xs[s:s + chunk]
            xk1, xk = X[:, 2:], X[:, 1:N]
            tt = t1.expand(X.shape[0], N - 1)
            mean = xk1 + (self.pin(xk1, tt) + helper(xk1, tt)) * dt
            if self.hvar == "bb":
                out[s:s + chunk] = (-(xk - mean) ** 2 / (2 * var) - 0.5 * torch.log(2 * math.pi * var)).sum((1, 2))
            else:
                rs, ry = to_sy(xk - mean)
                out[s:s + chunk] = (-rs ** 2 / (2 * ve) - 0.5 * torch.log(2 * math.pi * ve)).sum(1) + \
                    (-ry ** 2 / (2 * vy[:, None]) - 0.5 * torch.log(2 * math.pi * vy[:, None])).sum((1, 2))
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
    def kl_path_sums(self, drift_tab, xs, name, chunk=128):
        """Per path sum_k |u - u*_name|^2 (all d components); (beta/4) dt times their mean is the KL."""
        N = self.N
        kk = torch.arange(N, device=self.dev)
        tot = []
        for s in range(0, xs.shape[0], chunk):
            X = xs[s:s + chunk, :N]
            tot.append(((drift_tab(X) - self.gt.ustar(name, X, kk)) ** 2).sum((1, 2)))
        return torch.cat(tot)

    def kl_paths(self, drift_tab, xs, name):
        """(beta/4) E sum_k |u - u*_name|^2 dt on the given paths."""
        return float((BETA / 4) * self.kl_path_sums(drift_tab, xs, name).mean() * self.dt)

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
            if self.hvar == "bb":
                w = (k + 1).double() / k.double()
                loss = (w * ((y - helper(xk1, t1)) ** 2).mean(-1)).mean() * dt / SIG2
            else:   # Gaussian likelihood with the per-component step variance: weights 1 / hfac
                ce, cy = self.hfac(k.double())
                rs, ry = to_sy(y - helper(xk1, t1))
                loss = ((rs ** 2 / ce + (ry ** 2).sum(-1) / cy) / self.d).mean() * dt / SIG2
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
    def helper_err_sums(self, helper, xs, chunk=128):
        """Per path (beta/4) sum_k |rev_phi - rev*|^2 dt at (x_{k+1}, t_{k+1}), k = 1..N-1, in all d dims:
        (total, e part, complement part) as (n,) tensors, then the masked and total point counts."""
        N, dt = self.N, self.dt
        kk = torch.arange(2, N + 1, device=self.dev)
        tt = kk.double() * dt
        tot, te, tp, nmask, ntot = [], [], [], 0, 0
        for s in range(0, xs.shape[0], chunk):
            X = xs[s:s + chunk, 2:]
            T2 = tt.expand(X.shape[0], N - 1)
            rev_phi = self.pin(X, T2) + helper(X, T2)
            rs, ry = self.gt.rev(X, kk)
            ok = torch.isfinite(rs) & torch.isfinite(ry).all(-1)
            z = torch.zeros_like(rs)
            rev_st = from_sy(torch.where(ok, rs, z), torch.where(ok[..., None], ry, torch.zeros_like(ry)))
            diff = rev_phi - rev_st
            d2 = torch.where(ok, (diff ** 2).sum(-1), z)
            de, dy = to_sy(diff)
            tot.append(d2.sum(1) * dt * BETA / 4)
            te.append(torch.where(ok, de ** 2, z).sum(1) * dt * BETA / 4)
            tp.append(torch.where(ok, (dy ** 2).sum(-1), z).sum(1) * dt * BETA / 4)
            nmask += int((~ok).sum())
            ntot += ok.numel()
        return torch.cat(tot), torch.cat(te), torch.cat(tp), nmask, ntot

    def helper_err(self, helper, xs, parts=False):
        """(beta/4) E sum_k |rev_phi - rev*|^2 dt and the masked fraction; parts=True adds the e and complement
        parts."""
        out = _herr_combine([self.helper_err_sums(helper, xs)])
        return out if parts else out[:2]

    # ------------------------------------------------------------------ readouts
    def ro_new(self):
        return dict(Ds=[], cost=[], kl=[], sT=[], y2T=[], n=0,
                    acc=_dir_acc(self.d, self.dev), acc_x=_dir_acc(self.d, self.dev))

    @torch.no_grad()
    def ro_add(self, st, drift_tab, xs, bs, name, chunk=128):
        """Adds paths xs (bs = b on xs[:, :N]) to the readout state st; drift_tab(X) -> u on X[:, :N]."""
        gt, N, dt = self.gt, self.N, self.dt
        kk = torch.arange(N, device=self.dev)
        have = gt.has(name)
        for s in range(0, xs.shape[0], chunk):
            X, B = xs[s:s + chunk], bs[s:s + chunk]
            u = drift_tab(X[:, :N])
            e = X[:, 1:] - X[:, :-1] - B * dt
            st["Ds"].append((((e * u).sum(-1) - 0.5 * (u * u).sum(-1) * dt) / SIG2).sum(1))
            st["cost"].append((u * u).sum((1, 2)))
            sv, _ = to_sy(X[:, :N])
            near = (sv - gt.xs).abs() < 0.5
            _dir_add(st["acc"], u[near])
            if have:
                us = gt.ustar(name, X[:, :N], kk)
                st["kl"].append(((u - us) ** 2).sum((1, 2)))
                _dir_add(st["acc_x"], us[near])
        sT, yT = to_sy(xs[:, -1])
        st["sT"].append(sT)
        st["y2T"].append((yT ** 2).sum(-1))
        st["n"] += xs.shape[0]

    @torch.no_grad()
    def ro_finish(self, st, name):
        gt, dt, dev, n = self.gt, self.dt, self.dev, st["n"]
        logw = -torch.cat(st["Ds"])
        sT, y2T = torch.cat(st["sT"]), torch.cat(st["y2T"])
        inB = (sT > gt.xs).double()
        isw = inB * torch.exp(logw)
        # endpoint regression: 40 quantile bins of s_T plus a linear term in |y_T|^2 (exact least squares by
        # within-bin demeaning, then one slope)
        q = torch.quantile(sT.contiguous(), torch.linspace(0, 1, 41, device=dev, dtype=torch.float64))
        bins = torch.bucketize(sT.contiguous(), q[1:-1])
        cnt = torch.bincount(bins, minlength=40).clamp(min=1)

        def demean(v):
            return v - (torch.zeros(40, device=dev).index_add_(0, bins, v) / cnt)[bins]
        lw_d, y2_d = demean(logw), demean(y2T)
        slope = (lw_d * y2_d).sum() / (y2_d * y2_d).sum().clamp_min(1e-300)
        resid = lw_d - slope * y2_d
        dr = _dir_finish(st["acc"])
        out = dict(
            n=n,
            B_frac=float(inB.mean()), B_frac_se=float(inB.std() / math.sqrt(n)),
            IS_pTB=float(isw.mean()), IS_pTB_se=float(isw.std() / math.sqrt(n)),
            bias_cost=float((BETA / 4) * torch.cat(st["cost"]).mean() * dt),
            logw_spread=float(resid.std()),
            logw_y2_slope=float(slope),
            mean_logw=float(logw.mean()),
            **dr, n_dir=st["acc"]["n"],
        )
        if gt.has(name):
            out["KL_to_target"] = float((BETA / 4) * torch.cat(st["kl"]).mean() * dt)
            out.update({f"{k}_exact": v for k, v in _dir_finish(st["acc_x"]).items()})
        else:
            out["KL_to_target"] = float("nan")
            out.update({f"{k}_exact": float("nan") for k in dr})
        return out

    def readouts(self, drift_tab, xs, bs, a_target, chunk=128):
        """drift_tab(X) -> u on X[:, :N] (no grad).  a_target picks the exact control to compare to."""
        name = f"ustar_a{a_target:g}"
        st = self.ro_new()
        self.ro_add(st, drift_tab, xs, bs, name, chunk)
        return self.ro_finish(st, name)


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


def y_scalars(gt, d):
    """Closed-form y-part of the grid scalars: KL(pi_y || p_T(y|0)) per complement direction, and over all d - 1."""
    r = gt.vinf / gt.vT
    kl = 0.5 * (r - 1 - math.log(r))
    return dict(angle_deg=GEO["angle"], kappa=GEO["kappa"], dim=d, v_inf=gt.vinf, v_T=gt.vT, a_y=gt.ay,
                KL_pi_pT_y=kl, KL_pi_pT_y_total=(d - 1) * kl)


def main():
    ap = argparse.ArgumentParser()
    base = "C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/SCRATCH/nsde_toys/out/"
    ap.add_argument("--gt", default=base + "gt_adw_b5_T2.npz")
    ap.add_argument("--out", default=base + "run_o1_nd.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dim", type=int, default=2, help="state dimension d >= 2: e in the (x1, x2) plane, d - 1 OU directions")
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
    ap.add_argument("--helper_var", choices=["bb", "ou"], default="bb",
                    help="helper's step variance: Brownian bridge k/(k+1), or the harmonic Euler chain's exact one")
    ap.add_argument("--helper_exact", type=int, default=0, help="1: helper = the physical reversal, never fitted")
    ap.add_argument("--prefit", type=int, default=0, help="1: fit the helper on the initial physics paths before round 1")
    ap.add_argument("--helper_beta2", type=float, default=-1.0, help="helper Adam beta2; -1 = --beta2")
    ap.add_argument("--angle", type=float, default=30.0, help="rotation of the well's slow axis e in the (x1, x2) plane, degrees")
    ap.add_argument("--kappa", type=float, default=4.0, help="curvature of every complement (y) direction")
    ap.add_argument("--vram_frac", type=float, default=0.0,
                    help="> 0: cap this process's CUDA caching allocator at this fraction of the card (shared GPU)")
    args = ap.parse_args()
    set_geometry(args.angle, args.kappa)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    dev = torch.device(args.device)
    if args.vram_frac > 0 and dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.vram_frac, dev.index if dev.index is not None else torch.cuda.current_device())

    gt = GT(args.gt, dev)
    R = Run(gt, args)
    N, d = R.N, R.d
    csched = parse_c_sched(args)
    nR = len(csched)
    hw = args.width if args.helper_width < 0 else args.helper_width
    hd = args.depth if args.helper_depth < 0 else args.helper_depth
    fwd = Net(args.width, args.depth, R.T, args.tfeat, args.act, dim=d).to(dev)
    helper = ExactHelper(R).to(dev) if args.helper_exact else Net(hw, hd, R.T, args.tfeat, args.act, dim=d).to(dev)
    gnet = Net1(dim=d).to(dev)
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
                  "angle_deg_exact", "axis_cos", "axis_cos_exact", "u_extra_rms", "u_extra_rms_exact")
    gstep = 0
    t0 = time.time()
    step_f, _ = drift_of(fwd)
    on_x, on_b = R.sample_forward(step_f, args.n_fit)
    R.calls_train += args.n_fit * (N + extra)
    off_x = torch.empty(0, N + 1, d, device=dev)
    off_b = torch.empty(0, N, d, device=dev)
    if args.prefit and not args.helper_exact:
        log["prefit_loss"] = R.fit_helper(helper, opt_h, on_x, args.helper_steps, args.pairs)

    for r in range(1, nR + 1):
        c = csched[r - 1]
        a = a_of(c)
        if args.reset_opt and r > 1:
            opt_f = torch.optim.Adam(fparams, lr=args.lr, betas=(0.9, args.beta2))
        # drop the data paths the cap will evict before drawing new ones (clone: a slice would hold the old buffer)
        keep = max(0, min(off_x.shape[0], args.max_off - args.n_off))
        off_x, off_b = off_x[off_x.shape[0] - keep:].clone(), off_b[off_b.shape[0] - keep:].clone()
        nx, nb = R.sample_bridge(args.n_off, helper if args.noise == "helper" else None, args.data_B_share)
        R.calls_train += args.n_off * (N + extra)
        off_x, off_b = torch.cat([off_x, nx])[-args.max_off:], torch.cat([off_b, nb])[-args.max_off:]
        del nx, nb
        K_on, K_off = R.K(helper, on_x, on_b), R.K(helper, off_x, off_b)
        losses = []
        step_f, tab_f = drift_of(fwd)
        t_loop, t_ref = time.time(), 0.0
        for s in range(args.fwd_steps):
            if s > 0 and s % args.refresh_every == 0:
                tr = time.time()
                fx, fb = R.sample_forward(step_f, args.n_refresh)
                R.calls_train += args.n_refresh * (N + extra)
                on_x = torch.cat([on_x[args.n_refresh:], fx])
                on_b = torch.cat([on_b[args.n_refresh:], fb])
                K_on = torch.cat([K_on[args.n_refresh:], R.K(helper, fx, fb)])
                pr = R.readouts(tab_f, fx, fb, a)
                curves["probes"].append(dict(step=gstep, round=r, a=a, calls_train=R.calls_train,
                                             **{k: pr[k] for k in probe_keys}))
                del fx, fb
                t_ref += time.time() - tr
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
        t_loop = time.time() - t_loop
        if ema is not None:
            fwd.load_state_dict(ema.state_dict())
        step_f, tab_f = drift_of(fwd)
        del on_x, on_b  # released before the round-end draw (results unchanged)
        xs, bs = R.sample_forward(step_f, args.n_fit)
        R.calls_train += args.n_fit * (N + extra)
        rec = dict(round=r, c=("inf" if math.isinf(c) else c), a=a,
                   logvar_loss_last50=float(np.mean(losses[-50:])),
                   **R.readouts(tab_f, xs, bs, a))
        curves["probes"].append(dict(step=gstep, round=r, a=a, calls_train=R.calls_train,
                                     **{k: rec[k] for k in probe_keys}))
        (rec["helper_err_before"], rec["helper_masked_frac"], rec["helper_err_before_e"],
         rec["helper_err_before_perp"]) = R.helper_err(helper, xs, parts=True)
        if r < nR and not args.helper_exact:
            hstart = len(curves["helper_loss"])

            def hprobe(it, r=r, hstart=hstart):
                curves["helper_probes"].append(dict(step=hstart + it, round=r,
                                                    helper_err=R.helper_err(helper, xs[:512])[0]))

            rec["helper_fit_loss"] = R.fit_helper(helper, opt_h, xs, args.helper_steps, args.pairs,
                                                  lr_fn=lr_h if args.helper_sched != "const" else None,
                                                  curve=curves["helper_loss"], probe=hprobe)
            curves["helper_round"] += [r] * args.helper_steps
            rec["helper_err_after"], _, rec["helper_err_after_e"], rec["helper_err_after_perp"] = \
                R.helper_err(helper, xs, parts=True)
        on_x, on_b = xs, bs
        del xs, bs  # memory only: the pool holds the only reference, so the first refresh frees the old pool
        rec["calls_train"] = R.calls_train
        rec["fwd_loop_s"], rec["refresh_s"] = t_loop, t_ref
        rec["fwd_step_s"] = (t_loop - t_ref) / max(1, args.fwd_steps)
        rec["wall_s"] = time.time() - t0
        log["rounds"].append(rec)
        print(json.dumps(rec), flush=True)
    del on_x, on_b, off_x, off_b, K_on, K_off

    # final evaluation and floors (exact controls through the same evaluator); eval calls not counted.  Paths
    # are drawn and read chunk by chunk (the draws of one sample_forward call); per-path scalars are kept.
    step_f, tab_f = drift_of(fwd)
    st, hparts, nh = R.ro_new(), [], 0
    for cx, cb in R.forward_chunks(step_f, args.n_eval):
        R.ro_add(st, tab_f, cx, cb, "ustar_a1")
        if nh < 4096:  # helper error on the first 4096 paths
            hparts.append(R.helper_err_sums(helper, cx[:4096 - nh]))
            nh += hparts[-1][0].shape[0]
        del cx, cb
    log["final"] = R.ro_finish(st, "ustar_a1")
    F = log["final"]
    F["helper_err"], _, F["helper_err_e"], F["helper_err_perp"] = _herr_combine(hparts)
    del st, hparts
    with torch.no_grad():
        # wall and barrier probes at t = 1, along e at y = 0 and y = +-0.3 (x3..xd = 0): learned drift and helper
        # reversal against the exact ones, in the (e, f) frame, plus the RMS over x3..xd when d > 2
        k1 = int(round(1.0 / R.dt))
        s_list, y_list = [-1.6, -1.3, -0.25, 0.5, 1.3, 1.6], [0.0, 0.3, -0.3]
        ps = torch.tensor(s_list * len(y_list), device=dev)
        py = torch.tensor([y for y in y_list for _ in s_list], device=dev)
        px = from_s_f(ps, py, d)
        pk = torch.full_like(ps, k1, dtype=torch.long)
        pt = torch.full_like(ps, k1 * R.dt)
        F["probe_s"], F["probe_y"], F["probe_x"] = ps.tolist(), py.tolist(), px.tolist()
        for key, vec in (("u", fwd(px, pt)), ("ustar", gt.ustar("ustar_a1", px, pk)),
                         ("rev", R.pin(px, pt) + helper(px, pt))):
            ve, vy = to_sy(vec)
            F[f"probe_{key}_e"], F[f"probe_{key}_f"] = ve.tolist(), vy[:, 0].tolist()
            if d > 2:
                F[f"probe_{key}_xrms"] = (vy[:, 1:] ** 2).mean(-1).sqrt().tolist()
        rs, ry = gt.rev(px, pk)
        F["probe_revstar_e"], F["probe_revstar_f"] = rs.tolist(), ry[:, 0].tolist()
        if args.cert > 0:
            # g learns log p_T(x|A) - log pi(x) + const = log(pT_s / pi_s)(s) - a_y |y|^2 / 2 + const:
            # pi-weighted RMS against it after the best constant, on the s grid x 41 f nodes (x3..xd = 0)
            yg = torch.linspace(-4, 4, 41, device=dev) * math.sqrt(gt.vinf)
            S, Y = torch.meshgrid(gt.x, yg, indexing="ij")
            gx = gnet(from_s_f(S, Y, d))
            tgt = torch.log(gt.pT / gt.pi)[:, None] - 0.5 * gt.ay * Y ** 2
            w = gt.pi[:, None] * torch.exp(-Y ** 2 / (2 * gt.vinf))
            w = w / w.sum()
            dlt = gx - tgt
            cst = (w * dlt).sum()
            F["g_rms"] = float(torch.sqrt((w * (dlt - cst) ** 2).sum()))
            inB = S > gt.xs
            F["g_rms_B"] = float(torch.sqrt((w[inB] * (dlt[inB] - cst) ** 2).sum() / w[inB].sum()))
            # the same over endpoint draws from pi in all d dims (own generator: the main draws are unchanged)
            gen = torch.Generator(device=dev)
            gen.manual_seed(args.seed + 7919)
            idx = torch.multinomial(gt.pi, 20000, replacement=True, generator=gen)
            ym = math.sqrt(gt.vinf) * torch.randn(20000, d - 1, device=dev, generator=gen)
            dm = gnet(from_sy(gt.x[idx], ym)) - (torch.log(gt.pT / gt.pi)[idx] - 0.5 * gt.ay * (ym ** 2).sum(-1))
            F["g_rms_mc"] = float(((dm - dm.mean()) ** 2).mean().sqrt())
    if args.floors:
        for a in (1.0, 0.5):
            name = f"ustar_a{a:g}"

            def exact_step(x, k, name=name):
                return gt.ustar(name, x, torch.tensor(k, device=dev))

            def exact_tab(X, name=name):
                return gt.ustar(name, X, torch.arange(N, device=dev))

            st, klf, hB, hA, nB, nA = R.ro_new(), [], [], [], 0, 0
            for cx, cb in R.forward_chunks(exact_step, args.n_eval):
                R.ro_add(st, exact_tab, cx, cb, name)
                if a == 1.0:
                    # forward KL(Q || P_F) on exact-control paths (mass-covering), and the helper's error on the
                    # first 4096 exact paths of each endpoint basin
                    klf.append(R.kl_path_sums(tab_f, cx, name))
                    eB = to_sy(cx[:, -1])[0] > gt.xs
                    if nB < 4096 and eB.any():
                        hB.append(R.helper_err_sums(helper, cx[eB][:4096 - nB]))
                        nB += hB[-1][0].shape[0]
                    if nA < 4096 and (~eB).any():
                        hA.append(R.helper_err_sums(helper, cx[~eB][:4096 - nA]))
                        nA += hA[-1][0].shape[0]
                del cx, cb
            log[f"floor_a{a:g}"] = R.ro_finish(st, name)
            if a == 1.0:
                F["KL_fwd"] = float((BETA / 4) * torch.cat(klf).mean() * R.dt)
                F["helper_err_exact_B"] = _herr_combine(hB)[0] if hB else float("nan")
                F["helper_err_exact_A"] = _herr_combine(hA)[0]
            del st, klf, hB, hA
    with open(os.path.join(os.path.dirname(args.gt), os.path.basename(args.gt).replace(".npz", ".json"))) as f:
        log["grid"] = json.load(f)
    log["grid_y"] = y_scalars(gt, d)
    log["calls_train"] = R.calls_train
    log["wall_s"] = time.time() - t0
    with open(args.out, "w") as f:
        json.dump(log, f, indent=1)
    torch.save(dict(fwd=fwd.state_dict(), helper=helper.state_dict(), gnet=gnet.state_dict()),
               args.out.replace(".json", ".pt"))
    keys = ["final", "calls_train", "wall_s"] + (["floor_a1"] if args.floors else [])
    print(json.dumps({k: log[k] for k in keys}, indent=1))
    print(json.dumps(dict(grid_piB=log["grid"]["piB"], grid_pTB=log["grid"]["pTB"],
                          grid_KL_pi_pT_s=log["grid"]["KL_pi_pT"], grid_KL_pi_pT_y=log["grid_y"]["KL_pi_pT_y"],
                          grid_KL_pi_pT_y_total=log["grid_y"]["KL_pi_pT_y_total"])))


if __name__ == "__main__":
    main()
