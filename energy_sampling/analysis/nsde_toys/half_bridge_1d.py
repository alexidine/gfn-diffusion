"""Smallest trained version of the start-conditioned half-bridge (design note section 3.19, rungs O1 and O2).

1D tilted double well U(x) = h ((x/a)^2 - 1)^2 + eps x at inverse temperature beta (ground_truth.py), one fixed
start A, horizon T, Euler-Maruyama step dt, sigma^2 = 2 / beta.  The potential (beta, h, a, eps) is read from the --gt
grid at startup (the grid's single source of truth; there are no trainer flags for it): a grid without these keys,
which is every grid made before the family, has the defaults (beta, h, a, eps) = (5, 1, 1, 0.25),
U = (x^2 - 1)^2 + 0.25 x, so every earlier run is reproduced bit for bit.  Every --eval_gts grid must carry the same
potential, and Run refuses a grid whose potential is not the module's (set_potential(**gt.potential) first, as main()
does).  The run prints and records (log key 'system') the potential, sigma, the start A, U''(A) and the curvature
the OU pins use there.  The wall and barrier probes at t = 1 sit at fixed multiples of a, clamped to the grid.

Processes (t_k = k dt, x_0 = A):
  forward   x_{k+1} = x_k + [b(x_k) + u_theta(x_k, t_k)] dt + sigma sqrt(dt) xi
  physics   the same step with u = 0                      (reference, never learned)
  helper    x_k = x_{k+1} + [-(x_{k+1} - A) / t_{k+1} + r_phi(x_{k+1}, t_{k+1})] dt
                  + sqrt(k / (k+1) sigma^2 dt) xi,  k = N-1 .. 1;  x_0 = A
            (r_phi = 0 is the Brownian bridge pinned at A).  --pin ou replaces the pin -(x-A)/t by
            b(x) - 2H(x-A)/expm1(2Ht), H = |U''(A)| (floored at 1e-9, so H -> 0 gives b(x) - (x-A)/t): the same limit
            as t -> 0, and the physical reversal b(x) of equilibrium Langevin for t >> 1/(2H), so the helper defaults
            to physics where it has no data.  At a minimum this is the exact reversal of the harmonic A well with the
            true force b(x) in place of the harmonic one.  |H| replaces the signed curvature, which gives the reversal
            of an inverted well for |A| < 0.577 a (37-106 nats of bare-pin error at A = -0.3, 0, 0.3 on the default
            potential; pin_check.py); every pre-O2 run started at a minimum, where |H| = H.  The harmonic mean term
            assumes b(A) = 0; --pin oulin keeps b(A): b(x) - 2 b(A) e^{-Ht} - 2H(x - m_t)/expm1(2Ht),
            m_t = A + b(A)(1 - e^{-Ht})/H, the exact reversal of dX = [b(A) - H(X - A)] dt + sigma dW with b(x) in
            place of its linear force (the linearisation at A when U''(A) > 0; equal to 'ou' at a minimum; one extra
            force call per start, not counted).  --helper_exact 1 uses the grid's physical reversal (a control);
            --prefit 1 fits the helper on the initial physics paths before round 1
  noising   from x_T ~ pi back to A, by the Brownian bridge (--noise bb) or the current helper
            (--noise helper): off-policy data paths only, never in the loss.  --data_B_share s draws a
            share s of the data endpoints from pi restricted to basin B (proposal only: the loss's
            zero set does not depend on it)

Forward loss, helper frozen, a = c / (1 + c) (a = 1 for c = infinity):
  delta = log P_F - a (log pi~(x_T) + log P_B) - (1 - a) log P_phys
        = D_theta + a K,   D_theta = log P_F - log P_phys = sum_k [e_k u_k - u_k^2 dt / 2] / sigma^2,
                           K = log P_phys - log pi~(x_T) - log P_B,  e_k = x_{k+1} - x_k - b_k dt
  loss  = batch variance of delta (log-variance), on a mix of on-policy and noised data paths,
        + cert * mean (log w - g_psi(x_T))^2 when --cert > 0, with log w = -D_theta: zero iff the
          forward's bridges are physical (the endpoint certificate used as a route-only penalty);
          g_psi is a small learned function of the endpoint.
Helper refit: maximum likelihood of the helper's backward step on fresh forward paths (a weighted
least-squares regression), never by the residual.  Rounds follow --c_sched (one entry per round,
'inf' allowed); the default is c for rounds 1..R-1 and infinity in round R.

Readouts are scored against the grid ground truth at the same dt: the exact control u*_a run through
the same evaluator gives the floor.

Start law (rung O2; --start_law fixed, the default, is the single start of --gt and runs the code above unchanged).
  --start_law list:a1,a2,... | uniform:lo,hi draws a start per group of --group paths; every path carries its own
  start as x_0, and every quantity that used A (forward and bridge sampling, the pin, log P_B, K, D, the helper refit,
  the off-policy pool) reads it from x_0.  The forward u_theta(x, t, A), the helper r_phi(x, t, A) and the endpoint
  network g_psi(x_T, A) take A as an extra input (g must: E log w per start spans 0-3.4 nats).  --heldout a list of
  starts and --heldout_halfwidth w: training never draws a start within w of one.  The pools hold whole groups; a
  step takes --k_starts groups from each pool and mb / k paths from each.  --center pooled (default) centres delta
  over the whole batch: at c = infinity its optimum is delta = -log Z_U at every start, because the helper is
  normalised per start, so pooling keeps the optimum and ties the starts' levels; at finite c the optimum constant
  -log N_c(A) - a log Z_U depends on the start, so use --center per_start (centres each start's paths on their own
  mean).  The grid of --gt then supplies only pi, T and dt.
  --eval_gts p1.npz,p2.npz,... (grids from ground_truth.py --A / --starts, same T and dt): at the end of every round,
  and at the end with --n_eval paths and the exact-control floors, each start is scored with the networks' A fixed
  to it: the readouts above against its own grid, helper error before and after the refit, and endpoint reweighting
  by exp(-delta) at a = 1 with the helper the round trained against (self-normalised B fraction and its SE, ESS
  fraction, Var delta; as reweight_endpoints.py).  Evaluation force calls are not counted in calls_train.
Saved networks (<out>.pt): the final fwd, helper and gnet state dicts, and 'rounds', one entry per round taken after
that round's forward training and before its helper refit: {round, fwd, helper, gnet}, the helper being the one the
round trained against (the refit helper of round r is round r + 1's).  Taking them draws no random numbers.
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

DEFAULT_POTENTIAL = dict(beta=5.0, well_h=1.0, well_a=1.0, tilt=0.25)   # grid npz keys and their defaults
BETA = 5.0
TILT = 0.25
WELL_H = 1.0
WELL_A = 1.0
SIG2 = 2.0 / BETA
SIG = math.sqrt(SIG2)
HFLOOR = 1e-9          # floor of |U''(A)| in the OU pins


def set_potential(beta=5.0, well_h=1.0, well_a=1.0, tilt=0.25):
    """Set U = h ((x/a)^2 - 1)^2 + eps x and beta (with sigma^2 = 2 / beta) for everything in this module."""
    global BETA, TILT, WELL_H, WELL_A, SIG2, SIG
    BETA, WELL_H, WELL_A, TILT = float(beta), float(well_h), float(well_a), float(tilt)
    SIG2 = 2.0 / BETA
    SIG = math.sqrt(SIG2)


def potential():
    return dict(beta=BETA, well_h=WELL_H, well_a=WELL_A, tilt=TILT)


def grid_potential(d):
    """The potential of a grid (an np.load result); a missing key has its default (grids made before the family)."""
    return {k: float(d[k]) if k in d.files else v for k, v in DEFAULT_POTENTIAL.items()}


def U(x):
    return WELL_H * ((x / WELL_A) ** 2 - 1) ** 2 + TILT * x


def bfun(x):
    """b = -U'."""
    return -(4 * WELL_H * (x / WELL_A) * ((x / WELL_A) ** 2 - 1) / WELL_A + TILT)


def d2U(x):
    """U''."""
    return WELL_H * (12 * (x / WELL_A) ** 2 - 4) / WELL_A ** 2


class Net(nn.Module):
    """MLP f(x, t), float32 inside, zero output at initialisation.  tfeat > 0 adds sin/cos(pi j t / T).
    cond = 1 adds the start A as an input: f(x, t, A), A broadcastable to x."""

    def __init__(self, width, depth, T, tfeat=0, act="silu", cond=0):
        super().__init__()
        self.tfeat = tfeat
        self.cond = cond
        layers, d = [], 2 + 2 * tfeat + cond
        A = {"silu": nn.SiLU, "tanh": nn.Tanh, "gelu": nn.GELU}[act]
        for _ in range(depth):
            layers += [nn.Linear(d, width), A()]
            d = width
        last = nn.Linear(d, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*layers, last).float()
        self.T = T

    def forward(self, x, t, A=None):
        s = t / self.T
        feats = [x, s]
        for j in range(1, self.tfeat + 1):
            feats += [torch.sin(math.pi * j * s), torch.cos(math.pi * j * s)]
        if self.cond:
            feats.append(A.expand_as(x))
        z = torch.stack(feats, -1).float()
        return self.net(z).squeeze(-1).double()


class Net1(nn.Module):
    """g_psi(x_T) for the certificate penalty; cond = 1: g_psi(x_T, A)."""

    def __init__(self, width=32, cond=0):
        super().__init__()
        self.cond = cond
        self.net = nn.Sequential(nn.Linear(1 + cond, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 1)).float()

    def forward(self, x, A=None):
        if self.cond:
            return self.net(torch.stack([x, A.expand_as(x)], -1).float()).squeeze(-1).double()
        return self.net(x[:, None].float()).squeeze(-1).double()


class GT:
    def __init__(self, path, dev):
        d = np.load(path)
        self.dev = dev
        self.path = path
        self.x = torch.tensor(d["x"], device=dev)
        self.x0, self.hx, self.M = float(d["x"][0]), float(d["x"][1] - d["x"][0]), d["x"].size
        self.pi = torch.tensor(d["pi"], device=dev)
        self.pT = torch.tensor(d["pT"], device=dev)
        self.A, self.xs = float(d["A"]), float(d["x_saddle"])
        self.T, self.dt = float(d["T"]), float(d["dt"])
        self.potential = grid_potential(d)
        self.tabs = {k: torch.tensor(d[k], device=dev) for k in d.files if k.startswith(("ustar_", "rev_star"))}

    def has(self, name):
        return name in self.tabs

    def interp(self, name, xs, ks):
        """Linear interpolation in x of table[name][k, :]; xs and ks broadcast to the same shape."""
        tab = self.tabs[name]
        s = ((xs - self.x0) / self.hx).clamp(0, self.M - 1 - 1e-9)
        i = s.floor().long()
        w = s - i
        flat = tab.reshape(-1)
        base = ks.expand_as(i) * self.M
        return flat[base + i] * (1 - w) + flat[base + i + 1] * w


class ExactHelper(nn.Module):
    """Helper correction that makes the helper the grid's physical reversal: r = rev* - pin (NaN -> 0).
    Single start only (the grid's)."""

    def __init__(self, run):
        super().__init__()
        self.run = run
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x, t, A=None):
        R = self.run
        k = (t / R.dt).round().long()
        r = R.gt.interp("rev_star", x, k) - R.pin(x, t)
        return torch.where(torch.isfinite(r), r, torch.zeros_like(r))


class StartLaw:
    """Law of training starts: 'list:a1,a2,...' (uniform over the list) or 'uniform:lo,hi' (uniform on [lo, hi] minus
    the held-out windows |A - h| <= halfwidth, sampled directly on the allowed segments, so a draw always ends)."""

    def __init__(self, spec, heldout="", halfwidth=0.15):
        self.held = [float(s) for s in heldout.split(",")] if heldout else []
        self.hw = halfwidth
        kind, _, rest = spec.partition(":")
        vals = [float(s) for s in rest.split(",")] if rest else []
        self.kind = kind
        if kind == "list":
            if not vals:
                raise ValueError("--start_law list: needs at least one start")
            bad = [v for v in vals if not self.allowed(v)]
            if bad:
                raise ValueError(f"training starts {bad} lie within {halfwidth} of a held-out start {self.held}")
            self.vals = torch.tensor(vals)
        elif kind == "uniform":
            lo, hi = vals
            segs = [(lo, hi)]
            for h in self.held:
                nxt = []
                for a, b in segs:
                    if h + halfwidth <= a or h - halfwidth >= b:
                        nxt.append((a, b))
                        continue
                    if h - halfwidth > a:
                        nxt.append((a, h - halfwidth))
                    if h + halfwidth < b:
                        nxt.append((h + halfwidth, b))
                segs = nxt
            self.segs = [(a, b) for a, b in segs if b > a]
            if not self.segs:
                raise ValueError("the held-out windows cover the whole uniform law")
            self.len = torch.tensor([b - a for a, b in self.segs])
            self.lo = torch.tensor([a for a, _ in self.segs])
        else:
            raise ValueError(f"unknown --start_law {spec}")

    def allowed(self, a):
        return all(abs(a - h) > self.hw for h in self.held)

    def in_support(self, a):
        """True if training can draw start a: in the list (list law) or in an allowed segment (uniform law)."""
        if self.kind == "list":
            return bool((self.vals - a).abs().min() < 1e-9)
        return any(lo <= a <= hi for lo, hi in self.segs)

    def draw(self, G, dev):
        if self.kind == "list":
            return self.vals[torch.randint(len(self.vals), (G,))].to(dev)
        j = torch.multinomial(self.len, G, replacement=True)
        return (self.lo[j] + self.len[j] * torch.rand(G)).to(dev)

    def describe(self):
        if self.kind == "list":
            return dict(kind="list", starts=self.vals.tolist(), heldout=self.held, halfwidth=self.hw)
        return dict(kind="uniform", segments=self.segs, heldout=self.held, halfwidth=self.hw)


class Run:
    def __init__(self, gt, args, cond=None):
        if gt.potential != potential():
            raise ValueError(f"grid {gt.path} has potential {gt.potential}, this module {potential()}: "
                             f"call set_potential(**gt.potential) before building a Run on it")
        self.gt, self.a = gt, args
        self.dev = gt.dev
        self.A, self.T, self.dt = gt.A, gt.T, gt.dt
        self.N = int(round(self.T / self.dt))
        self.tk = self.dt * torch.arange(self.N + 1, dtype=torch.float64, device=self.dev)
        self.calls_train = 0
        self.pin_kind = getattr(args, "pin", "bb")
        self.H = d2U(self.A)                   # U''(A)
        self.Hp = max(abs(self.H), HFLOOR)     # the curvature the OU pins use
        # cond: every path carries its own start x_0 and the networks take it as an input
        self.cond = (getattr(args, "start_law", "fixed") != "fixed") if cond is None else cond

    def pin(self, x, t, A=None):
        """Helper's default backward drift: Brownian bridge pinned at A ('bb'), or the exact reversal of the
        harmonic A well with the true force b(x) in place of the harmonic one ('ou'): tends to -(x-A)/t as
        t -> 0 and to b(x) (the reversal of equilibrium Langevin) for t >> 1/(2H); 'oulin' keeps the force at A.
        A = None: the run's single start; otherwise a tensor broadcastable to x (each path's start)."""
        if A is None:
            A, H = self.A, self.Hp
        else:
            H = d2U(A).abs().clamp(min=HFLOOR)
        if self.pin_kind == "bb":
            return -(x - A) / t
        if self.pin_kind == "ou":
            return bfun(x) - 2 * H * (x - A) / torch.expm1(2 * H * t)
        bA = bfun(A)
        m = A + bA * (-torch.expm1(-H * t)) / H
        return bfun(x) - 2 * bA * torch.exp(-H * t) - 2 * H * (x - m) / torch.expm1(2 * H * t)

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample_forward(self, drift, n, chunk=8192, starts=None):
        """drift(x, k) -> learned part of the drift at step k; returns paths (n, N+1) and b (n, N).
        starts (n,): each path's start; drift is then called as drift(x, k, a0) with the chunk's starts."""
        N, dt, dev = self.N, self.dt, self.dev
        XS, BS = [], []
        for s in range(0, n, chunk):
            m = min(chunk, n - s)
            xs = torch.empty(m, N + 1, device=dev)
            bs = torch.empty(m, N, device=dev)
            if starts is None:
                x = torch.full((m,), self.A, device=dev)
            else:
                a0 = starts[s:s + m]
                x = a0.clone()
            xs[:, 0] = x
            for k in range(N):
                bk = bfun(x)
                bs[:, k] = bk
                if starts is None:
                    x = x + (bk + drift(x, k)) * dt + SIG * math.sqrt(dt) * torch.randn(m, device=dev)
                else:
                    x = x + (bk + drift(x, k, a0)) * dt + SIG * math.sqrt(dt) * torch.randn(m, device=dev)
                xs[:, k + 1] = x
            XS.append(xs)
            BS.append(bs)
        return torch.cat(XS), torch.cat(BS)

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
        return gt.x[idx] + gt.hx * (torch.rand(n, device=self.dev) - 0.5)

    @torch.no_grad()
    def sample_bridge(self, n, helper=None, B_share=-1.0, starts=None):
        """Backward from x_T ~ pi (grid inverse CDF + jitter within a cell) to A: the Brownian bridge
        pinned at A, plus the helper's correction r_phi when a helper is given.  starts (n,): each path's own A."""
        N, dt = self.N, self.dt
        x = self.sample_endpoints(n, B_share)
        xs = torch.empty(n, N + 1, device=self.dev)
        xs[:, N] = x
        for k in range(N - 1, 0, -1):
            t1 = torch.full_like(x, (k + 1) * dt)
            if starts is None:
                drift = self.pin(x, t1) if helper is not None else -(x - self.A) / t1
                if helper is not None:
                    drift = drift + helper(x, t1)
            elif helper is not None:
                drift = self.pin(x, t1, starts) + helper(x, t1, starts)
            else:
                drift = -(x - starts) / t1
            x = x + drift * dt + math.sqrt(k / (k + 1) * SIG2 * dt) * torch.randn(n, device=self.dev)
            xs[:, k] = x
        xs[:, 0] = self.A if starts is None else starts
        return xs, bfun(xs[:, :N])

    # ------------------------------------------------------------------ path log-densities
    def log_phys(self, xs, bs):
        e = xs[:, 1:] - xs[:, :-1] - bs * self.dt
        v = SIG2 * self.dt
        return (-(e ** 2) / (2 * v) - 0.5 * math.log(2 * math.pi * v)).sum(1)

    @torch.no_grad()
    def log_PB(self, helper, xs, chunk=1024):
        N, dt = self.N, self.dt
        k = torch.arange(1, N, dtype=torch.float64, device=self.dev)
        t1 = (k + 1) * dt
        var = (k / (k + 1)) * SIG2 * dt
        out = torch.empty(xs.shape[0], device=self.dev)
        for s in range(0, xs.shape[0], chunk):
            X = xs[s:s + chunk]
            xk1, xk = X[:, 2:], X[:, 1:N]
            tt = t1.expand_as(xk1)
            if self.cond:
                A = X[:, :1]
                mean = xk1 + (self.pin(xk1, tt, A) + helper(xk1, tt, A)) * dt
            else:
                mean = xk1 + (self.pin(xk1, tt) + helper(xk1, tt)) * dt
            out[s:s + chunk] = (-(xk - mean) ** 2 / (2 * var) - 0.5 * torch.log(2 * math.pi * var)).sum(1)
        return out

    def K(self, helper, xs, bs):
        with torch.no_grad():
            return self.log_phys(xs, bs) + BETA * U(xs[:, -1]) - self.log_PB(helper, xs)

    def D(self, fwd, xs, bs):
        """log P_F - log P_phys per path (differentiable in theta; paths detached)."""
        N = self.N
        if self.cond:
            u = fwd(xs[:, :N], self.tk[:N].expand(xs.shape[0], N), xs[:, :1])
        else:
            u = fwd(xs[:, :N], self.tk[:N].expand(xs.shape[0], N))
        e = xs[:, 1:] - xs[:, :-1] - bs * self.dt
        return ((e * u - 0.5 * u * u * self.dt) / SIG2).sum(1), u

    @torch.no_grad()
    def D_nograd(self, drift_tab, xs, bs, chunk=1024):
        Ds, Us = [], []
        for s in range(0, xs.shape[0], chunk):
            X, B = xs[s:s + chunk], bs[s:s + chunk]
            u = drift_tab(X[:, :self.N])
            e = X[:, 1:] - X[:, :-1] - B * self.dt
            Ds.append(((e * u - 0.5 * u * u * self.dt) / SIG2).sum(1))
            Us.append(u)
        return torch.cat(Ds), torch.cat(Us)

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
            w = (k + 1).double() / k.double()
            if self.cond:
                A = xs[p, 0]
                y = (xk - xk1) / dt - self.pin(xk1, t1, A)
                loss = (w * (y - helper(xk1, t1, A)) ** 2).mean() * dt / SIG2
            else:
                y = (xk - xk1) / dt - self.pin(xk1, t1)
                loss = (w * (y - helper(xk1, t1)) ** 2).mean() * dt / SIG2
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
    def helper_err(self, helper, xs, chunk=1024):
        """(beta/4) E sum_k |rev_phi - rev*|^2 dt on the given paths, at (x_{k+1}, t_{k+1}), k = 1..N-1."""
        N, dt = self.N, self.dt
        kk = torch.arange(2, N + 1, device=self.dev)
        tt = kk.double() * dt
        tot, nmask, ntot = [], 0, 0
        for s in range(0, xs.shape[0], chunk):
            X = xs[s:s + chunk, 2:]
            T2 = tt.expand_as(X)
            if self.cond:
                A = xs[s:s + chunk, :1]
                rev_phi = self.pin(X, T2, A) + helper(X, T2, A)
            else:
                rev_phi = self.pin(X, T2) + helper(X, T2)
            rev_st = self.gt.interp("rev_star", X, kk)
            ok = torch.isfinite(rev_st)
            d2 = torch.where(ok, (rev_phi - rev_st) ** 2, torch.zeros_like(X))
            tot.append(d2.sum(1) * dt * BETA / 4)
            nmask += int((~ok).sum())
            ntot += ok.numel()
        return float(torch.cat(tot).mean()), nmask / ntot

    # ------------------------------------------------------------------ readouts
    @torch.no_grad()
    def readouts(self, drift_tab, xs, bs, a_target, kl=True, Du=None):
        """drift_tab(X) -> u on X[:, :N] (no grad).  a_target picks the exact control to compare to.
        kl = False skips the comparison with the grid's exact control (paths from mixed starts); Du = (D, u) if
        already computed."""
        gt, N, dt = self.gt, self.N, self.dt
        D, u = self.D_nograd(drift_tab, xs, bs) if Du is None else Du
        logw = -D
        kk = torch.arange(N, device=self.dev)
        name = f"ustar_a{a_target:g}"
        n = xs.shape[0]
        inB = (xs[:, -1] > gt.xs).double()
        isw = inB * torch.exp(logw)
        q = torch.quantile(xs[:, -1].contiguous(), torch.linspace(0, 1, 41, device=self.dev, dtype=torch.float64))
        bins = torch.bucketize(xs[:, -1].contiguous(), q[1:-1])
        means = torch.zeros(40, device=self.dev).index_add_(0, bins, logw) / \
            torch.bincount(bins, minlength=40).clamp(min=1)
        resid = logw - means[bins]
        out = dict(
            n=n,
            B_frac=float(inB.mean()), B_frac_se=float(inB.std() / math.sqrt(n)),
            IS_pTB=float(isw.mean()), IS_pTB_se=float(isw.std() / math.sqrt(n)),
            bias_cost=float((BETA / 4) * (u ** 2).sum(1).mean() * dt),
            logw_spread=float(resid.std()),
            mean_logw=float(logw.mean()),
        )
        if kl and gt.has(name):
            ustar = torch.cat([gt.interp(name, xs[s:s + 1024, :N], kk) for s in range(0, n, 1024)])
            out["KL_to_target"] = float((BETA / 4) * ((u - ustar) ** 2).sum(1).mean() * dt)
        else:
            out["KL_to_target"] = float("nan")
        return out


def rw_stats(delta, inB, n):
    """Self-normalised endpoint reweighting by w = exp(-delta) (reweight_endpoints.py): B fraction, its delta-method
    SE, ESS as a fraction of n, Var delta."""
    lw = -(delta - delta.min())
    w = torch.exp(lw - lw.max())
    W = w.sum()
    Bw = float((w * inB).sum() / W)
    return dict(rw_B=Bw, rw_B_se=float(torch.sqrt((w ** 2 * (inB - Bw) ** 2).sum()) / W),
                ess_frac=float(W ** 2 / (w ** 2).sum()) / n, var_delta=float(delta.var()),
                delta_finite=bool(torch.isfinite(delta).all()))


def cond_drift(net, R):
    """(step, tab) of a start-conditioned network: step(x, k, a0) for sampling, tab(X) reads each path's start from
    X[:, 0]."""
    N = R.N

    def step(x, k, a0):
        return net(x, torch.full_like(x, k * R.dt), a0)

    def tab(X):
        return net(X, R.tk[:N].expand(X.shape[0], N), X[:, :1])
    return step, tab


@torch.no_grad()
def eval_start(Re, fwd, helper, gnet, n, a_target, final=False, floors=False, cert=False):
    """Score start-conditioned networks at the start of Re's grid, with the networks' A fixed to it.  Returns the
    readouts against that grid, the helper error, endpoint reweighting at a = 1 and, with final, the probes, g's RMS
    and the exact-control floors.  The paths are returned for the post-refit helper error."""
    gt, N, dev = Re.gt, Re.N, Re.dev
    A0 = torch.full((n,), gt.A, device=dev)
    step, tab = cond_drift(fwd, Re)
    xs, bs = Re.sample_forward(step, n, starts=A0)
    D, u = Re.D_nograd(tab, xs, bs)
    out = Re.readouts(tab, xs, bs, a_target, Du=(D, u))
    out["helper_err"], out["helper_masked_frac"] = Re.helper_err(helper, xs[:4096])
    inB = (xs[:, -1] > gt.xs).double()
    out.update(rw_stats(D + Re.K(helper, xs, bs), inB, n))
    keep = xs[:4096].clone()
    del D, u, xs, bs
    if final:
        k1 = int(round(1.0 / Re.dt))
        px = WELL_A * torch.tensor([-1.6, -1.3, -0.25, 0.5, 1.3, 1.6], device=dev)   # in units of a
        px = px.clamp(float(gt.x[0]), float(gt.x[-1]))     # inside the walls (high-beta grids end before 1.6 a)
        pk = torch.full_like(px, k1, dtype=torch.long)
        pt = torch.full_like(px, k1 * Re.dt)
        pa = torch.full_like(px, gt.A)
        out["probe_x"] = px.tolist()
        out["probe_u"] = fwd(px, pt, pa).tolist()
        out["probe_ustar"] = gt.interp("ustar_a1", px, pk).tolist() if gt.has("ustar_a1") else None
        out["probe_rev"] = (Re.pin(px, pt, pa) + helper(px, pt, pa)).tolist()
        out["probe_revstar"] = gt.interp("rev_star", px, pk).tolist()
        if cert:
            gx = gnet(gt.x, torch.full_like(gt.x, gt.A))
            tgt = torch.log(gt.pT / gt.pi)
            w = gt.pi / gt.pi.sum()
            dlt = gx - tgt
            cst = (w * dlt).sum()
            out["g_rms"] = float(torch.sqrt((w * (dlt - cst) ** 2).sum()))
            inBg = gt.x > gt.xs
            out["g_rms_B"] = float(torch.sqrt((w[inBg] * (dlt[inBg] - cst) ** 2).sum() / w[inBg].sum()))
    if floors and gt.has("ustar_a1"):
        def exact_step(x, k, a0=None):
            return gt.interp("ustar_a1", x, torch.tensor(k, device=dev))

        def exact_tab(X):
            return gt.interp("ustar_a1", X, torch.arange(N, device=dev))

        ex, eb = Re.sample_forward(exact_step, n, starts=A0)
        Dx, ux = Re.D_nograd(exact_tab, ex, eb)
        fl = Re.readouts(exact_tab, ex, eb, 1.0, Du=(Dx, ux))
        fl.update(rw_stats(Dx + Re.K(helper, ex, eb), (ex[:, -1] > gt.xs).double(), n))
        out["floor_a1"] = fl
        # forward KL(Q || P_F) on exact-control paths, and the helper's error on exact paths by endpoint basin
        _, uf = Re.D_nograd(tab, ex, eb)
        out["KL_fwd"] = float((BETA / 4) * ((uf - ux) ** 2).sum(1).mean() * Re.dt)
        eB = ex[:, -1] > gt.xs
        out["helper_err_exact_B"] = Re.helper_err(helper, ex[eB][:4096])[0] if eB.any() else float("nan")
        out["helper_err_exact_A"] = Re.helper_err(helper, ex[~eB][:4096])[0] if (~eB).any() else float("nan")
    return out, keep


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


def main():
    ap = argparse.ArgumentParser()
    base = "C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/SCRATCH/nsde_toys/out/"
    ap.add_argument("--gt", default=base + "gt_adw_b5_T2.npz")
    ap.add_argument("--out", default=base + "run_o1.json")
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
    ap.add_argument("--pin", choices=["bb", "ou", "oulin"], default="bb", help="helper's default backward drift")
    ap.add_argument("--helper_exact", type=int, default=0, help="1: helper = the grid's physical reversal, never fitted")
    ap.add_argument("--prefit", type=int, default=0, help="1: fit the helper on the initial physics paths before round 1")
    ap.add_argument("--helper_beta2", type=float, default=-1.0, help="helper Adam beta2; -1 = --beta2")
    # start law (rung O2); 'fixed' runs the single start of --gt exactly as before
    ap.add_argument("--start_law", default="fixed", help="fixed | list:a1,a2,... | uniform:lo,hi")
    ap.add_argument("--heldout", default="", help="comma list of held-out starts (never drawn in training)")
    ap.add_argument("--heldout_halfwidth", type=float, default=0.15)
    ap.add_argument("--group", type=int, default=64, help="paths per start in every pool and draw")
    ap.add_argument("--k_starts", type=int, default=8, help="starts per pool per step (mb_on / k on-policy paths each)")
    ap.add_argument("--center", choices=["pooled", "per_start"], default="pooled")
    ap.add_argument("--eval_gts", default="", help="comma list of grid npz paths, one per scored start")
    ap.add_argument("--n_eval_round", type=int, default=4096, help="paths per scored start at the end of each round")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    dev = torch.device(args.device)

    gt = GT(args.gt, dev)
    set_potential(**gt.potential)        # the grid is the potential's single source of truth
    R = Run(gt, args)
    N = R.N
    # the system this run trains on: the grid's potential, sigma, and U''(A) at the --gt start with the curvature the
    # 'ou'/'oulin' pins use there (a start-conditioned run computes the pin curvature per start)
    system = dict(potential(), sigma=SIG, A=R.A, x_saddle=gt.xs, U2_A=float(R.H), pin_curvature=float(R.Hp))
    print(json.dumps({"system": system}), flush=True)
    cond = R.cond
    csched = parse_c_sched(args)
    nR = len(csched)
    hw = args.width if args.helper_width < 0 else args.helper_width
    hd = args.depth if args.helper_depth < 0 else args.helper_depth
    if cond:
        law = StartLaw(args.start_law, args.heldout, args.heldout_halfwidth)
        g, k_st = args.group, args.k_starts
        for name in ("n_fit", "n_refresh", "n_off", "max_off"):
            if getattr(args, name) % g:
                raise ValueError(f"--{name} must be a multiple of --group {g}")
        if args.mb_on % k_st or args.mb_off % k_st:
            raise ValueError("--mb_on and --mb_off must be multiples of --k_starts")
        if args.helper_exact:
            raise ValueError("--helper_exact needs a grid per start: fixed law only")
        if args.center == "pooled" and any(not math.isinf(c) for c in csched):
            raise ValueError("--center pooled has the right optimum only at c = inf: use --center per_start "
                             "or an all-inf --c_sched")
        m_on, m_off = args.mb_on // k_st, args.mb_off // k_st
        evals = []
        for p in [s for s in args.eval_gts.split(",") if s]:
            ge = GT(p, dev)
            if abs(ge.T - gt.T) > 1e-12 or abs(ge.dt - gt.dt) > 1e-15:
                raise ValueError(f"{p}: T, dt = {ge.T}, {ge.dt} differ from --gt's {gt.T}, {gt.dt}")
            if ge.potential != gt.potential:
                raise ValueError(f"{p}: potential {ge.potential} differs from --gt's {gt.potential}")
            with open(p.replace(".npz", ".json")) as f:
                gj = json.load(f)
            # heldout: never a training start (outside the law's support); in_window: inside a --heldout window
            evals.append((f"{ge.A:+.4f}", Run(ge, args, cond=True), gj,
                          dict(heldout=not law.in_support(ge.A), in_window=not law.allowed(ge.A))))
    elif args.eval_gts:
        raise ValueError("--eval_gts scores a start-conditioned run: set --start_law")
    fwd = Net(args.width, args.depth, R.T, args.tfeat, args.act, cond=int(cond)).to(dev)
    helper = ExactHelper(R).to(dev) if args.helper_exact else \
        Net(hw, hd, R.T, args.tfeat, args.act, cond=int(cond)).to(dev)
    gnet = Net1(cond=int(cond)).to(dev)
    fparams = list(fwd.parameters()) + (list(gnet.parameters()) if args.cert > 0 else [])
    opt_f = torch.optim.Adam(fparams, lr=args.lr, betas=(0.9, args.beta2))
    hlr = args.lr if args.helper_lr < 0 else args.helper_lr
    hb2 = args.beta2 if args.helper_beta2 < 0 else args.helper_beta2
    opt_h = torch.optim.Adam(helper.parameters(), lr=hlr, betas=(0.9, hb2))
    # an OU pin evaluates b at x_N (and at x_1 when noising) beyond what scoring already needs
    extra = 1 if args.pin in ("ou", "oulin") else 0
    lr_f = make_lr_fn(args.sched, args.lr, args.lr_min, args.warmup)
    lr_h = make_lr_fn(args.helper_sched, hlr, hlr / 20, max(1, args.helper_steps // 10))
    ema = copy.deepcopy(fwd) if args.ema > 0 else None
    log = dict(args=vars(args), c_sched=[str(c) for c in csched], system=system, rounds=[])
    if cond:
        log["start_law"] = law.describe()
        log["grids_per_start"] = {key: dict(gj, **held, path=Re.gt.path) for key, Re, gj, held in evals}

    def drift_of(net):
        if cond:
            return cond_drift(net, R)

        def step(x, k):
            return net(x, torch.full_like(x, k * R.dt))

        def tab(X):
            return net(X, R.tk[:N].expand(X.shape[0], N))
        return step, tab

    def new_starts(n):
        """Each path's start for a draw of n paths: one law draw per group of --group paths (None for a fixed law)."""
        return law.draw(n // g, dev).repeat_interleave(g) if cond else None

    def group_rows(n_rows, m):
        """k_starts whole groups of a pool of n_rows rows (groups are contiguous), m rows from each."""
        gi = torch.randint(n_rows // g, (k_st,), device=dev)
        return (gi[:, None] * g + torch.randint(g, (k_st, m), device=dev)).reshape(-1)

    def pooled(d_):
        """Round-level readouts: in conditional mode they pool paths from many starts, so their keys get 'pooled_'."""
        return {f"pooled_{k}": v for k, v in d_.items()} if cond else d_

    def eval_rng():
        """Scoring draws inside a forked RNG, so the trained networks do not depend on which starts are scored."""
        return torch.random.fork_rng(devices=[torch.cuda.current_device()] if dev.type == "cuda" else [])

    def score_starts(n, a_t, final=False):
        res, paths = {}, {}
        for key, Re, gj, held in evals:
            r_, p_ = eval_start(Re, fwd, helper, gnet, n, a_t, final=final, floors=final and bool(args.floors),
                                cert=args.cert > 0)
            r_.update(held)
            r_["piB"], r_["pTB"], r_["KL_pi_pT"] = gj["piB"], gj["pTB"], gj["KL_pi_pT"]
            res[key], paths[key] = r_, p_
        return res, paths

    curves = dict(fwd_loss=[], fwd_std_on=[], fwd_std_off=[], fwd_round=[], cert_loss=[], helper_loss=[],
                  helper_round=[], probes=[], helper_probes=[])
    log["curves"] = curves
    snaps = []           # per-round networks for the .pt (no random numbers drawn)

    def snap(net):
        return {k: v.detach().clone() for k, v in net.state_dict().items()}
    gstep = 0
    t0 = time.time()
    t_eval = 0.0
    step_f, _ = drift_of(fwd)
    on_x, on_b = R.sample_forward(step_f, args.n_fit, starts=new_starts(args.n_fit))
    R.calls_train += args.n_fit * (N + extra)
    off_x = torch.empty(0, N + 1, device=dev)
    off_b = torch.empty(0, N, device=dev)
    if args.prefit and not args.helper_exact:
        log["prefit_loss"] = R.fit_helper(helper, opt_h, on_x, args.helper_steps, args.pairs)

    for r in range(1, nR + 1):
        c = csched[r - 1]
        a = a_of(c)
        if args.reset_opt and r > 1:
            opt_f = torch.optim.Adam(fparams, lr=args.lr, betas=(0.9, args.beta2))
        nx, nb = R.sample_bridge(args.n_off, helper if args.noise == "helper" else None, args.data_B_share,
                                 starts=new_starts(args.n_off))
        R.calls_train += args.n_off * (N + extra)
        off_x, off_b = torch.cat([off_x, nx])[-args.max_off:], torch.cat([off_b, nb])[-args.max_off:]
        K_on, K_off = R.K(helper, on_x, on_b), R.K(helper, off_x, off_b)
        losses = []
        step_f, tab_f = drift_of(fwd)
        for s in range(args.fwd_steps):
            if s > 0 and s % args.refresh_every == 0:
                fx, fb = R.sample_forward(step_f, args.n_refresh, starts=new_starts(args.n_refresh))
                R.calls_train += args.n_refresh * (N + extra)
                on_x = torch.cat([on_x[args.n_refresh:], fx])
                on_b = torch.cat([on_b[args.n_refresh:], fb])
                K_on = torch.cat([K_on[args.n_refresh:], R.K(helper, fx, fb)])
                pr = R.readouts(tab_f, fx, fb, a, kl=not cond)
                curves["probes"].append(dict(step=gstep, round=r, a=a, calls_train=R.calls_train,
                                             **pooled({k: pr[k] for k in ("B_frac", "bias_cost", "KL_to_target")})))
            for g_ in opt_f.param_groups:
                g_["lr"] = lr_f(s, args.fwd_steps)
            if cond:
                i_on = group_rows(on_x.shape[0], m_on)
                i_off = group_rows(off_x.shape[0], m_off)
            else:
                i_on = torch.randint(on_x.shape[0], (args.mb_on,), device=dev)
                i_off = torch.randint(off_x.shape[0], (args.mb_off,), device=dev)
            X = torch.cat([on_x[i_on], off_x[i_off]])
            Bv = torch.cat([on_b[i_on], off_b[i_off]])
            Kv = torch.cat([K_on[i_on], K_off[i_off]])
            Dv, _ = R.D(fwd, X, Bv)
            delta = Dv + a * Kv
            if cond and args.center == "per_start":
                _, inv = torch.unique(X[:, 0], return_inverse=True)
                cnt = torch.bincount(inv).double()
                mu = torch.zeros(cnt.shape[0], device=dev).index_add(0, inv, delta) / cnt
                loss = ((delta - mu[inv]) ** 2).mean()
            else:
                loss = ((delta - delta.mean()) ** 2).mean()
            if args.cert > 0:
                gv = gnet(X[:, -1], X[:, 0]) if cond else gnet(X[:, -1])
                cl = ((-Dv - gv) ** 2).mean()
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
        snaps.append(dict(round=r, fwd=snap(fwd), helper=snap(helper), gnet=snap(gnet)))
        step_f, tab_f = drift_of(fwd)
        xs, bs = R.sample_forward(step_f, args.n_fit, starts=new_starts(args.n_fit))
        R.calls_train += args.n_fit * (N + extra)
        ro = R.readouts(tab_f, xs, bs, a, kl=not cond)
        rec = dict(round=r, c=("inf" if math.isinf(c) else c), a=a,
                   logvar_loss_last50=float(np.mean(losses[-50:])), **pooled(ro))
        curves["probes"].append(dict(step=gstep, round=r, a=a, calls_train=R.calls_train,
                                     **pooled({k: ro[k] for k in ("B_frac", "bias_cost", "KL_to_target")})))
        if cond:
            # the training grid's reversal belongs to one start: per-start helper errors are in per_start
            rec["helper_err_before"], rec["helper_masked_frac"] = float("nan"), float("nan")
            te = time.time()
            with eval_rng():
                rec["per_start"], ev_paths = score_starts(args.n_eval_round, a)
            t_eval += time.time() - te
        else:
            rec["helper_err_before"], rec["helper_masked_frac"] = R.helper_err(helper, xs)
        if r < nR and not args.helper_exact:
            hstart = len(curves["helper_loss"])

            def hprobe(it, r=r, hstart=hstart):
                curves["helper_probes"].append(dict(step=hstart + it, round=r,
                                                    helper_err=R.helper_err(helper, xs[:512])[0]))

            rec["helper_fit_loss"] = R.fit_helper(helper, opt_h, xs, args.helper_steps, args.pairs,
                                                  lr_fn=lr_h if args.helper_sched != "const" else None,
                                                  curve=curves["helper_loss"], probe=None if cond else hprobe)
            curves["helper_round"] += [r] * args.helper_steps
            if cond:
                rec["helper_err_after"] = float("nan")
                te = time.time()
                with eval_rng():
                    for key, Re, _, _ in evals:
                        rec["per_start"][key]["helper_err_after"] = Re.helper_err(helper, ev_paths[key])[0]
                t_eval += time.time() - te
            else:
                rec["helper_err_after"], _ = R.helper_err(helper, xs)
        on_x, on_b = xs, bs
        rec["calls_train"] = R.calls_train
        rec["wall_s"] = time.time() - t0
        if cond:
            rec["wall_eval_s"] = t_eval
        log["rounds"].append(rec)
        print(json.dumps(rec), flush=True)

    if cond:
        # final per-start evaluation with --n_eval paths and the exact-control floors; eval calls not counted
        te = time.time()
        log["final_per_start"], _ = score_starts(args.n_eval, 1.0, final=True)
        t_eval += time.time() - te
        with open(os.path.join(os.path.dirname(args.gt), os.path.basename(args.gt).replace(".npz", ".json"))) as f:
            # --gt supplies only pi, T and dt in conditional mode; its start-dependent scalars describe no start here
            log["train_grid"] = {k: v for k, v in json.load(f).items() if k in ("piB", "x_saddle")}
        log["calls_train"] = R.calls_train
        log["wall_s"] = time.time() - t0
        log["wall_eval_s"] = t_eval
        with open(args.out, "w") as f:
            json.dump(log, f, indent=1)
        torch.save(dict(fwd=fwd.state_dict(), helper=helper.state_dict(), gnet=gnet.state_dict(), rounds=snaps),
                   args.out.replace(".json", ".pt"))
        keys = ("heldout", "B_frac", "B_frac_se", "rw_B", "rw_B_se", "piB", "KL_to_target", "logw_spread",
                "helper_err", "ess_frac")
        print(json.dumps({"final_per_start": {s: {k: v.get(k) for k in keys} for s, v in log["final_per_start"].items()},
                          "calls_train": log["calls_train"], "wall_s": log["wall_s"], "wall_eval_s": t_eval},
                         indent=1))
        return

    # final evaluation and floors (exact controls through the same evaluator); eval calls not counted
    step_f, tab_f = drift_of(fwd)
    xs, bs = R.sample_forward(step_f, args.n_eval)
    log["final"] = R.readouts(tab_f, xs, bs, 1.0)
    log["final"]["helper_err"], _ = R.helper_err(helper, xs[:4096])
    F = log["final"]
    with torch.no_grad():
        # wall and barrier probes at t = 1: learned drift and helper reversal against the grid
        k1 = int(round(1.0 / R.dt))
        px = WELL_A * torch.tensor([-1.6, -1.3, -0.25, 0.5, 1.3, 1.6], device=dev)   # in units of a
        px = px.clamp(float(gt.x[0]), float(gt.x[-1]))     # inside the walls (high-beta grids end before 1.6 a)
        pk = torch.full_like(px, k1, dtype=torch.long)
        pt = torch.full_like(px, k1 * R.dt)
        F["probe_x"] = px.tolist()
        F["probe_u"] = fwd(px, pt).tolist()
        F["probe_ustar"] = gt.interp("ustar_a1", px, pk).tolist()
        F["probe_rev"] = (R.pin(px, pt) + helper(px, pt)).tolist()
        F["probe_revstar"] = gt.interp("rev_star", px, pk).tolist()
        if args.cert > 0:
            # g learns log p_T(x|A) - log pi(x) + const: pi-weighted RMS against the grid after the best constant
            gx = gnet(gt.x)
            tgt = torch.log(gt.pT / gt.pi)
            w = gt.pi / gt.pi.sum()
            dlt = gx - tgt
            cst = (w * dlt).sum()
            F["g_rms"] = float(torch.sqrt((w * (dlt - cst) ** 2).sum()))
            inB = gt.x > gt.xs
            F["g_rms_B"] = float(torch.sqrt((w[inB] * (dlt[inB] - cst) ** 2).sum() / w[inB].sum()))
    if args.floors:
        for a in (1.0, 0.5):
            name = f"ustar_a{a:g}"
            if not gt.has(name):           # a grid made with --a_list 1.0 has no a = 0.5 control
                continue

            def exact_step(x, k, name=name):
                return gt.interp(name, x, torch.tensor(k, device=dev))

            def exact_tab(X, name=name):
                return gt.interp(name, X, torch.arange(N, device=dev))

            ex, eb = R.sample_forward(exact_step, args.n_eval)
            log[f"floor_a{a:g}"] = R.readouts(exact_tab, ex, eb, a)
            if a == 1.0:
                with torch.no_grad():
                    # forward KL(Q || P_F) on exact-control paths (mass-covering), and the helper's error on
                    # exact paths split by endpoint basin
                    _, uf = R.D_nograd(tab_f, ex, eb)
                    us = torch.cat([gt.interp(name, ex[s:s + 1024, :N], torch.arange(N, device=dev))
                                    for s in range(0, ex.shape[0], 1024)])
                    F["KL_fwd"] = float((BETA / 4) * ((uf - us) ** 2).sum(1).mean() * R.dt)
                    eB = ex[:, -1] > gt.xs
                    F["helper_err_exact_B"] = R.helper_err(helper, ex[eB][:4096])[0] if eB.any() else float("nan")
                    F["helper_err_exact_A"] = R.helper_err(helper, ex[~eB][:4096])[0]
    with open(os.path.join(os.path.dirname(args.gt), os.path.basename(args.gt).replace(".npz", ".json"))) as f:
        log["grid"] = json.load(f)
    log["calls_train"] = R.calls_train
    log["wall_s"] = time.time() - t0
    with open(args.out, "w") as f:
        json.dump(log, f, indent=1)
    torch.save(dict(fwd=fwd.state_dict(), helper=helper.state_dict(), gnet=gnet.state_dict(), rounds=snaps),
               args.out.replace(".json", ".pt"))
    keys = ["final", "calls_train", "wall_s"] + (["floor_a1"] if args.floors else [])
    print(json.dumps({k: log[k] for k in keys}, indent=1))


if __name__ == "__main__":
    main()
