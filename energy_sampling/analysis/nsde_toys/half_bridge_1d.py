"""Smallest trained version of the start-conditioned half-bridge (design note section 3.19, rung O1).

1D asymmetric double well (ground_truth.py), one fixed start A, horizon T, Euler-Maruyama step dt.

Processes (t_k = k dt, x_0 = A):
  forward   x_{k+1} = x_k + [b(x_k) + u_theta(x_k, t_k)] dt + sigma sqrt(dt) xi
  physics   the same step with u = 0                      (reference, never learned)
  helper    x_k = x_{k+1} + [-(x_{k+1} - A) / t_{k+1} + r_phi(x_{k+1}, t_{k+1})] dt
                  + sqrt(k / (k+1) sigma^2 dt) xi,  k = N-1 .. 1;  x_0 = A
            (r_phi = 0 is the Brownian bridge pinned at A).  --pin ou replaces the pin -(x-A)/t by
            b(x) - 2H(x-A)/expm1(2Ht), H = U''(A): the same limit as t -> 0, and the physical reversal b(x) of
            equilibrium Langevin for t >> 1/(2H), so the helper defaults to physics where it has no data.
            --helper_exact 1 uses the grid's physical reversal (a control); --prefit 1 fits the helper on the
            initial physics paths before round 1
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


def U(x):
    return (x ** 2 - 1) ** 2 + TILT * x


def bfun(x):
    return -(4 * x * (x ** 2 - 1) + TILT)


class Net(nn.Module):
    """MLP f(x, t), float32 inside, zero output at initialisation.  tfeat > 0 adds sin/cos(pi j t / T)."""

    def __init__(self, width, depth, T, tfeat=0, act="silu"):
        super().__init__()
        self.tfeat = tfeat
        layers, d = [], 2 + 2 * tfeat
        A = {"silu": nn.SiLU, "tanh": nn.Tanh, "gelu": nn.GELU}[act]
        for _ in range(depth):
            layers += [nn.Linear(d, width), A()]
            d = width
        last = nn.Linear(d, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*layers, last).float()
        self.T = T

    def forward(self, x, t):
        s = t / self.T
        feats = [x, s]
        for j in range(1, self.tfeat + 1):
            feats += [torch.sin(math.pi * j * s), torch.cos(math.pi * j * s)]
        z = torch.stack(feats, -1).float()
        return self.net(z).squeeze(-1).double()


class Net1(nn.Module):
    """g_psi(x_T) for the certificate penalty."""

    def __init__(self, width=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 1)).float()

    def forward(self, x):
        return self.net(x[:, None].float()).squeeze(-1).double()


class GT:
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
    """Helper correction that makes the helper the grid's physical reversal: r = rev* - pin (NaN -> 0)."""

    def __init__(self, run):
        super().__init__()
        self.run = run
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x, t):
        R = self.run
        k = (t / R.dt).round().long()
        r = R.gt.interp("rev_star", x, k) - R.pin(x, t)
        return torch.where(torch.isfinite(r), r, torch.zeros_like(r))


class Run:
    def __init__(self, gt, args):
        self.gt, self.a = gt, args
        self.dev = gt.dev
        self.A, self.T, self.dt = gt.A, gt.T, gt.dt
        self.N = int(round(self.T / self.dt))
        self.tk = self.dt * torch.arange(self.N + 1, dtype=torch.float64, device=self.dev)
        self.calls_train = 0
        self.pin_kind = getattr(args, "pin", "bb")
        self.H = 12 * self.A ** 2 - 4          # U''(A)

    def pin(self, x, t):
        """Helper's default backward drift: Brownian bridge pinned at A ('bb'), or the exact reversal of the
        harmonic A well with the true force b(x) in place of the harmonic one ('ou'): tends to -(x-A)/t as
        t -> 0 and to b(x) (the reversal of equilibrium Langevin) for t >> 1/(2H)."""
        if self.pin_kind == "bb":
            return -(x - self.A) / t
        return bfun(x) - 2 * self.H * (x - self.A) / torch.expm1(2 * self.H * t)

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample_forward(self, drift, n, chunk=8192):
        """drift(x, k) -> learned part of the drift at step k; returns paths (n, N+1) and b (n, N)."""
        N, dt, dev = self.N, self.dt, self.dev
        XS, BS = [], []
        for s in range(0, n, chunk):
            m = min(chunk, n - s)
            xs = torch.empty(m, N + 1, device=dev)
            bs = torch.empty(m, N, device=dev)
            x = torch.full((m,), self.A, device=dev)
            xs[:, 0] = x
            for k in range(N):
                bk = bfun(x)
                bs[:, k] = bk
                x = x + (bk + drift(x, k)) * dt + SIG * math.sqrt(dt) * torch.randn(m, device=dev)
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
    def sample_bridge(self, n, helper=None, B_share=-1.0):
        """Backward from x_T ~ pi (grid inverse CDF + jitter within a cell) to A: the Brownian bridge
        pinned at A, plus the helper's correction r_phi when a helper is given."""
        N, dt = self.N, self.dt
        x = self.sample_endpoints(n, B_share)
        xs = torch.empty(n, N + 1, device=self.dev)
        xs[:, N] = x
        for k in range(N - 1, 0, -1):
            t1 = torch.full_like(x, (k + 1) * dt)
            drift = self.pin(x, t1) if helper is not None else -(x - self.A) / t1
            if helper is not None:
                drift = drift + helper(x, t1)
            x = x + drift * dt + math.sqrt(k / (k + 1) * SIG2 * dt) * torch.randn(n, device=self.dev)
            xs[:, k] = x
        xs[:, 0] = self.A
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
            mean = xk1 + (self.pin(xk1, tt) + helper(xk1, tt)) * dt
            out[s:s + chunk] = (-(xk - mean) ** 2 / (2 * var) - 0.5 * torch.log(2 * math.pi * var)).sum(1)
        return out

    def K(self, helper, xs, bs):
        with torch.no_grad():
            return self.log_phys(xs, bs) + BETA * U(xs[:, -1]) - self.log_PB(helper, xs)

    def D(self, fwd, xs, bs):
        """log P_F - log P_phys per path (differentiable in theta; paths detached)."""
        N = self.N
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
            y = (xk - xk1) / dt - self.pin(xk1, t1)
            w = (k + 1).double() / k.double()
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
    def readouts(self, drift_tab, xs, bs, a_target):
        """drift_tab(X) -> u on X[:, :N] (no grad).  a_target picks the exact control to compare to."""
        gt, N, dt = self.gt, self.N, self.dt
        D, u = self.D_nograd(drift_tab, xs, bs)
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
        if gt.has(name):
            ustar = torch.cat([gt.interp(name, xs[s:s + 1024, :N], kk) for s in range(0, n, 1024)])
            out["KL_to_target"] = float((BETA / 4) * ((u - ustar) ** 2).sum(1).mean() * dt)
        else:
            out["KL_to_target"] = float("nan")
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
    ap.add_argument("--pin", choices=["bb", "ou"], default="bb", help="helper's default backward drift")
    ap.add_argument("--helper_exact", type=int, default=0, help="1: helper = the grid's physical reversal, never fitted")
    ap.add_argument("--prefit", type=int, default=0, help="1: fit the helper on the initial physics paths before round 1")
    ap.add_argument("--helper_beta2", type=float, default=-1.0, help="helper Adam beta2; -1 = --beta2")
    args = ap.parse_args()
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
            return net(x, torch.full_like(x, k * R.dt))

        def tab(X):
            return net(X, R.tk[:N].expand(X.shape[0], N))
        return step, tab

    curves = dict(fwd_loss=[], fwd_std_on=[], fwd_std_off=[], fwd_round=[], cert_loss=[], helper_loss=[],
                  helper_round=[], probes=[], helper_probes=[])
    log["curves"] = curves
    gstep = 0
    t0 = time.time()
    step_f, _ = drift_of(fwd)
    on_x, on_b = R.sample_forward(step_f, args.n_fit)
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
                                             **{k: pr[k] for k in ("B_frac", "bias_cost", "KL_to_target")}))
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
                                     **{k: rec[k] for k in ("B_frac", "bias_cost", "KL_to_target")}))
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
    F = log["final"]
    with torch.no_grad():
        # wall and barrier probes at t = 1: learned drift and helper reversal against the grid
        k1 = int(round(1.0 / R.dt))
        px = torch.tensor([-1.6, -1.3, -0.25, 0.5, 1.3, 1.6], device=dev)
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
    torch.save(dict(fwd=fwd.state_dict(), helper=helper.state_dict(), gnet=gnet.state_dict()),
               args.out.replace(".json", ".pt"))
    keys = ["final", "calls_train", "wall_s"] + (["floor_a1"] if args.floors else [])
    print(json.dumps({k: log[k] for k in keys}, indent=1))


if __name__ == "__main__":
    main()
