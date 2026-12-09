"""1-D double well: which training loss moves basin MASS and which moves basin WIDTH (owner go 2026-12-08).

Target p(x) = exp(-E(x)) / Z, E(x) = h (x^2 - 1)^2 + c x (T = 1). Model q: a 1-D monotone rational-quadratic spline
flow (the toy ladder's family) x = a g(z) + b, z ~ N(0, 1). Everything a loss or a readout needs is computed on fixed
grids, so the "exact" runs carry no sampling noise; the "mc" runs draw the toy's minibatches (256 fresh, 64 stored).

Losses, in the toy's forms (analysis/toy_ladder/run.py), u = log R - log q, log R = -E:
  tb    pooled Huber TB against a detached level L = the recipe's M-estimate (tbx: exact log Z): q's draws (held fixed: no reparameterisation) at knee
        beta_f, stored rows at knee beta_b; stored rows = kicked copies of the two minima (radius sigma_k x
        10^U(log10 kick_lo, log10 kick_hi), random sign, equal rows per minimum, sigma_k = the basin's thermal width)
  pw    pathwise reverse KL (sticking the landing): grad of mean_i f_i . x_i(theta), f = d/dx(log q - log R) held
        fixed, x_i(theta) = the flow at draw i's base point
  sm    score matching on q's draws, per-row Huber on r = sigma (d/dx log q - d/dx log R), knee 1 (smraw: plain r^2,
        whose expectation is dominated by q's rare draws beyond the walls: 65% of it from |z| in [3, 5] at the hot
        start, gradient ~500x the body's)
  mle   maximum likelihood on the stored rows (the toy's MLE phase)
Mixes: tb+pw at pw_frac x |grad tb| (the toy's scaling, _pathwise_add); tb+sm at weight w added to the loss.

Readouts (exact, on the x grid): m_L = q's mass left of the barrier top x_b; T_eff (TeL, TeR) = the temperature whose
p_T has q's core width (interquartile range) in that basin; dm = m_L - p_T's m_L at q's T_eff (a mass error that a
pure heating or cooling does not produce); T_L, T_R = Var_q(x | basin) / Var_p(x | basin) (inflated by mass near the
barrier); KL(p||q).

  python dw.py floor                       best fit of p by this flow (the family's floor)
  python dw.py exact  [--h 4] [--steps 3000]      expected-gradient trajectories, every start x every loss arm
  python dw.py mc     [--h 4] [--seeds 3]          minibatch trajectories
  python dw.py snr    [--hs 2,4,8]                 minibatch gradient signal / noise on the mass and width directions
  python dw.py snrd   [--dims 1,2,4,8,16,32]       the same per coordinate in a product of d wells
  python dw.py mcd    [--dims 1,4,16] [--lrs 3e-3,3e-4]   minibatch TRAINING in a product of d wells, factorized flow
  python dw.py checkd                              checks of mcd's flow, gradients, and per-step time
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.set_num_threads(int(os.environ.get('DW_THREADS', '2')))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')

# ------------------------------------------------------------------ target


class Target:
    def __init__(self, h=4.0, c=0.5, T=1.0, lo=-4.0, hi=4.0, n=32001):
        self.h, self.c, self.T = h, c, T
        self.x = torch.linspace(lo, hi, n)
        self.dx = float(self.x[1] - self.x[0])
        e = self.E(self.x)
        lw = -e / T
        self.logZ = float(torch.logsumexp(lw, 0) + math.log(self.dx))
        self.p = torch.exp(lw - self.logZ)                      # density on the grid
        # minima and barrier top: stationary points of E
        mid = (self.x > -0.6) & (self.x < 0.6)
        self.xb = float(self.x[mid][torch.argmax(e[mid])])
        left, right = self.x < self.xb, self.x >= self.xb
        self.mu = (float(self.x[left][torch.argmin(e[left])]), float(self.x[right][torch.argmin(e[right])]))
        # basin thermal widths from the curvature at each minimum, E''(x) = h (12 x^2 - 4)
        self.sig = tuple(math.sqrt(T / (h * (12 * m * m - 4))) for m in self.mu)
        self.left = left
        self.mL = float((self.p * left).sum() * self.dx)
        self.var = tuple(self._var(self.p, s) for s in (left, right))
        # p at temperature T, on a T grid: each basin's core width (interquartile range) and the left mass. q's
        # effective temperature in a basin = the T whose p_T has q's core width there (robust to mass near the barrier,
        # unlike the variance ratio); q's mass error = m_L - p_T's m_L at q's effective temperature, so cooling alone
        # does not read as moving mass (fidelity review 2026-12-08)
        self.Tg = torch.exp(torch.linspace(math.log(0.15), math.log(6.0), 400))
        iq, mlT = [], []
        for Tv in self.Tg.tolist():
            d = self.density_at(T_start=Tv)
            iq.append([self._iqr(d, left), self._iqr(d, right)])
            mlT.append(float((d * left).sum() * self.dx))
        self.iqr_T = torch.tensor(iq)
        self.mL_T = torch.tensor(mlT)
        self.iqr_p = (self._iqr(self.p, left), self._iqr(self.p, right))

    def E(self, x):
        return self.h * (x * x - 1.0) ** 2 + self.c * x

    def log_r(self, x):
        return -self.E(x) / self.T

    def dlog_r(self, x):
        return -(4 * self.h * x * (x * x - 1.0) + self.c) / self.T

    def _var(self, dens, mask):
        w = dens * mask
        m0 = w.sum()
        m1 = (w * self.x).sum() / m0
        return float(((w * (self.x - m1) ** 2).sum() / m0))

    def _iqr(self, dens, mask):
        w = dens * mask
        c = torch.cumsum(w, 0)
        c = c / c[-1]
        q1 = float(self.x[torch.searchsorted(c, torch.tensor(0.25))])
        q3 = float(self.x[torch.searchsorted(c, torch.tensor(0.75))])
        return q3 - q1

    def t_eff(self, iqr, k):
        """The temperature whose p_T has core width iqr in basin k (log-linear interpolation on the T grid; clipped
        to the grid's ends)."""
        col = self.iqr_T[:, k]
        lt = torch.log(self.Tg)
        v = min(max(iqr, float(col[0])), float(col[-1]))
        j = int(torch.searchsorted(col, torch.tensor(v)).clamp(1, len(col) - 1))
        a = (v - float(col[j - 1])) / max(float(col[j] - col[j - 1]), 1e-300)
        return math.exp(float(lt[j - 1]) + a * float(lt[j] - lt[j - 1]))

    def mL_at(self, T):
        lt = torch.log(self.Tg)
        v = min(max(math.log(T), float(lt[0])), float(lt[-1]))
        j = int(torch.searchsorted(lt, torch.tensor(v)).clamp(1, len(lt) - 1))
        a = (v - float(lt[j - 1])) / float(lt[j] - lt[j - 1])
        return float(self.mL_T[j - 1] + a * (self.mL_T[j] - self.mL_T[j - 1]))

    def density_at(self, T_start=1.0, mL=None):
        """A known start density on the grid: p's shape at temperature T_start, optionally with its basins
        reweighted to left mass mL."""
        lw = -self.E(self.x) / T_start
        d = torch.exp(lw - torch.logsumexp(lw, 0)) / self.dx
        if mL is not None:
            a = (d * self.left).sum() * self.dx
            d = torch.where(self.left, d * mL / a, d * (1 - mL) / (1 - a))
        return d

# ------------------------------------------------------------------ rational-quadratic spline flow (1-D)


MIN_W, MIN_H, MIN_D = 1e-3, 1e-3, 1e-3


def _knots(W, H, D, B):
    K = W.shape[0]
    w = MIN_W + (1 - MIN_W * K) * F.softmax(W, 0)
    h = MIN_H + (1 - MIN_H * K) * F.softmax(H, 0)
    cw = F.pad(torch.cumsum(w, 0), (1, 0)) * 2 * B - B
    ch = F.pad(torch.cumsum(h, 0), (1, 0)) * 2 * B - B
    cw = torch.cat([cw.new_tensor([-B]), cw[1:-1], cw.new_tensor([B])])
    ch = torch.cat([ch.new_tensor([-B]), ch[1:-1], ch.new_tensor([B])])
    d = torch.cat([D.new_ones(1), MIN_D + F.softplus(D), D.new_ones(1)])   # unit slope at the ends (identity tails)
    return cw, ch, d


def rqs(v, W, H, D, B, inverse=False):
    """Monotone RQ spline on [-B, B], identity outside. Returns (output, log |d output / d input|)."""
    cw, ch, d = _knots(W, H, D, B)
    inside = (v > -B) & (v < B)
    vi = v.clamp(-B + 1e-12, B - 1e-12)
    knots = ch if inverse else cw
    k = (torch.searchsorted(knots.detach().contiguous(), vi.detach().contiguous()) - 1).clamp(0, W.shape[0] - 1)
    xk, wk = cw[k], cw[k + 1] - cw[k]
    yk, hk = ch[k], ch[k + 1] - ch[k]
    dk, dk1 = d[k], d[k + 1]
    s = hk / wk
    if not inverse:
        th = (vi - xk) / wk
        t1 = th * (1 - th)
        num = hk * (s * th * th + dk * t1)
        den = s + (dk1 + dk - 2 * s) * t1
        out = yk + num / den
        dn = s * s * (dk1 * th * th + 2 * s * t1 + dk * (1 - th) ** 2)
        lad = torch.log(dn) - 2 * torch.log(den)
    else:
        dy = vi - yk
        A = hk * (s - dk) + dy * (dk1 + dk - 2 * s)
        Bq = hk * dk - dy * (dk1 + dk - 2 * s)
        C = -s * dy
        disc = (Bq * Bq - 4 * A * C).clamp_min(0)
        th = (2 * C) / (-Bq - torch.sqrt(disc))
        out = th * wk + xk
        t1 = th * (1 - th)
        den = s + (dk1 + dk - 2 * s) * t1
        dn = s * s * (dk1 * th * th + 2 * s * t1 + dk * (1 - th) ** 2)
        lad = -(torch.log(dn) - 2 * torch.log(den))
    out = torch.where(inside, out, v)
    lad = torch.where(inside, lad, torch.zeros_like(lad))
    return out, lad


class Flow(torch.nn.Module):
    """x = a g(z) + b, g an RQ spline on [-B, B] with K bins; z ~ N(0, 1)."""

    def __init__(self, K=32, B=6.0):
        super().__init__()
        self.K, self.B = K, B
        self.W = torch.nn.Parameter(torch.zeros(K))
        self.H = torch.nn.Parameter(torch.zeros(K))
        self.D = torch.nn.Parameter(torch.full((K - 1,), math.log(math.e - 1)))   # softplus -> 1: identity start
        self.log_a = torch.nn.Parameter(torch.tensor(0.0))
        self.b = torch.nn.Parameter(torch.tensor(0.0))

    def forward_x(self, z):
        g, lad = rqs(z, self.W, self.H, self.D, self.B)
        return torch.exp(self.log_a) * g + self.b, lad + self.log_a

    def z_of(self, x):
        y = (x - self.b) / torch.exp(self.log_a)
        z, lad = rqs(y, self.W, self.H, self.D, self.B, inverse=True)
        return z, lad - self.log_a

    def log_q(self, x):
        z, lad = self.z_of(x)
        return -0.5 * z * z - 0.5 * math.log(2 * math.pi) + lad

    def sample(self, n, gen):
        z = torch.randn(n, generator=gen)
        with torch.no_grad():
            x, _ = self.forward_x(z)
        return x, z

# ------------------------------------------------------------------ readouts


def readouts(t, flow):
    with torch.no_grad():
        return readouts_lq(t, flow.log_q(t.x))


def readouts_lq(t, lq):
    """readouts from a 1-D log q on t's x grid (also one coordinate of the factorized d-dim flow)."""
    with torch.no_grad():
        q = torch.exp(lq)
        mass = float(q.sum() * t.dx)
        mL = float((q * t.left).sum() * t.dx)
        TL = t._var(q, t.left) / t.var[0]
        TR = t._var(q, ~t.left) / t.var[1]
        ok = t.p > 1e-300
        kl = float((t.p[ok] * (torch.log(t.p[ok]) - lq[ok])).sum() * t.dx)
        teL, teR = t.t_eff(t._iqr(q, t.left), 0), t.t_eff(t._iqr(q, ~t.left), 1)
        te = math.sqrt(teL * teR)
    return {'mL': mL, 'TL': TL, 'TR': TR, 'kl': kl, 'mass': mass, 'TeL': teL, 'TeR': teR,
            'dm': mL - t.mL_at(te)}


def diff_readouts(t, flow):
    """m_L and T_L as differentiable functions of the weights (on the fixed x grid), for the signal-to-noise
    projections."""
    q = torch.exp(flow.log_q(t.x))
    mL = (q * t.left).sum() * t.dx
    w = q * t.left
    m0 = w.sum()
    m1 = (w * t.x).sum() / m0
    TL = ((w * (t.x - m1) ** 2).sum() / m0) / t.var[0]
    return mL, TL

# ------------------------------------------------------------------ rows


Z_GRID = torch.linspace(-7.5, 7.5, 6001)
Z_W = torch.exp(-0.5 * Z_GRID ** 2) * float(Z_GRID[1] - Z_GRID[0]) / math.sqrt(2 * math.pi)
Z_W = Z_W / Z_W.sum()


def stored_exact(t, kick_lo, kick_hi, n_u=400):
    """The stored-row distribution as weighted points: each minimum, each sign, n_u log-uniform radii (midpoints),
    equal weight per minimum."""
    u = (torch.arange(n_u) + 0.5) / n_u
    r = 10 ** (math.log10(kick_lo) + u * (math.log10(kick_hi) - math.log10(kick_lo)))
    xs, ws = [], []
    for m, s in zip(t.mu, t.sig):
        for sg in (-1.0, 1.0):
            xs.append(m + sg * s * r)
            ws.append(torch.full((n_u,), 1.0 / (4 * n_u)))
    return torch.cat(xs), torch.cat(ws)


def stored_draw(t, n, kick_lo, kick_hi, gen):
    k = torch.randint(0, 2, (n,), generator=gen)
    sg = torch.randint(0, 2, (n,), generator=gen) * 2.0 - 1.0
    u = torch.rand(n, generator=gen)
    r = 10 ** (math.log10(kick_lo) + u * (math.log10(kick_hi) - math.log10(kick_lo)))
    mu = torch.tensor(t.mu)[k]
    sig = torch.tensor(t.sig)[k]
    return mu + sg * sig * r, torch.full((n,), 1.0 / n)

# ------------------------------------------------------------------ losses


def huber(r, beta):
    a = r.abs()
    return torch.where(a < beta, 0.5 * r * r, beta * a - 0.5 * beta * beta)


def mest_level(uf, wf, ub, wb, sf, sb, bf, bb):
    """The recipe's level (center 'mest'): the L at which the clipped pulls cancel,
    sf sum_f w clip(u - L, bf) + sb sum_b w clip(u - L, bb) = 0 (decreasing in L: bisection)."""
    lo = float(torch.min(torch.cat([uf, ub]))) - 1.0
    hi = float(torch.max(torch.cat([uf, ub]))) + 1.0
    f = lambda L: float(sf * (wf * (uf - L).clamp(-bf, bf)).sum() + sb * (wb * (ub - L).clamp(-bb, bb)).sum())
    for _ in range(80):
        m = 0.5 * (lo + hi)
        if f(m) > 0:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


def tb_loss(t, flow, xf, wf, xb, wb, cfg, level='mest'):
    """Pooled Huber TB against a detached level (level 'mest' = the recipe's M-estimate over both sides, 'exact' =
    log Z); fresh share n_f / (n_f + n_b) of the rows."""
    uf = t.log_r(xf) - flow.log_q(xf)
    ub = t.log_r(xb) - flow.log_q(xb)
    nf, nb = cfg['n_fresh'], cfg['n_stored']
    sf, sb = nf / (nf + nb), nb / (nf + nb)
    if level == 'exact':
        L = t.logZ
    else:
        L = mest_level(uf.detach(), wf, ub.detach(), wb, sf, sb, cfg['beta_f'], cfg['beta_b'])
    return sf * (wf * huber(uf - L, cfg['beta_f'])).sum() + sb * (wb * huber(ub - L, cfg['beta_b'])).sum()


def pw_loss(t, flow, zf, wf):
    """The pathwise (STL) surrogate: sum_i w_i f_i x_i(theta), f = d/dx (log q - log R) at the draw, held fixed."""
    with torch.no_grad():
        x0, _ = flow.forward_x(zf)
    xr = x0.clone().requires_grad_(True)
    with torch.enable_grad():
        gq = torch.autograd.grad(flow.log_q(xr).sum(), xr)[0]
    f = (gq - t.dlog_r(x0)).detach()
    ok = torch.isfinite(f)
    f = torch.where(ok, f, torch.zeros_like(f))
    xt, _ = flow.forward_x(zf)
    return (wf * f * xt).sum()


def sm_loss(t, flow, xf, wf, sigma, norm='huber'):
    """Score matching on rows xf. norm 'none': r^2 (r = sigma (d/dx log q - d/dx log R)); 'huber': 0.5 r^2 below
    |r| = 1, |r| - 0.5 above (the toy's force_norm 'huber' / 'metric' in 1-D): a row's pull is at most one basin
    width's worth of force, so q's rare draws beyond the walls (where d/dx log R is huge) cannot dominate."""
    xr = xf.detach().clone().requires_grad_(True)
    gq = torch.autograd.grad(flow.log_q(xr).sum(), xr, create_graph=True)[0]
    r = (gq - t.dlog_r(xf)) * sigma
    if norm == 'none':
        return (wf * r * r).sum()
    a = r.abs()
    return (wf * torch.where(a < 1.0, 0.5 * r * r, a - 0.5)).sum()


def mle_loss(flow, xb, wb):
    return -(wb * flow.log_q(xb)).sum()


def arm_grad(t, flow, arm, rows, cfg):
    """The arm's parameter gradient (list of tensors) at the current weights, on the given rows."""
    params = list(flow.parameters())
    zf, xf, wf, xb, wb = rows
    kind, wgt = arm

    def grad_of(loss):
        g = torch.autograd.grad(loss, params, allow_unused=True)
        return [torch.zeros_like(p) if gi is None else gi for p, gi in zip(params, g)]

    def norm(g):
        return math.sqrt(sum(float((gi * gi).sum()) for gi in g))

    if kind == 'mle':
        return grad_of(mle_loss(flow, xb, wb))
    if kind == 'pw':
        return grad_of(pw_loss(t, flow, zf, wf))
    if kind == 'sm':
        return grad_of(sm_loss(t, flow, xf, wf, cfg['sigma']))
    if kind == 'smraw':
        return grad_of(sm_loss(t, flow, xf, wf, cfg['sigma'], norm='none'))
    if kind == 'tbx':
        return grad_of(tb_loss(t, flow, xf, wf, xb, wb, cfg, level='exact'))
    g = grad_of(tb_loss(t, flow, xf, wf, xb, wb, cfg))
    if kind == 'tb':
        return g
    if kind == 'tb+pw':
        gp = grad_of(pw_loss(t, flow, zf, wf))
        gn, pn = norm(g), norm(gp)
        s = wgt * gn / pn if pn > 0 and gn > 0 else 0.0
        return [a + s * b for a, b in zip(g, gp)]
    if kind == 'tb+sm':
        gs = grad_of(sm_loss(t, flow, xf, wf, cfg['sigma']))
        return [a + wgt * b for a, b in zip(g, gs)]
    raise ValueError(kind)


def rows_exact(t, flow, st):
    with torch.no_grad():
        xf, _ = flow.forward_x(Z_GRID)
    return Z_GRID, xf, Z_W, st[0], st[1]


def rows_mc(t, flow, cfg, gen):
    xf, zf = flow.sample(cfg['n_fresh'], gen)
    xb, wb = stored_draw(t, cfg['n_stored'], cfg['kick_lo'], cfg['kick_hi'], gen)
    return zf, xf, torch.full((cfg['n_fresh'],), 1.0 / cfg['n_fresh']), xb, wb

# ------------------------------------------------------------------ starts


def fit_density(t, dens, K, B, steps=4000, lr=2e-2):
    """Exact MLE of a known grid density: minimise -int dens log q (cross-entropy), Adam."""
    flow = Flow(K, B)
    with torch.no_grad():   # centre and scale the start to the density's moments
        m = float((dens * t.x).sum() * t.dx)
        v = float((dens * (t.x - m) ** 2).sum() * t.dx)
        flow.b.fill_(m)
        flow.log_a.fill_(0.5 * math.log(v))
    opt = torch.optim.Adam(flow.parameters(), lr=lr)
    w = dens * t.dx
    keep = w > 1e-14
    xs, ws = t.x[keep], w[keep] / w[keep].sum()
    for s in range(steps):
        opt.zero_grad()
        loss = -(ws * flow.log_q(xs)).sum()
        loss.backward()
        for g_ in opt.param_groups:
            g_['lr'] = lr * (0.5 * (1 + math.cos(math.pi * s / steps)) * 0.99 + 0.01)
        opt.step()
    return flow


def start_flow(t, name, cfg, st):
    K, B = cfg['K'], cfg['B']
    if name == 'hot':
        return fit_density(t, t.density_at(T_start=2.0), K, B)
    if name == 'cold':
        return fit_density(t, t.density_at(T_start=0.5), K, B)
    if name == 'mass':
        return fit_density(t, t.density_at(T_start=1.0, mL=0.5 if abs(t.mL - 0.5) > 0.05 else 0.8), K, B)
    if name == 'p':
        return fit_density(t, t.density_at(T_start=1.0), K, B)
    if name == 'toy':   # the toy's MLE phase: Gaussian kicks of 2.5 basin widths around each minimum, equal rows per
        # minimum (recipe mle_rows 'centres', noise 0.05 = 2.5 sigma): hot AND at the wrong mass
        d = sum(0.5 * torch.exp(-0.5 * ((t.x - m) / (2.5 * s)) ** 2) / (2.5 * s * math.sqrt(2 * math.pi))
                for m, s in zip(t.mu, t.sig))
        return fit_density(t, d, K, B)
    if name == 'mle':   # MLE on TB's stored-row law (NOT the toy's MLE phase, which is the 'toy' start): cold, 50/50
        flow = Flow(K, B)
        with torch.no_grad():
            flow.log_a.fill_(0.0)
        opt = torch.optim.Adam(flow.parameters(), lr=2e-2)
        for s in range(4000):
            opt.zero_grad()
            mle_loss(flow, st[0], st[1]).backward()
            for g_ in opt.param_groups:
                g_['lr'] = 2e-2 * (0.5 * (1 + math.cos(math.pi * s / 4000)) * 0.99 + 0.01)
            opt.step()
        return flow
    raise ValueError(name)

# ------------------------------------------------------------------ runs

ARMS = [('tb', 0), ('tbx', 0), ('pw', 0), ('sm', 0), ('smraw', 0), ('mle', 0), ('tb+pw', 0.1), ('tb+pw', 0.3), ('tb+pw', 1.0),
        ('tb+pw', 3.0), ('tb+sm', 0.01), ('tb+sm', 0.1), ('tb+sm', 1.0)]   # pw_frac 3: theory says unstable above 1
STARTS = ['hot', 'mass', 'cold', 'toy']


def arm_name(a):
    return a[0] if a[0] in ('tb', 'tbx', 'pw', 'sm', 'smraw', 'mle') else f'{a[0]} {a[1]:g}'


def default_cfg(args, t):
    return dict(K=args.K, B=args.B, beta_f=2.0, beta_b=10.0, n_fresh=256, n_stored=64, kick_lo=0.05, kick_hi=2.15,
                sigma=0.5 * (t.sig[0] + t.sig[1]), lr=args.lr, steps=args.steps, every=args.every)


def train(t, flow, arm, cfg, st, mode, gen=None):
    opt = torch.optim.Adam(flow.parameters(), lr=cfg['lr'], betas=(0.9, 0.99))
    traj = [dict(step=0, **readouts(t, flow))]
    params = list(flow.parameters())
    n_skip = 0
    for s in range(1, cfg['steps'] + 1):
        rows = rows_exact(t, flow, st) if mode == 'exact' else rows_mc(t, flow, cfg, gen)
        g = arm_grad(t, flow, arm, rows, cfg)
        bad = not all(torch.isfinite(gi).all() for gi in g)
        if not bad:
            for p, gi in zip(params, g):
                p.grad = gi.clone()
            opt.step()
        else:
            n_skip += 1
        if s % cfg['every'] == 0 or s == cfg['steps']:
            r = readouts(t, flow)
            r['step'] = s
            r['skipped'] = n_skip
            traj.append(r)
            if not math.isfinite(r['kl']):
                break
    return traj


def snapshot(flow):
    return {k: v.detach().clone() for k, v in flow.state_dict().items()}


def restore(flow, snap):
    flow.load_state_dict(snap)
    return flow


def cmd_floor(args):
    t = Target(args.h, args.c)
    cfg = default_cfg(args, t)
    f = start_flow(t, 'p', cfg, None)
    r = readouts(t, f)
    print(f"target h={args.h} c={args.c}: log Z {t.logZ:.4f}, barrier at {t.xb:.3f}, minima {t.mu[0]:.3f} / {t.mu[1]:.3f}, "
          f"basin widths {t.sig[0]:.3f} / {t.sig[1]:.3f}, p's left mass {t.mL:.4f}")
    print(f"best fit of p by the flow (K={args.K}, B={args.B}): KL(p||q) {r['kl']:.2e} nats, m_L {r['mL']:.4f}, "
          f"T_L {r['TL']:.4f}, T_R {r['TR']:.4f}, total mass {r['mass']:.5f}")


def run_battery(args, mode):
    t = Target(args.h, args.c)
    cfg = default_cfg(args, t)
    st = stored_exact(t, cfg['kick_lo'], cfg['kick_hi'])
    os.makedirs(OUT, exist_ok=True)
    out = {'target': dict(h=args.h, c=args.c, logZ=t.logZ, xb=t.xb, mu=t.mu, sig=t.sig, mL=t.mL), 'cfg': cfg,
           'mode': mode, 'runs': []}
    starts = args.starts.split(',') if args.starts else STARTS
    arms = ARMS if not args.arms else [a for a in ARMS if arm_name(a) in args.arms.split(';')]
    seeds = range(args.seeds) if mode == 'mc' else [0]
    t0 = time.time()
    for sname in starts:
        f0 = start_flow(t, sname, cfg, st)
        snap = snapshot(f0)
        r0 = readouts(t, f0)
        print(f"start {sname}: m_L {r0['mL']:.3f} (p {t.mL:.3f}), T_L {r0['TL']:.2f}, T_R {r0['TR']:.2f}, "
              f"KL {r0['kl']:.3f}  [{time.time() - t0:.0f} s]", flush=True)
        for arm in arms:
            for sd in seeds:
                flow = restore(Flow(cfg['K'], cfg['B']), snap)
                gen = torch.Generator().manual_seed(1000 + sd) if mode == 'mc' else None
                traj = train(t, flow, arm, cfg, st, mode, gen)
                out['runs'].append({'start': sname, 'arm': arm_name(arm), 'seed': sd, 'traj': traj})
                e = traj[-1]
                print(f"  {arm_name(arm):10} s{sd}: m_L {e['mL']:.3f} (err at q's T {e['dm']:+.3f})  T_eff {e['TeL']:.2f}/{e['TeR']:.2f}  T_L {e['TL']:.2f}  T_R {e['TR']:.2f}  "
                      f"KL {e['kl']:.4f}  [{time.time() - t0:.0f} s]", flush=True)
    fn = os.path.join(OUT, f"{mode}_h{args.h:g}{args.tag}.json")
    json.dump(out, open(fn, 'w'))
    print('wrote', fn)


def cmd_snr(args):
    """At each start, the minibatch gradient of each loss projected on the unit directions that change m_L and T_L
    (exact gradients of the readouts): mean and std over n_batches, plus the expected gradient's projection."""
    os.makedirs(OUT, exist_ok=True)
    res = []
    for h in [float(v) for v in args.hs.split(',')]:
        t = Target(h, args.c)
        cfg = default_cfg(args, t)
        st = stored_exact(t, cfg['kick_lo'], cfg['kick_hi'])
        for sname in (args.starts.split(',') if args.starts else ['hot', 'mass']):
            flow = start_flow(t, sname, cfg, st)
            params = list(flow.parameters())
            mL, TL = diff_readouts(t, flow)
            gm = torch.autograd.grad(mL, params, retain_graph=True)
            gT = torch.autograd.grad(TL, params)
            flat = lambda g: torch.cat([gi.reshape(-1) for gi in g])
            um, uT = flat(gm), flat(gT)
            r0 = readouts(t, flow)
            for arm in [('tb', 0), ('tbx', 0), ('pw', 0), ('sm', 0), ('smraw', 0), ('mle', 0)]:
                ge = flat(arm_grad(t, flow, arm, rows_exact(t, flow, st), cfg))
                gen = torch.Generator().manual_seed(7)
                pm, pT, nrm = [], [], []
                for _ in range(args.n_batches):
                    g = flat(arm_grad(t, flow, arm, rows_mc(t, flow, cfg, gen), cfg))
                    if not torch.isfinite(g).all():
                        continue
                    # a descent step moves the readout by -eta g . grad readout; report -g . grad (so + = the readout
                    # rises), in units of the readout per unit gradient norm
                    pm.append(float(-(g @ um)))
                    pT.append(float(-(g @ uT)))
                    nrm.append(float(g.norm()))
                pm, pT, nrm = torch.tensor(pm), torch.tensor(pT), torch.tensor(nrm)
                row = dict(h=h, start=sname, arm=arm[0], mL=r0['mL'], mL_p=t.mL, TL=r0['TL'],
                           exp_dm=float(-(ge @ um)), exp_dT=float(-(ge @ uT)), exp_norm=float(ge.norm()),
                           mc_dm_mean=float(pm.mean()), mc_dm_std=float(pm.std()), mc_dT_mean=float(pT.mean()),
                           mc_dT_std=float(pT.std()), mc_norm=float(nrm.mean()), n=len(pm))
                res.append(row)
                print(json.dumps(row), flush=True)
    fn = os.path.join(OUT, f"snr{args.tag}.json")
    json.dump(res, open(fn, 'w'))
    print('wrote', fn)


def cmd_snrd(args):
    """Dimension test: target = product of d identical double wells, q = product of identical 1-D flows with
    coordinate 1 owning its own parameters. TB's residual for a row is the SUM over coordinates, u = sum_k (log R_k -
    log q_k), against the d-dim M-estimate level with the recipe's knees (as in the toy, the knee clips the sum); its
    gradient on coordinate 1's parameters keeps only coordinate 1's log q in the graph. Pathwise and score matching
    act per coordinate, so their coordinate-1 gradient is the 1-D one. Stored rows: a random minimum per coordinate,
    kicked jointly at radius sigma x 10^U(log10 kick_lo, log10 kick_hi) along a uniform direction in R^d (the toy's
    'loguni' law). Reports per-batch signal-to-noise of each loss on coordinate 1's mass and width directions."""
    os.makedirs(OUT, exist_ok=True)
    res = []
    t = Target(args.h, args.c)
    cfg = default_cfg(args, t)
    st = stored_exact(t, cfg['kick_lo'], cfg['kick_hi'])
    mu, sg = torch.tensor(t.mu), torch.tensor(t.sig)
    for sname in (args.starts.split(',') if args.starts else ['hot', 'mass', 'toy']):
        flow = start_flow(t, sname, cfg, st)
        params = list(flow.parameters())
        mL, TL = diff_readouts(t, flow)
        flat = lambda g: torch.cat([(torch.zeros_like(p) if gi is None else gi).reshape(-1) for p, gi in zip(params, g)])
        um = flat(torch.autograd.grad(mL, params, retain_graph=True))
        uT = flat(torch.autograd.grad(TL, params))
        nf, nb = cfg['n_fresh'], cfg['n_stored']
        sf, sb = nf / (nf + nb), nb / (nf + nb)
        for d in [int(v) for v in args.dims.split(',')]:
            gen = torch.Generator().manual_seed(11)
            acc = {k: ([], []) for k in ('tb', 'tb_fresh', 'tb_stored', 'pw', 'sm')}
            sat, sat_b = [], []
            for _ in range(args.n_batches):
                zf = torch.randn(nf, d, generator=gen)
                with torch.no_grad():
                    xf, _ = flow.forward_x(zf.reshape(-1))
                    xf = xf.reshape(nf, d)
                    lqf = flow.log_q(xf.reshape(-1)).reshape(nf, d)
                k = torch.randint(0, 2, (nb, d), generator=gen)
                dirn = torch.randn(nb, d, generator=gen)
                dirn = dirn / dirn.norm(dim=1, keepdim=True)
                r = 10 ** (math.log10(cfg['kick_lo']) + torch.rand(nb, 1, generator=gen) *
                           (math.log10(cfg['kick_hi']) - math.log10(cfg['kick_lo'])))
                xb = mu[k] + sg[k] * r * dirn
                with torch.no_grad():
                    lqb = flow.log_q(xb.reshape(-1)).reshape(nb, d)
                Uf0 = (t.log_r(xf) - lqf).sum(1)          # detached totals
                Ub0 = (t.log_r(xb) - lqb).sum(1)
                wf_, wb_ = torch.full((nf,), 1.0 / nf), torch.full((nb,), 1.0 / nb)
                L = mest_level(Uf0, wf_, Ub0, wb_, sf, sb, cfg['beta_f'], cfg['beta_b'])
                sat.append(float(((Uf0 - L).abs() > cfg['beta_f']).float().mean()))
                # coordinate 1 in the graph, the rest held fixed
                Uf = Uf0 + (lqf[:, 0] - flow.log_q(xf[:, 0]))   # the total with coordinate 1's log q live
                Ub = Ub0 + (lqb[:, 0] - flow.log_q(xb[:, 0]))
                lf = sf * huber(Uf - L, cfg['beta_f']).mean()
                lb = sb * huber(Ub - L, cfg['beta_b']).mean()
                gtf = flat(torch.autograd.grad(lf, params, allow_unused=True))
                gtb = flat(torch.autograd.grad(lb, params, allow_unused=True))
                sat_b.append(float(((Ub0 - L).abs() > cfg['beta_b']).float().mean()))
                # TB split into its fresh-row and stored-row parts (they sum to 'tb')
                grads = {'tb': gtf + gtb, 'tb_fresh': gtf, 'tb_stored': gtb}
                rows1 = (zf[:, 0], xf[:, 0], wf_, xb[:, 0], wb_)
                grads['pw'] = flat(arm_grad(t, flow, ('pw', 0), rows1, cfg))
                grads['sm'] = flat(arm_grad(t, flow, ('sm', 0), rows1, cfg))
                for key, g in grads.items():
                    if torch.isfinite(g).all():
                        acc[key][0].append(float(-(g @ um)))
                        acc[key][1].append(float(-(g @ uT)))
            for key, (pm, pT) in acc.items():
                pm, pT = torch.tensor(pm), torch.tensor(pT)
                row = dict(h=args.h, start=sname, d=d, arm=key, dm_mean=float(pm.mean()), dm_std=float(pm.std()),
                           dT_mean=float(pT.mean()), dT_std=float(pT.std()), snr_m=float(pm.mean().abs() / pm.std()),
                           snr_T=float(pT.mean().abs() / pT.std()), knee_frac=statistics_mean(sat),
                           knee_frac_stored=statistics_mean(sat_b), n=len(pm))
                res.append(row)
                print(f"{sname:4} d={d:3} {key}: mass SNR {row['snr_m']:6.2f}  width SNR {row['snr_T']:6.2f}  "
                      f"mean dT {row['dT_mean']:+.3g}  (past knee: fresh {row['knee_frac']:.2f}, stored "
                      f"{row['knee_frac_stored']:.2f})", flush=True)
    fn = os.path.join(OUT, f"snrd_h{args.h:g}{args.tag}.json")
    json.dump(res, open(fn, 'w'))
    print('wrote', fn)


def statistics_mean(v):
    return sum(v) / max(len(v), 1)

# ------------------------------------------------------------------ d dimensions: training (mcd)
# Target: a product of d identical wells, log R(x) = sum_k -E(x_k). Model: a factorized flow, coordinate k its own 1-D
# RQ spline + affine (parameters shaped [d, ...]), so q's marginal on each coordinate is a 1-D flow and every readout
# is exact per coordinate on t's x grid. Rows as in cmd_snrd: 256 fresh draws of q, 64 stored rows (a random minimum
# per coordinate, kicked jointly at radius sigma_k x 10^U(log10 kick_lo, log10 kick_hi) along a uniform direction).


def _knots_d(W, H, D, B):
    """_knots per coordinate: W, H [d, K], D [d, K - 1] -> knot x, knot y, knot slopes, each [d, K + 1]."""
    d, K = W.shape
    w = MIN_W + (1 - MIN_W * K) * F.softmax(W, 1)
    h = MIN_H + (1 - MIN_H * K) * F.softmax(H, 1)
    cw = F.pad(torch.cumsum(w, 1), (1, 0)) * 2 * B - B
    ch = F.pad(torch.cumsum(h, 1), (1, 0)) * 2 * B - B
    edge = lambda v: torch.cat([v.new_full((d, 1), -B), v[:, 1:-1], v.new_full((d, 1), B)], 1)
    sl = torch.cat([D.new_ones(d, 1), MIN_D + F.softplus(D), D.new_ones(d, 1)], 1)
    return edge(cw), edge(ch), sl


def rqs_d(v, W, H, D, B, inverse=False):
    """rqs per coordinate: v [n, d], column k through spline (W[k], H[k], D[k]). Returns (output, log |d out / d in|),
    each [n, d]."""
    cw, ch, sl = _knots_d(W, H, D, B)
    K = W.shape[1]
    vt = v.t()
    inside = (vt > -B) & (vt < B)
    vi = vt.clamp(-B + 1e-12, B - 1e-12)
    knots = ch if inverse else cw
    k = (torch.searchsorted(knots.detach().contiguous(), vi.detach().contiguous()) - 1).clamp(0, K - 1)
    g = lambda a, j: torch.gather(a, 1, j)
    xk, xk1, yk, yk1 = g(cw, k), g(cw, k + 1), g(ch, k), g(ch, k + 1)
    dk, dk1 = g(sl, k), g(sl, k + 1)
    wk, hk = xk1 - xk, yk1 - yk
    s = hk / wk
    if not inverse:
        th = (vi - xk) / wk
        t1 = th * (1 - th)
        num = hk * (s * th * th + dk * t1)
        den = s + (dk1 + dk - 2 * s) * t1
        out = yk + num / den
        dn = s * s * (dk1 * th * th + 2 * s * t1 + dk * (1 - th) ** 2)
        lad = torch.log(dn) - 2 * torch.log(den)
    else:
        dy = vi - yk
        A = hk * (s - dk) + dy * (dk1 + dk - 2 * s)
        Bq = hk * dk - dy * (dk1 + dk - 2 * s)
        C = -s * dy
        disc = (Bq * Bq - 4 * A * C).clamp_min(0)
        th = (2 * C) / (-Bq - torch.sqrt(disc))
        out = th * wk + xk
        t1 = th * (1 - th)
        den = s + (dk1 + dk - 2 * s) * t1
        dn = s * s * (dk1 * th * th + 2 * s * t1 + dk * (1 - th) ** 2)
        lad = -(torch.log(dn) - 2 * torch.log(den))
    out = torch.where(inside, out, vt)
    lad = torch.where(inside, lad, torch.zeros_like(lad))
    return out.t(), lad.t()


class FlowD(torch.nn.Module):
    """d independent copies of Flow's family: x_k = a_k g_k(z_k) + b_k, z ~ N(0, I_d)."""

    def __init__(self, d, K=32, B=6.0):
        super().__init__()
        self.d, self.K, self.B = d, K, B
        self.W = torch.nn.Parameter(torch.zeros(d, K))
        self.H = torch.nn.Parameter(torch.zeros(d, K))
        self.D = torch.nn.Parameter(torch.full((d, K - 1), math.log(math.e - 1)))
        self.log_a = torch.nn.Parameter(torch.zeros(d))
        self.b = torch.nn.Parameter(torch.zeros(d))

    @classmethod
    def from_flows(cls, flows):
        """Coordinate k copies flows[k]'s parameters."""
        f0 = flows[0]
        fd = cls(len(flows), f0.K, f0.B)
        with torch.no_grad():
            for name in ('W', 'H', 'D', 'log_a', 'b'):
                getattr(fd, name).copy_(torch.stack([getattr(f, name).detach() for f in flows]))
        return fd

    def forward_x(self, z):
        g, lad = rqs_d(z, self.W, self.H, self.D, self.B)
        return torch.exp(self.log_a) * g + self.b, lad + self.log_a

    def z_of(self, x):
        y = (x - self.b) / torch.exp(self.log_a)
        z, lad = rqs_d(y, self.W, self.H, self.D, self.B, inverse=True)
        return z, lad - self.log_a

    def log_q(self, x):
        """Per-coordinate log q_k(x_k), [n, d]; the joint log q is the row sum."""
        z, lad = self.z_of(x)
        return -0.5 * z * z - 0.5 * math.log(2 * math.pi) + lad


def rows_d(t, flow, cfg, gen, d):
    """One step's rows, drawn in cmd_snrd's order: fresh base points zf [nf, d] and their draws xf (detached), stored
    rows xb [nb, d]."""
    nf, nb = cfg['n_fresh'], cfg['n_stored']
    mu, sg = torch.tensor(t.mu), torch.tensor(t.sig)
    zf = torch.randn(nf, d, generator=gen)
    with torch.no_grad():
        xf, _ = flow.forward_x(zf)
    k = torch.randint(0, 2, (nb, d), generator=gen)
    dirn = torch.randn(nb, d, generator=gen)
    dirn = dirn / dirn.norm(dim=1, keepdim=True)
    r = 10 ** (math.log10(cfg['kick_lo']) + torch.rand(nb, 1, generator=gen) *
               (math.log10(cfg['kick_hi']) - math.log10(cfg['kick_lo'])))
    return zf, xf, mu[k] + sg[k] * r * dirn


def tb_loss_d(t, flow, xf, xb, cfg):
    """Pooled Huber TB on the summed residual U = sum_k (log R_k - log q_k) against the d-dim M-estimate level; fresh
    rows held fixed (no reparameterisation), row shares n_f / (n_f + n_b) and n_b / (n_f + n_b)."""
    nf, nb = cfg['n_fresh'], cfg['n_stored']
    sf, sb = nf / (nf + nb), nb / (nf + nb)
    Uf = (t.log_r(xf) - flow.log_q(xf)).sum(1)
    Ub = (t.log_r(xb) - flow.log_q(xb)).sum(1)
    L = mest_level(Uf.detach(), torch.full((nf,), 1.0 / nf), Ub.detach(), torch.full((nb,), 1.0 / nb), sf, sb,
                   cfg['beta_f'], cfg['beta_b'])
    return sf * huber(Uf - L, cfg['beta_f']).mean() + sb * huber(Ub - L, cfg['beta_b']).mean()


def pw_loss_d(t, flow, zf):
    """Pathwise reverse KL (STL): mean over rows of sum_k f_ik x_ik(theta), f = d/dx_k (log q_k - log R_k) at the
    draw, held fixed."""
    with torch.no_grad():
        x0, _ = flow.forward_x(zf)
    xr = x0.clone().requires_grad_(True)
    with torch.enable_grad():
        gq = torch.autograd.grad(flow.log_q(xr).sum(), xr)[0]
    f = (gq - t.dlog_r(x0)).detach()
    f = torch.where(torch.isfinite(f), f, torch.zeros_like(f))
    xt, _ = flow.forward_x(zf)
    return (f * xt).sum(1).mean()


def arm_grad_d(t, flow, arm, rows, cfg):
    """arm_grad for the d-dim flow: 'tb', 'pw', or 'tb+pw' (g_tb + pw_frac |g_tb| / |g_pw| g_pw, global norms)."""
    params = list(flow.parameters())
    zf, xf, xb = rows
    kind, wgt = arm

    def grad_of(loss):
        g = torch.autograd.grad(loss, params, allow_unused=True)
        return [torch.zeros_like(p) if gi is None else gi for p, gi in zip(params, g)]

    def norm(g):
        return math.sqrt(sum(float((gi * gi).sum()) for gi in g))

    if kind == 'pw':
        return grad_of(pw_loss_d(t, flow, zf))
    g = grad_of(tb_loss_d(t, flow, xf, xb, cfg))
    if kind == 'tb':
        return g
    if kind == 'tb+pw':
        gp = grad_of(pw_loss_d(t, flow, zf))
        gn, pn = norm(g), norm(gp)
        s = wgt * gn / pn if pn > 0 and gn > 0 else 0.0
        return [a + s * b for a, b in zip(g, gp)]
    raise ValueError(kind)


def readouts_d(t, flow):
    """Per-coordinate exact readouts (each coordinate's marginal is a 1-D flow on t's x grid), summarised as the mean
    and the WORST coordinate of |T_eff,L - 1|, |T_eff,R - 1|, |dm|, |m_L - p's m_L|; joint KL(p||q) = sum_k KL_k."""
    with torch.no_grad():
        lq = flow.log_q(t.x[:, None].expand(-1, flow.d).contiguous())
    per = [readouts_lq(t, lq[:, k]) for k in range(flow.d)]
    out = {'kl': sum(r['kl'] for r in per), 'kl_max': max(r['kl'] for r in per),
           'mL_mean': statistics_mean([r['mL'] for r in per])}
    for key, f in (('aTL', lambda r: abs(r['TeL'] - 1)), ('aTR', lambda r: abs(r['TeR'] - 1)),
                   ('adm', lambda r: abs(r['dm'])), ('amL', lambda r: abs(r['mL'] - t.mL))):
        v = [f(r) for r in per]
        out[key + '_mean'] = statistics_mean(v)
        out[key + '_max'] = max(v)
    return out, per


def train_d(t, flow, arm, cfg, gen, lr, steps, every):
    """Adam (0.9, 0.99) at constant LR; non-finite steps skipped and counted (as train())."""
    opt = torch.optim.Adam(flow.parameters(), lr=lr, betas=(0.9, 0.99))
    r0, per = readouts_d(t, flow)
    traj = [dict(step=0, skipped=0, **r0)]
    params = list(flow.parameters())
    n_skip = 0
    for s in range(1, steps + 1):
        g = arm_grad_d(t, flow, arm, rows_d(t, flow, cfg, gen, flow.d), cfg)
        if all(torch.isfinite(gi).all() for gi in g):
            for p, gi in zip(params, g):
                p.grad = gi.clone()
            opt.step()
        else:
            n_skip += 1
        if s % every == 0 or s == steps:
            r, per = readouts_d(t, flow)
            traj.append(dict(step=s, skipped=n_skip, **r))
            if not math.isfinite(r['kl']):
                break
    end = {k: [r[k] for r in per] for k in ('mL', 'dm', 'TeL', 'TeR', 'kl')}
    return traj, end


ARMS_D = {'tb': ('tb', 0), 'pw': ('pw', 0)}


def parse_arm_d(name):
    if name in ARMS_D:
        return ARMS_D[name]
    kind, w = name.split()
    assert kind == 'tb+pw', name
    return ('tb+pw', float(w))


def cmd_mcd(args):
    """Minibatch training in a product of d wells: every (start, d, LR, arm, seed), trajectories of readouts_d."""
    t = Target(args.h, args.c)
    cfg = default_cfg(args, t)
    cfg.update(lr=None, steps=None)
    st = stored_exact(t, cfg['kick_lo'], cfg['kick_hi'])
    dims = [int(v) for v in (args.dims or '1,4,16').split(',')]
    lrs = [float(v) for v in args.lrs.split(',')]
    steps_by = {float(a): int(b) for a, b in (kv.split(':') for kv in args.steps_by_lr.split(','))}
    starts = (args.starts or 'toy,hot').split(',')
    arms = [parse_arm_d(a) for a in (args.arms or 'tb;pw;tb+pw 0.3;tb+pw 1').split(';')]
    for lr in lrs:
        assert any(abs(lr - k) <= 1e-9 * k for k in steps_by), f'no step count for LR {lr:g} in --steps_by_lr'
    n_steps = lambda lr: next(v for k, v in steps_by.items() if abs(lr - k) <= 1e-9 * k)
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, f"mcd_h{args.h:g}{args.tag}.json")
    out = {'target': dict(h=args.h, c=args.c, logZ=t.logZ, xb=t.xb, mu=t.mu, sig=t.sig, mL=t.mL), 'cfg': cfg,
           'mode': 'mcd', 'every': args.every, 'runs': []}
    t0 = time.time()
    for sname in starts:
        f0 = start_flow(t, sname, cfg, st)
        r0 = readouts(t, f0)
        print(f"start {sname}: m_L {r0['mL']:.3f} (p {t.mL:.3f}), T_eff {r0['TeL']:.2f} / {r0['TeR']:.2f}, "
              f"KL per coordinate {r0['kl']:.3f}  [{time.time() - t0:.0f} s]", flush=True)
        for d in dims:
            for lr in lrs:
                for arm in arms:
                    for sd in range(args.seeds):
                        flow = FlowD.from_flows([f0] * d)
                        gen = torch.Generator().manual_seed(1000 + sd)
                        traj, end = train_d(t, flow, arm, cfg, gen, lr, n_steps(lr), args.every)
                        out['runs'].append({'start': sname, 'd': d, 'lr': lr, 'steps': n_steps(lr),
                                            'arm': arm_name(arm), 'seed': sd, 'traj': traj, 'end_per_coord': end})
                        e = traj[-1]
                        print(f"  d={d:3} lr {lr:g} {arm_name(arm):10} s{sd}: worst |T_eff-1| "
                              f"{max(e['aTL_max'], e['aTR_max']):.3f}, worst |m_L-p| {e['amL_max']:.3f}, joint KL "
                              f"{e['kl']:.4f}, skipped {e['skipped']}  [{time.time() - t0:.0f} s]", flush=True)
                        with open(fn + '.tmp', 'w') as fh:   # after every run, atomically: a partial battery is readable
                            json.dump(out, fh)
                        os.replace(fn + '.tmp', fn)
    print('wrote', fn)


def cmd_checkd(args):
    """Checks of mcd: (a) FlowD at d = 1 equals Flow; per-coordinate independence at d = 3; (c) the d-dim TB gradient
    on coordinate 1 equals cmd_snrd's construction on the same rows, and the pathwise minibatch mean matches the exact
    reverse-KL gradient (quadrature per coordinate) at d = 4; (d) seconds per step and per readout at d = 16."""
    t = Target(args.h, args.c)
    cfg = default_cfg(args, t)
    st = stored_exact(t, cfg['kick_lo'], cfg['kick_hi'])
    t0 = time.time()
    f1 = start_flow(t, args.starts or 'hot', cfg, st)
    print(f"start {args.starts or 'hot'} fitted in {time.time() - t0:.1f} s", flush=True)
    # (a) d = 1 equality, on the x grid, beyond it, and through forward_x on the z grid
    fd = FlowD.from_flows([f1])
    xs = torch.cat([t.x, torch.linspace(-60, 60, 2001)])
    with torch.no_grad():
        e_lq = float((fd.log_q(xs[:, None])[:, 0] - f1.log_q(xs)).abs().max())
        x1, l1 = f1.forward_x(Z_GRID)
        xd, ld = fd.forward_x(Z_GRID[:, None])
        e_fx = float((xd[:, 0] - x1).abs().max())
        e_fl = float((ld[:, 0] - l1).abs().max())
    print(f"(a) d=1 vs Flow: max |log q diff| {e_lq:.2e}, max |forward x diff| {e_fx:.2e}, max |log det diff| "
          f"{e_fl:.2e}  -> {'PASS' if max(e_lq, e_fx, e_fl) < 1e-10 else 'FAIL'}")
    # independence: three different flows (perturbed copies) in one FlowD, each column against its own Flow
    gen = torch.Generator().manual_seed(3)
    fl = []
    for _ in range(3):
        f = restore(Flow(cfg['K'], cfg['B']), snapshot(f1))
        with torch.no_grad():
            for p in f.parameters():
                p.add_(0.3 * torch.randn(p.shape, generator=gen))
        fl.append(f)
    fd3 = FlowD.from_flows(fl)
    with torch.no_grad():
        lq3 = fd3.log_q(xs[:, None].expand(-1, 3).contiguous())
        e3 = max(float((lq3[:, k] - fl[k].log_q(xs)).abs().max()) for k in range(3))
        x3, _ = fd3.forward_x(Z_GRID[:, None].expand(-1, 3).contiguous())
        e3f = max(float((x3[:, k] - fl[k].forward_x(Z_GRID)[0]).abs().max()) for k in range(3))
    print(f"(a) d=3, three different flows: max |log q diff| {e3:.2e}, max |forward x diff| {e3f:.2e}  -> "
          f"{'PASS' if max(e3, e3f) < 1e-10 else 'FAIL'}")
    # (c1) TB gradient on coordinate 1 vs cmd_snrd's construction, same rows (generator seed 11, snrd's draw order)
    d = 4
    nf, nb = cfg['n_fresh'], cfg['n_stored']
    sf, sb = nf / (nf + nb), nb / (nf + nb)
    params = list(f1.parameters())
    flat = lambda g: torch.cat([(torch.zeros_like(p) if gi is None else gi).reshape(-1) for p, gi in zip(params, g)])
    mu, sg = torch.tensor(t.mu), torch.tensor(t.sig)
    fd4 = FlowD.from_flows([f1] * d)
    worst = 0.0
    for rep in range(3):
        gen = torch.Generator().manual_seed(11 + rep)
        zf = torch.randn(nf, d, generator=gen)          # --- cmd_snrd's lines
        with torch.no_grad():
            xf, _ = f1.forward_x(zf.reshape(-1))
            xf = xf.reshape(nf, d)
            lqf = f1.log_q(xf.reshape(-1)).reshape(nf, d)
        k = torch.randint(0, 2, (nb, d), generator=gen)
        dirn = torch.randn(nb, d, generator=gen)
        dirn = dirn / dirn.norm(dim=1, keepdim=True)
        r = 10 ** (math.log10(cfg['kick_lo']) + torch.rand(nb, 1, generator=gen) *
                   (math.log10(cfg['kick_hi']) - math.log10(cfg['kick_lo'])))
        xb = mu[k] + sg[k] * r * dirn
        with torch.no_grad():
            lqb = f1.log_q(xb.reshape(-1)).reshape(nb, d)
        Uf0 = (t.log_r(xf) - lqf).sum(1)
        Ub0 = (t.log_r(xb) - lqb).sum(1)
        wf_, wb_ = torch.full((nf,), 1.0 / nf), torch.full((nb,), 1.0 / nb)
        L = mest_level(Uf0, wf_, Ub0, wb_, sf, sb, cfg['beta_f'], cfg['beta_b'])
        Uf = Uf0 + (lqf[:, 0] - f1.log_q(xf[:, 0]))
        Ub = Ub0 + (lqb[:, 0] - f1.log_q(xb[:, 0]))
        lf = sf * huber(Uf - L, cfg['beta_f']).mean()
        lb = sb * huber(Ub - L, cfg['beta_b']).mean()
        g_snrd = flat(torch.autograd.grad(lf + lb, params, allow_unused=True))   # --- end
        gen = torch.Generator().manual_seed(11 + rep)
        rows = rows_d(t, fd4, cfg, gen, d)
        e_rows = max(float((rows[1] - xf).abs().max()), float((rows[2] - xb).abs().max()))
        g = arm_grad_d(t, fd4, ('tb', 0), rows, cfg)
        g1 = torch.cat([gi[0].reshape(-1) for gi in g])
        rel = float((g1 - g_snrd).norm() / g_snrd.norm())
        worst = max(worst, rel)
        print(f"(c) TB grad on coordinate 1, batch {rep}: rows max diff {e_rows:.1e}, |g - g_snrd| / |g_snrd| "
              f"{rel:.2e}, |g_snrd| {float(g_snrd.norm()):.3g}")
    print(f"(c) TB gradient vs cmd_snrd -> {'PASS' if worst < 1e-8 else 'FAIL'}")
    # (c2) pathwise: mean of n minibatch gradients vs the exact reverse-KL gradient by quadrature on the z grid
    for pert in (False, True):
        fdx = FlowD.from_flows([fl[0], fl[1], fl[2], f1] if pert else [f1] * d)
        params_d = list(fdx.parameters())
        zg = Z_GRID[:, None].expand(-1, d).contiguous()
        x, lad = fdx.forward_x(zg)
        lqg = -0.5 * zg * zg - 0.5 * math.log(2 * math.pi) - lad
        rkl = (Z_W[:, None] * (lqg - t.log_r(x))).sum()
        ge = list(torch.autograd.grad(rkl, params_d))
        gen = torch.Generator().manual_seed(5)
        acc = [torch.zeros_like(gi) for gi in ge]
        nbat = args.n_batches
        for _ in range(nbat):
            gm = arm_grad_d(t, fdx, ('pw', 0), rows_d(t, fdx, cfg, gen, d), cfg)
            acc = [a + gi / nbat for a, gi in zip(acc, gm)]
        cosf = lambda a, b: float(a @ b / (a.norm() * b.norm()))
        whole = lambda g: torch.cat([gi.reshape(-1) for gi in g])
        coord = lambda g, k: torch.cat([gi[k].reshape(-1) for gi in g])
        cos = cosf(whole(acc), whole(ge))
        cos_k = min(cosf(coord(acc, k), coord(ge, k)) for k in range(d))
        print(f"(c) pathwise, d={d}, {'four different coordinates' if pert else 'identical coordinates'}: mean of "
              f"{nbat} minibatch gradients vs exact reverse-KL gradient: cos {cos:.4f} (worst coordinate {cos_k:.4f}), "
              f"|mean| / |exact| {float(whole(acc).norm() / whole(ge).norm()):.3f}  -> "
              f"{'PASS' if cos > 0.98 else 'FAIL'}", flush=True)
    # (d) time per step at d = 16, each arm, and per readout
    d = 16
    fd16 = FlowD.from_flows([f1] * d)
    gen = torch.Generator().manual_seed(0)
    for arm in (('tb', 0), ('pw', 0), ('tb+pw', 0.3)):
        opt = torch.optim.Adam(fd16.parameters(), lr=0.0)
        n = 60
        ts = time.time()
        for _ in range(n):
            g = arm_grad_d(t, fd16, arm, rows_d(t, fd16, cfg, gen, d), cfg)
            for p, gi in zip(fd16.parameters(), g):
                p.grad = gi.clone()
            opt.step()
        print(f"(d) d={d} {arm_name(arm):10}: {1e3 * (time.time() - ts) / n:.1f} ms per step", flush=True)
    ts = time.time()
    for _ in range(5):
        readouts_d(t, fd16)
    print(f"(d) d={d} readout: {1e3 * (time.time() - ts) / 5:.0f} ms each")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['floor', 'exact', 'mc', 'snr', 'snrd', 'mcd', 'checkd'])
    ap.add_argument('--dims', default='', help="snrd: default 1,2,4,8,16,32; mcd: default 1,4,16")
    ap.add_argument('--h', type=float, default=4.0)
    ap.add_argument('--hs', default='2,4,8')
    ap.add_argument('--c', type=float, default=0.5)
    ap.add_argument('--K', type=int, default=32)
    # B = 6 (2026-12-08): at B = 4 the hot start's fit crammed 8 bins into each edge (|z| ~ 3.9-4) to steepen q's
    # tails toward the quartic walls; draws there carried per-row score-matching gradients up to 3e6 and the exact
    # grid answer flipped with resolution. At B = 6 the minibatch mean matches the exact gradient for every loss.
    ap.add_argument('--B', type=float, default=6.0)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--every', type=int, default=50)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--starts', default='')
    ap.add_argument('--arms', default='')
    ap.add_argument('--n_batches', type=int, default=200)
    ap.add_argument('--tag', default='')
    ap.add_argument('--lrs', default='3e-3,3e-4', help='mcd: constant Adam LRs')
    ap.add_argument('--steps_by_lr', default='3e-3:3000,3e-4:6000', help='mcd: steps per LR, lr:steps pairs')
    args = ap.parse_args()
    if args.cmd == 'floor':
        cmd_floor(args)
    elif args.cmd == 'snr':
        cmd_snr(args)
    elif args.cmd == 'snrd':
        args.dims = args.dims or '1,2,4,8,16,32'
        cmd_snrd(args)
    elif args.cmd == 'mcd':
        cmd_mcd(args)
    elif args.cmd == 'checkd':
        cmd_checkd(args)
    else:
        run_battery(args, args.cmd)


if __name__ == '__main__':
    main()
