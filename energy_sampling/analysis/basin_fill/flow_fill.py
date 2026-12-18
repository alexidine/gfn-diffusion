"""flow_fill: fill the basins of a many-basin toy_ladder target with five local kernels, on the production-like
spline flow (models/spline_flow.py ConditionalLatentFlow, shared across every basin), and read how fast each
kernel's store covers each basin's thermal mass, by energy band, per energy call.

Battery: D:/crystal_datasets/local_runs/flow_fill_dec17/README.md (design and predictions). Design note:
docs/design/store_sensor_kernel_dec17.md. Owner go 2026-12-17.

Setup (one run = one kernel x one fit x one seed):
  - target: a toy_ladder MixtureTarget with every coordinate circular (H3-24 in the battery); one condition.
  - anchors: one per basin, at its minimum (anchor_src 'minima'); each defines a lineage.
  - start: the toy's MLE phase (mle_live: fresh production-law kicks of the minima every step), saved once per seed
    (--start) and loaded by every run of that seed.
  - initial store: each minimum plus init_copies production-law kicks of it, with energies (paid before the fill,
    equal for every arm, not counted as calls).
  - fit 'tb' first fits the start by log-variance on the initial store (tb0_steps).
  - rounds: per_round children per lineage from parents drawn uniformly from the lineage's parent-eligible rows; a
    child above the lineage window (anchor energy + window kT) is paid and not stored; then fit_steps Adam steps on
    the store (fit 'mle': -log q; 'tb': variance of log q - log R over the batch).
Kernels (energy calls: one per child; a parent's own energy and force came with its own call):
  prod    the production two-point kick (toy_ladder run.curv_kick), parents in pairs on one ray
  mala    the MALA proposal on R in x (identity metric), per-lineage step adapted to its Metropolis acceptance 0.574;
          every in-window child breeds, as in the other arms (the acceptance sets the step, never the breeding)
  lat     random latent kick x' = f(wrap(z + l u)), u uniform on the sphere (z = the flow's base point; uniform on the
          torus for circular rows)
  lgrad   normalised latent residual gradient: x' = f(wrap(z + l g/|g|)), g = (dz/dx)^-T (grad log R - grad log q);
          a random direction where |g| l < GRAD_MIN nats
  lgrad2  lgrad's trial, then the production two-point rule along the straight x chord from the parent through the
          trial (the basin's energy is quadratic there, not along the latent ray): the second child at the thermal
          distance the trial's curvature sets; logs lambda = energy curvature / (-log q) curvature along each chord
Latent kernels adapt l per lineage from alpha = min(1, exp(r' - r)), r = log R - log q (on the uniform base, the
acceptance of a symmetric walk on z targeting R): toward 0.234 for random directions (lat, the random-walk optimum)
and 0.85 for gradient-directed rays (lgrad, lgrad2: alpha is 1 while r still rises, so a low target would push the
step past the residual's peak). It sets the step, never rejects.
Readout coverage is band-restricted: a band is scored only by store rows whose energy lies in it (review 2026-12-17:
scored by rows of any energy, a store at 0.5-0.85 of the thermal width beat an exact store in every band).

Readouts at fixed calls per lineage (exact truth, model-free except 'model_*'): coverage per energy quartile of each
basin, pooled over basins (cov_q1 inner ... cov_q4 outer, 1 = as good as ref_n exact draws per basin; _med = the
median of per-basin values), waste (calls above the window),
store rows per band, per-basin log(q mass / p mass) from model draws (drained: < log 0.1).

    python analysis/basin_fill/flow_fill.py --make_start --seed 0 --start D:/.../start_s0.pt --out D:/.../start_s0
    python analysis/basin_fill/flow_fill.py --kernel lgrad --fit mle --seed 0 --start D:/.../start_s0.pt --out D:/.../x
"""
import argparse
import json
import math
import os
import sys
import time

import torch

ES = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TL = os.path.join(ES, 'analysis', 'toy_ladder')
for p in (ES, TL):
    if p not in sys.path:
        sys.path.insert(0, p)
import run as toy  # noqa: E402  (analysis/toy_ladder/run.py)
from energies.ar_transformer import CausalTransformerConditioner  # noqa: E402
from energies.prior_flow import _wrap  # noqa: E402
from models.spline_flow import _pin, invert_block_cached  # noqa: E402

KERNELS = ('prod', 'mala', 'lat', 'lgrad', 'lgrad2', 'dimer', 'ritz', 'rayoracle', 'rayflow')
FITS = ('mle', 'tb')
GRAD_MIN = 0.1        # lgrad: |g| l below this (nats along the step) -> random direction
ACC_LAT, ACC_GRAD, ACC_MALA = 0.234, 0.85, 0.574   # random latent walk; gradient-directed rays; MALA
STEP_BOUNDS = {'lat': (1e-4, 1.0), 'mala': (1e-5, 0.5)}   # latent l (base units on [-1, 1)); MALA sqrt(h) (x units)

DEFAULTS = dict(kernel='prod', fit='mle', seed=0, device='cuda', start='', out='', base_config='', make_start=0, calib=0,
                init_copies=64, window=25.0, per_round=4, budget=256, fit_steps=25, fit_lr=1e-4, fit_batch=1024,
                tb0_steps=500, l0=0.05, mala0=1.0, adapt_pow=0.6, ref_n=256, eval_n=4096,
                model_draws=32768, checkpoints='0,16,32,64,128,256', duty=0.5,
                dimer_p=1.0, dimer_parent=0, ritz_k=48, ritz_min=4, ritz_random=0.1,
                ray_cap=3.0)   # second-point cap in units of sigma x tb_kick_hi (toy.CURV_CAP = 3, production)

# the start's settings: the target, the flow and the MLE phase (taken from the base config)
START_EXTRA = ('mle_live', 'mle_max', 'mle_min', 'mle_lr', 'mle_ramp', 'mle_patience', 'mle_batch', 'mle_ema',
               'mle_eval_every', 'mle_tol', 'lr_from', 'adam_b2', 'weight_decay', 'grad_clip', 'mem_frac',
               'gpu_util_cap', 'eval_samples', 'eval_conds', 'max_minutes', 'tb_lr', 'tb_kick_lo', 'tb_kick_hi')


def arm_cfg(base_path, seed, device, save=''):
    """The toy Arm's config: run.DEFAULTS with the base config's target, flow and MLE settings, anchors at the basin
    minima, MLE only (tb_steps 0), the start saved from the averaged MLE weights (tb_from_ema)."""
    raw = json.load(open(base_path))
    raw = raw.get('cfg', raw)
    keep = set(toy.START_KEYS) | set(START_EXTRA)
    cfg = {**toy.DEFAULTS, **{k: v for k, v in raw.items() if k in keep and k in toy.DEFAULTS}}
    cfg.update(seed=int(seed), device=device, anchor_src='minima', mle_rows='centres', tb_steps=0,
               final_eval_samples=0, init_from='', save_mle=save, tb_from_ema=1, name=f'start_s{seed}',
               battery='flow_fill', eval_held=0)
    if device == 'cpu':
        cfg['mem_frac'] = 1.0
    cfg['gpu_util_cap'] = min(float(cfg.get('gpu_util_cap', 50.0)) or 50.0, 50.0)   # the MLE start's own pacing at
    # the fill loop's duty (2026-12-17: the machine hard-froze during an unpaced grid)
    return cfg


@torch.no_grad()
def decode(flow, z0, c):
    """x = f(z0): the draw flow.sample makes from base points z0 [n, d] at conditions c [n, cond] (its loop, with the
    base points given). Refused on flows with row features or a canonical frame (the toy has neither)."""
    f = flow.flow
    if f.describer is not None or flow._frame_rows is not None:
        raise ValueError('decode: flows with row features or a canonical frame are not supported')
    full, _ = f.context_frame(c)
    ctx = full[0]
    live = f.live_rows(z0.shape[0])
    z = z0.to(f.mu.dtype)
    for blk in reversed(list(f.blocks)):
        if isinstance(blk.made, CausalTransformerConditioner):
            z = invert_block_cached(blk, z, ctx, live=live)
        else:
            z = blk.invert(z, ctx, None, live)
    x = torch.zeros(z0.shape[0], flow.dim, device=z0.device, dtype=f.mu.dtype)
    x[:, flow.live_idx] = _pin(torch.where(f.is_wrap, _wrap(z), z * f.sd + f.mu), live)
    return x


class FlowFill:
    def __init__(self, cfg):
        self.c = c = cfg
        if c['kernel'] not in KERNELS:
            raise ValueError(f"kernel {c['kernel']!r}: one of {KERNELS}")
        if c['fit'] not in FITS:
            raise ValueError(f"fit {c['fit']!r}: one of {FITS}")
        if c['kernel'] in ('prod', 'lgrad2', 'dimer', 'ritz', 'rayoracle', 'rayflow') and int(c['per_round']) % 2:
            raise ValueError(f"kernel {c['kernel']}: per_round must be even (children come in pairs on a ray)")
        acfg = arm_cfg(c['base_config'], c['seed'], c['device'])
        acfg['init_from'] = c['start']
        self.arm = a = toy.Arm(acfg)
        self.t, self.flow, self.dev = a.t, a.flow, a.dev
        self.flow.set_bf16(False)   # fp32 conditioner layers: decode (cached one-row path) and to_base / log_prob
        # (full pass) round differently in bf16, which moves the curvature reads' base point
        if not bool(self.t.circ.all()):
            raise ValueError('flow_fill: every coordinate must be circular (latent kicks wrap on the uniform base)')
        if not bool(self.flow.flow.unit_base.all()):
            raise ValueError('flow_fill: every base row must be uniform (circular)')
        self.c0 = a.C[:1]                                        # the single condition
        self.N, self.M = self.t.N, self.t.M
        self.gen = torch.Generator(device=self.dev).manual_seed(7000 + int(c['seed']))
        # anchors: the basin minima (one lineage each)
        self.mu = self.t.mu(self.c0)[0].double()                 # [M, N]
        self.E_anchor = self.energy(self.mu)
        self.win = self.E_anchor + float(c['window'])            # per-lineage window
        self.opt = torch.optim.Adam(a.flow_params, lr=float(c['fit_lr']))
        self.calls = self.waste = 0
        self.rays = []                                           # lgrad2: per-ray curvature readings
        self.acc_log = []

    # ------------------------------------------------------------------ energies and model
    def cond(self, n):
        return self.c0.expand(n, *self.c0.shape[1:])

    def energy(self, x):
        with torch.no_grad():
            return -self.t.log_r(x.double(), self.cond(x.shape[0]))

    def grad_log_r(self, x):
        xx = x.double().detach().clone().requires_grad_(True)
        with torch.enable_grad():
            lr = self.t.log_r(xx, self.cond(xx.shape[0]))
            g, = torch.autograd.grad(lr.sum(), xx)
        return lr.detach(), g

    def log_q(self, x, grad=False):
        xx = x.float().detach().clone().requires_grad_(grad)
        with torch.set_grad_enabled(grad):
            lq = self.flow.log_prob(xx, self.cond(xx.shape[0]).float())
            if not grad:
                return lq.detach().double(), None
            g, = torch.autograd.grad(lq.sum(), xx)
        return lq.detach().double(), g.double()

    def to_base_jac(self, x):
        """(z [n, N], A = dz/dx [n, N, N]) by one forward pass and N backward passes."""
        xx = x.float().detach().clone().requires_grad_(True)
        with torch.enable_grad():
            z, _ = self.flow.to_base(xx, self.cond(xx.shape[0]).float())
            rows = [torch.autograd.grad(z[:, i].sum(), xx, retain_graph=i < self.N - 1)[0] for i in range(self.N)]
        return z.detach().double(), torch.stack(rows, 1).double()

    def decode(self, z):
        return decode(self.flow, z.float(), self.cond(z.shape[0]).float()).double()

    # ------------------------------------------------------------------ store
    def init_store(self):
        """Each minimum plus init_copies production-law kicks of it (toy kick_law, the MLE start's own law)."""
        a, c = self.arm, self.c
        k = int(c['init_copies'])
        lin = torch.arange(self.M, device=self.dev).repeat_interleave(k)
        x = a.kick_rows(self.mu[lin], a.cfg['kick_law'], a.cfg['noise'], a.cfg['kick_lo'], a.cfg['kick_hi'],
                        self.gen, modes=lin, conds=self.cond(lin.shape[0]))
        x = torch.cat([self.mu, x.double()])
        lin = torch.cat([torch.arange(self.M, device=self.dev), lin])
        e = self.energy(x)
        keep = e <= self.win[lin]
        self.X, self.lin, self.E = x[keep], lin[keep], e[keep]
        self.parent_ok = torch.ones(self.X.shape[0], dtype=torch.bool, device=self.dev)
        self.V = torch.full_like(self.X, float('nan'))                 # dimer: each row's inherited ray direction
        self.init_rows = int(self.X.shape[0])
        self.init_dropped = int((~keep).sum())
        lo, hi = STEP_BOUNDS['mala'] if c['kernel'] == 'mala' else STEP_BOUNDS['lat']
        s0 = float(c['mala0']) * self.t.sigma if c['kernel'] == 'mala' else float(c['l0'])
        self.log_step = torch.full((self.M,), math.log(min(max(s0, lo), hi)), dtype=torch.float64, device=self.dev)
        self.n_adapt = 0

    def add(self, x, lin, parent_ok=None, v=None):
        """Pay one call per row; store the rows inside their lineage's window (with v [n, N], each row's direction for
        its own future rays: the dimer kernel; NaN = none). Returns (energies, stored mask)."""
        e = self.energy(x)
        self.calls += x.shape[0]
        keep = e <= self.win[lin]
        self.waste += int((~keep).sum())
        ok = torch.ones_like(keep) if parent_ok is None else parent_ok
        self.X = torch.cat([self.X, x[keep]])
        self.lin = torch.cat([self.lin, lin[keep]])
        self.E = torch.cat([self.E, e[keep]])
        self.parent_ok = torch.cat([self.parent_ok, ok[keep]])
        vv = torch.full_like(x, float('nan')) if v is None else v
        self.V = torch.cat([self.V, vv[keep]])
        return e, keep

    def parents(self, k):
        """k parents per lineage, uniform over its parent-eligible rows (without replacement where it has k).
        Returns (row index [M k], lineage [M k]) ordered by lineage."""
        idx = []
        for m in range(self.M):
            rows = ((self.lin == m) & self.parent_ok).nonzero().flatten()
            if rows.numel() == 0:
                rows = (self.lin == m).nonzero().flatten()
            if rows.numel() >= k:
                pick = rows[torch.randperm(rows.numel(), generator=self.gen, device=self.dev)[:k]]
            else:
                pick = rows[torch.randint(0, rows.numel(), (k,), generator=self.gen, device=self.dev)]
            idx.append(pick)
        idx = torch.cat(idx)
        return idx, self.lin[idx]

    def adapt(self, lin, alpha, target, bounds):
        """Robbins-Monro on log step per lineage: += gamma (mean alpha of its children - target)."""
        self.n_adapt += 1
        gam = 1.0 / (self.n_adapt ** float(self.c['adapt_pow']))
        s = torch.zeros(self.M, dtype=torch.float64, device=self.dev).index_add_(0, lin, alpha.double())
        n = torch.zeros(self.M, dtype=torch.float64, device=self.dev).index_add_(0, lin, torch.ones_like(alpha).double())
        has = n > 0
        self.log_step[has] += gam * (s[has] / n[has] - target)
        self.log_step.clamp_(math.log(bounds[0]), math.log(bounds[1]))
        self.acc_log.append(float((s.sum() / n.sum()).item()))

    # ------------------------------------------------------------------ kernels (one round each)
    def round_prod(self):
        a, k = self.arm, int(self.c['per_round'])
        idx, lin = self.parents(k // 2)
        x0 = self.X[idx].repeat_interleave(2, 0)
        lin2 = lin.repeat_interleave(2)
        x1 = toy.curv_kick(self.t, x0, a.cfg['tb_kick_lo'], a.cfg['tb_kick_hi'], self.gen, self.cond(x0.shape[0]))
        self.add(x1, lin2)

    def round_mala(self):
        k = int(self.c['per_round'])
        idx, lin = self.parents(k)
        x = self.X[idx]
        h = torch.exp(2.0 * self.log_step[lin])[:, None]              # step variance h = sqrt(h)^2
        lr0, g0 = self.grad_log_r(x)
        m0 = x + 0.5 * h * g0
        x1 = self.t.fold(m0 + h.sqrt() * torch.randn(x.shape, dtype=x.dtype, generator=self.gen, device=self.dev))
        lr1, g1 = self.grad_log_r(x1)
        m1 = x1 + 0.5 * h * g1
        fwd = -(_wrap(x1 - m0) ** 2).sum(1) / (2.0 * h[:, 0])
        bwd = -(_wrap(x - m1) ** 2).sum(1) / (2.0 * h[:, 0])
        log_a = (lr1 - lr0 + bwd - fwd).clamp(max=0.0)
        alpha = log_a.exp()
        self.add(x1, lin)   # every in-window child breeds, as in the other arms: the acceptance sets the step only
        self.adapt(lin, alpha, ACC_MALA, STEP_BOUNDS['mala'])

    def _r(self, x):
        """r = log R - log q at rows x (no calls: log R is the row's own energy, paid with it)."""
        return -self.energy(x) - self.log_q(x)[0]

    def _directions(self, x, z, A, l):
        """Unit latent directions: the residual gradient (lgrad kernels) where |g| l >= GRAD_MIN, else uniform.
        Returns (u [n, N], used_grad [n], g_z [n, N], grad_z log q [n, N])."""
        n = x.shape[0]
        u = torch.randn(n, self.N, dtype=torch.float64, generator=self.gen, device=self.dev)
        u = u / u.norm(dim=1, keepdim=True)
        if self.c['kernel'] not in ('lgrad', 'lgrad2'):
            return u, torch.zeros(n, dtype=torch.bool, device=self.dev), None, None
        _, gR = self.grad_log_r(x)
        _, gq = self.log_q(x, grad=True)
        At = A.transpose(1, 2)
        try:
            sol = torch.linalg.solve(At, torch.stack([gR - gq, gq], -1))
        except RuntimeError:   # a singular row: fall back row-wise
            sol = torch.stack([torch.linalg.lstsq(At[i], torch.stack([gR[i] - gq[i], gq[i]], -1)).solution
                               for i in range(n)])
        gz, gqz = sol[..., 0], sol[..., 1]
        nrm = gz.norm(dim=1)
        use = torch.isfinite(nrm) & (nrm * l >= GRAD_MIN)
        u = torch.where(use[:, None], gz / nrm.clamp_min(1e-300)[:, None], u)
        return u, use, gz, gqz

    def round_latent(self):
        k = int(self.c['per_round'])
        two = self.c['kernel'] == 'lgrad2'
        idx, lin = self.parents(k // 2 if two else k)
        x = self.X[idx]
        l = torch.exp(self.log_step[lin])
        need_jac = self.c['kernel'] in ('lgrad', 'lgrad2')
        if need_jac:
            z, A = self.to_base_jac(x)
        else:
            z = self.flow.to_base(x.float(), self.cond(x.shape[0]).float())[0].detach().double()
            A = None
        u, used, gz, gqz = self._directions(x, z, A, l)
        z1 = _wrap(z + l[:, None] * u)
        x1 = self.decode(z1)
        r0 = self._r(x)
        if not two:
            e1, _ = self.add(x1, lin)
            r1 = -e1 - self.log_q(x1)[0]
            alpha = (r1 - r0).clamp(max=0.0).exp()
            self.adapt(lin, alpha, ACC_GRAD if need_jac else ACC_LAT, STEP_BOUNDS['lat'])
            return
        # lgrad2: the trial (latent residual-gradient direction), then the production two-point rule along the
        # straight chord in x from the parent through the trial, where the basin's energy is quadratic: curvature
        # kapE from the trial's energy with the parent's slope removed, the second at r2 = sqrt(2 eps / kapE),
        # eps ~ chi2_N / 2, capped at toy.CURV_CAP x sigma x tb_kick_hi (production's cap); kapE <= 0: the mirror
        e1, _ = self.add(x1, lin)
        lq1 = self.log_q(x1)[0]
        r1 = -e1 - lq1
        alpha = (r1 - r0).clamp(max=0.0).exp()
        e0 = self.energy(x)
        lq0, gq = self.log_q(x, grad=True)
        _, gR = self.grad_log_r(x)
        dx = _wrap(x1 - x)
        r1n = dx.norm(dim=1).clamp_min(1e-300)
        v = dx / r1n[:, None]
        kapE = 2.0 * (e1 - e0 + r1n * (gR * v).sum(1)) / r1n ** 2          # E = -log R: slope dE = -gR . v
        kapQ = 2.0 * ((-lq1) - (-lq0) + r1n * (gq * v).sum(1)) / r1n ** 2   # L = -log q: slope -gq . v
        eps = 0.5 * (torch.randn(x.shape[0], self.N, dtype=torch.float64, generator=self.gen,
                                 device=self.dev) ** 2).sum(1)
        cap = toy.CURV_CAP * self.t.sigma * float(self.arm.cfg['tb_kick_hi'])
        r2 = torch.sqrt(2.0 * eps / kapE.clamp_min(1e-300)).clamp(max=cap)
        capped = (kapE > 0) & (r2 >= cap)
        x2 = self.t.fold(torch.where((kapE > 0)[:, None], x + r2[:, None] * v, x - dx))
        e2, _ = self.add(x2, lin)
        lam = kapE / kapQ
        basin = self.t.resp(x, self.cond(x.shape[0])).argmax(-1)
        for i in range(x.shape[0]):
            self.rays.append({'calls': self.calls, 'lin': int(lin[i]), 'basin': int(basin[i]), 'grad': bool(used[i]),
                              'l': float(l[i]), 'r1': float(r1n[i]), 'rise1': float(e1[i] - e0[i]),
                              'rise2': float(e2[i] - e0[i]), 'eps': float(eps[i]), 'capped': bool(capped[i]),
                              'kapE': float(kapE[i]), 'kapQ': float(kapQ[i]), 'lam': float(lam[i])})
        self.adapt(lin, alpha, ACC_GRAD, STEP_BOUNDS['lat'])

    def _ray(self, x, u):
        """The production two-point ray (toy run.curv_kick's rule) from rows x [n, N] along unit directions u [n, N]: the
        trial at r1 = sigma x 10^U(log10 tb_kick_lo, log10 tb_kick_hi), the second at r2 = sqrt(2 eps / kappa) with kappa
        the trial's curvature (the parent's slope removed) and eps ~ chi2_N / 2, capped at CURV_CAP x sigma x tb_kick_hi;
        kappa <= 0: the mirror. Returns (x1, x2, Hu [n, N] ~ (grad E(x1) - grad E(x)) / r1, the trial's force
        difference, kT units)."""
        a, n = self.arm, x.shape[0]
        lo, hi = math.log10(float(a.cfg['tb_kick_lo'])), math.log10(float(a.cfg['tb_kick_hi']))
        r1 = self.t.sigma * 10.0 ** (lo + (hi - lo) * torch.rand(n, dtype=torch.float64, generator=self.gen,
                                                                    device=self.dev))
        x1 = self.t.fold(x + r1[:, None] * u)
        lr0, g0 = self.grad_log_r(x)
        lr1, g1 = self.grad_log_r(x1)
        kap = 2.0 * (-lr1 + lr0 + (g0 * u).sum(1) * r1) / r1 ** 2
        eps = 0.5 * (torch.randn(n, self.N, dtype=torch.float64, generator=self.gen, device=self.dev) ** 2).sum(1)
        cap = float(self.c['ray_cap']) * self.t.sigma * float(a.cfg['tb_kick_hi'])
        r2 = torch.sqrt(2.0 * eps / kap.clamp_min(1e-300))
        self.ray_capped = getattr(self, 'ray_capped', 0) + int(((kap > 0) & (r2 > cap)).sum())
        self.ray_n = getattr(self, 'ray_n', 0) + n
        r2 = r2.clamp(max=cap)
        x2 = self.t.fold(torch.where((kap > 0)[:, None], x + r2[:, None] * u, x - r1[:, None] * u))
        return x1, x2, -(g1 - g0) / r1[:, None]

    def _unit(self, n):
        u = torch.randn(n, self.N, dtype=torch.float64, generator=self.gen, device=self.dev)
        return u / u.norm(dim=1, keepdim=True)

    def round_rayoracle(self):
        """Reference: the two-point ray along directions shaped by the parent basin's exact widths (and frame),
        u ~ H^-1/2 g with g Gaussian, so on a harmonic basin the second point is an exact thermal draw (whitened
        direction isotropic, energy eps). An oracle production does not have: the ceiling for any direction rule."""
        idx, lin = self.parents(int(self.c['per_round']) // 2)
        x = self.X[idx]
        m = self.t.resp(x, self.cond(x.shape[0])).argmax(-1)
        cc = self.cond(x.shape[0])
        z = self.t.sig_of(m, cc).double() * torch.randn(x.shape, dtype=torch.float64, generator=self.gen, device=self.dev)
        if getattr(self.t, 'rot', False):
            z = torch.einsum('nde,ne->nd', self.t.R_of(cc, m).double(), z)
        u = z / z.norm(dim=1, keepdim=True)
        x1, x2, _ = self._ray(x, u)
        self.add(torch.cat([x1, x2]), torch.cat([lin, lin]))

    def round_rayflow(self):
        """The two-point ray along a direction drawn from the flow's local shape (owner 2026-12-17): a Gaussian latent
        step xi pushed through the flow's Jacobian at the parent, u = (dz/dx)^-1 xi / |.|, so directions follow q's
        local covariance J J^T; the ray measures its own length as always (a wrong q costs efficiency, not energy).
        If q matches the basin locally this is the exact-width (rayoracle) direction law."""
        idx, lin = self.parents(int(self.c['per_round']) // 2)
        x = self.X[idx]
        _, A = self.to_base_jac(x)
        xi = torch.randn(x.shape, dtype=torch.float64, generator=self.gen, device=self.dev)
        u = torch.linalg.solve(A, xi.unsqueeze(-1)).squeeze(-1)
        nu = u.norm(dim=1, keepdim=True)
        ok = torch.isfinite(u).all(1, keepdim=True) & (nu > 0)
        u = torch.where(ok, u / nu.clamp_min(1e-300), self._unit(x.shape[0]))
        x1, x2, _ = self._ray(x, u)
        self.add(torch.cat([x1, x2]), torch.cat([lin, lin]))

    def round_ritz(self):
        """Lanczos-style directions (Rayleigh-Ritz on the lineage's own secant pairs): every ray adds (u, Hu) from its
        trial's force difference to its lineage's last ritz_k pairs. With ritz_min or more, the span S of the stored u
        is given an orthonormal basis Q (SVD), H is projected by least squares, T = sym(Q^T Y S^+ Q) (Y = H S from the
        pairs), and T's
        eigenpairs (theta, W) are the Ritz curvatures and directions. A new ray direction is u ~ H_est^-1/2 g, g
        Gaussian: inside the span each Ritz direction scaled by theta^-1/2 (theta floored at 1% of the largest), outside
        it by the median theta^-1/2 (unprobed). With probability ritz_random a uniform direction instead (keeps probing
        new directions). On a harmonic basin with H_est = H the second point is an exact thermal draw."""
        k = int(self.c['per_round'])
        idx, lin = self.parents(k // 2)
        x = self.X[idx]
        n = x.shape[0]
        u = self._unit(n)
        if not hasattr(self, 'ritz'):
            self.ritz = {m: [] for m in range(self.M)}
            self.ritz_used = self.ritz_rays = 0
        g = torch.randn(n, self.N, dtype=torch.float64, generator=self.gen, device=self.dev)
        rnd = torch.rand(n, dtype=torch.float64, generator=self.gen, device=self.dev) < float(self.c['ritz_random'])
        cache = {}
        for i in range(n):
            m = int(lin[i])
            pairs = self.ritz[m]
            if rnd[i] or len(pairs) < int(self.c['ritz_min']):
                continue
            if m not in cache:
                S = torch.stack([p[0] for p in pairs], 1)                # [N, k]
                Y = torch.stack([p[1] for p in pairs], 1)
                U, sv, _ = torch.linalg.svd(S, full_matrices=False)
                Q = U[:, sv > 1e-8 * sv.max()]                          # orthonormal basis of span(S)
                T = Q.T @ (Y @ torch.linalg.pinv(S)) @ Q                 # H projected on the span (least squares)
                T = 0.5 * (T + T.T)
                th, W = torch.linalg.eigh(T)
                th = th.clamp_min(0.01 * float(th.max().clamp_min(1e-12)))
                cache[m] = (Q @ W, th, float(th.median()))
            V, th, thc = cache[m]
            c = V.T @ g[i]
            inside = V @ (c / th.sqrt())
            outside = (g[i] - V @ c) / math.sqrt(thc)
            d = inside + outside
            if torch.isfinite(d).all() and d.norm() > 0:
                u[i] = d / d.norm()
                self.ritz_used += 1
        x1, x2, Hu = self._ray(x, u)
        K = int(self.c['ritz_k'])
        for i in range(n):
            if torch.isfinite(Hu[i]).all():
                self.ritz[int(lin[i])].append((u[i].clone(), Hu[i].clone()))
                if len(self.ritz[int(lin[i])]) > K:
                    self.ritz[int(lin[i])].pop(0)
        self.ritz_rays += n
        self.add(torch.cat([x1, x2]), torch.cat([lin, lin]))

    def round_dimer(self):
        """The production two-point ray (toy run.curv_kick's rule, the parent's force giving its slope) along a direction
        handed down by dimer rotation (Henkelman & Jonsson 1999): a parent that carries a direction v uses it with
        probability dimer_p, else a uniform direction. The trial's force (free with its call) gives Hu ~ (grad E(x1) -
        grad E(x)) / r1, and one rotation step v' = u - (u.Hu / |Hu|^2) Hu (the Barzilai-Borwein short step; v' is
        H-conjugate to u) turns the ray away from its stiff part; both children carry v' for their own future rays
        (dimer_parent 1: the parent too, so a re-drawn parent's rays rotate step by step)."""
        a, k = self.arm, int(self.c['per_round'])
        idx, lin = self.parents(k // 2)
        x = self.X[idx]
        n = x.shape[0]
        u = torch.randn(n, self.N, dtype=torch.float64, generator=self.gen, device=self.dev)
        u = u / u.norm(dim=1, keepdim=True)
        vp = self.V[idx]
        use = torch.isfinite(vp).all(1) & (torch.rand(n, dtype=torch.float64, generator=self.gen, device=self.dev)
                                           < float(self.c['dimer_p']))
        u = torch.where(use[:, None], vp / vp.norm(dim=1, keepdim=True).clamp_min(1e-300), u)
        x1, x2, Hu = self._ray(x, u)
        v = u - ((u * Hu).sum(1) / (Hu * Hu).sum(1).clamp_min(1e-300))[:, None] * Hu
        v = torch.where(torch.isfinite(v).all(1, keepdim=True) & (v.norm(dim=1, keepdim=True) > 0),
                        v / v.norm(dim=1, keepdim=True).clamp_min(1e-300), u)
        self.add(torch.cat([x1, x2]), torch.cat([lin, lin]), v=torch.cat([v, v]))
        if int(self.c['dimer_parent']):   # the parent keeps the rotated direction for its own next ray too
            self.V[idx] = v
        self.dimer_used = getattr(self, 'dimer_used', 0) + int(use.sum())
        self.dimer_rays = getattr(self, 'dimer_rays', 0) + n

    def round(self):
        k = self.c['kernel']
        if k == 'prod':
            self.round_prod()
        elif k == 'dimer':
            self.round_dimer()
        elif k == 'ritz':
            self.round_ritz()
        elif k == 'rayoracle':
            self.round_rayoracle()
        elif k == 'rayflow':
            self.round_rayflow()
        elif k == 'mala':
            self.round_mala()
        else:
            self.round_latent()

    # ------------------------------------------------------------------ model updates
    def fit_steps(self, n):
        c = self.c
        B = int(c['fit_batch'])
        self.flow.train()
        last = None
        for _ in range(int(n)):
            i = torch.randint(0, self.X.shape[0], (B,), generator=self.gen, device=self.dev)
            lq = self.flow.log_prob(self.X[i].float(), self.cond(B).float())
            if c['fit'] == 'mle':
                loss = -lq.mean()
            else:
                v = lq.double() + self.E[i]                            # log q - log R (E = -log R)
                loss = ((v - v.mean()) ** 2).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.arm.flow_params, 1.0)
            self.opt.step()
            last = float(loss.item())
            self.tick()
        self.flow.eval()
        return last

    # ------------------------------------------------------------------ readouts
    @torch.no_grad()
    def eval_setup(self):
        """Exact draws per basin: eval_n to score, ref_n as the reference store; per-basin energy quartiles (q1 inner ...
        q4 outer) from the eval draws. Coverage is band-restricted (each band scored only by rows in that band, so a
        store narrower than the basin cannot cover its outer bands from inside): rho_{m,b} = the median distance from
        basin m's band-b eval draws to the nearest band-b reference row (whitened, wrapped), so the reference covers
        half of every band by construction."""
        c, M = self.c, self.M
        g = torch.Generator(device=self.dev).manual_seed(424242)       # the same truth for every run
        ne, nr = int(c['eval_n']), int(c['ref_n'])
        me = torch.arange(M, device=self.dev).repeat_interleave(ne)
        mr = torch.arange(M, device=self.dev).repeat_interleave(nr)
        xe, _ = self.t.sample(self.cond(me.shape[0]), gen=g, modes=me)
        xr, _ = self.t.sample(self.cond(mr.shape[0]), gen=g, modes=mr)
        ee = self.energy(xe).view(M, ne)
        er = self.energy(xr).view(M, nr)
        self.qcut = torch.quantile(ee, torch.tensor([0.25, 0.5, 0.75], dtype=ee.dtype, device=self.dev), dim=1).T
        ev_w = self.whiten(xe, me).view(M, ne, self.N)
        ref_w = self.whiten(xr, mr).view(M, nr, self.N)
        self.ev = []                                                   # per basin, per band: whitened eval draws
        self.rho = torch.full((M, 4), float('nan'), dtype=torch.float64, device=self.dev)
        for m in range(M):
            be, br = torch.bucketize(ee[m], self.qcut[m]), torch.bucketize(er[m], self.qcut[m])
            row = []
            for b in range(4):
                xb = ev_w[m][be == b]
                rb = ref_w[m][br == b]
                row.append(xb)
                if rb.shape[0]:
                    self.rho[m, b] = torch.cdist(xb, rb).min(1).values.median()
            self.ev.append(row)
            self.tick()
        self.p_mass = self.t.mode_mass(self.c0)[0].double()

    @torch.no_grad()
    def angular(self, basin):
        """Angular readout (2026-12-17: the coverage readout is blind to it): over the rows the kernel added (not the
        starting store) lying in each basin's outer half by energy (quartiles 3-4), the mean share of the whitened
        displacement |y|^2 on the basin's 3 widest and 3 narrowest axes, over the share a thermal draw has (3/N): 1 =
        correct, < 1 on the soft axes = starved. Median over basins with >= 5 such rows."""
        soft, stiff = [], []
        new = torch.arange(self.X.shape[0], device=self.dev) >= self.init_rows
        for m in range(self.M):
            sel = (basin == m) & new
            if int(sel.sum()) < 5:
                continue
            band = torch.bucketize(self.E[sel], self.qcut[m])
            xs = self.X[sel][band >= 2]
            if xs.shape[0] < 5:
                continue
            mm = torch.full((xs.shape[0],), m, device=self.dev, dtype=torch.long)
            y = self.whiten(xs, mm)
            sh = y ** 2 / (y ** 2).sum(1, keepdim=True)
            order = self.t.sig_of(mm[:1], self.cond(1))[0].argsort()
            soft.append(float(sh[:, order[-3:]].sum(1).mean()) * self.N / 3)
            stiff.append(float(sh[:, order[:3]].sum(1).mean()) * self.N / 3)
        if not soft:
            return {}
        return {'ang_soft3': float(torch.tensor(soft).median()), 'ang_stiff3': float(torch.tensor(stiff).median()),
                'ang_basins': len(soft)}

    def whiten(self, x, modes, chunk=8192):
        """Offsets from each row's basin centre in its own frame, over the basin's widths (t.offsets builds an
        [n, M, N] centre table, so rows go in chunks)."""
        out = []
        for i in range(0, x.shape[0], chunk):
            xi, mi = x[i:i + chunk], modes[i:i + chunk]
            cc = self.cond(xi.shape[0])
            out.append((self.t.offsets(xi, cc, mi) / self.t.sig_of(mi, cc)).double())
        return torch.cat(out) if out else x.new_zeros(0, self.N).double()

    @torch.no_grad()
    def readout(self, step_calls):
        M = self.M
        basin = self.t.resp(self.X, self.cond(self.X.shape[0])).argmax(-1)
        hits = torch.zeros(M, 4, dtype=torch.float64, device=self.dev)
        tot = torch.zeros(M, 4, dtype=torch.float64, device=self.dev)
        rows_mb = torch.zeros(M, 4, dtype=torch.float64, device=self.dev)
        for m in range(M):
            sel = basin == m
            for b in range(4):
                tot[m, b] = self.ev[m][b].shape[0]
            if not bool(sel.any()):
                continue
            sw = self.whiten(self.X[sel], torch.full((int(sel.sum()),), m, device=self.dev, dtype=torch.long))
            sb = torch.bucketize(self.E[sel], self.qcut[m])
            for b in range(4):
                rows_mb[m, b] = float((sb == b).sum())
                if bool((sb == b).any()) and torch.isfinite(self.rho[m, b]):
                    d = torch.cdist(self.ev[m][b], sw[sb == b]).min(1).values
                    hits[m, b] = float((d <= self.rho[m, b]).sum())
            self.tick()
        cov_m = hits / (0.5 * tot.clamp_min(1))                         # per basin, 1 = the reference store
        pooled = hits.sum(0) / (0.5 * tot.sum(0))
        ang = self.angular(basin)
        # model: per-basin mass from flow draws (model_draws 0: none, e.g. the exact-store calibration)
        nd = int(self.c['model_draws'])
        if nd <= 0:
            return {'calls_per_lineage': step_calls, 'calls': self.calls, 'waste': self.waste / max(self.calls, 1),
                    'rows': int(self.X.shape[0]), **{f'cov_q{b + 1}': float(pooled[b]) for b in range(4)},
                    **{f'cov_q{b + 1}_med': float(cov_m[:, b].median()) for b in range(4)}, **ang,
                    **({'dimer_used_share': self.dimer_used / max(self.dimer_rays, 1)}
                       if getattr(self, 'dimer_rays', 0) else {}),
                    **({'ritz_used_share': self.ritz_used / max(self.ritz_rays, 1)}
                       if getattr(self, 'ritz_rays', 0) else {}),
                    **({'ray_capped_share': self.ray_capped / max(self.ray_n, 1)} if getattr(self, 'ray_n', 0) else {})}
        xs = []
        for i in range(0, nd, 8192):
            xs.append(self.flow.sample(min(8192, nd - i), self.cond(min(8192, nd - i)).float()).double())
            self.tick()
        xs = torch.cat(xs)
        mb = self.t.resp(xs, self.cond(xs.shape[0])).argmax(-1)
        qm = torch.bincount(mb, minlength=M).double() / xs.shape[0]
        lr = torch.log(qm.clamp_min(1.0 / xs.shape[0])) - torch.log(self.p_mass)
        rb = rows_mb.sum(0)
        rec = {'calls_per_lineage': step_calls, 'calls': self.calls, 'waste': self.waste / max(self.calls, 1),
               'rows': int(self.X.shape[0]), **ang,
               **{f'cov_q{b + 1}': float(pooled[b]) for b in range(4)},
               **{f'cov_q{b + 1}_med': float(cov_m[:, b].median()) for b in range(4)},
               'cov_q4_p10': float(torch.quantile(cov_m[:, 3], 0.1)),
               'low_q4_share': float((cov_m[:, 3] < 0.25).double().mean()),
               'rows_band_share': [float(v) for v in (rb / rb.sum().clamp_min(1))],
               'model_logratio_med': float(lr.median()), 'model_logratio_abs_med': float(lr.abs().median()),
               'drained': int((lr < math.log(0.1)).sum()),
               'step_med': float(torch.exp(self.log_step).median()),
               'acc_recent': (sum(self.acc_log[-8:]) / len(self.acc_log[-8:])) if self.acc_log else None,
               'per_basin_cov_q4': [round(float(v), 4) for v in cov_m[:, 3]],
               'per_basin_rows_q4': [int(v) for v in rows_mb[:, 3]],
               'per_basin_logratio': [round(float(v), 4) for v in lr]}
        if self.rays:
            kE = torch.tensor([r['kapE'] for r in self.rays], dtype=torch.float64)
            kQ = torch.tensor([r['kapQ'] for r in self.rays], dtype=torch.float64)
            ok = (kE > 0) & (kQ > 0)
            lam = kE[ok] / kQ[ok]
            rec.update({'ray_kapE_nonpos': float((kE <= 0).double().mean()),
                        'ray_kapQ_nonpos': float((kQ <= 0).double().mean()),
                        'lam_med': float(lam.median()) if lam.numel() else None,
                        'lam_low_share': float((lam < 1.0).double().mean()) if lam.numel() else None,
                        'ray_grad_share': sum(r['grad'] for r in self.rays) / len(self.rays),
                        'ray_capped_share': sum(r['capped'] for r in self.rays) / len(self.rays),
                        'ray_rise2_med': float(torch.tensor([r['rise2'] for r in self.rays]).median())})
        return rec

    # ------------------------------------------------------------------ run
    def tick(self):
        """GPU duty cap (2026-12-17: the machine hard-froze during an unpaced grid; a cap per round left the TB fit
        and the readouts unpaced, 96% measured): called after every optimiser step, kernel round and readout chunk; it
        waits for the device, then sleeps so the work since the last tick is at most `duty` of wall time (duty >= 1:
        no pacing)."""
        d = float(self.c['duty'])
        if self.dev.type == 'cuda':
            torch.cuda.synchronize(self.dev)
        now = time.time()
        busy = now - getattr(self, '_t_last', now)
        if 0 < d < 1:
            time.sleep(busy * (1.0 / d - 1.0))
        self._t_last = time.time()

    def run(self):
        c = self.c
        os.makedirs(c['out'], exist_ok=True)
        json.dump(c, open(os.path.join(c['out'], 'config.json'), 'w'), indent=1)
        t0 = time.time()
        self._t_last = t0
        self.flow.eval()
        self.init_store()
        if c['fit'] == 'tb' and int(c['tb0_steps']) > 0:
            self.tb0_loss = self.fit_steps(int(c['tb0_steps']))
        self.eval_setup()
        cps = sorted(int(v) for v in str(c['checkpoints']).split(','))
        per = int(c['per_round'])
        rounds = int(c['budget']) // per
        f = open(os.path.join(c['out'], 'readouts.jsonl'), 'w', buffering=1)
        if 0 in cps:
            f.write(json.dumps({**self.readout(0), 'wall_s': round(time.time() - t0, 1)}) + '\n')
        loss = None
        for r in range(1, rounds + 1):
            self.round()
            self.tick()
            loss = self.fit_steps(int(c['fit_steps']))
            if r * per in cps:
                f.write(json.dumps({**self.readout(r * per), 'loss': loss, 'wall_s': round(time.time() - t0, 1)}) + '\n')
        f.close()
        if self.rays:
            with open(os.path.join(c['out'], 'rays.jsonl'), 'w') as g:
                for x in self.rays:
                    g.write(json.dumps(x) + '\n')
        summ = {'config': c, 'calls': self.calls, 'waste': self.waste / max(self.calls, 1), 'init_rows': self.init_rows,
                'init_dropped': self.init_dropped, 'wall_s': round(time.time() - t0, 1),
                'tb0_loss': getattr(self, 'tb0_loss', None),
                'peak_mem_gb': (round(torch.cuda.max_memory_allocated(self.dev) / 2 ** 30, 3)
                                if self.dev.type == 'cuda' else None)}
        json.dump(summ, open(os.path.join(c['out'], 'summary.json'), 'w'), indent=1)
        return summ


def calibrate(c, sizes=(16, 32, 64, 128, 256, 320), seeds=(1, 2, 3)):
    """The readout on exact stores of n draws per basin (n = sizes, store seeds = seeds; the truth draws fixed as in
    every run): what 'as good as n exact draws' reads, and the store-to-store spread at each n."""
    f = FlowFill({**c, 'kernel': 'prod', 'fit': 'mle', 'model_draws': 0})
    f.init_store()
    f.eval_setup()
    os.makedirs(c['out'], exist_ok=True)
    with open(os.path.join(c['out'], 'calib.jsonl'), 'w') as fh:
        for n in sizes:
            for sd in seeds:
                g = torch.Generator(device=f.dev).manual_seed(500 + sd)
                m = torch.arange(f.M, device=f.dev).repeat_interleave(n)
                x, _ = f.t.sample(f.cond(m.shape[0]), gen=g, modes=m)
                f.X, f.lin, f.E = x.double(), m, f.energy(x)
                fh.write(json.dumps({'n_per_basin': n, 'store_seed': sd, **f.readout(0)}) + '\n')


def make_start(c):
    """Train and save the MLE start of one seed (the toy's own MLE phase on the base config's target)."""
    acfg = arm_cfg(c['base_config'], c['seed'], c['device'], save=c['start'])
    a = toy.Arm(acfg)
    return a.run(c['out'])


def parse(argv=None):
    p = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        p.add_argument('--' + k, type=type(v) if not isinstance(v, bool) else int, default=v)
    return vars(p.parse_args(argv))


if __name__ == '__main__':
    cfg = parse()
    if not cfg['base_config']:
        raise SystemExit('--base_config: the toy_ladder run config the target and flow come from')
    if int(cfg['make_start']):
        make_start(cfg)
    elif int(cfg['calib']):
        calibrate(cfg)
    else:
        if not cfg['start'] or not os.path.exists(cfg['start']):
            raise SystemExit(f"--start {cfg['start']!r}: an MLE start saved by --make_start")
        FlowFill(cfg).run()
