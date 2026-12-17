"""Basin-fill loop (owner 2026-12-16; fit 'mle' per owner the same day: q is a maximum-likelihood density model of
the store, "update the model with MLE only", so q says where the store already is and R where it should be): start from one anchor at the basin minimum, fit an exact-density model to the
store, draw children from a subsample of anchors with one MC step type, score them (one energy call each), add them to
the store, promote every in-window child to an anchor, refit, repeat until the call budget is spent. Readouts against
the landscape's exact truth after every round.

Step types (one child per energy call unless noted; the model's log q and gradients are free; 'forces' = exact grad E,
free here as for an MLIP, and marked where used):
  iso     kick from the parent along a uniform direction at radius log-uniform in [r_lo, r_hi] (q-blind)
  curv    the three-point curvature kick: trial and mirror at +-r, slope and curvature by central difference, a third
          point at the thermal radius sqrt(2 eps / kappa) along the ray, eps ~ chi2_d / 2 truncated to the window
          (3 calls per ray, 2 when kappa <= 0) (q-blind)
  qdraw   an independent draw from q (ignores the parents)
  pcn     preconditioned Crank-Nicolson in q's latent: z' = sqrt(1 - b^2) z + b xi, b log-uniform in [b_lo, b_hi]
  pcnl    pcn plus the drift (b^2 / 2) grad_z log w, w = R / q (the owner's grad log R - grad log q, pulled back to the
          latent; needs forces), drift capped at 3 latent units
  drift   the owner's deterministic step x' = x + eta Sigma_q (grad log R - grad log q), Sigma_q = q's covariance (needs
          forces); step capped at 5 soft widths
  hess    oracle: a Gaussian draw from the exact Hessian at the parent (eigenvalues floored); reference only
  exact   oracle: an exact draw from p; reference only
On-policy rows: each round fwd draws from q are scored and trained on (TB's forward rollouts; without them a
log-variance fit on stored rows alone can park q's mass off the rows), the same count in every arm, counted apart from
the kick budget (calls_fwd); they are never parents.
Parents: 'uniform' over in-window store rows, or 'w' with probability proportional to w^gamma (w = R / q now; with
fit 'mle' that favours rows where the store is thin relative to R).
Every child is stored; children above the window (floor + window kT) or non-finite are stored but never parents and
never trained on (production stores them undrawn).
Termination: every loop is bounded by the call budget; each round spends at least one call."""
import argparse
import json
import math
import os
import time

import torch

from basins import DT, Landscape
from kick_parity import CURV_CAP, CURV_MIN_ROOM, curv_room, thermal_eps
from model import decode, fit, latent_ctx, make

STEPS = ('iso', 'curv', 'qdraw', 'pcn', 'pcnl', 'drift', 'lang', 'mala', 'svgd', 'hess', 'exact')
DEFAULTS = dict(shape='crystal', d=12, seed=0, ratio=40.0, model='gmm', step='pcn', parents='uniform', gamma=0.5,
                budget=1024, round=64, n0=16, fit0=200, fit_steps=500, lr=2e-3, r_lo=0.05, r_hi=1.3, b_lo=0.1, b_hi=0.7,
                eta=0.5, lam=1.0, kappa=0.0, score_w=1.0, init='min', init_n=256, bend=1.0, fit='mle', mh=1, window=10.0, n_eval=4096, n_qs=2048, fwd=64, clip=15.0, layers=4, hidden=32, K=4, out='')


def unit(n, d, gen):
    u = torch.randn(n, d, dtype=DT, generator=gen)
    return u / u.norm(dim=1, keepdim=True)


class Fill:
    def __init__(self, cfg):
        self.c = c = {**DEFAULTS, **cfg}
        if c['step'] not in STEPS:
            raise ValueError(f"step {c['step']!r}: one of {STEPS}")
        if c['parents'] not in ('uniform', 'w', 'delta'):
            raise ValueError(f"parents {c['parents']!r}: uniform, w or delta")
        if c['fit'] not in ('mle', 'tb', 'tbs', 'tbsw'):
            raise ValueError(f"fit {c['fit']!r}: mle, tb, tbs or tbsw")
        if c['init'] not in ('min', 'half', 'narrow'):
            raise ValueError(f"init {c['init']!r}: min, half or narrow")
        self.L = Landscape(c['shape'], c['d'], c['seed'], c['ratio'], c['bend'])
        self.gen = torch.Generator().manual_seed(1_000 + c['seed'])
        eg = torch.Generator().manual_seed(2_000 + c['seed'])      # truth draws: independent of the method's draws
        self.xe, _ = self.L.sample(c['n_eval'], eg)
        self.lpe = self.L.log_p(self.xe)
        pool, _ = self.L.sample(4 * (c['budget'] + c['n0'] + 4 * c['round']), eg)
        C = torch.cov(self.xe.T)
        ev, V = torch.linalg.eigh(C)
        self.W = V @ torch.diag(ev.clamp_min(1e-12) ** -0.5) @ V.T                  # p-whitening
        self.top = self.L.e_floor + c['window']
        self.e_eval = self.L.energy(self.xe)
        self.pwin = float((self.e_eval <= self.top).double().mean())
        # the coverage target is windowed p (docs/design/store_walker_selection.md section 1): truth draws and the
        # equal-size exact reference store both restricted to the window; the tail = windowed p's top energy quarter
        inw = self.e_eval <= self.top
        self.xw, self.ew_e = self.xe[inw], self.e_eval[inw]
        self.tail = self.ew_e > float(torch.quantile(self.ew_e, 0.75))
        # the gap the starting store leaves: the empty half (init 'half': windowed truth with u0 > 0 on the softest
        # axis), else the outer quarter
        self.gap = (self.L.to_u(self.xw)[:, 0] > 0) if c['init'] == 'half' else self.tail
        # the non-Gaussian quarter: windowed truth draws where p most exceeds its own moment-matched Gaussian (the
        # regions a Gaussian picture of the basin misses: banana tips, funnel mouth, softened tails, lobes)
        mu = self.xe.mean(0)
        g_ = torch.distributions.MultivariateNormal(mu, covariance_matrix=C)
        lr_g = self.L.log_p(self.xw) - g_.log_prob(self.xw)
        self.ng = lr_g > float(torch.quantile(lr_g, 0.75))
        self.pool = pool[self.L.energy(pool) <= self.top]
        # absolute island readout: fixed radii from an exact in-window store of the full budget's size, so a small
        # early store cannot pass by being compared with an equally small exact store
        ewf = self.xw @ self.W
        pf = torch.cdist(ewf, self.pool[:c['budget']] @ self.W).min(1).values
        self.r_abs, self.r_abs_t = pf.median(), pf[self.tail].median()
        self.isl_ref = float((pf <= self.r_abs).double().mean())
        self.isl_ref_t = float((pf[self.tail] <= self.r_abs_t).double().mean())
        self.r_abs_g = pf[self.gap].median()
        self.isl_ref_g = float((pf[self.gap] <= self.r_abs_g).double().mean())
        self.p_lobe = float(self.in_lobe(self.xe).double().mean()) if len(self.L.comps) > 1 else None
        self.r_th = float(torch.sqrt((self.L.s ** 2).sum()))   # the basin's thermal radius scale (kick radii unit)
        self.calls = 0
        self.calls_fwd = 0
        self.wasted = 0
        x0 = torch.zeros(1, c['d'], dtype=DT)
        self.X, self.E = x0, self.L.energy(x0)
        self.fwd_row = torch.zeros(1, dtype=torch.bool)   # on-policy rows: trained on, never parents
        self.no_parent = torch.zeros(1, dtype=torch.bool)  # walker proposals the accept test refused: stored, never parents
        self.calls_anchor0 = 0                                                       # the starting minimum is given
        self.opt = None
        self.model = None
        self.recs = []

    def in_lobe(self, x):
        """In the side lobe: its component is the lower one there AND the point is inside the window."""
        return (self.L.lobe_of(x) == 1) & (self.L.energy(x) <= self.top)

    # ------------------------------------------------------------------ store
    def add(self, x, fwd=False):
        x = x.detach().to(DT)
        e = self.L.energy(x)
        if fwd:
            self.calls_fwd += x.shape[0]
        else:
            self.wasted += int((~torch.isfinite(e) | (e > self.top)).sum())
            self.calls += x.shape[0]
        self.fwd_row = torch.cat([self.fwd_row, torch.full((x.shape[0],), fwd)])
        self.no_parent = torch.cat([self.no_parent, torch.zeros(x.shape[0], dtype=torch.bool)])
        self.X = torch.cat([self.X, x])
        self.E = torch.cat([self.E, torch.where(torch.isfinite(e), e, torch.full_like(e, float('inf')))])
        return e

    def eligible(self):
        return (torch.isfinite(self.E) & (self.E <= self.top) & ~self.fwd_row & ~self.no_parent).nonzero().flatten()

    def score_mismatch(self, x):
        """delta(x) = grad log R - grad log q_store at rows x (the force comes with each row's energy call; q's gradient
        is free), and its size in the store's own metric |S^1/2 delta| (S = q's covariance)."""
        gR = self.L.grad_log_r(x)
        xx = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            gq, = torch.autograd.grad(self.model.log_q(xx).sum(), xx)
        d = gR - gq
        _, Sh = self._cov_q()
        return d, (d @ Sh).norm(dim=1)

    def parents(self, n):
        el = self.eligible()
        if self.c['parents'] == 'uniform' or self.model is None:
            return el[torch.randint(0, el.numel(), (n,), generator=self.gen)]
        if self.c['parents'] == 'delta':   # rows on a deficit frontier: rank by |delta|, weight rank^gamma (ranks, not
            # raw sizes, so a large gradient of the mixture between its components cannot dominate)
            _, sz = self.score_mismatch(self.X[el])
            rk = torch.empty_like(sz)
            rk[torch.argsort(sz)] = torch.arange(1, sz.numel() + 1, dtype=DT)
            pr = rk ** self.c['gamma']
            return el[torch.multinomial(pr / pr.sum(), n, replacement=True, generator=self.gen)]
        with torch.no_grad():
            lw = -self.E[el] - self.model.log_q(self.X[el])
        pr = torch.softmax(self.c['gamma'] * lw, 0)
        return el[torch.multinomial(pr, n, replacement=True, generator=self.gen)]

    # ------------------------------------------------------------------ steps
    def kick_iso(self, a):
        c = self.c
        r = self.r_th * c['r_lo'] * (c['r_hi'] / c['r_lo']) ** torch.rand(a.shape[0], dtype=DT, generator=self.gen)
        return a + r[:, None] * unit(a.shape[0], c['d'], self.gen)

    def kick_curv(self, idx):
        """Rays from parents idx, production's three-point form (train.py _grow_kick_rays with physical_kick
        curv_room / thermal_eps / curv_second): trial and mirror at +-r1, slope and curvature by central difference,
        eps ~ chi2_d / 2 conditioned on the second staying under the window on the ray's quadratic (slope included),
        the second at r2 = sqrt(2 eps / kappa) along +u, capped at CURV_CAP x the trial range's top; rays with no bowl
        or room below CURV_MIN_ROOM get no second. Returns the calls spent (children added inside)."""
        c = self.c
        a, e0 = self.X[idx], self.E[idx]
        n = a.shape[0]
        r = self.r_th * c['r_lo'] * (c['r_hi'] / c['r_lo']) ** torch.rand(n, dtype=DT, generator=self.gen)
        u = unit(n, c['d'], self.gen)
        ep, em = self.add(a + r[:, None] * u), self.add(a - r[:, None] * u)
        kap = (ep + em - 2 * e0) / r ** 2
        slope = (ep - em) / (2 * r)
        ok = torch.isfinite(kap) & (kap > 0)
        spent = 2 * n
        if bool(ok.any()):
            em_ = curv_room(kap[ok], slope[ok], self.top - e0[ok], 1.0)
            go = em_ >= CURV_MIN_ROOM
            if bool(go.any()):
                k_ = ok.nonzero().flatten()[go]
                eps, _ = thermal_eps(torch.full((int(go.sum()),), float(c['d'])), em_[go], generator=self.gen)
                r2 = torch.sqrt(2 * eps / kap[k_]).clamp(max=CURV_CAP * self.r_th * c['r_hi'])
                self.add(a[k_] + r2[:, None] * u[k_])
                spent += int(go.sum())
        return spent

    def latent_step(self, a, drift):
        c = self.c
        n = a.shape[0]
        b = c['b_lo'] * (c['b_hi'] / c['b_lo']) ** torch.rand(n, dtype=DT, generator=self.gen)
        with torch.no_grad():
            z, ctx = latent_ctx(self.model, a)
        zn = torch.sqrt(1 - b ** 2)[:, None] * z + b[:, None] * torch.randn(n, c['d'], dtype=DT, generator=self.gen)
        if drift:   # grad_z log w at the parent's latent, through decode (log q by the model's own density)
            zz = z.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                x = decode(self.model, zz, ctx)
                lq = (self.model.comp_logp(x)[0][torch.arange(n), ctx] if ctx is not None   # GMM: the frame's own
                      else self.model.log_q(x))                                              # component density
                lw = -self.L.energy(x) - lq
                g, = torch.autograd.grad(lw.sum(), zz)
            dr = 0.5 * (b ** 2)[:, None] * g
            nr = dr.norm(dim=1, keepdim=True)
            zn = zn + dr * (3.0 / nr.clamp_min(3.0))
        with torch.no_grad():
            return decode(self.model, zn, ctx)

    def drift_step(self, a):
        c = self.c
        gr = self.L.grad_log_r(a)
        x = a.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            gq, = torch.autograd.grad(self.model.log_q(x).sum(), x)
        with torch.no_grad():
            xs = self.model.sample(c['n_qs'], self.gen)
            S = torch.cov(xs.T)
            st = c['eta'] * (gr - gq) @ S
            nr = st.norm(dim=1, keepdim=True)
            cap = self.r_th * c['r_hi']
            return a + st * (cap / nr.clamp_min(cap))

    def _cov_q(self):
        with torch.no_grad():
            xs = self.model.sample(self.c['n_qs'], self.gen)
            S = torch.cov(xs.T)
            ev, V = torch.linalg.eigh(0.5 * (S + S.T))
            return S, V @ torch.diag(ev.clamp_min(1e-12).sqrt()) @ V.T

    def _cap(self, a, st):
        cap = self.r_th * self.c['r_hi']
        nr = st.norm(dim=1, keepdim=True)
        return a + st * (cap / nr.clamp_min(cap))

    def lang_step(self, a):
        """Langevin with a store bias: x' = x + eta S (grad log R - lam grad log q) + sqrt(2 eta) S^1/2 xi, S = q's
        covariance. lam 0: unadjusted Langevin on R; lam > 0: bias potential lam kT log q_store (the well-tempered
        metadynamics form, store density -> p at temperature (1 + lam) T at stationarity)."""
        c = self.c
        gr = self.L.grad_log_r(a)
        x = a.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            gq, = torch.autograd.grad(self.model.log_q(x).sum(), x)
        S, Sh = self._cov_q()
        with torch.no_grad():
            st = c['eta'] * (gr - c['lam'] * gq) @ S
            st = st + math.sqrt(2 * c['eta']) * torch.randn(a.shape, dtype=DT, generator=self.gen) @ Sh
            return self._cap(a, st)

    def mala_step(self, pi, a):
        """MALA (Roberts & Tweedie 1996) on pi = R / q^lam: the lang proposal, then a Metropolis-Hastings test with both
        proposal densities, which removes the discrete-step heating of the unadjusted step (eta = 0.5 is the critical
        step for lang). The child's force comes with its energy call, so the reverse density costs nothing. Every proposal
        is stored and paid; only accepted ones become parents. Returns the children."""
        c = self.c
        S, Sh = self._cov_q()
        Si = torch.linalg.inv(S)

        def g_and_lp(x):
            """(proposal drift, log target): drift = grad log target + kappa (grad log R - grad log q), so kappa > 0
            leans the proposal along the score mismatch while the Metropolis test keeps the target R / q^lam."""
            xx = x.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                lr = -self.L.energy(xx)
                lq = self.model.log_q(xx)
                gR, = torch.autograd.grad(lr.sum(), xx, retain_graph=True)
                gq, = torch.autograd.grad(lq.sum(), xx)
            lp = (lr - c['lam'] * lq).detach()
            return gR - c['lam'] * gq + c['kappa'] * (gR - gq), lp
        g0, lp0 = g_and_lp(a)
        with torch.no_grad():
            m0 = a + c['eta'] * g0 @ S
            x1 = self._cap(a, (m0 - a) + math.sqrt(2 * c['eta']) * torch.randn(a.shape, dtype=DT, generator=self.gen) @ Sh)
        e1 = self.add(x1)
        n0 = self.X.shape[0] - x1.shape[0]
        g1, lp1 = g_and_lp(x1)
        with torch.no_grad():
            m1 = x1 + c['eta'] * g1 @ S
            fwd = -((x1 - m0) @ Si * (x1 - m0)).sum(1) / (4 * c['eta'])
            bwd = -((a - m1) @ Si * (a - m1)).sum(1) / (4 * c['eta'])
            la = lp1 - lp0 + bwd - fwd
            la = torch.where(torch.isfinite(e1) & (e1 <= self.top), la, torch.full_like(la, -math.inf))
            acc = torch.log(torch.rand(x1.shape[0], dtype=DT, generator=self.gen)) < la
        self.no_parent[n0:] = ~acc
        self.n_acc = getattr(self, 'n_acc', 0) + int(acc.sum())
        return x1

    def svgd_step(self, a):
        """SVGD direction against the store's in-window rows as particles (Liu & Wang 2016), kernel-normalised: phi(x) =
        sum_j k_j [grad log R(x_j) + grad_{x_j} log k(x_j, x)] / sum_j k_j (in place of SVGD's 1/n mean; was mean_j
        [k(x_j, x) grad log R(x_j) + grad_{x_j} k(x_j, x)], RBF kernel, median-heuristic bandwidth in q-whitened
        coordinates; the child is the parent moved by eta S phi (stored rows never move). Scores at store rows come with
        their energies (forces), so no extra calls."""
        c = self.c
        el = self.eligible()
        Xs = self.X[el]
        S, Sh = self._cov_q()
        Wi = torch.linalg.inv(Sh)
        with torch.no_grad():
            Zs, Za = Xs @ Wi, a @ Wi
            D2 = torch.cdist(Za, Zs) ** 2                                       # [n_parents, n_store]
            h = (torch.median(torch.cdist(Zs, Zs) ** 2) / math.log(Xs.shape[0] + 1)).clamp_min(1e-6)
            K = torch.exp(-D2 / h)
            gs = self.L.grad_log_r(Xs)                                          # store rows' scores (forces)
            nk = K.sum(1, keepdim=True).clamp_min(1e-12)   # kernel-normalised (the store rows are fixed, so the plain
            # 1/n average over ~1,000 mostly far rows shrinks phi to nothing; normalising by the kernel mass keeps
            # SVGD's direction at the scale of the local score)
            att = K @ gs / nk
            rep = (2.0 / h) * (K[:, :, None] * (Za[:, None, :] - Zs[None])).sum(1) / nk   # whitened coords
            phi = att + rep @ Wi.T                                              # back to x-space gradient units
            return self._cap(a, c['eta'] * phi @ S)

    def hess_step(self, a):
        """Oracle: a draw from the parent's local quadratic, centred at its Newton point x0 - H^-1 grad E (exact on a
        harmonic basin, independent of the parent), eigenvalues floored at 0.1 x the softest true curvature."""
        out = []
        fl = 0.1 / float(self.L.s.max()) ** 2
        G = -self.L.grad_log_r(a)
        for x0, g in zip(a, G):
            H = self.L.hessian(x0)
            ev, V = torch.linalg.eigh(0.5 * (H + H.T))
            ev = ev.clamp_min(fl)
            step = -V @ ((V.T @ g) / ev)
            out.append(x0 + step + V @ (torch.randn(a.shape[1], dtype=DT, generator=self.gen) / ev.sqrt()))
        return torch.stack(out)

    def spend(self, k):
        """Spend about k calls on children by the step type; returns calls spent (>= 1)."""
        s = self.c['step']
        if s == 'curv':
            rays = max(1, -(-k // 3))
            return self.kick_curv(self.parents(rays))
        if s == 'exact':
            self.add(self.L.sample(k, self.gen)[0])
            return k
        if s == 'qdraw':
            self.add(self.model.sample(k, self.gen))
            return k
        pi = self.parents(k)
        a = self.X[pi]
        if s == 'mala':
            self.mala_step(pi, a)
            return k
        x = {'iso': lambda: self.kick_iso(a), 'pcn': lambda: self.latent_step(a, False),
             'pcnl': lambda: self.latent_step(a, True), 'drift': lambda: self.drift_step(a),
             'lang': lambda: self.lang_step(a), 'svgd': lambda: self.svgd_step(a),
             'hess': lambda: self.hess_step(a)}[s]()
        n0 = self.X.shape[0]
        e = self.add(x)
        if s in ('pcn', 'pcnl') and self.c['mh']:   # Metropolis on w = R / q: pCN keeps q, so accepting with
            # min(1, w' / w) targets q w = R; every proposal is stored (one call each), only accepted ones become parents
            with torch.no_grad():
                lw_new = -e - self.model.log_q(x)
                lw_old = -self.E[pi] - self.model.log_q(a)
            acc = torch.log(torch.rand(k, dtype=DT, generator=self.gen)) < (lw_new - lw_old)
            self.no_parent[n0:] = ~acc
            self.n_acc = getattr(self, 'n_acc', 0) + int(acc.sum())
        return k

    # ------------------------------------------------------------------ fit and read
    def refit(self, steps):
        if self.c['fit'] == 'mle':   # owner 2026-12-16: q is a maximum-likelihood density model of the store's
            # in-window rows only (no energies, no on-policy rows): it says where the store already is
            ok = torch.isfinite(self.E) & (self.E <= self.top) & ~self.fwd_row
            self.opt, loss = fit(self.model, self.X[ok], None, steps, self.gen, lr=self.c['lr'], opt=self.opt)
            return loss
        # stored children above the window are stored undrawn (as production); on-policy rows are always trained on,
        # energies above floor + clip log-compressed (C + log(1 + E - C): still rising, so q is pushed off high ground;
        # a flat clip made a plateau that the log-variance fit filled)
        ok = torch.isfinite(self.E) & ((self.E <= self.top) | self.fwd_row)
        C = self.L.e_floor + self.c['clip']
        e = self.E[ok]
        lr_ = -torch.where(e > C, C + torch.log1p((e - C).clamp_min(0)), e)
        kw = {}
        if self.c['fit'] in ('tbs', 'tbsw'):   # plus score matching on the rows' forces (free with their energies), on rows
            # below the compression; 'tbsw' measures the score error in q's own spread per direction (S^1/2), so the
            # stiff directions (largest forces) do not dominate the loss
            kw = dict(grad_r=self.L.grad_log_r(self.X[ok]), score_mask=e <= C, score_w=self.c['score_w'],
                      metric=self._cov_q()[1] if self.c['fit'] == 'tbsw' else None)
        self.opt, loss = fit(self.model, self.X[ok], lr_, steps, self.gen, lr=self.c['lr'], opt=self.opt, **kw)
        return loss

    @torch.no_grad()
    def read(self, loss):
        c = self.c
        lq = self.model.log_q(self.xe)
        kl = float((self.lpe - lq).mean())
        n = self.X.shape[0]
        # store coverage of WINDOWED p, model-free, from the in-window kicked rows (on-policy rows are the same count in
        # every arm; above-window rows are waste), against an exact in-window store of the same size. Recall at the
        # reference's own radii, so a store narrower than p cannot score above 1 by crowding the core:
        #   cov90 = d90(store) / d90(exact): the 90th percentile of whitened truth-to-nearest-row distance (1 = exact,
        #           higher = worse; dominated by the worst-covered tenth)
        #   cov_tail = share of the windowed tail (top energy quarter) within r_t / exact share, r_t = the exact
        #           store's median tail distance (exact = 1 by construction; NaN if the exact store hits < 30)
        kid = (~self.fwd_row) & torch.isfinite(self.E) & (self.E <= self.top)
        kid[0] = False
        Xk = self.X[kid]
        m = max(Xk.shape[0], 1)
        ew = self.xw @ self.W
        dn = torch.cdist(ew, Xk @ self.W).min(1).values if Xk.shape[0] else torch.full((ew.shape[0],), float('inf'))
        pn = torch.cdist(ew, self.pool[:m] @ self.W).min(1).values
        cov90 = float(torch.quantile(dn, 0.9) / torch.quantile(pn, 0.9))
        rt = pn[self.tail].median()
        hp = int((pn[self.tail] <= rt).sum())
        cov_tail = float((dn[self.tail] <= rt).double().mean() / (pn[self.tail] <= rt).double().mean()) if hp >= 30 \
            else float('nan')
        cov = float((dn <= pn.median()).double().mean() / 0.5)
        island = float((dn <= self.r_abs).double().mean()) / self.isl_ref          # 1 = a full-budget exact store
        island_t = float((dn[self.tail] <= self.r_abs_t).double().mean()) / self.isl_ref_t
        island_g = float((dn[self.gap] <= self.r_abs_g).double().mean()) / self.isl_ref_g
        rg = pn[self.ng].median()
        hg = int((pn[self.ng] <= rg).sum())
        cov_ng = float((dn[self.ng] <= rg).double().mean() / (pn[self.ng] <= rg).double().mean()) if hg >= 30 \
            else float('nan')
        xs = self.model.sample(c['n_qs'], self.gen)
        es = self.L.energy(xs)
        rec = dict(calls=self.calls, calls_fwd=self.calls_fwd, rows=n, kept=int(Xk.shape[0]), acc=getattr(self, 'n_acc', None), kl=kl, cov=cov, cov90=cov90, cov_tail=cov_tail, cov_ng=cov_ng, island=island, island_t=island_t, island_g=island_g, waste=self.wasted / max(self.calls, 1),
                   qwin=float((es <= self.top).double().mean()), pwin=self.pwin, loss=loss)
        if self.p_lobe is not None:
            rec['q_lobe'] = float(self.in_lobe(xs).double().mean())
            rec['p_lobe'] = self.p_lobe
            rec['rows_lobe'] = int(self.in_lobe(Xk).sum())
        self.recs.append(rec)
        return rec

    def run(self):
        c = self.c
        t0 = time.time()
        # round 0, every arm alike: 'min' n0 iso kicks from the minimum; 'half' init_n exact in-window draws on one side
        # of the softest axis (u0 < 0); 'narrow' init_n exact in-window draws shrunk to 0.6 about the minimum. The
        # starting rows count against the budget.
        if c['init'] == 'min':
            self.add(self.kick_iso(self.X[torch.zeros(c['n0'], dtype=torch.long)]))
        else:
            ig = torch.Generator().manual_seed(3_000 + c['seed'])
            xs, _ = self.L.sample(40 * c['init_n'], ig)
            if c['init'] == 'half':
                xs = xs[self.L.to_u(xs)[:, 0] < 0]
            else:
                xs = 0.6 * xs
            xs = xs[self.L.energy(xs) <= self.top][:c['init_n']]
            self.add(xs)
        self.model = make(c['model'], c['d'], c['seed'], self.X[torch.isfinite(self.E) & (self.E <= self.top)],
                          layers=c['layers'], hidden=c['hidden'], K=c['K'])
        loss = self.refit(c['fit0'])
        self.read(loss)
        rounds = -(-(c['budget'] - self.calls) // c['round'])
        for _ in range(rounds):   # a fixed round count for every arm (curv's rays may spend a few calls less)
            if c['fwd'] > 0 and c['fit'] != 'mle':   # on-policy draws, as TB's forward rollouts: same count in every arm, own call count
                self.add(self.model.sample(c['fwd'], self.gen), fwd=True)
            self.spend(max(1, min(c['round'], c['budget'] - self.calls)))
            loss = self.refit(c['fit_steps'])
            self.read(loss)
        thr = lambda t: next((r['calls'] for r in self.recs if r['kl'] <= t), None)
        isl = lambda t: next((r['calls'] for r in self.recs if r['island'] >= t and r['island_t'] >= t), None)
        summ = dict(cfg=c, final=self.recs[-1], calls_kl1=thr(1.0), calls_kl03=thr(0.3), calls_island05=isl(0.5),
                    calls_island08=isl(0.8), wall_s=round(time.time() - t0, 1),
                    log_z=self.L.log_z, e_floor=self.L.e_floor)
        if c['out']:
            os.makedirs(os.path.dirname(c['out']) or '.', exist_ok=True)
            with open(c['out'], 'w', newline='\n') as f:
                for r in self.recs:
                    f.write(json.dumps(r) + '\n')
                f.write(json.dumps({'summary': summ}) + '\n')
        return summ


def main():
    ap = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        ap.add_argument('--' + k, type=type(v) if not isinstance(v, bool) else int, default=v)
    a = vars(ap.parse_args())
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 3)))
    s = Fill(a).run()
    print(json.dumps({k: s[k] for k in ('final', 'calls_kl1', 'calls_kl03', 'wall_s')}))


if __name__ == '__main__':
    main()
