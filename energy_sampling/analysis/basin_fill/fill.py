"""Basin-fill loop (owner 2026-12-16): start from one anchor at the basin minimum, fit an exact-density model to the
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
Parents: 'uniform' over in-window store rows, or 'w' with probability proportional to w^gamma (w = R / q now).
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
from model import decode, fit, latent_ctx, make

STEPS = ('iso', 'curv', 'qdraw', 'pcn', 'pcnl', 'drift', 'hess', 'exact')
DEFAULTS = dict(shape='crystal', d=12, seed=0, ratio=40.0, model='gmm', step='pcn', parents='uniform', gamma=0.5,
                budget=1024, round=64, n0=16, fit0=800, fit_steps=500, lr=2e-3, r_lo=0.1, r_hi=3.0, b_lo=0.1, b_hi=0.7,
                eta=0.5, window=10.0, n_eval=4096, n_qs=2048, fwd=64, clip=15.0, layers=4, hidden=32, K=4, out='')


def unit(n, d, gen):
    u = torch.randn(n, d, dtype=DT, generator=gen)
    return u / u.norm(dim=1, keepdim=True)


class Fill:
    def __init__(self, cfg):
        self.c = c = {**DEFAULTS, **cfg}
        if c['step'] not in STEPS:
            raise ValueError(f"step {c['step']!r}: one of {STEPS}")
        if c['parents'] not in ('uniform', 'w'):
            raise ValueError(f"parents {c['parents']!r}: uniform or w")
        self.L = Landscape(c['shape'], c['d'], c['seed'], c['ratio'])
        self.gen = torch.Generator().manual_seed(1_000 + c['seed'])
        eg = torch.Generator().manual_seed(2_000 + c['seed'])      # truth draws: independent of the method's draws
        self.xe, _ = self.L.sample(c['n_eval'], eg)
        self.lpe = self.L.log_p(self.xe)
        self.pool, _ = self.L.sample(c['budget'] + c['n0'] + 4 * c['round'], eg)   # the equal-size exact store
        C = torch.cov(self.xe.T)
        ev, V = torch.linalg.eigh(C)
        self.W = V @ torch.diag(ev.clamp_min(1e-12) ** -0.5) @ V.T                  # p-whitening
        self.top = self.L.e_floor + c['window']
        self.e_eval = self.L.energy(self.xe)
        self.e_q75 = float(torch.quantile(self.e_eval, 0.75))
        self.pwin = float((self.e_eval <= self.top).double().mean())
        lob = self.L.lobe_of(self.xe)
        self.p_lobe = float((lob == 1).double().mean()) if len(self.L.comps) > 1 else None
        self.calls = 0
        self.calls_fwd = 0
        self.wasted = 0
        x0 = torch.zeros(1, c['d'], dtype=DT)
        self.X, self.E = x0, self.L.energy(x0)
        self.fwd_row = torch.zeros(1, dtype=torch.bool)   # on-policy rows: trained on, never parents
        self.calls_anchor0 = 0                                                       # the starting minimum is given
        self.opt = None
        self.model = None
        self.recs = []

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
        self.X = torch.cat([self.X, x])
        self.E = torch.cat([self.E, torch.where(torch.isfinite(e), e, torch.full_like(e, float('inf')))])
        return e

    def eligible(self):
        return (torch.isfinite(self.E) & (self.E <= self.top) & ~self.fwd_row).nonzero().flatten()

    def parents(self, n):
        el = self.eligible()
        if self.c['parents'] == 'uniform' or self.model is None:
            return el[torch.randint(0, el.numel(), (n,), generator=self.gen)]
        with torch.no_grad():
            lw = -self.E[el] - self.model.log_q(self.X[el])
        pr = torch.softmax(self.c['gamma'] * lw, 0)
        return el[torch.multinomial(pr, n, replacement=True, generator=self.gen)]

    # ------------------------------------------------------------------ steps
    def kick_iso(self, a):
        c = self.c
        r = c['r_lo'] * (c['r_hi'] / c['r_lo']) ** torch.rand(a.shape[0], dtype=DT, generator=self.gen)
        return a + r[:, None] * unit(a.shape[0], c['d'], self.gen)

    def kick_curv(self, idx):
        """Rays from parents idx; returns the number of calls spent (children added inside)."""
        c = self.c
        a, e0 = self.X[idx], self.E[idx]
        n = a.shape[0]
        r = c['r_lo'] * (c['r_hi'] / c['r_lo']) ** torch.rand(n, dtype=DT, generator=self.gen)
        u = unit(n, c['d'], self.gen)
        xp, xm = a + r[:, None] * u, a - r[:, None] * u
        ep, em = self.add(xp), self.add(xm)
        kap = (ep + em - 2 * e0) / r ** 2
        ok = torch.isfinite(kap) & (kap > 0)
        spent = 2 * n
        if bool(ok.any()):
            room = (self.top - e0[ok]).clamp_min(0)
            # eps ~ chi2_d / 2 truncated to [0, room] by rejection (bounded tries), then sign at random
            eps = torch.full((int(ok.sum()),), float('nan'), dtype=DT)
            for _ in range(50):
                m = torch.isnan(eps)
                if not bool(m.any()):
                    break
                draw = 0.5 * (torch.randn(int(m.sum()), c['d'], dtype=DT, generator=self.gen) ** 2).sum(1)
                fit_ = draw <= room[m]
                tmp = eps[m]
                tmp[fit_] = draw[fit_]
                eps[m] = tmp
            eps = torch.where(torch.isnan(eps), room, eps)
            r2 = torch.sqrt(2 * eps / kap[ok])
            sg = torch.where(torch.rand(r2.shape[0], generator=self.gen) < 0.5, -1.0, 1.0).to(DT)
            self.add(a[ok] + (sg * r2)[:, None] * u[ok])
            spent += int(ok.sum())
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
                lw = -self.L.energy(x) - self.model.log_q(x)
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
            return a + st * (5.0 * float(self.L.s.max()) / nr.clamp_min(5.0 * float(self.L.s.max())))

    def hess_step(self, a):
        out = []
        for x0 in a:
            H = self.L.hessian(x0)
            ev, V = torch.linalg.eigh(0.5 * (H + H.T))
            ev = ev.clamp_min(1e-3 * float(ev.abs().max()))
            out.append(x0 + V @ (torch.randn(a.shape[1], dtype=DT, generator=self.gen) / ev.sqrt()))
        return torch.stack(out)

    def spend(self, k):
        """Spend about k calls on children by the step type; returns calls spent (>= 1)."""
        s = self.c['step']
        if s == 'curv':
            rays = max(1, k // 3)
            return self.kick_curv(self.parents(rays))
        if s == 'exact':
            self.add(self.L.sample(k, self.gen)[0])
            return k
        if s == 'qdraw':
            self.add(self.model.sample(k, self.gen))
            return k
        a = self.X[self.parents(k)]
        x = {'iso': lambda: self.kick_iso(a), 'pcn': lambda: self.latent_step(a, False),
             'pcnl': lambda: self.latent_step(a, True), 'drift': lambda: self.drift_step(a),
             'hess': lambda: self.hess_step(a)}[s]()
        self.add(x)
        return k

    # ------------------------------------------------------------------ fit and read
    def refit(self, steps):
        # stored children above the window are stored undrawn (as production); on-policy rows are always trained on,
        # their energy clipped at floor + clip kT (as the trainer's reward clip), so q is pushed off high ground
        ok = torch.isfinite(self.E) & ((self.E <= self.top) | self.fwd_row)
        lr_ = -self.E[ok].clamp(max=self.L.e_floor + self.c['clip'])
        self.opt, loss = fit(self.model, self.X[ok], lr_, steps, self.gen, lr=self.c['lr'], opt=self.opt)
        return loss

    @torch.no_grad()
    def read(self, loss):
        c = self.c
        lq = self.model.log_q(self.xe)
        kl = float((self.lpe - lq).mean())
        n = self.X.shape[0]
        # store coverage, model-free: the kicked rows only (on-policy rows are the same count in every arm), against an
        # exact-p store of the same size; radius r = the exact store's median p-whitened nearest-row distance, so the
        # exact store covers half the truth draws at r by construction. cov = share within r / exact share (1 = as an
        # exact store); cov_tail the same over truth draws in p's top energy quarter (the thermal shell's outside)
        kid = (~self.fwd_row) & torch.isfinite(self.E)
        kid[0] = False
        Xk = self.X[kid]
        ew = self.xe @ self.W
        dn = torch.cdist(ew, Xk @ self.W).min(1).values
        pn = torch.cdist(ew, self.pool[:max(Xk.shape[0], 1)] @ self.W).min(1).values
        r = pn.median()
        tail = self.e_eval > self.e_q75
        cov = float((dn <= r).double().mean() / (pn <= r).double().mean())
        cov_tail = float((dn[tail] <= r).double().mean() / (pn[tail] <= r).double().mean().clamp_min(1e-9))
        xs = self.model.sample(c['n_qs'], self.gen)
        es = self.L.energy(xs)
        rec = dict(calls=self.calls, calls_fwd=self.calls_fwd, rows=n, kl=kl, cov=cov, cov_tail=cov_tail, waste=self.wasted / max(self.calls, 1),
                   qwin=float((es <= self.top).double().mean()), pwin=self.pwin, loss=loss)
        if self.p_lobe is not None:
            rec['q_lobe'] = float((self.L.lobe_of(xs) == 1).double().mean())
            rec['p_lobe'] = self.p_lobe
            rec['rows_lobe'] = int((self.L.lobe_of(Xk) == 1).sum())
        self.recs.append(rec)
        return rec

    def run(self):
        c = self.c
        t0 = time.time()
        # round 0: n0 iso kicks from the starting minimum (every arm alike), then the first fit
        self.add(self.kick_iso(self.X[torch.zeros(c['n0'], dtype=torch.long)]))
        self.model = make(c['model'], c['d'], c['seed'], self.X[torch.isfinite(self.E) & (self.E <= self.top)],
                          layers=c['layers'], hidden=c['hidden'], K=c['K'])
        loss = self.refit(c['fit0'])
        self.read(loss)
        while self.calls < c['budget']:
            if c['fwd'] > 0:   # on-policy draws, as TB's forward rollouts: same count in every arm, own call count
                self.add(self.model.sample(c['fwd'], self.gen), fwd=True)
            self.spend(min(c['round'], c['budget'] - self.calls))
            loss = self.refit(c['fit_steps'])
            self.read(loss)
        thr = lambda t: next((r['calls'] for r in self.recs if r['kl'] <= t), None)
        summ = dict(cfg=c, final=self.recs[-1], calls_kl1=thr(1.0), calls_kl03=thr(0.3), wall_s=round(time.time() - t0, 1),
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
