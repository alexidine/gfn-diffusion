"""Exact-density models q(x) for the basin-fill loop: a RealNVP flow, a Gaussian mixture, and a full-covariance Gaussian
(the Laplace-like contrast). Both expose log_q(x), sample(n), to_latent(x) -> z, from_latent(z) -> x (base N(0, I)), so the latent-space
steps (pCN, pCNL) work on either. Trained by fit(), the log-variance loss Var_rows(log q - log R) over the store rows:
off-policy and normalisation-free, as TB on stored rows (log Z absorbed by the variance)."""
import math

import torch
import torch.nn as nn

DT = torch.float64


class Gauss(nn.Module):
    def __init__(self, d, mu=None, sd=None):
        super().__init__()
        self.d = d
        self.mu = nn.Parameter(torch.zeros(d, dtype=DT) if mu is None else mu.clone().to(DT))
        ls = torch.zeros(d, dtype=DT) if sd is None else torch.log(sd.to(DT))
        self.log_diag = nn.Parameter(ls)
        self.off = nn.Parameter(torch.zeros(d, d, dtype=DT))

    def L(self):
        return torch.tril(self.off, -1) + torch.diag(torch.exp(self.log_diag))

    def to_latent(self, x):
        return torch.linalg.solve_triangular(self.L(), (x - self.mu).T, upper=False).T

    def from_latent(self, z):
        return self.mu + z @ self.L().T

    def log_q(self, x):
        z = self.to_latent(x)
        return -0.5 * (z * z).sum(1) - 0.5 * self.d * math.log(2 * math.pi) - self.log_diag.sum()

    def sample(self, n, gen):
        return self.from_latent(torch.randn(n, self.d, dtype=DT, generator=gen))


class Coupling(nn.Module):
    def __init__(self, d, mask, hidden):
        super().__init__()
        self.register_buffer('mask', mask)
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 2 * d)).to(DT)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def st(self, xa):
        h = self.net(xa)
        s, t = h.chunk(2, -1)
        s = 2.0 * torch.tanh(s / 2.0)
        return s * (1 - self.mask), t * (1 - self.mask)

    def forward(self, z):          # latent -> data
        s, t = self.st(z * self.mask)
        return z * self.mask + (1 - self.mask) * (z * torch.exp(s) + t), s.sum(1)

    def inverse(self, x):          # data -> latent
        s, t = self.st(x * self.mask)
        return x * self.mask + (1 - self.mask) * ((x - t) * torch.exp(-s)), -s.sum(1)


class Flow(nn.Module):
    """RealNVP: an affine whitening (loc, log scale) then K affine couplings on alternating random half-masks."""

    def __init__(self, d, layers=8, hidden=64, seed=0, mu=None, sd=None):
        super().__init__()
        self.d = d
        g = torch.Generator().manual_seed(9_000 + seed)
        masks = []
        for k in range(layers):
            if k % 2 == 0:
                perm = torch.randperm(d, generator=g)
                m = torch.zeros(d, dtype=DT)
                m[perm[: d // 2]] = 1.0
            else:
                m = 1.0 - masks[-1]
            masks.append(m)
        self.layers = nn.ModuleList([Coupling(d, m, hidden) for m in masks])
        self.loc = nn.Parameter(torch.zeros(d, dtype=DT) if mu is None else mu.clone().to(DT))
        self.log_sc = nn.Parameter(torch.zeros(d, dtype=DT) if sd is None else torch.log(sd.to(DT)))

    def from_latent(self, z):
        x, ld = z, torch.zeros(z.shape[0], dtype=DT)
        for lay in self.layers:
            x, l = lay(x)
            ld = ld + l
        return self.loc + x * torch.exp(self.log_sc), ld + self.log_sc.sum()

    def to_latent_ld(self, x):
        z = (x - self.loc) * torch.exp(-self.log_sc)
        ld = -self.log_sc.sum().expand(x.shape[0]).clone()
        for lay in reversed(self.layers):
            z, l = lay.inverse(z)
            ld = ld + l
        return z, ld

    def to_latent(self, x):
        return self.to_latent_ld(x)[0]

    def log_q(self, x):
        z, ld = self.to_latent_ld(x)
        return -0.5 * (z * z).sum(1) - 0.5 * self.d * math.log(2 * math.pi) + ld

    def sample(self, n, gen):
        with torch.no_grad():
            return self.from_latent(torch.randn(n, self.d, dtype=DT, generator=gen))[0]


class GMM(nn.Module):
    """K full-covariance Gaussians. Its 'latent' is local: a row's frame is its most responsible component's,
    z = L_k^-1 (x - mu_k), decoded with the same component (latent_ctx / decode)."""

    def __init__(self, d, K=4, mu=None, sd=None, seed=0):
        super().__init__()
        self.d, self.K = d, K
        g = torch.Generator().manual_seed(9_500 + seed)
        m0 = torch.zeros(d, dtype=DT) if mu is None else mu.to(DT)
        s0 = torch.full((d,), 0.3, dtype=DT) if sd is None else sd.to(DT)
        self.mu = nn.Parameter(m0 + 0.3 * s0 * torch.randn(K, d, dtype=DT, generator=g))
        self.log_diag = nn.Parameter(torch.log(s0).expand(K, d).clone())
        self.off = nn.Parameter(torch.zeros(K, d, d, dtype=DT))
        self.logit = nn.Parameter(torch.zeros(K, dtype=DT))

    sd_min = 1e-2   # a floor on each component's diagonal scale (MLE on clustered rows must not collapse a component)

    def Ls(self):
        return torch.tril(self.off, -1) + torch.diag_embed(torch.exp(self.log_diag).clamp_min(self.sd_min))

    def comp_logp(self, x):
        L = self.Ls()
        diff = (x[:, None, :] - self.mu[None]).unsqueeze(-1)                       # [n, K, d, 1]
        z = torch.linalg.solve_triangular(L[None].expand(x.shape[0], -1, -1, -1), diff, upper=False).squeeze(-1)
        return (-0.5 * (z * z).sum(-1) - 0.5 * self.d * math.log(2 * math.pi)
                - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)[None]
                + torch.log_softmax(self.logit, 0)[None]), z

    def log_q(self, x):
        return torch.logsumexp(self.comp_logp(x)[0], 1)

    def sample(self, n, gen):
        with torch.no_grad():
            k = torch.multinomial(torch.softmax(self.logit, 0), n, replacement=True, generator=gen)
            return self.mu[k] + (self.Ls()[k] @ torch.randn(n, self.d, 1, dtype=DT, generator=gen)).squeeze(-1)

    def latent_ctx(self, x):
        lp, z = self.comp_logp(x)
        k = lp.argmax(1)
        return z[torch.arange(x.shape[0]), k], k

    def decode(self, z, k):
        return self.mu[k] + (self.Ls()[k] @ z.unsqueeze(-1)).squeeze(-1)


def latent_ctx(model, x):
    """(z, ctx) for rows x: a global latent for Gauss / Flow (ctx None), a component-local one for GMM."""
    if isinstance(model, GMM):
        return model.latent_ctx(x)
    return model.to_latent(x), None


def decode(model, z, ctx):
    if isinstance(model, GMM):
        return model.decode(z, ctx)
    out = model.from_latent(z)
    return out[0] if isinstance(out, tuple) else out


def x_of(model, z):
    out = model.from_latent(z)
    return out[0] if isinstance(out, tuple) else out


def make(kind, d, seed, x0, layers=8, hidden=64, K=4):
    """A model centred on the starting rows x0 (their mean; scale from their spread, floored)."""
    mu = x0.mean(0)
    sd = x0.std(0).clamp_min(0.05) if x0.shape[0] > 1 else torch.full((d,), 0.3, dtype=DT)
    if kind == 'gauss':
        return Gauss(d, mu, sd)
    if kind == 'flow':
        return Flow(d, layers=layers, hidden=hidden, seed=seed, mu=mu, sd=sd)
    if kind == 'gmm':
        return GMM(d, K=K, mu=mu, sd=sd, seed=seed)
    raise ValueError(kind)


def fit(model, x, log_r, steps, gen, lr=2e-3, batch=1024, opt=None, grad_r=None, score_mask=None, metric=None,
        score_w=1.0):
    """Fit q to the rows. log_r given: the log-variance fit of log q to log R (TB-like). log_r None: maximum
    likelihood on the rows (q = a density model of the store, no energies). grad_r given (with log_r): add score
    matching, score_w x mean over rows (score_mask) of |(grad log q - grad log R) M|^2, M = metric ([d, d]; None = I).
    Returns the optimizer (kept across rounds) and the last loss."""
    opt = opt or torch.optim.Adam(model.parameters(), lr=lr)
    n = x.shape[0]
    loss = None
    for _ in range(steps):
        i = torch.randint(0, n, (min(batch, n),), generator=gen) if n > batch else torch.arange(n)
        if log_r is None:
            loss = -model.log_q(x[i]).mean()
        elif grad_r is None:
            r = model.log_q(x[i]) - log_r[i]
            loss = ((r - r.mean()) ** 2).mean()
        else:
            xi = x[i].detach().clone().requires_grad_(True)
            lq = model.log_q(xi)
            r = lq - log_r[i]
            loss = ((r - r.mean()) ** 2).mean()
            gq, = torch.autograd.grad(lq.sum(), xi, create_graph=True)
            dif = gq - grad_r[i]
            if metric is not None:
                dif = dif @ metric
            m = score_mask[i] if score_mask is not None else torch.ones_like(r, dtype=torch.bool)
            if bool(m.any()):
                loss = loss + score_w * (dif[m] ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
    return opt, (float(loss.detach()) if loss is not None else None)
