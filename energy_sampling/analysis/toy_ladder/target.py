"""The toy ladder's target: a per-condition mixture of Gaussians on [-1, 1]^N with an exact log Z(c).

    log R(x | c) = b(c) + log sum_m w_m(c) prod_d n_d(x_d; mu_md(c), sigma)

n_d is the normal density restricted to [-1, 1] on a bounded row ('b') and the wrapped normal of period 2 on a
circular row ('c'); the flow's rows live on the same chart (models/spline_flow.py: bounded rows on the closed [-1, 1],
wrapped rows folded onto [-1, 1) with period 2). So

    log Z(c) = b(c) + log sum_m w_m(c) prod_{d bounded} [Phi((1 - mu_md)/sigma) - Phi((-1 - mu_md)/sigma)]

exactly (a wrapped normal integrates to 1 over a period), each mode's mass under p is its term's share, and exact
samples come from picking a mode and then a truncated (inverse-CDF) or wrapped normal per row.

mu_md(c), log w_m(c) and the level b(c) are smooth random functions of c in R^{d_c}: random Fourier features
phi(c) = sqrt(2/K) cos(c W + u), W ~ N(0, smooth^2), times fixed Gaussian weights. `smooth` is the condition-smoothness
dial (the features' frequency), `mode_amp` how far a mode centre moves over the condition range, `weight_spread` how
unequal the mode weights are, `level_amp` the spread of log Z(c) across conditions (nats). Conditions are drawn
uniform on [-1, 1]^{d_c}. All arithmetic is float64.

rot (all rows circular): each basin's axes are turned by its own random rotation R_m, so a stretched basin (aniso) lies
at an angle to the chart's rows: n_m(x) = N(R_m^T wrap(x - mu_m); 0, diag(sig_m^2)), nearest periodic image only
(exact to far below float64 resolution while the widest basin width is << the period 2). An autoregressive flow then
has to shift each conditional with the earlier rows. log Z is unchanged (every basin integrates to 1 on the torus).
offsets() and sig_of() then speak in the basin's own frame (R_m^T d, the axis widths), so whitened offsets d / sig
mean the same thing with or without rotation."""
import math

import torch

_LOG2PI = math.log(2.0 * math.pi)


def _wrap(u):
    return u - 2.0 * torch.round(u / 2.0)


class MixtureTarget:
    def __init__(self, N=1, kinds='b', d_c=1, M=1, sigma=0.15, smooth=1.0, mode_amp=0.6, weight_spread=0.0,
                 level_amp=2.0, n_feat=16, seed=0, device='cpu', aniso=1.0, rot=0):
        kinds = kinds * N if len(kinds) == 1 else kinds
        if len(kinds) != N or set(kinds) - {'b', 'c'}:
            raise ValueError(f"kinds {kinds!r}: one of 'b' (bounded) or 'c' (circular) per row, N = {N}")
        self.N, self.kinds, self.d_c, self.M, self.sigma = N, kinds, d_c, M, float(sigma)
        self.dev = torch.device(device)
        dd = dict(dtype=torch.float64, device=self.dev)
        g = torch.Generator().manual_seed(int(seed))
        rn = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64).to(self.dev)
        ru = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64).to(self.dev)
        self.K = n_feat
        self.W = rn(d_c, n_feat) * float(smooth)
        self.u = ru(n_feat) * 2 * math.pi
        self.circ = torch.tensor([k == 'c' for k in kinds], device=self.dev)
        # mode centres: a base point plus mode_amp x a random-feature function of c
        self.base = ru(M, N) * 2 - 1
        self.A = rn(n_feat, M, N) * float(mode_amp)
        self.B = rn(n_feat, M) * float(weight_spread)
        self.L = rn(n_feat) * float(level_amp)
        # per-mode, per-row widths sig [M, N]: sigma everywhere (aniso 1), or stretched basins (aniso r > 1): in each
        # mode a random half of the rows (rounded down) are soft, sigma x sqrt(r), the rest stiff, sigma / sqrt(r)
        # (stiff/soft width ratio r; the geometric-mean width stays sigma for even N). Axis-aligned. Drawn from its own
        # generator so aniso 1 leaves every other random draw of the target unchanged.
        self.aniso = float(aniso)
        self.sig = torch.full((M, N), self.sigma, **dd)
        if self.aniso != 1.0:
            ga = torch.Generator().manual_seed(int(seed) + 7777)
            for m in range(M):
                soft = torch.randperm(N, generator=ga)[: N // 2]
                row = torch.full((N,), self.sigma / math.sqrt(self.aniso), dtype=torch.float64)
                row[soft] = self.sigma * math.sqrt(self.aniso)
                self.sig[m] = row.to(self.dev)
        self.rot = bool(rot)
        if self.rot:
            if not all(k == 'c' for k in kinds):
                raise ValueError("rot needs every row circular (kinds 'c' * N)")
            if float(self.sig.max()) > 0.2:
                raise ValueError("rot keeps the nearest periodic image only: basin widths must stay <= 0.2")
            gr = torch.Generator().manual_seed(int(seed) + 9999)
            q, r = torch.linalg.qr(torch.randn(M, N, N, generator=gr, dtype=torch.float64))
            self.R = (q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))[:, None, :]).to(self.dev)   # [M, N, N]
        # images of a wrapped normal: enough that the truncation is far below float64 resolution
        n_img = int(math.ceil(8.0 * float(self.sig.max()) / 2.0)) + 1
        self.img = torch.arange(-n_img, n_img + 1, **dd) * 2.0

    # ---------------------------------------------------------------- condition functions
    def phi(self, c):
        return math.sqrt(2.0 / self.K) * torch.cos(c.to(torch.float64) @ self.W + self.u)

    def mu(self, c):
        """[n, M, N] mode centres: wrapped on circular rows, 0.75 tanh(.) inside the box on bounded rows."""
        g = self.base + torch.einsum('nk,kmd->nmd', self.phi(c), self.A)
        return torch.where(self.circ, _wrap(g), 0.75 * torch.tanh(g))

    def log_w(self, c):
        return torch.log_softmax(self.phi(c) @ self.B, -1)

    def level(self, c):
        return self.phi(c) @ self.L

    def sample_conditions(self, n, seed):
        g = torch.Generator().manual_seed(int(seed))
        return (torch.rand(n, self.d_c, generator=g, dtype=torch.float64) * 2 - 1).to(self.dev)

    # ---------------------------------------------------------------- densities
    def _log_box_mass(self, mu):
        """[n, M] log of each mode's mass inside the box (sum over bounded rows; circular rows give 0)."""
        s = self.sig
        m = torch.special.ndtr((1 - mu) / s) - torch.special.ndtr((-1 - mu) / s)
        return torch.where(self.circ, torch.zeros_like(m), torch.log(m)).sum(-1)

    def _log_comp(self, x, mu):
        """[n, M] log prod_d n_d(x_d; mu_md, sigma) (the per-mode density on the chart, not renormalised)."""
        s = self.sig                                                        # [M, N]
        d = x.to(torch.float64)[:, None, :] - mu                           # [n, M, N]
        if self.rot:   # basin frame y = R_m^T wrap(d), nearest image
            y = torch.einsum('nmd,mde->nme', _wrap(d), self.R)
            return (-0.5 * (y / s) ** 2 - torch.log(s) - 0.5 * _LOG2PI).sum(-1)
        lin = -0.5 * (d / s) ** 2 - torch.log(s) - 0.5 * _LOG2PI
        dw = _wrap(d)[..., None] + self.img                                 # [n, M, N, images]
        circ = torch.logsumexp(-0.5 * (dw / s[..., None]) ** 2, -1) - torch.log(s) - 0.5 * _LOG2PI
        return torch.where(self.circ, circ, lin).sum(-1)

    def log_r(self, x, c):
        """[n] log R(x | c)."""
        return self.level(c) + torch.logsumexp(self.log_w(c) + self._log_comp(x, self.mu(c)), -1)

    def log_z(self, c):
        """[n] exact log Z(c)."""
        return self.level(c) + torch.logsumexp(self.log_w(c) + self._log_box_mass(self.mu(c)), -1)

    def mode_mass(self, c):
        """[n, M] each mode's mass under p(. | c)."""
        return torch.softmax(self.log_w(c) + self._log_box_mass(self.mu(c)), -1)

    def resp(self, x, c):
        """[n, M] each mode's responsibility for x (p(m | x, c)): the soft assignment mode masses are read with."""
        return torch.softmax(self.log_w(c) + self._log_comp(x, self.mu(c)), -1)

    @torch.no_grad()
    def sample(self, c, gen=None, modes=None):
        """One exact draw per row of c: (x [n, N], mode index [n]). modes [n] (long): draw row i from mode modes[i]
        (exact within the mode, i.e. the target restricted to that mode) instead of picking the mode by its mass."""
        n = c.shape[0]
        mu = self.mu(c)
        m = torch.multinomial(self.mode_mass(c), 1, generator=gen).squeeze(-1) if modes is None else modes
        mu = mu[torch.arange(n, device=self.dev), m]                       # [n, N]
        s = self.sig[m]                                                     # [n, N]
        z = torch.randn(n, self.N, dtype=torch.float64, generator=gen, device=self.dev)
        lo, hi = torch.special.ndtr((-1 - mu) / s), torch.special.ndtr((1 - mu) / s)
        uu = lo + (hi - lo) * torch.rand(n, self.N, dtype=torch.float64, generator=gen, device=self.dev)
        box = (mu + s * torch.special.ndtri(uu.clamp(1e-300, 1 - 1e-16))).clamp(-1.0, 1.0)
        if self.rot:
            return _wrap(mu + torch.einsum('nde,ne->nd', self.R[m], s * z)), m
        x = torch.where(self.circ, _wrap(mu + s * z), box)
        return x, m

    def sig_of(self, modes):
        """[n, N] the per-row widths of modes [n]."""
        return self.sig[modes]

    def kick(self, x, scale, gen=None):
        """x plus N(0, scale^2) per row: wrapped on circular rows, reflected at the walls on bounded rows."""
        return self.fold(x + scale * torch.randn(x.shape, dtype=x.dtype, generator=gen, device=x.device))

    def kick_radius(self, x, radius, gen=None):
        """x moved by radius [n] along a uniform random direction in R^N, then folded onto the chart like kick()."""
        d = torch.randn(x.shape, dtype=x.dtype, generator=gen, device=x.device)
        d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return self.fold(x + radius.to(x.dtype)[:, None] * d)

    def fold(self, y):
        """Points off the chart folded back onto it: wrapped on circular rows, reflected at the walls on bounded rows."""
        t = torch.remainder(y + 1.0, 4.0)                                    # reflection = a fold of period 4
        refl = torch.where(t > 2.0, 4.0 - t, t) - 1.0
        return torch.where(self.circ, _wrap(y), refl.clamp(-1.0, 1.0))

    def offsets(self, x, c, modes):
        """[n, N] x minus the centre of mode modes[i] of condition c[i], per row (wrapped on circular rows); with rot,
        in the basin's own frame (R_m^T d)."""
        mu = self.mu(c)[torch.arange(x.shape[0], device=self.dev), modes]
        d = x.to(torch.float64) - mu
        if self.rot:   # the basin's own frame
            return torch.einsum('nd,nde->ne', _wrap(d), self.R[modes])
        return torch.where(self.circ, _wrap(d), d)
