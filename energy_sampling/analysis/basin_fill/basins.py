"""Single-basin landscapes with exact log Z and exact draws, for testing basin-filling kernels (owner 2026-12-16: "see
how well a model informed kernel fills various funky basin shapes").

Generative form, every map with unit Jacobian so densities stay exact:
  z_i ~ exp(-V_i(z_i)) per axis (harmonic, log-cosh softened, or harmonic plus a one-sided exponential wall);
  optional banana shear on the two softest axes, u_a = z_a + b z_s^2 (s = softest, a = next; minimum stays at 0);
  optional side lobe: a second copy shifted along the softest axis and raised by dE (a mixture);
  x = R u, R a random rotation (seeded). Energies in kT; the main basin's minimum is at x = 0 (not the funnel's: its
folded normaliser puts the energy minimum deep in the neck, so its window floor is set from p, see e_floor).
Funnel (Neal): z_0 ~ N(0, 1.5^2) on the softest axis, the others N(0, (s_i e^{z_0 / 2})^2), the conditional normaliser
folded into the energy, so p is exact and hierarchical.

Shapes (widths log-spaced over d axes, softest 1, stiffest 1 / sqrt(ratio): ratio = stiff/soft curvature):
  iso      every axis harmonic at the geometric-mean width (same volume as aniso)
  aniso    harmonic, log-spaced widths
  banana   aniso plus the shear (b = 1.5 s_a / s_s^2)
  crystal  aniso; the 2 stiffest axes walled (+1.5 sd, length 0.3 sd); the middle third softened (log-cosh, a = 2: 0.76
           of harmonic at 3 sd); banana shear b = 1.0 s_a / s_s^2. [ASSUMPTION: a stand-in for the measured crystal
           basin traits in docs/design/store_walker_selection.md section 6, not fitted to them]
  lobe     crystal plus a side lobe 5 sd along the softest axis, raised 1 kT
  funnel   Neal's funnel on the softest axis over aniso widths
bend (default 1) scales the banana shear and the funnel's neck spread (by sqrt(bend)): the harsher-shape knob.
"""
import math

import torch

DT = torch.float64
SHAPES = ('iso', 'aniso', 'banana', 'crystal', 'lobe', 'funnel')


def _logcosh(y):
    a = y.abs()
    return a + torch.log1p(torch.exp(-2.0 * a)) - math.log(2.0)


class Axis:
    """One axis' 1-D potential V(z) (kT) at width s, its exact log normaliser and inverse-CDF sampler on a grid."""
    L, NG = 16.0, 40001

    def __init__(self, kind, s, soft_a=2.0, wall_at=1.5, wall_len=0.3):
        self.kind, self.s, self.a, self.w, self.l = kind, float(s), soft_a, wall_at, wall_len
        z = torch.linspace(-self.L * self.s, self.L * self.s, self.NG, dtype=DT)
        v = self.V(z)
        pdf = torch.exp(-(v - v.min()))
        dz = z[1] - z[0]
        cdf = torch.cat([torch.zeros(1, dtype=DT), torch.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * dz, 0)])
        self.log_z = float(torch.log(cdf[-1]) - v.min())
        self._z, self._cdf = z, cdf / cdf[-1]
        self.m2 = float((pdf * z * z).sum() / pdf.sum())   # E[z^2] (grid sum; the shear's centring)

    def V(self, z):
        y = z / self.s
        if self.kind == 'harm':
            return 0.5 * y * y
        if self.kind == 'soft':
            return self.a * self.a * _logcosh(y / self.a)
        if self.kind == 'wall':
            return 0.5 * y * y + torch.exp((y - self.w) / self.l)
        raise ValueError(self.kind)

    def sample(self, n, gen):
        u = torch.rand(n, dtype=DT, generator=gen)
        i = torch.searchsorted(self._cdf, u).clamp(1, self.NG - 1)
        c0, c1 = self._cdf[i - 1], self._cdf[i]
        t = ((u - c0) / (c1 - c0).clamp_min(1e-300)).clamp(0, 1)
        return self._z[i - 1] + t * (self._z[i] - self._z[i - 1])


class Landscape:
    def __init__(self, shape, d=12, seed=0, ratio=40.0, bend=1.0):
        if shape not in SHAPES:
            raise ValueError(f'shape {shape!r}: one of {SHAPES}')
        self.shape, self.d = shape, d
        g = torch.Generator().manual_seed(7_000 + 101 * seed + SHAPES.index(shape))
        s = ratio ** (-0.5 * torch.arange(d, dtype=DT) / max(d - 1, 1))   # s[0] = 1 softest ... stiffest
        if shape == 'iso':
            s = torch.full((d,), float(torch.exp(torch.log(s).mean())), dtype=DT)
        kinds = ['harm'] * d
        if shape in ('crystal', 'lobe'):
            for i in range(d // 3, 2 * d // 3):
                kinds[i] = 'soft'
            kinds[-1] = kinds[-2] = 'wall'
        self.s = s
        self.axes = [Axis(k, float(w)) for k, w in zip(kinds, s)]
        self.shear = None   # (a, s_idx, b)
        if shape == 'banana':
            self.shear = (1, 0, 1.5 * bend * float(s[1]) / float(s[0]) ** 2)
        if shape in ('crystal', 'lobe'):
            self.shear = (1, 0, 1.0 * bend * float(s[1]) / float(s[0]) ** 2)
        self.funnel = shape == 'funnel'
        self.f_sd = 1.5 * bend ** 0.5
        q, _ = torch.linalg.qr(torch.randn(d, d, dtype=DT, generator=g))
        self.R = q
        off = torch.zeros(d, dtype=DT)
        self.comps = [(torch.zeros(d, dtype=DT), 0.0)]   # (offset in u, extra energy)
        if shape == 'lobe':
            off[0] = 5.0 * float(s[0])
            self.comps.append((off, 1.0))
        lz = torch.tensor([self._core_log_z() - de for _, de in self.comps], dtype=DT)
        self.log_z = float(torch.logsumexp(lz, 0))
        self.comp_w = torch.softmax(lz, 0)
        self.e_floor = float(self.energy(torch.zeros(1, d, dtype=DT))[0])
        if self.funnel:   # the folded normaliser makes the neck the energy minimum (far below E(0)); set the floor so the
            # window floor + 10 kT keeps 92% of p, as on the other shapes
            e = self.energy(self.sample(200_000, torch.Generator().manual_seed(11))[0])
            self.e_floor = float(torch.quantile(e, 0.92)) - 10.0

    # ---------------------------------------------------------------- core (one component, in u coordinates)
    def _core_log_z(self):
        if self.funnel:
            return 0.5 * self.d * math.log(2 * math.pi) + math.log(self.f_sd) + float(torch.log(self.s[1:]).sum())
        return sum(a.log_z for a in self.axes)

    def _core_energy(self, u):
        if self.funnel:
            z0 = u[:, 0]
            e = 0.5 * (z0 / self.f_sd) ** 2
            sig = self.s[1:] * torch.exp(0.5 * z0)[:, None]
            return e + (0.5 * (u[:, 1:] / sig) ** 2 + torch.log(sig / self.s[1:])).sum(1)
        z = u
        if self.shear is not None:
            a, si, b = self.shear
            z = u.clone()
            z[:, a] = u[:, a] - b * u[:, si] ** 2
        return sum(ax.V(z[:, i]) for i, ax in enumerate(self.axes))

    def _core_sample(self, n, gen):
        if self.funnel:
            z0 = self.f_sd * torch.randn(n, dtype=DT, generator=gen)
            rest = torch.randn(n, self.d - 1, dtype=DT, generator=gen) * self.s[1:] * torch.exp(0.5 * z0)[:, None]
            return torch.cat([z0[:, None], rest], 1)
        z = torch.stack([ax.sample(n, gen) for ax in self.axes], 1)
        if self.shear is not None:
            a, si, b = self.shear
            z[:, a] = z[:, a] + b * z[:, si] ** 2
        return z

    # ---------------------------------------------------------------- public
    def to_u(self, x):
        return x @ self.R          # u = R^T x  (x = R u)

    def comp_energies(self, x):
        u = self.to_u(x.to(DT))
        return torch.stack([self._core_energy(u - o) + de for o, de in self.comps], 1)

    def energy(self, x):
        """E(x) in kT, [n]."""
        return -torch.logsumexp(-self.comp_energies(x), 1)

    def log_p(self, x):
        return -self.energy(x) - self.log_z

    def grad_log_r(self, x):
        x = x.detach().to(DT).requires_grad_(True)
        with torch.enable_grad():
            g, = torch.autograd.grad((-self.energy(x)).sum(), x)
        return g

    def hessian(self, x0):
        """Exact Hessian of E at one point [d, d] (the oracle kick)."""
        f = lambda y: self.energy(y[None])[0]
        return torch.autograd.functional.hessian(f, x0.to(DT))

    def sample(self, n, gen):
        k = torch.multinomial(self.comp_w, n, replacement=True, generator=gen)
        u = self._core_sample(n, gen)
        offs = torch.stack([o for o, _ in self.comps])
        u = u + offs[k]
        return u @ self.R.T, k

    def lobe_of(self, x):
        """Index of the component whose energy is lowest at x (0 = main basin)."""
        return self.comp_energies(x).argmin(1)
