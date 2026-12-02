"""The toy target's exactness (CPU, seconds): log Z(c) against quadrature, exact samples against the density, mode
masses summing to 1, and the kick staying on the chart.

    python -m pytest -q analysis/toy_ladder/test_target.py        (from energy_sampling/)"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from target import MixtureTarget  # noqa: E402


def _grid_log_z(t, c, n=4001):
    """log of the trapezoid integral of R over [-1, 1]^N (N <= 2) at one condition."""
    g = torch.linspace(-1, 1, n, dtype=torch.float64)
    if t.N == 1:
        x = g[:, None]
    else:
        x = torch.cartesian_prod(g, g)
    lr = t.log_r(x, c.expand(x.shape[0], -1))
    w = torch.full((n,), 2.0 / (n - 1), dtype=torch.float64)
    w[0] = w[-1] = 1.0 / (n - 1)
    lw = torch.log(w)
    lw = lw if t.N == 1 else (lw[:, None] + lw[None, :]).reshape(-1)
    return float(torch.logsumexp(lr + lw, 0))


def test_log_z_matches_quadrature():
    for kinds, M, sigma in [('b', 1, 0.15), ('c', 3, 0.4), ('b', 4, 0.6), ('bc', 3, 0.2)]:
        t = MixtureTarget(N=len(kinds), kinds=kinds, d_c=2, M=M, sigma=sigma, weight_spread=1.0, seed=3)
        c = t.sample_conditions(4, seed=1)
        for i in range(4):
            q = _grid_log_z(t, c[i:i + 1], n=4001 if t.N == 1 else 801)
            assert abs(q - float(t.log_z(c[i:i + 1]))) < 1e-4, (kinds, M, sigma, q)


def test_samples_follow_density():
    """Histogram of exact draws against the normalised density, one condition, 1-D box and circle."""
    for kinds in ('b', 'c'):
        t = MixtureTarget(N=1, kinds=kinds, M=3, sigma=0.3, weight_spread=1.0, seed=5)
        c = t.sample_conditions(1, seed=2).expand(200000, -1)
        x, _ = t.sample(c, gen=torch.Generator().manual_seed(0))
        assert x.abs().max() <= 1.0
        h = torch.histc(x[:, 0], bins=40, min=-1, max=1) / x.shape[0]
        mid = torch.linspace(-1 + 1 / 40, 1 - 1 / 40, 40, dtype=torch.float64)[:, None]
        p = torch.exp(t.log_r(mid, c[:40]) - t.log_z(c[:1])) * (2 / 40)
        assert float((h - p).abs().max()) < 4e-3, kinds


def test_mode_mass_and_kick():
    t = MixtureTarget(N=3, kinds='bcb', d_c=3, M=5, sigma=0.2, weight_spread=2.0, seed=0)
    c = t.sample_conditions(64, seed=0)
    assert torch.allclose(t.mode_mass(c).sum(-1), torch.ones(64, dtype=torch.float64))
    x, _ = t.sample(c)
    y = t.kick(x, 0.7)
    assert bool((y.abs() <= 1.0).all())


def test_rotated_basins_match_a_full_covariance_gaussian():
    """rot: each basin is N(mu_m, R_m diag(sig_m^2) R_m^T) on the torus (nearest image). The density equals the full-
    covariance Gaussian mixture near the basins, exact draws whitened in the basin frame have unit variance on every
    axis, log Z is the level plus logsumexp of the weights, and the rotations are proper (det +1, orthogonal)."""
    t = MixtureTarget(N=4, kinds='cccc', d_c=0, M=4, sigma=0.02, aniso=10.0, rot=1, seed=0)
    assert torch.allclose(t.R @ t.R.transpose(1, 2), torch.eye(4, dtype=torch.float64).expand(4, 4, 4), atol=1e-12)
    C = t.sample_conditions(1, seed=1000)
    rep = C.repeat_interleave(20000, 0)
    g = torch.Generator().manual_seed(0)
    x, m = t.sample(rep, gen=g)
    k = t.offsets(x, rep, m) / t.sig_of(m)
    assert torch.allclose(k.var(0), torch.ones(4, dtype=torch.float64), atol=0.05), k.var(0)
    mu, lw = t.mu(C)[0], t.log_w(C)[0]
    comps = [torch.distributions.MultivariateNormal(mu[j], covariance_matrix=t.R[j] @ torch.diag(t.sig[j] ** 2) @ t.R[j].T)
             for j in range(4)]
    xs = x[:500]
    ref = torch.logsumexp(torch.stack([lw[j] + comps[j].log_prob(mu[j] + _wrap_t(xs - mu[j])) for j in range(4)], -1), -1)
    got = t.log_r(xs, rep[:500]) - t.level(rep[:500])
    assert torch.allclose(got, ref, atol=1e-8), (got - ref).abs().max()
    assert torch.allclose(t.log_z(C) - t.level(C), torch.logsumexp(lw, -1, keepdim=True).squeeze(-1), atol=1e-12)
    # the stretched axes are not row-aligned any more: in the chart frame the covariance has off-diagonal terms
    d = _wrap_t(x[m == 0] - mu[0])
    cc = torch.corrcoef(d.T)
    assert (cc - torch.diag(torch.diag(cc))).abs().max() > 0.3, cc


def _wrap_t(u):
    return u - 2.0 * torch.round(u / 2.0)
