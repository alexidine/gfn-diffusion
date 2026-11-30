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
