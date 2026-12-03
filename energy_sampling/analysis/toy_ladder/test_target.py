"""The toy target's exactness (CPU, seconds): log Z(c) against quadrature, exact samples against the density, mode
masses summing to 1, and the kick staying on the chart.

    python -m pytest -q analysis/toy_ladder/test_target.py        (from energy_sampling/)"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from target import W_MAX, MixtureTarget, hier_layout, line_barrier, line_energy  # noqa: E402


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


SMALL_HIER = dict(majors=2, metas=2, nests=2, w_min=0.02, ratio=(2.0, 4.0), vol=2.0)


def test_hier_log_z_and_draws_match_the_density():
    """The hierarchical landscape (hier) in 2-D on the torus: log Z against a grid integral, and the means of a few
    periodic test functions under exact draws against the same grid (within 5 standard errors)."""
    t = MixtureTarget(N=2, kinds='cc', d_c=0, M=1, seed=4, hier=SMALL_HIER)
    assert t.M == 8 and t.groups['major'].tolist() == [0] * 4 + [1] * 4
    c = torch.zeros(1, 0, dtype=torch.float64)
    assert abs(_grid_log_z(t, c, n=1601) - float(t.log_z(c))) < 1e-5
    g = torch.linspace(-1, 1, 1601, dtype=torch.float64)[:-1]       # periodic grid
    xg = torch.cartesian_prod(g, g)
    pg = torch.softmax(t.log_r(xg, c.expand(xg.shape[0], -1)), 0)
    S = 400000
    x, _ = t.sample(c.expand(S, -1), gen=torch.Generator().manual_seed(1))
    for f in (lambda y: torch.cos(math.pi * y[:, 0]), lambda y: torch.sin(math.pi * y[:, 1]),
              lambda y: torch.cos(math.pi * (y[:, 0] + y[:, 1])), lambda y: torch.sin(2 * math.pi * y[:, 0] - 1.0)):
        fx = f(x)
        se = float(fx.std()) / math.sqrt(S)
        assert abs(float(fx.mean()) - float((pg * f(xg)).sum())) < 5 * se + 1e-6


def test_line_barrier():
    """Two wells: the climb out of the shallower one (also when the pass sits in its half of the path); one well or a
    monotone profile: 0."""
    assert line_barrier(torch.tensor([3.0, 0.0, 2.0, 5.0, 4.0, 4.5, 6.0])) == 1.0
    assert line_barrier(torch.tensor([3.0, 1.0, 0.0, 1.0, 3.0])) == 0.0
    assert line_barrier(torch.arange(5.0)) == 0.0
    assert line_barrier(torch.tensor([0.0, 1.0, 2.0, 9.0, 8.0])) == 1.0   # pass at the shallow end's side


def test_hier_layout_barriers_shapes_and_masses():
    """Default 12-D landscapes (seeds 0 and 11; 11 drew a basin past the width guard before the redraw): 6 x 4 x 3 = 72
    components; in the FINAL mixture every nested component sits behind a straight-path barrier in [0.9 x 0.5, 1] kT
    from its nearest sibling, every metastable basin's heaviest component behind one in [0.9 x 2, 5] kT from its
    nearest sibling basin, majors >= 10 kT apart; widths ascend along a basin's axes with stiff/soft ratio in [8, 30]
    and stay <= W_MAX, nested components share their basin's shape, masses are the weights, the layout is seeded."""
    for seed in (0, 11):
        t = MixtureTarget(N=12, kinds='c' * 12, d_c=0, M=1, seed=seed, hier={})
        assert t.M == 72
        mu, R, s, lw = t.base, t.R, t.sig, t.hier['logw']
        maj, met = t.groups['major'], t.groups['meta']
        bar = lambda i, j: line_barrier(line_energy(mu, R, s, lw, mu[i], mu[j], G=1601))
        heads = {}
        for q in range(int(met.max()) + 1):
            idx = (met == q).nonzero().flatten().tolist()
            assert len(idx) == 3 and len(set(maj[idx].tolist())) == 1
            assert all(torch.equal(R[i], R[idx[0]]) and torch.equal(s[i], s[idx[0]]) for i in idx)
            for i in idx:
                b = min(bar(i, j) for j in idx if j != i)
                assert 0.44 < b < 1.05, (seed, q, i, b)
            heads[q] = idx[int(lw[idx].argmax())]
        for a in range(6):
            hs = [heads[q] for q in heads if int(maj[heads[q]]) == a]
            assert len(hs) == 4
            for h in hs:
                b = min(bar(h, k) for k in hs if k != h)
                assert 1.75 < b < 5.2, (seed, a, h, b)
        assert min(t.hier['barriers']['major']) >= 10.0 and len(t.hier['barriers']['meta']) == 18
        assert len(t.hier['barriers']['nest']) == 48
        r = s[:, -1] / s[:, 0]
        assert bool((s[:, 1:] >= s[:, :-1]).all()) and float(r.min()) >= 8 - 1e-9 and float(r.max()) <= 30 + 1e-9
        assert float(s.max()) <= W_MAX
        c = torch.zeros(1, 0, dtype=torch.float64)
        assert torch.allclose(t.mode_mass(c)[0].log(), lw)
    t2 = MixtureTarget(N=12, kinds='c' * 12, d_c=0, M=1, seed=11, hier={})
    assert torch.equal(t2.base, mu)   # seeded


def test_hier_majors_stay_apart_when_crowded():
    """A crowded 2-D layout (5 majors of wide basins): every pair of components with different major labels sits
    behind a straight-path barrier of at least b_major - 1.5 kT (the check runs between metastable basins' heaviest
    components; a nested component is within ~1 kT of its own)."""
    for seed in range(4):
        L = hier_layout(2, seed=seed, majors=5, metas=3, nests=2, w_min=0.02, ratio=(2.0, 4.0), vol=2.0)
        mu, R, s, lw, maj = L['mu'], L['R'], L['s'], L['logw'], L['major']
        cross = min(line_barrier(line_energy(mu, R, s, lw, mu[i], mu[j], G=1601))
                    for i in range(len(mu)) for j in range(len(mu)) if maj[i] != maj[j])
        assert cross >= 10.0 - 1.5, (seed, cross)
