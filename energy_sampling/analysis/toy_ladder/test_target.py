"""The toy target's exactness (CPU, seconds): log Z(c) against quadrature, exact samples against the density, mode
masses summing to 1, and the kick staying on the chart.

    python -m pytest -q analysis/toy_ladder/test_target.py        (from energy_sampling/)"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from target import W_MAX, MixtureTarget, hier_layout, line_barrier, line_energy, line_energy_batch  # noqa: E402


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


# ---------------------------------------------------------------- condition families (2026-12-11)
H2 = dict(majors=6, metas=4, nests=1)


def _h2(**kw):
    return MixtureTarget(N=12, kinds='c' * 12, d_c=0, M=1, sigma=0.006, hier=H2, **kw)


def _pull_back(t, x, k):
    """y = P_k^T wrap(x - t_k) per row (k [n]): the base-landscape point an operation maps to x."""
    v = _wrap_t(x - t.t_k[k])
    y = torch.empty_like(v)
    for kk in range(t.n_disc):
        s = k == kk
        yk = torch.empty_like(v[s])
        yk[:, t.perm[kk]] = v[s] * t.sgn[kk]
        y[s] = yk
    return y


def test_operations_are_exact_pushforwards():
    """disc_op 'sperm_t', H2 under 4 conditions with no weight shifts: on 2,048 exact draws per condition, log R,
    responsibilities and whitened basin offsets equal the shared-landscape target's at y = P_k^T wrap(x - t_k) within
    1e-9, and log Z and the mode masses are equal (an isometry moves no mass). Condition 0 is the identity, the 4
    operations are distinct, and the operation tables do not change when own basins are added (their own generator)."""
    t = _h2(n_disc=4, disc_op='sperm_t')
    tb = _h2(n_disc=4)
    C = t.sample_conditions(4, 1)
    rep = C.repeat_interleave(2048, 0)
    x, m = t.sample(rep, gen=torch.Generator().manual_seed(0))
    k = t.cond_index(rep)
    y = _pull_back(t, x, k)
    assert float((t.log_r(x, rep) - tb.log_r(y, rep)).abs().max()) < 1e-9
    assert float((t.resp(x, rep) - tb.resp(y, rep)).abs().max()) < 1e-9
    wx = t.offsets(x, rep, m) / t.sig_of(m, rep)
    wy = tb.offsets(y, rep, m) / tb.sig_of(m, rep)
    assert float((wx - wy).abs().max()) < 1e-9
    assert torch.equal(t.log_z(C), tb.log_z(C)) and torch.equal(t.mode_mass(C), tb.mode_mass(C))
    assert torch.equal(t.perm[0], torch.arange(12)) and bool((t.sgn[0] == 1).all()) and bool((t.t_k[0] == 0).all())
    ops = {(tuple(t.perm[i].tolist()), tuple(t.sgn[i].tolist()), tuple(t.t_k[i].tolist())) for i in range(4)}
    assert len(ops) == 4
    tr = _h2(n_disc=4, disc_op='sperm_t', disc_rho=0.25)
    assert all(torch.equal(getattr(t, a), getattr(tr, a)) for a in ('perm', 'sgn', 't_k', 'op_vec'))


def test_own_basins():
    """disc_rho 0.25 on H2 x 4 conditions: 6 of the 24 metastable basins per condition are own basins; slot masses equal
    the rho-0 target's (an own basin takes its slot's weight); each own basin sits behind a straight-path barrier
    >= b_major (10 kT) from every non-replaced head of its condition (recomputed on the final mixture); and >= 99% of an
    own basin's exact draws are assigned to it (it is a separate basin, not an overlap)."""
    t0 = _h2(n_disc=4, disc_op='sperm_t')
    t = _h2(n_disc=4, disc_op='sperm_t', disc_rho=0.25)
    assert t.own.sum(1).tolist() == [6, 6, 6, 6]
    C = t.sample_conditions(4, 1)
    assert torch.allclose(t.mode_mass(C), t0.mode_mass(C), atol=1e-14, rtol=0)
    lw = t.hier['logw']
    for k in range(4):
        ck = C[k:k + 1]
        mu = t.mu(ck)[0]
        Rk = t.Rk[k]
        sh = (~t.own[k]).nonzero().flatten()
        for m in t.own[k].nonzero().flatten().tolist():
            E = line_energy_batch(mu, Rk, t.sig, lw, mu[m], mu[sh], G=801)
            assert min(line_barrier(e) for e in E) >= 10.0 - 1e-9, (k, m)
            rep = ck.expand(2000, -1)
            x, _ = t.sample(rep, gen=torch.Generator().manual_seed(m), modes=torch.full((2000,), m, dtype=torch.long))
            assert float((t.resp(x, rep).argmax(1) == m).double().mean()) >= 0.99, (k, m)


def test_fully_disjoint_conditions():
    """disc_rho 1 on H2 x 4 conditions (every basin of every condition its own: totally disjoint surfaces) builds: every
    cell is own, slot masses equal the rho-0 target's, and each own head sits behind >= b_major (10 kT) from every
    other own head of its condition."""
    t0 = _h2(n_disc=4, disc_op='sperm_t')
    t = _h2(n_disc=4, disc_op='sperm_t', disc_rho=1.0)
    assert bool(t.own.all())
    C = t.sample_conditions(4, 1)
    assert torch.allclose(t.mode_mass(C), t0.mode_mass(C), atol=1e-14, rtol=0)
    lw, meta = t.hier['logw'], t.hier['meta']
    heads = [int(cm[lw[cm].argmax()]) for cm in ((meta == j).nonzero().flatten() for j in range(int(meta.max()) + 1))]
    for k in range(4):
        mu = t.mu(C[k:k + 1])[0]
        for i, h in enumerate(heads):
            others = torch.tensor([g for g in heads if g != h])
            E = line_energy_batch(mu, t.Rk[k], t.sig, lw, mu[h], mu[others], G=401)
            assert min(line_barrier(e) for e in E) >= 10.0 - 1e-9, (k, h)


def test_condition_input_columns():
    """cond_in: the discrete columns are the one-hot (K), the operation [vec(P_k) | t_k] (144 + 12 with 'sperm_t',
    144 with 'sperm') or both; cond_index reads each back as 0..K-1."""
    for op, w in (('sperm_t', 156), ('sperm', 144)):
        for ci, dim in (('onehot', 4), ('op', w), ('both', 4 + w)):
            t = _h2(n_disc=4, disc_op=op, cond_in=ci)
            C = t.sample_conditions(8, 3)
            assert t.cond_dim == dim == C.shape[1]
            assert t.cond_index(C).tolist() == [0, 1, 2, 3, 0, 1, 2, 3]


def test_cc_all_zero_is_h2():
    """The cc path with every amplitude 0 (d_c 1) at 5 values of c: log w, centres and mode masses equal H2's bit for
    bit, exact draws are identical, and log Z differs by H2's constant level (the cc level is 0)."""
    t0 = _h2()
    t = MixtureTarget(N=12, kinds='c' * 12, d_c=1, M=1, sigma=0.006, hier=H2, cc={})
    c5 = torch.linspace(-1, 1, 5, dtype=torch.float64)[:, None]
    c0 = torch.zeros(5, 0, dtype=torch.float64)
    for f in ('log_w', 'mu', 'mode_mass'):
        assert torch.equal(getattr(t, f)(c5), getattr(t0, f)(c0)), f
    xa, ma = t.sample(c5.repeat(40, 1), gen=torch.Generator().manual_seed(1))
    xb, mb = t0.sample(c0.repeat(40, 1), gen=torch.Generator().manual_seed(1))
    assert torch.equal(xa, xb) and torch.equal(ma, mb)
    d = t.log_z(c5) - t0.log_z(c0)
    assert torch.allclose(d, -t0.level(c0)) and float(d.max() - d.min()) == 0.0


CC_ALL = dict(pos_amp=0.4, pos_rough=0.5, w_amp=1.0, w_rough=0.5, width_amp=0.3, width_rough=0.5, level_amp=2.0,
              level_rough=0.5, gates=1, gate_rough=0.5, step_n=2, step_shift=0.5, step_w=1.0)


def test_cc_log_z_and_draws_exact():
    """The cc path in 2-D (SMALL_HIER, every cc knob on) at c_0 in {-0.5, 0, 0.5}: log Z against a grid integral
    (1601^2 points) within 1e-5, and four periodic test functions' means under exact draws against the grid within 5
    standard errors (moved, reweighted, narrowed basins stay exactly normalised and exactly sampled)."""
    pts = torch.tensor([[-0.5], [0.0], [0.5]], dtype=torch.float64)
    t = MixtureTarget(N=2, kinds='cc', d_c=1, M=1, seed=4, hier=SMALL_HIER, cc=CC_ALL, check_c=pts)
    g = torch.linspace(-1, 1, 1601, dtype=torch.float64)[:-1]
    xg = torch.cartesian_prod(g, g)
    for i in range(3):
        c = pts[i:i + 1]
        assert abs(_grid_log_z(t, c, n=1601) - float(t.log_z(c))) < 1e-5, i
        pg = torch.softmax(t.log_r(xg, c.expand(xg.shape[0], -1)), 0)
        S = 200000
        x, _ = t.sample(c.expand(S, -1), gen=torch.Generator().manual_seed(1 + i))
        for f in (lambda y: torch.cos(math.pi * y[:, 0]), lambda y: torch.sin(math.pi * y[:, 1]),
                  lambda y: torch.cos(math.pi * (y[:, 0] + y[:, 1])), lambda y: torch.sin(2 * math.pi * y[:, 0] - 1.0)):
            fx = f(x)
            se = float(fx.std()) / math.sqrt(S)
            assert abs(float(fx.mean()) - float((pg * f(xg)).sum())) < 5 * se + 1e-6, i


def test_cc_fields_roughness_step_and_gates():
    """The cc fields: mean G^2 over c and outputs in [0.8, 1.25] (E[G^2] = 1 by construction); roughness 1 makes the
    field's change over dc = 0.02 > 4x larger than roughness 0 (derived: sqrt((2^2 + 6^2 + 18^2) / 3) / 2 = 5.5 at the
    default 3 octaves, frequency 2, ratio 3). The step: S+ / S- basins' log w moves by +12 / -12 nats between c_0 = -1
    and +1 relative to an untouched basin (1e-6), the other basins' whitened shift has norm cc_step_shift. Gates at
    threshold 0 hand mass from one sibling to the other: the two are co-present (each within 6 nats of its ungated
    weight) on < 20% of c, and each is present somewhere and absent somewhere. Gates at the zoo's threshold -0.5 (H2-CC)
    split / merge: on > 10% of c both siblings are within 4 nats of the heavier of the two (full log-weights), and each
    is still absent (> 6 nats below its ungated weight) somewhere. c: 2,001 points on [-1, 1] (the zoo's 16 + 15 points
    are a subset of this resolution's range; test_zoo_family_problems_build reads the zoo problems themselves)."""
    c = torch.linspace(-1, 1, 2001, dtype=torch.float64)[:, None]
    mk = lambda check_c=None, **kw: MixtureTarget(N=12, kinds='c' * 12, d_c=1, M=1, sigma=0.006, hier=H2, cc=kw,
                                                  check_c=check_c)
    t = mk(pos_amp=0.1)
    feats = lambda tt: [math.sqrt(2.0 / 32) * torch.cos(c @ W + U) for W, U in zip(tt.cc['W'], tt.cc['U'])]
    G0 = t._cc_field(feats(t), 'pos', 0.0)
    assert 0.8 <= float((G0 ** 2).mean()) <= 1.25
    G1 = t._cc_field(feats(t), 'pos', 1.0)
    assert 0.8 <= float((G1 ** 2).mean()) <= 1.25
    step = lambda G: float((G[20:] - G[:-20]).pow(2).mean().sqrt())   # dc = 20 x 0.001
    assert step(G1) > 4.0 * step(G0), (step(G1), step(G0))
    ends = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)
    ts = mk(step_n=4, step_shift=2.0, check_c=ends)
    S = ts.cc['step']
    lw = ts.log_w(ends)
    other = int(ts.cc['other'].nonzero()[0])
    rel = (lw[1] - lw[0]) - (lw[1] - lw[0])[ts.meta == other][0]
    for i, j in enumerate(S):
        assert abs(float(rel[ts.meta == j][0]) - (12.0 if i % 2 == 0 else -12.0)) < 1e-6
    mu = ts.mu(ends)
    for j in ts.cc['other'].nonzero().flatten().tolist():
        m = int((ts.meta == j).nonzero()[0])
        dz = torch.einsum('de,d->e', ts.R[m], _wrap_t(mu[1, m] - mu[0, m])) / ts.sig[m]
        assert abs(float(dz.norm()) - 2.0) < 1e-6, j
    zoo = dict(pos_amp=0.5, pos_rough=0.5, w_amp=1.0, w_rough=0.5, width_amp=0.3, level_amp=2.0, gates=3)
    tg = mk(**zoo)
    q = tg._cc_eval(c)
    for a, b in tg.cc['gated']:
        on_a, on_b = q['dlw'][:, a] > -6.0, q['dlw'][:, b] > -6.0
        both = float((on_a & on_b).double().mean())
        assert both < 0.2 and bool(on_a.any()) and bool((~on_a).any()) and bool(on_b.any()) and bool((~on_b).any())
    ts = mk(**zoo, gate_thr=-0.5)
    q, lw = ts._cc_eval(c), ts.log_w(c)
    for a, b in ts.cc['gated']:
        wa, wb = lw[:, ts.meta == a][:, 0], lw[:, ts.meta == b][:, 0]
        top = torch.maximum(wa, wb)
        co = float(((wa > top - 4.0) & (wb > top - 4.0)).double().mean())
        assert co > 0.1, (a, b, co)
        assert bool((q['dlw'][:, a] < -6.0).any()) and bool((q['dlw'][:, b] < -6.0).any())


def test_cc_separation_guard():
    """The cc separation guard refuses a position amplitude of 2 widths (two sibling heads merge: 0 kT at c = -0.69,
    below b_nest[0] = 0.5 kT) and accepts the zoo's H2-CC settings (0.5 widths per basin, 4 widths per major) on its
    training grid and held-out midpoints, recording the smallest barrier (>= 0.5 kT). (At 8 widths the basins scatter
    apart and the guard passes: it scores collisions, not motion size.)"""
    from target import real_conditions
    pts = torch.cat([real_conditions(16, 1, 1000, 'grid'), real_conditions(15, 1, 2000, 'mid')])
    try:
        MixtureTarget(N=12, kinds='c' * 12, d_c=1, M=1, sigma=0.006, hier=H2, cc=dict(pos_amp=2.0), check_c=pts)
    except ValueError as e:
        assert 'lower cc_pos_amp' in str(e)
    else:
        raise AssertionError('amplitude 2 accepted')
    t = MixtureTarget(N=12, kinds='c' * 12, d_c=1, M=1, sigma=0.006, hier=H2, check_c=pts,
                      cc=dict(pos_amp=0.5, pos_rough=0.5, w_amp=1.0, w_rough=0.5, width_amp=0.3, level_amp=2.0, gates=3,
                              gate_thr=-0.5, pos_major_amp=4.0, pos_major_rough=0.5))
    assert t.cc_sep_min >= 0.5


def test_cc_major_motion_is_rigid():
    """cc_pos_major_amp 4 alone on H2 (d_c 1, 401 points of c): every pair of basins in one major keeps its wrapped
    offset (1e-12), basins of different majors move differently, and a major's displacement over c spans > 4
    geometric-mean widths; the major field's draws come after every other field's, so adding it leaves the other
    fields' amplitudes bit for bit."""
    c = torch.linspace(-1, 1, 401, dtype=torch.float64)[:, None]
    t = MixtureTarget(N=12, kinds='c' * 12, d_c=1, M=1, sigma=0.006, hier=H2, cc=dict(pos_major_amp=4.0),
                      check_c=c[::40])
    mu = t.mu(c)
    maj = t.groups['major']
    rel = _wrap_t(mu[:, :, None] - mu[:, None])                              # [n, M, M, N]
    same = maj[:, None] == maj[None]
    assert float((rel - rel[:1]).abs().amax(-1)[:, same].max()) < 1e-12
    assert float((rel - rel[:1]).abs().amax(-1)[:, ~same].max()) > 1e-3
    span = float(_wrap_t(mu[::10, None] - mu[None, ::10]).norm(dim=-1).max())   # [41, 41, M] pairs of c
    assert span > 4.0 * t.cc['w_geo'], span / t.cc['w_geo']
    t0 = MixtureTarget(N=12, kinds='c' * 12, d_c=1, M=1, sigma=0.006, hier=H2, cc=dict(pos_amp=0.5), check_c=c[::40])
    t1 = MixtureTarget(N=12, kinds='c' * 12, d_c=1, M=1, sigma=0.006, hier=H2, cc=dict(pos_amp=0.5, pos_major_amp=4.0),
                       check_c=c[::40])
    for name in ('pos', 'w', 'width', 'level', 'gate'):
        assert all(torch.equal(a, b) for a, b in zip(t0.cc['A'][name], t1.cc['A'][name])), name
    assert all(torch.equal(a, b) for a, b in zip(t0.cc['W'] + t0.cc['U'], t1.cc['W'] + t1.cc['U']))
    assert torch.equal(t0.log_w(c), t1.log_w(c)) and not torch.equal(t0.mu(c), t1.mu(c))


def test_mixed_rows_and_pushforward():
    """Mixed (n_mol 2 molecules x K 4 conditions on the cc path, 'sperm_t'): row r is molecule r // 4 under condition
    r % 4, rows of a molecule share c, and within each molecule the conditions are exact pushforwards of condition 0
    (log R at x equals condition 0's at P_k^T wrap(x - t_k), and the masses agree)."""
    from target import real_conditions
    cc = dict(pos_amp=0.5, pos_rough=0.5, w_amp=1.0, width_amp=0.3, level_amp=2.0)
    t = MixtureTarget(N=12, kinds='c' * 12, d_c=1, M=1, sigma=0.006, hier=H2, cc=cc, n_disc=4, disc_op='sperm_t',
                      n_mol=2, check_c=real_conditions(2, 1, 5, 'grid'))
    C = t.sample_conditions(8, 5, 'grid')
    assert t.cond_index(C).tolist() == [0, 1, 2, 3] * 2
    assert torch.equal(C[:4, -1], C[:1, -1].expand(4)) and torch.equal(C[4:, -1], C[4:5, -1].expand(4))
    assert float((C[0, -1] - C[4, -1]).abs()) > 0
    for mol in range(2):
        rows = C[4 * mol:4 * mol + 4]
        rep = rows.repeat_interleave(512, 0)
        x, _ = t.sample(rep, gen=torch.Generator().manual_seed(mol))
        y = _pull_back(t, x, t.cond_index(rep))
        base = rows[:1].expand(rep.shape[0], -1)
        assert float((t.log_r(x, rep) - t.log_r(y, base)).abs().max()) < 1e-9
        mm = t.mode_mass(rows)
        assert torch.allclose(mm, mm[:1].expand(4, -1), atol=1e-12)
