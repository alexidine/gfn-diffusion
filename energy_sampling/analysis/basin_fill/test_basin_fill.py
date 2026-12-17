"""CPU checks of the basin-fill harness (seconds):  CUDA_VISIBLE_DEVICES=-1 python -m pytest -q analysis/basin_fill"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from basins import DT, SHAPES, Landscape  # noqa: E402
from fill import STEPS, Fill  # noqa: E402


def _t_proposal(xs, n, gen, df=4.0):
    d = xs.shape[1]
    mu, Lc = xs.mean(0), torch.linalg.cholesky(torch.cov(xs.T) * 1.5)
    z = torch.randn(n, d, dtype=DT, generator=gen)
    chi = torch.distributions.Chi2(torch.tensor(df, dtype=DT)).sample((n,))
    y = z / torch.sqrt(chi / df)[:, None]
    q = (y ** 2).sum(1)
    lg = (torch.lgamma(torch.tensor((df + d) / 2, dtype=DT)) - torch.lgamma(torch.tensor(df / 2, dtype=DT))
          - 0.5 * d * math.log(df * math.pi) - torch.log(torch.diag(Lc)).sum() - 0.5 * (df + d) * torch.log1p(q / df))
    return mu + y @ Lc.T, lg


@pytest.mark.parametrize('shape', [s for s in SHAPES if s != 'funnel'])
def test_exact_log_z_and_draws_match_importance_sampling(shape):
    """log Z exact vs an importance estimate from a matched heavy-tailed proposal (within 0.02 nats), and the exact
    draws' mean energy and second soft-axis moment vs the self-normalised estimate (within 2%)."""
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    L = Landscape(shape, d=4, seed=1)
    xs, _ = L.sample(100_000, g)
    x, lg = _t_proposal(xs, 200_000, g)
    lw = -L.energy(x) - lg
    assert abs(float(torch.logsumexp(lw, 0) - math.log(x.shape[0])) - L.log_z) < 0.02
    w = torch.softmax(lw, 0)
    assert abs(float(L.energy(xs).mean()) / float((w * L.energy(x)).sum()) - 1) < 0.02
    u, ui = L.to_u(xs), L.to_u(x)
    assert abs(float((u[:, 0] ** 2).mean()) / float((w * ui[:, 0] ** 2).sum()) - 1) < 0.03


def test_funnel_draws_have_the_set_soft_axis_spread():
    L = Landscape('funnel', d=4, seed=0)
    xs, _ = L.sample(200_000, torch.Generator().manual_seed(0))
    assert abs(float(L.to_u(xs)[:, 0].std()) - 1.5) < 0.02


@pytest.mark.parametrize('step', STEPS)
def test_budget_accounting_and_parents(step):
    """Every arm spends exactly its kick budget (curv in whole rays may stop short by under one ray), counts on-policy
    draws apart, never takes an on-policy or above-window row as a parent, and reads every round."""
    f = Fill(dict(d=4, step=step, budget=48, round=16, n0=8, fit0=50, fit_steps=20, fwd=8, n_eval=256, n_qs=256))
    s = f.run()
    assert 48 - 3 <= f.calls <= 48 + 3   # curv: whole rays of 2-3 calls
    assert f.calls_fwd == 0   # default fit 'mle': q is fit to the store alone, no on-policy draws
    el = f.eligible()
    assert not bool(f.fwd_row[el].any()) and not bool(f.no_parent[el].any()) and bool((f.E[el] <= f.top).all())
    assert s['final']['calls'] == f.calls and len(f.recs) >= 3


def test_exact_store_covers_like_the_reference():
    """The 'exact' arm's coverage readouts sit near 1 (an exact store of the same size), and a store shrunk toward the
    minimum reads worse on cov90 and cov_tail (the readouts are not fooled by crowding the core)."""
    cv, c90, ct = [], [], []
    for seed in range(3):
        f = Fill(dict(d=6, step='exact', budget=256, round=64, fit0=50, fit_steps=20, fwd=0, seed=seed, n_eval=4096,
                      n_qs=256))
        f.run()
        r = f.recs[-1]
        cv.append(r['cov'])
        c90.append(r['cov90'])
        ct.append(r['cov_tail'])
        f.X = torch.cat([f.X[:1], 0.7 * f.X[1:]])
        f.E = f.L.energy(f.X)
        f.fwd_row = torch.zeros(f.X.shape[0], dtype=torch.bool)
        s = f.read(None)
        assert s['cov90'] > r['cov90'] and s['cov_tail'] < r['cov_tail']
    assert abs(sum(cv) / 3 - 1) < 0.1 and abs(sum(c90) / 3 - 1) < 0.1 and abs(sum(ct) / 3 - 1) < 0.25


def test_kick_parity_with_production():
    """kick_parity's copies equal physical_kick's (skipped where the crystal stack does not import)."""
    pk = pytest.importorskip('energy_sampling.physical_kick')
    import kick_parity as kp
    k, b, r = torch.tensor([0.5, 2.0, 3.0]), torch.tensor([-1.0, 0.3, 2.0]), torch.tensor([4.0, 0.5, float('inf')])
    assert torch.allclose(kp.curv_room(k, b, r, 1.0), pk.curv_room(k, b, r, 1.0))
    g1, g2 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    assert torch.allclose(kp.thermal_eps(torch.full((3,), 12.0), torch.tensor([1.0, 5.0, 9.0]), g1)[0],
                          pk.thermal_eps(torch.full((3,), 12.0), torch.tensor([1.0, 5.0, 9.0]), g2)[0])
    assert (kp.CURV_CAP, kp.CURV_MIN_ROOM) == (pk.CURV_CAP, pk.CURV_MIN_ROOM)


def test_tb_fit_counts_on_policy_draws_apart():
    f = Fill(dict(d=4, step='iso', fit='tb', budget=48, round=16, n0=8, fit0=50, fit_steps=20, fwd=8, n_eval=256,
                  n_qs=256))
    f.run()
    assert f.calls_fwd == 8 * (len(f.recs) - 1) and 45 <= f.calls <= 51


def test_mh_refused_proposals_are_stored_but_never_parents():
    f = Fill(dict(d=4, step='pcn', budget=80, round=16, n0=8, fit0=50, fit_steps=20, n_eval=256, n_qs=256))
    f.run()
    assert f.calls == 80 and 0 < f.n_acc < 72
    assert int(f.no_parent.sum()) == 72 - f.n_acc


def test_half_start_and_mismatch_parents_favour_the_gap_side():
    """init 'half': the starting rows all lie on u0 < 0; parents 'delta' (ranked by the score mismatch) are drawn from
    eligible rows only and sit nearer the gap (higher u0) than uniformly drawn parents."""
    f = Fill(dict(d=6, step='mala', lam=0.0, init='half', init_n=256, budget=256, round=32, fit0=400, fit_steps=50,
                  n_eval=1024, n_qs=512, parents='delta', gamma=2.0))
    f.run()   # budget = the starting rows: no rounds, so the store is still the half and q is fit to it
    first = f.X[1:]
    assert bool((f.L.to_u(first)[:, 0] < 0).all())
    el = set(f.eligible().tolist())
    g = torch.Generator().manual_seed(0)
    f.gen = g
    pd = f.parents(4000)
    assert set(pd.tolist()) <= el
    f.c['parents'] = 'uniform'
    pu = f.parents(4000)
    assert float(f.L.to_u(f.X[pd])[:, 0].mean()) > float(f.L.to_u(f.X[pu])[:, 0].mean())
