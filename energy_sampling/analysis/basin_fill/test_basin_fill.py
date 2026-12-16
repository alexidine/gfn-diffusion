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
    assert 48 <= f.calls <= 48 + 2
    assert f.calls_fwd == 8 * (len(f.recs) - 1)
    el = f.eligible()
    assert not bool(f.fwd_row[el].any()) and bool((f.E[el] <= f.top).all())
    assert s['final']['calls'] == f.calls and len(f.recs) >= 3


def test_exact_store_covers_like_the_reference():
    """The 'exact' arm's coverage readout sits near 1 (it is an exact store of the same size)."""
    covs = []
    for seed in range(3):
        f = Fill(dict(d=6, step='exact', budget=256, round=64, fit0=50, fit_steps=20, fwd=0, seed=seed, n_eval=2048,
                      n_qs=256))
        f.run()
        covs.append(f.recs[-1]['cov'])
    assert abs(sum(covs) / 3 - 1) < 0.1
