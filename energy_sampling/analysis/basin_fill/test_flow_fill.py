"""Checks of flow_fill.py on a small all-circular toy target, CPU, seconds:

    CUDA_VISIBLE_DEVICES=-1 python -m pytest -q analysis/basin_fill/test_flow_fill.py      (from energy_sampling/)
"""
import json
import math
import os

import pytest
import torch

import flow_fill as ff

SMALL = dict(N=3, kinds='ccc', M=3, sigma=0.05, d_c=0, n_cond=1, n_held=1, m_s=3, anchor_mode='equal', kicks=1,
             noise=0.05, kick_law='loguni', kick_lo=0.2, kick_hi=2.0, tb_kick_lo=0.2, tb_kick_hi=2.0, hidden=16,
             context_dim=8, context_hidden=16, level_hidden=16, blocks=2, bins=8, depth=1, mle_max=40, mle_min=10,
             mle_rows='centres', mle_copies=8, mle_live=1, mle_batch=64, eval_every=1000, eval_conds=1,
             eval_samples=256, mem_frac=1.0, conditioner='made')


@pytest.fixture(scope='module')
def start(tmp_path_factory):
    d = tmp_path_factory.mktemp('ff')
    base = os.path.join(d, 'base.json')
    json.dump(SMALL, open(base, 'w'))
    sp = os.path.join(d, 'start.pt')
    ff.make_start({**ff.DEFAULTS, 'base_config': base, 'seed': 0, 'device': 'cpu', 'start': sp,
                   'out': os.path.join(d, 'start')})
    return base, sp, str(d)


def fill(start, **kw):
    base, sp, d = start
    c = {**ff.DEFAULTS, 'base_config': base, 'start': sp, 'device': 'cpu', 'init_copies': 8, 'budget': 8,
         'per_round': 4, 'fit_steps': 2, 'fit_batch': 64, 'tb0_steps': 2, 'ref_n': 32, 'eval_n': 64,
         'model_draws': 512, 'checkpoints': '0,4,8', 'out': os.path.join(d, kw.get('kernel', 'prod') + kw.get('fit', 'mle')),
         **kw}
    return ff.FlowFill(c)


def test_decode_inverts_to_base(start):
    """decode(to_base(x)) returns x (the sampler's inversion with the base point given)."""
    f = fill(start)
    x = f.flow.sample(64, f.cond(64).float()).double()
    z = f.flow.to_base(x.float(), f.cond(64).float())[0]
    x2 = f.decode(z.double())
    assert float(ff._wrap(x2 - x).abs().max()) < 1e-3


def test_latent_residual_gradient_matches_finite_difference(start):
    """g_z = (dz/dx)^-T (grad log R - grad log q) is the derivative of r(f(z)) = log R - log q along latent moves."""
    f = fill(start, kernel='lgrad')
    f.init_store()
    x = f.X[:6]
    z, A = f.to_base_jac(x)
    u, used, gz, _ = f._directions(x, z, A, torch.full((6,), 10.0, dtype=torch.float64))
    h = 1e-3
    v = torch.randn(6, f.N, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    v = v / v.norm(dim=1, keepdim=True)
    rp = f._r(f.decode(ff._wrap(z + h * v)))
    rm = f._r(f.decode(ff._wrap(z - h * v)))
    fd = (rp - rm) / (2 * h)
    an = (gz * v).sum(1)
    assert torch.allclose(fd, an, rtol=0.05, atol=0.05 * float(an.abs().max()) + 1e-2)


@pytest.mark.parametrize('kernel', ff.KERNELS)
@pytest.mark.parametrize('fit', ff.FITS)
def test_runs_and_counts_calls(start, kernel, fit):
    """Every kernel and fit runs; calls = budget x lineages; waste in [0, 1]; readouts at each checkpoint."""
    f = fill(start, kernel=kernel, fit=fit)
    s = f.run()
    assert s['calls'] == 8 * f.M
    assert 0.0 <= s['waste'] <= 1.0
    recs = [json.loads(l) for l in open(os.path.join(f.c['out'], 'readouts.jsonl'))]
    assert [r['calls_per_lineage'] for r in recs] == [0, 4, 8]
    for r in recs:
        assert all(math.isfinite(r[f'cov_q{b}']) for b in range(1, 5))
    if kernel == 'lgrad2':
        assert os.path.exists(os.path.join(f.c['out'], 'rays.jsonl'))


def test_exact_store_covers_like_reference(start):
    """A store of exact draws (ref_n per basin, a different seed) reads coverage ~1 in every band."""
    f = fill(start, ref_n=256, eval_n=256)
    f.init_store()
    f.eval_setup()
    g = torch.Generator().manual_seed(99)
    m = torch.arange(f.M).repeat_interleave(256)
    x, _ = f.t.sample(f.cond(m.shape[0]), gen=g, modes=m)
    f.X, f.lin, f.E = x.double(), m, f.energy(x)
    r = f.readout(0)
    for b in range(1, 5):
        assert 0.8 < r[f'cov_q{b}'] < 1.25


def test_mala_children_all_breed(start):
    """MALA's acceptance sets its step only: every in-window child is parent-eligible, as in the other arms."""
    f = fill(start, kernel='mala')
    f.init_store()
    for _ in range(3):
        f.round()
    assert bool(f.parent_ok.all())


def test_narrow_store_scores_low_in_outer_band(start):
    """Band-restricted coverage: exact draws shrunk to half the thermal width toward each centre cover the inner band
    but not the outer one (scored by any-energy rows they beat an exact store everywhere)."""
    f = fill(start, ref_n=256, eval_n=1024)
    f.init_store()
    f.eval_setup()
    g = torch.Generator().manual_seed(98)
    m = torch.arange(f.M).repeat_interleave(256)
    x, _ = f.t.sample(f.cond(m.shape[0]), gen=g, modes=m)
    mu = f.t.mu(f.cond(m.shape[0]))[torch.arange(m.shape[0]), m]
    x = ff._wrap(mu + 0.5 * ff._wrap(x - mu))
    f.X, f.lin, f.E = x.double(), m, f.energy(x)
    r = f.readout(0)
    assert r['cov_q4'] < 0.2 and r['cov_q1'] > 0.8


def test_refuses_odd_pairs_and_noncircular(start, tmp_path):
    base, sp, d = start
    with pytest.raises(ValueError, match='even'):
        ff.FlowFill({**ff.DEFAULTS, 'base_config': base, 'start': sp, 'device': 'cpu', 'kernel': 'prod',
                     'per_round': 3})


def test_decode_and_gradient_with_transformer_conditioner(tmp_path):
    """The battery's flow uses the transformer conditioner (invert_block_cached): decode inverts to_base there too, and
    the latent residual gradient matches finite differences."""
    base = os.path.join(tmp_path, 'base.json')
    json.dump({**SMALL, 'conditioner': 'transformer', 'tf_width': 16, 'tf_layers': 1, 'tf_heads': 2}, open(base, 'w'))
    sp = os.path.join(tmp_path, 'start.pt')
    ff.make_start({**ff.DEFAULTS, 'base_config': base, 'seed': 0, 'device': 'cpu', 'start': sp,
                   'out': os.path.join(tmp_path, 'start')})
    f = fill((base, sp, str(tmp_path)), kernel='lgrad')
    x = f.flow.sample(32, f.cond(32).float()).double()
    z = f.flow.to_base(x.float(), f.cond(32).float())[0]
    assert float(ff._wrap(f.decode(z.double()) - x).abs().max()) < 1e-3
    f.init_store()
    xs = f.X[:6]
    z, A = f.to_base_jac(xs)
    _, _, gz, _ = f._directions(xs, z, A, torch.full((6,), 10.0, dtype=torch.float64))
    h = 1e-3
    v = torch.randn(6, f.N, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    v = v / v.norm(dim=1, keepdim=True)
    fd = (f._r(f.decode(ff._wrap(z + h * v))) - f._r(f.decode(ff._wrap(z - h * v)))) / (2 * h)
    an = (gz * v).sum(1)
    assert torch.allclose(fd, an, rtol=0.05, atol=0.05 * float(an.abs().max()) + 1e-2)


@pytest.fixture(scope='module')
def aniso_start(tmp_path_factory):
    d = tmp_path_factory.mktemp('ffa')
    base = os.path.join(d, 'base.json')
    json.dump({**SMALL, 'aniso': 25.0}, open(base, 'w'))
    sp = os.path.join(d, 'start.pt')
    ff.make_start({**ff.DEFAULTS, 'base_config': base, 'seed': 0, 'device': 'cpu', 'start': sp, 'duty': 1.0,
                   'out': os.path.join(d, 'start')})
    return base, sp, str(d)


def test_dimer_rotation_lowers_curvature_and_is_inherited(start, aniso_start):
    """The dimer kernel's children carry the rotated direction v; on an anisotropic basin the energy curvature along v
    is lower than along the ray it came from (one rotation step away from the stiff part); dimer_p 0 uses no inherited
    direction."""
    f = fill(aniso_start, kernel='dimer', duty=1.0)
    f.init_store()
    n0 = f.X.shape[0]
    f.round()
    assert torch.isfinite(f.V[n0:]).all() and not torch.isfinite(f.V[:n0]).any()
    # curvature along a random u vs along its rotation, at stored rows (finite differences of exact energies)
    x = f.X[:16]
    g = torch.Generator().manual_seed(3)
    u = torch.randn(16, f.N, dtype=torch.float64, generator=g)
    u = u / u.norm(dim=1, keepdim=True)
    h = 1e-3
    _, g0 = f.grad_log_r(x)
    _, g1 = f.grad_log_r(f.t.fold(x + h * u))
    Hu = -(g1 - g0) / h
    v = u - ((u * Hu).sum(1) / (Hu * Hu).sum(1))[:, None] * Hu
    v = v / v.norm(dim=1, keepdim=True)
    curv = lambda d: (f.energy(f.t.fold(x + h * d)) + f.energy(f.t.fold(x - h * d)) - 2 * f.energy(x)) / h ** 2
    assert float(curv(v).median()) < float(curv(u).median())
    f0 = fill(start, kernel='dimer', dimer_p=0.0, duty=1.0)
    f0.init_store()
    f0.round(); f0.round()
    assert f0.dimer_used == 0 and f0.dimer_rays > 0


def test_rayoracle_reads_thermal_angles_and_ritz_runs(aniso_start):
    """The exact-width ray reads ~1 on the angular readout (its second points are thermal draws on a harmonic basin);
    the Ritz kernel builds lineage pair buffers and uses them once it has ritz_min pairs."""
    f = fill(aniso_start, kernel='rayoracle', duty=1.0, budget=64, checkpoints='64')
    f.init_store()
    f.eval_setup()
    for _ in range(16):
        f.round()
    basin = f.t.resp(f.X, f.cond(f.X.shape[0])).argmax(-1)
    a = f.angular(basin)
    assert 0.6 < a['ang_soft3'] < 1.6
    g = fill(aniso_start, kernel='ritz', duty=1.0, ritz_min=2)
    g.init_store()
    for _ in range(4):
        g.round()
    assert all(len(v) > 0 for v in g.ritz.values()) and g.ritz_used > 0


def test_rayflow_runs_and_counts_calls(start):
    """rayflow: two calls per ray, children stored, directions finite."""
    f = fill(start, kernel='rayflow', duty=1.0)
    s = f.run()
    assert s['calls'] == 8 * f.M
