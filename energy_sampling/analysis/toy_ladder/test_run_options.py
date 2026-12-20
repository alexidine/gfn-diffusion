"""Checks of run.py's push-2 options (docs/design/toy_ladder_push2.md section 4.B), on CPU in seconds:

    CUDA_VISIBLE_DEVICES=-1 python -m pytest -q analysis/toy_ladder/test_run_options.py      (from energy_sampling/)
"""
import json
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402

SMALL = dict(N=2, kinds='bc', M=2, sigma=0.05, n_cond=8, n_held=4, m_s=8, kicks=2, noise=0.05, hidden=16,
             context_dim=8, context_hidden=16, level_hidden=16, mle_max=60, mle_min=20, eval_every=1000,
             eval_conds=8, eval_samples=256, conds_per_step=4, fwd_per_cond=8, bwd_per_cond=2, tb_steps=12,
             tb_ramp=4, device='cpu', mem_frac=1.0)


def arm(tmp, name, **kw):
    cfg = dict(run.DEFAULTS)
    cfg.update(SMALL)
    cfg.update(kw)
    cfg['name'], cfg['battery'] = name, 'test'
    a = run.Arm(cfg)
    s = a.run(os.path.join(tmp, name))
    return a, s


def trace(tmp, name):
    return [json.loads(l)['loss'] for l in open(os.path.join(tmp, name, 'trace.jsonl')) if '"tb"' in l]


def test_own_fwd_mean_matches_pooled(tmp_path):
    """center fwd_mean_h (the harness's own detached-centre loss) reproduces the pooled loss's fwd_mean, with a
    first-side knee: same seeds -> the same TB loss trace."""
    tmp = str(tmp_path)
    kw = dict(beta_fwd=2.0, tb_noise=0.0, tb_seed=0)
    arm(tmp, 'pooled', center='fwd_mean', **kw)
    arm(tmp, 'own', center='fwd_mean_h', **kw)
    a, b = trace(tmp, 'pooled'), trace(tmp, 'own')
    assert len(a) == len(b) > 0
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-4 * max(1.0, max(abs(x) for x in a))


def test_kick_radius_and_centres(tmp_path):
    """loguni kicks move a point by the drawn radius (away from walls); mle_rows centres gives mle_copies rows per found
    mode; tb_rows centres_kicked gives tb_copies per found mode."""
    a, _ = arm(str(tmp_path), 'cent', mle_rows='centres', mle_copies=5, kick_law='loguni', kick_lo=0.1, kick_hi=1.0,
               tb_rows='centres_kicked', tb_copies=3, tb_kick_law='loguni', tb_steps=2)
    found = int(a.cov.sum())
    assert a.X.shape[0] == 5 * found and a.Xtb.shape[0] == 3 * found
    x = torch.zeros(1000, 2, dtype=torch.float64)
    r = torch.full((1000,), 0.3, dtype=torch.float64)
    y = a.t.kick_radius(x, r, gen=torch.Generator().manual_seed(0))
    assert torch.allclose(y.norm(dim=1), r, atol=1e-9)


def test_width_readout_recovers_known_width(tmp_path):
    """_width on exact draws scored by a Gaussian q of width s about each mode centre returns s / sigma per row."""
    a, _ = arm(str(tmp_path), 'w', tb_steps=0)
    t, n, S = a.t, 8, 2048
    C = a.C[:n]
    rep = C.repeat_interleave(S, 0)
    x, m = t.sample(rep, gen=torch.Generator().manual_seed(1))
    k = t.offsets(x, rep, m) / t.sigma
    lost = torch.zeros(n, a.cfg['M'], dtype=torch.bool)
    for ratio in (0.7, 1.0, 1.5):
        r = (-0.5 * k ** 2 / ratio ** 2 - math.log(ratio) + 0.5 * k ** 2).sum(1)   # log q - log p up to a constant
        w = a._width(x, rep, m, r, n, lost)
        assert all(abs(v - ratio) < 0.03 * ratio for v in w['width_t']), (ratio, w)
        assert w['width_r2'] > 0.99 or ratio == 1.0, w


def test_ratio_subsample_matches_pooled(tmp_path):
    """With a stored-row share (ratio), the harness subsamples the stored side itself by the pooled loss's own draw:
    same seeds -> the same loss trace as letting the pooled loss subsample (checked against a direct call)."""
    tmp = str(tmp_path)
    a, s = arm(tmp, 'cs', fwd_per_cond=2, bwd_per_cond=2, ratio=0.2, beta=40.0, conds_per_step=8, center='mean',
               tb_seed=0, eval_every=6)
    assert 0.3 < s['end']['no_stored_frac'] < 0.8      # (1 - 0.25)^2 = 0.56 in expectation (8 groups, noisy)
    nb = run.pooled_condition_vargrad   # a direct check: subsample then no ratio == the pooled loss's own ratio path
    torch.manual_seed(5)
    f = {k: torch.randn(16) for k in ('log_r', 'log_pf')}
    b = {k: torch.randn(16) for k in ('log_r', 'log_pf')}
    for d in (f, b):
        d['log_pb'] = torch.zeros(16)
    f['condition_id'] = torch.arange(8).repeat_interleave(2)
    b['condition_id'] = torch.arange(8).repeat_interleave(2)
    torch.manual_seed(7)
    v1, _ = nb(f, b, beta=40.0, center='mean', ratio=0.2)
    torch.manual_seed(7)
    kb = torch.randperm(16)[:int(round(16 * 0.2 / 0.8))]
    v2, _ = nb(f, {k: v[kb] for k, v in b.items()}, beta=40.0, center='mean')
    assert torch.allclose(v1.sum(), v2.sum(), atol=1e-5)


def test_exact_nolift_and_stats(tmp_path):
    """center exact_nolift runs, sets a per-condition stored offset, and the summary carries the new readouts."""
    a, s = arm(str(tmp_path), 'nl', center='exact_nolift', beta_fwd=2.0, tb_noise=0.0, eval_every=6)
    assert a._st_off.shape[0] == a.C.shape[0]
    e = s['end']
    for k in ('calls', 'off_b_p50', 'pull_b', 'sat_f', 'lvl_err'):
        assert k in e, k
    for k in ('width_t_med', 'small5_ratio', 'top_deficit', 'tst_core_deficit', 'rkl_trim_med'):
        assert k in e['train'], k


def test_transformer_conditioner_and_mle_optimizer_knobs(tmp_path):
    """conditioner transformer (the crystal NF's), with the crystal's spline floor and tied derivatives, trains by MLE
    on fresh exact draws under the optimizer knobs (AdamW + beta2 + global grad-norm clip): the loss falls, every
    block's conditioner is a transformer, and the spline settings reach the blocks."""
    a, s = arm(str(tmp_path), 'tf', conditioner='transformer', tf_width=32, tf_layers=2, tf_heads=4, tf_fp32=1,
               blocks=1, bins=8, min_bin_height=1e-7, tied=2.0, adam_b2=0.99, weight_decay=1e-4, grad_clip=1.0,
               mle_fresh=1, noise=0.0, mle_max=80, mle_decay_steps=20, tb_steps=0, tf_dropout=0.5, tf_ckpt=0)
    blk = a.flow.flow.blocks[0]
    # dropout reaches the layers' MLPs (train-mode outputs differ, eval-mode ones repeat); recomputation off
    assert not blk.made.checkpoint_layers
    mlp, h = blk.made.layers[0].mlp, torch.randn(4, 3, 32)
    mlp.train()
    assert not torch.equal(mlp(h), mlp(h))
    mlp.eval()
    assert torch.equal(mlp(h), mlp(h))
    assert len(a.flow.flow.blocks) == 1
    assert 'ransformer' in type(blk.made).__name__ or hasattr(blk.made, 'layers'), type(blk.made).__name__
    assert abs(float(blk.min_height.max()) - 1e-7) < 1e-12 and blk.tied == 2.0
    loss = [json.loads(l)['loss'] for l in open(os.path.join(str(tmp_path), 'tf', 'trace.jsonl'))]
    assert loss[-1] < loss[0], (loss[0], loss[-1])


def test_thermal_readouts_are_exact_on_target_draws(tmp_path):
    """The 'solved' readouts (_thermal): fed exact draws of p in place of q's, every basin is covered, the population
    error is sampling noise, the core in-basin temperature is 1 on every row and the high-energy mass is p's own 0.1%;
    draws widened 1.2x about their centres read T ~ 1.44 (temperature = variance ratio); 2% of the draws replaced by
    uniform points on the chart leave T near 1 (median) and read as ~2% high-energy mass. Round, stretched and
    many-basin targets."""
    for aniso, M in ((1.0, 4), (10.0, 4), (1.0, 16)):
        a, _ = arm(str(tmp_path), f'th{int(aniso)}_{M}', N=4, kinds='bcbc', M=M, sigma=0.02, d_c=0, n_cond=1, n_held=1,
                   aniso=aniso, weight_spread=2.5 if M == 16 else 0.0, mle_fresh=1, noise=0.0, mle_max=2, tb_steps=0,
                   eval_samples=256)
        t, C = a.t, a.C[:1]
        S = 40000
        rep = C.repeat_interleave(S, 0)
        g = torch.Generator().manual_seed(0)
        x, m = t.sample(rep, gen=g)
        xp, _ = t.sample(rep, gen=g)
        lz = t.log_z(C)
        lp = lambda y: (t.log_r(y.double(), rep) - lz).view(1, S)
        mp = t.mode_mass(C)
        mass = lambda y: t.resp(y.double(), rep).mean(0, keepdim=True)
        o = a._thermal(x, rep, mass(x), mp, lp(x), lp(xp))
        assert o['cov_lost'] == 0 and o['cov_of'] >= 4, o
        assert o['pop_err_kt'] < 0.35, o
        assert 0.8 < o['temp_lo'] and o['temp_hi'] < 1.25, o   # exact draws pass the solved band
        assert o['hot_mass'] < 0.003, o
        xw = t.fold(t.mu(rep)[torch.arange(S), m] + 1.2 * t.offsets(x, rep, m))
        o2 = a._thermal(xw, rep, mass(xw), mp, lp(xw), lp(xp))
        assert 1.15 < o2['temp_lo'] and o2['temp_hi'] < 1.7, o2   # 1.44 in the bulk; crowded basins reassign some draws
        xt = x.clone()
        k = S // 50
        xt[:k] = torch.rand(k, x.shape[1], generator=g, dtype=x.dtype) * 2 - 1
        o3 = a._thermal(xt, rep, mass(xt), mp, lp(xt), lp(xp))
        assert 0.8 < o3['temp_lo'] and o3['temp_hi'] < 1.25, o3
        assert 0.015 < o3['hot_mass'] < 0.03, o3


def test_ema_fourier_blocks_and_rotated_target(tmp_path):
    """The level-2 zoo knobs run: weight averaging (mle_ema: evaluations read the average, the raw weights are back
    afterwards), Fourier input features on the transformer conditioner (fourier_k), two blocks, a rotated-basin target
    (rot), warmup length and decay to zero."""
    a, s = arm(str(tmp_path), 'l2', N=4, kinds='cccc', M=4, sigma=0.02, aniso=10.0, rot=1, d_c=0, n_cond=1, n_held=1,
               conditioner='transformer', tf_width=32, tf_layers=1, tf_heads=4, tf_fp32=1, blocks=2, bins=8,
               fourier_k=2, mle_ema=0.99, mle_ramp=40, mle_lr_end=0.0, mle_fresh=1, noise=0.0, mle_max=80,
               mle_decay_steps=20, eval_every=40, eval_samples=256, tb_steps=0)
    assert len(a.flow.flow.blocks) == 2 and a.flow.flow.blocks[0].fourier_k == 2
    loss = [json.loads(l)['loss'] for l in open(os.path.join(str(tmp_path), 'l2', 'trace.jsonl'))]
    assert loss[-1] < loss[0], (loss[0], loss[-1])
    ev = [json.loads(l) for l in open(os.path.join(str(tmp_path), 'l2', 'metrics.jsonl'))]
    assert all(math.isfinite(e['train']['kl_mean']) for e in ev) and ev[-1]['train']['hot_mass'] is not None
    lr = [json.loads(l)['lr'] for l in open(os.path.join(str(tmp_path), 'l2', 'trace.jsonl'))]
    assert lr[-1] < 1e-5, lr[-1]   # decayed to (nearly) zero: the last logged step is one before the end


def test_quantile_spline_start(tmp_path):
    """spline_init quantile: the first block's splines start from the data's flattened quantiles via a per-row output
    bias. At step 0 the KL is the product-of-marginals KL (ln 64 on U-Base; even start 11 nats); drawing (decode) and density (forward)
    read the same bias, so base points map to draws and back; an unset conditioner has no row_bias in its state."""
    kw = dict(N=4, M=4, sigma=0.02, d_c=0, n_cond=1, n_held=1, conditioner='transformer', tf_width=32, tf_layers=1,
              tf_heads=4, tf_fp32=1, blocks=1, bins=32, min_bin_height=1e-7, tied=2.0, mle_fresh=1, noise=0.0,
              mle_max=2, eval_every=1000, eval_samples=4096, tb_steps=0)
    init_kl = {}
    for kinds, extra in (('bcbc', {}), ('cccc', dict(aniso=10.0, rot=1))):
        for si in ('even', 'quantile'):
            name = f'q_{kinds}_{si}'
            a, _ = arm(str(tmp_path), name, kinds=kinds, spline_init=si, **extra, **kw)
            ev = [json.loads(l) for l in open(os.path.join(str(tmp_path), name, 'metrics.jsonl'))]
            init_kl[(kinds, si)] = ev[0]['train']['kl_mean']
            made = a.flow.flow.blocks[0].made
            assert (made.row_bias is not None) == (si == 'quantile')
            assert ('row_bias' in ''.join(made.state_dict())) == (si == 'quantile')
            if si == 'quantile':
                c = a.C[:1].float().repeat(512, 1)
                with torch.no_grad():
                    x, z = a.flow.sample(512, c, return_base=True)
                    z1 = a.flow.to_base(x, c)[0]
                assert float((z1 - z).abs().max()) < 1e-3, float((z1 - z).abs().max())
    # a marginal-only start reaches the KL of the product of the rows' marginals: on U-Base each row has 4 separate
    # basins, so 4^4 combinations of which 4 are real: KL = ln 64
    assert abs(init_kl[('bcbc', 'quantile')] - math.log(64)) < 0.15, init_kl
    for kinds in ('bcbc', 'cccc'):
        assert init_kl[(kinds, 'quantile')] < 0.7 * init_kl[(kinds, 'even')], init_kl


def test_hier_readouts_on_exact_draws(tmp_path):
    """The hierarchical target through run.py (hier): M set by the layout; fed exact draws in place of q's, nothing is
    lost at any level (component, metastable, major), population errors are sampling noise, and the core temperature
    (basin labels drawn from the responsibilities) reads 1; draws widened 1.2x about their component centres read
    hotter."""
    a, _ = arm(str(tmp_path), 'hier', N=12, kinds='c' * 12, M=1, hier='{}', sigma=0.006, d_c=0, n_cond=1, n_held=1,
               mle_fresh=1, noise=0.0, mle_max=2, tb_steps=0, eval_samples=256)
    t, C = a.t, a.C[:1]
    assert a.cfg['M'] == 72 == t.M
    S = 60000
    rep = C.repeat_interleave(S, 0)
    g = torch.Generator().manual_seed(0)
    x, m = t.sample(rep, gen=g)
    xp, _ = t.sample(rep, gen=g)
    lz = t.log_z(C)
    lp = lambda y: (t.log_r(y.double(), rep) - lz).view(1, S)
    mp = t.mode_mass(C)
    mass = lambda y: t.resp(y.double(), rep).mean(0, keepdim=True)
    o = a._thermal(x, rep, mass(x), mp, lp(x), lp(xp))
    for lvl in ('', '_meta', '_major'):
        assert o['cov_lost' + lvl] == 0, o
    assert o['cov_of_major'] == 6 and o['cov_of_meta'] == 24, o
    assert o['pop_err_kt_major'] < 0.1 and o['pop_err_kt_meta'] < 0.25, o
    assert 0.85 < o['temp_lo'] and o['temp_hi'] < 1.15, o   # the solved band is 0.8-1.25
    assert o['hot_mass'] < 0.003, o
    xw = t.fold(t.mu(rep)[torch.arange(S), m] + torch.einsum('nde,ne->nd', t.R[m], 1.2 * t.offsets(x, rep, m)))
    o2 = a._thermal(xw, rep, mass(xw), mp, lp(xw), lp(xp))
    assert o2['temp_hi'] > 1.2, o2
    xn = x.clone()
    xn[5] = float('nan')   # a diverged draw must not crash the eval (it reads non-finite, as on the argmax path)
    a._thermal(xn, rep, mass(x), mp, lp(x), lp(xp))


def test_eval_iso_keeps_training_independent_of_evals(tmp_path):
    """eval_iso 1: how often the run evaluates does not change its training (same TB loss trace at eval_every 3 and
    1000); eval_iso 0 (the old behaviour) does, so the comparison can see a difference."""
    tmp = str(tmp_path)
    kw = dict(tb_steps=30, tb_noise=0.0)
    for iso in (1, 0):
        arm(tmp, f'often{iso}', eval_iso=iso, eval_every=3, **kw)
        arm(tmp, f'rare{iso}', eval_iso=iso, eval_every=1000, **kw)
    a, b = trace(tmp, 'often1'), trace(tmp, 'rare1')
    assert len(a) == len(b) > 0 and a == b
    assert trace(tmp, 'often0') != trace(tmp, 'rare0')


def test_mid_level_sits_halfway(tmp_path):
    """center 'mid': the level is (J_f + J_b) / 2 per condition; with equal stored rows per condition the step's
    recorded level position between J_f and J_b is 0.5."""
    tmp = str(tmp_path)
    arm(tmp, 'mid', center='mid', loss='pooled', tb_noise=0.0, eval_every=6, tb_steps=12)
    recs = [json.loads(l) for l in open(os.path.join(tmp, 'mid', 'metrics.jsonl'))]
    pos = [r['lvl_pos'] for r in recs if r['phase'] == 'tb' and 'lvl_pos' in r]
    assert pos and all(abs(p - 0.5) < 1e-3 for p in pos)


def test_new_tb_terms_and_readouts(tmp_path):
    """The level-12 knobs run together and leave their readouts: forward KL (fkl_ess), the pathwise term at its share
    of the gradient norm and its rows counted as energy calls, the store multipliers, the bin floor (restored after),
    the extra KL readouts and the final large-sample KL."""
    import energies.prior_flow as pf
    tmp, mb = str(tmp_path), pf._MIN_BIN
    try:
        a, s = arm(tmp, 'all', fkl_w=1.0, pw_frac=0.2, pw_rows=4, tb_rows='centres_kicked', tb_copies=3,
                   tb_copies_mult=2.0, tb_reach_mult=0.5, tb_kick_law='loguni', tb_kick_lo=0.1, tb_kick_hi=1.0,
                   min_bin_width=1e-4, tb_ema=0.99, ema_extra='0.9', kl_raw=1, final_eval_samples=1000,
                   eval_every=6, tb_steps=12)
        assert pf._MIN_BIN == 1e-4
    finally:
        pf._MIN_BIN = mb
    assert a.Xtb.shape[0] == 6 * int(a.cov.sum())
    tb = [json.loads(l) for l in open(os.path.join(tmp, 'all', 'metrics.jsonl'))]
    tb = [r for r in tb if r['phase'] == 'tb']
    last = tb[-1]
    for k in ('kl_raw', 'kl_ema0.9'):
        assert math.isfinite(last['train'][k])
    assert 0 < last['fkl_ess'] <= 1 and abs(last['pw_share'] - 0.2) < 1e-3 and last['pw_bad'] == 0
    assert last['calls'] == 12 * (4 * 8 + 4)
    fk = s['final_kl']
    assert fk['samples'] == 1000 and fk['weights'] == 'average' and all(
        math.isfinite(fk[k]) for k in ('kl', 'kl_se', 'kl_raw', 'kl_raw_se'))


def test_pathwise_gradient_matches_reparameterised_draw(tmp_path):
    """_pathwise_grads on rows x equals autograd through the flow's differentiable draw (rsample) from the same base
    points: d/dtheta of mean_i f_i . x_i(theta), f fixed."""
    a, _ = arm(str(tmp_path), 'pw', tb_steps=0)
    torch.manual_seed(0)
    c = a.C[:1].repeat(16, 1)
    z0 = a.flow.base_sample(16)
    x = a.flow.rsample(z0, c.float())
    gp, f, ok = a._pathwise_grads(x.detach(), c)
    assert bool(ok.all())
    ref = torch.autograd.grad((f * x).sum() / 16, a.flow_params, allow_unused=True)
    num = sum(float((g - r).pow(2).sum()) for g, r in zip(gp, ref) if g is not None and r is not None)
    den = sum(float(r.pow(2).sum()) for r in ref if r is not None)
    assert den > 0 and num / den < 1e-6


def test_sync_free_helpers_match():
    """_count equals bincount; _host gives the same floats as float() per element; _mest_graphed equals _mest (on
    CUDA from its captured graph, bit for bit; on CPU it is _mest)."""
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, 5, (64,), generator=g)
    assert torch.equal(run.Arm._count(idx, 7), torch.bincount(idx, minlength=7))
    v = [torch.rand((), generator=g) for _ in range(9)]
    assert run.Arm._host(v) == [float(x) for x in v]
    assert run.Arm._host([0.5, torch.tensor(0.25)]) == [0.5, 0.25]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    a = run.Arm.__new__(run.Arm)
    uf = torch.randn(2, 16, dtype=torch.float64, generator=g).to(dev)
    ub = torch.randn(6, dtype=torch.float64, generator=g).to(dev)
    gb = torch.tensor([0, 0, 1, 1, 1, 0], device=dev)
    for _ in range(2):   # capture, then replay on new values
        ref = a._mest(uf, ub, gb, 2.0, 10.0)
        assert torch.equal(a._mest_graphed(uf, ub, gb, 2.0, 10.0), ref)
        uf, ub = uf + 0.3, ub - 0.2


def test_live_stored_rows(tmp_path):
    """tb_live: 'kicks' re-kicks the centres_kicked store's entries every step (training differs from the fixed store,
    stays finite) and is refused without that store; 'exact' trains on fresh exact draws of p."""
    tmp = str(tmp_path)
    kw = dict(tb_rows='centres_kicked', tb_copies=4, tb_kick_law='gauss', tb_noise=0.02, tb_steps=20, eval_iso=1)
    arm(tmp, 'off', **kw)
    a, _ = arm(tmp, 'kicks', tb_live='kicks', **kw)
    arm(tmp, 'exact', tb_live='exact', **kw)
    t0, t1, t2 = trace(tmp, 'off'), trace(tmp, 'kicks'), trace(tmp, 'exact')
    assert len(t0) == len(t1) == len(t2) > 0 and t1 != t0 and t2 != t0
    assert all(math.isfinite(x) for x in t1 + t2)
    assert a._tb_centres.shape == a.Xtb.shape and a._tb_modes.shape[0] == a.Xtb.shape[0]
    import pytest
    with pytest.raises(ValueError, match='tb_live kicks'):
        arm(tmp, 'bad', tb_live='kicks', tb_rows='anchors')


def test_replay_store_and_draws(tmp_path):
    """replay: live draws only every replay_live_every-th step (energy calls counted on those alone), the store fills
    with every live draw, every draw rule runs (with IW and staleness weights), evaluation draws are stored and counted
    under replay_eval, and the knobs are refused without replay or in a loss that cannot weight rows."""
    tmp = str(tmp_path)
    kw = dict(tb_steps=24, eval_every=12, center='mest', loss='pooled', tb_noise=0.0)
    a, s = arm(tmp, 'rp4', replay=1, replay_live_every=4, **kw)
    last = [json.loads(l) for l in open(os.path.join(tmp, 'rp4', 'metrics.jsonl'))][-1]
    # every live draw is stored and counted; live at least every 4th step (more while a condition's store is short)
    assert a._rb['admitted'] == last['calls'] and 6 * 4 * 8 <= last['calls'] < 24 * 4 * 8
    assert 0.25 <= last['replay_frac'] <= 0.75
    for sel in ('recent', 'resid', 'resid_pos', 'resid_neg', 'lowR', 'highR', 'lowq'):
        arm(tmp, f'rp_{sel}', replay=1, replay_live_every=3, replay_select=sel, replay_iw=1, replay_stale=1, **kw)
        assert all(math.isfinite(x) for x in trace(tmp, f'rp_{sel}'))
    a, _ = arm(tmp, 'rpev', replay=1, replay_live_every=4, replay_eval=1, **kw)
    assert a._rb['admitted'] > 6 * 4 * 8 and a._eval_calls > 0
    import pytest
    with pytest.raises(ValueError, match='knobs act only with replay 1'):
        arm(tmp, 'bad1', replay_select='resid', **kw)
    with pytest.raises(ValueError, match='replay weights'):
        arm(tmp, 'bad2', replay=1, replay_select='resid', replay_iw=1, tb_steps=4, center='mean')


def test_time_split_in_summary(tmp_path):
    """summary time_split: evaluation, pacing and training seconds add to the wall time; the training share is in
    [0, 1]; gpu_busy is None off CUDA."""
    _, s = arm(str(tmp_path), 'ts', eval_every=6, tb_steps=12, final_eval_samples=500)
    t = s['time_split']
    assert 0 <= t['train_share'] <= 1 and t['eval_s'] > 0 and t['gpu_busy'] is None
    assert abs(t['eval_s'] + t['step_sleep_s'] + t['train_s'] - t['wall_s']) < 0.5


def test_pace_follows_smoothed_util_without_ratchet(monkeypatch):
    """_pace (gpu_util_cap): a card reading that swings 0-100% around a mean below the cap leaves the pace at 0 (the
    earlier single-reading rule ratcheted it to its 0.5 s ceiling); a card held above the cap raises it, bounded by
    0.5 s; back below the cap it falls to 0."""
    import random
    import gpu_load
    a = run.Arm.__new__(run.Arm)
    a.cfg, a.dev = {'gpu_util_cap': 55.0}, torch.device('cuda')
    clock = [0.0]
    monkeypatch.setattr(run.time, 'time', lambda: clock[0])
    monkeypatch.setattr(run.time, 'sleep', lambda s: clock.__setitem__(0, clock[0] + s))
    rng = random.Random(0)
    reading = [0]
    monkeypatch.setattr(gpu_load, 'util', lambda index=0: reading[0])

    def steps(n, draw):
        for _ in range(n):
            reading[0] = draw()
            clock[0] += 0.1   # the step itself
            a._pace()
    # the 20 quantiles of a recorded 5 Hz card trace (zoo14, 3 runs, 2026-12-07): mean 46, 35% of readings above 55
    trace = [1, 9, 15, 19, 25, 28, 31, 36, 41, 43, 48, 51, 54, 58, 61, 66, 71, 81, 88, 97]
    steps(20000, lambda: rng.choice(trace))
    assert getattr(a, '_pace_s', 0.0) < 0.01, a._pace_s
    steps(5000, lambda: 90)
    assert 0.4 < a._pace_s <= 0.5
    steps(20000, lambda: 20)
    assert a._pace_s == 0.0


def test_graph_draws_equal_eager_draws(tmp_path):
    """graph_draws: the draws replayed from the captured graph are the eager draws bit for bit, on the capture call and
    on later replays after the weights move (CUDA only; on CPU _draw is flow.sample)."""
    if not torch.cuda.is_available():
        import pytest
        pytest.skip('CUDA graphs need a GPU')
    cfg = dict(run.DEFAULTS)
    cfg.update(SMALL, device='cuda', conditioner='transformer', tf_width=32, tf_layers=1, tf_heads=2, graph_draws=1,
               name='g', battery='test')
    a = run.Arm(cfg)
    c = a.C[torch.arange(64, device=a.dev) % a.C.shape[0]].float()
    for _ in range(3):
        torch.manual_seed(5)
        ref = a.flow.sample(64, c)
        torch.manual_seed(5)
        assert torch.equal(a._draw(64, c), ref)
        with torch.no_grad():
            for p in a.flow_params:
                p.add_(0.01 * torch.randn_like(p))


def test_shared_mle_start_gives_tb_the_producers_starting_weights(tmp_path, monkeypatch):
    """save_mle with tb_from_ema stores the averaged weights; a run loading it (init_from, zoo.py ZOO_SHARE_MLE) starts TB
    from exactly the weights the producing run started TB from."""
    tmp, seen = str(tmp_path), []

    def snap(self):
        seen.append([p.detach().clone() for p in self.flow_params])
    monkeypatch.setattr(run.Arm, 'run_tb', snap)
    path = os.path.join(tmp, 'starts', 's.pt')
    arm(tmp, 'producer', tb_from_ema=1, mle_ema=0.9, save_mle=path)
    assert os.path.exists(path) and not os.path.exists(path + '.part')
    arm(tmp, 'consumer', tb_from_ema=1, mle_ema=0.9, init_from=path)
    assert len(seen) == 2
    assert all(torch.equal(a, b) for a, b in zip(*seen))


def test_graph_density_equals_eager_density_and_grads():
    """graph_density: the replayed pair of density passes gives the eager values and, through its replayed backward,
    the eager gradients bit for bit, across weight changes (CUDA only)."""
    if not torch.cuda.is_available():
        import pytest
        pytest.skip('CUDA graphs need a GPU')
    cfg = dict(run.DEFAULTS)
    cfg.update(SMALL, device='cuda', conditioner='transformer', tf_width=32, tf_layers=1, tf_heads=2, tf_ckpt=0,
               graph_density=1, name='g', battery='test')
    a = run.Arm(cfg)
    g = torch.Generator(device='cuda').manual_seed(0)
    for _ in range(3):
        xf, xb = a.flow.sample(32, a.C[:4].repeat_interleave(8, 0).float()), a.X[:8]
        cf, cb = a.C[:4].repeat_interleave(8, 0).float(), a.C[a.cid[:8]].float()
        w = torch.rand(40, device='cuda', generator=g)
        out = []   # graphed first: a capture needs no eager density output (with its graph) alive
        for fn in (lambda: a._density(xf, cf, xb, cb), lambda: (a.flow.log_prob(xf, cf), a.flow.log_prob(xb, cb))):
            for p in a.flow_params:
                p.grad = None
            lf, lb = fn()
            (torch.cat([lf, lb]) * w).sum().backward()
            out.append((torch.cat([lf, lb]).detach().clone(),
                        [None if p.grad is None else p.grad.clone() for p in a.flow_params]))
            del lf, lb
        assert torch.equal(out[0][0], out[1][0])
        assert all((u is None and v is None) or torch.equal(u, v) for u, v in zip(out[0][1], out[1][1]))
        with torch.no_grad():
            for p in a.flow_params:
                p.add_(0.01 * torch.randn_like(p))


def test_nonfinite_gradient_skips_the_update(tmp_path, monkeypatch):
    """A TB step whose flow gradient norm is not finite takes no optimiser step (it is counted in nonfinite_steps):
    the weights stay finite. Before this guard one NaN step made every weight NaN and the next evaluation crashed."""
    real, n = torch.nn.utils.clip_grad_norm_, [0]

    def poisoned(params, max_norm, *a, **k):   # TB reads the unclipped norm with max_norm=inf: poison TB calls 3 and 7
        if max_norm != float('inf'):
            return real(params, max_norm, *a, **k)
        n[0] += 1
        if n[0] in (3, 7):
            for p in params:
                if p.grad is not None:
                    p.grad.fill_(float('nan'))
            return torch.tensor(float('nan'))
        return real(params, max_norm, *a, **k)

    monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', poisoned)
    a, s = arm(str(tmp_path), 'nan')
    assert n[0] >= 7
    assert all(bool(torch.isfinite(p).all()) for p in a.flow_params)
    rows = [json.loads(l) for l in open(os.path.join(str(tmp_path), 'nan', 'metrics.jsonl'))]
    assert rows[-1]['nonfinite_steps'] == 2
    assert math.isfinite(rows[-1]['train']['kl_med'])


def test_evaluate_survives_nonfinite_weights(tmp_path):
    """An evaluation of a flow whose weights are NaN (every draw non-finite) returns a record instead of raising
    (torch.quantile on an empty tensor used to crash it and lose the run's record)."""
    a, _ = arm(str(tmp_path), 'ok')
    with torch.no_grad():
        for p in a.flow_params:
            p.fill_(float('nan'))
    out = a.evaluate(a.C, a.cov, a.X, a.cid)
    assert out['nonfinite_q'] == 1.0


def test_reuse_cap_refreshes_spent_stored_rows(tmp_path):
    """tb_reuse_cap R: a stored row is re-kicked from its own minimum once TB has used it R times, each refresh counted
    in stored_calls; R 0 leaves the store fixed. The held-out-kick overfit sensor (ovf_tb_ho) is logged."""
    kw = dict(tb_rows='centres_kicked', tb_noise=0.05, tb_copies=4, tb_kick_law='gauss', tb_steps=40, eval_every=20)
    a0, _ = arm(str(tmp_path), 'fixed', **kw)
    a1, _ = arm(str(tmp_path), 'cap1', tb_reuse_cap=1, **kw)
    rows = lambda n: [json.loads(l) for l in open(os.path.join(str(tmp_path), n, 'metrics.jsonl'))]
    r0, r1 = rows('fixed')[-1], rows('cap1')[-1]
    n0 = r0['stored_rows']
    assert r0['stored_calls'] == n0                       # fixed store: each row scored once
    used = 40 * 4 * 2                                     # TB steps x conditions per step x stored rows per condition
    assert n0 < r1['stored_calls'] <= n0 + used           # R 1: every use (distinct rows per step) is replaced
    assert r1['stored_calls'] - n0 >= used // 2
    # the refreshed rows stay kicks of their own minima: same distance scale from the centres as the fixed store
    d0 = (a0.Xtb.double() - a0._tb_centres).norm(dim=1).mean()
    d1 = (a1.Xtb.double() - a1._tb_centres).norm(dim=1).mean()
    assert abs(float(d1 / d0) - 1.0) < 0.25
    assert not torch.equal(a0.Xtb, a1.Xtb)
    assert 'ovf_tb_ho' in json.dumps(rows('cap1'))


def test_condition_without_stored_rows_draws_none(tmp_path, monkeypatch):
    """A training condition whose prior found no basin has no stored row: TB draws none for it, and every stored row
    it scores carries its own condition (before 2026-12-10 the empty condition took the next condition's rows under
    its own label). Too many empty conditions for conds_per_step is refused."""
    orig = run.Arm._anchors

    def anchors(self, C, empty=(0, 3)):
        out = list(orig(self, C))
        cov = out[2].clone()
        cov[list(empty)] = False
        out[2] = cov
        return tuple(out)

    monkeypatch.setattr(run.Arm, '_anchors', anchors)
    kw = dict(tb_rows='centres_kicked', tb_noise=0.05, tb_copies=3, tb_kick_law='gauss', tb_steps=30)
    cfg = {**run.DEFAULTS, **SMALL, **kw, 'name': 'empty', 'battery': 'test'}
    a = run.Arm(cfg)
    seen = []
    log_r = a.t.log_r
    a.t.log_r = lambda x, c, *r, **k: (seen.append((x.detach().float().clone(), c.clone())), log_r(x, c, *r, **k))[1]
    s = a.run(os.path.join(str(tmp_path), 'empty'))
    assert set(a.cidtb.tolist()).isdisjoint({0, 3})
    n_hit = 0
    for x, cc in seen:   # rows that are stored rows must be scored under their own condition
        d = torch.cdist(x, a.Xtb.float())
        hit = d.min(1).values == 0
        if hit.any():
            own = a.C[a.cidtb[d.argmin(1)[hit]]].to(cc.dtype)
            assert torch.equal(cc[hit], own)
            n_hit += int(hit.sum())
    assert n_hit > 0
    last = [json.loads(l) for l in open(os.path.join(str(tmp_path), 'empty', 'metrics.jsonl'))][-1]
    assert last['stored_calls'] == last['stored_rows']   # the fixed store: each row scored once
    monkeypatch.setattr(run.Arm, '_anchors', lambda self, C: anchors(self, C, empty=(0, 1, 2, 3)))
    try:
        run.Arm({**cfg, 'name': 'empty4'}).run(os.path.join(str(tmp_path), 'empty4'))
        assert False, 'expected a refusal'
    except ValueError as e:
        assert 'no stored row' in str(e)


def test_replay_age_binned_readings(tmp_path):
    """replay on: the age-binned misfit gap and drift (log q0 - log q_now) on the sensor's replay rows are logged, with
    counts that cover every row, and the forward-row step statistics split by live / replay step; with the TB learning
    rate at 0 q never moves, so every drift reads 0 (it measures q's movement on the stored rows, nothing else)."""
    kw = dict(replay=1, center='mest', replay_live_every=4, tb_steps=60, eval_every=20)
    arm(str(tmp_path), 'move', **kw)
    arm(str(tmp_path), 'still', tb_lr=0.0, **kw)
    rows = lambda n: [json.loads(l) for l in open(os.path.join(str(tmp_path), n, 'metrics.jsonl'))]
    nb = len(run.REPLAY_AGE_EDGES) + 1
    mv = [r for r in rows('move') if 'rp_drift' in r]
    assert mv and all(math.isfinite(r['rp_drift']) and 0 <= r['rp_drift_tail'] <= 1 for r in mv)
    for r in mv:
        bins = [j for j in range(nb) if f'rp_n_a{j}' in r]
        assert bins and all(math.isfinite(r[f'rp_gap_a{j}']) and math.isfinite(r[f'rp_drift_a{j}']) for j in bins)
    assert any('sat_f_live' in r and 'sat_f_rp' in r and 'coef_f_live' in r and 'coef_f_rp' in r for r in rows('move'))
    assert not any(k in r for r in rows('move') for k in ('rp_memo', 'rp_stale', 'replay_k', 'reuse_R', 'rp_shift'))
    st = [r for r in rows('still') if 'rp_drift' in r]
    assert st and all(abs(r['rp_drift']) < 1e-3 and all(abs(r[f'rp_drift_a{j}']) < 1e-3 for j in range(nb)
                                                         if f'rp_drift_a{j}' in r) for r in st)


def test_retired_controller_keys_are_refused():
    """the refresh controller's keys are retired: a config naming one is refused, in run.Arm and on the command line."""
    cfg = dict(run.DEFAULTS)
    cfg.update(SMALL, name='x', battery='test', refresh_ctl=1)
    try:
        run.Arm(cfg)
    except ValueError as e:
        assert 'retired' in str(e)
    else:
        raise AssertionError('refresh_ctl was accepted')
    for k in run.RETIRED:
        assert k not in run.DEFAULTS
    try:
        run.parse(['--name', 'x', 'ctl_window=3'])
    except SystemExit as e:
        assert 'retired' in str(e)
    else:
        raise AssertionError('ctl_window on the command line was accepted')


def test_bridge_and_reverse_level_estimators():
    """bridge_log_z: exact when log w is constant on both sides; on draws of a known pair (q = N(0, 1), p = N(0, 2^2),
    log Z = log 2 for R = 2 N(0, 2^2)) it lands near log Z and between the forward log-mean-exp (low) and the reverse
    one (high), with groups handled independently and a group without stored rows falling back to the forward one."""
    g = torch.Generator().manual_seed(0)
    lf = torch.full((2, 50), 1.3, dtype=torch.float64)
    lb = torch.full((30,), 1.3, dtype=torch.float64)
    gb = torch.cat([torch.zeros(10, dtype=torch.long), torch.ones(20, dtype=torch.long)])
    assert torch.allclose(run.bridge_log_z(lf, lb, gb), torch.full((2,), 1.3, dtype=torch.float64), atol=1e-10)
    nq = torch.distributions.Normal(0.0, 1.0)
    npp = torch.distributions.Normal(0.0, 2.0)

    def logw(x):
        return (math.log(2.0) + npp.log_prob(x) - nq.log_prob(x)).double()
    xf = torch.randn(3, 4000, generator=g, dtype=torch.float64)
    xb = 2.0 * torch.randn(2 * 4000, generator=g, dtype=torch.float64)
    gb = torch.cat([torch.zeros(4000, dtype=torch.long), torch.ones(4000, dtype=torch.long)])
    lf, lb = logw(xf), logw(xb)
    br = run.bridge_log_z(lf, lb, gb)
    fwd = run.lme(lf, 1)
    rev = -run.group_lme(-lb, gb, 3)
    assert abs(float(br[0]) - math.log(2.0)) < 0.05 and abs(float(br[1]) - math.log(2.0)) < 0.05
    assert float(br[2]) == float(fwd[2])                                  # no stored rows: forward fallback
    assert float(run.group_lme(-lb, gb, 3)[2]) == -float('inf')          # an empty group's log-mean-exp
    for i in (0, 1):
        assert float(fwd[i]) - 0.02 <= float(br[i]) <= float(rev[i]) + 0.02


def test_bracket_head_targets_run_and_log(tmp_path):
    """Each new head target trains the level head under the pooled loss with center head, logs the target's offset
    from log Z, and a stored-row target on a loss without stored rows is refused."""
    tmp = str(tmp_path)
    for ht in ('rlme', 'bridge', 'mix'):
        _, s = arm(tmp, ht, loss='pooled', center='head', head_target=ht, eval_every=6)
        m = [json.loads(l) for l in open(os.path.join(tmp, ht, 'metrics.jsonl'))]
        assert any('head_tgt_err' in r and math.isfinite(r['head_tgt_err']) for r in m), ht
    cfg = dict(run.DEFAULTS)
    # with replay, the target is read on live steps only (12 TB steps, live every 4: 3 live steps logged)
    a, _ = arm(tmp, 'replay_bridge', loss='pooled', center='head', head_target='bridge', replay=1,
               replay_live_every=4, eval_every=1000)
    assert torch.isfinite(a._head_cache).any()
    for kw in (dict(loss='vargrad'), dict(loss='pooled', center='mean')):   # no stored rows / head not in the loss
        cfg = dict(run.DEFAULTS)
        cfg.update(SMALL, name='x', battery='test', head_target='bridge', **kw)
        try:
            run.Arm(cfg)
        except ValueError as e:
            assert 'head_target' in str(e)
        else:
            raise AssertionError(f'head_target bridge accepted with {kw}')


def test_replay_never_sets_the_level(tmp_path):
    """Owner rule 2026-12-09: the level's forward part comes from fresh draws only. Under replay, every per-step
    level a replay step uses is the one its conditions' last live step computed; a level computed inside the loss from
    its own rows is refused with replay."""
    tmp = str(tmp_path)
    for center in ('mest', 'fwd_median'):
        cfg = dict(run.DEFAULTS)
        cfg.update(SMALL, name=center, battery='test', loss='pooled', center=center, replay=1, replay_live_every=4,
                   conds_per_step=8)   # every condition every step: each replay step's conditions all have a live level
        a = run.Arm(cfg)
        calls, orig = [], a._fresh_level

        def rec(L, ci, live, orig=orig, calls=calls):
            before = a._lvl_cache.clone()
            out = orig(L, ci, live)
            calls.append((live, ci.clone(), L.clone(), out.clone(), before))
            return out
        a._fresh_level = rec
        a.run(os.path.join(tmp, center))
        lives = [x for x in calls if x[0]]
        reps = [x for x in calls if not x[0]]
        assert lives and reps, (center, len(lives), len(reps))
        for live, ci, L, out, before in lives:
            assert torch.equal(out, L)
        last = {}
        for live, ci, L, out, before in calls:
            if live:
                for k, j in enumerate(ci.tolist()):
                    last[j] = float(L[k])
            else:
                assert torch.equal(out, before[ci])   # the cached live level, not this step's
                for k, j in enumerate(ci.tolist()):
                    assert float(out[k]) == last[j]
                assert not torch.equal(out, L), center   # the replay rows' own level differs: the rule acted
    for kw in (dict(loss='vargrad'), dict(loss='pooled', center='mean'), dict(loss='pooled', center='fwd_mean')):
        cfg = dict(run.DEFAULTS)
        cfg.update(SMALL, name='x', battery='test', replay=1, **kw)
        try:
            run.Arm(cfg)
        except ValueError as e:
            assert 'fresh draws only' in str(e)
        else:
            raise AssertionError(f'replay accepted with {kw}')


GW_KEYS = ('gw_n', 'gw_rho', 'gw_rho_se', 'gw_null', 'gw_null_se', 'gw_stored', 'gw_nu', 'gw_bsimple')


def test_grad_probe_frozen_policy_reads_one(tmp_path):
    """grad_probe on a frozen policy (tb_lr 0): every replay row is an exact draw of the current q, so a replay
    gradient is worth a fresh one, and the null (a held-out fresh third) reads 1 by construction. Success: pooled over
    the run (one eval, ~100 probed live steps, 48 draws per condition), gw_rho and gw_null within 4 standard errors +
    0.05 of 1 in the raw metric, and within 4 SE + 0.15 in SOAP's metric (_p)."""
    tmp = str(tmp_path)
    arm(tmp, 'frozen', replay=1, center='mest', replay_live_every=2, grad_probe=1, tb_lr=0.0, tb_opt='soap',
        tb_steps=200, eval_every=100_000, fwd_per_cond=48, tb_seed=0)
    r = [json.loads(l) for l in open(os.path.join(tmp, 'frozen', 'metrics.jsonl'))]
    r = [x for x in r if x.get('gw_n')][-1]
    assert r['gw_n'] >= 80 and r['gw_n_p'] >= 80, r['gw_n']
    for suf, slack in (('', 0.05), ('_p', 0.15)):
        for k in ('gw_rho', 'gw_null'):
            v, se = r[k + suf], r[f'{k}_se{suf}']
            assert math.isfinite(se) and se > 0, (k + suf, se)
            assert abs(v - 1.0) < 4 * se + slack, (k + suf, v, se)


def test_grad_probe_logs_and_leaves_training_unchanged(tmp_path):
    """grad_probe 1 logs every gw_* reading (raw and _p) and trains exactly as grad_probe 0: the same TB loss trace
    (its passes use torch.autograd.grad, draw nothing from the training streams, and reuse the replay sensor's rows),
    with Adam and with SOAP."""
    tmp = str(tmp_path)
    kw = dict(replay=1, center='mest', replay_live_every=2, tb_steps=40, eval_every=20, tb_seed=0, beta_fwd=2.0)
    for o in ('adam', 'soap'):
        arm(tmp, f'off_{o}', tb_opt=o, **kw)
        arm(tmp, f'on_{o}', tb_opt=o, grad_probe=1, **kw)
        a, b = trace(tmp, f'off_{o}'), trace(tmp, f'on_{o}')
        assert len(a) == len(b) > 0 and a == b, o
        m = [json.loads(l) for l in open(os.path.join(tmp, f'on_{o}', 'metrics.jsonl'))]
        got = [x for x in m if x.get('gw_n')]
        assert got and all(k + suf in got[-1] for k in GW_KEYS for suf in ('', '_p')), (o, got[-1] if got else m)
        assert all(math.isfinite(got[-1][k]) for k in got[-1] if k.startswith('gw_'))
        m0 = [json.loads(l) for l in open(os.path.join(tmp, f'off_{o}', 'metrics.jsonl'))]
        assert not any(k.startswith('gw_') for x in m0 for k in x)


def test_grad_probe_refusals():
    """grad_probe is refused where it would compare nothing (replay 0) or take a second backward through the graphed
    density (graph_density 1)."""
    for kw, msg in ((dict(replay=0), 'needs replay 1'), (dict(replay=1, graph_density=1), 'graph_density')):
        cfg = dict(run.DEFAULTS)
        cfg.update(SMALL, name='x', battery='test', grad_probe=1, center='mest', **kw)
        try:
            run.Arm(cfg)
        except ValueError as e:
            assert msg in str(e), str(e)
        else:
            raise AssertionError(f'grad_probe accepted with {kw}')


DIR_KEYS = tuple(f'dir_{q}{suf}' for q in ('null_live', 'null_rp', 'cos', 'rel', 'ratio') for suf in ('', '_p')) + (
    'gn_live', 'gn_rp', 'clip_live', 'clip_rp')


def test_dir_probe_frozen_policy_reads_one(tmp_path):
    """dir_probe on a frozen policy (tb_lr 0): every replay row is an exact draw of the unchanged q, so live and replay
    steps' gradients estimate one expectation. The stored side's knee is cut to 0.1 nat (beta; fresh knee beta_fwd 10)
    so the step gradient is the forward rows' and the stored rows' common term cannot make the agreement. 400 TB steps,
    replay_live_every 4 (~100 live, ~300 replay steps), dir_window 400 (the run's length). Success: the halves resolve
    the mean gradient (raw nulls >= 0.95, metric nulls >= 0.85), and then dir_rel within 0.05 of 1 raw and 0.1 in
    SOAP's metric, |R| / |L| within 0.1 of 1: with half-buffer reliability n, the averages' noise share is about 1 - n,
    so a deviation beyond it would be a real difference in direction, not averaging noise."""
    tmp = str(tmp_path)
    arm(tmp, 'frozen', replay=1, center='mest', dir_probe=1, dir_window=400, tb_lr=0.0, tb_opt='soap', tb_steps=400,
        eval_every=100_000, fwd_per_cond=48, beta=0.1, beta_fwd=10.0, tb_seed=0)
    r = [json.loads(l) for l in open(os.path.join(tmp, 'frozen', 'metrics.jsonl'))]
    r = [x for x in r if x.get('dir_rel') is not None][-1]
    print({k: r[k] for k in DIR_KEYS})
    for suf, floor, slack in (('', 0.95, 0.05), ('_p', 0.85, 0.1)):
        assert r[f'dir_null_live{suf}'] >= floor and r[f'dir_null_rp{suf}'] >= floor, (suf, r)
        assert abs(r[f'dir_rel{suf}'] - 1.0) < slack, (suf, r[f'dir_rel{suf}'])
        assert abs(r[f'dir_ratio{suf}'] - 1.0) < 0.1, (suf, r[f'dir_ratio{suf}'])


def test_dir_probe_logs_and_leaves_training_unchanged(tmp_path):
    """dir_probe 1 trains exactly as dir_probe 0 (the same TB loss trace; it reads .grad and draws nothing), with Adam
    and with SOAP and with the adaptive clip acting; after the first window every dir_* / gn_* / clip_* reading is
    logged and finite, and the clip shares are shares."""
    tmp = str(tmp_path)
    kw = dict(replay=1, center='mest', tb_steps=120, eval_every=60, fwd_per_cond=24, tb_seed=0, beta_fwd=2.0,
              tb_clip_rel=1.2, tb_clip_warm=10)
    for o in ('adam', 'soap'):
        arm(tmp, f'off_{o}', tb_opt=o, **kw)
        arm(tmp, f'on_{o}', tb_opt=o, dir_probe=1, dir_window=60, **kw)
        a, b = trace(tmp, f'off_{o}'), trace(tmp, f'on_{o}')
        assert len(a) == len(b) > 0 and a == b, o
        m = [json.loads(l) for l in open(os.path.join(tmp, f'on_{o}', 'metrics.jsonl'))]
        last = [x for x in m if x.get('step', 0) > 60 and 'dir_cos' in x]
        assert last, (o, m[-1])
        assert all(last[-1].get(k) is not None and math.isfinite(last[-1][k]) for k in DIR_KEYS), (o, last[-1])
        assert all(0.0 <= last[-1][k] <= 1.0 for k in ('clip_live', 'clip_rp'))
        m0 = [json.loads(l) for l in open(os.path.join(tmp, f'off_{o}', 'metrics.jsonl'))]
        assert not any(k.startswith(('dir_', 'gn_', 'clip_')) for x in m0 for k in x)


def test_dir_probe_refusals():
    """dir_probe is refused without replay (no replay steps to compare) or with replay_live_every 1, and dir_window
    without dir_probe."""
    for kw, msg in ((dict(replay=0, dir_probe=1), 'needs replay 1'),
                    (dict(replay=1, replay_live_every=1, dir_probe=1), 'no replay steps'),
                    (dict(replay=1, dir_window=64), 'dir_window acts only')):
        cfg = dict(run.DEFAULTS)
        cfg.update(SMALL, name='x', battery='test', center='mest', **kw)
        try:
            run.Arm(cfg)
        except ValueError as e:
            assert msg in str(e), str(e)
        else:
            raise AssertionError(f'dir_probe accepted with {kw}')


# continuous stored-row refresh (tb_refresh_n, tb_store_cap) and the store-overfit controller (ovf_target)
REFRESH_KW = dict(tb_rows='centres_kicked', tb_noise=0.05, tb_copies=4, tb_kick_law='gauss')


def _wrapped_dist(a, x, ctr):
    """Each row's distance from its centre, circular rows wrapped (period 2, as Arm._mirror)."""
    d = x.double() - ctr.double()
    d = torch.where(a.t.circ, d - 2.0 * torch.round(d / 2.0), d)
    return d.norm(dim=1)


def test_refresh_in_and_out_keeps_size_and_counts_calls(tmp_path):
    """tb_refresh_n 4, no cap (replace in place): the store keeps its initial size, and with replay off (every step
    live) stored_calls = initial rows + exactly 4 x TB steps so far at every eval (an integer n leaves no carry).
    Refreshed rows are kicks of their own minima: their mean distance from their centres is within 25% of the fixed
    store's, and so is the fresh twins'. The idle-binned overfit counts cover only rows used at least once."""
    tmp = str(tmp_path)
    a0, _ = arm(tmp, 'fixed', tb_steps=40, eval_every=10, **REFRESH_KW)
    a1, _ = arm(tmp, 'inout', tb_steps=40, eval_every=10, tb_refresh_n=4.0, **REFRESH_KW)
    n0 = a0.Xtb.shape[0]
    rows = [json.loads(l) for l in open(os.path.join(tmp, 'inout', 'metrics.jsonl'))]
    tb = [r for r in rows if r['phase'] == 'tb']
    assert tb and a1.Xtb.shape[0] == n0 and a1._st['cap'] == n0
    for r in tb:
        k = r['step'] - a1.mle_steps
        assert r['store_rows'] == n0 and r['refresh_n'] == 4.0
        assert r['refresh_calls'] == 4 * k and r['stored_calls'] == r['stored_rows'] + 4 * k, (k, r['stored_calls'])
        assert r['twin_calls'] == r['refresh_calls']
        nb = sum(r['train'][f'ovf_idle_n{j}'] for j in range(len(run.OVF_IDLE_EDGES) + 1))
        assert 0 < nb <= n0
    assert nb == int((a1._tb_last >= 0).sum())   # the last eval: every row used at least once, no other
    d0 = _wrapped_dist(a0, a0.Xtb, a0._tb_centres).mean()
    d1 = _wrapped_dist(a1, a1.Xtb, a1._tb_centres).mean()
    dh = _wrapped_dist(a1, a1.Xho2_tb, a1._tb_centres).mean()
    assert abs(float(d1 / d0) - 1.0) < 0.25 and abs(float(dh / d0) - 1.0) < 0.25, (float(d0), float(d1), float(dh))
    assert not torch.equal(a0.Xtb, a1.Xtb)
    assert torch.equal(a1.t.mu(a1.C)[a1.cidtb, a1._tb_modes].to(a1._tb_centres.dtype), a1._tb_centres)


def test_refresh_growth_to_cap_and_aligned_draw(tmp_path, monkeypatch):
    """tb_store_cap 2 x the initial size, tb_refresh_n 4: the store grows by exactly 4 rows per live step until the cap,
    then stays there (store_rows = min(n0 + 4 k, 2 n0) at TB step k). Every stored row the step scores (log R
    intercepted, as test_condition_without_stored_rows_draws_none) is scored under its own condition, appended rows
    included; each row's twin and centre belong to the row's own condition and minimum, at the kick scale."""
    tmp = str(tmp_path)
    cfg = {**run.DEFAULTS, **SMALL, **REFRESH_KW, 'tb_steps': 30, 'eval_every': 5, 'tb_refresh_n': 4.0,
           'name': 'grow', 'battery': 'test'}
    a0, _ = arm(tmp, 'probe', tb_steps=1, **REFRESH_KW)
    n0 = a0.Xtb.shape[0]
    cfg['tb_store_cap'] = 2 * n0
    a = run.Arm(cfg)
    seen = []
    log_r = a.t.log_r
    a.t.log_r = lambda x, c, *r, **k: (seen.append((x.detach().float().clone(), c.clone())), log_r(x, c, *r, **k))[1]
    a.run(os.path.join(tmp, 'grow'))
    tb = [r for r in (json.loads(l) for l in open(os.path.join(tmp, 'grow', 'metrics.jsonl'))) if r['phase'] == 'tb']
    assert tb[-1]['store_rows'] == 2 * n0 and a.Xtb.shape[0] == 2 * n0
    for r in tb:
        assert r['store_rows'] == min(n0 + 4 * (r['step'] - a.mle_steps), 2 * n0), r['store_rows']
    assert a._st['X'].shape[0] == 2 * n0   # allocated once at the cap
    n_hit = n_app = 0
    for x, cc in seen:
        d = torch.cdist(x, a.Xtb.float(), compute_mode='donot_use_mm_for_euclid_dist')
        hit = d.min(1).values == 0
        if hit.any():
            j = d.argmin(1)[hit]
            assert torch.equal(cc[hit], a.C[a.cidtb[j]].to(cc.dtype))
            n_hit += int(hit.sum())
            n_app += int((j >= n0).sum())
    assert n_hit > 0 and n_app > 0, (n_hit, n_app)
    assert torch.equal(a.t.mu(a.C)[a.cidtb, a._tb_modes].to(a._tb_centres.dtype), a._tb_centres)
    dr = _wrapped_dist(a, a.Xtb, a._tb_centres)
    dh = _wrapped_dist(a, a.Xho2_tb, a._tb_centres)
    assert abs(float(dh.mean() / dr.mean()) - 1.0) < 0.25 and not torch.equal(a.Xho2_tb, a.Xtb)
    # the order / counts / starts grouping saw only live rows: the counts per condition sum to the live size
    assert int(torch.bincount(a.cidtb, minlength=a.C.shape[0]).sum()) == a.Xtb.shape[0]


def test_idle_binned_overfit_counts(tmp_path):
    """ovf_idle_n<j> counts the rows in each idle bin (TB steps since last use: <64, 64-256, 256-1024, >=1024), leaving
    out rows never used, with every row read when the store holds under 4,096."""
    a, _ = arm(str(tmp_path), 'idle', tb_steps=2, tb_refresh_n=1.0, **REFRESH_KW)
    n = a.Xtb.shape[0]
    idle = torch.tensor([0, 63, 64, 255, 256, 1023, 1024, 5000, -1])   # -1: never used
    a._tb_s = 6000
    lst = torch.where(idle[torch.arange(n) % len(idle)] >= 0, 6000 - idle[torch.arange(n) % len(idle)], -1)
    a._st['last'][:n] = lst
    out = a.overfit_stats()
    want = [0, 0, 0, 0]
    for i in range(n):
        v = int(idle[i % len(idle)])
        if v >= 0:
            want[sum(v >= e for e in run.OVF_IDLE_EDGES)] += 1
    assert [out[f'ovf_idle_n{j}'] for j in range(4)] == want, (out, want)


def test_ovf_controller_rule():
    """_ovf_control: attack x1.3 (at least 1, at most n_max) while above tau and not falling; hold when above tau but
    falling, between tau / 2 and tau, or on a missing / non-finite reading; release / 1.1 below tau / 2."""
    f = run.Arm._ovf_control
    assert f(0.0, 0.5, None, 0.1, 8) == (1.0, 1)
    assert f(2.0, 0.5, 0.4, 0.1, 8) == (2.6, 1)
    assert f(7.0, 0.5, 0.5, 0.1, 8) == (8.0, 1)                       # clamped at n_max
    assert f(2.0, 0.5, 0.6, 0.1, 8) == (2.0, 0)                       # above tau but falling: hold
    assert f(2.0, 0.07, 0.01, 0.1, 8) == (2.0, 0)                     # in [tau / 2, tau]: hold
    assert f(2.0, None, 0.6, 0.1, 8) == (2.0, 0) and f(2.0, float('nan'), None, 0.1, 8) == (2.0, 0)
    n, a_ = f(2.2, 0.01, 0.5, 0.1, 8)
    assert a_ == -1 and abs(n - 2.0) < 1e-12
    n, k = 1.0, 0                                                       # attack reaches n_max in the bound's count
    while n < 64:
        n, _ = f(n, 1.0, 1.0, 0.1, 64)
        k += 1
    assert k <= math.ceil(math.log(64) / math.log(1.3))


def test_ovf_controller_attacks_and_releases(tmp_path, monkeypatch):
    """ovf_target in a run: tau 1e-6 with a reading held above it (a constant 1 nat: never falling) drives n from n0 up
    to n_max (bwd_per_cond x conds_per_step = 8 with replay off) and keeps it there; tau 100 (every real reading far
    below tau / 2) releases n by / 1.1 at every eval toward 0. Both runs finish every TB step; each eval logs the
    controller's n and action, and the next interval runs at that n."""
    tmp = str(tmp_path)
    orig = run.Arm.overfit_stats
    monkeypatch.setattr(run.Arm, 'overfit_stats', lambda self: {**orig(self), 'ovf_tb_ho': 1.0})
    _, s = arm(tmp, 'tiny', tb_steps=60, eval_every=3, ovf_target=1e-6, tb_refresh_n=1.0, **REFRESH_KW)
    monkeypatch.setattr(run.Arm, 'overfit_stats', orig)
    _, s2 = arm(tmp, 'huge', tb_steps=60, eval_every=3, ovf_target=100.0, tb_refresh_n=4.0, **REFRESH_KW)
    assert s['tb_steps_done'] == 60 and s2['tb_steps_done'] == 60
    tb = lambda n: [r for r in (json.loads(l) for l in open(os.path.join(tmp, n, 'metrics.jsonl'))) if r['phase'] == 'tb']
    t = tb('tiny')
    ns = [r['ovf_ctl_n'] for r in t]
    assert all(r['ovf_ctl_act'] == 1 for r in t)
    assert ns == sorted(ns) and ns[-1] == 8.0 and ns.index(8.0) <= math.ceil(math.log(8) / math.log(1.3)) + 1
    assert all(t[i + 1]['refresh_n'] == t[i]['ovf_ctl_n'] for i in range(len(t) - 1))
    h = tb('huge')
    assert all(r['ovf_ctl_act'] == -1 for r in h), [r['train'].get('ovf_tb_ho') for r in h]
    assert all(abs(r['ovf_ctl_n'] - 4.0 / 1.1 ** (i + 1)) < 1e-3 for i, r in enumerate(h))


def test_ovf_sensor_every_reads_slots_and_counts_their_twins(tmp_path):
    """ovf_sensor_every 4 with a fixed refresh count (no controller; the 64-row test store gives 16 sensor slots, the
    reading's minimum): training is unchanged (same stored rows, same losses at every eval: the sensor only reads), the
    held-out overfit reading is still logged, and twin_calls counts only the refreshed rows landing in sensor slots
    (index a multiple of 4), so it is above 0 and below refresh_calls. Fewer than 16 sensor slots (8 on 64 rows) is
    refused when the store is built: the reading would always be missing and the controller would never act."""
    tmp = str(tmp_path)
    a1, _ = arm(tmp, 'all', tb_steps=40, eval_every=10, tb_refresh_n=4.0, **REFRESH_KW)
    a8, _ = arm(tmp, 'every4', tb_steps=40, eval_every=10, tb_refresh_n=4.0, ovf_sensor_every=4, **REFRESH_KW)
    tb = lambda n: [r for r in (json.loads(l) for l in open(os.path.join(tmp, n, 'metrics.jsonl'))) if r['phase'] == 'tb']
    r1, r8 = tb('all'), tb('every4')
    assert torch.equal(a1.Xtb, a8.Xtb)
    assert [r['loss'] for r in r1] == [r['loss'] for r in r8]
    assert all(r['train'].get('ovf_tb_ho') is not None for r in r8)
    assert r8[-1]['refresh_calls'] == r1[-1]['refresh_calls'] == r1[-1]['twin_calls']
    assert 0 < r8[-1]['twin_calls'] < r8[-1]['refresh_calls']
    with pytest.raises(ValueError, match='fewer than 16 sensor'):
        arm(tmp, 'every8', tb_steps=10, eval_every=5, ovf_target=0.1, ovf_sensor_every=8, **REFRESH_KW)


def test_refresh_refusals(tmp_path):
    """The refresh knobs are refused where they would do nothing or fight another refresh rule; a cap below the
    initial store is refused when the store is built."""
    for kw, msg in ((dict(tb_refresh_n=2.0, tb_reuse_cap=2, **REFRESH_KW), 'two refresh rules'),
                    (dict(ovf_target=0.1, tb_reuse_cap=2, **REFRESH_KW), 'two refresh rules'),
                    (dict(tb_refresh_n=2.0), 'centres_kicked'),
                    (dict(tb_refresh_n=2.0, tb_live='kicks', **{k: v for k, v in REFRESH_KW.items()}), 'tb_live off'),
                    (dict(tb_store_cap=500, **REFRESH_KW), 'tb_store_cap acts only'),
                    (dict(ovf_n_max=8, tb_refresh_n=1.0, **REFRESH_KW), 'ovf_n_max bounds'),
                    (dict(ovf_target=0.1, eval_every=1000, **REFRESH_KW), 'eval cadence'),
                    (dict(tb_refresh_n=-1.0, **REFRESH_KW), '>= 0'),
                    (dict(ovf_sensor_every=8, **REFRESH_KW), 'ovf_sensor_every picks'),
                    (dict(ovf_sensor_every=0, tb_refresh_n=1.0, **REFRESH_KW), 'ovf_sensor_every 0')):
        cfg = {**run.DEFAULTS, **SMALL, **kw, 'name': 'x', 'battery': 'test'}
        try:
            run.Arm(cfg)
        except ValueError as e:
            assert msg in str(e), (kw, str(e))
        else:
            raise AssertionError(f'accepted {kw}')
    cfg = {**run.DEFAULTS, **SMALL, **REFRESH_KW, 'tb_refresh_n': 2.0, 'tb_store_cap': 3, 'name': 'small_cap',
           'battery': 'test'}
    try:
        run.Arm(cfg).run(os.path.join(str(tmp_path), 'small_cap'))
    except ValueError as e:
        assert 'below the initial store size' in str(e)
    else:
        raise AssertionError('a cap below the initial store was accepted')


# replay age ceiling (replay_max_age) and the replay-gap tether on the cadence (rp_gap_floor)
RP_KW = dict(replay=1, center='mest', replay_live_every=4)


def _tb_rows(tmp, name):
    return [r for r in (json.loads(l) for l in open(os.path.join(tmp, name, 'metrics.jsonl'))) if r['phase'] == 'tb']


def test_replay_max_age_bounds_drawn_rows(tmp_path, monkeypatch):
    """replay_max_age A: no replay row drawn (training's _rb_draw or the sensor's _rb_draw_uniform) is older than A TB
    steps, and the logged rp_age_max_seen says so; a tiny A forces live steps (a drawn condition without a batch of
    young rows is live), so the replay share falls below the same run's without the ceiling."""
    tmp, A = str(tmp_path), 6
    ages, o_d, o_u = [], run.Arm._rb_draw, run.Arm._rb_draw_uniform

    def draw(self, ci, n, step):
        idx, w = o_d(self, ci, n, step)
        ages.append(int((step - self._rb['birth'][idx]).max()))
        return idx, w

    def draw_u(self, ci, n, step=None):
        idx = o_u(self, ci, n, step)
        ages.append(int((step - self._rb['birth'][idx]).max()))
        return idx
    monkeypatch.setattr(run.Arm, '_rb_draw', draw)
    monkeypatch.setattr(run.Arm, '_rb_draw_uniform', draw_u)
    arm(tmp, 'age6', replay_max_age=A, tb_steps=60, eval_every=20, **RP_KW)
    assert len(ages) > 10 and max(ages) <= A, (len(ages), max(ages))
    t = _tb_rows(tmp, 'age6')
    assert all(r['rp_age_max_seen'] <= A for r in t if 'rp_age_max_seen' in r) and any('rp_age_max_seen' in r for r in t)
    assert all(0.0 <= r['rp_eligible_frac'] <= 1.0 for r in t)
    monkeypatch.undo()
    kw = dict(tb_steps=48, eval_every=48, **RP_KW)
    arm(tmp, 'free', **kw)
    arm(tmp, 'age1', replay_max_age=1, **kw)
    f_free, f_age = _tb_rows(tmp, 'free')[-1]['replay_frac'], _tb_rows(tmp, 'age1')[-1]['replay_frac']
    assert f_age < 0.5 * f_free, (f_age, f_free)
    assert not any(k in _tb_rows(tmp, 'free')[-1] for k in ('rp_age_max_seen', 'rp_eligible_frac', 'k_eff'))


def test_replay_max_age_that_never_binds_leaves_training_unchanged(tmp_path):
    """A ceiling above every row's age filters nothing: the same draws on the same generator, so the same trace."""
    tmp = str(tmp_path)
    kw = dict(tb_steps=40, eval_every=20, **RP_KW)
    arm(tmp, 'off', **kw)
    arm(tmp, 'wide', replay_max_age=1000, **kw)
    assert trace(tmp, 'off') == trace(tmp, 'wide') and len(trace(tmp, 'off')) >= 4


def test_tether_rule():
    """_tether_control: tighten / 1.3 (at least 1) below the floor; release x 1.1 (at most k) above floor / 2; hold in
    [floor, floor / 2] or on a missing / non-finite reading; bounded in [1, k] both ways in the stated counts."""
    f = run.Arm._tether_control
    assert f(4.0, -0.5, -0.1, 4) == (4.0 / 1.3, 1)
    assert f(1.2, -0.5, -0.1, 4) == (1.0, 1)                          # clamped at 1
    assert f(2.0, 0.0, -0.1, 4) == (2.2, -1)
    assert f(3.9, -0.01, -0.1, 4) == (4.0, -1)                        # clamped at k
    assert f(2.0, -0.07, -0.1, 4) == (2.0, 0)                         # in [floor, floor / 2]: hold
    assert f(2.0, -0.1, -0.1, 4) == (2.0, 0) and f(2.0, -0.05, -0.1, 4) == (2.0, 0)   # the band's edges hold
    assert f(2.0, None, -0.1, 4) == (2.0, 0) and f(2.0, float('nan'), -0.1, 4) == (2.0, 0)
    k_eff, n = 16.0, 0
    while k_eff > 1.0:
        k_eff, _ = f(k_eff, -1.0, -0.1, 16)
        n += 1
    assert n <= math.ceil(math.log(16) / math.log(1.3))
    n = 0
    while k_eff < 16.0:
        k_eff, _ = f(k_eff, 0.0, -0.1, 16)
        n += 1
    assert n <= math.ceil(math.log(16) / math.log(1.1))


def test_tether_tightens_to_every_step_live_and_releases(tmp_path, monkeypatch):
    """rp_gap_floor in a run, with the reading patched: a constant -1 nat (floor -0.1) tightens k_eff at every eval to 1,
    and from then on every step is live (replay_frac 0); then a constant 0 releases it at every eval back to k = 4,
    and replay steps return. A reading inside [floor, floor / 2] holds k_eff at k and trains exactly as the run without
    the tether."""
    tmp = str(tmp_path)
    monkeypatch.setattr(run.Arm, '_tether_reading', lambda self, extra: -1.0 if self.step - self.mle_steps <= 40 else 0.0)
    _, s = arm(tmp, 'teth', rp_gap_floor=-0.1, tb_steps=120, eval_every=4, **RP_KW)
    assert s['tb_steps_done'] == 120
    t = _tb_rows(tmp, 'teth')
    tight, rel = t[:10], t[10:]
    assert all(r['rp_tether_act'] == 1 for r in tight) and all(r['rp_tether_act'] == -1 for r in rel)
    ks = [r['k_eff'] for r in t]
    i1 = ks.index(1.0)
    assert i1 <= math.ceil(math.log(4) / math.log(1.3)) and ks[i1:10] == [1.0] * (10 - i1)
    assert all(t[i + 1]['replay_frac'] == 0.0 for i in range(i1, 10))   # every step live once round(k_eff) = 1
    assert ks[-1] == 4.0 and t[-1]['replay_frac'] > 0
    monkeypatch.setattr(run.Arm, '_tether_reading', lambda self, extra: -0.07)
    kw = dict(tb_steps=40, eval_every=8, **RP_KW)
    arm(tmp, 'hold', rp_gap_floor=-0.1, **kw)
    arm(tmp, 'plain', **kw)
    assert all(r['k_eff'] == 4.0 and r['rp_tether_act'] == 0 for r in _tb_rows(tmp, 'hold'))
    assert trace(tmp, 'hold') == trace(tmp, 'plain')


def test_relative_thresholds_and_auto_replay_cap(tmp_path):
    """ovf_target_rel 1 (floor ovf_target 0.01) and rp_gap_floor_rel 0.5 (floor size 0.1) in one replay run: at every
    eval with a fresh-misfit reading (fw_err), the logged controller target is max(0.01, fw_err) and the logged gap
    floor is -max(0.1, 0.5 fw_err); the controller and the tether act on those (their actions are logged). With
    replay_cap_auto the replay store holds replay_max_age x fresh rows per live step."""
    tmp = str(tmp_path)
    a, s = arm(tmp, 'rel', tb_steps=60, eval_every=6, ovf_target=0.01, ovf_target_rel=1.0, tb_refresh_n=2.0,
               rp_gap_floor=-0.1, rp_gap_floor_rel=0.5, replay_max_age=16, replay_cap_auto=1,
               **{**REFRESH_KW, **RP_KW})
    assert s['tb_steps_done'] == 60
    t = _tb_rows(tmp, 'rel')
    got = [r for r in t if r.get('fw_err') is not None]
    assert len(got) >= 3
    for r in got:
        assert abs(r['ovf_tau'] - max(0.01, r['fw_err'])) < 2e-4, (r['ovf_tau'], r['fw_err'])
        assert abs(r['rp_floor'] + max(0.1, 0.5 * r['fw_err'])) < 2e-4, (r['rp_floor'], r['fw_err'])
        assert r['ovf_ctl_act'] in (-1, 0, 1) and r['rp_tether_act'] in (-1, 0, 1)
    c = a.cfg
    assert a._rb_cap_seen == 16 * c['fwd_per_cond'] * min(c['conds_per_step'], a.C.shape[0])


def test_replay_age_and_tether_refusals():
    """replay_max_age and rp_gap_floor are refused without replay, out of range, where the tether could not move
    (replay_live_every 1) or never act (no eval cadence in TB)."""
    for kw, msg in ((dict(replay_max_age=8), 'replay_max_age filters replay draws'),
                    (dict(replay_max_age=-1, **RP_KW), 'replay_max_age must be >= 0'),
                    (dict(rp_gap_floor=-0.1, eval_every=4), 'rp_gap_floor moves the replay cadence'),
                    (dict(rp_gap_floor=0.1, eval_every=4, **RP_KW), 'rp_gap_floor must be < 0'),
                    (dict(rp_gap_floor=-0.1, eval_every=4, **{**RP_KW, 'replay_live_every': 1}), 'pinned at 1'),
                    (dict(rp_gap_floor=-0.1, **RP_KW), 'eval cadence'),
                    (dict(replay_cap_auto=1, **RP_KW), 'replay_cap_auto sizes'),
                    (dict(rp_gap_floor_rel=0.1, eval_every=4, **RP_KW), 'rp_gap_floor_rel scales'),
                    (dict(ovf_target_rel=1.0, eval_every=4, **RP_KW), 'ovf_target_rel scales'),
                    (dict(ovf_target_rel=1.0, ovf_target=0.1, eval_every=4, **REFRESH_KW), 'ovf_target_rel scales')):
        cfg = {**run.DEFAULTS, **SMALL, **kw, 'name': 'x', 'battery': 'test'}
        try:
            run.Arm(cfg)
        except ValueError as e:
            assert msg in str(e), (kw, str(e))
        else:
            raise AssertionError(f'accepted {kw}')


# ---------------------------------------------------------------- conditional toy (discrete conditions, prior holes)
H2_LAYOUT = '{"majors": 6, "metas": 4, "nests": 1}'
# H2's layout (24 basins, 12 circular rows) on a tiny flow and a few steps: the conditional code path, not a result
H2C = dict(N=12, kinds='c' * 12, M=1, hier=H2_LAYOUT, sigma=0.006, d_c=0, anchor_mode='equal', m_s=24,
           mle_rows='centres', mle_copies=2, mle_live=1, kick_law='hess', noise=0.015, tb_rows='centres_kicked',
           tb_copies=2, tb_kick_law='hess', tb_noise=0.006, mle_max=6, tb_steps=4, eval_samples=64, eval_held=0,
           fwd_per_cond=8, bwd_per_cond=2)


def _h2c(K, **kw):
    """A tiny H2-C<K> config (keys for arm(); run.Arm also needs 'name' / 'battery': _arm_cfg)."""
    return {**H2C, **dict(n_disc=K, disc_w=2.0, disc_level=2.0, n_cond=K, n_held=K, conds_per_step=K, eval_conds=K),
            **kw}


def _arm_cfg(K, **kw):
    return {**run.DEFAULTS, **SMALL, **_h2c(K, **kw), 'name': 'x', 'battery': 'test'}


def test_discrete_target_per_condition():
    """Discrete conditions (target.py n_disc): per condition, log Z is exact (Monte Carlo over the box on a bounded
    target), masses sum to 1 and match the exact sampler's mode frequencies, and the log-weights differ from the base by
    the condition's centred shift D[k] (a constant aside); n_disc 1 is the base target bit for bit (H2's layout); on
    H2's layout every basin is present in every condition at the same position."""
    from target import MixtureTarget
    t = MixtureTarget(N=2, kinds='bb', d_c=1, M=3, sigma=0.3, weight_spread=1.0, seed=1, n_disc=3, disc_w=2.0,
                      disc_level=2.0)
    C = t.sample_conditions(3, seed=5)
    assert C.shape == (3, 4) and torch.equal(t.cond_index(C), torch.arange(3))
    assert torch.allclose(t.D.mean(0), torch.zeros(3, dtype=torch.float64), atol=1e-12)
    g = torch.Generator().manual_seed(0)
    S = 400000
    for k in range(3):
        rep = C[k:k + 1].repeat(S, 1)
        u = torch.rand(S, 2, generator=g, dtype=torch.float64) * 2 - 1
        z_mc = math.log(4.0 * float(torch.exp(t.log_r(u, rep)).mean()))
        assert abs(z_mc - float(t.log_z(C[k:k + 1]))) < 0.02, (k, z_mc)
        mm = t.mode_mass(C[k:k + 1])[0]
        assert abs(float(mm.sum()) - 1.0) < 1e-12
        _, m = t.sample(rep[:100000], gen=g)
        freq = torch.bincount(m, minlength=3).double() / 100000
        assert float((freq - mm).abs().max()) < 0.01, (k, freq, mm)
        base = torch.log_softmax(t.phi(C[k:k + 1]) @ t.B, -1)[0]
        d = t.log_w(C[k:k + 1])[0] - base - t.D[k]
        assert float(d.max() - d.min()) < 1e-9
    h = dict(majors=6, metas=4, nests=1)
    t0 = MixtureTarget(N=12, kinds='c' * 12, d_c=0, M=1, sigma=0.006, hier=h)
    t1 = MixtureTarget(N=12, kinds='c' * 12, d_c=0, M=1, sigma=0.006, hier=h, n_disc=1, disc_w=2.0, disc_level=2.0)
    t4 = MixtureTarget(N=12, kinds='c' * 12, d_c=0, M=1, sigma=0.006, hier=h, n_disc=4, disc_w=2.0, disc_level=2.0)
    c0, c1, c4 = t0.sample_conditions(1, 7), t1.sample_conditions(1, 7), t4.sample_conditions(4, 7)
    assert c1.shape == c0.shape == (1, 0) and t1.cond_dim == 0 and t4.cond_dim == 4
    for f in ('log_w', 'level', 'log_z', 'mode_mass'):
        assert torch.equal(getattr(t1, f)(c1), getattr(t0, f)(c0)), f
    x0, m0 = t0.sample(c0.repeat(50, 1), gen=torch.Generator().manual_seed(3))
    x1, m1 = t1.sample(c1.repeat(50, 1), gen=torch.Generator().manual_seed(3))
    assert torch.equal(x0, x1) and torch.equal(m0, m1)
    mm4 = t4.mode_mass(c4)
    assert bool((mm4 > 0).all()) and torch.allclose(mm4.sum(1), torch.ones(4, dtype=torch.float64))
    assert torch.equal(t4.mu(c4), t0.mu(c0).expand(4, -1, -1))
    assert torch.allclose(t4.log_z(c4), t4.level(c4))   # normalised basins on the torus: log Z = the level


def test_prior_holes_design():
    """prior_holes on H2-C4's shape (K 4, M 24): 'holes' misses 6 basins per condition and each basin in exactly one
    condition (so every basin is found somewhere and no condition is empty), and the anchors and found masks (from
    which the MLE and TB rows are built) follow it; 'sys' misses the same 3 basins everywhere, one per mass tercile; too many holes, a non-full prior, an
    inert hole knob and a non-conditional target are refused. Sizes: H2-C4's K 4 and M 24 in full (m_s 24 < the zoo's 64
    changes no mask; the flow is not trained)."""
    a = run.Arm(_arm_cfg(4, prior_holes='holes'))
    keep = a.prior_keep
    assert keep.shape == (4, 24)
    assert bool(((~keep).sum(1) == 6).all()) and bool(((~keep).sum(0) == 1).all())
    assert torch.equal(a.cov, keep) and torch.equal(a.covh, keep)
    assert bool((a.ancnt[~keep] == 0).all()) and bool((a.ancnt[keep] > 0).all())
    s = run.Arm(_arm_cfg(4, prior_holes='sys', holes_seed=3))
    miss = (~s.prior_keep).all(0)
    assert int(miss.sum()) == 3 and int((~s.prior_keep).sum()) == 12
    order = s.t.mode_mass(s.C).mean(0).argsort(descending=True).tolist()
    assert sorted(order.index(int(m)) // 8 for m in miss.nonzero().flatten()) == [0, 1, 2]
    for K, kw, msg in ((4, dict(prior_holes='holes', holes_n=20), 'missed in every condition'),
                       (4, dict(prior_holes='holes', anchor_mode='p'), "needs anchor_mode 'equal'"),
                       (4, dict(holes_n=4), 'act only with prior_holes'),
                       (1, dict(prior_holes='holes'), 'needs a conditional target')):
        try:
            run.Arm(_arm_cfg(K, **kw))
        except ValueError as e:
            assert msg in str(e), (kw, str(e))
        else:
            raise AssertionError(f'accepted {kw}')


def test_conditional_readouts_found_missed(tmp_path):
    """A holes run logs, at every eval, the per-condition KL (worst = kl_max), the head's worst log Z error, and the lost
    counts, population and mass errors split by found / missed cells (the split counts add up to the unsplit ones),
    also in the per-basin core readout; TB's stored rows hold only found basins and every condition has some; the
    final KL is reported per condition, and the summary windows carry the split readouts. Shrunk: tiny flow, 4 TB
    steps, 64 eval draws and 16 per basin (the zoo's 16,384 / 1,024); the readouts' bookkeeping does not depend on
    them, and the full sizes run only in the zoo runs themselves."""
    a, s = arm(str(tmp_path), 'h2c4', **_h2c(4, prior_holes='holes', strat_samples=16, final_eval_samples=256))
    ev = [json.loads(l) for l in open(os.path.join(str(tmp_path), 'h2c4', 'metrics.jsonl'))]
    assert len(ev) >= 3
    for e in ev:
        tr = e['train']
        assert len(tr['kl_by_cond']) == 4 and abs(max(tr['kl_by_cond']) - tr['kl_max']) < 1e-4
        assert tr['logz_head_err_max'] >= tr['logz_head_err']
        for tag in ('found', 'missed'):
            for k in ('cov_lost', 'cov_of', 'pop_err', 'mass_err', 'strat_core_max_lr', 'strat_core_lost'):
                assert f'{k}_{tag}' in tr, (k, tag)
            assert len(tr[f'cov_lost_{tag}_by_cond']) == 4
        assert tr['cov_of_found'] + tr['cov_of_missed'] == tr['cov_of']
        assert tr['cov_lost_found'] + tr['cov_lost_missed'] == tr['cov_lost']
        assert tr['mass_err_missed'] is not None   # 6 missed basins per condition
    # each stored row's basin (the minimum it was kicked from) is one its condition's prior found
    assert bool(a.prior_keep[a.cidtb, a._tb_modes].all()) and bool((torch.bincount(a.cidtb, minlength=4) > 0).all())
    fk = s['final_kl']
    assert len(fk['kl_by_cond']) == 4 and fk['kl_max'] == max(fk['kl_by_cond'])
    assert 'train_kl_max' in s['window4'] and 'train_cov_lost_missed' in s['window4']


def test_one_condition_path_is_h2(tmp_path):
    """H2-C1 (n_disc 1 with the shift knobs set) through the conditional code path trains exactly as plain H2 (n_disc
    0): every MLE and TB loss equal, and the same KL at every eval. Bit for bit, because one condition gets no shift
    (centred over one row) and no one-hot column (the flow's condition input has width 0 in both), so the flow, the
    anchors and every random draw are the same. Shrunk: tiny flow and few steps; the identity is structural (the same
    draws at every size), so no full-size run is needed for it."""
    tmp = str(tmp_path)
    arm(tmp, 'c1', **_h2c(1))
    arm(tmp, 'h2', **_h2c(1, n_disc=0, disc_w=0.0, disc_level=0.0))
    tr = lambda n: [json.loads(l)['loss'] for l in open(os.path.join(tmp, n, 'trace.jsonl')) if '"loss"' in l]
    a, b = tr('c1'), tr('h2')
    assert len(a) == len(b) > 0 and a == b
    kl = lambda n: [json.loads(l)['train']['kl_mean'] for l in open(os.path.join(tmp, n, 'metrics.jsonl'))]
    assert kl('c1') == kl('h2')


def test_zoo_conditional_problems():
    """zoo level 13 names H2-C4 and H2-C1: H2's recipe with every condition visited each step at H2's per-condition
    diet; H2-C1 differs from H2 only in readout settings and the (inert at one condition) shift knobs."""
    import importlib
    os.environ['ZOO_LEVEL'] = '13'
    try:
        import zoo
        zoo = importlib.reload(zoo)
        c4, c1, h2 = ({**run.DEFAULTS, **zoo.run_cfg({}, p, 0)} for p in ('H2-C4', 'H2-C1', 'H2'))
    finally:
        os.environ.pop('ZOO_LEVEL', None)
        importlib.reload(zoo)
    assert (c4['n_disc'], c4['n_cond'], c4['conds_per_step'], c4['eval_conds'], c4['mle_batch']) == (4, 4, 4, 4, 2048)
    assert (c4['fwd_per_cond'], c4['bwd_per_cond']) == (h2['fwd_per_cond'], h2['bwd_per_cond']) == (256, 64)
    readout = {'eval_held', 'eval_samples', 'strat_samples', 'eval_conds', 'max_minutes'}
    diff = {k for k in set(c1) | set(h2) if c1.get(k) != h2.get(k)}
    assert diff <= readout | {'n_disc', 'disc_w', 'disc_level'}, diff


# ---------------------------------------------------------------- condition families (2026-12-11)
H2CC = dict(H2C, d_c=1, cond_draw='grid', n_cond=8, held_draw='mid', n_held=7, conds_per_step=4, eval_conds=8,
            cc_pos_amp=0.5, cc_pos_rough=0.5, cc_w_amp=1.0, cc_width_amp=0.3, cc_level_amp=2.0, cc_gates=3)
H2CM = dict(H2C, d_c=1, cond_draw='grid', n_disc=2, disc_op='sperm_t', n_mol=2, n_cond=4, held_draw='mid', n_held=2,
            conds_per_step=4, eval_conds=4, cc_pos_amp=0.5, cc_pos_rough=0.5, cc_w_amp=1.0, cc_width_amp=0.3,
            cc_level_amp=2.0)


def _cfg(base, **kw):
    return {**run.DEFAULTS, **SMALL, **base, **kw, 'name': 'x', 'battery': 'test'}


def _refused(cfg, msg, arm_level=False):
    try:
        run.Arm(cfg) if arm_level else run.Arm._refuse_inert(cfg)
    except ValueError as e:
        assert msg in str(e), (msg, str(e))
    else:
        raise AssertionError(f'accepted: {msg}')


def test_hess_kicks_in_condition_frames():
    """kick law 'hess' reads each row's frame and widths at its condition: a thermal kick (noise = sigma) of each
    basin's centre, whitened in that basin's frame at that condition, has variance in [0.8, 1.25] on every axis over
    4,096 kicks, under 4 permuted conditions and with c-dependent widths (cc_width_amp 0.3, 3 values of c); without the
    rows' conditions it raises."""
    import types
    from target import MixtureTarget
    h = json.loads(H2_LAYOUT)
    for t, C in ((MixtureTarget(N=12, kinds='c' * 12, d_c=0, M=1, sigma=0.006, hier=h, n_disc=4, disc_op='sperm_t'),
                  None),
                 (MixtureTarget(N=12, kinds='c' * 12, d_c=1, M=1, sigma=0.006, hier=h, cc=dict(width_amp=0.3)),
                  torch.tensor([[-0.7], [0.1], [0.9]], dtype=torch.float64))):
        C = t.sample_conditions(4, 0) if C is None else C
        ns = types.SimpleNamespace(t=t, dev=torch.device('cpu'))
        g = torch.Generator().manual_seed(0)
        rep = C.repeat_interleave(4096, 0)
        m = torch.randint(0, t.M, (rep.shape[0],), generator=g)
        x0 = t.mu(rep)[torch.arange(rep.shape[0]), m]
        x = run.Arm.kick_rows(ns, x0, 'hess', t.sigma, 0, 0, g, modes=m, conds=rep)
        w = t.offsets(x, rep, m) / t.sig_of(m, rep)
        for i in range(C.shape[0]):
            v = w[i * 4096:(i + 1) * 4096].var(0)
            assert float(v.min()) >= 0.8 and float(v.max()) <= 1.25, v
        with pytest.raises(ValueError):
            run.Arm.kick_rows(ns, x0[:8], 'hess', t.sigma, 0, 0, g, modes=m[:8])


def test_flow_condition_input_width():
    """cond_in 'both' with 'sperm_t' on H2 x 4: the flow's condition input is the target's cond_dim (4 + 156)."""
    a = run.Arm(_cfg(_h2c(4, disc_op='sperm_t', cond_in='both')))
    assert a.t.cond_dim == 160 == a.flow.flow.c_sd.numel() == a.C.shape[1]


def test_prior_conds_masks_and_held_out_rows():
    """On a tiny H2-CC arm (8 grid points, 7 held-out midpoints): 'every' 2 anchors rows 0, 2, 4, 6; 'frac' 0.5 anchors
    exactly 4 rows and holes_seed changes which; 'side' anchors c < 0 (rows 0-3); unanchored rows find nothing; with
    prior_p_min 1e-3 no basin below that mass is found. Each held-out row reads the union of its nearest training rows'
    masks (a midpoint: both neighbours; near_h, the first, at the same distance as the minimum), and its found cells
    are that union & its own present basins. Mixed: near_h keeps k. Shrunk: 8 grid points (the zoo's 16) and 2 x 2
    mixed rows (the zoo's 4 x 4); the zoo sizes' masks and classes are built by test_zoo_family_problems_build."""
    a = run.Arm(_cfg(H2CC, prior_conds='every', prior_every=2))
    assert a.anch.tolist() == [True, False] * 4 and not bool(a.cov[~a.anch].any()) and bool(a.cov[a.anch].any(1).all())
    f0 = run.Arm(_cfg(H2CC, prior_conds='frac', prior_frac=0.5))
    f1 = run.Arm(_cfg(H2CC, prior_conds='frac', prior_frac=0.5, holes_seed=1))
    assert int(f0.anch.sum()) == int(f1.anch.sum()) == 4 and not torch.equal(f0.anch, f1.anch)
    s = run.Arm(_cfg(H2CC, prior_conds='side', prior_p_min=1e-3))
    assert s.anch.tolist() == [True] * 4 + [False] * 4
    mm, mh = s.t.mode_mass(s.C), s.t.mode_mass(s.Ch)
    assert not bool(s.cov[mm < 1e-3].any()) and bool((mm < 1e-3).any())
    d = torch.cdist(s.Ch[:, 0:1], s.C[:, 0:1])
    assert torch.allclose(d[torch.arange(7), s.near_h], d.min(1).values)
    union = (s.tie_h[:, :, None] & s.prior_keep[None]).any(1)
    assert torch.equal(s.covh, union & (mh >= 1e-3)) and torch.equal(s.covh, s.prior_keep_h)
    assert not torch.equal(union, s.prior_keep[s.near_h])   # two anchored neighbours: more than the first one's mask
    mx = run.Arm(_cfg(H2CM, prior_conds='every', prior_every=2))
    assert torch.equal(mx.t.cond_index(mx.Ch), mx.t.cond_index(mx.C)[mx.near_h])
    assert mx.anch.tolist() == [True, True, False, False]   # 'every' picks molecules: molecule 0 in both conditions


def test_cell_classes_hand_table():
    """cell_classes on 2 molecules x 2 conditions (rows: (m0, k0), (m0, k1), (m1, k0), (m1, k1)) and 4 basins, against
    codes worked by hand: basin 0 found only at row 0 (rows 1-3: sg, mol, far); basin 1 an own basin at row 1, found at
    row 3 (row 1 orphan; row 0 far, row 2 sg); basin 2 missed everywhere ('sys': all orphans); basin 3 own and found at
    row 0, found at row 1 (row 2: row 0's cell is own, so far via row 1; row 3: mol via row 1). ev_dist: the distance to
    the nearest same-condition evidence row."""
    T, F_ = True, False
    found = torch.tensor([[T, F_, F_, T], [F_, F_, F_, T], [F_, F_, F_, F_], [F_, T, F_, F_]])
    own = torch.tensor([[F_, F_, F_, T], [F_, T, F_, F_], [F_, F_, F_, F_], [F_, F_, F_, F_]])
    mol, k = torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1])
    cr = torch.tensor([[-0.5], [-0.5], [0.5], [0.5]], dtype=torch.float64)
    code, ev = run.cell_classes(found, own, mol, k, cr)
    assert code.tolist() == [[0, 3, 4, 5], [1, 4, 4, 0], [2, 1, 4, 3], [3, 0, 4, 2]], code.tolist()
    assert ev[2, 0] == 1.0 and ev[3, 3] == 1.0 and math.isinf(ev[0, 0]) and math.isinf(ev[2, 3])


def test_class_readouts_with_own_basins(tmp_path):
    """H2 x 4 permuted conditions with own basins (disc_rho 0.25), prior holes and holes_own 1: the cells of each
    condition's missed own basin are orphans; at every eval the per-class counts of judged cells over the miss_* tags
    add up to the missed ones, and found + found_own to the found ones; the summary carries the class counts and
    cells.json the classes. Shrunk: tiny flow, 4 TB steps, 8 draws per basin; the class bookkeeping does not depend on
    them, and the full sizes run only in the zoo runs."""
    a, s = arm(str(tmp_path), 'own', **_h2c(4, disc_op='sperm_t', disc_rho=0.25, prior_holes='holes', holes_own=1,
                                             strat_samples=8))
    lost_own = a.t.own[a.t.cond_index(a.C)] & ~a.prior_keep
    assert bool(lost_own.any()) and bool((a.cls[lost_own] == 4).all())
    for e in (json.loads(l) for l in open(os.path.join(str(tmp_path), 'own', 'metrics.jsonl'))):
        tr = e['train']
        assert sum(tr[f'cov_of_{t}'] for t in ('miss_sg', 'miss_mol', 'miss_far', 'miss_orph')) == tr['cov_of_missed']
        assert tr['cov_of_found'] >= tr['cov_of_found_own'] and 'strat_core_max_lr_miss_sg' in tr
    assert s['prior']['cells']['found_own'] > 0 and s['prior']['n_anch'] == 4
    cells = json.load(open(os.path.join(str(tmp_path), 'own', 'cells.json')))
    assert cells['classes'] == a.cls.tolist()


def test_side_prior_orphans_step_basins_and_tb_stays_anchored(tmp_path):
    """A tiny H2-CS run (step at c = 0) anchored on c < 0 only (prior_conds side, prior_p_min 1e-3), TB on anchored
    rows: the basins that appear only at c > 0 (S+) are orphans in every row (absent where the prior looks, never found
    elsewhere); every condition TB drew fresh rows at, and every stored row's condition, is anchored; kl_max_anch /
    kl_max_unanch are the worst per-condition KL over rows 0-3 / 4-7. Shrunk: 8 grid points (the zoo's 16), tiny flow,
    6 TB steps; the zoo sizes' classes are built by test_zoo_family_problems_build, training at them only in zoo runs."""
    kw = dict(H2CC, cc_step_n=4, cc_step_shift=3.0, cc_step_w=1.0, prior_conds='side', prior_p_min=1e-3,
              tb_conds='anchored', tb_steps=6)
    cfg = _cfg(kw)
    a = run.Arm(cfg)
    seen = []
    draw = a._draw
    a._draw = lambda n, c: (seen.append(c.clone()) if a.flow.training else None, draw(n, c))[1]
    a.run(os.path.join(str(tmp_path), 'side'))
    sp = torch.isin(a.t.meta, torch.tensor(a.t.cc['step'][0::2]))
    assert bool((a.cls[:, sp] == 4).all())
    anch_c = a.C[a.anch]
    assert seen and all(bool((torch.cdist(c.double(), anch_c.double()).min(1).values < 1e-6).all()) for c in seen)
    assert bool(a.anch[a.cidtb].all())
    for e in (json.loads(l) for l in open(os.path.join(str(tmp_path), 'side', 'metrics.jsonl'))):
        kb = e['train']['kl_by_cond']
        assert e['train']['kl_max_anch'] == pytest.approx(max(kb[:4]), abs=1e-4)
        assert e['train']['kl_max_unanch'] == pytest.approx(max(kb[4:]), abs=1e-4)


def test_mixed_hole_designs():
    """Mixed (2 molecules x 2 conditions): 'sg' gives every row of a condition the same hole set (and the two conditions
    different ones); 'mol' gives every row of a molecule the same set. Shrunk: 2 x 2 rows (H2-CM4 has 4 x 4, built by
    test_zoo_family_problems_build)."""
    sg = run.Arm(_cfg(H2CM, prior_holes='sg', holes_n=6))
    k = sg.t.cond_index(sg.C)
    assert torch.equal(sg.prior_keep[0], sg.prior_keep[2]) and torch.equal(sg.prior_keep[1], sg.prior_keep[3])
    assert not torch.equal(sg.prior_keep[0], sg.prior_keep[1]) and k.tolist() == [0, 1, 0, 1]
    assert ((~sg.prior_keep).sum(1) == 6).all()
    mo = run.Arm(_cfg(H2CM, prior_holes='mol', holes_n=6))
    assert torch.equal(mo.prior_keep[0], mo.prior_keep[1]) and torch.equal(mo.prior_keep[2], mo.prior_keep[3])
    assert not torch.equal(mo.prior_keep[0], mo.prior_keep[2])


def test_family_refusals():
    """Each condition-family refusal (a knob outside its set, one that would be ignored, a restricted prior with an
    oracle path) is raised with its message; target-side and row-count ones at construction."""
    cases = [
        (dict(disc_op='bad'), "disc_op 'bad'"),
        (dict(disc_op='sperm', n_disc=1), 'needs n_disc >= 2'),
        (dict(disc_op='sperm', n_disc=2), 'rotated target'),
        (dict(disc_rho=1.5), 'in [0, 1]'),
        (dict(disc_rho=0.25, n_disc=2), 'needs hier and n_disc >= 2'),
        (dict(cond_in='x'), 'onehot, op or both'),
        (dict(cond_in='op'), 'needs disc_op'),
        (dict(holes_own=1), 'needs disc_rho'),
        (dict(n_mol=2, n_disc=2), 'needs hier, d_c >= 1 and n_disc >= 2'),
        (dict(H2C, d_c=1, n_disc=2, n_cond=2), 'needs n_mol >= 1'),
        (dict(prior_holes='sg'), 'needs n_mol >= 2'),
        (dict(cc_pos_amp=1.0), 'need hier and d_c >= 1'),
        (dict(H2CC, cc_pos_amp=0.0), 'cc_pos_rough acts only with cc_pos_amp'),
        (dict(H2CC, cc_gates=0, cc_gate_thr=0.5), 'act only with cc_gates'),
        (dict(H2CC, cc_step_shift=1.0), 'act only with cc_step_n'),
        (dict(H2C, d_c=1, cc_freq=3.0), 'shape the fields'),
        (dict(H2CC, smooth=2.0), 'does not read'),
        (dict(cond_draw='grid', d_c=2), 'needs d_c 1'),
        (dict(cond_draw='sobol', d_c=0), 'needs d_c >= 1'),
        (dict(cond_draw='mid'), "cond_draw 'mid'"),
        (dict(H2CC, cond_draw='uniform'), 'needs cond_draw grid'),
        (dict(H2CC, n_held=5), 'needs cond_draw grid and n_held 7'),
        (dict(H2CC, prior_every=2), 'acts only with prior_conds every'),
        (dict(H2CC, prior_frac=0.5), 'acts only with prior_conds frac'),
        (dict(H2CC, prior_axis=1), 'acts only with prior_conds side'),
        (dict(H2CC, prior_conds='side', prior_axis=1), 'needs d_c > it'),
        (dict(holes_seed=3), 'act only with prior_holes'),
        (dict(tb_conds='x'), 'all or anchored'),
        (dict(tb_conds='anchored'), 'inert'),
        (dict(H2CC, prior_p_min=1e-3, eval_conds=4), 'cell-class readouts would drop rows'),
        (dict(_h2c(4, disc_op='sperm_t', disc_rho=0.25), eval_conds=2), 'cell-class readouts would drop rows'),
        (dict(H2CC, cc_pos_major_rough=0.5), 'cc_pos_major_rough acts only with cc_pos_major_amp'),
        (dict(H2CC, cc_oct=1), 'need cc_oct >= 2'),
        (dict(H2CC, cc_oct=1, cc_pos_rough=0.0, cc_lac=2.0), 'need cc_oct >= 2'),
        (dict(H2CC, cc_width_amp=-0.1), 'cc_width_amp >= 0'),
        (dict(H2CC, prior_conds='every', prior_every=1), 'that is prior_conds all'),
        (dict(H2CC, prior_conds='frac', prior_frac=1.0), 'that is prior_conds all'),
        (dict(H2CC, prior_sys_n=-1), 'prior_sys_n >= 0'),
    ] + [(dict(H2CC, prior_p_min=1e-3, **leak), 'found by the oracle') for leak in (
        dict(mle_fresh=1), dict(tb_live='exact'), dict(spline_init='quantile'), dict(center='exact'),
        dict(center='exact_nolift'))]
    for kw, msg in cases:
        _refused(_cfg(kw), msg)
    for kw, msg in ((_h2c(4, disc_op='sperm_t', disc_rho=0.01), '= 0 own basins'),
                    (_h2c(4, disc_op='sperm_t', disc_rho=0.25, holes_own=7, prior_holes='holes'), 'at most the 6 own'),
                    (dict(H2CM, n_cond=6), 'n_cond must equal'),
                    (dict(H2CM, n_held=3, held_draw='uniform'), 'multiple of n_disc'),
                    (dict(H2CM, prior_holes='mol', holes_n=24), 'between 1 and M - 1'),
                    (dict(H2CC, cc_gates=13), 'at most the 12 sibling pairs'),
                    (dict(H2CC, cc_step_n=25, cc_step_shift=1.0), 'at most the'),
                    (dict(H2CC, prior_conds='frac', prior_frac=0.99, tb_conds='anchored'), 'every training row is '
                                                                                             'anchored'),
                    (dict(H2CC, prior_sys_n=24), 'between 1 and M - 1'),
                    (dict(H2CC, prior_sys_n=3, anchor_mode='p'), "needs anchor_mode 'equal'")):
        _refused(_cfg(kw), msg, arm_level=True)


def test_prior_sys_n_misses_the_same_basins_everywhere():
    """prior_sys_n 3 on a tiny H2-CC arm (prior_p_min 1e-3): the same 3 basins are missed in every training row, one
    per tercile of the mean mass (24 basins: 8 per tercile), on top of the p_min mask; every one of their cells is a
    miss_orph, on training and held-out rows; prior_sys_n 5 takes a second basin from the first two terciles;
    holes_seed changes the picks. Shrunk: 8 grid points (the zoo's 16; built by test_zoo_family_problems_build)."""
    a = run.Arm(_cfg(H2CC, prior_p_min=1e-3, prior_sys_n=3))
    b = run.Arm(_cfg(H2CC, prior_p_min=1e-3))
    picks = torch.tensor(a.sys_basins)
    assert len(set(a.sys_basins)) == 3
    assert torch.equal(a.prior_keep, b.prior_keep & ~torch.isin(torch.arange(24), picks)[None])
    order = a.t.mode_mass(a.C).mean(0).argsort(descending=True).tolist()
    assert [order.index(m) // 8 for m in a.sys_basins] == [0, 1, 2]
    assert bool((a.cls[:, picks] == 4).all()) and bool((a.cls_h[:, picks] == 4).all())
    a5 = run.Arm(_cfg(H2CC, prior_p_min=1e-3, prior_sys_n=5))
    assert a5.sys_basins[:3] == a.sys_basins and [order.index(m) // 8 for m in a5.sys_basins[3:]] == [0, 1]
    a1 = run.Arm(_cfg(H2CC, prior_p_min=1e-3, prior_sys_n=3, holes_seed=1))
    assert a1.sys_basins != a.sys_basins


def test_held_out_ties_read_both_neighbours():
    """Held-out midpoints (7) of an 8-point grid with 'every' 2 (rows 0, 2, 4, 6 anchored): each midpoint is equidistant
    from two training rows, one anchored; it reads the union of their masks (so it is anchored, finds what its anchored
    neighbour found and is present at it), although its first nearest row is unanchored for 3 of them. A held-out cell
    is classed found exactly where its own prior found it (covh); a cell its neighbour found but absent at the midpoint
    is miss_mol. Shrunk: 8 grid points (the zoo's 16; built by test_zoo_family_problems_build)."""
    a = run.Arm(_cfg(H2CC, prior_conds='every', prior_every=2, prior_p_min=1e-3))
    assert a.tie_h.sum(1).tolist() == [2] * 7
    assert bool(a.anch_h.all()) and not bool(a.anch[a.near_h].all())
    nb = (a.tie_h & a.anch[None]).int().argmax(1)                            # the anchored neighbour
    mh = a.t.mode_mass(a.Ch)
    assert torch.equal(a.covh, a.prior_keep[nb] & (mh >= 1e-3)) and bool(a.covh.any(1).all())
    found = (a.cls_h == 0) | (a.cls_h == 5)
    assert torch.equal(found, a.covh)
    gone = a.prior_keep[nb] & ~a.covh
    assert bool((a.cls_h[gone] == 2).all())


def test_tb_anchored_draws_at_most_the_anchored_rows(tmp_path):
    """tb_conds anchored with conds_per_step 6 and 4 anchored rows (prior_conds side): TB takes 4 conditions per step
    (all anchored) instead of refusing. Shrunk: 8 grid points, tiny flow, 2 TB steps; the per-step count does not
    depend on them."""
    a = run.Arm(_cfg(H2CC, prior_conds='side', prior_p_min=1e-3, tb_conds='anchored', conds_per_step=6, tb_steps=2))
    seen = []
    draw = a._draw
    a._draw = lambda n, c: (seen.append(c.clone()) if a.flow.training else None, draw(n, c))[1]
    a.run(os.path.join(str(tmp_path), 'anch'))
    anch_c = a.C[a.anch]
    assert seen and all(torch.unique(c, dim=0).shape[0] == 4 for c in seen)
    assert all(bool((torch.cdist(c.double(), anch_c.double()).min(1).values < 1e-6).all()) for c in seen)


def test_zoo_family_problems_build():
    """Every zoo condition-family problem (level 13: H2-CC, H2-CS, H2-CM4, H2-CK4/8/16) passes the refusals and builds
    at its full size. On the molecule axis: the separation guard's smallest barrier is >= b_nest[0] = 0.5 kT, a basin
    moves > 4 geometric-mean widths over c, and each gated pair is co-present (both within 4 nats of the heavier) on
    > 10% of c (801 points). Every problem has >= 3 x n_cond miss_orph training cells (prior_sys_n 3), and the
    molecule-axis problems have missed training cells of mass >= 1e-3 outside miss_orph (prior_p_min 3e-3: rescues are
    judged)."""
    import importlib
    from target import _wrap
    os.environ['ZOO_LEVEL'] = '13'
    try:
        import zoo
        zoo = importlib.reload(zoo)
        cfgs = {p: {**run.DEFAULTS, **zoo.run_cfg({}, p, 0), 'device': 'cpu', 'name': p, 'battery': 'test'}
                for p in ('H2-CC', 'H2-CS', 'H2-CM4', 'H2-CK4', 'H2-CK8', 'H2-CK16')}
    finally:
        os.environ.pop('ZOO_LEVEL', None)
        importlib.reload(zoo)
    cg = torch.linspace(-1, 1, 801, dtype=torch.float64)[:, None]
    for p, c in cfgs.items():
        assert not run.Arm._refuse_inert(c), p
        a = run.Arm(c)
        t = a.t
        assert int((a.cls == 4).sum()) >= 3 * c['n_cond'], p
        if t.cc is None:
            continue
        assert t.cc_sep_min >= 0.5, p
        C0 = t._cond_rows(torch.zeros(801, dtype=torch.long), cg) if t.k_cols else cg
        mu = t.mu(C0)[::8]
        assert float(_wrap(mu[:, None] - mu[None]).norm(dim=-1).max()) > 4.0 * t.cc['w_geo'], p
        lw = t.log_w(C0)
        for x, y in t.cc['gated']:
            wa, wb = lw[:, t.meta == x][:, 0], lw[:, t.meta == y][:, 0]
            top = torch.maximum(wa, wb)
            assert float(((wa > top - 4.0) & (wb > top - 4.0)).double().mean()) > 0.1, (p, x, y)
        mm = t.mode_mass(a.C)
        assert int(((a.cls != 0) & (a.cls != 5) & (a.cls != 4) & (mm >= 1e-3)).sum()) > 0, p


def test_tb_only_force_settings_share_the_mle_start():
    """zoo.start_path: with no MLE force term, the force keys MLE never reads (norm, anneal, rows-count) do not change
    the shared MLE start, so a TB force-matching arm loads its baseline's start; an MLE force term still does, and a
    config without force keys keeps the hash it had before the rule (the level's own values are hashed)."""
    import hashlib
    import importlib
    os.environ['ZOO_LEVEL'] = '13'
    try:
        import zoo
        zoo = importlib.reload(zoo)
        base = {'kick_law': 'loguni', 'tb_kick_law': 'loguni', 'kick_lo': 0.1946, 'kick_hi': 7.746}
        sp = lambda d: zoo.start_path(zoo.run_cfg(d, 'H3-24', 0))
        cfg = zoo.run_cfg(base, 'H3-24', 0)
        keys = set(run.START_KEYS) | set(zoo._MLE_SIDE) | {k for k in cfg if k.startswith('mle_')}
        before = hashlib.sha1(json.dumps({k: cfg.get(k) for k in sorted(keys)}, sort_keys=True,
                                         default=str).encode()).hexdigest()[:12]
        b, tb = sp(base), [sp({**base, 'force_w_tb': 1.0, 'force_rows': 'stored', 'force_norm': n, 'force_n': 128})
                           for n in ('huber', 'metric', 'none')]
        mle = sp({**base, 'force_w_mle': 1.0, 'force_norm': 'metric'})
    finally:
        os.environ.pop('ZOO_LEVEL', None)
        importlib.reload(zoo)
    assert b.endswith(f'{before}.pt')
    assert tb == [b] * 3
    assert mle != b


def test_wide_draws_ess_and_refusals(tmp_path):
    """wide_frac (tempered fresh draws by resampling q's own draws on weights q^(wide_beta - 1)): the step record logs
    wide_ess; at wide_beta 1 every weight is equal, so wide_ess reads exactly 1; at wide_beta 0.1 the weights differ,
    so it reads strictly between 0 and 1; the replaced draws change the TB loss trace against wide_frac 0. Nonsense
    values are refused."""
    tmp = str(tmp_path)
    ess = {}
    arm(tmp, 'off', tb_seed=0)
    for be in (1.0, 0.1):
        arm(tmp, f'w{be}', wide_frac=0.5, wide_beta=be, wide_pool=4, tb_seed=0)
        m = [json.loads(l) for l in open(os.path.join(tmp, f'w{be}', 'metrics.jsonl'))]
        got = [x['wide_ess'] for x in m if 'wide_ess' in x]
        assert got, m[-1]
        ess[be] = got[-1]
        assert trace(tmp, f'w{be}') != trace(tmp, 'off'), be
    assert abs(ess[1.0] - 1.0) < 1e-4, ess
    assert 0.0 < ess[0.1] < 1.0, ess
    for kw in (dict(wide_beta=0.0), dict(wide_beta=1.5), dict(wide_pool=1), dict(wide_frac=1.5), dict(wide_frac=-0.1),
               dict(wide_frac=0.01)):
        cfg = dict(run.DEFAULTS)
        cfg.update(SMALL, name='x', battery='test', **{'wide_frac': 0.5, **kw})
        with pytest.raises(ValueError):
            run.Arm(cfg)


def test_reward_tempering_schedule_and_refusals(tmp_path):
    """tb_beta0 < 1: the logged tb_beta follows beta(s) = b0 + (1 - b0) min(1, s / tb_beta_steps) over the TB steps,
    the tempered loss differs from the untempered one at the first TB step (same seeds), the replay store keeps the
    true log R; nonsense values are refused."""
    tmp = str(tmp_path)
    kw = dict(tb_seed=0, eval_every=3, replay=1, replay_live_every=2, center='mest', force_w_tb=0.5, force_n=8, pw_frac=0.1,
              pw_rows=4)
    a, _ = arm(tmp, 'temp', tb_beta0=0.5, tb_beta_steps=8, **kw)
    arm(tmp, 'plain', **kw)
    tb = [json.loads(l) for l in open(os.path.join(tmp, 'temp', 'metrics.jsonl'))]
    tb = [r for r in tb if r['phase'] == 'tb' and 'tb_beta' in r]
    assert len(tb) >= 3
    off = tb[-1]['step'] - 11   # the last record is TB step s = tb_steps - 1 = 11, taken after step s's update
    for r in tb:
        s = r['step'] - off
        assert abs(r['tb_beta'] - (0.5 + 0.5 * min(1.0, s / 8))) < 1e-6, (s, r['tb_beta'])
    assert tb[-1]['tb_beta'] == 1.0 and tb[0]['tb_beta'] < 1.0
    lt, lp = trace(tmp, 'temp'), trace(tmp, 'plain')
    assert abs(lt[0] - lp[0]) > 1e-6
    rb, sz = a._rb, a._rb['size']   # replayed rows store the true log R (tempering applies at use)
    assert torch.allclose(rb['lr'][:sz], a.t.log_r(rb['x'][:sz].double(), a.C[rb['c'][:sz]]).float(), atol=1e-4)
    for bad in (dict(tb_beta0=0.0), dict(tb_beta0=1.5), dict(tb_beta_steps=0), dict(tb_beta0=0.5, center='exact')):
        cfg = {**run.DEFAULTS, **SMALL, **bad, 'name': 'x', 'battery': 'test'}
        with pytest.raises(ValueError, match='tb_beta'):
            run.Arm(cfg)


def test_anchor_sensor_readout(tmp_path):
    """Starved-anchor readout (anchor_sensor): every TB eval logs anchor_starved in [0, 1] and anchor_nn_med >= 0 on
    both sets; train judges the store's unique minima of the evaluated conditions, at r = sigma x tb_kick_hi (loguni).
    On hand-made draws: draws on the anchors read 0 starved, draws just across the circular seam read 0 (minimum
    image), draws far away read 1. Bad values are refused."""
    tmp = str(tmp_path)
    a, _ = arm(tmp, 'anc', tb_rows='centres_kicked', tb_noise=0.05, tb_copies=4, tb_kick_law='loguni',
               tb_steps=8, eval_every=4)
    rows = [json.loads(l) for l in open(os.path.join(tmp, 'anc', 'metrics.jsonl'))]
    tb = [r for r in rows if r['phase'] == 'tb']
    mle = [r for r in rows if r['phase'] == 'mle']
    assert tb and mle and all(0.0 <= r['train']['anchor_starved'] <= 1.0 for r in mle)   # MLE: the pre-kick anchors
    n = min(a.C.shape[0], a.cfg['eval_conds'])
    roots = torch.unique(torch.cat([a.cidtb[:, None].double(), a._tb_centres.double()], 1), dim=0)
    for r in tb:
        for k in ('train', 'held'):
            assert 0.0 <= r[k]['anchor_starved'] <= 1.0 and r[k]['anchor_nn_med'] >= 0.0, (k, r[k])
        assert r['train']['anchor_n'] == int((roots[:, 0] < n).sum()) > 0
        assert abs(r['train']['anchor_r'] - a.t.sigma * a.cfg['tb_kick_hi']) < 1e-9
    # hand-made draws: anchor rows (bounded 0.3, circular 0.995) for conditions 0, 1; S = 3 draws each
    ax = torch.tensor([[0.3, 0.995], [0.3, 0.995]], dtype=torch.float64)
    ac = torch.tensor([0, 1])
    near = torch.tensor([[0.3, 0.995], [0.9, 0.0], [0.9, 0.0], [0.3, -0.995], [0.9, 0.0], [0.9, 0.0]])
    far = torch.tensor([[-0.9, 0.0]] * 6)
    rad = a._anchor_r()
    assert rad > 0.02
    assert a._anchor_sensor(near, 2, 3, (ax, ac))['anchor_starved'] == 0.0
    o = a._anchor_sensor(far, 2, 3, (ax, ac))
    assert o['anchor_starved'] == 1.0 and o['anchor_nn_med'] > 1.0
    for kw, msg in ((dict(anchor_r_mult=0.0), 'anchor_r_mult'), (dict(anchor_sensor=2), 'anchor_sensor'),
                    (dict(anchor_sensor=0, anchor_r_mult=2.0), 'anchor_r_mult acts only')):
        with pytest.raises(ValueError, match=msg):
            run.Arm._refuse_inert({**run.DEFAULTS, **kw})


def test_band_anchors(tmp_path):
    """anchor_src band: the MLE centre rows and TB's centres_kicked store are built on band anchors (> 0), each within
    band_kT of its condition's best recorded log R and pairwise >= band_net x sigma apart (minimum image) per
    condition; the counts reach the init record and the summary. Off-default band knobs without band, or band with no
    centre consumer, are refused."""
    kw = dict(anchor_src='band', band_starts=64, band_steps=40, band_every=5, band_kT=10.0, band_net=0.5,
              mle_rows='centres', mle_copies=3, tb_rows='centres_kicked', tb_copies=2, tb_steps=4)
    a, s = arm(str(tmp_path), 'band', **kw)
    k, mode, x = a._band_cache['train']
    n = int(k.shape[0])
    assert n > 0 and a.band_stats['band_anchors_train'] == n and s['band']['band_anchors_train'] == n
    assert a.band_stats['band_calls_train'] == a.C.shape[0] * 64 * 41
    init = json.loads(open(os.path.join(str(tmp_path), 'band', 'metrics.jsonl')).readline())
    assert init['band_anchors_train'] == n
    assert a.X.shape[0] == 3 * n and a.Xtb.shape[0] == 2 * n
    lr = a.t.log_r(x, a.C[k])
    assert bool((lr >= a._band_best['train'][k] - 10.0 - 1e-9).all())
    net = 0.5 * a.t.sigma
    for j in k.unique().tolist():
        xj = x[k == j]
        d = xj[:, None] - xj[None]
        d = torch.where(a.t.circ, d - 2.0 * torch.round(d / 2.0), d).norm(dim=-1)
        d.fill_diagonal_(math.inf)
        assert float(d.min()) >= net - 1e-12
    for bad in (dict(band_starts=32), dict(anchor_src='band', mle_rows='draws', tb_rows='anchors'),
                dict(anchor_src='band', mle_rows='centres', band_net=0.0)):
        with pytest.raises(ValueError):
            arm(str(tmp_path), 'bad', **bad)


def test_band_kicked_starts(tmp_path):
    """band_from kicked: band descents start at exact target draws kicked at log-uniform radii. With a near-zero kick
    and no descent step, the recorded starts are target draws, so the anchors sit far closer to a basin centre (in
    basin widths) than uniform starts' do; the anchors differ from the uniform build. The kick knobs are refused off
    band_from kicked, as is a bad source or lo > hi. zoo.start_path: band_from uniform keeps the band start's hash,
    kicked changes it."""
    import importlib
    kw = dict(anchor_src='band', band_starts=64, band_steps=1, band_every=1, band_kT=1e6, band_net=1e-6,
              mle_rows='centres', mle_copies=1, tb_rows='centres_kicked', tb_copies=1, tb_steps=2)

    def far(name, **extra):
        a, _ = arm(str(tmp_path), name, **kw, **extra)
        k, mode, x = a._band_cache['train']
        d = x - a.t.mu(a.C)[k, mode]
        d = torch.where(a.t.circ, d - 2.0 * torch.round(d / 2.0), d)
        return x, float((d / a.t.sigma).norm(dim=-1).median())
    xk, dk = far('kicked', band_from='kicked', band_kick_lo=1e-6, band_kick_hi=1e-6)
    xu, du = far('uniform')
    assert dk < 3.0 * math.sqrt(2) and dk < 0.5 * du, (dk, du)
    assert xk.shape != xu.shape or not torch.equal(xk, xu)
    for bad in (dict(band_from='kicked'),
                dict(anchor_src='band', mle_rows='centres', band_kick_lo=2.0),
                dict(anchor_src='band', mle_rows='centres', band_from='hot'),
                dict(anchor_src='band', mle_rows='centres', band_from='kicked', band_kick_lo=5.0, band_kick_hi=2.0),
                dict(anchor_src='band', mle_rows='centres', band_from='kicked', band_kick_hi=math.inf),
                dict(store_chain=1)):
        with pytest.raises(ValueError):
            run.Arm({**run.DEFAULTS, **SMALL, **bad, 'name': 'x', 'battery': 'test'})
    os.environ['ZOO_LEVEL'] = '13'
    try:
        import zoo
        zoo = importlib.reload(zoo)
        band = {'anchor_src': 'band', 'band_kT': 20.0}
        sp = lambda d: zoo.start_path(zoo.run_cfg(d, 'H3-24', 0))
        same = sp(band) == sp({**band, 'band_from': 'uniform'})
        moved = sp(band) != sp({**band, 'band_from': 'kicked'})
    finally:
        os.environ.pop('ZOO_LEVEL', None)
        importlib.reload(zoo)
    assert same and moved


def test_wide_level_excludes_tempered_rows(tmp_path):
    """wide_level_excl 1 (center mest): the level reads only the untempered fresh rows, so the run's loss trace differs
    from the same run with every fresh row in the level (same seeds); refused without wide_frac or with another centre."""
    tmp = str(tmp_path)
    kw = dict(wide_frac=0.5, wide_beta=0.1, wide_pool=4, tb_seed=0, center='mest')
    arm(tmp, 'all', **kw)
    arm(tmp, 'excl', wide_level_excl=1, **kw)
    assert trace(tmp, 'excl') != trace(tmp, 'all')
    for bad in (dict(wide_level_excl=1), dict(wide_level_excl=1, wide_frac=0.5, center='mean'),
                dict(wide_level_excl=2, wide_frac=0.5, center='mest')):
        cfg = {**run.DEFAULTS, **SMALL, **bad, 'name': 'x', 'battery': 'test'}
        with pytest.raises(ValueError, match='wide_level_excl'):
            run.Arm(cfg)


# the two-point kick (tb_kick_law curv) and the forgetting readout (forget_probes), owner 2026-12-13
class _Quad:
    """A quadratic energy E(x) = b . x + sign x 1/2 sum_d (x_d / s_d)^2 (log R = -E), widths s_d log-uniform in
    [0.5, 8] x sigma; with slope > 0 the centre (the origin) sits on a wall."""

    def __init__(self, N, sigma, sign=1.0, slope=0.0, widths=None, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.N, self.sigma, self.sign = N, sigma, sign
        self.s = (sigma * 10.0 ** (torch.rand(N, generator=g, dtype=torch.float64) * 1.2 - 0.3) if widths is None
                  else torch.full((N,), widths * sigma, dtype=torch.float64))
        self.b = slope * torch.randn(N, generator=g, dtype=torch.float64) / sigma

    def log_r(self, x, c):
        x = x.double()
        return -(x @ self.b + self.sign * 0.5 * ((x / self.s) ** 2).sum(-1))

    def fold(self, y):
        return y


def _ray_cos(a, b, x0):
    da, db = a - x0, b - x0
    return (da * db).sum(-1) / (da.norm(dim=-1) * db.norm(dim=-1)).clamp_min(1e-300)


def test_curv_kick_places_thermal_second_points():
    """curv_kick on a quadratic energy whose centre sits on a wall (slope 3 / sigma per axis): the second point of each
    pair lies on its trial's ray (cosine 1) and its quadratic energy 1/2 sum_d (r2 u_d / s_d)^2 has the chi2_N / 2 mean
    and variance (N / 2 each, within 3% and 10% over 20,000 pairs, N 12). Without the slope taken out the same trials
    would read a curvature off by more than 20% on average (so the test sees the correction). A concave energy (sign
    -1): every second point is the mirror of its trial. Runs: rows A A A B B pair (A0, A1) and (B0, B1); A2 is a lone
    trial. A near-flat basin: r2 is capped at CURV_CAP x sigma x hi."""
    N, sig, P = 12, 0.01, 20000
    t = _Quad(N, sig, slope=3.0)
    g = torch.Generator().manual_seed(1)
    x0 = torch.zeros(2 * P, N, dtype=torch.float64)
    c = torch.zeros(2 * P, 1)
    out = run.curv_kick(t, x0, 0.2, 8.0, g, c)
    f, s = out[0::2], out[1::2]
    assert float(_ray_cos(f, s, x0[0::2]).min()) > 1 - 1e-9
    q2 = 0.5 * ((s / t.s) ** 2).sum(1)
    assert abs(float(q2.mean()) / (N / 2) - 1) < 0.03 and abs(float(q2.var()) / (N / 2) - 1) < 0.10, (
        float(q2.mean()), float(q2.var()))
    r1 = f.norm(dim=1)
    u = f / r1[:, None]
    naive = 2 * (-t.log_r(f, None) + t.log_r(x0[0::2], None)) / r1 ** 2
    true = (u ** 2 / t.s ** 2).sum(1)
    assert float((naive / true - 1).abs().mean()) > 0.2
    tc = _Quad(N, sig, sign=-1.0)
    oc = run.curv_kick(tc, torch.zeros(8, N, dtype=torch.float64), 0.2, 8.0, g, torch.zeros(8, 1))
    assert torch.allclose(oc[1::2], -oc[0::2])
    A, B = torch.zeros(N, dtype=torch.float64), torch.full((N,), 0.1, dtype=torch.float64)
    xs = torch.stack([A, A, A, B, B])
    o = run.curv_kick(t, xs, 0.2, 8.0, g, torch.zeros(5, 1))
    assert float(_ray_cos(o[0:1], o[1:2], A)) > 1 - 1e-9 and float(_ray_cos(o[3:4], o[4:5], B)) > 1 - 1e-9
    r_lone = float((o[2] - A).norm())
    assert 0.2 * sig <= r_lone <= 8.0 * sig
    tf = _Quad(N, sig, widths=1e4)
    of = run.curv_kick(tf, torch.zeros(64, N, dtype=torch.float64), 0.2, 1.0, g, torch.zeros(64, 1))
    assert float(of[1::2].norm(dim=1).max()) <= run.CURV_CAP * sig * 1.0 * (1 + 1e-9)
    assert float(of[1::2].norm(dim=1).min()) >= run.CURV_CAP * sig * (1 - 1e-6)


CURV_KW = dict(tb_rows='centres_kicked', tb_copies=3, tb_kick_law='curv', tb_kick_lo=0.2, tb_kick_hi=4.0, M=6)
BAND_KW = dict(anchor_src='band', band_starts=64, band_steps=1, band_every=1, band_kT=1e6, band_net=1e-6,
               mle_rows='centres', mle_copies=1)


def test_sensor_slots_alternate_under_curv():
    """ovf_sensor_every 4: the sensor reads slots 0, 4, 8, ... ; under 'curv' 0, 5, 8, 13, ... (trial and second rows
    alike, one slot per block of 4)."""
    i = torch.arange(32)
    assert i[run.sensor_slot(i, 4, False)].tolist() == [0, 4, 8, 12, 16, 20, 24, 28]
    assert i[run.sensor_slot(i, 4, True)].tolist() == [0, 5, 8, 13, 16, 21, 24, 29]


def test_curv_store_keeps_pairs_through_refresh(tmp_path):
    """tb_kick_law curv, 3 copies per minimum (rounded up to 4), tb_refresh_n 3, ovf_sensor_every 4, at the cap (every
    refresh replaces): after 20 TB steps every slot still holds the minimum it was built with (so no slot changed basin
    or condition), the refresh made whole pairs only (refresh_calls even at every eval, > 0 at the end), and at least
    90% of slot pairs (2j, 2j + 1) lie on one ray from their minimum (|cos| > 0.999; a reflecting wall bends the rest)."""
    tmp = str(tmp_path)
    a, _ = arm(tmp, 'curv', tb_steps=20, eval_every=10, tb_refresh_n=3.0, ovf_sensor_every=4, **CURV_KW)
    cond, mode, xc = a._centres(a.C, a.cov)
    assert torch.equal(a._tb_centres, xc.repeat_interleave(4, 0).to(a._tb_centres.dtype))
    assert torch.equal(a.cidtb, cond.repeat_interleave(4, 0))
    X, ctr = a.Xtb.double(), a._tb_centres.double()
    d0, d1 = X[0::2] - ctr[0::2], X[1::2] - ctr[1::2]
    d0 = torch.where(a.t.circ, d0 - 2.0 * torch.round(d0 / 2.0), d0)
    d1 = torch.where(a.t.circ, d1 - 2.0 * torch.round(d1 / 2.0), d1)
    cos = (d0 * d1).sum(1) / (d0.norm(dim=1) * d1.norm(dim=1)).clamp_min(1e-300)
    assert float((cos.abs() > 0.999).double().mean()) >= 0.9, cos
    tb = [r for r in (json.loads(l) for l in open(os.path.join(tmp, 'curv', 'metrics.jsonl'))) if r['phase'] == 'tb']
    assert tb and all(r['refresh_calls'] % 2 == 0 for r in tb) and tb[-1]['refresh_calls'] > 0


def test_forget_readout(tmp_path):
    """forget_probes 4 on a band-anchor store (many anchors per condition): every TB eval reports the readout. Re-
    initialised on the trained flow it reads no change; start log q jittered by U(-1, 1) nats per anchor flags nothing
    (the anchors' own spread is the scale), though a standard-error-only scale would flag about half; one anchor
    raised by a further 10 nats is flagged alone. With minima anchors (at most 6 per condition, below FORGET_MIN) no
    condition is judged and every value is None."""
    tmp = str(tmp_path)
    a, _ = arm(tmp, 'band', tb_steps=10, eval_every=5, forget_probes=4, **{**CURV_KW, **BAND_KW})
    tb = [r for r in (json.loads(l) for l in open(os.path.join(tmp, 'band', 'metrics.jsonl'))) if r['phase'] == 'tb']
    assert tb and all(r['train']['forget_kick_anchors'] > 0 for r in tb)
    a.flow.eval()
    a._forget_init()
    z = a._forget_stats()
    assert z['forget_kick_n'] == 0 and abs(z['forget_kick_drift']) < 1e-6 and abs(z['forget_kick_rel_min']) < 1e-6
    cnt = torch.bincount(a._fg['kick']['cid'])
    assert int(cnt.max()) >= run.FORGET_MIN
    g = torch.Generator().manual_seed(0)
    jit = 2.0 * torch.rand(a._fg['kick']['a'], 1, generator=g, dtype=torch.float64) - 1.0
    ref = a._fg['kick']['snaps'][0][1]   # TB start: the reference while no snapshot is forget_window steps old
    ref += jit.to(ref.device)
    z = a._forget_stats()
    assert z['forget_kick_n'] == 0, z
    cc = int(cnt.argmax())
    i = int((a._fg['kick']['cid'] == cc).nonzero()[0])
    ref[i] += 10.0
    z = a._forget_stats()
    assert z['forget_kick_n'] == 1 and z['forget_kick_rel_min'] < -8.0, z
    assert z['forget_kick_modes'] == [[cc, int(a._fg['kick']['mode'][i]), 1, int(((a._fg['kick']['cid'] == cc)
                                                                     & (a._fg['kick']['mode'] == a._fg['kick']['mode'][i])).sum())]], z
    b, _ = arm(tmp, 'few', tb_steps=6, eval_every=3, forget_probes=4, **CURV_KW)
    tb = [r for r in (json.loads(l) for l in open(os.path.join(tmp, 'few', 'metrics.jsonl'))) if r['phase'] == 'tb']
    assert tb and all(r['train']['forget_kick_anchors'] == 0 and r['train']['forget_kick_n'] is None for r in tb)


def test_forget_window_reference(tmp_path):
    """forget_window 100 with evals every 50 steps: the reference is the latest snapshot at least 100 steps old (not the
    previous eval), TB start until one is; older snapshots are dropped, younger ones kept; a repeat eval at the same
    step keeps the reference and replaces that step's snapshot. A +-6-nat change since TB start (the MLE relaxation)
    stands in for the old spread. The 2-nat loss is noise-free here, so this checks which reference is used, not that
    2 nats is detectable at a real window's spread (the run measures that). forget_window 0: TB start at every eval,
    no snapshot added, and the old spread hides the same loss."""
    tmp = str(tmp_path)
    a, _ = arm(tmp, 'band', tb_steps=10, eval_every=5, forget_probes=4, forget_window=100, **{**CURV_KW, **BAND_KW})
    a.flow.eval()
    a._forget_init()
    s0, fg = a.step, a._fg['kick']
    cc = int(torch.bincount(fg['cid']).argmax())
    i = int((fg['cid'] == cc).nonzero()[0])
    g = torch.Generator().manual_seed(1)
    old = fg['snaps'][0][1]
    old += (12.0 * torch.rand(fg['a'], 1, generator=g, dtype=torch.float64) - 6.0).to(old.device)   # relaxation
    steps = lambda: [t - s0 for t, _ in fg['snaps']]
    ages = []
    for t in (50, 100, 150):
        a.step = s0 + t
        ages.append(a._forget_stats()['forget_kick_ref_age'])
    assert ages == [50, 100, 100] and steps() == [50, 100, 150], (ages, steps())   # TB start, TB start, s0 + 50
    fg['snaps'][1][1][i] += 2.0               # anchor i lost 2 nats since step s0 + 100
    a.step = s0 + 200
    z = a._forget_stats()                     # reference s0 + 100 (100 old), not s0 + 150 (the previous eval)
    assert z['forget_kick_ref_age'] == 100 and z['forget_kick_n'] == 1 and z['forget_kick_modes'][0][:3] == [
        cc, int(fg['mode'][i]), 1], z
    assert steps() == [100, 150, 200]
    z2 = a._forget_stats()                    # a repeat at the same step: same reference, same answer
    assert z2['forget_kick_ref_age'] == 100 and z2['forget_kick_n'] == 1 and steps() == [100, 150, 200]
    a.cfg['forget_window'] = 0                # TB start throughout: the 6-nat spread hides the loss
    a._forget_init()
    s1, fg = a.step, a._fg['kick']
    ref = fg['snaps'][0][1]
    ref += (12.0 * torch.rand(fg['a'], 1, generator=g, dtype=torch.float64) - 6.0).to(ref.device)
    ref[i] += 2.0
    for t in (100, 200):
        a.step = s1 + t
        z = a._forget_stats()
        assert z['forget_kick_ref_age'] == t and z['forget_kick_n'] == 0 and len(fg['snaps']) == 1, z


def test_forget_probe_sets(tmp_path):
    """forget_sets kick,exact,curv: three readouts on the same anchors, keys forget_<set>_*, every TB eval. 'exact'
    probes are draws from the anchor's own basin (the target's responsibility for that basin is the largest at nearly
    every probe) spread like the basin itself (their RMS distance from the basin centre matches fresh exact draws'),
    not points at the anchor; 'curv' probes come in collinear pairs on rays from the anchor. Against a per-anchor
    background of U(-0.5, 0.5) nats (robust sd ~0.37), a basin-wide 2-nat loss (~5 robust sd) written into the
    'exact' reference flags exactly that basin's anchors (a small basin, at most a tenth of its condition's anchors: a
    basin holding a large share of them widens the spread it is judged against, e.g. 20% of them flagged 24 of 26)."""
    tmp = str(tmp_path)
    a, _ = arm(tmp, 'sets', tb_steps=10, eval_every=5, forget_probes=4, forget_sets='kick,exact,curv',
               **{**CURV_KW, **BAND_KW})
    tb = [r for r in (json.loads(l) for l in open(os.path.join(tmp, 'sets', 'metrics.jsonl'))) if r['phase'] == 'tb']
    for st in ('kick', 'exact', 'curv'):
        assert tb and all(r['train'][f'forget_{st}_anchors'] > 0 for r in tb), st
    fg = a._fg
    assert list(fg) == ['kick', 'exact', 'curv'] and all(torch.equal(fg[s]['cid'], fg['kick']['cid']) for s in fg)
    k, A = fg['exact']['k'], fg['exact']['a']
    xe = fg['exact']['x'].double()
    ce = a.C[fg['exact']['cid'].repeat_interleave(k, 0)]
    own = a.t.resp(xe, ce).argmax(-1) == fg['exact']['mode'].repeat_interleave(k, 0)
    assert float(own.double().mean()) > 0.95, float(own.double().mean())
    assert not torch.allclose(xe, fg['kick']['x'].double())
    me = fg['exact']['mode'].repeat_interleave(k, 0)
    mu = a.t.mu(ce)[torch.arange(me.shape[0]), me].double()
    fresh, _ = a.t.sample(ce, gen=torch.Generator(device=ce.device).manual_seed(5), modes=me)
    def rms(x):
        d = x.double() - mu
        d = torch.where(a.t.circ, d - 2.0 * torch.round(d / 2.0), d)
        return float(d.pow(2).sum(1).mean().sqrt())
    assert 0.8 < rms(xe) / rms(fresh) < 1.25, (rms(xe), rms(fresh))
    xc = fg['curv']['x'].double().view(A, k, -1)
    x0 = fg['kick']['x'].double().view(A, k, -1)[:, 0]   # 'kick' keeps the anchor itself first
    d = xc - x0[:, None]
    d = torch.where(a.t.circ, d - 2.0 * torch.round(d / 2.0), d)
    cos = (d[:, 0::2] * d[:, 1::2]).sum(-1) / (d[:, 0::2].norm(dim=-1) * d[:, 1::2].norm(dim=-1)).clamp_min(1e-300)
    assert float((cos.abs() > 0.999).double().mean()) >= 0.9, cos
    a.flow.eval()
    a._forget_init()
    fe = a._fg['exact']
    cc = int(torch.bincount(fe['cid']).argmax())
    sel = fe['cid'] == cc
    cnt_b = torch.bincount(fe['mode'][sel])
    cnt_b = torch.where(cnt_b >= 3, cnt_b, torch.full_like(cnt_b, 1 << 30))
    b = int(cnt_b.argmin())                       # the condition's smallest basin with >= 3 anchors
    hit = sel & (fe['mode'] == b)
    assert 3 <= int(hit.sum()) <= int(sel.sum()) // 10, (int(hit.sum()), int(sel.sum()))
    gj = torch.Generator().manual_seed(3)
    ref = fe['snaps'][0][1]
    ref += (torch.rand(fe['a'], 1, generator=gj, dtype=torch.float64) - 0.5).to(ref.device)   # per-anchor background
    ref[hit] += 2.0                               # every anchor of basin b lost 2 nats
    z = a._forget_stats()
    assert z['forget_exact_n'] == int(hit.sum()) and z['forget_exact_modes'] == [[cc, b, int(hit.sum()), int(hit.sum())]], z
    assert z['forget_kick_n'] == 0 and z['forget_curv_n'] == 0, z


def test_ray_fits_exact_on_quadratics():
    """On an exact quadratic E(s) = e0 + b s + kappa s^2 / 2 along a ray: the force fit (b given) recovers kappa from
    one or two points; the no-force fit recovers b and kappa from two points; with one point and no force the anchor
    is taken as a minimum (b = 0)."""
    g = torch.Generator().manual_seed(0)
    P = 50
    e0, b, kap = torch.randn(P, generator=g, dtype=torch.float64), torch.randn(P, generator=g, dtype=torch.float64), \
        torch.rand(P, generator=g, dtype=torch.float64) * 5 + 0.1
    s1 = torch.rand(P, generator=g, dtype=torch.float64) + 0.1
    s2 = -(torch.rand(P, generator=g, dtype=torch.float64) + 0.2)
    E = lambda s: e0 + b * s + 0.5 * kap * s * s
    assert torch.allclose(run.ray_kappa_force(s1[:, None], E(s1)[:, None], e0, b), kap)
    assert torch.allclose(run.ray_kappa_force(torch.stack([s1, s2], 1), torch.stack([E(s1), E(s2)], 1), e0, b), kap)
    bn, kn = run.ray_fit_noforce(s1, E(s1), s2, E(s2), e0)
    assert torch.allclose(bn, b) and torch.allclose(kn, kap)
    b0, k0 = run.ray_fit_noforce(s1, e0 + 0.5 * kap * s1 * s1, None, None, e0)
    assert torch.allclose(b0, torch.zeros_like(b0)) and torch.allclose(k0, kap)


LP_KW = dict(tb_steps=10, eval_every=5, **{**CURV_KW, **BAND_KW})


def test_mle_watch_and_lineprobe_leave_training_unchanged(tmp_path):
    """mle_watch 1 and lineprobe 3 are readouts: the same run with and without them has the same TB loss trace and the
    same final weights. The watch reads exactly the rows the TB store starts from (same anchors, same kicks)."""
    tmp = str(tmp_path)
    a, _ = arm(tmp, 'off', **LP_KW)
    b, _ = arm(tmp, 'on', mle_watch=1, lineprobe=3, **LP_KW)
    assert trace(tmp, 'off') == trace(tmp, 'on') and len(trace(tmp, 'on')) > 0
    for pa, pb in zip(a.flow_params, b.flow_params):
        assert torch.equal(pa, pb)
    cond, mode, xc = b._centres(b.C, b.cov)
    sb = b._store_build(cond, mode, xc)
    assert b._mw['a'] == cond.shape[0] and torch.equal(b._mw['x'], sb['X'])
    assert torch.equal(b._mw['cid'], cond) and torch.equal(b._mw['mode'], mode)
    assert torch.equal(sb['Xc'], b._tb_centres[:sb['Xc'].shape[0]])
    assert torch.equal(b._mw['x'], b.Xtb)   # no refresh here: the store still holds the rows it started from
    kw = dict(LP_KW, center='mest', mle_live=1, replay=1, tb_refresh_n=2.0, tb_ema=0.999, eval_iso=1)
    c, _ = arm(tmp, 'off2', **kw)
    d, _ = arm(tmp, 'on2', mle_watch=1, lineprobe=3, **kw)
    assert trace(tmp, 'off2') == trace(tmp, 'on2') and len(trace(tmp, 'on2')) > 0
    for pa, pb in zip(c.flow_params, d.flow_params):
        assert torch.equal(pa, pb)


def test_mle_watch_and_lineprobe_readouts(tmp_path):
    """Every MLE eval carries mlew_* and every TB eval lp_* (curv store: valid collinear pairs, fits close to the
    exact log R at the probes); lineprobe.jsonl holds an anchor table per readout and one per-anchor array per eval
    (one value per anchor). A loguni store also reads (one child per ray, anchor slope from its force)."""
    tmp = str(tmp_path)
    lpa, _ = arm(tmp, 'lp', mle_watch=1, lineprobe=3, **LP_KW)
    recs = [json.loads(l) for l in open(os.path.join(tmp, 'lp', 'metrics.jsonl'))]
    mle = [r['train'] for r in recs if r['phase'] == 'mle']
    tb = [r['train'] for r in recs if r['phase'] == 'tb']
    assert mle and all(r['mlew_anchors'] > 0 and 'mlew_rho' in r for r in mle)
    assert tb and all('mlew_rho' not in r for r in tb)
    half = lpa.Xtb.shape[0] // 2   # curv: one ray per stored pair; a few bent by a wall fold are skipped
    X0, X = lpa._tb_centres.double(), lpa.Xtb.double()   # the pairs a fold or wrap bent off their ray, counted here
    wrap = lambda d: torch.where(lpa.t.circ, d - 2.0 * torch.round(d / 2.0), d)
    d1, d2 = wrap(X[0::2] - X0[0::2]), wrap(X[1::2] - X0[0::2])
    u = d1 / d1.norm(dim=1, keepdim=True)
    s2 = (d2 * u).sum(1)
    on = (d2 - s2[:, None] * u).norm(dim=1) <= 1e-3 * torch.maximum(d1.norm(dim=1), s2.abs())
    assert 0 < int((~on).sum()) and tb[-1]['lp_pairs'] == int(on.sum())   # the filter is exercised and exact
    last = lpa._lp['last']   # probes at lp_fractions of a span covering the anchor and both stored points
    zero = torch.zeros_like(last['r1'])
    assert torch.equal(last['lo'], torch.minimum(zero, torch.minimum(last['r1'], last['s2'])))
    assert torch.equal(last['hi'], torch.maximum(zero, torch.maximum(last['r1'], last['s2'])))
    assert torch.allclose(last['frac'], run.lp_fractions(3, last['frac'].device)[None].expand_as(last['frac']))
    assert all(r['lp_valid'] > 0.9 and r['lp_pairs'] == round(r['lp_valid'] * half) for r in tb), \
        [(r['lp_pairs'], r['lp_valid'], half) for r in tb]
    assert all(r['lp_fit_err_f'] < 1e-2 and r['lp_fit_err_n'] < 1e-2 for r in tb), \
        [(r['lp_fit_err_f'], r['lp_fit_err_n']) for r in tb]
    for kind in ('f', 'n', 'x', 'rows', 'a'):
        assert all(f'lp_{kind}_rho' in r for r in tb)
    lines = [json.loads(l) for l in open(os.path.join(tmp, 'lp', 'lineprobe.jsonl'))]
    heads = {l['readout']: l for l in lines if l.get('kind') == 'anchors'}
    assert set(heads) == {'mlew', 'lp'}
    na = {k: len(v['cid']) for k, v in heads.items()}
    ev = [l for l in lines if 'step' in l]
    assert sum(l['readout'] == 'mlew' for l in ev) == len(mle) and sum(l['readout'] == 'lp' for l in ev) == len(tb)
    assert all(len(l['rel']) == na['mlew'] for l in ev if l['readout'] == 'mlew')
    assert all(len(l[k]) == na['lp'] for l in ev if l['readout'] == 'lp' for k in ('f', 'n', 'x', 'rows', 'a'))
    for l in ev:   # one condition here: each readout's values sit about a median of 0
        for k in (('rel',) if l['readout'] == 'mlew' else ('f', 'n', 'x', 'rows', 'a')):
            v = torch.tensor([x for x in l[k] if x is not None], dtype=torch.float64)
            assert abs(float(torch.quantile(v, 0.5))) < 2e-3, (l['readout'], k)
    lpu, _ = arm(tmp, 'lpu', lineprobe=2, **{**LP_KW, 'tb_kick_law': 'loguni'})
    tbu = [json.loads(l)['train'] for l in open(os.path.join(tmp, 'lpu', 'metrics.jsonl')) if '"tb"' in l]
    tbu = [r for r in tbu if 'lp_pairs' in r]
    assert tbu and all(r['lp_pairs'] == round(r['lp_valid'] * lpu.Xtb.shape[0]) for r in tbu)   # one ray per row


def test_lp_fractions_avoid_stored_points_and_anchor():
    """Probe fractions sit strictly inside (0, 1) and never at 1/2: no probe on a stored point (the span's ends) nor,
    for a mirror pair's symmetric span [-r1, r1], on the anchor itself."""
    for k in (1, 2, 3, 4, 7):
        fr = run.lp_fractions(k)
        assert fr.numel() == k and bool(((fr > 0) & (fr < 1)).all()) and not bool(((fr - 0.5).abs() < 1e-9).any())


def test_lineprobe_planted_deficit(tmp_path):
    """A known answer: the flow's log q replaced by the exact log p plus a per-basin offset delta (basin 0 at -4 nats:
    drained; the rest graded up to +0.5) and the mode masses set to match. Both readouts rank basins by it (rho > 0.8)
    and put the drained basin's anchors at the bottom, for every line-probe kind; the watch rows are the rows the store
    started from (their mirrors through the centres are the store's mirror twins, set once at TB start)."""
    tmp = str(tmp_path)
    a, _ = arm(tmp, 'p', mle_watch=1, lineprobe=3, **LP_KW)
    t = a.t
    delta = torch.linspace(-4.0, 0.5, int(a.cfg['M']), dtype=torch.float64)

    def fake_log_q(x, c):
        x, c = x.double(), c.double()
        return (t.log_r(x, c) - t.log_z(c) + delta[t.resp(x, c).argmax(-1)]).float()
    a._log_q = fake_log_q
    p = t.mode_mass(a.C).double()
    q = p * delta.exp()[None]
    a._modes = {'q': q / q.sum(1, keepdim=True), 'p': p}
    cond, mode, xc = a._centres(a.C, a.cov)
    sb = a._store_build(cond, mode, xc)
    assert torch.equal(a._mirror(a._mw['x'], sb['Xc']), a.Xho_tb[:sb['X'].shape[0]])
    a.phase = 'mle'
    mw = a._mlew_stats()
    a.phase = 'tb'
    lp = a._lp_stats()
    assert mw['mlew_rho'] > 0.8 and mw['mlew_drained_pct'] < 100 * mw['mlew_drained_n'] / mw['mlew_anchors'], mw
    for kd in ('f', 'n', 'x', 'rows', 'a'):
        assert lp[f'lp_{kd}_rho'] > 0.8, (kd, lp)
        assert lp[f'lp_{kd}_drained_pct'] < 100 * lp[f'lp_{kd}_drained_n'] / a._lp['a'], (kd, lp)


def test_anchor_scores_rank_and_drained():
    """_anchor_scores on a known layout: rel ordered like the basins' log(q/p) gives rho 1 and puts the drained
    basin's anchors at the bottom percentile; reversed, rho -1 and the top."""
    a = run.Arm.__new__(run.Arm)
    p = torch.tensor([[0.05, 0.7, 0.1, 0.15]], dtype=torch.float64)
    q = p * torch.tensor([[0.04, 0.5, 1.2, 1.6]], dtype=torch.float64)   # q/p ordered by basin; q alone is not
    q = q / q.sum()
    a._modes = {'q': q, 'p': p}
    mode = torch.tensor([0, 0, 1, 2, 3, 3])
    cid = torch.zeros(6, dtype=torch.long)
    rel = torch.tensor([-3.0, -2.9, -1.0, 0.1, 0.5, 0.6], dtype=torch.float64)
    sc = a._anchor_scores(rel, cid, mode)
    assert sc['rho'] > 0.95 and sc['drained_n'] == 2 and sc['drained_pct'] < 15, sc
    sc = a._anchor_scores(-rel, cid, mode)
    assert sc['rho'] < -0.95 and sc['drained_pct'] >= 80, sc   # torch.median takes the lower middle


def test_curv_and_forget_refusals():
    """Refused: kick_law curv (a stored-row law); tb_kick_law curv off centres_kicked, with tb_live kicks or with
    tb_reuse_cap; an unknown tb_kick_law; forget_probes 1 or negative, or without centres_kicked."""
    for cfg, msg in ((dict(kick_law='curv'), "kick_law 'curv'"),
                     (dict(tb_kick_law='curv'), 'tb_kick_law curv'),
                     (dict(CURV_KW, tb_live='kicks'), 'tb_kick_law curv'),
                     (dict(CURV_KW, tb_reuse_cap=2), 'tb_kick_law curv'),
                     (dict(tb_kick_law='bogus'), 'tb_kick_law'),
                     (dict(CURV_KW, forget_probes=1), 'forget_probes 1'),
                     (dict(CURV_KW, forget_probes=-2), 'forget_probes -2'),
                     (dict(CURV_KW, forget_probes=4, forget_window=-1), 'forget_window -1'),
                     (dict(CURV_KW, forget_probes=4, forget_sets='kick,bogus'), 'forget_sets'),
                     (dict(CURV_KW, forget_probes=4, forget_sets='kick,kick'), 'forget_sets'),
                     (dict(CURV_KW, forget_probes=4, forget_sets=''), 'forget_sets'),
                     (dict(CURV_KW, forget_probes=3, forget_sets='curv'), 'even forget_probes'),
                     (dict(CURV_KW, forget_sets='exact'), 'forget_sets'),
                     (dict(CURV_KW, forget_window=500), 'forget_window'),
                     (dict(CURV_KW, mle_watch=2), 'mle_watch 2'),
                     (dict(mle_watch=1), 'mle_watch reads'),
                     (dict(CURV_KW, mle_watch=1, init_from='x.pt'), 'init_from'),
                     (dict(CURV_KW, lineprobe=-1), 'lineprobe -1'),
                     (dict(lineprobe=3), 'lineprobe reads'),
                     (dict(CURV_KW, tb_kick_law='gauss', lineprobe=3), 'lineprobe reads'),
                     (dict(CURV_KW, lineprobe=3, tb_steps=0), 'tb_steps'),
                     (dict(forget_probes=4), 'forget_probes reads')):
        _refused(_cfg(cfg), msg)


SD_KW = dict(tb_steps=10, eval_every=5, **{**CURV_KW, **BAND_KW})


def test_store_diag_leaves_training_unchanged(tmp_path):
    """store_diag 1 is a readout: the same run with and without it has the same TB loss trace and final weights, also
    on the battery path (replay, refresh with twins, M-estimate level, EMA, isolated evals)."""
    tmp = str(tmp_path)
    for tag, kw in (('a', SD_KW), ('b', dict(SD_KW, center='mest', mle_live=1, replay=1, tb_refresh_n=2.0,
                                             tb_ema=0.999, eval_iso=1))):
        a, _ = arm(tmp, f'off{tag}', **kw)
        b, _ = arm(tmp, f'on{tag}', store_diag=1, **kw)
        assert trace(tmp, f'off{tag}') == trace(tmp, f'on{tag}') and len(trace(tmp, f'on{tag}')) > 0
        for pa, pb in zip(a.flow_params, b.flow_params):
            assert torch.equal(pa, pb)


def test_store_diag_readouts(tmp_path):
    """Every TB eval carries sd_* and one store_diag.jsonl line; per basin the harmonic shares of a condition sum to 1,
    the draw shares to at most 1, every read row and centre is counted once, and drained / judged counts agree with
    the per-basin truth written."""
    tmp = str(tmp_path)
    a, _ = arm(tmp, 'sd', store_diag=1, **SD_KW)
    recs = [json.loads(l) for l in open(os.path.join(tmp, 'sd', 'metrics.jsonl'))]
    tb = [r['train'] for r in recs if r['phase'] == 'tb']
    assert tb and all('sd_rho_mass' in r and r['sd_basins'] > 0 for r in tb)
    assert all('sd_basins' not in r['train'] for r in recs if r['phase'] == 'mle')
    lines = [json.loads(l) for l in open(os.path.join(tmp, 'sd', 'store_diag.jsonl'))]
    assert len(lines) == len(tb)
    n = min(a.C.shape[0], a.cfg['eval_conds'])
    rows = int((a.cidtb < n).sum())
    for L, r in zip(lines, tb):
        assert sum(L['n_rows']) == min(rows, run.SD_ROWS) and len(L['cid']) == r['sd_basins']
        assert sum(L['n_draw']) <= n * a.cfg['eval_samples']
        for ci in set(L['cid']):
            hs = [h for h, c_ in zip(L['harm_share'], L['cid']) if c_ == ci and h is not None]
            assert not hs or abs(sum(hs) - 1.0) < 1e-3
        dr = sum(1 for p, q in zip(L['p'], L['q']) if p >= 1e-3 and q < 0.1 * p)
        assert dr == r['sd_drained_n']


def test_store_diag_exact_draws_read_thermal_and_harmonic_mass(tmp_path):
    """Planted truth: with exact target draws in place of the model's, every judged basin's equipartition reading
    t_eq and its truth t_true sit near 1 (both thermal), and on Gaussian basins the harmonic shares from stored
    energies, forces and ray curvatures rank the basins like the exact masses."""
    tmp = str(tmp_path)
    kw = dict(CURV_KW, tb_steps=10, eval_every=5, N=6, kinds='cccccc', M=4, sigma=0.05, n_cond=2, n_held=1,
              eval_conds=2, eval_samples=4096, tb_copies=8, tb_kick_lo=0.5, tb_kick_hi=3.0)   # centres = exact minima
    a, _ = arm(tmp, 'ex', store_diag=1, **kw)
    n, S = 2, 4096
    rep = a.C[:n].repeat_interleave(S, 0)
    xp, _ = a.t.sample(rep, gen=torch.Generator(device=a.dev).manual_seed(7))
    lr = a.t.log_r(xp.double(), rep).view(n, S)
    a.phase = 'tb'
    a._evq = (xp.float(), lr, None, n, S, xp)
    a.sd_file = None
    o = a._sd_stats()
    assert o['sd_judged'] > 0 and o['sd_drained_n'] == 0
    assert 0.85 < o['sd_ttrue_med'] < 1.15, o
    assert 0.7 < o['sd_teq_med'] < 1.3, o
    a._evq = (xp.float(), lr, None, n, S, xp)
    import io
    buf = io.StringIO()
    a.sd_file = buf
    a._sd_stats()
    L = json.loads(buf.getvalue())
    assert L['q_share'] == L['p_share'] and all(abs(v) < 1e-9 for v in L['lqp_vor'] if v is not None)
    assert L['t_eq'] == L['t_eq_p'] and all(v == 1.0 for v in L['harm_pd'])
    pairs = [(h, p) for h, p, c_ in zip(L['harm_share'], L['p'], L['cid']) if h is not None and c_ == 0]
    hs = torch.tensor([h for h, _ in pairs]); ps = torch.tensor([p for _, p in pairs])
    assert len(pairs) >= 3 and float((hs - ps).abs().max()) < 0.1, pairs   # Gaussian basins: harmonic mass ~ exact


def test_tb_copies_skew_plants_weights(tmp_path):
    """tb_copies_skew 'f,k': the picked basins (a share of the found ones) hold k x the copies of the rest (curv: whole
    pairs); the pick is fixed by the seed and the rows of the unpicked basins keep their count."""
    tmp = str(tmp_path)
    a, _ = arm(tmp, 'sk', tb_copies_skew='0.5,3', **{**SD_KW, 'tb_steps': 2, 'tb_copies': 2})
    cond, mode, xc = a._centres(a.C, a.cov)
    sb = a._store_build(cond, mode, xc)
    key = cond * run.SD_STRIDE + mode
    picked = torch.isin(key, a._skew_keys)
    assert bool(picked.any()) and bool((~picked).any())
    assert bool((sb['reps'][picked] == 6).all()) and bool((sb['reps'][~picked] == 2).all())
    b, _ = arm(tmp, 'sk2', tb_copies_skew='0.5,3', **{**SD_KW, 'tb_steps': 2, 'tb_copies': 2})
    assert torch.equal(a._skew_keys, b._skew_keys)


def test_store_diag_and_skew_refusals():
    for cfg, msg in ((dict(store_diag=2), 'store_diag 2'),
                     (dict(store_diag=1), 'store_diag reads'),
                     (dict(CURV_KW, store_diag=1, tb_steps=0), 'store_diag reads'),
                     (dict(CURV_KW, store_diag=1, tb_reuse_cap=3), 'tb_reuse_cap'),
                     (dict(CURV_KW, tb_copies_skew='2,3'), 'tb_copies_skew'),
                     (dict(CURV_KW, tb_copies_skew='x'), 'tb_copies_skew'),
                     (dict(tb_copies_skew='0.5,3'), 'tb_copies_skew reweights'),
                     (dict(CURV_KW, tb_copies_skew='0.5,3', tb_copies_by='mass'), 'tb_copies_skew reweights')):
        _refused(_cfg(cfg), msg)


# fresh-row sensor (fresh_sense) and extra kicks toward basins in deficit (fresh_boost), 2026-12-16
FS_KW = dict(SD_KW, tb_refresh_n=2.0)


def test_fresh_sense_leaves_training_unchanged(tmp_path):
    """fresh_sense 1 (readout): same TB loss trace and final weights as without it; it reads every new row once
    (fs_reads = rows made) and store_diag carries a per-basin fresh_d."""
    tmp = str(tmp_path)
    a, _ = arm(tmp, 'off', store_diag=1, **FS_KW)
    b, _ = arm(tmp, 'on', store_diag=1, fresh_sense=1, **FS_KW)
    assert trace(tmp, 'off') == trace(tmp, 'on') and len(trace(tmp, 'on')) > 0
    for pa, pb in zip(a.flow_params, b.flow_params):
        assert torch.equal(pa, pb)
    last = [r for r in map(json.loads, open(os.path.join(tmp, 'on', 'metrics.jsonl'))) if r['phase'] == 'tb'][-1]
    assert last['fs_reads'] > 0 and last['fs_boost_calls'] == 0 and last['fs_basins_read'] > 0
    assert last['fs_reads'] == last['refresh_calls']
    L = [json.loads(l) for l in open(os.path.join(tmp, 'on', 'store_diag.jsonl'))][-1]
    assert any(v is not None for v in L['fresh_d'])


def test_fresh_boost_moves_rows_to_the_deficit_basin(tmp_path):
    """fresh_boost: with one basin planted far in deficit, only it asks for extra rows (at most fresh_boost - 1 times
    its share); an extra refresh re-parents the most-used slots onto that basin (pairs kept whole for curv), keeps the
    store size, and reads every new row."""
    a, _ = arm(str(tmp_path), 'fb', fresh_sense=1, fresh_boost=4.0, fresh_gap=1.0, **{**FS_KW, 'tb_steps': 2})
    fs = a._fs
    B = fs['keys'].numel()
    assert B >= 3
    fs['avg'] = torch.zeros(B, dtype=torch.float64, device=a.dev)
    fs['avg'][1] = 10.0   # basin 1: 10 nats short of the median
    bo = a._fs_boost()
    assert float(bo[1]) == 3.0 and bool((bo[torch.arange(B) != 1] == 0).all())
    n0, r0 = a._st['n'], fs['reads']
    bi = a._fs_basin(a._st['cid'][:n0], a._st['mode'][:n0])
    a._st['uses'][:n0] = 1
    a._st['uses'][(bi != 1).nonzero()[:4, 0]] = 5   # the most-used rows: outside basin 1
    made, app = a._store_refresh(4, pw=bo[bi])
    assert (made, app) == (4, 0) and a._st['n'] == n0 and fs['reads'] == r0 + 4
    bi2 = a._fs_basin(a._st['cid'][:n0], a._st['mode'][:n0])
    assert int((bi2 == 1).sum()) == int((bi == 1).sum()) + 4
    ctr = a._st['ctr'][:n0]
    assert bool((ctr[0::2] == ctr[1::2]).all())   # curv pairs share a centre


def test_fresh_probe_reads_wider_probes_and_leaves_training_unchanged(tmp_path):
    """fresh_probe_hi: training (trace, weights) identical to the plain sensor run; one probe per new row
    (fs_probe_calls = refresh_calls = rows read); the rows read are probes, never stored, made by the store's kick law
    with hi = fresh_probe_hi on the probe generator (the stored rows keep tb_kick_hi on the training generator)."""
    import unittest.mock as um
    tmp = str(tmp_path)
    kw = dict(FS_KW, tb_kick_hi=1.0, fresh_sense=1, store_diag=1)
    reads, kicks = [], []
    orig_read, orig_kick = run.Arm._fs_read, run.Arm.kick_rows

    def read(self, x, cid, mode):
        reads.append(x.clone())
        return orig_read(self, x, cid, mode)

    def kick(self, x, law, noise, lo, hi, gen, modes=None, conds=None):
        fs = getattr(self, '_fs', None)
        kicks.append((hi, fs is not None and gen is fs.get('gen')))
        return orig_kick(self, x, law, noise, lo, hi, gen, modes=modes, conds=conds)
    a, _ = arm(tmp, 'plain', **kw)
    with um.patch.object(run.Arm, '_fs_read', read), um.patch.object(run.Arm, 'kick_rows', kick):
        b, _ = arm(tmp, 'probe', fresh_probe_hi=7.746, **kw)
    assert trace(tmp, 'plain') == trace(tmp, 'probe') and len(trace(tmp, 'probe')) > 0
    for pa, pb in zip(a.flow_params, b.flow_params):
        assert torch.equal(pa, pb)
    last = [r for r in map(json.loads, open(os.path.join(tmp, 'probe', 'metrics.jsonl'))) if r['phase'] == 'tb'][-1]
    assert last['fs_probe_calls'] == last['refresh_calls'] == last['fs_reads'] > 0
    plain = [r for r in map(json.loads, open(os.path.join(tmp, 'plain', 'metrics.jsonl'))) if r['phase'] == 'tb'][-1]
    assert plain['fs_probe_calls'] == 0
    probe_k = [h for h, g in kicks if g]
    assert probe_k and all(h == 7.746 for h in probe_k)               # probes: the probe width, probe generator
    assert 1.0 in {h for h, g in kicks if not g} and max(h for h, g in kicks if not g) < 7.746   # store: narrow
    assert sum(r.shape[0] for r in reads) == last['fs_reads']
    st = b._st['X'][:b._st['n']]
    assert not any(bool((st == p).all(1).any()) for p in torch.cat(reads))   # no probe was stored


def test_fresh_refusals():
    for cfg, msg in ((dict(FS_KW, fresh_sense=2), 'fresh_sense 2'),
                     (dict(FS_KW, fresh_probe_hi=7.0), 'fresh_probe_hi'),
                     (dict(FS_KW, fresh_sense=1, fresh_probe_hi=-1.0), 'fresh_probe_hi'),
                     (dict(FS_KW, fresh_sense=1, fresh_probe_hi=0.1), 'must exceed tb_kick_lo'),
                     (dict(SD_KW, fresh_sense=1), 'fresh_sense reads'),
                     (dict(FS_KW, fresh_sense=1, fresh_boost=0.5), 'fresh_boost 0.5'),
                     (dict(FS_KW, fresh_boost=2.0), 'fresh_boost steers'),
                     (dict(FS_KW, fresh_sense=1, fresh_rate=0.0), 'fresh_rate'),
                     (dict(FS_KW, fresh_sense=1, fresh_gap=-1.0), 'fresh_gap'),
                     (dict(FS_KW, fresh_gap=2.0), 'act only with fresh_sense')):
        _refused(_cfg(cfg), msg)


def test_fresh_probe_ray2_reads_two_ray_seconds_and_leaves_training_unchanged(tmp_path):
    """fresh_probe_ray2: training identical to the plain sensor run; per new pair (curv) one two-ray probe group (4
    energy calls) whose two second points are what the sensor reads; per-basin ln lambda reaches store_diag; a second
    ray's direction is the dimer rotation of the first (lower energy curvature on a stretched basin)."""
    import unittest.mock as um
    tmp = str(tmp_path)
    kw = dict(FS_KW, tb_kick_law='curv', fresh_sense=1, store_diag=1)
    reads = []
    orig_read = run.Arm._fs_read

    def read(self, x, cid, mode):
        reads.append(x.shape[0])
        return orig_read(self, x, cid, mode)
    a, _ = arm(tmp, 'plain', **kw)
    with um.patch.object(run.Arm, '_fs_read', read):
        b, _ = arm(tmp, 'ray2', fresh_probe_ray2=1, **kw)
    assert trace(tmp, 'plain') == trace(tmp, 'ray2') and len(trace(tmp, 'ray2')) > 0
    for pa, pb in zip(a.flow_params, b.flow_params):
        assert torch.equal(pa, pb)
    last = [r for r in map(json.loads, open(os.path.join(tmp, 'ray2', 'metrics.jsonl'))) if r['phase'] == 'tb'][-1]
    assert last['fs_probe_calls'] == 2 * last['refresh_calls'] > 0     # 4 calls per new pair
    assert sum(reads) == last['fs_reads'] == last['refresh_calls']     # two seconds per new pair
    sd = [json.loads(l) for l in open(os.path.join(tmp, 'ray2', 'store_diag.jsonl'))]
    assert sd and 'fresh_lam' in sd[-1]


def test_fresh_probe_ray2_refusals():
    base = {**run.DEFAULTS, **SMALL}
    bad = lambda **kw: run.Arm._refuse_inert({**base, **kw})
    with pytest.raises(ValueError, match="fresh_probe_ray2"):
        bad(fresh_probe_ray2=1)                                       # without fresh_sense
    with pytest.raises(ValueError, match="fresh_ray_hi"):
        bad(fresh_ray_cap=10.0)                                       # inert without fresh_probe_ray2


def test_jump_penalty_smooths_and_refuses(tmp_path):
    """jump_w (knot-jump penalty, energies/prior_flow.py::knot_jump_sq): an MLE run with jump_w 10 ends with a smaller
    jump_rms readout than the same run with jump_w 0 (the readout is on every run), a TB phase with the penalty runs
    and logs jump_pen in its step record, and a negative weight or jump_n 0 is refused."""
    tmp = str(tmp_path)
    kw = dict(mle_max=200, mle_min=200, eval_every=100, tb_steps=4, bins=8, tied=2.0)
    _, s0 = arm(tmp, 'j0', **kw)
    a1, s1 = arm(tmp, 'j1', jump_w=10.0, **kw)
    m0 = [json.loads(l) for l in open(os.path.join(tmp, 'j0', 'metrics.jsonl'))]
    m1 = [json.loads(l) for l in open(os.path.join(tmp, 'j1', 'metrics.jsonl'))]
    j0 = [x['train']['jump_rms'] for x in m0 if 'train' in x and 'jump_rms' in x['train']]
    j1 = [x['train']['jump_rms'] for x in m1 if 'train' in x and 'jump_rms' in x['train']]
    assert j0 and j1, (m0[-1], m1[-1])
    assert j1[-1] < 0.5 * j0[-1], (j0, j1)
    assert any('flat_frac' in x.get('train', {}) for x in m1)
    assert any('jump_pen' in x for x in m1 if x.get('phase') == 'tb'), m1[-1]
    _refused(_cfg({}, jump_w=-1.0), 'jump_w')
    _refused(_cfg({}, jump_n=0), 'jump_n')


def test_bspline_spline_runs_and_refuses(tmp_path):
    """spline bspline (energies/bspline.py through prior_flow._SPLINE): a tiny MLE + TB run completes with finite KL,
    its draws round-trip through the flow (sample, then log_prob finite), the readouts show no knot jumps, a start
    saved under one spline is refused by a run with the other, and rq-only knobs are refused with bspline."""
    import energies.prior_flow as PF
    tmp = str(tmp_path)
    try:
        a, s = arm(tmp, 'b', spline='bspline', tied=0.0, mle_max=80, mle_min=80, eval_every=40, tb_steps=6,
                   save_mle=os.path.join(tmp, 'b_start.pt'))
        m = [json.loads(l) for l in open(os.path.join(tmp, 'b', 'metrics.jsonl'))]
        assert all(math.isfinite(x['train']['kl_med']) for x in m if 'train' in x and 'kl_med' in x['train'])
        assert max(x['train']['jump_rms'] for x in m if 'train' in x and 'jump_rms' in x['train']) == 0.0
        C = a.C[:4].float()
        xq = a.flow.sample(4, C)
        assert torch.isfinite(a.flow.log_prob(xq, C)).all()
        try:
            arm(tmp, 'r', spline='rq', tied=0.0, init_from=os.path.join(tmp, 'b_start.pt'), tb_steps=2)
        except SystemExit as e:
            assert 'spline' in str(e)
        else:
            raise AssertionError('an rq run loaded a bspline start')
    finally:
        PF._SPLINE = 'rq'
    _refused(_cfg({}, spline='bspline', tied=2.0), 'spline bspline')
    _refused(_cfg({}, spline='bspline', tied=0.0, jump_w=1.0), 'spline bspline')
    _refused(_cfg({}, spline='cubic'), "spline 'cubic'")


def test_force_probe_logs_gradient_split(tmp_path):
    """force_probe_every (readout only): a TB force run logs the TB-side and force gradient norms, their cosine in
    [-1, 1], and the share of force rows past the Huber knee; with the probe off none of them is logged, and the
    training trace is identical with the probe on and off (the probe takes no optimiser step and draws nothing)."""
    tmp = str(tmp_path)
    kw = dict(mle_max=40, mle_min=40, tb_steps=10, eval_every=10, force_w_tb=1.0, force_norm='huber',
              force_rows='stored', tb_seed=0)
    arm(tmp, 'on', force_probe_every=2, **kw)
    arm(tmp, 'off', force_probe_every=0, **kw)
    m_on = [json.loads(l) for l in open(os.path.join(tmp, 'on', 'metrics.jsonl'))]
    m_off = [json.loads(l) for l in open(os.path.join(tmp, 'off', 'metrics.jsonl'))]
    on = [x for x in m_on if x.get('phase') == 'tb' and 'fp_cos' in x]
    assert on and all(-1.0 <= x['fp_cos'] <= 1.0 and x['fp_gn_tb'] > 0 and x['fp_gn_force'] > 0 for x in on)
    assert all(0.0 <= x['force_sat'] <= 1.0 for x in on)
    assert not any('fp_cos' in x for x in m_off)
    t_on = [json.loads(l)['loss'] for l in open(os.path.join(tmp, 'on', 'trace.jsonl'))]
    t_off = [json.loads(l)['loss'] for l in open(os.path.join(tmp, 'off', 'trace.jsonl'))]
    assert t_on == t_off


def _hess_ns(**kw):
    """A namespace with H2's target (24 rotated basins, 12 circular rows) for the approximate-Hessian kick laws."""
    import types
    from target import MixtureTarget
    t = MixtureTarget(N=12, kinds='c' * 12, d_c=0, M=1, sigma=0.006, hier=json.loads(H2_LAYOUT))
    cfg = dict(hess_rank=0, hess_n=0, hess_ridge=1e-3, hess_cap=0.2, hess_window=6.0, kick_lo=0.1946, kick_hi=7.746,
               seed=0)
    cfg.update(kw)
    return types.SimpleNamespace(t=t, dev=torch.device('cpu'), cfg=cfg), t


def test_approx_hessian_kick_laws():
    """hess_k (rank 4 of 12): in each basin's frame the 4 stiffest axes keep their widths, the other 8 share one width,
    and the summed curvature sum 1/s^2 is the exact basin's (rel 1e-9); thermal hess_k kicks have unit variance per
    axis of that covariance ([0.8, 1.25] over 4,096 kicks). hess_est with 48 = 4N force points recovers every basin's
    width along its true axes within 10% (points within 6 nats of the minimum: farther ones reach neighbouring basins);
    with 6 = N/2 points the factor stays finite and no width exceeds hess_cap."""
    ns, t = _hess_ns(hess_rank=4)
    C = t.sample_conditions(1, 0)
    m = torch.arange(t.M)
    rep = C.repeat(t.M, 1)
    L = run.Arm._basin_factor(ns, 'hess_k', m, rep)
    s, R = t.sig_of(m, rep), t.R_of(rep, m)
    for i in range(t.M):
        w = torch.diagonal(R[i].T @ L[i] @ L[i].T @ R[i]).sqrt()
        o = torch.argsort(s[i])
        assert torch.allclose(w[o[:4]], s[i][o[:4]], rtol=1e-9)
        assert float(w[o[4:]].max() - w[o[4:]].min()) < 1e-12
        assert abs(float((1 / w ** 2).sum() / (1 / s[i] ** 2).sum()) - 1) < 1e-9
    g = torch.Generator().manual_seed(0)
    mm = torch.randint(0, t.M, (4096,), generator=g)
    x0 = t.mu(C.repeat(4096, 1))[torch.arange(4096), mm]
    x = run.Arm.kick_rows(ns, x0, 'hess_k', t.sigma, 0, 0, g, modes=mm, conds=C.repeat(4096, 1))
    Lr = run.Arm._basin_factor(ns, 'hess_k', mm, C.repeat(4096, 1))
    z = torch.linalg.solve(Lr, t.fold(x - x0)[..., None])[..., 0]
    v = z.var(0)
    assert float(v.min()) >= 0.8 and float(v.max()) <= 1.25, v
    ns, t = _hess_ns(hess_n=48)
    L = run.Arm._basin_factor(ns, 'hess_est', m, rep)
    for i in range(t.M):
        w = torch.diagonal(R[i].T @ L[i] @ L[i].T @ R[i]).sqrt() / s[i]
        assert float(w.min()) > 0.9 and float(w.max()) < 1.1, (i, w)
    assert ns.hess_calls >= t.M * 49
    ns, t = _hess_ns(hess_n=6)
    L = run.Arm._basin_factor(ns, 'hess_est', m, rep)
    assert bool(torch.isfinite(L).all())
    ev = torch.linalg.eigvalsh(L @ L.transpose(1, 2))
    assert float(ev.min()) > 0 and float(ev.max().sqrt()) <= 0.2 + 1e-9


def test_approx_hessian_settings_refused():
    """hess_rank / hess_n only with their kick law, in range; force_norm anchor only with a Hessian-shaped store law."""
    _refused(_cfg(H2C, hess_rank=4), 'hess_rank acts only')
    _refused(_cfg(H2C, tb_kick_law='hess_k'), 'hess_k needs 1 <= hess_rank < N')
    _refused(_cfg(H2C, tb_kick_law='hess_k', hess_rank=12), 'hess_k needs 1 <= hess_rank < N')
    _refused(_cfg(H2C, hess_n=24), 'hess_n / hess_ridge / hess_cap / hess_window act only')
    _refused(_cfg(H2C, kick_law='hess_est', hess_n=1), 'hess_est needs hess_n >= 2')
    _refused(_cfg(H2C, tb_kick_law='loguni', tb_kick_lo=0.2, tb_kick_hi=5.0, force_norm='anchor', force_w_tb=1.0),
             'force_norm anchor')


def test_anchor_force_matches_metric(tmp_path):
    """force_norm 'anchor' with tb_kick_law 'hess' (the exact factor, nearest stored minimum) gives the oracle 'metric'
    loss on rows near the basin centres (where nearest = responsible), to 1e-5; a tiny H2 arm trains with it (TB on
    q's own draws, finite trace)."""
    a, _ = arm(str(tmp_path), 'anc', **{**H2C, 'force_w_tb': 1.0, 'force_norm': 'anchor', 'force_rows': 'fresh',
                                         'force_n': 8})
    assert all(math.isfinite(v) for v in trace(str(tmp_path), 'anc'))
    g = torch.Generator().manual_seed(3)
    m = torch.randint(0, a.t.M, (32,), generator=g)
    cid = torch.zeros(32, dtype=torch.long)
    x = a.t.mu(a.C[cid])[torch.arange(32), m] + 1e-4 * torch.randn(32, a.t.N, dtype=torch.float64, generator=g)
    x = a.t.fold(x).float()
    a.cfg['force_norm'] = 'anchor'
    la, _ = a._force_loss(x, cid, 32)
    a.cfg['force_norm'] = 'metric'
    lm, _ = a._force_loss(x, cid, 32)
    assert abs(float(la) - float(lm)) < 1e-5 * max(1.0, abs(float(lm))), (float(la), float(lm))


def test_skewed_basins():
    """target skew a: the per-axis log-gamma profile integrates to 1 (a 0.3 / 0.7 / 1.0); on H2's layout at a = 0.7 the
    exact sampler's per-axis offsets (basin frame, in widths) have the profile's mean e (psi(k) - ln k) / a and variance
    psi'(k) / a^2 (k = 1 / a^2) within 5% over 20,000 draws, the curvature of log R at each minimum along its axes is
    still -1 / s^2 (5%), and skew 0 leaves log R bit for bit; skew needs hier; a tiny H2 arm trains on it."""
    from target import MixtureTarget
    for a in (0.3, 0.7, 1.0):
        k = 1.0 / a ** 2
        u = torch.linspace(-60, 12, 400001, dtype=torch.float64)
        lz = k - k * math.log(k) + math.lgamma(k) - math.log(a)
        f = torch.exp(-(torch.exp(a * u) - 1 - a * u) / a ** 2 - lz)
        assert abs(float(torch.trapezoid(f, u)) - 1.0) < 1e-6, a
    h = json.loads(H2_LAYOUT)
    t0 = MixtureTarget(N=12, kinds='c' * 12, d_c=0, M=1, sigma=0.006, hier=h)
    t1 = MixtureTarget(N=12, kinds='c' * 12, d_c=0, M=1, sigma=0.006, hier=h, skew=0.0)
    C = t0.sample_conditions(1, 0)
    x, _ = t0.sample(C.repeat(256, 1), gen=torch.Generator().manual_seed(1))
    assert torch.equal(t0.log_r(x, C.repeat(256, 1)), t1.log_r(x, C.repeat(256, 1)))
    a = 0.7
    k = 1.0 / a ** 2
    t = MixtureTarget(N=12, kinds='c' * 12, d_c=0, M=1, sigma=0.006, hier=h, skew=a)
    m = torch.full((20000,), 5, dtype=torch.long)
    rep = C.repeat(20000, 1)
    xs, _ = t.sample(rep, gen=torch.Generator().manual_seed(2), modes=m)
    z = t.offsets(xs, rep, m) / t.sig_of(m, rep)
    mean = t.skew_eps[5] * (torch.special.digamma(torch.tensor(k, dtype=torch.float64)) - math.log(k)) / a
    var = float(torch.special.polygamma(1, torch.tensor(k, dtype=torch.float64))) / a ** 2
    assert float((z.mean(0) - mean).abs().max()) < 0.05 * math.sqrt(var), (z.mean(0), mean)
    assert float((z.var(0) / var - 1).abs().max()) < 0.05, z.var(0) / var
    mu = t.mu(C)[0, 5]
    R, s = t.R_of(C, torch.tensor([5]))[0], t.sig_of(torch.tensor([5]), C)[0]
    for j in range(12):
        e = 1e-3 * float(s[j]) * R[:, j]
        X = torch.stack([mu - e, mu, mu + e])
        lr = t.log_r(X, C.repeat(3, 1))
        curv = float(lr[0] - 2 * lr[1] + lr[2]) / (1e-3 * float(s[j])) ** 2
        assert abs(curv * float(s[j]) ** 2 + 1.0) < 0.05, (j, curv * float(s[j]) ** 2)
    with pytest.raises(ValueError):
        MixtureTarget(N=2, kinds='cc', d_c=0, M=2, sigma=0.05, skew=0.5)


def test_skewed_arm_trains(tmp_path):
    """A tiny H2 arm on skewed basins (skew 0.7) with the exact-Hessian store runs MLE and TB to finite losses."""
    a, _ = arm(str(tmp_path), 'skew', **{**H2C, 'skew': 0.7})
    assert all(math.isfinite(v) for v in trace(str(tmp_path), 'skew'))
