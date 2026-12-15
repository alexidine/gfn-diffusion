"""cfg grad_noise_probe (train.py::Modeller._grad_noise_probe): the block's parser, and the probe on a stub modeller
with a small linear model -- it writes no .grad, leaves the global RNG stream where it was, and its g2 / tr_sigma /
Huber-knee readings match a brute-force computation on the same halves."""
import types

import pytest
import torch

from config_invariants import parse_grad_noise_probe
from train import Modeller


def test_the_parser_reads_null_as_off_and_refuses_malformed_blocks():
    assert parse_grad_noise_probe(None) is None
    assert parse_grad_noise_probe({'every': 100}) == {'every': 100}
    for bad in ({'every': 0}, {'every': True}, {'every': 2.5}, {'every': '5'}, {'every': 10, 'x': 1}, {}, 7):
        with pytest.raises((TypeError, ValueError)):
            parse_grad_noise_probe(bad)


def _stub(step, betas):
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    args = types.SimpleNamespace(**{f'{k}_loss_coeffs': types.SimpleNamespace(beta=b) for k, b in betas.items()})
    stub = types.SimpleNamespace(gfn_model=model, step_ind=step, args=args, mode_repeats=lambda k: 1,
                                 GRAD_NOISE_BRANCHES=Modeller.GRAD_NOISE_BRANCHES)
    stub._grad_noise_probe_once = lambda *a: Modeller._grad_noise_probe_once(stub, *a)
    return stub, model


def _branch(model, n, weights=None, seed=1):
    g = torch.Generator().manual_seed(seed)
    x, y = torch.randn(n, 4, generator=g), torch.randn(n, generator=g) * 3
    r = model(x).squeeze(-1) - y
    rows = r ** 2
    loss = rows.mean() if weights is None else (rows * weights).sum() / weights.sum()
    d = {'_probe_rows': rows, '_probe_w': weights, 'resid': r.detach()}
    return loss, d, x, y


def test_the_probe_writes_no_grad_keeps_the_rng_stream_and_matches_brute_force():
    step, n = 300, 40
    stub, model = _stub(step, {'bwd': 10.0, 'replay': 2.0})
    w = torch.rand(n, generator=torch.Generator().manual_seed(3)) + 0.5
    lb, db, xb, yb = _branch(model, n, seed=1)
    lr, dr, xr, yr = _branch(model, n, weights=w, seed=2)
    sub = {'bwd': (lb, db, True), 'replay': (lr, dr, True)}
    rng = torch.get_rng_state()
    Modeller._grad_noise_probe(stub, sub, {'bwd': 0.2, 'replay': 0.8})
    assert torch.equal(rng, torch.get_rng_state())
    assert all(p.grad is None for p in model.parameters())
    # the real backward still runs on the retained graph
    (0.2 * lb + 0.8 * lr).backward()
    assert all(p.grad is not None for p in model.parameters())

    acc = stub._gnoise_acc
    gen = torch.Generator(device='cpu').manual_seed(step)
    params = list(model.parameters())
    for k, rows_w, resid, beta in (('bwd', None, db['resid'], 10.0), ('replay', w, dr['resid'], 2.0)):
        perm = torch.randperm(n, generator=gen)
        b = n // 2
        x, y = (xb, yb) if k == 'bwd' else (xr, yr)
        gs = []
        for idx in (perm[:b], perm[b:2 * b]):
            rows = (model(x[idx]).squeeze(-1) - y[idx]) ** 2
            loss = rows.mean() if rows_w is None else (rows * rows_w[idx]).sum() / rows_w[idx].sum()
            gs.append(torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, params)]))
        g2 = float(gs[0] @ gs[1])
        tr = b * float(((gs[0] - gs[1]) ** 2).sum()) / 2
        assert acc[f'{k}/g2'][0] == pytest.approx(g2, rel=1e-5)
        assert acc[f'{k}/tr_sigma'][0] == pytest.approx(tr, rel=1e-5)
        a = resid.abs()
        assert acc[f'{k}/past_knee_frac'][0] == pytest.approx(float((a > beta).float().mean()))
        ww = torch.ones(n) if rows_w is None else rows_w
        push = torch.clamp(a, max=beta) * ww
        assert acc[f'{k}/past_knee_push_share'][0] == pytest.approx(float(push[a > beta].sum() / push.sum()), rel=1e-5)
    assert 'cos_bwd_replay' in acc

    out = Modeller._grad_noise_metrics(stub)
    assert out['gnoise/probes'] == 1.0
    g2 = acc['bwd/g2'][0]
    assert out['gnoise/bwd/B_simple'] == (acc['bwd/tr_sigma'][0] / g2 if g2 > 0 else float('inf'))
    assert not hasattr(stub, '_gnoise_acc')     # published means reset the accumulators


def test_a_probe_that_raises_disables_itself_and_a_coupled_branch_is_skipped():
    stub, model = _stub(5, {'bwd': 10.0, 'replay': 2.0})
    lb, db, _, _ = _branch(model, 40, seed=1)
    stub.args.bwd_loss_coeffs.vg_lb = 1.0           # a row-coupling term: the branch is skipped, not mis-read
    Modeller._grad_noise_probe(stub, {'bwd': (lb, db, True)}, {'bwd': 1.0})
    assert stub._gnoise_acc == {'bwd/skipped_coupled': (1.0, 1)}   # nothing measured, no probe counted
    stub.args.bwd_loss_coeffs.vg_lb = 0.0
    db['_probe_rows'] = 'not a tensor'
    Modeller._grad_noise_probe(stub, {'bwd': (lb, db, True)}, {'bwd': 1.0})
    assert stub._grad_noise_probe_dead is True
    assert Modeller._grad_noise_metrics(stub)['gnoise/disabled'] == 1.0
