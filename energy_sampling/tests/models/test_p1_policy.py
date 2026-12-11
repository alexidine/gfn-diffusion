"""models/p1_policy.py: the order-free SDE policy over P1 boxes of N molecules.

What each test would catch:
  1. a layout that puts a molecule's centroid or orientation rows, or the periodic rows, in the wrong place;
  2. a policy that reads the storage order of the molecules: permuting them must permute their outputs exactly and
     leave the cell's outputs unchanged;
  3. a policy that reads absolute centroids (a common translation must change nothing) or is not periodic in a
     centroid (one molecule moved by a full latent period must change nothing);
  4. hands or the condition not reaching the output, or a condition-width mismatch passing silently;
  5. zero_init heads that do not start at zero, or a policy GFN cannot drive: a forward trajectory and its replay
     through GFN's wants_raw_state path must agree, and gradients must reach the policy.

CPU only; needs MXtalTools on the path (orientation features).

    python -m pytest -q tests/models/test_p1_policy.py
"""
import pytest
import torch

from models.p1_policy import P1Layout, P1SetPolicy, pair_features

N, T_DIM, B = 5, 8, 3


def _state(b=B, n=N, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(b, 6 + 6 * n, generator=g) * 1.8 - 0.9


def _policy(**kw):
    torch.manual_seed(0)
    return P1SetPolicy(N, T_DIM, zero_init=False, **kw).eval()


def _t(b=B):
    return torch.randn(b, T_DIM, generator=torch.Generator().manual_seed(1))


def test_layout_rows():
    L = P1Layout(N)
    s = _state()
    cell, cen, ori = L.split(s)
    assert torch.equal(L.join(cell, cen, ori), s)
    assert torch.equal(cen[:, 2], s[:, 6 + 6:6 + 9]) and torch.equal(ori[:, 2], s[:, 6 + 3 * N + 6:6 + 3 * N + 9])
    per = L.periodic_rows()
    assert sum(per) == 3 * N + N and not any(per[:6]) and per[6 + 3 * N + 1] and not per[6 + 3 * N]


def test_permuting_molecules_permutes_their_outputs_and_not_the_cells():
    p, L = _policy(), P1Layout(N)
    s, t = _state(), _t()
    hands = torch.tensor([[1, 1, -1, -1, 1]] * B, dtype=torch.float32)
    perm = torch.tensor([3, 0, 4, 1, 2])
    cell, cen, ori = L.split(s)
    s2 = L.join(cell, cen[:, perm], ori[:, perm])
    with torch.no_grad():
        out, out2 = p(s, t, hands=hands), p(s2, t, hands=hands[:, perm])
    for a, b in ((out[:, :L.dim], out2[:, :L.dim]), (out[:, L.dim:], out2[:, L.dim:])):
        c1, m1, o1 = L.split(a)
        c2, m2, o2 = L.split(b)
        assert torch.allclose(c1, c2, atol=1e-5)
        assert torch.allclose(m1[:, perm], m2, atol=1e-5) and torch.allclose(o1[:, perm], o2, atol=1e-5)


def test_a_common_translation_and_a_full_period_change_nothing():
    p, L = _policy(), P1Layout(N)
    s, t = _state(), _t()
    cell, cen, ori = L.split(s)
    shifted = L.join(cell, cen + torch.tensor([0.37, -0.81, 1.23]), ori)
    one_period = cen.clone()
    one_period[:, 1] += 2.0
    with torch.no_grad():
        out = p(s, t)
        assert torch.allclose(out, p(shifted, t), atol=1e-5)
        assert torch.allclose(out, p(L.join(cell, one_period, ori), t), atol=1e-5)
    assert torch.allclose(pair_features(cen + 0.5), pair_features(cen), atol=1e-6)


def test_hands_and_condition_reach_the_output():
    p, s, t = _policy(cond_dim=4), _state(), _t()
    cond = torch.randn(B, 4)
    hands = torch.ones(B, N)
    flipped = hands.clone()
    flipped[:, 0] = -1
    with torch.no_grad():
        out = p(s, t, cond=cond, hands=hands)
        assert not torch.allclose(out, p(s, t, cond=cond, hands=flipped))
        assert not torch.allclose(out, p(s, t, cond=cond + 1.0, hands=hands))
    with pytest.raises(ValueError, match='condition'):
        p(s, t)


def test_p1_gfn_hands_the_condition_and_hands_to_the_policy():
    """P1GFN passes the condition embedding (vector conditions) and the bound hands on every route; changing either
    changes the trajectory log-probabilities of the same states, and fwd and replay agree."""
    from models.p1_gfn import P1GFN
    from utils import get_gfn_init_state, uniform_discretizer
    L = P1Layout(N)
    torch.manual_seed(0)
    gfn = P1GFN(dim=L.dim, s_emb_dim=32, conditions_dim=3, harmonics_dim=8, t_dim=T_DIM, device='cpu',
                angular_mask=L.periodic_rows(), dplr_rank=0, conditional=True, conditions_type='vector',
                condition_embedding_dim=4)
    gfn.forward_policy = P1SetPolicy(N, T_DIM, cond_dim=4, zero_init=False)
    init = get_gfn_init_state(4, L.dim, 'cpu')
    cond = torch.randn(4, 3)
    hands = torch.tensor([[1, 1, 1, -1, -1]] * 4, dtype=torch.float32)
    disc = lambda b: uniform_discretizer(b, 6)
    with torch.no_grad():
        gfn.bind_hands(hands)
        s, pf, pb, _ = gfn.get_traj_fwd(init, disc, None, cond, None, detach_traj=True)
        _, rpf, _, _ = gfn.get_traj_replay(s, disc, cond, None)
        assert torch.isfinite(pf).all() and torch.allclose(pf, rpf)
        _, rpf_cond, _, _ = gfn.get_traj_replay(s, disc, cond + 1.0, None)
        gfn.bind_hands(-hands)
        _, rpf_hands, _, _ = gfn.get_traj_replay(s, disc, cond, None)
        gfn.bind_hands(hands[:2])
        with pytest.raises(ValueError, match='rows of hands'):
            gfn.get_traj_replay(s, disc, cond, None)
    assert not torch.allclose(rpf, rpf_cond) and not torch.allclose(rpf, rpf_hands)


def test_zero_init_starts_at_zero_and_gfn_drives_it():
    from models.gfn import GFN
    from utils import get_gfn_init_state, uniform_discretizer
    L = P1Layout(N)
    torch.manual_seed(0)
    gfn = GFN(dim=L.dim, s_emb_dim=32, conditions_dim=0, harmonics_dim=8, t_dim=T_DIM, device='cpu',
              angular_mask=L.periodic_rows(), dplr_rank=0)
    gfn.forward_policy = P1SetPolicy(N, T_DIM)
    with torch.no_grad():
        assert torch.equal(gfn.forward_policy(_state(), _t()), torch.zeros(B, 2 * L.dim))
    init = get_gfn_init_state(4, L.dim, 'cpu')
    disc = lambda b: uniform_discretizer(b, 6)
    with torch.no_grad():
        s, pf, pb, _ = gfn.get_traj_fwd(init, disc, None, False, None, detach_traj=True)
        _, rpf, rpb, _ = gfn.get_traj_replay(s, disc, False, None)
    assert s.shape[-1] == L.dim and torch.isfinite(s).all() and torch.isfinite(pf).all()
    assert torch.allclose(pf, rpf) and torch.allclose(pb, rpb)
    _, rpf, _, _ = gfn.get_traj_replay(s, disc, False, None)
    rpf.sum().backward()
    grads = [q.grad for q in gfn.forward_policy.parameters() if q.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)
