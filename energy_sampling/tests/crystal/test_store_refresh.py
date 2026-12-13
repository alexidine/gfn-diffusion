"""The store refresh (stage.store_refresh) on the trainer side (train.py Modeller._refresh_rows, _refresh_kicks,
_panel_entries, _owe_refresh, _store_refresh, _refresh_update, _overfit_controller_updates) and the in-place rewrite it
uses (crystal_store.CrystalStore.replace_children), on a Modeller built without __init__ around a real CrystalStore
(store_stub). The flow's density is replaced by a stub where a test needs one. The fused-step wiring (owed per step,
paid on rollout steps beside the growth) is in test_overfit_fused_step.py. CPU.

    python -m pytest -q tests/crystal/test_store_refresh.py
"""
import io
import math
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from energy_sampling import crystal_store as CS
from energy_sampling.buffer import ORIGIN_ROLLOUT
from energy_sampling.tests.crystal import store_stub as S

pytestmark = pytest.mark.fast

REFRESH = {'n': 0.0, 'target': 0.1, 'n_max': 400.0}


class Tracker:
    def __init__(self):
        self.calls = []

    def update_best_energy(self, cid, energy, energy_phys=None):
        self.calls.append((cid.clone(), energy.clone()))


def stage(twin=None, refresh=None, every=20, name='tb', tether=None):
    return SimpleNamespace(name=name, fwd_rollout_every=every, replay_tether=tether, twin_readout=twin,
                           store_refresh=refresh, bwd_sampling_mode='prior')


def modeller(monkeypatch, panel_rows=64, grow=64, ef=None, max_rows=2000, onpolicy=True):
    """A stub modeller whose store holds the seed rows, 12 on-policy rows (onpolicy), a twin-readout panel of
    `panel_rows` kicked children (built at step 5) and `grow` more kicked children grown at step 6."""
    m = S.build(ef=ef, max_rows=max_rows)
    m.condition_log_z = Tracker()
    m._anchor_energy = lambda scored, energy: (energy, None)
    m.mode_repeats = lambda mode: 1
    S.shift_kick(monkeypatch)
    if onpolicy:
        fwd, batch = S.rollout(torch.arange(12) % 4)
        m._store_admit(fwd, batch, ORIGIN_ROLLOUT)
    m._growth_owed = 0
    m.protocol.stage = stage(twin={'rows': panel_rows} if panel_rows else None, refresh=dict(REFRESH))
    if panel_rows:
        m._twin_panel()
    m.step_ind = 6
    for lo in range(0, grow, 64):
        m._grow_kicks(min(64, grow - lo))
    m.step_ind = 7
    return m


def kicks(st):
    return torch.nonzero(st.origin[:st.high_water] == CS.ORIGIN_KICK).flatten()


def kicked_children(st):
    hw = st.high_water
    return torch.nonzero((st.kind[:hw] == CS.CHILD) & (st.origin[:hw] == CS.ORIGIN_KICK)).flatten()


def drawable_kicks(st):
    hw = st.high_water
    return torch.nonzero((st.kind[:hw] == CS.CHILD) & (st.origin[:hw] == CS.ORIGIN_KICK)
                         & ((st.flags[:hw] & CS.UNDRAWN) == 0)).flatten()


def stub_density(m, stored_bonus=0.5):
    """log_pf = log R, plus stored_bonus on the first half of each call (the panel's stored rows come first)."""
    def resid(x, cid, log_r, discretizer):
        lpf = log_r.clone().float()
        lpf[:x.shape[0] // 2] += stored_bonus
        return lpf, lpf - log_r
    m._store_rows_resid = resid


def trained_on(st, rows):
    st.touch(rows, st.epoch, torch.zeros(int(rows.numel())), torch.zeros(int(rows.numel())), 0)


# ---- CrystalStore.replace_children --------------------------------------------------------------------------------

def test_replace_children_resets_every_column_that_defines_the_row(monkeypatch):
    """Every column is either rewritten (x, log_r, energy, the UNDRAWN bit, draws, log_q, log_q_birth, resid, q_step,
    birth_step) or kept (cid, kind, origin, parent, the EVAL bit); the list covers every column the store has."""
    m = modeller(monkeypatch, panel_rows=0)
    st = m.row_store
    r = kicks(st)[:3]
    st.touch(r, st.epoch, torch.tensor([-1.0, -2.0, -3.0]), torch.tensor([0.5, 0.5, 0.5]), 6)
    st.flags[r[2]] |= CS.EVAL
    assert bool((st.draws[r] == 1).all()) and bool(torch.isfinite(st.log_q[r]).all())
    keep = {k: getattr(st, k)[r].clone() for k in ('cid', 'kind', 'origin', 'parent')}
    epoch, gen = st.epoch, st.generation
    x = st.x[r] + 0.05
    assert st.replace_children(r, x, torch.tensor([-4.0, -5.0, -6.0]), torch.tensor([7.0, 8.0, 9.0]), 11,
                               torch.tensor([False, True, False])) == 3
    rewritten = {'x', 'log_r', 'energy', 'flags', 'draws', 'log_q', 'log_q_birth', 'resid', 'q_step', 'birth_step'}
    assert rewritten | set(keep) == {name for name, _ in st._columns}
    assert torch.equal(st.x[r], x) and st.log_r[r].tolist() == [-4.0, -5.0, -6.0]
    assert st.energy[r].tolist() == [7.0, 8.0, 9.0]
    assert [int(f) & CS.UNDRAWN for f in st.flags[r]] == [0, CS.UNDRAWN, 0]
    assert int(st.flags[r[2]]) & CS.EVAL                                     # the EVAL bit is kept
    assert bool((st.draws[r] == 0).all()) and bool(torch.isnan(st.log_q[r]).all())
    assert bool(torch.isnan(st.log_q_birth[r]).all()) and bool(torch.isnan(st.resid[r]).all())
    assert bool((st.q_step[r] == -1).all()) and bool((st.birth_step[r] == 11).all())
    assert all(torch.equal(getattr(st, k)[r], v) for k, v in keep.items())
    assert st.epoch == epoch + 1 and st.generation == gen + 1 and st.seed_intact
    assert st.touch(r, epoch, torch.zeros(3), torch.zeros(3), 12) == 0      # a draw before the rewrite writes nothing
    assert bool((st.draws[r] == 0).all())
    st.check()


def test_replace_children_writes_terms_on_a_store_with_them(monkeypatch):
    from energy_sampling.tests.crystal.test_store_temperatures import TermEnergy
    m = modeller(monkeypatch, panel_rows=0, ef=TermEnergy(), onpolicy=False)
    st = m.row_store
    r = kicks(st)[:2]
    x = st.x[r] + 0.05
    terms = TermEnergy.seed_terms(x, st.cid[r])
    st.replace_children(r, x, st.log_r[r] - 1, st.energy[r] + 1, 9, [False, False], terms=terms)
    assert torch.equal(st.terms(r), terms)
    with pytest.raises(CS.CrystalStoreError, match='needs terms'):
        st.replace_children(r, x, st.log_r[r], st.energy[r], 9, [False, False])
    st.check()
    m._refresh_rows = lambda n: r[:n]
    m._refresh_kicks(2)                                     # the trainer's re-kick writes the scored terms
    assert m._refresh_tally['replaced'] == 2 and torch.equal(st.terms(r), TermEnergy.seed_terms(st.x[r], st.cid[r]))
    st.check()


def test_replace_children_moves_a_row_in_and_out_of_its_pool(monkeypatch):
    m = modeller(monkeypatch, panel_rows=0)
    st = m.row_store
    r = kicks(st)[:2]
    drawable, undrawn = st.n_drawable(CS.CHILD), st.stats()['store/undrawn']
    st.replace_children(r, st.x[r] + 0.01, st.log_r[r], st.energy[r], 7, torch.tensor([True, False]))
    assert st.n_drawable(CS.CHILD) == drawable - 1 and st.stats()['store/undrawn'] == undrawn + 1
    st.check()
    st.replace_children(r[:1], st.x[r[:1]] + 0.01, st.log_r[r[:1]], st.energy[r[:1]], 8, torch.tensor([False]))
    assert st.n_drawable(CS.CHILD) == drawable and st.stats()['store/undrawn'] == undrawn
    st.check()


def test_replace_children_refuses_every_row_but_a_kicked_child(monkeypatch):
    m = modeller(monkeypatch, panel_rows=0)
    st = m.row_store
    hw = st.high_water
    anchor = int(torch.nonzero(st.kind[:hw] == CS.ANCHOR).flatten()[0])
    seed_child = int(torch.nonzero((st.kind[:hw] == CS.CHILD) & (st.origin[:hw] == CS.ORIGIN_SEED)).flatten()[0])
    onpolicy = int(torch.nonzero(st.kind[:hw] == CS.ONPOLICY).flatten()[0])
    for row in (anchor, seed_child, onpolicy):
        with pytest.raises(CS.CrystalStoreError, match='only kicked children'):
            st.replace_children([row], st.x[[row]], st.log_r[[row]], st.energy[[row]], 9, [False])
    k = int(kicks(st)[0])
    with pytest.raises(CS.CrystalStoreError, match='twice'):
        st.replace_children([k, k], st.x[[k, k]], st.log_r[[k, k]], st.energy[[k, k]], 9, [False, False])
    with pytest.raises(CS.CrystalStoreError, match='non-finite'):
        st.replace_children([k], st.x[[k]], torch.tensor([float('nan')]), st.energy[[k]], 9, [False])
    st.check()


def test_a_compact_sidecar_round_trips_after_a_replace(monkeypatch):
    m = modeller(monkeypatch, panel_rows=0)
    st = m.row_store
    r = kicks(st)[:4]
    st.replace_children(r, st.x[r] + 0.02, st.log_r[r] - 1, st.energy[r] + 1, 12, torch.tensor([True, False] * 2))
    state = st.state_dict(compact=True)
    assert state['seed_digest'] is not None                  # seed rows untouched: the sidecar stays compact
    fresh = S.build().row_store
    fresh.apply_state(state)
    hw = st.high_water
    for name, _ in st._columns:
        a, b = getattr(st, name)[:hw], getattr(fresh, name)[:hw]
        assert torch.equal(torch.nan_to_num(a.float(), nan=-7.0), torch.nan_to_num(b.float(), nan=-7.0)), name
    fresh.check()


# ---- the draw -----------------------------------------------------------------------------------------------------

def uniform_draw_check(m, elig, draws=4000, m_=16):
    """draws of m_ slots: distinct within a draw, never outside elig, each slot of elig drawn m_ / |elig| of the time
    and the panel's share of the slots drawn its share of elig (binomial bounds at about 5 sigma)."""
    st = m.row_store
    counts = torch.zeros(st.high_water, dtype=torch.long)
    for _ in range(draws):
        rows = m._refresh_rows(m_)
        assert rows.numel() == m_ and torch.unique(rows).numel() == m_
        counts[rows] += 1
    assert int(counts[~torch.isin(torch.arange(st.high_water), elig)].sum()) == 0
    p = m_ / elig.numel()
    c = counts[elig].double()
    assert abs(float(c.mean()) - draws * p) < 1e-9
    assert float((c - draws * p).abs().max()) < 5 * math.sqrt(draws * p * (1 - p))
    panel = torch.isin(elig, m._ovf_panel['slots'])
    share = float(c[panel].sum() / c.sum())
    expect = float(panel.float().mean())
    assert abs(share - expect) < 5 * math.sqrt(expect * (1 - expect) / (draws * m_))


def test_the_draw_is_uniform_over_every_kicked_child_drawable_or_not(monkeypatch):
    """4,000 draws of 16 from the 128 kicked children (64 panel children, 64 grown), one panel and one non-panel child
    stored undrawn: never a seed child, anchor or on-policy row; the undrawn kicked children are drawn at the same rate
    as the rest."""
    m = modeller(monkeypatch)
    st = m.row_store
    elig = kicked_children(st)
    assert elig.numel() == 128 and drawable_kicks(st).numel() == 128
    s = m._ovf_panel['slots']
    off = torch.stack([elig[~torch.isin(elig, s)][0], s[0]])
    st.replace_children(off, st.x[off] + 0.01, st.log_r[off], st.energy[off], 7, [True, True])
    assert drawable_kicks(st).numel() == 126
    uniform_draw_check(m, elig)


@pytest.mark.parametrize('rounds', [0, 1])
def test_the_draw_stays_uniform_and_complete_when_the_proposals_fall_short(monkeypatch, rounds):
    """After a free (seed_intact False) the proposals cover the whole store, seed rows included. With no proposal round
    (rounds 0: the enumeration alone) or one round of 8 proposals (a partial take, the enumeration completing it) the
    draw still returns all m slots, uniformly over the kicked children."""
    m = modeller(monkeypatch)
    st = m.row_store
    seed_child = torch.nonzero((st.kind[:st.high_water] == CS.CHILD)
                               & (st.origin[:st.high_water] == CS.ORIGIN_SEED)).flatten()[:1]
    st.remove(seed_child)
    assert not st.seed_intact
    m.REFRESH_PROPOSAL_ROUNDS, m.REFRESH_MIN_PROPOSALS = rounds, 8
    uniform_draw_check(m, kicked_children(st))


def test_the_draw_delivers_from_a_thinned_store_with_few_kicked_children(monkeypatch):
    """The production rounds (16, 256) over a store whose seed is no longer intact and whose kicked children are under
    1/128 of its slots: every one of m = 40 re-kicks finds a child (before the enumeration: about 27 percent dropped)."""
    m = modeller(monkeypatch, panel_rows=0, grow=40, max_rows=200000, onpolicy=False)
    st = m.row_store
    fwd, batch = S.rollout(torch.arange(64) % 4)
    while st.high_water < 16000:                     # on-policy filler rows push the kicked share under 1/128
        m._store_admit(fwd, batch, ORIGIN_ROLLOUT)
    assert kicked_children(st).numel() * 128 < st.high_water
    st.remove(torch.nonzero(st.kind[:st.high_water] == CS.ONPOLICY).flatten()[:1])
    assert not st.seed_intact
    for _ in range(20):
        rows = m._refresh_rows(40)
        assert sorted(rows.tolist()) == sorted(kicked_children(st).tolist())


def test_a_kicked_child_a_rekick_left_undrawn_stays_in_the_draw(monkeypatch):
    """Panel or not: a kicked child stored undrawn is re-kicked like any other, so an out-of-window kick is recycled."""
    m = modeller(monkeypatch, grow=64)
    st = m.row_store
    s = m._ovf_panel['slots']
    other = kicked_children(st)[~torch.isin(kicked_children(st), s)][:1]
    both = torch.cat([s[:1], other])
    st.replace_children(both, st.x[both] + 0.01, st.log_r[both], st.energy[both], 7, [True, True])
    seen = torch.cat([m._refresh_rows(8) for _ in range(200)]).tolist()
    assert int(s[0]) in seen and int(other[0]) in seen


def test_the_draw_returns_what_it_finds_and_nothing_without_kicked_children(monkeypatch):
    m = modeller(monkeypatch, panel_rows=0, grow=5)
    rows = m._refresh_rows(20)
    assert sorted(rows.tolist()) == sorted(kicked_children(m.row_store).tolist())
    m = modeller(monkeypatch, panel_rows=0, grow=0)
    assert m._refresh_rows(20).numel() == 0


# ---- the re-kick --------------------------------------------------------------------------------------------------

def test_a_rekick_replaces_the_child_in_its_slot_and_retwins_a_panel_pair(monkeypatch):
    m = modeller(monkeypatch)
    st = m.row_store
    panel = m._ovf_panel
    s = panel['slots']
    picks = torch.cat([s[:3], drawable_kicks(st)[~torch.isin(drawable_kicks(st), s)][:2]])
    m._refresh_rows = lambda n: picks[:n]
    before = {k: getattr(st, k)[picks].clone() for k in ('x', 'cid', 'parent')}
    old_twin = panel['twin_x'][:3].clone()
    trained_on(st, picks)
    calls, n_rows = len(m.energy_function.calls), st.n_rows
    m.step_ind = 9
    m._refresh_kicks(5)
    assert [int(c.shape[0]) for c in m.energy_function.calls[calls:]] == [8]     # 5 children + 3 twins, one call
    assert st.n_rows == n_rows                                                    # replaced, not appended
    assert not torch.equal(st.x[picks], before['x'])
    assert torch.equal(st.cid[picks], before['cid']) and torch.equal(st.parent[picks], before['parent'])
    assert bool((st.birth_step[picks] == 9).all()) and bool((st.draws[picks] == 0).all())
    assert bool(torch.isnan(st.log_q[picks]).all())
    sq = (st.x[picks] ** 2).sum(-1)
    assert torch.allclose(st.log_r[picks], -sq - st.cid[picks].float() / 10)     # scored by the stub energy
    assert bool((panel['birth'][:3] == 9).all()) and bool(panel['twin_ok'][:3].all())
    assert not torch.equal(panel['twin_x'][:3], old_twin) and not torch.equal(panel['twin_x'][:3], st.x[s[:3]])
    assert torch.allclose(panel['twin_log_r'][:3], -(panel['twin_x'][:3] ** 2).sum(-1) - st.cid[s[:3]].float() / 10)
    t = m._refresh_tally
    assert (t['rows'], t['picked'], t['kept'], t['replaced'], t['twins'], t['dropped']) == (8, 5, 0, 5, 3, 0.0)
    assert len(m.condition_log_z.calls[-1][0]) == 5                               # the children's minima only
    stub_density(m)
    assert m._overfit_readouts(None)['store/overfit_pairs'] == 64                 # every pair still valid
    st.check()


def test_a_rekick_outside_the_windows_stores_the_child_undrawn_and_its_twin_not_ok(monkeypatch):
    m = modeller(monkeypatch)
    st = m.row_store
    s = m._ovf_panel['slots']
    m._refresh_rows = lambda n: s[:n]
    m.energy_function.packing = 0.95                       # outside the packing window (0.5, 0.9)
    m._refresh_kicks(2)
    assert bool(((st.flags[s[:2]] & CS.UNDRAWN) != 0).all()) and not bool(m._ovf_panel['twin_ok'][:2].any())
    st.check()


def test_a_rekick_that_kept_its_anchor_costs_nothing_and_leaves_the_row(monkeypatch):
    m = modeller(monkeypatch)
    st = m.row_store
    S.shift_kick(monkeypatch, keep=lambda c: torch.ones(len(c), dtype=torch.bool))
    before = st.x[:st.high_water].clone()
    panel = {k: v.clone() for k, v in m._ovf_panel.items() if torch.is_tensor(v)}
    calls = len(m.energy_function.calls)
    m._refresh_kicks(3)
    assert len(m.energy_function.calls) == calls and torch.equal(st.x[:st.high_water], before)
    assert all(torch.equal(m._ovf_panel[k], v) for k, v in panel.items())
    assert m._refresh_tally['kept'] == 3 and m._refresh_tally['rows'] == 0 and m._refresh_tally['picked'] == 3


def test_a_nonfinite_rekick_leaves_the_child_and_its_pair(monkeypatch):
    m = modeller(monkeypatch)
    st = m.row_store
    s = m._ovf_panel['slots']
    m._refresh_rows = lambda n: s[:n]
    real = m._score_kicks

    def nan_children(x, cid, where):
        out = list(real(x, cid, where))
        out[0] = out[0].clone()
        out[0][:2] = float('nan')                           # the two children; their twins come after
        return tuple(out)
    m._score_kicks = nan_children
    before, panel = st.x[s[:2]].clone(), m._ovf_panel['twin_x'][:2].clone()
    m._refresh_kicks(2)
    assert torch.equal(st.x[s[:2]], before) and torch.equal(m._ovf_panel['twin_x'][:2], panel)
    assert m._refresh_tally['kept'] == 2 and m._refresh_tally['replaced'] == 0 and m._refresh_tally['rows'] == 4


def test_a_shortfall_of_children_is_dropped_and_counted(monkeypatch):
    m = modeller(monkeypatch, panel_rows=0, grow=3)
    m._refresh_kicks(10)
    assert m._refresh_tally['picked'] == 3 and m._refresh_tally['dropped'] == 7.0


def test_the_pair_count_stays_at_n_over_many_refresh_rounds(monkeypatch):
    """The old controller's failure: its re-kick retired the rows its sensor read, so the sensor emptied and the
    controller went blind. Here 60 rounds of 32 re-kicks over 128 kicked children re-kick every panel slot about 15
    times; every pair is re-twinned, so all 64 stay valid, the reading holds, and the store's kicked children are
    the same slots."""
    m = modeller(monkeypatch)
    st = m.row_store
    stub_density(m)
    slots = drawable_kicks(st).clone()
    hits = torch.zeros(st.high_water, dtype=torch.long)
    real = m._refresh_rows

    def spy(n):
        rows = real(n)
        hits[rows] += 1
        return rows
    m._refresh_rows = spy
    for r in range(60):
        m.step_ind = 10 + r
        trained_on(st, drawable_kicks(st)[:40])
        m._refresh_kicks(32)
        out = m._overfit_readouts(None)
        assert out['store/overfit_pairs'] == 64 and out['store/overfit_nats'] == pytest.approx(0.5), r
    assert torch.equal(drawable_kicks(st), slots)
    assert int(hits[m._ovf_panel['slots']].min()) >= 5
    st.check()


class WindowEnergy(S.Energy):
    """The stub energy with a packing coefficient outside the window for about a quarter of the rows, by their point."""
    def log_reward(self, x, mol_batch=None, log_temperature=None, return_exp=False, internal_oom_recovery=None):
        log_r, scored = super().log_reward(x, mol_batch, log_temperature, True, internal_oom_recovery)
        frac = torch.remainder(x[:, 0].double() * 997.0, 1.0)
        scored.packing_coeff = torch.where(frac < 0.25, torch.tensor(0.95), torch.tensor(0.7)).float()
        return (log_r, scored) if return_exp else log_r


def test_window_losses_do_not_compound_over_rounds(monkeypatch):
    """With a quarter of the kicks outside the windows, a pair is valid when its child and twin are both inside: about
    9 / 16 of the panel at the build. A kicked child left undrawn stays in the draw, so after every panel slot has been
    re-kicked many times the valid share stays near 9 / 16 instead of decaying with each re-kick."""
    m = modeller(monkeypatch, panel_rows=256, grow=256, ef=WindowEnergy(), max_rows=4000)
    st = m.row_store
    stub_density(m)
    built = m._overfit_readouts(None)['store/overfit_pairs']
    assert 0.4 * 256 < built < 0.75 * 256
    valid = []
    for r in range(80):
        m.step_ind = 10 + r
        m._refresh_kicks(64)
        valid.append(m._overfit_readouts(None)['store/overfit_pairs'])
    late = float(np.mean(valid[-20:]))
    assert 0.4 * 256 < late < 0.75 * 256, (built, valid[-20:])
    st.check()


def test_panel_and_population_keep_the_same_drawable_share(monkeypatch):
    """Regression for an earlier draw that took drawable children only (plus undrawn panel children): every
    out-of-window re-kick of a non-panel child was then permanent, and the non-panel drawable share decayed towards 0
    while the panel's held near 3 / 4, so the sensor stopped being a sample of the population. Over 120 rounds of 64
    re-kicks on 256 panel + 256 grown children (each slot re-kicked about 15 times) both shares stay near the kick's
    in-window share of 3 / 4, and panel slots take about half the re-kicks."""
    m = modeller(monkeypatch, panel_rows=256, grow=256, ef=WindowEnergy(), max_rows=4000)
    st = m.row_store
    s = m._ovf_panel['slots']
    hits = torch.zeros(st.high_water, dtype=torch.long)
    real = m._refresh_rows

    def spy(n):
        rows = real(n)
        hits[rows] += 1
        return rows
    m._refresh_rows = spy
    kicked = kicked_children(st)
    panel = torch.isin(kicked, s)
    share = lambda sel: float(torch.isin(kicked[sel], drawable_kicks(st)).float().mean())
    for r in range(120):
        m.step_ind = 10 + r
        m._refresh_kicks(64)
        if r >= 60 and r % 10 == 0:
            p, q = share(panel), share(~panel)
            assert 0.6 < p < 0.9 and 0.6 < q < 0.9 and abs(p - q) < 0.12, (r, p, q)
    assert torch.equal(kicked_children(st), kicked)                 # the same slots, replaced in place
    hp = float(hits[s].sum()) / float(hits.sum())
    assert abs(hp - 0.5) < 0.05, hp
    st.check()


# ---- the controller at an evaluation ------------------------------------------------------------------------------

def test_the_update_attacks_on_a_rising_reading_above_target_and_holds_without_one(monkeypatch):
    m = modeller(monkeypatch)
    stub_density(m, stored_bonus=0.5)
    out = m._overfit_readouts(None)
    assert out['store/overfit_nats'] == pytest.approx(0.5)
    out = m._overfit_controller_updates()
    assert out['store/refresh_n'] == 1.0 and out['store/refresh_act'] == 1.0
    assert out['store/overfit_target_nats'] == 0.1 and m._store_refresh_ctl['prev'] == pytest.approx(0.5)
    assert {'store/refresh_rows', 'store/refresh_kept', 'store/refresh_dropped'} <= set(out)
    assert not any(k.startswith(('tether/', 'replay/')) for k in out)
    m._overfit_readouts(None)
    assert m._overfit_controller_updates()['store/refresh_n'] == pytest.approx(1.3)
    out = m._overfit_controller_updates()                   # no readout this evaluation: hold
    assert out['store/refresh_act'] == 0.0 and out['store/refresh_n'] == pytest.approx(1.3)
    stub_density(m, stored_bonus=0.01)                      # below tau / 2: release
    m._overfit_readouts(None)
    out = m._overfit_controller_updates()
    assert out['store/refresh_act'] == -1.0 and out['store/refresh_n'] == pytest.approx(1.3 / 1.1)


def test_the_tether_and_the_refresh_update_together(monkeypatch):
    m = modeller(monkeypatch)
    m.protocol.stage = stage(twin={'rows': 64}, refresh=dict(REFRESH, n=32.0), tether=dict(floor=-0.1, floor_rel=0.0))
    m._ovf_acc = {'m': [10.0], 'gap': [-3.0], 'ef': [10.0], 'er': [7.0], 'cf': [1.0], 'cr': [-2.0], 'sd': [0.2],
                  'sa': [4.0]}
    stub_density(m)
    m._overfit_readouts(None)
    out = m._overfit_controller_updates()
    assert out['tether/act'] == 1 and out['store/refresh_n'] == pytest.approx(32 * 1.3)


def test_the_state_restarts_on_another_stage_and_n_is_held_below_n_max(monkeypatch):
    m = modeller(monkeypatch)
    m._store_refresh_ctl = {'stage': 'earlier', 'n': 300.0, 'prev': 2.0, 'carry': 7.5}
    assert m._refresh_state(m.protocol.stage.store_refresh) == {'stage': 'tb', 'n': 0.0, 'prev': None, 'carry': 0.0}
    assert m._refresh_tally['dropped'] == 7.5                # the earlier stage's unpaid carry is counted dropped
    m._store_refresh_ctl = {'stage': 'tb', 'n': 900.0, 'prev': 2.0, 'carry': 7.5}
    assert m._refresh_state(m.protocol.stage.store_refresh)['n'] == 400.0


def test_absent_block_touches_nothing(monkeypatch):
    m = modeller(monkeypatch)
    st = m.row_store
    m.protocol.stage = stage(twin={'rows': 64})
    gen, kick = st.rng.bit_generator.state, m._physical['gen'].get_state().clone()
    calls = len(m.energy_function.calls)
    m._owe_refresh(True)
    m._store_refresh()
    assert m._overfit_controller_updates() == {}
    assert st.rng.bit_generator.state == gen and torch.equal(m._physical['gen'].get_state(), kick)
    assert len(m.energy_function.calls) == calls
    assert getattr(m, '_store_refresh_ctl', None) is None and getattr(m, '_refresh_tally', None) is None
    assert getattr(m, '_refresh_pay', None) is None


# ---- checkpoint --------------------------------------------------------------------------------------------------

def test_the_state_and_the_counters_ride_the_checkpoint(monkeypatch):
    """Checkpointer.get_state_dict / set_state_dict through torch.save: the resumed modeller keeps the rate, the last
    reading, the owed count and the cumulative counters."""
    from energy_sampling.checkpointing import Checkpointer, MODELLER_STATE_DEFAULTS
    assert MODELLER_STATE_DEFAULTS['_store_refresh_ctl'] is None and MODELLER_STATE_DEFAULTS['_refresh_tally'] is None
    m = modeller(monkeypatch)
    m._store_refresh_ctl = {'stage': 'tb', 'n': 2.5, 'prev': 0.3, 'carry': 0.0}
    for _ in range(3):
        m._owe_refresh(False)
    m._refresh_kicks(4)
    guard = SimpleNamespace(state_dict=lambda: {}, load_state_dict=lambda s: None)

    def holder(src):
        h = SimpleNamespace(**{k: deepcopy(getattr(src, k, v)) for k, v in MODELLER_STATE_DEFAULTS.items()})
        h.grad_guard = guard
        return h
    mgr = Checkpointer.__new__(Checkpointer)
    mgr.modeller = holder(m)
    buf = io.BytesIO()
    torch.save(Checkpointer.get_state_dict(mgr), buf)
    buf.seek(0)
    state = torch.load(buf, weights_only=False)
    mgr.modeller = SimpleNamespace(**deepcopy(MODELLER_STATE_DEFAULTS), grad_guard=guard)
    mgr.reconcile_batch_size = lambda: None
    Checkpointer.set_state_dict(mgr, state)
    r = mgr.modeller
    assert r._store_refresh_ctl == {'stage': 'tb', 'n': 2.5, 'prev': 0.3, 'carry': 7.5}
    assert r._refresh_tally == m._refresh_tally and r._refresh_tally['picked'] == 4
