"""buffers.store.growth_kick_law 'curv', the three-point growth kick: physical_kick.curv_second (the curvature rule),
physical_kick.place (a given metric step taken back through the chart, no redraw) and train.py
Modeller._grow_kick_rays on a Modeller built without __init__ around a real CrystalStore (store_stub). What each test
would catch:

  * a second point off thermal distance on a quadratic, with the anchor's force given or read as absent;
  * the force taken for the whole batch instead of per pair (a NaN slope must read as no force on that pair only);
  * the mirror or the cap not firing, or firing where they should not;
  * place() not reproducing kick()'s rows from kick()'s own step, or inventing a point for a step with none;
  * a ray whose mirror or second is not on its trial's line, or that leaves its anchor, or that costs other than one
    call a point;
  * an anchor off its minimum read as a minimum: the slope from the trial and its mirror must come out of kappa;
  * owed kicks short of a ray paid as lone rows instead of carried;
  * a second drawn from the whole thermal shell where the energy window leaves only part of it: the draw must be the
    shell conditioned to stay under the window (curv_room, thermal_eps), read in the energy the window reads.

    python -m pytest -q tests/crystal/test_curv_kick.py
"""
import math

import pytest
import torch

from energy_sampling import crystal_store as CS
from energy_sampling import physical_kick as PK
from energy_sampling.buffer import ORIGIN_ROLLOUT
from energy_sampling.tests.crystal import store_stub as S

pytestmark = pytest.mark.fast

F64 = torch.float64


# ---- the rule ------------------------------------------------------------------------------------------------------

def _thermal(n, d, seed):
    g = torch.Generator().manual_seed(seed)
    return 0.5 * (torch.randn(n, d, generator=g, dtype=F64) ** 2).sum(1)


def test_without_a_force_the_second_lands_at_thermal_distance_from_a_minimum():
    """E along u is kappa r^2 / 2 from a minimum: the second point's excess is eps T exactly, and over rows
    kappa r2^2 / T is chi2_d (mean d, variance 2d)."""
    n, d, T = 40000, 9, 2.5
    g = torch.Generator().manual_seed(0)
    kappa = 10 ** (2 * torch.rand(n, generator=g, dtype=F64))             # 1 .. 100 energy / A^2
    r1 = 10 ** (-2 + 1.5 * torch.rand(n, generator=g, dtype=F64))
    eps = _thermal(n, d, 1)
    e0 = torch.full((n,), -50.0, dtype=F64)
    r2, k_est, mirrored, capped = PK.curv_second(e0, e0 + 0.5 * kappa * r1 ** 2, r1, eps, T, 1e9)
    assert not bool(mirrored.any()) and not bool(capped.any())
    assert torch.allclose(k_est, kappa, rtol=1e-10)
    assert torch.allclose(0.5 * kappa * r2 ** 2, eps * T, rtol=1e-10)    # the second's energy above the minimum
    chi = kappa * r2 ** 2 / T
    assert abs(float(chi.mean()) - d) < 0.05 * d and abs(float(chi.var()) - 2 * d) < 0.1 * 2 * d


def test_with_a_force_the_slope_is_taken_out_and_the_second_lands_at_thermal_distance():
    """E along u is b r + kappa r^2 / 2 (an anchor on a slope): with b given, kappa is exact and the second's energy above
    the tangent line is eps T; read as a minimum (b = 0) the same pair's kappa is off by 2 b / r1."""
    n, d, T = 5000, 6, 1.0
    g = torch.Generator().manual_seed(2)
    kappa = 1 + 50 * torch.rand(n, generator=g, dtype=F64)
    b = 20 * torch.randn(n, generator=g, dtype=F64)
    r1 = 0.05 + 0.2 * torch.rand(n, generator=g, dtype=F64)
    eps = _thermal(n, d, 3)
    e1 = b * r1 + 0.5 * kappa * r1 ** 2
    r2, k_est, mirrored, _ = PK.curv_second(torch.zeros(n, dtype=F64), e1, r1, eps, T, 1e9, slope=b)
    assert not bool(mirrored.any()) and torch.allclose(k_est, kappa, rtol=1e-9)
    e2 = b * r2 + 0.5 * kappa * r2 ** 2
    assert torch.allclose(e2 - b * r2, eps * T, rtol=1e-9)
    _, k_bowl, _, _ = PK.curv_second(torch.zeros(n, dtype=F64), e1, r1, eps, T, 1e9)
    assert torch.allclose(k_bowl, kappa + 2 * b / r1, rtol=1e-9)


def test_the_force_is_read_per_pair():
    """A NaN slope is no force on that pair alone: the pairs with one take the slope out, the others are bowls."""
    e0, r1, eps, b = torch.zeros(4, dtype=F64), torch.full((4,), 0.1, dtype=F64), torch.ones(4, dtype=F64), 3.0
    e1 = b * r1 + 0.5 * 10.0 * r1 ** 2
    slope = torch.tensor([b, float('nan'), b, float('nan')], dtype=F64)
    _, k, _, _ = PK.curv_second(e0, e1, r1, eps, 1.0, 1e9, slope=slope)
    assert torch.allclose(k[[0, 2]], torch.full((2,), 10.0, dtype=F64))
    assert torch.allclose(k[[1, 3]], torch.full((2,), 10.0 + 2 * b / 0.1, dtype=F64))


def test_a_curvature_not_above_zero_mirrors_the_trial():
    """kappa <= 0 (E falls along u, or is flat), or a non-finite trial energy: the second is the trial's mirror -r1."""
    r1 = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=F64)
    e1 = torch.tensor([-1.0, 0.0, float('nan'), 2.0], dtype=F64)
    r2, _, mirrored, capped = PK.curv_second(torch.zeros(4, dtype=F64), e1, r1, torch.ones(4, dtype=F64), 1.0, 1e9)
    assert mirrored.tolist() == [True, True, True, False] and not bool(capped.any())
    assert torch.equal(r2[:3], -r1[:3]) and float(r2[3]) > 0


def test_the_second_is_capped_at_the_given_radius():
    """A near-flat ray would send the second far out: it stops at r_max (CURV_CAP x the trial law's top radius)."""
    r_max = PK.CURV_CAP * 10 ** -0.375
    r1 = torch.tensor([0.1, 0.1], dtype=F64)
    e1 = 0.5 * torch.tensor([1e-6, 100.0], dtype=F64) * r1 ** 2
    r2, _, mirrored, capped = PK.curv_second(torch.zeros(2, dtype=F64), e1, r1, torch.ones(2, dtype=F64), 1.0, r_max)
    assert capped.tolist() == [True, False] and not bool(mirrored.any())
    assert float(r2[0]) == pytest.approx(r_max) and float(r2[1]) == pytest.approx(math.sqrt(2 / 100.0))


def test_the_room_is_where_the_window_energy_meets_the_window_top():
    """On W(r) = b r + kappa r^2 / 2 the second at eps_max (r = sqrt(2 eps_max T / kappa)) meets the top exactly, for
    either sign of the slope; no room (room <= 0) is 0; no window (+inf) is +inf."""
    n, T = 2000, 1.7
    g = torch.Generator().manual_seed(4)
    kappa = 0.5 + 30 * torch.rand(n, generator=g, dtype=F64)
    b = 15 * torch.randn(n, generator=g, dtype=F64)
    room = 0.01 + 20 * torch.rand(n, generator=g, dtype=F64)
    eps_max = PK.curv_room(kappa, b, room, T)
    r = torch.sqrt(2 * eps_max * T / kappa)
    assert torch.allclose(b * r + 0.5 * kappa * r ** 2, room, rtol=1e-9, atol=1e-9)
    edge = PK.curv_room(torch.ones(3, dtype=F64), torch.tensor([1.0, -1.0, 0.0], dtype=F64),
                        torch.tensor([0.0, -2.0, math.inf], dtype=F64), T)
    assert edge.tolist() == [0.0, 0.0, math.inf]


def test_the_thermal_draw_is_the_shell_conditioned_on_the_room():
    """thermal_eps: eps <= eps_max always, and its CDF is P(a, x) / P(a, eps_max) (a = d / 2); with no room limit it is
    chi2_d / 2 (mean d / 2), mass 1."""
    from scipy.special import gammainc
    n, d = 40000, 12
    g = torch.Generator().manual_seed(5)
    eps_max = torch.full((n,), 3.0, dtype=F64)
    eps, mass = PK.thermal_eps(torch.full((n,), float(d)), eps_max, generator=g)
    assert float(eps.max()) <= 3.0 and float(mass[0]) == pytest.approx(gammainc(d / 2, 3.0))
    for q in (1.0, 2.0, 2.5):
        want = gammainc(d / 2, q) / gammainc(d / 2, 3.0)
        assert abs(float((eps <= q).double().mean()) - want) < 0.01
    free, mass_free = PK.thermal_eps(torch.full((n,), float(d)), torch.full((n,), math.inf, dtype=F64), generator=g)
    assert bool((mass_free == 1).all()) and abs(float(free.mean()) - d / 2) < 0.05


# ---- the chart: place() takes a step back with no redraw -------------------------------------------------------------

GROUPS = (2, 14, 19, 61)


@pytest.fixture(scope='module')
def kits():
    from energies.fd_coordinates import FDSlotLayout
    return PK.group_kits(FDSlotLayout(GROUPS))


@pytest.fixture(scope='module')
def anchors(kits):
    from energies.fd_coordinates import FDSlotLayout
    layout = FDSlotLayout(GROUPS)
    states, sg = [], []
    for i, g in enumerate(GROUPS):
        k = kits[g]
        gen = torch.Generator().manual_seed(10 + i)
        u = 0.05 + 0.9 * torch.rand(64, k.d, generator=gen, dtype=F64)
        u[:, :min(3, k.nc)] = 0.15 + 0.45 * torch.rand(64, min(3, k.nc), generator=gen, dtype=F64)
        states.append(layout.pack(g, (2 * u - 1).float()))
        sg.append(torch.full((64,), g))
    n = 64 * len(GROUPS)
    return torch.cat(states), torch.cat(sg), torch.full((n,), 4.0), torch.full((n,), 2.2)


def test_place_of_the_kick_s_own_step_is_the_kick(kits, anchors):
    centres, sg, radius, rg = anchors
    step = torch.zeros(len(centres), 12, dtype=F64)
    x, counts = PK.kick(kits, centres, sg, radius, rg, -2.0, -0.375, 5, generator=torch.Generator().manual_seed(1),
                        step_out=step)
    moved = ~(x == centres).all(1)
    assert int(moved.sum()) == len(x) - counts['kept'] and bool((step[~moved] == 0).all())
    back, ok, _ = PK.place(kits, centres, sg, radius, rg, step)
    assert bool(ok[moved].all()) and torch.equal(back[moved], x[moved])


def test_place_moves_along_the_ray_and_refuses_a_step_with_no_chart_point(kits, anchors):
    """Half the step lands between anchor and trial on the chart to first order; a step that shortens the a axis by
    1e3 Angstrom (a negative length) has no chart point and keeps its anchor's point with ok False."""
    centres, sg, radius, rg = anchors
    step = torch.zeros(len(centres), 12, dtype=F64)
    x, _ = PK.kick(kits, centres, sg, radius, rg, -3.0, -3.0, 5, generator=torch.Generator().manual_seed(2),
                   step_out=step)
    half, ok, _ = PK.place(kits, centres, sg, radius, rg, 0.5 * step)
    use = ok & ~(x == centres).all(1)
    assert int(use.sum()) > 0.9 * len(x)
    mid = 0.5 * (centres + x)
    gap = (half[use] - mid[use]).abs().amax(1)
    span = (x[use] - centres[use]).abs().amax(1)
    assert float((gap / span).median()) < 1e-2
    crush = torch.zeros_like(step)
    crush[:, 0] = -1e3
    far, ok_far, _ = PK.place(kits, centres, sg, radius, rg, crush)
    assert not bool(ok_far.any()) and torch.equal(far, centres)


# ---- the trainer: _grow_kick_rays ------------------------------------------------------------------------------------

def _ray_stubs(monkeypatch, lo_hi=None):
    """kick -> centre + r u on the first DIM slots (u uniform there, r log-uniform over [lo, hi]), its step written to
    step_out; place -> centre + step. The chart is the metric, so a ray is collinear exactly when its steps are."""
    calls = {'kick': 0, 'place': []}

    def kick(kits, centres, sg, radius, rg, lo, hi, tries, generator=None, step_out=None):
        n = len(centres)
        u = torch.randn(n, S.DIM, generator=generator, dtype=F64)
        u = u / u.norm(dim=1, keepdim=True)
        r = 10 ** (lo + (hi - lo) * torch.rand(n, generator=generator, dtype=F64))
        st = torch.zeros(n, 12, dtype=F64)
        st[:, :S.DIM] = r[:, None] * u
        if step_out is not None:
            step_out.copy_(st)
        calls['kick'] += n
        return (centres.double() + st[:, :S.DIM]).float(), dict(rows=n, full_route=0, redrawn=0, kept=0)

    def place(kits, centres, sg, radius, rg, steps):
        calls['place'].append(steps.clone())
        return ((centres.double() + steps[:, :S.DIM]).float(), torch.ones(len(centres), dtype=torch.bool),
                dict(rows=len(centres), full_route=0))
    monkeypatch.setattr(PK, 'kick', kick)
    monkeypatch.setattr(PK, 'place', place)
    return calls


class Tracker:
    def update_best_energy(self, cid, energy, energy_phys=None):
        pass


def _curv_trainer(monkeypatch):
    """The stub energy is |x|^2 + cid, a bowl of curvature 2 along every unit ray with its minimum at the origin; the
    stub's anchors sit off the origin, so each is on a slope b = 2 x0 . u along its ray."""
    m = S.build()
    m.condition_log_z = Tracker()
    m._store_cfg = dict(m._store_cfg, growth_kick_law='curv')
    m._kick_dof = lambda rows: torch.full((len(rows),), float(S.DIM), dtype=F64)
    m._physical['hi'] = 0.5                     # cap 3 x 10^0.5 A, past the bowl's thermal radius sqrt(2 eps T / 2)
    return m, _ray_stubs(monkeypatch)


def _kids(st):
    return torch.nonzero(st.origin[:st.high_water] == CS.ORIGIN_KICK).flatten()


def test_rays_are_three_children_of_one_anchor_on_one_line_at_one_call_each(monkeypatch):
    m, calls = _curv_trainer(monkeypatch)
    st = m.row_store
    m._growth_owed = 8
    m._grow_kicks(8)
    assert m._growth_owed == 2                                      # the rest carried, not paid as lone rows
    kids = _kids(st)
    assert kids.numel() == 6 and calls['kick'] == 2
    assert sum(len(x) for x in m.energy_function.calls) == 6        # one energy call per stored point
    trial, mirror, second = kids[:2], kids[2:4], kids[4:]           # written in that order
    assert torch.equal(st.parent[trial], st.parent[mirror]) and torch.equal(st.parent[trial], st.parent[second])
    p = st.parent[trial].long()
    s1, sm, s2 = ((st.x[k] - st.x[p]).double() for k in (trial, mirror, second))
    assert torch.allclose(sm, -s1, atol=1e-6)                       # the mirror through the anchor
    cos = (s1 * s2).sum(1) / (s1.norm(dim=1) * s2.norm(dim=1))
    assert torch.allclose(cos, torch.ones(2, dtype=F64), atol=1e-5)  # the second on the trial's side of the line
    assert m._curv_tally['rays'] == 2 and m._curv_tally['seconds'] == 2
    st.check()


def test_an_anchor_on_a_slope_gets_its_slope_taken_out_and_lands_thermal(monkeypatch):
    """Anchors off the bowl's minimum: the central difference of trial and mirror gives kappa = 2 exactly, so each
    second's energy above its anchor's tangent line along u is eps T and kappa r2^2 / T over many rays is chi2_DIM
    (mean DIM). Read as a minimum (b = 0) the same rays would put kappa off by 2 b / r1."""
    m, _ = _curv_trainer(monkeypatch)
    st = m.row_store
    m._growth_owed = 90
    m._grow_kicks(90)
    kids = _kids(st)
    assert kids.numel() == 90 and not m._curv_tally['no_bowl'] and not m._curv_tally['capped']
    trial, second = kids[:30], kids[60:]
    p = st.parent[second].long()
    x0 = st.x[p].double()
    s1, s2 = (st.x[trial] - st.x[p]).double(), (st.x[second] - st.x[p]).double()
    u = s1 / s1.norm(dim=1, keepdim=True)
    b = 2 * (x0 * u).sum(1)                                         # the bowl's slope at the anchor along u
    assert float(b.abs().median()) > 0.1                            # the anchors are on a slope
    r2 = s2.norm(dim=1)
    excess = st.energy[second].double() - st.energy[p].double() - b * r2
    chi = 2 * excess / S.T
    assert torch.allclose(chi, 2 * r2 ** 2 / S.T, rtol=1e-3, atol=1e-5)   # quadratic above the tangent line
    assert 0.5 * S.DIM < float(chi.mean()) < 1.5 * S.DIM            # 30 draws of chi2_3: mean 3, se ~0.45


def test_a_ray_that_bends_down_gets_no_second(monkeypatch):
    """E falls both ways along every ray (anchor energy above the bowl): kappa < 0, so the ray keeps its trial and
    mirror and adds no second."""
    m, calls = _curv_trainer(monkeypatch)
    st = m.row_store
    a = torch.nonzero(st.kind[:st.high_water] == CS.ANCHOR).flatten()
    st.energy[a] += 1e3
    m._growth_owed = 6
    m._grow_kicks(6)
    assert _kids(st).numel() == 4 and m._curv_tally['no_bowl'] == 2 and m._curv_tally['seconds'] == 0
    assert len(calls['place']) == 1                                 # the mirrors only


def test_a_non_finite_trial_has_no_second(monkeypatch):
    m, calls = _curv_trainer(monkeypatch)
    real = m.energy_function.log_reward

    def nan_first(*a, **kw):
        log_r, scored = real(*a, **kw)
        log_r = log_r.clone()
        log_r[0] = float('nan')
        return log_r, scored
    m.energy_function.log_reward = nan_first
    m._growth_owed = 6
    m._grow_kicks(6)
    assert m._curv_tally['nonfinite'] == 1 and m._curv_tally['seconds'] == 1
    assert [len(s) for s in calls['place']] == [2, 1]               # two mirrors, one second


def test_growth_paid_from_a_rollout_is_paid_in_rays(monkeypatch):
    """The rollout-owed path (_store_grow) pays the owed kicks in rays; the store check holds after it."""
    m, _ = _curv_trainer(monkeypatch)
    fwd, batch = S.rollout(torch.arange(5) % 4)
    m._store_admit(fwd, batch, ORIGIN_ROLLOUT)
    assert m._growth_kicks_due() == 5
    m._store_grow()
    assert m._growth_kicks_due() == 2 and _kids(m.row_store).numel() == 3
    m._store_energy_readouts = lambda: {}       # reads the tracker's minima, which the stub tracker does not keep
    out = m._store_metrics()
    assert out['store/curv_rays'] == 1 and out['store/curv_no_bowl_frac'] >= 0
    m.row_store.check()


def test_the_trial_length_follows_curv_log_range_and_the_cap_its_top(monkeypatch):
    """buffers.store.curv_log_range (owner 2026-12-14: 0.1 to 0.4 A) sets the trial's log-uniform length in place of the
    live kernel's range, and the second's cap is CURV_CAP x its top."""
    m, _ = _curv_trainer(monkeypatch)
    st = m.row_store
    m._store_cfg = dict(m._store_cfg, curv_log_range=[-1.0, math.log10(0.4)])
    m._physical['lo'], m._physical['hi'] = -3.0, -2.5           # the live range, far below: must not be used
    m._growth_owed = 180                                         # 60 rays: every add under the stub's headroom
    m._grow_kicks(180)
    kids = _kids(st)
    trial = kids[:60]
    r1 = (st.x[trial] - st.x[st.parent[trial].long()]).double().norm(dim=1)
    assert float(r1.min()) >= 0.1 * (1 - 1e-4) and float(r1.max()) <= 0.4 * (1 + 1e-4)
    assert float(r1.max()) > 0.3 and float(r1.min()) < 0.15         # the whole range is drawn


def test_seconds_stay_under_a_tight_window_and_anchors_with_no_room_get_none(monkeypatch):
    """A window 2 energy units (1 kT) over each condition's lowest anchor, in the window's own energy (mol_energy plus a
    pressure term of 0.5 the stub adds): on the stub's exact quadratic every second's window energy is under the top,
    anchors above the top get no second (no_room), and the shell left to the others is under 1."""
    m, _ = _curv_trainer(monkeypatch)
    st = m.row_store
    m.energy_function.extra = 0.5
    m._noised_prior_settings = dict(m._noised_prior_settings, window_kT=1.0)
    a = torch.nonzero(st.kind[:st.high_water] == CS.ANCHOR).flatten()
    for c in range(st.n_cond):
        mine = a[st.cid[a] == c]
        st.window_floor[c] = float(st.energy[mine].double().min()) + 0.5
    top = st.window_floor + 1.0 * S.T
    m._growth_owed = 90
    m._grow_kicks(90)
    ct = m._curv_tally
    kids = _kids(st)
    n_sec = ct['seconds']
    second = kids[-n_sec:]
    w2 = st.energy[second].double() + 0.5
    assert n_sec > 0 and bool((w2 <= top[st.cid[second].long()] + 1e-4).all())
    assert ct['no_room'] > 0 and ct['seconds'] + ct['no_room'] == ct['read']
    assert ct['shell_mass'] / ct['roomed'] < 1.0
