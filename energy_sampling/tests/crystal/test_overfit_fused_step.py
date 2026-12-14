"""The row store's per-step hooks inside the real fused step (train.py::Modeller.fused_train_step ->
_replay_gap_sensor, _owe_growth_per_step and _owe_refresh, and the main loop's _store_grow after the step, which ends
with the store refresh's payment), on a Modeller built
without __init__ around a real CrystalStore (store_stub). The branch steps are stubbed (fwd returns a scored rollout,
bwd and replay a scalar loss), and the rollout is admitted through the real Modeller._store_admit, so what is pinned is
the wiring: the tether's sensor runs on rollout steps only, before admission; with replay_tether and
buffers.store.growth_per_step absent the step and the growth after it are the identity on the store, its generator,
the kick generator, the energy calls and the loss against the code before the change (the sensor a no-op and the
growth a frozen copy of the earlier _store_grow); with growth_per_step set the kicks owed depend on the steps run, not
on the cadence, and are paid in variable batches on rollout steps; with stage.store_refresh set its re-kicks are owed
the same way, paid after the growth on the same steps, and neither owed count reads or writes the other. CPU.

    python -m pytest -q tests/crystal/test_overfit_fused_step.py
"""
from types import SimpleNamespace

import pytest
import torch

from energy_sampling import crystal_store
from energy_sampling.buffer import ORIGIN_ROLLOUT
from energy_sampling.protocol import Stage
from energy_sampling.tests.crystal import store_stub as S
from energy_sampling.train import Modeller

pytestmark = pytest.mark.fast

K = 3


def legacy_store_grow(self):
    """train.py::Modeller._store_grow at commit b2d61aa7, before growth_per_step: the reference of the off path."""
    st = self.row_store
    n = min(self._growth_kicks_due(), st.headroom) if st is not None else 0
    if n <= 0:
        return
    T = float(self.args.energy_config.temperature)
    rows = st.draw(crystal_store.ANCHOR, n)
    x, kept = self._kick_anchors(rows)
    self._growth_owed -= n
    tally = self._store_growth
    tally['kicks'] += n
    tally['unchanged'] += int(kept.sum())
    rows, x = rows[~kept], x[~kept]
    if not rows.numel():
        return
    cid = st.cid[rows].long()
    log_r, mol_energy, in_window, terms, scored = self._score_kicks(x, cid, 'growth')
    written = st.add(x, cid, crystal_store.CHILD, crystal_store.ORIGIN_KICK, log_r, mol_energy, int(self.step_ind),
                     parent=rows, undrawn=~in_window, **({'terms': terms} if terms is not None else {}))
    finite = torch.isfinite(log_r) & torch.isfinite(mol_energy) & torch.isfinite(x).all(1)
    tally['scored'] += int(written.numel())
    tally['in_window'] += int((in_window & finite).sum())
    energy = -log_r * T
    _, energy_phys = self._anchor_energy(scored, energy)
    self.condition_log_z.update_best_energy(cid[finite], energy[finite],
                                            energy_phys=None if energy_phys is None else energy_phys[finite])


def fused_modeller(monkeypatch, tether=None, hook=True, every=K, growth_per_step=None, legacy=False, refresh=None):
    """A store-route modeller whose fused step rolls out on 1 step in `every` (fwd 0 / bwd 0.2 / replay 0.8). legacy:
    the sensor, the per-step owing and the growth are the code before the change."""
    m = S.build()
    S.shift_kick(monkeypatch)
    m.best_calls = []
    m.condition_log_z = SimpleNamespace(update_best_energy=lambda cid, e, energy_phys=None:
                                        m.best_calls.append((cid.clone(), e.clone())))
    m._anchor_energy = lambda scored, energy: (energy, None)
    spec = {'name': 'tb', 'train_mode': 'fused', 'bwd_sampling_mode': 'prior', 'fwd_rollout_every': every,
            'fracs': {'fwd': 0.0, 'bwd': 0.2, 'replay': 0.8}}
    if tether is not None:
        spec['replay_tether'] = tether
    if refresh is not None:     # with its sensor; the panel's 64 kicked children are what the re-kicks draw from
        spec['store_refresh'], spec['twin_readout'] = refresh, {'rows': 64}
    m.protocol = SimpleNamespace(stage=Stage(spec, 0), mode_boostable=lambda k: True, mode_dormant=lambda k: False)
    m.args.controller = SimpleNamespace(deactivate_threshold=0.01, refresh_every=10 ** 6)
    m.args.fwd_loss_coeffs = SimpleNamespace(pooled_source='fwd', pooled_vg=0.0)
    m.gfn_model = SimpleNamespace(_live_fwd=None, _live_bwd=None, _live_replay=None, _aux_terms=None,
                                  _pathwise_grads=None)
    m.fwd_frac, m.bwd_frac, m.replay_frac = 0.0, 0.2, 0.8
    m.mode_repeats = lambda mode: 1
    m._rollout_trigger_fires = lambda *_a, **_k: False
    m._cadence_anchor, m._cadence_anchor_stage = 0, 'tb'
    m._stash_z_fill_logw = lambda d: None
    m.z_level_fill = lambda *a, **k: None
    m.w = torch.tensor(1.0, requires_grad=True)
    m.seen = []
    if growth_per_step is not None:
        m._store_cfg = dict(m._store_cfg, growth_per_step=growth_per_step)

    def fwd_train_step(discretizer, return_exp, repeats, report_losses):
        cid = torch.arange(24) % 4
        fwd, batch = S.rollout(cid, x=torch.full((24, S.DIM), 0.2) + 0.01 * torch.arange(24)[:, None],
                               log_r=-1.0 - 0.1 * torch.arange(24).float())
        m.seen.append(('fwd', int(m.step_ind)))
        return 0.0 * m.w, batch, fwd

    def bwd_train_step(discretizer, repeats, report_losses, target_cids=None):
        rows = m.row_store.draw(S.CS.CHILD, 8)[0]
        return 2.0 * m.w, {'rows': rows}

    def replay_train_step(discretizer, repeats, report_losses):
        # the replay rows' residuals as the replay loss reports them, and the draw's tally (the gap sensor's stored side)
        st = m.row_store
        m._tally_store_draw('replay', torch.nonzero(st.kind[:st.high_water] == S.CS.ONPOLICY).flatten()[:16])
        return 3.0 * m.w, {'resid': torch.linspace(-1, 1, 16)}

    def admit(d, b, origin):
        m.seen.append(('admit', int(m.step_ind), getattr(m, '_ovf_acc', None) is not None))
        m._store_admit(d, b, origin)

    m.fwd_train_step, m.bwd_train_step, m.replay_train_step = fwd_train_step, bwd_train_step, replay_train_step
    m.manage_replay_buffer = admit
    if not hook or legacy:
        m._replay_gap_sensor = lambda *a, **k: None
    if legacy:
        m._owe_growth_per_step = lambda *a, **k: None
        m._store_grow = lambda: legacy_store_grow(m)
    # the density stub: log_pf = log R, resid spread over [-1, 1] along the call (fresh rows first, stored rows after)

    def resid(x, cid, log_r, discretizer):
        lpf = log_r.clone().float()
        return lpf, lpf - log_r + torch.linspace(-1, 1, x.shape[0])
    m._store_rows_resid = resid
    # a first rollout's rows in the store, so the replay branch and the sensor's stored side have rows
    fwd, batch = S.rollout(torch.arange(24) % 4)
    m._store_admit(fwd, batch, ORIGIN_ROLLOUT)
    m._growth_owed = 0
    if refresh is not None:
        m._twin_panel()
    return m


def run(m, steps):
    """The main loop's order per step: the fused step, then the growth (train.py::Modeller.train)."""
    losses, calls = [], []
    for step in range(steps):
        m.step_ind = step
        before = len(m.energy_function.calls)
        loss, _ = Modeller.fused_train_step(m, discretizer=None, report_losses=False)
        m._store_grow()
        losses.append(float(loss))
        calls.append([int(c.shape[0]) for c in m.energy_function.calls[before:]])
    return losses, calls


def state(st):
    return (st.rng.bit_generator.state, st.generation, st.epoch,
            {name: torch.nan_to_num(getattr(st, name)[:st.high_water].clone().float(), nan=-7.0)
             for name, _ in st._columns})


def test_absent_keys_leave_the_fused_step_and_the_growth_as_they_were(monkeypatch):
    """replay_tether and growth_per_step absent: store columns, the store's generator, the kick generator, the energy
    calls, the minima updates and the loss equal those of the same steps on the code before the change."""
    a = fused_modeller(monkeypatch)
    b = fused_modeller(monkeypatch, legacy=True)
    la, ca = run(a, 2 * K + 1)
    lb, cb = run(b, 2 * K + 1)
    assert la == lb and ca == cb and ca == [[24] if s % K == 0 else [] for s in range(2 * K + 1)]
    sa, sb = state(a.row_store), state(b.row_store)
    assert sa[:3] == sb[:3] and all(torch.equal(sa[3][k], sb[3][k]) for k in sa[3])
    assert torch.equal(a._physical['gen'].get_state(), b._physical['gen'].get_state())
    assert len(a.best_calls) == len(b.best_calls) and all(
        torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(a.best_calls, b.best_calls))
    assert a._store_growth == b._store_growth and a._growth_owed == b._growth_owed == 0
    assert getattr(a, '_ovf_acc', None) is None
    assert a._overfit_controller_updates() == {}


def test_the_tether_reads_on_rollout_steps_before_admission(monkeypatch):
    m = fused_modeller(monkeypatch, tether={'floor': 0.0})
    run(m, 2 * K + 1)
    assert [s for tag, s, *_ in m.seen if tag == 'fwd'] == [0, K, 2 * K]
    assert [e[2] for e in m.seen if e[0] == 'admit'] == [True, True, True]      # the reading came first
    assert len(m._ovf_acc['gap']) == 3 and len(m._ovf_acc['m']) == 3
    out = m._overfit_controller_updates()
    assert out['replay/gap_readings'] == 3 and 'replay/gap_nats' in out and 'fwd/misfit_med_nats' in out
    assert 'fwd/resid_signed_med_nats' in out and 'replay/resid_signed_med_nats' in out
    assert 'replay/gap_stored_drawn_share' in out and 'replay/gap_stored_age_steps' in out
    assert out['tether/k_eff'] == K and 'tether/act' not in out                 # readings only at floor 0


@pytest.mark.parametrize('every', [1, 2, 3, 6])
def test_growth_per_step_owes_by_the_step_and_pays_on_rollout_steps(monkeypatch, every):
    """r = 2.5 kicks per step over steps 0..6: every period divides 6, so by step 6 every arm has paid
    floor(7 x 2.5) = 17 kicks, each payment the whole owed count on a rollout step (variable size), whatever the
    period. The rollout rows owe nothing."""
    m = fused_modeller(monkeypatch, every=every, growth_per_step=2.5)
    _, calls = run(m, 7)
    rolled = [s for s in range(7) if s % every == 0]
    for s in range(7):
        assert (len(calls[s]) == 1) == (s in rolled), (s, calls[s])        # the kicks (the rollout is a stub)
    paid = [calls[s][0] for s in rolled]
    expect, owed = [], 0.0
    for s in range(7):
        owed += 2.5
        if s in rolled:
            expect.append(int(owed))
            owed -= int(owed)
    assert paid == expect and sum(paid) == 17 and m._store_growth['kicks'] == 17
    assert m._growth_owed == pytest.approx(0.5) and float(getattr(m, '_growth_dropped', 0.0)) == 0.0


def test_growth_per_step_caps_the_owed_count_when_no_rollout_comes(monkeypatch):
    """With no rollout the owed count stops at r x (2 fwd_rollout_every - 1) + 1 and the excess is counted as
    dropped."""
    m = fused_modeller(monkeypatch, growth_per_step=2.5)
    m.protocol.stage = SimpleNamespace(name='tb', fwd_rollout_every=K)
    cap = 2.5 * (2 * K - 1) + 1
    for step in range(10):
        m.step_ind = step
        m._owe_growth_per_step(False)
        m._store_grow()
        assert m._growth_owed <= cap
    assert m._growth_owed == pytest.approx(cap) and m._growth_dropped == pytest.approx(2.5 * 10 - cap)
    assert m._store_growth['kicks'] == 0
    m._owe_growth_per_step(True)
    m._store_grow()
    assert m._store_growth['kicks'] == int(cap) and m._growth_dropped == pytest.approx(2.5 * 11 - cap)


def test_growth_per_step_pays_past_the_headroom_in_chunks(monkeypatch):
    m = fused_modeller(monkeypatch, growth_per_step=50.0, every=4)
    m.protocol.stage = SimpleNamespace(name='tb', fwd_rollout_every=4)
    before = len(m.energy_function.calls)
    for step in range(4):
        m.step_ind = step
        m._owe_growth_per_step(step == 3)
        m._store_grow()
    sizes = [int(c.shape[0]) for c in m.energy_function.calls[before:]]
    assert sizes == [64, 64, 64, 8] and m._store_growth['kicks'] == 200 and m._growth_owed == 0
    assert float(getattr(m, '_growth_dropped', 0.0)) == 0.0


def test_admission_owes_no_kick_under_growth_per_step(monkeypatch):
    m = fused_modeller(monkeypatch, growth_per_step=1.0)
    fwd, batch = S.rollout(torch.arange(12) % 4)
    m._store_admit(fwd, batch, ORIGIN_ROLLOUT)
    assert m._growth_kicks_due() == 0


def test_a_period_change_between_rollouts_drops_no_kick(monkeypatch):
    """fwd_rollout_every 6 under a tether: rollouts at 0, 6, .., 30; the evaluation after step 35 moves the period to 5,
    so the next rollout is step 40, 10 steps after the last (above r x 6 + 1 owed, the cap before the change at r = 1).
    All 41 kicks owed are paid, none dropped."""
    m = fused_modeller(monkeypatch, every=6, tether={'floor': -0.1, 'floor_rel': 0.1}, growth_per_step=1.0)
    m._rp_tether = {'stage': 'tb', 'k_eff': 6.0}
    rolled = []
    for step in range(41):
        m.step_ind = step
        Modeller.fused_train_step(m, discretizer=None, report_losses=False)
        if m._growth_pay:
            rolled.append((step, m._growth_kicks_due()))
        m._store_grow()
        if step == 35:
            m._rp_tether['k_eff'] = 5.0
    assert [s for s, _ in rolled] == [0, 6, 12, 18, 24, 30, 40]
    assert dict(rolled)[40] == 10 > 1.0 * 6 + 1
    assert float(getattr(m, '_growth_dropped', 0.0)) == 0.0 and m._store_growth['kicks'] == 41


# ---- stage.store_refresh ------------------------------------------------------------------------------------------

def refresh_block(n):
    return {'n': n, 'target': 0.1, 'n_max': 400.0}


@pytest.mark.parametrize('every', [1, 2, 3, 6])
def test_refresh_owes_by_the_step_and_pays_on_rollout_steps(monkeypatch, every):
    """n = 2.5 re-kicks per step over steps 0..6 with growth_per_step 0 (no growth kick): every period divides 6, so by
    step 6 every arm has paid floor(7 x 2.5) = 17 re-kicks, each payment the whole owed count on a rollout step,
    whatever the period."""
    m = fused_modeller(monkeypatch, every=every, growth_per_step=0.0, refresh=refresh_block(2.5))
    _, calls = run(m, 7)
    rolled = [s for s in range(7) if s % every == 0]
    expect, owed = [], 0.0
    for s in range(7):
        owed += 2.5
        if s in rolled:
            expect.append(int(owed))
            owed -= int(owed)
    # each payment is one energy call of its children plus the new twins of the panel slots among them
    picked = [c[0] for s, c in enumerate(calls) if c]
    assert [len(c) == 1 for c in calls] == [s in rolled for s in range(7)]
    t = m._refresh_tally
    assert t['picked'] == 17 and t['replaced'] == 17 and sum(picked) == t['rows'] == 17 + t['twins']
    assert m._store_refresh_ctl['carry'] == pytest.approx(0.5) and t['dropped'] == 0.0
    assert m._store_growth['kicks'] == 0 and m._growth_owed == 0
    m.row_store.check()


def test_growth_and_refresh_owe_and_pay_independently(monkeypatch):
    """growth_per_step 1.5 and refresh n 2.5 at period 3, steps 0..6: growth pays 1, 5 and 4 (10 kicks, 0.5 carried);
    the refresh pays 2, 8 and 7 (17, 0.5 carried), each after the growth on the same step. Growth appends rows, the
    refresh replaces them."""
    m = fused_modeller(monkeypatch, growth_per_step=1.5, refresh=refresh_block(2.5))
    st = m.row_store
    kicked = lambda: int((st.origin[:st.high_water] == crystal_store.ORIGIN_KICK).sum())
    k0 = kicked()
    _, calls = run(m, 7)
    growth = [c[0] for c in calls if c]
    assert [len(c) for c in calls] == [2, 0, 0, 2, 0, 0, 2]
    assert growth == [1, 5, 4] and m._store_growth['kicks'] == 10 and m._growth_owed == pytest.approx(0.5)
    assert m._refresh_tally['picked'] == 17 and m._store_refresh_ctl['carry'] == pytest.approx(0.5)
    assert kicked() == k0 + 10                                 # the 3 rollouts' on-policy rows aside
    st.check()


def test_refresh_caps_the_owed_count_when_no_rollout_comes(monkeypatch):
    m = fused_modeller(monkeypatch, refresh=refresh_block(2.5))
    cap = 2.5 * (2 * K - 1) + 1
    for step in range(10):
        m.step_ind = step
        m._owe_refresh(False)
        m._store_grow()
        assert m._store_refresh_ctl['carry'] <= cap
    assert m._store_refresh_ctl['carry'] == pytest.approx(cap)
    assert m._refresh_tally['dropped'] == pytest.approx(2.5 * 10 - cap) and m._refresh_tally['picked'] == 0
    m._owe_refresh(True)
    m._store_grow()
    t = m._refresh_tally
    assert t['picked'] == int(cap) and m._growth_owed == 0
    assert t['owed'] == pytest.approx(2.5 * 11)                # owed = picked + dropped + carry
    assert t['owed'] == pytest.approx(t['picked'] + t['dropped'] + m._store_refresh_ctl['carry'])


def test_a_period_change_between_rollouts_drops_no_rekick(monkeypatch):
    """test_a_period_change_between_rollouts_drops_no_kick with the refresh at n 1: all 41 re-kicks owed over steps
    0..40 are paid, none dropped, and the growth beside it pays its own 41."""
    m = fused_modeller(monkeypatch, every=6, tether={'floor': -0.1, 'floor_rel': 0.1}, growth_per_step=1.0,
                       refresh=refresh_block(1.0))
    m._rp_tether = {'stage': 'tb', 'k_eff': 6.0}
    paid = []
    for step in range(41):
        m.step_ind = step
        Modeller.fused_train_step(m, discretizer=None, report_losses=False)
        if m._refresh_pay:
            paid.append((step, int(m._store_refresh_ctl['carry'])))
        m._store_grow()
        if step == 35:
            m._rp_tether['k_eff'] = 5.0
    assert [s for s, _ in paid] == [0, 6, 12, 18, 24, 30, 40] and dict(paid)[40] == 10
    assert m._refresh_tally['dropped'] == 0.0 and m._refresh_tally['picked'] == 41
    assert m._refresh_tally['owed'] == pytest.approx(41.0) and m._store_refresh_ctl['carry'] == pytest.approx(0.0)
    assert m._store_growth['kicks'] == 41 and float(getattr(m, '_growth_dropped', 0.0)) == 0.0
    m.row_store.check()


def test_a_rate_change_at_an_evaluation_moves_the_owed_rate(monkeypatch):
    """n moved from 1 to 4 after step 2 (an evaluation; period 3): the payment at step 3 is 2 x 1 + 4 = 6."""
    m = fused_modeller(monkeypatch, growth_per_step=0.0, refresh=refresh_block(1.0))
    paid = []
    for step in range(4):
        m.step_ind = step
        Modeller.fused_train_step(m, discretizer=None, report_losses=False)
        before = m._refresh_tally['picked'] if getattr(m, '_refresh_tally', None) else 0
        m._store_grow()
        paid.append((getattr(m, '_refresh_tally', None) or {'picked': 0})['picked'] - before)
        if step == 2:
            m._store_refresh_ctl['n'] = 4.0
    assert paid == [1, 0, 0, 6] and m._store_refresh_ctl['carry'] == pytest.approx(0.0)
