"""The row store's overfit controllers on the trainer side (train.py Modeller._rollout_period, _replay_gap_sensor,
_refresh_rows, _store_refresh, _overfit_panel, _overfit_readouts, _overfit_controller_updates) and the in-place rewrite
they use (crystal_store.CrystalStore.replace_children), on a Modeller built without __init__ around a real CrystalStore
(store_stub). The flow's density is replaced by a stub where a test needs one. CPU.

    python -m pytest -q tests/crystal/test_store_refresh.py
"""
from types import SimpleNamespace

import pytest
import torch

from energy_sampling import crystal_store as CS
from energy_sampling import overfit_control as OC
from energy_sampling.buffer import ORIGIN_ROLLOUT
from energy_sampling.protocol import Stage
from energy_sampling.tests.crystal import store_stub as S
from energy_sampling.train import Modeller

pytestmark = pytest.mark.fast


class Tracker:
    def __init__(self):
        self.calls = []

    def update_best_energy(self, cid, energy, energy_phys=None):
        self.calls.append((cid.clone(), energy.clone()))


def stage(tether=None, refresh=None, every=20):
    return SimpleNamespace(name='tb', fwd_rollout_every=every, replay_tether=tether, store_refresh=refresh,
                           bwd_sampling_mode='prior')


def kicked(monkeypatch, n=12, **kw):
    """A stub modeller whose store holds the seed rows, n on-policy rows (conditions 0..3) and n growth kicks."""
    m = S.build(**kw)
    m.condition_log_z = Tracker()
    m.mode_repeats = lambda mode: 1
    S.shift_kick(monkeypatch)
    fwd, batch = S.rollout(torch.arange(n) % 4)
    m._store_admit(fwd, batch, ORIGIN_ROLLOUT)
    m._store_grow()
    return m


def kicks(st):
    return torch.nonzero(st.origin[:st.high_water] == CS.ORIGIN_KICK).flatten()


def snapshot(st):
    return (st.rng.bit_generator.state, st.generation, st.epoch,
            {name: getattr(st, name)[:st.high_water].clone() for name, _ in st._columns})


# ---- CrystalStore.replace_children --------------------------------------------------------------------------------

def test_replace_children_rewrites_the_row_and_keeps_its_slot_condition_and_parent(monkeypatch):
    m = kicked(monkeypatch)
    st = m.row_store
    r = kicks(st)[:3]
    st.touch(r, st.epoch, torch.tensor([-1.0, -2.0, -3.0]), torch.tensor([0.5, 0.5, 0.5]), 6)
    keep = {k: getattr(st, k)[r].clone() for k in ('cid', 'parent', 'origin', 'kind')}
    epoch, gen = st.epoch, st.generation
    x = st.x[r] + 0.05
    assert st.replace_children(r, x, torch.tensor([-4.0, -5.0, -6.0]), torch.tensor([7.0, 8.0, 9.0]), 11,
                               torch.zeros(3, dtype=torch.bool)) == 3
    assert torch.equal(st.x[r], x) and st.log_r[r].tolist() == [-4.0, -5.0, -6.0]
    assert st.energy[r].tolist() == [7.0, 8.0, 9.0]
    assert bool((st.draws[r] == 0).all()) and bool(torch.isnan(st.log_q[r]).all())
    assert bool(torch.isnan(st.resid[r]).all()) and bool((st.q_step[r] == -1).all())
    assert bool((st.birth_step[r] == 11).all()) and bool(torch.isnan(st.log_q_birth[r]).all())
    assert all(torch.equal(getattr(st, k)[r], v) for k, v in keep.items())
    assert st.epoch == epoch + 1 and st.generation == gen + 1 and st.seed_intact
    st.check()


def test_replace_children_moves_a_row_in_and_out_of_its_pool(monkeypatch):
    m = kicked(monkeypatch)
    st = m.row_store
    r = kicks(st)[:2]
    drawable, undrawn = st.n_drawable(CS.CHILD), st.stats()['store/undrawn']
    st.replace_children(r, st.x[r] + 0.01, st.log_r[r], st.energy[r], 7, torch.tensor([True, False]))
    assert st.n_drawable(CS.CHILD) == drawable - 1 and st.stats()['store/undrawn'] == undrawn + 1
    assert int(st.flags[r[0]]) & CS.UNDRAWN and not int(st.flags[r[1]]) & CS.UNDRAWN
    st.check()
    st.replace_children(r[:1], st.x[r[:1]] + 0.01, st.log_r[r[:1]], st.energy[r[:1]], 8, torch.tensor([False]))
    assert st.n_drawable(CS.CHILD) == drawable and st.stats()['store/undrawn'] == undrawn
    st.check()


def test_replace_children_refuses_every_row_but_a_kicked_child(monkeypatch):
    m = kicked(monkeypatch)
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
    m = kicked(monkeypatch)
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


# ---- the refresh: which rows, the re-kick, the carry --------------------------------------------------------------

def test_refresh_rows_are_the_most_drawn_kicked_children_never_a_seed_row(monkeypatch):
    m = kicked(monkeypatch)
    st = m.row_store
    k = kicks(st)
    seed_child = torch.nonzero((st.kind[:st.high_water] == CS.CHILD)
                               & (st.origin[:st.high_water] == CS.ORIGIN_SEED)).flatten()
    st.draws[seed_child] = 100
    st.draws[k[5]], st.draws[k[2]] = 9, 8
    assert set(m._refresh_rows(2).tolist()) == {int(k[5]), int(k[2])}
    assert m._refresh_rows(500).numel() == k.numel()


def test_store_refresh_rekicks_in_place_after_a_rollout_step_only(monkeypatch):
    m = kicked(monkeypatch)
    st = m.row_store
    m.protocol.stage = stage(refresh=dict(sensor_rows=0, n=2.0, target=0.0, target_rel=0.0, n_max=0))
    k = kicks(st)
    st.draws[k[5]], st.draws[k[2]] = 9, 8
    parents = st.parent[k].clone()
    old = st.x[k].clone()
    calls = len(m.energy_function.calls)
    m._refresh_due = False
    m._store_refresh()                                       # no rollout this step: nothing
    assert len(m.energy_function.calls) == calls
    m.step_ind, m._refresh_due = 9, True
    m._store_refresh()
    assert len(m.energy_function.calls) == calls + 1 and m.energy_function.calls[-1].shape[0] == 2
    hit = torch.tensor([int(k[5]), int(k[2])])
    assert bool((st.draws[hit] == 0).all()) and bool((st.birth_step[hit] == 9).all())
    assert not torch.equal(st.x[hit], old[[5, 2]]) and torch.equal(st.parent[k], parents)
    assert m._refresh_tally['rows'] == 2 and m._refresh_tally['rewritten'] == 2 and not m._refresh_due
    st.check()


def test_a_fractional_count_is_carried_across_rollout_steps(monkeypatch):
    m = kicked(monkeypatch)
    m.protocol.stage = stage(refresh=dict(sensor_rows=0, n=0.5, target=0.0, target_rel=0.0, n_max=0))
    calls = len(m.energy_function.calls)
    m._refresh_due = True
    m._store_refresh()
    assert len(m.energy_function.calls) == calls             # carry 0.5
    m._refresh_due = True
    m._store_refresh()
    assert len(m.energy_function.calls) == calls + 1 and m.energy_function.calls[-1].shape[0] == 1


def test_a_rekick_that_kept_its_anchor_costs_nothing_and_leaves_the_row(monkeypatch):
    m = kicked(monkeypatch)
    st = m.row_store
    S.shift_kick(monkeypatch, keep=lambda c: torch.ones(len(c), dtype=torch.bool))
    m.protocol.stage = stage(refresh=dict(sensor_rows=0, n=3.0, target=0.0, target_rel=0.0, n_max=0))
    before = st.x[:st.high_water].clone()
    calls = len(m.energy_function.calls)
    m._refresh_due = True
    m._store_refresh()
    assert len(m.energy_function.calls) == calls and torch.equal(st.x[:st.high_water], before)
    assert m._refresh_tally['kept'] == 3 and m._refresh_tally['rows'] == 0


# ---- the held-out-twin panel and reading ---------------------------------------------------------------------------

def stub_density(m, stored_bonus=0.5):
    """log_pf = log R, plus stored_bonus on the first half of each call (the panel's stored rows come first)."""
    def resid(x, cid, log_r, discretizer):
        lpf = log_r.clone().float()
        lpf[:x.shape[0] // 2] += stored_bonus
        return lpf, lpf - log_r
    m._store_rows_resid = resid


def trained_on(st, rows):
    """As the backward branch's draw leaves rows: draws += 1 (CrystalStore.touch)."""
    st.touch(rows, st.epoch, torch.zeros(int(rows.numel())), torch.zeros(int(rows.numel())), 0)


def test_the_panel_is_built_once_and_read_without_energy_calls(monkeypatch):
    m = kicked(monkeypatch, n=64)
    m.protocol.stage = stage(refresh=dict(sensor_rows=64, n=0.0, target=1.0, target_rel=0.0, n_max=0))
    stub_density(m)
    calls = len(m.energy_function.calls)
    out = m._overfit_readouts(None)
    assert len(m.energy_function.calls) == calls + 1                         # the 64 twins, one call
    assert out['store/twin_rows'] == 64 and out['store/overfit_pairs_all'] == 64
    panel = m._ovf_panel
    assert torch.equal(panel['parent'], m.row_store.parent[panel['slots']].long())
    trained_on(m.row_store, panel['slots'])
    out = m._overfit_readouts(None)
    assert out['store/overfit_nats'] == pytest.approx(0.5) and out['store/overfit_pairs'] == 64
    assert m._ovf_reading == pytest.approx(0.5)
    assert len(m.energy_function.calls) == calls + 1 and m._ovf_panel is panel


def test_the_reading_takes_only_pairs_whose_row_was_trained_on(monkeypatch):
    """A pair whose stored row was never drawn reads zero-centred noise: it is left out of o (store/overfit_nats) and
    kept in the all-pairs median (store/overfit_all_nats, detail)."""
    m = kicked(monkeypatch, n=64)
    st = m.row_store
    m.protocol.stage = stage(refresh=dict(sensor_rows=64, n=0.0, target=1.0, target_rel=0.0, n_max=0))
    stub_density(m)
    out = m._overfit_readouts(None)                          # builds the panel; nothing trained on yet
    assert 'store/overfit_nats' not in out and out['store/overfit_pairs'] == 0 and m._ovf_reading is None
    assert out['store/overfit_all_nats'] == pytest.approx(0.5) and out['store/overfit_pairs_all'] == 64
    s = m._ovf_panel['slots']
    trained_on(st, s[:63])
    out = m._overfit_readouts(None)
    assert 'store/overfit_nats' not in out and out['store/overfit_pairs'] == 63      # below PANEL_MIN_ROWS
    trained_on(st, s[63:64])
    out = m._overfit_readouts(None)
    assert out['store/overfit_nats'] == pytest.approx(0.5) and out['store/overfit_pairs'] == 64


def test_a_rekicked_slot_stays_in_the_panel_until_drawn_an_undrawn_one_leaves_it(monkeypatch):
    m = kicked(monkeypatch, n=64)
    st = m.row_store
    m.protocol.stage = stage(refresh=dict(sensor_rows=64, n=0.0, target=1.0, target_rel=0.0, n_max=0))
    stub_density(m)
    m._overfit_readouts(None)
    s = m._ovf_panel['slots']
    trained_on(st, s)
    st.replace_children(s[:1], st.x[s[:1]] + 0.01, st.log_r[s[:1]], st.energy[s[:1]], 20, [False])
    out = m._overfit_readouts(None)
    assert out['store/overfit_pairs_all'] == 64 and out['store/overfit_pairs'] == 63    # draws reset by the re-kick
    trained_on(st, s[:1])
    assert m._overfit_readouts(None)['store/overfit_pairs'] == 64
    st.replace_children(s[1:2], st.x[s[1:2]] + 0.01, st.log_r[s[1:2]], st.energy[s[1:2]], 21, [True])
    out = m._overfit_readouts(None)
    assert out['store/overfit_pairs_all'] == 63 and 'store/overfit_nats' not in out and m._ovf_reading is None


def test_too_few_kicked_children_build_no_panel_and_give_no_reading(monkeypatch):
    m = kicked(monkeypatch, n=12)
    m.protocol.stage = stage(refresh=dict(sensor_rows=64, n=0.0, target=1.0, target_rel=0.0, n_max=0))
    stub_density(m)
    out = m._overfit_readouts(None)
    assert out['store/overfit_pairs'] == 0 and out['store/overfit_pairs_all'] == 0
    assert 'store/overfit_nats' not in out and getattr(m, '_ovf_panel', None) is None


# ---- the gap sensor ------------------------------------------------------------------------------------------------

def test_the_gap_sensor_reads_covered_conditions_only_and_writes_no_draw(monkeypatch):
    m = kicked(monkeypatch, n=8)                             # on-policy rows on conditions 0..3
    st = m.row_store
    m.protocol.stage = stage(tether=dict(floor=0.0, floor_rel=0.0))
    m.mode_repeats = lambda mode: 8 if mode == 'fwd' else 1
    on = torch.nonzero(st.kind[:st.high_water] == CS.ONPOLICY).flatten()
    st.remove(on[st.cid[on] == 3])                           # condition 3 holds no on-policy row any more
    seen = {}

    def resid(x, cid, log_r, discretizer):
        seen['cid'] = cid.clone()
        r = torch.where(torch.arange(x.shape[0]) < seen.setdefault('nf', 20), torch.tensor(3.0), torch.tensor(-1.0))
        return log_r.clone(), r
    m._store_rows_resid = resid
    draws = st.draws[:st.high_water].clone()
    fwd, batch = S.rollout(torch.tensor([0] * 10 + [1] * 10 + [3] * 10))
    m._replay_gap_sensor(fwd, batch, None)
    fresh, stored = seen['cid'][:20], seen['cid'][20:]
    assert bool((fresh < 3).all()) and stored.numel() == 16 and set(stored.tolist()) == {0, 1}
    assert m._ovf_acc['gap'] == [pytest.approx(1.0 - 3.0)] and m._ovf_acc['m'] == [pytest.approx(2.0)]
    assert m._ovf_acc['cf'] == [pytest.approx(3.0)] and m._ovf_acc['cr'] == [pytest.approx(-1.0)]   # signed centres
    assert torch.equal(st.draws[:st.high_water], draws)


def test_refresh_alone_reads_only_the_fresh_misfit(monkeypatch):
    m = kicked(monkeypatch)
    m.protocol.stage = stage(refresh=dict(sensor_rows=64, n=0.0, target=1.0, target_rel=0.0, n_max=0))
    m._store_rows_resid = lambda *a: pytest.fail('no density pass without replay_tether')
    fwd, batch = S.rollout(torch.arange(20) % 4)
    m._replay_gap_sensor(fwd, batch, None)
    assert m._ovf_acc['m'] == [pytest.approx(2.0)] and m._ovf_acc['gap'] == []


# ---- the updates at an evaluation ----------------------------------------------------------------------------------

def test_the_updates_move_both_controllers_and_hold_without_a_reading(monkeypatch):
    m = kicked(monkeypatch)
    m.protocol.stage = stage(tether=dict(floor=-0.1, floor_rel=0.1),
                             refresh=dict(sensor_rows=64, n=32.0, target=1.0, target_rel=0.0, n_max=0))
    m._ovf_acc = {'m': [10.0], 'gap': [-3.0], 'ef': [10.0], 'er': [7.0], 'cf': [1.0], 'cr': [-2.0]}
    m._ovf_reading = 2.0
    out = m._overfit_controller_updates()
    assert out['replay/gap_floor_nats'] == pytest.approx(-1.0) and out['tether/act'] == 1
    assert out['tether/k_eff'] == pytest.approx(20 / 1.3) and m._rollout_period(20) == 15
    assert out['replay/gap_nats'] == -3.0 and out['fwd/misfit_med_nats'] == 10.0 and out['replay/gap_readings'] == 1
    assert out['fwd/resid_signed_med_nats'] == 1.0 and out['replay/resid_signed_med_nats'] == -2.0
    assert out['store/refresh_n'] == pytest.approx(32 * 1.3) and out['store/refresh_act'] == 1
    assert out['store/overfit_target_nats'] == 1.0 and m._store_refresh_ctl['prev'] == 2.0
    out = m._overfit_controller_updates()                    # an interval with no reading: both hold
    assert out['tether/act'] == 0 and out['tether/k_eff'] == pytest.approx(20 / 1.3)
    assert out['store/refresh_act'] == 0 and 'replay/gap_nats' not in out


def test_controller_state_restarts_on_another_stage(monkeypatch):
    m = kicked(monkeypatch)
    m.protocol.stage = stage(tether=dict(floor=-0.1, floor_rel=0.0))
    m._rp_tether = {'stage': 'earlier', 'k_eff': 2.0}
    assert m._rollout_period(20) == 20 and m._rp_tether == {'stage': 'tb', 'k_eff': 20.0}


# ---- absent blocks: every path as it was ---------------------------------------------------------------------------

def test_absent_blocks_touch_nothing(monkeypatch):
    m = kicked(monkeypatch)
    st = m.row_store
    m.protocol.stage = stage()
    before = snapshot(st)
    kick_gen = m._physical['gen'].get_state().clone()
    calls = len(m.energy_function.calls)
    assert m._rollout_period(20) == 20
    fwd, batch = S.rollout(torch.arange(20) % 4)
    m._replay_gap_sensor(fwd, batch, None)
    m._refresh_due = True
    m._store_refresh()
    assert m._overfit_readouts(None) == {} and m._overfit_controller_updates() == {}
    after = snapshot(st)
    assert after[0] == before[0] and after[1:3] == before[1:3]
    assert all(torch.equal(torch.nan_to_num(after[3][k].float(), nan=-7.0),
                           torch.nan_to_num(before[3][k].float(), nan=-7.0)) for k in before[3])
    assert torch.equal(m._physical['gen'].get_state(), kick_gen) and len(m.energy_function.calls) == calls
    assert getattr(m, '_ovf_acc', None) is None and getattr(m, '_rp_tether', None) is None


def gates_modeller(tether, k_eff=None):
    m = Modeller.__new__(Modeller)
    spec = {'name': 'tb', 'train_mode': 'fused', 'bwd_sampling_mode': 'prior', 'fwd_rollout_every': 20}
    if tether is not None:
        spec['replay_tether'] = tether
    m.protocol = SimpleNamespace(stage=Stage(spec, 0), mode_dormant=lambda k: False)
    m.row_store = object()
    m.fwd_frac = 0.0
    m._rollout_trigger_fires = lambda *_a, **_k: False
    m._cadence_anchor, m._cadence_anchor_stage = 0, 'tb'
    if k_eff is not None:
        m._rp_tether = {'stage': 'tb', 'k_eff': k_eff}
    return m


@pytest.mark.parametrize('tether, k_eff, expect', [
    (None, None, [0, 20, 40]),
    ({'floor': 0.0}, 5.0, [0, 20, 40]),                       # readings only: the period stays fwd_rollout_every
    ({'floor': -0.1}, 5.4, [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]),
])
def test_the_cadence_follows_round_k_eff_only_under_a_controller(tether, k_eff, expect):
    m = gates_modeller(tether, k_eff)
    rolled = []
    for step in range(50):
        m.step_ind = step
        if Modeller._fwd_gates(m, 0.01, False)[0]:
            rolled.append(step)
    assert rolled == expect


# ---- checkpoint and sidecar ----------------------------------------------------------------------------------------

def test_the_controller_state_rides_the_checkpoint_and_the_panel_the_sidecar(monkeypatch):
    from energy_sampling.checkpointing import Checkpointer, MODELLER_STATE_DEFAULTS
    assert MODELLER_STATE_DEFAULTS['_rp_tether'] is None and MODELLER_STATE_DEFAULTS['_store_refresh_ctl'] is None
    assert MODELLER_STATE_DEFAULTS['_twin_rows'] == 0 and MODELLER_STATE_DEFAULTS['_refresh_tally'] is None
    m = kicked(monkeypatch, n=64)
    m.protocol.stage = stage(refresh=dict(sensor_rows=64, n=0.0, target=1.0, target_rel=0.0, n_max=0))
    stub_density(m)
    m._overfit_readouts(None)
    panel = m._ovf_panel
    mgr = Checkpointer.__new__(Checkpointer)
    mgr.modeller = SimpleNamespace(_ovf_panel=panel, problem_def={'p': 1}, problem_hash='h', run_name='arm',
                                   step_ind=7)
    mgr._store_state = lambda name: None
    mgr._row_store_entry = lambda: None
    state = Checkpointer.buffer_state(mgr)
    assert state['overfit_panel'] is panel
    for run_name, kept in (('arm', True), ('other_arm', False)):
        mgr.modeller = SimpleNamespace(problem_def={'p': 1}, problem_hash='h', run_name=run_name, args=None)
        mgr.restore_buffers(state, 'sidecar')
        assert (getattr(mgr.modeller, '_ovf_panel', None) is panel) is kept, run_name


def test_the_sensor_scores_rows_as_the_replay_loss_does_on_a_real_flow():
    """models/nf_policy.NFPolicy: _store_rows_resid on stored on-policy rows equals the replay loss's log P_F and
    residual on the same rows, in chunks of the batch size, with no gradient and no store write."""
    from types import SimpleNamespace as NS
    from models.nf_policy import NFPolicy
    from gflownet_losses import get_gfn_backward_loss
    torch.manual_seed(0)
    gcfg = dict(dim=12, s_emb_dim=32, conditions_dim=1, harmonics_dim=16, t_dim=8, t_hidden_dim=32, s_hidden_dim=32,
                s_layers=2, policy_hidden_dim=32, policy_layers=2, flow_hidden_dim=32, flow_layers=2,
                cond_hidden_dim=32, cond_layers=2, log_var_range=6.0, t_scale=0.05, learned_variance=True,
                condition_embedding_dim=16, conditions_type='vector', clipping=True, gfn_clip=200.0,
                pb_drift_range=0.4, pb_var_range=6.0, conditional=True, learn_pb=True, dropout=0, norm='layer',
                zero_init=False, device='cpu', max_z_prime=1, full_flow=False, do_periodic_angles=True,
                periodic_centroids=True, periodic_centroid_axes=(1, 2), dead_latent_rows=None,
                dead_latent_values=None, dplr_rank=0, pb_exact_reversal=True)
    pol = NFPolicy(gcfg, dict(conditioner='made', hidden=32, hidden_layers=1, n_bins=8, context_dim=16,
                              context_hidden=32, tied_derivatives=False, tf_fp32=False), seed=0)
    m = S.build(dim=12, batch=5)
    st = m.row_store
    x = torch.rand(12, 12) * 0.5 - 0.25
    fwd, batch = S.rollout(torch.arange(12) % 4, x=x)
    m._store_admit(fwd, batch, ORIGIN_ROLLOUT)
    coeffs = NS(freeze_policy=0, freeze_z=1, traj_grads=1, beta=10.0, vg_lb=0, vg_lme=0, pf_boost=0, db=0, subtb=0,
                emp_z=0, tb=1, mle=0, loss_clip=-1)
    m.gfn_model, m.args.replay_loss_coeffs, m.condition_log_z = pol, coeffs, None
    m.tb_z_source = lambda group: 'learned'
    rows = torch.nonzero(st.kind[:st.high_water] == CS.ONPOLICY).flatten()
    before = snapshot(st)
    lpf, res = m._store_rows_resid(st.x[rows], st.cid[rows].long(), st.log_r[rows], None)
    mol = st.mol_batch(st.cid[rows].long())
    mol, log_T, cond, cid = m.energy_function.condition_samples(mol, sg_inds=mol.sg_ind.reshape(-1).long(),
                                                                z_primes=mol.z_prime.reshape(-1).long())
    lat = st.x[rows]
    with torch.no_grad():
        _, d = get_gfn_backward_loss(coeffs, lat, pol, st.log_r[rows], None, mol, condition=cond, repeats=1, report_losses=True,
                                     trajectories=torch.stack([torch.zeros_like(lat), lat], 1), condition_id=cid,
                                     update_log_z=False, live_stash=None)
    assert lpf.shape == (12,) and not lpf.requires_grad
    assert torch.allclose(lpf, d['log_pf'].float(), atol=1e-5) and torch.allclose(res, d['resid'].float(), atol=1e-5)
    assert all(p.grad is None for p in pol.parameters())
    after = snapshot(st)
    assert after[1:3] == before[1:3] and torch.equal(after[3]['draws'], before[3]['draws'])
