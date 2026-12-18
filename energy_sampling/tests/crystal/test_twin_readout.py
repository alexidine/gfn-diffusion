"""The row store's overfit readings on the trainer side (train.py Modeller._twin_panel, _overfit_readouts,
_replay_gap_sensor, _rollout_period, _overfit_controller_updates), on a Modeller built without
__init__ around a real CrystalStore (store_stub). The flow's density is replaced by a stub where a test needs one. CPU.

    python -m pytest -q tests/crystal/test_twin_readout.py
"""
from types import SimpleNamespace

import pytest
import torch

from energy_sampling import crystal_store as CS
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


def stage(tether=None, twin=None, every=20, name='tb'):
    return SimpleNamespace(name=name, fwd_rollout_every=every, replay_tether=tether, twin_readout=twin,
                           bwd_sampling_mode='prior')


def modeller(monkeypatch, n=12, **kw):
    """A stub modeller whose store holds the seed rows and n on-policy rows (conditions 0..3)."""
    m = S.build(**kw)
    m.condition_log_z = Tracker()
    m.mode_repeats = lambda mode: 1
    S.shift_kick(monkeypatch)
    fwd, batch = S.rollout(torch.arange(n) % 4)
    m._store_admit(fwd, batch, ORIGIN_ROLLOUT)
    m._growth_owed = 0
    return m


def kicks(st):
    return torch.nonzero(st.origin[:st.high_water] == CS.ORIGIN_KICK).flatten()


def snapshot(st):
    return (st.rng.bit_generator.state, st.generation, st.epoch,
            {name: getattr(st, name)[:st.high_water].clone() for name, _ in st._columns})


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


# ---- the panel ---------------------------------------------------------------------------------------------------

def test_the_panel_stores_one_kick_per_anchor_holds_out_the_other_and_is_built_once(monkeypatch):
    m = modeller(monkeypatch)
    st = m.row_store
    m.protocol.stage = stage(twin={'rows': 100})
    rows_before, calls = st.n_rows, len(m.energy_function.calls)
    panel = m._twin_panel()
    # 100 children in chunks of the headroom (64 + 36), then 100 twins in the same chunks: 200 energy rows
    sizes = [int(c.shape[0]) for c in m.energy_function.calls[calls:]]
    assert sizes == [64, 36, 64, 36] and m._twin_rows == 200
    assert st.n_rows == rows_before + 100                                   # the twins are never stored
    s = panel['slots']
    assert bool((s >= 0).all()) and torch.unique(s).numel() == 100
    assert bool((st.kind[s] == CS.CHILD).all()) and bool((st.origin[s] == CS.ORIGIN_KICK).all())
    assert torch.equal(st.parent[s].long(), panel['parent']) and torch.equal(st.cid[s], st.cid[panel['parent']])
    assert bool((st.kind[panel['parent']] == CS.ANCHOR).all())
    assert bool((panel['birth'] == 5).all()) and panel['stage'] == 'tb' and bool(panel['twin_ok'].all())
    assert not torch.equal(st.x[s], panel['twin_x'])                         # two independent kicks
    assert m._twin_panel() is panel and len(m.energy_function.calls) == calls + 4
    st.check()


def test_a_kick_that_kept_its_anchor_leaves_its_pair_out(monkeypatch):
    m = modeller(monkeypatch)
    st = m.row_store
    S.shift_kick(monkeypatch, keep=lambda c: c[:, 0] < -0.5)                # some anchors never move
    m.protocol.stage = stage(twin={'rows': 64})
    panel = m._twin_panel()
    kept = (st.x[panel['parent']][:, 0] < -0.5)
    assert bool(kept.any()) and not bool(kept.all())
    assert bool((panel['slots'][kept] == -1).all()) and not bool(panel['twin_ok'][kept].any())
    assert m._twin_rows == 2 * int((~kept).sum())


def test_a_panel_of_another_stage_or_without_birth_is_replaced(monkeypatch):
    m = modeller(monkeypatch)
    m.protocol.stage = stage(twin={'rows': 64}, name='first')
    first = m._twin_panel()
    m.protocol.stage = stage(twin={'rows': 64}, name='second')
    second = m._twin_panel()
    assert second is not first and second['stage'] == 'second'
    m._ovf_panel = {k: v for k, v in second.items() if k != 'birth'}       # an earlier format
    assert m._twin_panel()['stage'] == 'second' and 'birth' in m._ovf_panel


def test_absent_block_touches_nothing(monkeypatch):
    m = modeller(monkeypatch)
    st = m.row_store
    m.protocol.stage = stage()
    before = snapshot(st)
    kick_gen = m._physical['gen'].get_state().clone()
    calls = len(m.energy_function.calls)
    assert m._twin_panel() is None and m._overfit_readouts(None) == {}
    assert m._overfit_controller_updates() == {}
    fwd, batch = S.rollout(torch.arange(20) % 4)
    m._replay_gap_sensor(fwd, {'resid': torch.zeros(20)})
    assert m._rollout_period(20) == 20
    after = snapshot(st)
    assert after[0] == before[0] and after[1:3] == before[1:3]
    assert all(torch.equal(torch.nan_to_num(after[3][k].float(), nan=-7.0),
                           torch.nan_to_num(before[3][k].float(), nan=-7.0)) for k in before[3])
    assert torch.equal(m._physical['gen'].get_state(), kick_gen) and len(m.energy_function.calls) == calls
    assert getattr(m, '_ovf_acc', None) is None and getattr(m, '_rp_tether', None) is None
    assert getattr(m, '_ovf_panel', None) is None


# ---- the reading ---------------------------------------------------------------------------------------------------

def test_the_reading_takes_every_valid_pair_from_the_first_eval_without_energy_calls(monkeypatch):
    m = modeller(monkeypatch)
    st = m.row_store
    m.protocol.stage = stage(twin={'rows': 128})
    m._twin_panel()
    stub_density(m)
    calls = len(m.energy_function.calls)
    out = m._overfit_readouts(None)
    assert out['store/overfit_nats'] == pytest.approx(0.5) and out['store/overfit_pairs'] == 128
    assert out['store/overfit_drawn_share'] == 0.0 and 'store/overfit_drawn_nats' not in out
    assert out['store/twin_rows'] == 256 and len(m.energy_function.calls) == calls
    s = m._ovf_panel['slots']
    trained_on(st, s[:63])
    out = m._overfit_readouts(None)
    assert out['store/overfit_drawn_share'] == pytest.approx(63 / 128) and 'store/overfit_drawn_nats' not in out
    trained_on(st, s[63:64])
    out = m._overfit_readouts(None)
    assert out['store/overfit_drawn_nats'] == pytest.approx(0.5) and out['store/overfit_nats'] == pytest.approx(0.5)


def test_fewer_than_64_valid_pairs_give_no_median(monkeypatch):
    m = modeller(monkeypatch)
    st = m.row_store
    m.protocol.stage = stage(twin={'rows': 64})
    m._twin_panel()
    stub_density(m)
    st.remove(m._ovf_panel['slots'][:1])                                    # a child removed: its slot is free
    out = m._overfit_readouts(None)
    assert out['store/overfit_pairs'] == 63 and 'store/overfit_nats' not in out
    assert 'store/overfit_drawn_share' in out


def test_a_freed_and_reused_slot_or_an_undrawn_child_leaves_the_panel(monkeypatch):
    m = modeller(monkeypatch)
    st = m.row_store
    m.protocol.stage = stage(twin={'rows': 80})
    panel = m._twin_panel()
    stub_density(m)
    s = panel['slots']
    st.remove(s[:2])
    m.step_ind = 9                                                           # a later write reuses the freed slots
    reused = st.add(st.x[s[:2]], st.cid[s[:2]], CS.CHILD, CS.ORIGIN_KICK, st.log_r[s[:2]], st.energy[s[:2]], 9,
                    parent=panel['parent'][:2])
    assert set(reused.tolist()) == set(s[:2].tolist())
    out = m._overfit_readouts(None)
    assert out['store/overfit_pairs'] == 78                                  # same parent, other birth step
    st.remove(s[2:3])
    st.add(st.x[s[2:3]] + 1.0, st.cid[s[2:3]], CS.CHILD, CS.ORIGIN_KICK, st.log_r[s[2:3]], st.energy[s[2:3]], 5,
           parent=panel['parent'][2:3], undrawn=torch.tensor([True]))
    assert m._overfit_readouts(None)['store/overfit_pairs'] == 77            # same birth step, but undrawn


def test_a_panel_of_another_stage_gives_no_reading(monkeypatch):
    m = modeller(monkeypatch)
    m.protocol.stage = stage(twin={'rows': 64}, name='first')
    m._twin_panel()
    m.protocol.stage = stage(twin={'rows': 64}, name='second')
    out = m._overfit_readouts(None)
    assert out['store/overfit_pairs'] == 0 and 'store/overfit_nats' not in out


# ---- the gap sensor ------------------------------------------------------------------------------------------------

def gap_setup(monkeypatch):
    """Conditions 0..2 hold on-policy rows, condition 3 none; the store's own density pass must not run."""
    m = modeller(monkeypatch, n=8)                                           # on-policy rows on conditions 0..3
    st = m.row_store
    m.protocol.stage = stage(tether=dict(floor=0.0, floor_rel=0.0))
    on = torch.nonzero(st.kind[:st.high_water] == CS.ONPOLICY).flatten()
    st.remove(on[st.cid[on] == 3])                                           # condition 3 holds no on-policy row

    def no_pass(*a, **k):
        raise AssertionError('the gap sensor ran a density pass of its own')
    m._store_rows_resid = no_pass
    return m, st


def gap_rollout():
    """20 rows on covered conditions 0, 1 at resid 3 and 10 on uncovered condition 3 at resid 13
    (resid = log_pf - log_pb - log_r + log Z = log_pf + 4 in the stub)."""
    cid = torch.tensor([0] * 10 + [1] * 10 + [3] * 10)
    return S.rollout(cid, log_pf=torch.where(cid < 3, torch.tensor(-1.0), torch.tensor(9.0)))


def test_the_gap_sensor_reads_the_steps_own_residuals_and_writes_nothing(monkeypatch):
    m, st = gap_setup(monkeypatch)
    on = torch.nonzero(st.kind[:st.high_water] == CS.ONPOLICY).flatten()
    st.draws[on[:2]] = 3
    m.step_ind = 25                                                          # the rows were born at step 5
    m._tally_store_draw('replay', on[:4])                                    # this step's replay draw
    before = snapshot(st)
    fwd, batch = gap_rollout()
    m._replay_gap_sensor(fwd, {'resid': torch.full((16,), -1.0)})
    assert m._ovf_acc['m'] == [pytest.approx(3.0)]                           # every finite fresh row
    assert m._ovf_acc['gap'] == [pytest.approx(1.0 - 3.0)]                   # covered fresh rows only
    assert m._ovf_acc['cf'] == [pytest.approx(3.0)] and m._ovf_acc['cr'] == [pytest.approx(-1.0)]
    assert m._ovf_acc['sd'] == [pytest.approx(0.5)] and m._ovf_acc['sa'] == [pytest.approx(20.0)]
    after = snapshot(st)
    assert after[0] == before[0] and after[1:3] == before[1:3]
    assert all(torch.equal(torch.nan_to_num(after[3][k].float(), nan=-7.0),
                           torch.nan_to_num(before[3][k].float(), nan=-7.0)) for k in before[3])


def test_no_replay_branch_or_a_stale_draw_gives_no_stored_reading(monkeypatch):
    m, st = gap_setup(monkeypatch)
    fwd, batch = gap_rollout()
    m.step_ind = 25
    m._replay_gap_sensor(fwd, None)                                          # the step ran no replay branch
    assert m._ovf_acc['m'] == [pytest.approx(3.0)] and m._ovf_acc['gap'] == []
    m._replay_draw_last = (24, 0.5, 20.0)                                    # another step's draw
    m._replay_gap_sensor(fwd, {'resid': torch.full((16,), -1.0)})
    assert m._ovf_acc['gap'] == [pytest.approx(-2.0)] and m._ovf_acc['sd'] == [] and m._ovf_acc['sa'] == []
    m._replay_gap_sensor(fwd, {'resid': torch.full((8,), -1.0)})            # below GAP_MIN_ROWS stored rows
    assert len(m._ovf_acc['gap']) == 1


# ---- the tether's update at an evaluation -------------------------------------------------------------------------

def test_the_update_moves_the_tether_and_holds_without_a_reading(monkeypatch):
    m = modeller(monkeypatch)
    m.protocol.stage = stage(tether=dict(floor=-0.1, floor_rel=0.1), twin={'rows': 64})
    m._ovf_acc = {'m': [10.0], 'gap': [-3.0], 'ef': [10.0], 'er': [7.0], 'cf': [1.0], 'cr': [-2.0], 'sd': [0.25],
                  'sa': [40.0]}
    out = m._overfit_controller_updates()
    assert out['replay/gap_floor_nats'] == pytest.approx(-1.0) and out['tether/act'] == 1
    assert out['tether/k_eff'] == pytest.approx(20 / 1.3) and m._rollout_period(20) == 15
    assert out['replay/gap_nats'] == -3.0 and out['fwd/misfit_med_nats'] == 10.0 and out['replay/gap_readings'] == 1
    assert out['fwd/resid_signed_med_nats'] == 1.0 and out['replay/resid_signed_med_nats'] == -2.0
    assert out['replay/gap_stored_drawn_share'] == 0.25 and out['replay/gap_stored_age_steps'] == 40.0
    assert not any(k.startswith('store/') for k in out)
    out = m._overfit_controller_updates()                                    # an interval with no reading: hold
    assert out['tether/act'] == 0 and out['tether/k_eff'] == pytest.approx(20 / 1.3) and 'replay/gap_nats' not in out


def test_the_ceiling_caps_the_floor_the_update_uses(monkeypatch):
    # misfit 10 x floor_rel 0.1 = 1.0, capped at 0.5: a gap of -0.8 tightens under the cap (it would hold without it)
    m = modeller(monkeypatch)
    m.protocol.stage = stage(tether=dict(floor=-0.1, floor_rel=0.1, ceiling=0.5), twin={'rows': 64})
    m._ovf_acc = {'m': [10.0], 'gap': [-0.8], 'ef': [10.0], 'er': [9.2], 'cf': [0.0], 'cr': [0.0], 'sd': [0.5],
                  'sa': [10.0]}
    out = m._overfit_controller_updates()
    assert out['replay/gap_floor_nats'] == pytest.approx(-0.5) and out['tether/act'] == 1


def test_controller_state_restarts_on_another_stage(monkeypatch):
    m = modeller(monkeypatch)
    m.protocol.stage = stage(tether=dict(floor=-0.1, floor_rel=0.0))
    m._rp_tether = {'stage': 'earlier', 'k_eff': 2.0}
    assert m._rollout_period(20) == 20 and m._rp_tether == {'stage': 'tb', 'k_eff': 20.0}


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

def test_the_tether_state_rides_the_checkpoint_and_the_panel_the_sidecar(monkeypatch):
    from energy_sampling.checkpointing import Checkpointer, MODELLER_STATE_DEFAULTS
    assert MODELLER_STATE_DEFAULTS['_rp_tether'] is None and MODELLER_STATE_DEFAULTS['_twin_rows'] == 0
    assert MODELLER_STATE_DEFAULTS['_store_refresh_ctl'] is None and MODELLER_STATE_DEFAULTS['_refresh_tally'] is None
    m = modeller(monkeypatch)
    m.protocol.stage = stage(twin={'rows': 64})
    panel = m._twin_panel()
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
        _, d = get_gfn_backward_loss(coeffs, lat, pol, st.log_r[rows], None, mol, condition=cond, repeats=1,
                                     report_losses=True, trajectories=torch.stack([torch.zeros_like(lat), lat], 1),
                                     condition_id=cid, update_log_z=False, live_stash=None)
    assert lpf.shape == (12,) and not lpf.requires_grad
    assert torch.allclose(lpf, d['log_pf'].float(), atol=1e-5) and torch.allclose(res, d['resid'].float(), atol=1e-5)
    assert all(p.grad is None for p in pol.parameters())
    after = snapshot(st)
    assert after[1:3] == before[1:3] and torch.equal(after[3]['draws'], before[3]['draws'])
