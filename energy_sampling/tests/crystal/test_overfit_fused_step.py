"""The overfit controllers' hooks inside the real fused step (train.py::Modeller.fused_train_step -> _replay_gap_sensor,
and the _refresh_due flag the main loop's _store_refresh reads), on a Modeller built without __init__ around a real
CrystalStore (store_stub). The branch steps are stubbed (fwd returns a scored rollout, bwd and replay a scalar loss),
and the rollout is admitted through the real Modeller._store_admit, so what is pinned is the wiring: the hook runs on
rollout steps only, before admission; with both blocks absent it is the identity on the store, its generator and the
loss (the fused step with the hook replaced by a no-op); with the tether at floor 0 a gap reading reaches the next
evaluation's readouts. CPU.

    python -m pytest -q tests/crystal/test_overfit_fused_step.py
"""
from types import SimpleNamespace

import pytest
import torch

from energy_sampling.buffer import ORIGIN_ROLLOUT
from energy_sampling.protocol import Stage
from energy_sampling.tests.crystal import store_stub as S
from energy_sampling.train import Modeller

pytestmark = pytest.mark.fast

K = 3


def fused_modeller(monkeypatch, tether=None, refresh=None, hook=True):
    """A store-route modeller whose fused step rolls out on 1 step in K (fwd 0 / bwd 0.2 / replay 0.8)."""
    m = S.build()
    S.shift_kick(monkeypatch)
    m.condition_log_z = SimpleNamespace(update_best_energy=lambda *a, **k: None)
    spec = {'name': 'tb', 'train_mode': 'fused', 'bwd_sampling_mode': 'prior', 'fwd_rollout_every': K,
            'fracs': {'fwd': 0.0, 'bwd': 0.2, 'replay': 0.8}}
    if tether is not None:
        spec['replay_tether'] = tether
    if refresh is not None:
        spec['store_refresh'] = refresh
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
        return 3.0 * m.w, {}

    def admit(d, b, origin):
        m.seen.append(('admit', int(m.step_ind), getattr(m, '_ovf_acc', None) is not None))
        m._store_admit(d, b, origin)

    m.fwd_train_step, m.bwd_train_step, m.replay_train_step = fwd_train_step, bwd_train_step, replay_train_step
    m.manage_replay_buffer = admit
    if not hook:
        m._replay_gap_sensor = lambda *a, **k: None
    # the density stub: log_pf = log R, resid spread over [-1, 1] along the call (fresh rows first, stored rows after)

    def resid(x, cid, log_r, discretizer):
        lpf = log_r.clone().float()
        return lpf, lpf - log_r + torch.linspace(-1, 1, x.shape[0])
    m._store_rows_resid = resid
    # a first rollout's rows in the store, so the replay branch and the sensor's stored side have rows
    fwd, batch = S.rollout(torch.arange(24) % 4)
    m._store_admit(fwd, batch, ORIGIN_ROLLOUT)
    return m


def run(m, steps):
    losses, due = [], []
    for step in range(steps):
        m.step_ind = step
        loss, _ = Modeller.fused_train_step(m, discretizer=None, report_losses=False)
        losses.append(float(loss))
        due.append(bool(m._refresh_due))
        m._store_refresh()
    return losses, due


def state(st):
    return (st.rng.bit_generator.state, st.generation, st.epoch,
            {name: torch.nan_to_num(getattr(st, name)[:st.high_water].clone().float(), nan=-7.0)
             for name, _ in st._columns})


def test_absent_blocks_leave_the_fused_step_as_it_was(monkeypatch):
    """Blocks absent: store columns, the store's generator, the kick generator and the loss equal those of the same
    steps with the hook replaced by a no-op (the step before the port)."""
    a = fused_modeller(monkeypatch)
    b = fused_modeller(monkeypatch, hook=False)
    la, da = run(a, 2 * K + 1)
    lb, db = run(b, 2 * K + 1)
    assert la == lb and da == db == [s % K == 0 for s in range(2 * K + 1)]
    sa, sb = state(a.row_store), state(b.row_store)
    assert sa[:3] == sb[:3] and all(torch.equal(sa[3][k], sb[3][k]) for k in sa[3])
    assert torch.equal(a._physical['gen'].get_state(), b._physical['gen'].get_state())
    assert getattr(a, '_ovf_acc', None) is None
    assert a._overfit_controller_updates() == {}


def test_the_tether_reads_on_rollout_steps_before_admission(monkeypatch):
    m = fused_modeller(monkeypatch, tether={'floor': 0.0})
    m.mode_repeats = lambda mode: 8 if mode == 'fwd' else 1      # 8 stored rows per covered condition: 32 >= 16
    gen = m.row_store.rng.bit_generator.state
    run(m, 2 * K + 1)
    assert [s for tag, s, *_ in m.seen if tag == 'fwd'] == [0, K, 2 * K]
    assert [e[2] for e in m.seen if e[0] == 'admit'] == [True, True, True]      # the reading came first
    assert len(m._ovf_acc['gap']) == 3 and len(m._ovf_acc['m']) == 3
    assert m.row_store.rng.bit_generator.state != gen                          # the stored side drew from the store
    out = m._overfit_controller_updates()
    assert out['replay/gap_readings'] == 3 and 'replay/gap_nats' in out and 'fwd/misfit_med_nats' in out
    assert 'fwd/resid_signed_med_nats' in out and 'replay/resid_signed_med_nats' in out
    assert out['tether/k_eff'] == K and 'tether/act' not in out                 # readings only at floor 0


def test_the_refresh_is_due_only_after_a_rollout_step(monkeypatch):
    m = fused_modeller(monkeypatch, refresh={'n': 1.0})
    calls = []
    m._refresh_rows = lambda n: calls.append((int(m.step_ind), n)) or torch.zeros(0, dtype=torch.long)
    run(m, 2 * K + 1)
    assert calls == [(0, 1), (K, 1), (2 * K, 1)]
