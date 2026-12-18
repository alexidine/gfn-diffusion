"""The row store's overfit controllers as pure rules (overfit_control.py): the toy trainer's tether and refresh tables
(analysis/toy_ladder/run.py _tether_control, _ovf_control), their bounds, their holds on a missing reading, the step
counts of their termination proofs, the relative floor, the owed-count cap, and the readings' minimum row counts.

    python -m pytest -q tests/crystal/test_overfit_control.py
"""
import math

import pytest
import torch

from energy_sampling import overfit_control as OC

pytestmark = pytest.mark.fast


@pytest.mark.parametrize('g, k_out, act', [(-2.0, 20 / 1.3, 1), (-0.05, 20.0, -1), (-0.7, 20.0, 0)])
def test_tether_rule_table(g, k_out, act):
    # floor -1: tighten below -1, release above -0.5, hold between
    assert OC.tether_update(20.0, g, -1.0, 20) == pytest.approx((k_out, act))


def test_tether_release_from_below_the_top():
    assert OC.tether_update(5.0, 0.3, -1.0, 20) == pytest.approx((5.5, -1))


@pytest.mark.parametrize('g', [None, float('nan'), float('inf')])
def test_tether_holds_on_a_missing_reading(g):
    assert OC.tether_update(7.0, g, -1.0, 20) == (7.0, 0)


def test_tether_bounds_and_proof_step_counts():
    k, steps = 20.0, 0
    while k > 1.0:
        k, _ = OC.tether_update(k, -10.0, -1.0, 20)
        steps += 1
        assert 1.0 <= k <= 20.0
    assert steps == math.ceil(math.log(20) / math.log(1.3)) == 12
    steps = 0
    while k < 20.0:
        k, _ = OC.tether_update(k, 0.0, -1.0, 20)
        steps += 1
        assert 1.0 <= k <= 20.0
    assert steps == math.ceil(math.log(20) / math.log(1.1)) == 32


@pytest.mark.parametrize('k_eff, period', [(20.0, 20), (1.0, 1), (0.4, 1), (2.5, 3), (2.49, 2), (15.38, 15)])
def test_k_live_rounds_half_up_and_never_below_one(k_eff, period):
    assert OC.k_live(k_eff) == period


def test_tether_floor_widens_with_the_misfit_and_keeps_its_smallest_size():
    assert OC.tether_floor(-0.1, 0.1, 15.0) == pytest.approx(-1.5)
    assert OC.tether_floor(-0.1, 0.1, 0.5) == pytest.approx(-0.1)      # |floor| is the smallest size
    assert OC.tether_floor(-0.1, 0.0, 15.0) == -0.1                    # no scaling
    assert OC.tether_floor(-0.1, 0.1, None) == -0.1                    # no misfit reading yet


def test_tether_ceiling_caps_the_scaled_floor_and_nothing_else():
    assert OC.tether_floor(-0.1, 0.15, 4.0, 0.5) == pytest.approx(-0.5)   # 0.6 capped at 0.5
    assert OC.tether_floor(-0.1, 0.15, 3.0, 0.5) == pytest.approx(-0.45)  # below the cap: the relative size
    assert OC.tether_floor(-0.1, 0.15, 0.4, 0.5) == pytest.approx(-0.1)   # |floor| still the smallest size
    assert OC.tether_floor(-0.1, 0.15, 4.0, 0.0) == pytest.approx(-0.6)   # 0 = no cap
    assert OC.tether_floor(-0.1, 0.15, 4.0) == pytest.approx(-0.6)        # absent = no cap
    assert OC.tether_floor(-0.1, 0.15, None, 0.5) == -0.1                 # no misfit reading yet


@pytest.mark.parametrize('o, prev, n_out, act', [
    (2.0, None, 13.0, 1),          # above tau, no previous reading: attack
    (2.0, 1.5, 13.0, 1),           # above tau and rising: attack
    (2.0, 2.5, 10.0, 0),           # above tau but falling: hold
    (0.4, 2.0, 10.0 / 1.1, -1),    # below tau / 2: release
    (0.7, 2.0, 10.0, 0),           # between tau / 2 and tau: hold
])
def test_refresh_rule_table(o, prev, n_out, act):
    assert OC.refresh_update(10.0, o, prev, 1.0, 1000) == pytest.approx((n_out, act))


def test_refresh_attack_from_zero_takes_one_then_is_capped():
    assert OC.refresh_update(0.0, 5.0, None, 1.0, 1000) == (1.0, 1)
    assert OC.refresh_update(900.0, 5.0, None, 1.0, 1000) == (1000.0, 1)


@pytest.mark.parametrize('o', [None, float('nan'), float('inf')])
def test_refresh_holds_on_a_missing_reading(o):
    assert OC.refresh_update(3.0, o, 1.0, 1.0, 1000) == (3.0, 0)


def test_refresh_proof_step_counts():
    n, steps = 0.0, 0
    while n < 20000:
        n, _ = OC.refresh_update(n, 5.0, None, 1.0, 20000)
        steps += 1
        assert 0.0 <= n <= 20000
    assert steps == 1 + math.ceil(math.log(20000) / math.log(1.3)) == 39


def test_owed_cap():
    assert OC.owed_cap(2.5, 3) == pytest.approx(2.5 * 5 + 1)
    assert OC.owed_cap(2.5, 0) == OC.owed_cap(2.5, 1) == pytest.approx(3.5)
    assert OC.owed_cap(0.0, 20) == 1.0


def test_readings_need_enough_finite_rows():
    v = torch.cat([torch.full((15,), -2.0), torch.tensor([float('nan')] * 5)])
    assert OC.median_abs(v) is None
    assert OC.median_abs(torch.full((16,), -2.0)) == 2.0
    o, n = OC.twin_reading(torch.ones(63))
    assert o is None and n == 63
    o, n = OC.twin_reading(torch.cat([torch.ones(64), torch.tensor([float('nan')])]))
    assert o == 1.0 and n == 64
    assert OC.interval_mean([]) is None and OC.interval_mean([1.0, 3.0]) == 2.0
