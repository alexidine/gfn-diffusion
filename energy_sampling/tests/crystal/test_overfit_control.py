"""The row store's overfit readings as pure rules (overfit_control.py): the toy trainer's tether table
(analysis/toy_ladder/run.py _tether_control), its bounds, its hold on a missing reading, the step counts of its
termination proof, the relative floor, and the readings' minimum row counts.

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


def test_readings_need_enough_finite_rows():
    v = torch.cat([torch.full((15,), -2.0), torch.tensor([float('nan')] * 5)])
    assert OC.median_abs(v) is None
    assert OC.median_abs(torch.full((16,), -2.0)) == 2.0
    o, n = OC.twin_reading(torch.ones(63))
    assert o is None and n == 63
    o, n = OC.twin_reading(torch.cat([torch.ones(64), torch.tensor([float('nan')])]))
    assert o == 1.0 and n == 64
    assert OC.interval_mean([]) is None and OC.interval_mean([1.0, 3.0]) == 2.0
