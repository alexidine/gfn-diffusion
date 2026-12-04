"""ground_truth.py's potential family h ((x/a)^2 - 1)^2 + eps x at beta: at the defaults (h, a, eps, beta) =
(1, 1, 0.25, 5) its U, U' and U'' are the original formulas bit for bit, and its stationary-point finder returns the
base grid's start and barrier top exactly (the values every existing grid and the dashboard carry).  No torch.

    python -m pytest -q analysis/nsde_toys/test_potential_family.py      (from energy_sampling/)
"""
import importlib.util
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("nsde_ground_truth", os.path.join(HERE, "ground_truth.py"))
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

A_DEEP, A_SHALLOW, X_SADDLE = -1.0298959882870444, 0.9671489346629909, 0.06274705225017664   # gt_adw_b5_T2.json


@pytest.fixture(autouse=True)
def defaults():
    G.set_potential(**G.DEFAULT_POTENTIAL)
    yield
    G.set_potential(**G.DEFAULT_POTENTIAL)


POINTS = np.concatenate([np.linspace(-2.5, 2.5, 4001), [A_DEEP, A_SHALLOW, X_SADDLE, 0.0, -1.0, 1.0, 1e-300]])


def test_defaults_are_the_original_formulas_bitwise():
    x = POINTS
    assert G.potential() == G.DEFAULT_POTENTIAL
    assert np.array_equal(G.U(x), (x ** 2 - 1) ** 2 + 0.25 * x)
    assert np.array_equal(G.b(x), -(4 * x * (x ** 2 - 1) + 0.25))          # b = -U'
    assert np.array_equal(G.d2U(x), 12 * x ** 2 - 4)
    for v in (A_DEEP, A_SHALLOW, X_SADDLE, -0.3):                            # python floats too (the pins use them)
        assert G.U(v) == (v ** 2 - 1) ** 2 + 0.25 * v
        assert G.b(v) == -(4 * v * (v ** 2 - 1) + 0.25)
        assert G.d2U(v) == 12 * v ** 2 - 4


def test_stationary_points_at_defaults_are_the_base_values():
    deep, shallow, top = G.stationary_points()
    assert (deep, shallow, top) == (A_DEEP, A_SHALLOW, X_SADDLE)
    assert G.start_of("deep") == A_DEEP and G.start_of("shallow") == A_SHALLOW


def test_family_scales_with_a_and_h():
    """U(a y) / h at eps = 0 is the unit well; U' and U'' follow the chain rule (finite differences)."""
    G.set_potential(beta=5.0, well_h=2.7, well_a=1.6, tilt=0.0)
    y = np.linspace(-2.0, 2.0, 41)
    assert np.allclose(G.U(1.6 * y) / 2.7, (y ** 2 - 1) ** 2, rtol=1e-13, atol=1e-13)
    G.set_potential(beta=5.0, well_h=2.7, well_a=1.6, tilt=0.15)
    x, e = np.linspace(-3.0, 3.0, 61), 1e-5
    assert np.allclose(-G.b(x), (G.U(x + e) - G.U(x - e)) / (2 * e), rtol=1e-7, atol=1e-7)
    assert np.allclose(G.d2U(x), (G.b(x - e) - G.b(x + e)) / (2 * e), rtol=1e-6, atol=1e-6)
    deep, shallow, top = G.stationary_points()
    assert deep < top < shallow and G.U(deep) < G.U(shallow)
    assert max(abs(G.b(v)) for v in (deep, shallow, top)) < 1e-6


def test_grid_potential_defaults_for_old_grids():
    assert G.grid_potential({"beta": 5.0, "tilt": 0.25}) == G.DEFAULT_POTENTIAL
    assert G.grid_potential({"beta": 8.0})["beta"] == 8.0


@pytest.mark.parametrize("h", [1.7433137911755607, 3.74688066122449])     # climb10, climb20 of barrier_ladder.py
def test_climb_axis_is_the_beta_axis_in_stretched_coordinates(h):
    """a = sqrt(h), eps = 0.25 / a at beta = 5 is the h = a = 1 well at beta' = 5 h, eps' = 1.25 / beta' in y = x / a:
    beta U agrees pointwise, so pi and every exact table agree after x -> x / a (same physics, stretched coordinates)."""
    a = np.sqrt(h)
    y = np.linspace(-2.5, 2.5, 501)
    G.set_potential(beta=5.0, well_h=h, well_a=a, tilt=0.25 / a)
    bU_climb = G.BETA * G.U(a * y)
    deep_c, shallow_c, top_c = G.stationary_points()
    G.set_potential(beta=5.0 * h, well_h=1.0, well_a=1.0, tilt=1.25 / (5.0 * h))
    bU_beta = G.BETA * G.U(y)
    deep_b, shallow_b, top_b = G.stationary_points()
    assert np.allclose(bU_climb, bU_beta, rtol=1e-12, atol=1e-12)
    assert np.allclose([deep_c, shallow_c, top_c], [a * deep_b, a * shallow_b, a * top_b], rtol=0, atol=1e-6)
