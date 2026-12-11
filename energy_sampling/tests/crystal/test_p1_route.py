"""eval/p1_route.py: space group first, then P1.

What the test would catch: a P1 box that does not start on its space-group minimum (e_p1_start away from e_sg beyond
float rounding), a row lost or a crystal that does not fit N not reported as skipped, or a missing column.

CPU only, a few relaxation steps. Crystals: MXtalTools tests/datasets/mini_new_csd.pt (skipped when absent).

    python -m pytest -q tests/crystal/test_p1_route.py
"""
import pytest
import torch

from test_p1_rows import _crystals


def test_route_starts_each_box_on_its_space_group_minimum():
    from eval.p1_route import route, stages, table
    crystals = _crystals('mini_new_csd.pt', 14, 1) + _crystals('mini_new_csd.pt', 2, 1) \
        + _crystals('mini_new_csd.pt', 148, 1)
    rows, skipped = route(crystals, 4, stages('elj', 0.05), generator=torch.Generator().manual_seed(0))
    assert len(rows) == 2 and len(skipped) == 1  # R-3 has 6 molecules per primitive cell
    for r in rows:
        assert abs(r['e_p1_start'] - r['e_sg']) < 2e-2 * max(1.0, abs(r['e_sg']) / 100), r
        assert set(r) >= {'identifier', 'sg', 'box', 'e_sg', 'e_p1_start', 'e_p1', 'rdf_dist', 'sg_found'}
    assert 'Space group first' in table(rows, 4, 'elj')
