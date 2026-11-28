"""energy_config.mlip_merge_mole: an MLIP execution setting (MXtalTools init_uma_crystal_predictor(merge_mole=True)),
read on the uma route only and outside the problem identity, so a run resumes or warm-starts across it.

    python -m pytest -q tests/crystal/test_mlip_merge_mole_key.py
"""
import copy

import pytest

import utils
from energies.molecular_crystal import MolecularCrystal

pytestmark = pytest.mark.fast


def _args():
    a = utils.resolve_derived_config(utils.preflight_config(utils.dict2namespace(utils.load_yaml('configs/mk_dev.yaml'))))
    return a


def test_the_key_is_in_mk_dev_at_its_default_and_outside_the_identity():
    a = _args()
    assert a.energy_config.mlip_merge_mole is False
    base = utils.get_problem_definition(a)
    b = copy.deepcopy(a)
    b.energy_config.mlip_merge_mole = True
    assert utils.get_problem_definition(b) == base
    assert 'mlip_merge_mole' not in base['energy_config']


def test_off_the_uma_route_it_raises():
    with pytest.raises(ValueError, match='mlip_merge_mole is read by the uma route only'):
        MolecularCrystal(device='cpu', energy_function='elj', space_groups=[14], mlip_merge_mole=True)
