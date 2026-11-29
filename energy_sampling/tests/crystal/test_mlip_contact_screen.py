"""energy_config.mlip_min_contact: an MLIP-route screen that scores an interpenetrated cell (closest intermolecular atom
pair nearer than the setting, A) as a clash instead of handing it to the MLIP (MolecularCrystal.analyze_density_guarded).

Its behaviour on real cells was checked against the acr_nov25 MACE-OFF24 row store (2026-11-29): three hole rows at
-197, -619 and -580 kJ/mol per molecule (closest pairs 0.21-0.57 A) came back as clashes (+997) with the screen at 1.0 A
and at their stored energies without it; three real rows kept their MACE energies either way; mlip_contact_rows read 3.
These tests pin the settings rules.

    python -m pytest -q tests/crystal/test_mlip_contact_screen.py
"""
import copy

import pytest

import utils
from energies.molecular_crystal import MolecularCrystal

pytestmark = pytest.mark.fast


def test_the_screen_is_refused_off_the_mlip_routes():
    with pytest.raises(ValueError, match='mlip_min_contact is for the MLIP routes'):
        MolecularCrystal(device='cpu', energy_function='elj', space_groups=[14], mlip_min_contact=1.0,
                         implausible_energy_below=-1000.0)


def test_the_screen_needs_the_clash_magnitude():
    with pytest.raises(ValueError, match='set that too'):
        MolecularCrystal(device='cpu', energy_function='uma', space_groups=[14], mlip_min_contact=1.0,
                         mlip_path='unused.pt')


def test_the_key_is_in_mk_dev_off_and_outside_the_identity():
    a = utils.resolve_derived_config(utils.preflight_config(utils.dict2namespace(utils.load_yaml('configs/mk_dev.yaml'))))
    assert a.energy_config.mlip_min_contact is None
    b = copy.deepcopy(a)
    b.energy_config.mlip_min_contact = 1.0
    assert utils.get_problem_definition(b) == utils.get_problem_definition(a)
