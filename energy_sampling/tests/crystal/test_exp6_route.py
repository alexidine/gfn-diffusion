"""The exp6 energy route: energy_function 'exp6' scores crystals with MXtalTools' typed exp-6 field.

What each test would catch:
  * the trainer's exp6 mol_energy differing from MXtalTools exp6_ff.crystal_exp6_energy (pair form 'exp6') with the
    same parameter set and charges, on real acridine crystals at Z' = 1 and Z' = 2: a z_prime division applied to an
    energy that is already per molecule, a correction factor, or the parameter set / charges not reaching analyze;
  * a parameter file named by path not being the set scored (a tuned copy of FIT must score differently from FIT);
  * the elj route moved by the change (its mol_energy is still analyze's eLJ divided by z_prime);
  * a misspelt exp6_kwargs key, exp6 options in analyze_kwargs, or a non-unit lj_coeff accepted silently;
  * the parameter set missing from the checkpoint problem definition or the stored-row identity, an absent key and
    its default naming different problems, or exp6_kwargs renaming an elj run's checkpoints.

CPU only. The acridine crystals are MXtalTools' tests/datasets/mini_acridine.pt (skipped when absent).

    python -m pytest -q tests/crystal/test_exp6_route.py
"""
import json
from pathlib import Path

import pytest
import torch

import noised_prior as NP
import utils
from energies.molecular_crystal import EXP6_KWARGS_DEFAULT, MolecularCrystal, exp6_settings
from mxtaltools.analysis import exp6_ff as ff
from mxtaltools.dataset_utils.utils import collate_data_list

pytestmark = pytest.mark.fast

CANONICAL = Path(__file__).resolve().parents[2] / 'configs' / 'mk_dev.yaml'
ACRIDINE = Path(ff.__file__).resolve().parents[2] / 'tests' / 'datasets' / 'mini_acridine.pt'
TUNED = Path(r'D:\crystal_datasets\exp6cal_refit_dec02\tuned_wmin5.json')   # a fitted set; used when present
COMPUTED = ['mace', 'mace_pot', 'mace_gas_pot', 'elj', 'lj', 'exp6', 'reduction_en', 'rdf', 'fingerprint', 'rdf_bins',
            'mol_energy', 'gfn_energy', 'lj_coeff']


def _args(capsys):
    a = utils.get_train_args(['--config', str(CANONICAL)])
    capsys.readouterr()
    return a


def _energy(args, **over):
    cfg = {'device': 'cpu', 'energy_function': args.energy_function, 'mlip_path': args.mlip_path,
           'space_groups': args.space_groups, 'z_primes': args.z_primes, 'sg_conditioning': args.sg_conditioning,
           'temperature_conditioning': args.temperature_conditioning, 'zp_conditioning': args.zp_conditioning}
    cfg.update(vars(args.energy_config))
    cfg.update(over)
    return MolecularCrystal(**cfg)


def _strip(c):
    c = c.clone()
    for k in COMPUTED:
        if k in c.keys():
            delattr(c, k)
    return c


@pytest.fixture(scope='module')
def acridine():
    if not ACRIDINE.exists():
        pytest.skip(f'{ACRIDINE} not present')
    data = torch.load(ACRIDINE, weights_only=False)
    return {zp: [_strip(c) for c in data if int(c.sg_ind) == 14 and int(c.z_prime) == zp][:3] for zp in (1, 2)}


def _tuned_fit(tmp_path):
    """A JSON parameter file of format exp6_params/1: FIT's typing with every A scaled by 1.3."""
    base = ff.PARAMETER_SETS['fit']
    spec = {'format': ff.PARAMETER_FILE_FORMAT, 'typing': 'fit', 'h_shift': base['h_shift'], 'charge_scale': 0.9,
            'types': {k: [v[0], v[1] * 1.3, v[2], v[3]] for k, v in base['types'].items()}}
    path = tmp_path / 'fit_tuned.json'
    path.write_text(json.dumps(spec))
    return str(path)


def _score(args, rows, zp, **over):
    """The trainer's path for stored rows (train.py _score_prior_rows): latents off the rows, analyze_crystal_batch."""
    ef = _energy(args, space_groups=[14], z_primes=[zp], **over)
    batch = collate_data_list([c.clone() for c in rows], max_z_prime=zp)
    x = batch.latent_params(gauge_fix_free_axes=True)
    _, scored = ef.analyze_crystal_batch(x, batch, torch.full((len(rows),), 2.5), return_batch=True)
    return ef, scored


def _params_cases(tmp_path):
    cases = ['fit', _tuned_fit(tmp_path)]
    if TUNED.exists():
        cases.append(str(TUNED))
    return cases


@pytest.mark.parametrize('zp', [1, 2])
def test_the_trainer_exp6_energy_is_crystal_exp6_energy(acridine, zp, capsys, tmp_path):
    args = _args(capsys)
    args.energy_function = 'exp6'
    seen = []
    for params in _params_cases(tmp_path):
        ef, scored = _score(args, acridine[zp], zp, exp6_kwargs={'params': params, 'charges': 'mmff'})
        ref = ff.crystal_exp6_energy(_strip(scored), params, charges='mmff', form='exp6', cutoff=10,
                                     std_orientation=False)
        got = scored.mol_energy.reshape(-1).double()
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, ref.double(), rtol=1e-5, atol=1e-3)
        torch.testing.assert_close(scored.exp6.reshape(-1).double(), got)   # no factor between analyze and mol_energy
        seen.append(got)
    assert not torch.allclose(seen[0], seen[1], rtol=1e-3, atol=1e-2)    # the file is the set scored, not FIT


@pytest.mark.parametrize('zp', [1, 2])
def test_the_elj_route_is_unchanged(acridine, zp, capsys):
    args = _args(capsys)
    assert args.energy_function == 'elj'
    ef, scored = _score(args, acridine[zp], zp)
    assert ef.exp6_kwargs is None and not any(k.startswith('exp6_') for k in ef.analyze_kwargs)
    raw = _strip(scored).analyze(['elj'], cutoff=10, supercell_size=10, std_orientation=False,
                                 lj_envelope=ef.analyze_kwargs['lj_envelope'])['elj']
    torch.testing.assert_close(scored.mol_energy.reshape(-1).double(),
                               (raw * float(ef.lj_coeff) / zp).reshape(-1).double(), rtol=1e-5, atol=1e-4)


def test_exp6_settings_resolve_over_the_defaults_and_refuse_unknown_keys():
    assert EXP6_KWARGS_DEFAULT == {'params': 'fit', 'charges': 'mmff'}
    assert exp6_settings(None) == {'charges': 'mmff', 'params': 'fit'}
    assert exp6_settings({'params': 'w99'}) == {'charges': 'mmff', 'params': 'w99'}
    assert exp6_settings({'charges': None, 'envelope': 1.0}) == {'charges': None, 'envelope': 1.0, 'params': 'fit'}
    with pytest.raises(ValueError, match='unknown keys'):
        exp6_settings({'param': 'w99'})


def test_misplaced_or_inert_settings_raise(capsys):
    args = _args(capsys)
    args.energy_function = 'exp6'
    with pytest.raises(ValueError, match='exp6_kwargs'):
        _energy(args, analyze_kwargs={'exp6_params': 'w99'})
    with pytest.raises(ValueError, match='lj_coeff'):
        _energy(args, lj_coeff=0.36)
    with pytest.raises(ValueError, match='unknown parameter set'):
        _energy(args, exp6_kwargs={'params': 'no_such_set'})


def test_the_parameter_set_is_identity_on_the_exp6_route_only(capsys, tmp_path):
    args = _args(capsys)
    elj_hash = utils.problem_hash(utils.get_problem_definition(args))
    args.energy_config.exp6_kwargs = {'params': 'w99', 'charges': 'mmff'}
    assert utils.problem_hash(utils.get_problem_definition(args)) == elj_hash   # not read on elj: no rename

    args.energy_function = 'exp6'
    args.energy_config.exp6_kwargs = None
    absent = utils.get_problem_definition(args)
    assert absent['energy_config']['exp6_kwargs'] == {'charges': 'mmff', 'params': 'fit'}
    args.energy_config.exp6_kwargs = {'params': 'fit'}
    assert utils.problem_hash(utils.get_problem_definition(args)) == utils.problem_hash(absent)
    path = _tuned_fit(tmp_path)
    args.energy_config.exp6_kwargs = {'params': path, 'charges': 'mmff'}
    assert utils.problem_hash(utils.get_problem_definition(args)) != utils.problem_hash(absent)

    run = NP.identity(args, _energy(args))
    assert run['energy_function'] == 'exp6'
    assert run['analyze_kwargs']['exp6_params'] == path and run['analyze_kwargs']['exp6_charges'] == 'mmff'
    fit = NP.identity(args, _energy(args, exp6_kwargs={'params': 'fit', 'charges': 'mmff'}))
    assert NP.identity_mismatch(fit, run)   # a prior scored under FIT does not load under the tuned set
