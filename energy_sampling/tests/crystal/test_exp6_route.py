"""The exp6 energy route: energy_function 'exp6' scores crystals with MXtalTools' typed exp-6 field.

What each test would catch:
  * the trainer's exp6 mol_energy differing from MXtalTools exp6_ff.crystal_exp6_energy (pair form 'exp6') with the
    same parameter set and charges, on real acridine crystals at Z' = 1 and Z' = 2: a z_prime division applied to an
    energy that is already per molecule, a correction factor, or the parameter set / charges not reaching analyze;
  * a parameter file named by path not being the set scored (a tuned copy of FIT must score differently from FIT);
  * the elj route moved by the change (its mol_energy is still analyze's eLJ divided by z_prime);
  * a misspelt exp6_kwargs key, exp6 options in analyze_kwargs, or a non-unit lj_coeff accepted silently;
  * the parameter set missing from the checkpoint problem definition or the stored-row identity, an absent key and
    its default naming different problems, or exp6_kwargs renaming an elj run's checkpoints;
  * MMFF charges of a formally charged molecule (an azide, [N-]=[N+]=Nc1ccon1) taken from bond orders perceived from
    the geometry instead of its SMILES (energy_config.exp6_smiles), whether the scored rows carry an identifier or
    only the mol_id buffer and store rows keep, or the SMILES left on the scored batch;
  * a condition molecule without a SMILES, or whose SMILES does not match its geometry, reaching training instead of
    being refused at init (train.py init_identifiers), or the exp6 route accepted without a SMILES table;
  * the SMILES table's path renaming checkpoints or prior scan caches;
  * an exp6 config that leaves the cutoff switch (exp6_kwargs.envelope) unnamed accepted, a sharp cutoff accepted
    without its warning, an explicit null renaming live sharp runs, or a store file's recorded switch misread.

CPU only. The acridine crystals are MXtalTools' tests/datasets/mini_acridine.pt (skipped when absent).

    python -m pytest -q tests/crystal/test_exp6_route.py
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import noised_prior as NP
import prior_scan_cache
import utils
from energies.molecular_crystal import EXP6_KWARGS_DEFAULT, MolecularCrystal, exp6_settings
from mxtaltools.analysis import exp6_ff as ff
from mxtaltools.dataset_utils.data_classes import MolCrystalData, MolData
from mxtaltools.dataset_utils.utils import collate_data_list
from train import Modeller

pytestmark = pytest.mark.fast

CANONICAL = Path(__file__).resolve().parents[2] / 'configs' / 'mk_dev.yaml'
ACRIDINE = Path(ff.__file__).resolve().parents[2] / 'tests' / 'datasets' / 'mini_acridine.pt'
TUNED = Path(r'D:\crystal_datasets\exp6cal_refit_dec02\tuned_wmin5.json')   # a fitted set; used when present
COMPUTED = ['mace', 'mace_pot', 'mace_gas_pot', 'elj', 'lj', 'exp6', 'reduction_en', 'rdf', 'fingerprint', 'rdf_bins',
            'mol_energy', 'gfn_energy', 'lj_coeff']
ACRIDINE_SMILES = 'c1ccc2nc3ccccc3cc2c1'
AZIDE = '[N-]=[N+]=Nc1ccon1'   # pool8 chunk 0: geometry-perceived MMFF charges differ from its SMILES ones by 1.06 e


def _args(capsys):
    a = utils.get_train_args(['--config', str(CANONICAL)])
    capsys.readouterr()
    return a


def _smiles_table(tmp_path, entries):
    """A tab-separated exp6_smiles table (columns key, smiles) of {identifier: SMILES}."""
    path = tmp_path / 'mols.tsv'
    rows = ['key\tsmiles\tsplit'] + [f'{k}\t{v}\ttrain' for k, v in entries.items()]
    path.write_text('\n'.join(rows) + '\n')
    return str(path)


def _energy(args, declare=True, **over):
    """MolecularCrystal on args' energy config with `over`; on the exp6 route `declare` names a sharp cutoff
    (exp6_kwargs.envelope null) when the kwargs leave the envelope out, as the route requires."""
    cfg = {'device': 'cpu', 'energy_function': args.energy_function, 'mlip_path': args.mlip_path,
           'space_groups': args.space_groups, 'z_primes': args.z_primes, 'sg_conditioning': args.sg_conditioning,
           'temperature_conditioning': args.temperature_conditioning, 'zp_conditioning': args.zp_conditioning}
    cfg.update(vars(args.energy_config))
    cfg.update(over)
    kw = cfg.get('exp6_kwargs')
    if declare and cfg['energy_function'] == 'exp6':
        kw = {} if kw is None else (dict(vars(kw)) if hasattr(kw, '__dict__') else dict(kw))
        kw.setdefault('envelope', None)
        cfg['exp6_kwargs'] = kw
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


def _score(args, rows, zp, sg=14, **over):
    """The trainer's path for stored rows (train.py _score_prior_rows): latents off the rows, analyze_crystal_batch."""
    ef = _energy(args, space_groups=[sg], z_primes=[zp], **over)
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
        table = _smiles_table(tmp_path, {str(c.identifier): ACRIDINE_SMILES for c in acridine[zp]})
        ef, scored = _score(args, acridine[zp], zp, exp6_kwargs={'params': params, 'charges': 'mmff'},
                            exp6_smiles=table)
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
    # an explicit null envelope is compute_exp6_energy's own default: one energy, one identity
    assert exp6_settings({'params': 'w99', 'envelope': None}) == exp6_settings({'params': 'w99'})


def test_the_exp6_route_requires_a_declared_envelope_and_flags_a_sharp_cutoff(capsys, tmp_path):
    """Owner 2026-12-14: the cutoff switch is on unless a run is sharp by design. A config that leaves
    exp6_kwargs.envelope out is refused; an explicit null is accepted with a printed warning and the same problem
    hash as before the key existed; a width is quiet and its own problem."""
    args = _args(capsys)
    args.energy_function = 'exp6'
    table = _smiles_table(tmp_path, {'X': ACRIDINE_SMILES})
    with pytest.raises(ValueError, match='envelope is not set'):
        _energy(args, declare=False, exp6_kwargs={'params': 'fit', 'charges': 'mmff'}, exp6_smiles=table)
    capsys.readouterr()
    ef = _energy(args, exp6_kwargs={'params': 'fit', 'charges': 'mmff', 'envelope': None}, exp6_smiles=table)
    assert 'WARNING exp6 SHARP CUTOFF' in capsys.readouterr().out
    assert 'envelope' not in ef.exp6_kwargs and 'exp6_envelope' not in ef.analyze_kwargs
    ef = _energy(args, exp6_kwargs={'params': 'fit', 'charges': 'mmff', 'envelope': 1.0}, exp6_smiles=table)
    assert 'SHARP CUTOFF' not in capsys.readouterr().out
    assert ef.analyze_kwargs['exp6_envelope'] == 1.0

    args.energy_config.exp6_kwargs = {'params': 'fit', 'charges': 'mmff'}
    absent = utils.problem_hash(utils.get_problem_definition(args))
    args.energy_config.exp6_kwargs = {'params': 'fit', 'charges': 'mmff', 'envelope': None}
    assert utils.problem_hash(utils.get_problem_definition(args)) == absent   # live sharp runs resume unrenamed
    args.energy_config.exp6_kwargs = {'params': 'fit', 'charges': 'mmff', 'envelope': 1.0}
    assert utils.problem_hash(utils.get_problem_definition(args)) != absent


def test_a_store_files_recorded_envelope_is_read_per_shard():
    """store_file.recorded_exp6_envelopes, the set train.py _load_store_file compares with the run's envelope."""
    import store_file as SF
    shard = lambda kw: {'energy': {'target': 'exp6', 'exp6_kwargs': kw}}
    assert SF.recorded_exp6_envelopes({'record': {'shards': [shard({'params': 'fit'})] * 2}}) == {None}
    assert SF.recorded_exp6_envelopes({'record': {'shards': [shard({'envelope': 1.0}), shard({})]}}) == {1.0, None}
    assert SF.recorded_exp6_envelopes({'record': {'shards': [{}]}}) == set()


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

    table = _smiles_table(tmp_path, {'X': ACRIDINE_SMILES})
    run = NP.identity(args, _energy(args, exp6_smiles=table))
    assert run['energy_function'] == 'exp6'
    assert run['analyze_kwargs']['exp6_params'] == path and run['analyze_kwargs']['exp6_charges'] == 'mmff'
    fit = NP.identity(args, _energy(args, exp6_kwargs={'params': 'fit', 'charges': 'mmff'}, exp6_smiles=table))
    assert NP.identity_mismatch(fit, run)   # a prior scored under FIT does not load under the tuned set


def _azide_crystals(identifier='AZIDE', n=3):
    """n sg 2 crystals of the azide [N-]=[N+]=Nc1ccon1 (an MMFF-relaxed RDKit conformer), differing in cell and pose."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(AZIDE))
    AllChem.EmbedMolecule(m, randomSeed=7)
    AllChem.MMFFOptimizeMolecule(m)
    pos = torch.tensor(m.GetConformer().GetPositions(), dtype=torch.float32)
    mol = MolData(z=torch.tensor([a.GetAtomicNum() for a in m.GetAtoms()]), pos=pos - pos.mean(0),
                  x=torch.zeros((m.GetNumAtoms(), 1)), identifier=identifier,
                  z_prime=torch.tensor(1, dtype=torch.long), do_mol_analysis=True)
    return [MolCrystalData(molecule=mol.clone(), sg_ind=2, z_prime=torch.tensor(1),
                           cell_lengths=torch.tensor([6.5, 7.0, 7.5]) + 0.3 * i,
                           cell_angles=torch.full((3,), torch.pi / 2), aunit_centroid=torch.full((3,), 0.25),
                           aunit_orientation=torch.tensor([0.3, 0.5, 1.0 + 0.4 * i]),
                           aunit_handedness=torch.tensor([1.0]), identifier=identifier, max_z_prime=1)
            for i in range(n)]


def test_a_charged_molecule_is_scored_with_its_smiles_charges(capsys, tmp_path):
    args = _args(capsys)
    args.energy_function = 'exp6'
    over = dict(sg=2, exp6_kwargs={'params': 'fit', 'charges': 'mmff'},
                exp6_smiles=_smiles_table(tmp_path, {'AZIDE': AZIDE}))
    rows = _azide_crystals()
    ef, scored = _score(args, rows, 1, **over)
    assert 'smiles' not in scored.keys()   # the SMILES ride on the batch for the analyze call only
    got = scored.mol_energy.reshape(-1).double()
    cell = _strip(scored)
    cell.smiles = [AZIDE] * len(rows)
    ref = ff.crystal_exp6_energy(cell, 'fit', charges='mmff', form='exp6', cutoff=10, std_orientation=False)
    torch.testing.assert_close(got, ref.double(), rtol=1e-5, atol=1e-3)
    geometry = ff.crystal_exp6_energy(_strip(scored), 'fit', charges='mmff', form='exp6', cutoff=10,
                                      std_orientation=False)
    assert (got - geometry.double()).abs().max() > 1.0   # kJ/mol: the geometry route is a different energy here

    # a buffer or store row keeps mol_id only: scored by the registry init_identifiers installs
    ef.check_exp6_smiles([collate_data_list(rows, max_z_prime=1)])
    ef.set_exp6_registry({'AZIDE': 0})
    batch = collate_data_list([c.clone() for c in rows], max_z_prime=1)
    delattr(batch, 'identifier')
    batch.mol_id = torch.zeros(len(rows), dtype=torch.long)
    _, by_id = ef.analyze_crystal_batch(batch.latent_params(gauge_fix_free_axes=True), batch,
                                        torch.full((len(rows),), 2.5), return_batch=True)
    torch.testing.assert_close(by_id.mol_energy.reshape(-1).double(), got)


def test_a_condition_without_usable_smiles_is_refused_at_init(capsys, tmp_path):
    args = _args(capsys)
    with pytest.raises(ValueError, match='exp6_smiles'):   # an inert key on another route
        _energy(args, exp6_smiles=_smiles_table(tmp_path, {'AZIDE': AZIDE}))
    args.energy_function = 'exp6'
    with pytest.raises(ValueError, match='exp6_smiles is null'):   # no geometry fallback: the table is required
        _energy(args, exp6_kwargs={'params': 'fit', 'charges': 'mmff'})

    def trainer(table):
        """init_identifiers over a training file (AZIDE) and a held-out one (ODD) on the exp6 route."""
        m = Modeller.__new__(Modeller)
        m.args = args
        m.energy_function = _energy(args, space_groups=[2], z_primes=[1], exp6_smiles=_smiles_table(tmp_path, table),
                                    exp6_kwargs={'params': 'fit', 'charges': 'mmff'})
        m.mol_dataset = m.prior_dataset = SimpleNamespace(batch=collate_data_list(_azide_crystals(), max_z_prime=1))
        m.test_mol_dataset = SimpleNamespace(batch=collate_data_list(_azide_crystals('ODD', 1), max_z_prime=1))
        return m

    with pytest.raises(ValueError, match='2 condition molecule') as err:
        trainer({'AZIDE': ACRIDINE_SMILES}).init_identifiers()   # ODD: no SMILES; AZIDE: not its geometry's graph
    assert 'ODD: no SMILES in the table' in str(err.value)
    assert 'AZIDE' in str(err.value) and 'does not match the bond graph' in str(err.value)

    m = trainer({'AZIDE': AZIDE, 'ODD': AZIDE})
    m.init_identifiers()
    assert m.energy_function._exp6_smiles_of_mol_id == [AZIDE, AZIDE]


def test_the_smiles_table_renames_nothing(capsys, tmp_path):
    args = _args(capsys)
    args.energy_function = 'exp6'
    args.prior_path = str(_smiles_table(tmp_path, {'A': AZIDE}))   # any file: the scan identity reads its bytes
    before = (utils.problem_hash(utils.get_problem_definition(args)),
              prior_scan_cache.scan_identity(args, 10, 1.0))
    args.energy_config.exp6_smiles = 'D:/elsewhere/pool8_mols.tsv'
    assert (utils.problem_hash(utils.get_problem_definition(args)),
            prior_scan_cache.scan_identity(args, 10, 1.0)) == before
