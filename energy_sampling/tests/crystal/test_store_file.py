"""Store files (store_file.py): the converter from a search's prior nets (data_processing/net_to_store.py) and the
trainer's load of them (train.py::Modeller._store_file_templates, ._load_store_file).

What each test would catch:
  * the coarsening keeping rows closer than its radius, or letting one condition's rows suppress another's;
  * a stored chart point that does not map back to the net row's identity description, a row routed to the wrong split,
    or a molecule missing from the split table (or with another SMILES there) converted silently;
  * the stored energy, packing and log reference of a row not being what the trainer's own exp6 route scores for the
    crystal it builds from the stored chart point on the stored molecule (frame, handedness, chart or charges drift),
    or log R rebuilt from the stored terms differing from the live log R;
  * two shards of one molecule in different frames merged silently;
  * the loader's seed rows differing from the file's rows, or a file whose energies do not re-score passing the load.

The real-data tests read a local pool8x6_dec03 net file (skipped when absent) cut to two molecules. CPU only.

    python -m pytest -q tests/crystal/test_store_file.py
"""
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import noised_prior as NP
import store_file as SF
import utils
from data_processing import net_to_store as NS
from energies.molecular_crystal import MolecularCrystal
from train import Modeller

pytestmark = pytest.mark.fast

CANONICAL = Path(__file__).resolve().parents[2] / 'configs' / 'mk_dev.yaml'
NET = Path('D:/crystal_datasets/conditional/pool8x6_dec03_pull/net02/sg14/pool8x6sg14_c0_net.pt')
ROWS_PER_CONDITION = 60


def _row(a):
    return [a, 10.0, 12.0, math.pi / 2, 1.8, math.pi / 2, 0.2, 0.25, 0.1, 0.3, 0.2, 0.1]


def test_coarsen_keeps_a_radius_net_within_each_condition():
    x = torch.tensor([_row(8.0 + 0.1 * i) for i in range(11)] * 2, dtype=torch.float32)
    cond = torch.tensor([0] * 11 + [1] * 11)
    E = torch.cat([torch.arange(11.0), torch.arange(11.0)])
    keys = [('A', 14, 1), ('B', 14, 1)]
    kept = NS.coarsen(x, cond, E, keys, torch.tensor([2.0, 2.0], dtype=torch.float64), 0.35)
    # lengths enter the identity metric in Angstrom: 8.0, 8.4, 8.8 survive in each condition, the rest lie within 0.35
    assert kept.tolist() == [0, 4, 8, 11, 15, 19]


def _tiny_net(tmp_path):
    if not NET.exists():
        pytest.skip(f'{NET} absent')
    net = torch.load(NET, weights_only=False)
    cond = net['condition'].long()
    pick = [int(c) for c in torch.unique(cond)[:2]]
    rows = torch.cat([torch.nonzero(cond == c).flatten()[:ROWS_PER_CONDITION] for c in pick])
    keys = [net['keys'][c] for c in pick]
    remap = torch.full((len(net['keys']),), -1, dtype=torch.long)
    remap[torch.tensor(pick)] = torch.arange(2)
    ids = {k[0] for k in keys}
    out = dict(net, keys=keys, molecules=[m for m in net['molecules'] if m.identifier in ids],
               condition=remap[cond[rows]].to(torch.int32))
    for k in ('x', 'hand', 'f_kT', 'E', 'E_min', 'group', 'start_index', 'stage', 'step'):
        out[k] = net[k][rows]
    path = tmp_path / 'tiny_net.pt'
    torch.save(out, path)
    mols = {m.identifier: m for m in out['molecules']}
    split = {keys[0][0]: ('train', str(mols[keys[0][0]].smiles)), keys[1][0]: ('heldout_random', str(mols[keys[1][0]].smiles))}
    table = tmp_path / 'split.tsv'
    table.write_text('key\tsmiles\tsplit\n' + ''.join(f'{k}\t{s}\t{lab}\n' for k, (lab, s) in split.items()))
    return path, out, split, table


def test_shard_routes_by_split_and_stores_the_net_rows_chart_points(tmp_path):
    path, net, split, _ = _tiny_net(tmp_path)
    parts, rec = NS.shard(str(path), split, radius=None, window_kT=1e9)
    train, held = parts['train'], parts['heldout']
    assert {k[0] for k in train['keys']} == {net['keys'][0][0]}
    assert {k[0] for k in held['keys']} == {net['keys'][1][0]}
    assert train['E'].numel() + held['E'].numel() == net['E'].numel() == rec['rows_out']
    # without coarsening, a part holds its condition's net rows in order: the chart point maps back to each one
    for part, c in ((train, 0), (held, 1)):
        rows = torch.nonzero(net['condition'] == c).flatten()
        sg = SF.key_space_groups(part)[part['condition'].long()]
        p, h, _ = SF.chart_params(part['s'], sg, SF.key_radius(part)[part['condition'].long()])
        assert bool((h == 1).all())
        assert float((p.double() - net['x'][rows].double()).abs().max()) < 1e-4
        assert torch.equal(part['E'], net['E'][rows])
    assert SF.file_bytes_per_row() == 68


def test_shard_refuses_a_molecule_off_the_split_table_or_with_another_smiles(tmp_path):
    path, net, split, _ = _tiny_net(tmp_path)
    first = net['keys'][0][0]
    with pytest.raises(ValueError, match='not in the split table'):
        NS.shard(str(path), {k: v for k, v in split.items() if k != first})
    with pytest.raises(ValueError, match='another SMILES'):
        NS.shard(str(path), dict(split, **{first: ('train', 'C')}))


def test_concat_merges_one_molecule_and_refuses_another_frame(tmp_path):
    path, net, split, _ = _tiny_net(tmp_path)
    parts, _ = NS.shard(str(path), split, radius=None, window_kT=1e9)
    both = NS.concat([parts['train'], parts['train']])
    assert len(both['keys']) == len(parts['train']['keys']) and len(both['molecules']) == 1
    assert both['E'].numel() == 2 * parts['train']['E'].numel()
    moved = dict(parts['train'], molecules=[m.clone() for m in parts['train']['molecules']])
    moved['molecules'][0].pos = moved['molecules'][0].pos + 0.01
    with pytest.raises(ValueError, match='another frame'):
        NS.concat([parts['train'], moved])


def _args(capsys, table, prior_path, space_groups=(14,)):
    a = utils.get_train_args(['--config', str(CANONICAL)])
    capsys.readouterr()
    a.energy_function = 'exp6'
    a.space_groups, a.z_primes = list(space_groups), [1]
    a.energy_config.crystal_coordinates = 'fd'
    a.energy_config.exp6_smiles = str(table)
    kw = a.energy_config.exp6_kwargs
    kw = {} if kw is None else (dict(vars(kw)) if hasattr(kw, '__dict__') else dict(kw))
    a.energy_config.exp6_kwargs = dict(kw, envelope=None)   # the tiny net is scored with a sharp cutoff
    a.energy_config.temperature = 2.5
    a.prior_path = str(prior_path)
    a.eval_num_samples, a.seed = 4, 0
    a.buffers.store.enabled, a.buffers.store.ram_gb = True, 1
    np_ = a.noised_prior
    np_.train_kinds, np_.live_kernel, np_.live_log_range = ['anchor'], 'physical', [-2.0, -0.375]
    np_.check_rows, np_.window_kT, np_.train_molecules = 16, 10.0, None
    return a


def _energy(args):
    cfg = {'device': 'cpu', 'energy_function': args.energy_function, 'mlip_path': None,
           'space_groups': args.space_groups, 'z_primes': args.z_primes, 'sg_conditioning': args.sg_conditioning,
           'temperature_conditioning': False, 'zp_conditioning': args.zp_conditioning}
    cfg.update(vars(args.energy_config))
    return MolecularCrystal(**cfg)


def _modeller(args):
    m = Modeller.__new__(Modeller)
    m.args, m.device, m.run_name, m._row_store_state = args, 'cpu', 'test_store_file', None
    m.energy_function = _energy(args)
    return m


def _store(tmp_path):
    path, net, split, table = _tiny_net(tmp_path)
    parts, _ = NS.shard(str(path), split, radius=None, window_kT=1e9)
    store = tmp_path / 'store_train.pt'
    torch.save(parts['train'], store)
    return store, table, parts['train']


def test_stored_energy_and_terms_are_the_trainers_exp6_score(tmp_path, capsys):
    store, table, part = _store(tmp_path)
    args = _args(capsys, table, store)
    ef = _energy(args)
    rows = torch.arange(0, part['E'].numel(), 5)
    c = part['condition'][rows].long()
    x = SF.pack(ef.fd_layout, part['s'][rows], SF.key_space_groups(part)[c])
    mol = SF.condition_templates(part).subsample_new_batch(c)
    with ef.allow_unreferenced():
        energy, b = ef.analyze_crystal_batch(x, mol, 2.5 * torch.ones(rows.numel()), return_batch=True)
    assert float((b.mol_energy.double() - part['E'][rows].double()).abs().max()) < 1e-2
    terms = SF.row_terms(ef, part['E'][rows], part['packing'][rows], part['log_ref'][rows],
                         SF.key_mol_volume(part)[c])
    assert float((ef.store_terms_from(b) - terms).abs().max()) < 1e-4
    lr = ef.log_r_from_terms(part['E'][rows], terms, math.log10(2.5)).double()
    assert float((-energy.double() / 2.5 - lr).abs().max()) < 1e-3


def test_loader_seeds_the_file_rows_and_refuses_a_file_that_does_not_rescore(tmp_path, capsys):
    store, table, part = _store(tmp_path)
    m = _modeller(_args(capsys, table, store))
    data = SF.load(str(store))
    assert data is not None
    m._store_file_templates(data)
    energy, panel = m._load_store_file(data)
    load = m._store_load
    n = part['E'].numel()
    # the panel is cut by the eval lists' rule (eval_panels.panel_rows; tests/infra/test_eval_panels.py), at most 16
    assert load['rows'].numel() == n and 0 < int(panel.num_graphs) <= min(n, 16)
    sg = SF.key_space_groups(part)[part['condition'].long()]
    assert torch.equal(load['x'], SF.pack(m.energy_function.fd_layout, part['s'], sg))
    assert torch.equal(load['E'], part['E']) and bool((load['kinds'] == NP.KIND_ANCHOR).all())
    assert bool(torch.isfinite(energy).all()) and energy.numel() == n

    bad = dict(part, E=part['E'] + 1.0)
    torch.save(bad, tmp_path / 'bad.pt')
    m2 = _modeller(_args(capsys, table, tmp_path / 'bad.pt'))
    data2 = SF.load(str(tmp_path / 'bad.pt'))
    m2._store_file_templates(data2)
    with pytest.raises(ValueError, match='miss their stored values'):
        m2._load_store_file(data2)

    # a file whose shards record another exp-6 cutoff switch than the run's: the switch moves E by ~0.03 kT, under
    # the rescore bar above, so the recorded settings are compared
    other = dict(part, record={'shards': [{'energy': {'target': 'exp6', 'exp6_kwargs': {'envelope': 1.0}}}]})
    torch.save(other, tmp_path / 'other.pt')
    m3 = _modeller(_args(capsys, table, tmp_path / 'other.pt'))
    data3 = SF.load(str(tmp_path / 'other.pt'))
    m3._store_file_templates(data3)
    with pytest.raises(ValueError, match='cutoff switch'):
        m3._load_store_file(data3)


def test_loader_keeps_only_the_runs_space_groups(tmp_path, capsys):
    store, table, part = _store(tmp_path)
    m = _modeller(_args(capsys, table, store, space_groups=(2,)))
    with pytest.raises(ValueError, match='no condition in this run'):
        m._store_file_templates(SF.load(str(store)))


def test_a_row_on_a_chart_face_reads_the_live_open_box_log_reference(tmp_path, capsys):
    """A stored point within FD_OPEN_EPS of a chart face (net_to_store stored the unclamped point's log reference)
    reads, through open_box_log_ref, the log reference a live score of the same point gives: the live chart clamps
    into the open box first (store_dec04: one P2_1/c row at beta 90.0001 deg was 3.14 nats off)."""
    store, table, part = _store(tmp_path)
    ef = _energy(_args(capsys, table, store))
    c = part['condition'].long()
    sg_all, radius_all = SF.key_space_groups(part)[c], SF.key_radius(part)[c]
    r = 0
    from energies.molecular_crystal import FD_OPEN_EPS
    for j in range(SF.CHART_WIDTH):                # a chart row whose face moves the log reference
        s = part['s'].clone()
        s[r, j] = -0.99999994                      # float32: inside FD_OPEN_EPS of the face at -1
        _, _, unclamped = SF.chart_params(s[r:r + 1], sg_all[r:r + 1], radius_all[r:r + 1])
        _, _, clamped = SF.chart_params(s[r:r + 1].double().clamp(-1 + FD_OPEN_EPS, 1 - FD_OPEN_EPS),
                                        sg_all[r:r + 1], radius_all[r:r + 1])
        if abs(float(unclamped[0] - clamped[0])) > 0.1:
            break
    else:
        pytest.skip('no chart row of this condition moves the log reference at its face')
    log_ref = part['log_ref'].clone()
    log_ref[r] = unclamped.float()[0]              # what net_to_store.chart_points stores
    face = dict(part, s=s, log_ref=log_ref)
    lr, n_face = SF.open_box_log_ref(face, torch.arange(s.shape[0]), sg_all, radius_all)
    assert n_face == 1
    assert torch.equal(lr[1:], log_ref[1:])        # rows inside the open box keep their stored value
    x = SF.pack(ef.fd_layout, s[r:r + 1], sg_all[r:r + 1])
    mol = SF.condition_templates(part).subsample_new_batch(c[r:r + 1])
    with ef.allow_unreferenced():
        _, b = ef.analyze_crystal_batch(x, mol, 2.5 * torch.ones(1), return_batch=True)
    live = ef.store_terms_from(b)[0, 3]
    assert abs(float(lr[r]) - float(live)) < 1e-3
    assert abs(float(unclamped[0]) - float(live)) > 0.1   # the stored unclamped value was off


def test_test_crystals_are_read_from_a_heldout_store_file_by_split(tmp_path, capsys):
    """cfg:test_crystals_path: the held-out molecules' rows, through the training store's read and load check, cut
    into the split's list (heldout_random -> test_random), restricted to the test_molecules_path molecules."""
    path, net, split, table = _tiny_net(tmp_path)
    parts, _ = NS.shard(str(path), split, radius=None, window_kT=1e9)
    store, held = tmp_path / 'store_train.pt', tmp_path / 'store_heldout.pt'
    torch.save(parts['train'], store)
    torch.save(parts['heldout'], held)
    args = _args(capsys, table, store)
    args.test_crystals_path = str(held)
    m = _modeller(args)
    data = SF.load(str(store))
    m._store_file_templates(data)
    m._load_store_file(data)
    ident = str(parts['heldout']['keys'][0][0])
    m.test_mol_dataset = SimpleNamespace(batch=SimpleNamespace(identifier=[ident]))
    m._load_test_crystals()
    assert set(m.test_crystal_batches) == {'test_random'}
    b = m.test_crystal_batches['test_random']
    assert 0 < int(b.num_graphs) <= 16 and set(map(str, b.identifier)) == {ident}
    m.test_mol_dataset = SimpleNamespace(batch=SimpleNamespace(identifier=['not_a_test_molecule']))
    with pytest.raises(ValueError, match='no condition of a test_molecules_path molecule'):
        m._load_test_crystals()
    m.test_mol_dataset = None
    with pytest.raises(ValueError, match='needs test_molecules_path'):
        m._load_test_crystals()
