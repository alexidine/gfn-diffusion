"""P1 rows (p1_rows.py): the row layout, the loader from store files (store_to_p1), the writer from P1 crystals
(rows_from_crystals) and the builder back to crystals (crystals_from_rows).

What each test would catch:
  * a P1 box from the loader that is not the crystal of its stored chart point: its energy per molecule differs from
    the Z' = 1 crystal the trainer builds from the same chart point on the same molecule (store_file.crystal_rows),
    for any box lattice, in any of three space groups;
  * the stored energy, source row or box index not carried onto the P1 rows, or a space group whose primitive cell
    does not divide N let through instead of being counted out;
  * box draws that are not reproducible with a seeded generator, or not uniform over the a(k) box lattices;
  * a P1 crystal that does not survive rows_from_crystals -> crystals_from_rows (cell, energy), or a file that does
    not survive save -> load;
  * the bytes per row drifting from the layout.

CPU only. Crystals: MXtalTools tests/datasets/mini_acridine.pt and mini_new_csd.pt (skipped when absent).

    python -m pytest -q tests/crystal/test_p1_rows.py
"""
from pathlib import Path

import pytest
import torch

import p1_rows as P1
import store_file as SF

pytestmark = pytest.mark.fast

MXT_TESTS = None
try:
    from mxtaltools.crystal_building import p1_expansion as _PE
    MXT_TESTS = Path(_PE.__file__).resolve().parents[2] / 'tests' / 'datasets'
except ImportError:
    pass
DROP = ['mace', 'mace_pot', 'mace_gas_pot', 'elj', 'lj', 'reduction_en', 'rdf', 'fingerprint', 'rdf_bins']


def _crystals(name, sg, n):
    path = None if MXT_TESTS is None else MXT_TESTS / name
    if path is None or not path.exists():
        pytest.skip(f'{name} not present')
    torch.set_num_threads(2)
    data = torch.load(path, weights_only=False)
    out = []
    for c in data:
        if int(c.sg_ind) == sg and int(c.z_prime) == 1:
            c = c.clone()
            for k in DROP:
                if k in c.keys():
                    delattr(c, k)
            out.append(c)
        if len(out) == n:
            break
    return out


def _store(crystals):
    """A store file of one chart row per crystal (each its own condition), E = the eLJ energy per molecule of the
    crystal the trainer builds from the chart point (std_orientation False). The chart reads each crystal's cell and
    pose in the standard setting on the molecule's stored frame, which need not be the source crystal: the stored
    chart point defines the crystal every check here compares against."""
    from data_processing import net_to_store as NS
    from mxtaltools.crystal_building.zp_doubling import _molecule_of
    mols, keys, x, sg, radius = [], [], [], [], []
    for i, c in enumerate(crystals):
        m = _molecule_of(c)
        m.identifier = f'mol{i}'
        mols.append(m)
        keys.append((f'mol{i}', int(c.sg_ind), 1))
        x.append(torch.cat([c.cell_lengths.reshape(-1), c.cell_angles.reshape(-1), c.aunit_centroid.reshape(-1)[:3],
                            c.aunit_orientation.reshape(-1)[:3]]))
        sg.append(int(c.sg_ind))
        radius.append(float(m.radius))
    x, sg, radius = torch.stack(x).double(), torch.tensor(sg), torch.tensor(radius, dtype=torch.float64)
    s, ok, log_ref, params, _ = NS.chart_points(x, sg, radius)
    assert bool(ok.all())
    n = len(crystals)
    data = dict(format=SF.FORMAT, keys=keys, molecules=mols, mol_of_key=torch.arange(n, dtype=torch.int32),
                E_min=torch.zeros(n), split=['train'] * n, condition=torch.arange(n, dtype=torch.int32), s=s,
                E=torch.zeros(n), packing=torch.ones(n), log_ref=log_ref, group=torch.full((n,), -1, dtype=torch.int32),
                record={})
    with torch.no_grad():
        ref = SF.crystal_rows(mols, sg.tolist(), params, [k[0] for k in keys])
        data['E'] = ref.analyze(['elj'], cutoff=10.0, std_orientation=False)['elj'].float().reshape(-1)
    return data


NETS = Path('D:/crystal_datasets/conditional/pool8x6_dec03_pull/net02')
EXP6_PARAMS = Path(__file__).resolve().parents[2] / 'energies' / 'exp6_params' / 'tuned_v2.json'


def _real_store(sg, n_conditions=2, rows_per_condition=3):
    """A store of real exp-6 search rows (tuned_v2, MMFF charges from SMILES): the first rows of the first conditions
    of a local pool8x6_dec03 net file, through data_processing/net_to_store.py::shard (skipped when absent)."""
    from data_processing import net_to_store as NS
    files = sorted((NETS / f'sg{sg}').glob('*_net.pt'))
    if not files:
        pytest.skip(f'no net file under {NETS / f"sg{sg}"}')
    net = torch.load(files[0], weights_only=False)
    cond = net['condition'].long()
    pick = [int(c) for c in torch.unique(cond)[:n_conditions]]
    rows = torch.cat([torch.nonzero(cond == c).flatten()[:rows_per_condition] for c in pick])
    remap = torch.full((len(net['keys']),), -1, dtype=torch.long)
    remap[torch.tensor(pick)] = torch.arange(len(pick))
    keys = [net['keys'][c] for c in pick]
    ids = {k[0] for k in keys}
    tiny = dict(net, keys=keys, molecules=[m for m in net['molecules'] if m.identifier in ids],
                condition=remap[cond[rows]].to(torch.int32))
    for k in ('x', 'hand', 'f_kT', 'E', 'E_min', 'group', 'start_index', 'stage', 'step'):
        if k in net:
            tiny[k] = net[k][rows]
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'net.pt'
        torch.save(tiny, path)
        split = {m.identifier: ('train', str(m.smiles)) for m in tiny['molecules']}
        parts, _ = NS.shard(str(path), split, radius=None, window_kT=1e9)
    return parts['train']


@pytest.mark.parametrize('sg, N, boxes', [(14, 8, 'all'), (2, 8, 'random'), (61, 8, 'all')])
def test_real_exp6_rows_score_their_stored_energy_in_p1_boxes(sg, N, boxes):
    """The trainer's exp6 currency: stored search energies (tuned_v2, kJ/mol per molecule) against the exp6 energy of
    the P1 boxes, built in the trainer's frame (std_orientation False) with each molecule's SMILES for the charges."""
    if not EXP6_PARAMS.exists():
        pytest.skip(f'{EXP6_PARAMS} absent')
    data = _real_store(sg)
    p1 = P1.store_to_p1(data, N, boxes=boxes, generator=torch.Generator().manual_seed(0))
    b = P1.crystals_from_rows(p1)
    smiles = {m.identifier: str(m.smiles) for m in data['molecules']}
    b.smiles = ['|'.join([smiles[p1['keys'][int(c)][0]]] * N) for c in p1['condition'].tolist()]
    with torch.no_grad():
        e = b.analyze(['exp6'], cutoff=10, supercell_size=10, std_orientation=False,
                      exp6_params=str(EXP6_PARAMS), exp6_charges='mmff')['exp6'].double()
    assert torch.allclose(e, p1['E'].double(), atol=2e-2), (sg, (e - p1['E'].double()).abs().max(), e, p1['E'])


@pytest.mark.parametrize('mirror', [False, True])
def test_frame_conversion_keeps_the_crystal(mirror):
    """store rows (trainer's frame) re-posed for MXtalTools' default frame and back: same energy per molecule in
    each frame, same poses after the round trip. mirror=True stores each molecule's mirror image, so its principal
    frame has the other handedness and the conversion flips hands."""
    crystals = _crystals('mini_new_csd.pt', 14, 2)
    data = _store(crystals)
    if mirror:
        data = dict(data, molecules=[P1.mirrored(m) for m in data['molecules']])
        for m, m0 in zip(data['molecules'], _store(crystals)['molecules']):
            m.identifier = m0.identifier
    p1 = P1.store_to_p1(data, 8, boxes='all')
    std = P1.convert_frame(p1, True)
    assert std['std_orientation'] and not p1['std_orientation']
    dets = torch.stack([torch.linalg.det(f) for f in P1.principal_frames(data['molecules']).values()])
    with torch.no_grad():
        e0 = P1.crystals_from_rows(p1).analyze(['elj'], cutoff=10.0, std_orientation=False)['elj']
        e1 = P1.crystals_from_rows(std).analyze(['elj'], cutoff=10.0, std_orientation=True)['elj']
    assert torch.allclose(e0, e1, rtol=1e-4, atol=1e-3), (e0, e1)
    flipped = bool((std['hand'] != p1['hand']).any())
    assert flipped == bool((dets < 0).any()), (dets, flipped)
    back = P1.convert_frame(std, False)
    assert torch.equal(back['hand'], p1['hand'])
    R0 = torch.as_tensor(p1['rotvec']).double()
    R1 = torch.as_tensor(back['rotvec']).double()
    assert torch.allclose(R0, R1, atol=1e-4), (R0 - R1).abs().max()


def test_bytes_per_row():
    # cell 24 + N (centroid 12 + rotvec 12 + hand 1) + condition 4 + E 4 + source 8 + box 2
    assert P1.bytes_per_row(8) == 24 + 8 * 25 + 4 + 4 + 8 + 2 == 242


@pytest.mark.parametrize('name, sg, N', [('mini_acridine.pt', 14, 8), ('mini_new_csd.pt', 2, 4),
                                         ('mini_new_csd.pt', 15, 8)])
def test_every_box_of_a_stored_row_scores_its_stored_energy(name, sg, N):
    data = _store(_crystals(name, sg, 2))
    p1 = P1.store_to_p1(data, N, boxes='all')
    from mxtaltools.crystal_building.p1_expansion import n_box_lattices, primitive_content
    from mxtaltools.constants.space_group_info import SYM_OPS
    nb = n_box_lattices(N // primitive_content(SYM_OPS[sg])[0])
    assert p1['cell'].shape[0] == 2 * nb and p1['n_molecules'] == N
    assert p1['source'].tolist() == [0] * nb + [1] * nb and p1['box'].tolist() == list(range(nb)) * 2
    assert torch.equal(p1['E'], data['E'][p1['source']])
    with torch.no_grad():
        e = P1.crystals_from_rows(p1).analyze(['elj'], cutoff=10.0, std_orientation=False)['elj'].double() / N
    assert torch.allclose(e, p1['E'].double(), rtol=1e-3, atol=1e-2), (e, p1['E'])


def test_a_group_whose_cell_does_not_divide_n_is_counted_out():
    data = _store(_crystals('mini_new_csd.pt', 2, 1) + _crystals('mini_new_csd.pt', 14, 1))
    p1 = P1.store_to_p1(data, 2, boxes='all')  # P-1 (2 per cell) fits; P2_1/c (4) does not
    assert p1['record']['skipped_rows_by_sg'] == {14: 1}
    assert set(p1['source'].tolist()) == {0} and p1['box'].tolist() == [0]


def test_random_boxes_are_seeded_and_uniform():
    data = _store(_crystals('mini_new_csd.pt', 2, 1))
    rows = torch.zeros(1400, dtype=torch.long)
    a = P1.store_to_p1(data, 4, rows=rows, generator=torch.Generator().manual_seed(3))
    b = P1.store_to_p1(data, 4, rows=rows, generator=torch.Generator().manual_seed(3))
    assert torch.equal(a['box'], b['box']) and torch.equal(a['cell'], b['cell'])
    counts = torch.bincount(a['box'].long(), minlength=7)
    assert int(counts.min()) > 140 and int(counts.max()) < 260, counts  # 200 expected per box


def test_every_box_is_assigned_to_its_own_crystal():
    crystals = _crystals('mini_new_csd.pt', 2, 2)
    data = _store(crystals)
    p1 = P1.store_to_p1(data, 4, boxes='all')
    import store_file as SF_
    params, _, _ = SF_.chart_params(data['s'], SF_.key_space_groups(data), SF_.key_radius(data))
    refs = SF_.crystal_rows(data['molecules'], [2, 2], params, ['mol0', 'mol1']).batch_to_list()
    idx, dist = P1.assign(p1, refs, cut=0.05, reference_std_orientation=False)
    assert torch.equal(idx, p1['source']), (idx, dist)
    assert float(dist.max()) < 1e-3


def test_assign_compares_within_each_molecule():
    """three molecules in one P1 file: every row lands on its own source crystal; rows of a molecule with no
    reference get -1; fingerprints of mixed molecules are refused (envwise channels are per molecule)."""
    crystals = _crystals('mini_new_csd.pt', 2, 2) + _crystals('mini_new_csd.pt', 14, 1)
    data = _store(crystals)
    p1 = P1.store_to_p1(data, 4, boxes='all')
    params, _, _ = SF.chart_params(data['s'], SF.key_space_groups(data), SF.key_radius(data))
    refs = SF.crystal_rows(data['molecules'], SF.key_space_groups(data).tolist(), params,
                           [k[0] for k in data['keys']]).batch_to_list()
    idx, dist = P1.assign(p1, refs, cut=0.05, reference_std_orientation=False)
    assert torch.equal(idx, p1['source']) and float(dist.max()) < 1e-3
    idx2, dist2 = P1.assign(p1, refs[:2], cut=0.05, reference_std_orientation=False)
    missing = p1['source'] == 2
    assert bool((idx2[missing] == -1).all()) and bool(torch.isinf(dist2[missing]).all())
    assert torch.equal(idx2[~missing], p1['source'][~missing])
    with pytest.raises(ValueError, match='one molecule'):
        P1.rdfs(refs, False)


def test_templates_built_once_give_the_same_crystals():
    data = _store(_crystals('mini_new_csd.pt', 2, 2))
    p1 = P1.store_to_p1(data, 4, boxes='all')
    T = P1.P1Templates(p1)
    rows = torch.tensor([13, 0, 7, 7, 2])
    with torch.no_grad():
        e_built = P1.crystals_from_rows(p1, rows).analyze(['elj'], cutoff=10.0, std_orientation=False)['elj']
        e_tiled = P1.crystals_from_rows(p1, rows, templates=T).analyze(['elj'], cutoff=10.0,
                                                                         std_orientation=False)['elj']
    assert torch.equal(e_built, e_tiled)
    with pytest.raises(KeyError):
        P1.P1Templates(p1, keys=[0]).tile(torch.tensor([1]))


def test_writer_refuses_a_crystal_whose_units_differ():
    from mxtaltools.crystal_building.p1_expansion import expand_crystal
    p, _ = expand_crystal(_crystals('mini_new_csd.pt', 14, 1)[0], 8, box=0, check=False)
    bad = p.clone()
    pos = bad.pos.clone()
    pos[-1] += 0.5   # the last unit's last atom
    bad.pos = pos
    P1.rows_from_crystals([p])
    with pytest.raises(ValueError, match='not one molecule'):
        P1.rows_from_crystals([p, bad])


def test_count_weights_and_the_corrected_gap_sign():
    refs = _crystals('mini_new_csd.pt', 2, 1) + _crystals('mini_new_csd.pt', 14, 1)
    n = P1.count_weights(refs, 4)
    assert n.tolist() == pytest.approx([3.5, 0.5])
    # equal free energies: the box probabilities stand in the ratio of the count weights, and the gap is zero
    assert P1.count_corrected_gap(n / n.sum(), n, 4, 2.49).abs().max() < 1e-12
    # equal box probabilities: the P-1 crystal (7x the copies) is then 0.25 kT ln 7 LESS stable per molecule
    g = P1.count_corrected_gap(torch.tensor([0.5, 0.5]), n, 4, 1.0)
    assert float(g[1]) == pytest.approx(-0.25 * torch.log(torch.tensor(7.0)).item())


def test_p1_crystals_round_trip_through_rows_and_a_file(tmp_path):
    from mxtaltools.crystal_building.p1_expansion import expand_crystal
    parents = _crystals('mini_new_csd.pt', 15, 2)
    p1s = [expand_crystal(c, 8, box=b, check=False)[0] for c in parents for b in (0, 4)]
    for i, p in enumerate(p1s):
        p.identifier = f'xtal{i // 2}'
    rows = P1.rows_from_crystals(p1s, E=torch.arange(4.0))
    path = tmp_path / 'p1.pt'
    P1.save(rows, path)
    back = P1.load(path)
    assert back is not None and len(back['keys']) == 2 and back['box'].tolist() == [-1] * 4
    for k in ('cell', 'centroid', 'rotvec', 'hand', 'E'):
        assert torch.equal(back[k], rows[k])
    from mxtaltools.dataset_utils.utils import collate_data_list
    with torch.no_grad():
        e_src = collate_data_list([p.clone() for p in p1s], max_z_prime=8).analyze(['elj'], cutoff=10.0)['elj']
        e_back = P1.crystals_from_rows(back).analyze(['elj'], cutoff=10.0)['elj']
    cells = torch.stack([torch.cat([p.cell_lengths.reshape(-1), p.cell_angles.reshape(-1)]) for p in p1s])
    assert torch.allclose(back['cell'], cells, atol=1e-5)
    assert torch.allclose(e_back, e_src, rtol=1e-4, atol=1e-3), (e_src, e_back)
