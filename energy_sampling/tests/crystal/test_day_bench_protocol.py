"""Day-landscape benchmark pieces whose arithmetic the coverage numbers rest on (``eval/day_bench``).

Run from ``energy_sampling/``:

    python -m pytest -q tests/crystal/test_day_bench_protocol.py

What each test would catch:

  * a chiral landscape read from one CSV only (``_all.csv`` can hold the Sohncke rows alone), an id whose block sits in
    another CIF, or a corrected energy joined to the wrong id or made relative to the wrong lowest;
  * a centred cell left conventional (twice the molecules to relax) or reduced to a cell that is not a sublattice;
  * a van der Waals overlap that counts bonded atoms of one molecule, or misses a molecule touching its own image;
  * single linkage chaining three minima into one mode whose ends lie beyond the tolerance;
  * a mode the correction does not cover dropped from the window, or kept when FIT+DMA puts it outside;
  * a converged draw charged the full depth, or cumulative calls read off the wrong prefix of an order;
  * a reference restricted to a model's space groups that keeps another group or re-bases the window on the subset;
  * group shares that do not sum to one, CSD frequencies not renormalised over the subset, or level weights that are
    not the softmax of the head's logits.
"""
import math

import numpy as np
import pytest
from ase import Atoms

from eval.day_bench.day_landscape import in_window, landscape, primitive
from eval.day_bench.protocol_refine import overlap
from eval.day_bench.protocol_report import at_calls, draw_costs, mode_table, modes, representable


def _block(name):
    return f'data_{name}\n_cell_length_a 5\n'


def test_landscape_unions_every_csv_and_joins_corrections(tmp_path):
    d = tmp_path / 'abc'
    d.mkdir()
    head = 'id,spacegroup,density,energy,minimization_step,trial_number,minimization_time,metadata\n'
    (d / 'abc_all.csv').write_text(head + 'abc-1,19,1.2,-80.0,3,1,1.0,\n')  # Sohncke rows only
    (d / 'abc_racsg.csv').write_text(head + 'abc-2,14,1.2,-82.0,3,2,1.0,\nabc-3,2,1.2,-70.0,3,3,1.0,\n')
    (d / 'abc_sohncke.cif').write_text(_block('abc-1'))
    (d / 'abc_racsg.cif').write_text(_block('abc-2') + _block('abc-3'))
    corr = tmp_path / 'corrected.csv'
    corr.write_text('structure,zprime,energy,uncertainty,raw_energy,corrected_energy_kjmol,corrected_energy_eV\n'
                    'abc-1,4,0,0,0,-90.0,0\nabc-2,4,0,0,0,-85.0,0\n')
    rows = landscape(str(d), str(corr), 'abc')
    assert sorted(rows) == ['abc-1', 'abc-2', 'abc-3']
    assert rows['abc-1']['cif'].endswith('abc_sohncke.cif') and rows['abc-3']['cif'].endswith('abc_racsg.cif')
    assert rows['abc-2']['fitdma_rel'] == 0.0 and rows['abc-1']['fitdma_rel'] == pytest.approx(2.0)
    assert rows['abc-1']['corrected_rel'] == 0.0 and rows['abc-2']['corrected_rel'] == pytest.approx(5.0)
    assert rows['abc-3']['corrected'] is None and rows['abc-3']['corrected_rel'] is None
    assert in_window(rows['abc-1'], 3) and not in_window(rows['abc-3'], 10)
    assert in_window(rows['abc-3'], 12)  # FIT+DMA alone where there is no correction


def test_landscape_refuses_an_id_without_a_block(tmp_path):
    d = tmp_path / 'abc'
    d.mkdir()
    (d / 'abc.csv').write_text('id,spacegroup,density,energy\nabc-1,14,1.2,-80.0\n')
    (d / 'abc.cif').write_text(_block('abc-9'))
    with pytest.raises(AssertionError, match='no CIF block'):
        landscape(str(d))


def test_primitive_halves_a_c_centred_cell():
    rng = np.random.default_rng(0)
    frac = rng.random((5, 3)) * 0.4
    sym = ['C', 'N', 'O', 'C', 'H']
    conv = Atoms(sym + sym, scaled_positions=np.concatenate([frac, (frac + [0.5, 0.5, 0.0]) % 1]),
                 cell=[7.0, 9.0, 11.0], pbc=True)
    prim = primitive(conv)
    assert len(prim) == 5
    assert prim.get_volume() == pytest.approx(conv.get_volume() / 2, rel=1e-6)
    assert sorted(prim.get_chemical_symbols()) == sorted(sym)


def test_primitive_keeps_a_primitive_cell():
    rng = np.random.default_rng(1)
    atoms = Atoms('CNOCH', scaled_positions=rng.random((5, 3)), cell=[7.0, 8.0, 9.0], pbc=True)
    assert len(primitive(atoms)) == 5


def _labelled(symbols, pos, labels, cell):
    a = Atoms(symbols, positions=pos, cell=cell, pbc=True)
    a.arrays['bb_indices'] = np.array(labels)
    return a


def test_overlap_reads_intermolecular_heavy_pairs_only():
    # two C2 molecules (bond 1.5 A, ignored as intramolecular), 2.55 A apart between molecules: 2.55 / 3.4 = 0.75
    pos = [[0, 0, 0], [1.5, 0, 0], [0, 2.55, 0], [1.5, 2.55, 0]]
    a = _labelled('CCCC', pos, [0, 0, 1, 1], [20, 20, 20])
    assert overlap(a) == pytest.approx(0.75, abs=1e-6)
    # hydrogens never count: an H 1.0 A from the other molecule's C leaves the C-C ratio in charge
    b = _labelled('CCCCH', pos + [[0, 3.55, 0]], [0, 0, 1, 1, 0], [20, 20, 20])
    assert overlap(b) == pytest.approx(0.75, abs=1e-6)
    # far apart: capped at 1
    c = _labelled('CCCC', [[0, 0, 0], [1.5, 0, 0], [0, 6, 0], [1.5, 6, 0]], [0, 0, 1, 1], [20, 20, 20])
    assert overlap(c) == 1.0


def test_overlap_counts_a_molecule_touching_its_own_image():
    # one C2 molecule in a cell 2.0 A long along x: atom 1 sits 0.5 A from atom 0's image
    a = _labelled('CC', [[0, 0, 0], [1.5, 0, 0]], [0, 0], [2.0, 20, 20])
    assert overlap(a) == pytest.approx(0.5 / 3.4, abs=1e-6)


def test_modes_complete_linkage_does_not_chain():
    tol = 0.1
    D = np.array([[0.0, 0.08, 0.16], [0.08, 0.0, 0.08], [0.16, 0.08, 0.0]])
    lab = modes(D, tol)
    assert len(set(lab)) == 2  # single linkage would give one mode spanning 0.16
    for i in range(3):
        for j in range(3):
            if lab[i] == lab[j]:
                assert D[i, j] <= tol


def test_mode_table_window_uses_both_rankings():
    lab_of = np.array([0, 0, 1, 2, 3])
    z = dict(ref_fitdma_rel=np.array([0.0, 1.0, 5.0, 9.0, 3.0]),
             ref_corrected_rel=np.array([2.0, np.nan, 9.5, 1.0, np.nan]),
             ref_zprim=np.array([4, 4, 2, 8, 4]))
    mt = mode_table(z, lab_of, 8.0)
    assert mt['fitdma'].tolist() == [0.0, 5.0, 9.0, 3.0]
    assert mt['corrected'][0] == 2.0 and np.isnan(mt['corrected'][3])
    assert mt['in_window'].tolist() == [True, False, False, True]  # mode 1: corrected out; 2: FIT+DMA out
    assert mt['fitdma_only'].tolist() == [False, False, False, True]


def test_representable_by_cell_size():
    assert representable(np.array([2, 4, 8, 3]), {4}).tolist() == [True, True, False, False]
    assert representable(np.array([2, 4, 8, 3]), {6, 8}).tolist() == [True, True, True, True]


def test_draw_costs_and_calls_axis():
    rows = [dict(rebuilt='True', steps='5'), dict(rebuilt='True', steps='300'), dict(rebuilt='False', steps='')]
    cost = draw_costs(rows, [0, 10, 100])
    assert cost[0].tolist() == [0, 0, 0]
    assert cost[10].tolist() == [5, 10, 0]
    assert cost[100].tolist() == [5, 100, 0]
    # one order (1, 0, 2): calls 100, 105, 105; coverage after each draw 0.5, 1.0, 1.0
    cov = np.array([[0.5, 1.0, 1.0]])
    got = at_calls(cov, cost[100], [np.array([1, 0, 2])], np.array([50, 100, 104, 105, 1000]))
    assert got.tolist() == [[0.0, 0.5, 0.5, 1.0, 1.0]]


def test_allocate_by_largest_remainder():
    from eval.day_bench.protocol_random import allocate
    got = allocate({14: 0.5, 2: 0.3, 19: 0.2}, 7)  # exact 3.5, 2.1, 1.4
    assert sum(got.values()) == 7 and got == {14: 4, 2: 2, 19: 1}
    assert allocate({1: 1.0, 2: 1.0}, 1) == {1: 1}  # tie to the lower group
    assert sum(allocate({g: 1.0 / (g + 1) for g in range(26)}, 1000).values()) == 1000


def test_csd_plan_reads_the_committed_statistics():
    from eval.day_bench.protocol_random import DAY_GROUPS, parse_plan
    plan = dict(parse_plan('csd:1000', 'CHNOF_zp1'))
    assert sum(plan.values()) == 1000 and set(plan) <= set(DAY_GROUPS)
    assert max(plan, key=plan.get) == 14  # P2_1/c dominates Z' = 1 CSD structures


def test_select_restricts_groups_without_rebasing_the_window():
    from eval.day_bench.day_landscape import select
    row = lambda i, sg, rel: dict(id=i, sg=sg, fitdma=-80.0 + rel, fitdma_rel=rel, corrected_rel=None)
    rows = {r['id']: r for r in (row('a', 33, 0.0), row('b', 14, 3.0), row('c', 2, 9.0), row('d', 14, 12.0))}
    assert [r['id'] for r in select(rows, 10.0)] == ['a', 'b', 'c']
    # the window stays relative to the whole landscape's lowest (a, in group 33), not to the subset's
    assert [r['id'] for r in select(rows, 10.0, {2, 14})] == ['b', 'c']


def test_csd_frequencies_renormalise_over_a_subset():
    from eval.day_bench.protocol_random import csd_frequencies, parse_plan
    full, sub = csd_frequencies('CHNOF_zp1'), csd_frequencies('CHNOF_zp1', groups=[2, 14, 19, 61])
    assert set(sub) == {2, 14, 19, 61} and abs(sum(sub.values()) - 1) < 1e-12
    assert abs(sub[14] / sub[2] - full[14] / full[2]) < 1e-12
    assert dict(parse_plan('csd:100', 'CHNOF_zp1', [2, 14, 19, 61])).keys() <= {2, 14, 19, 61}
    with pytest.raises(ValueError):
        csd_frequencies('CHNOF_zp1', groups=[2, 3])


def test_group_shares():
    import torch
    from eval.day_bench.protocol_model import group_shares
    groups = [2, 14, 19, 61]
    assert group_shares('uniform', groups) == {g: 0.25 for g in groups}
    raw = torch.tensor([0.0, 1.0, 2.0, 3.0])
    csd = group_shares('csd', groups)
    assert abs(sum(csd.values()) - 1) < 1e-12
    # a molecule at the panel's mean levels gets the csd shares; one 2 nats above the mean in P-1 gets e^2 its odds
    mu = torch.tensor([25.8, 30.5, 34.5, 33.6])
    at_mean = group_shares('level', groups, logits=mu, panel_mean=mu)
    assert all(abs(at_mean[g] - csd[g]) < 1e-12 for g in groups)
    up = group_shares('level', groups, logits=mu + torch.tensor([2.0, 0, 0, 0]), panel_mean=mu)
    assert abs(up[2] / up[14] - math.exp(2) * csd[2] / csd[14]) < 1e-9
    with pytest.raises(ValueError):
        group_shares('level', groups, panel_mean=mu)
    with pytest.raises(ValueError):
        group_shares('level', groups, logits=raw)   # no panel


def test_reduced_cell_is_the_same_crystal_with_labels():
    from eval.day_bench.protocol_refine import reduced
    cell = np.array([[6.0, 0.0, 0.0], [4.0, 5.0, 0.0], [0.0, 0.0, 7.0]])  # gamma ~51 deg: not Niggli-reduced
    a = Atoms('C2', scaled_positions=[[0.1, 0.2, 0.3], [0.6, 0.4, 0.8]], cell=cell, pbc=True)
    a.arrays['bb_indices'] = np.array([0, 1])
    b = reduced(a)
    assert abs(b.cell.volume - a.cell.volume) < 1e-9 and list(b.arrays['bb_indices']) == [0, 1]
    # the reduction re-orients the cell, so compare what a rigid motion keeps: the shortest lattice vector and the
    # minimum-image distance between the two atoms
    def shortest(cell):
        return min(np.linalg.norm((np.array(n) - 1) @ np.asarray(cell)) for n in np.ndindex(3, 3, 3) if n != (1, 1, 1))
    assert abs(shortest(a.cell) - shortest(b.cell)) < 1e-9
    assert abs(a.get_distance(0, 1, mic=True) - b.get_distance(0, 1, mic=True)) < 1e-9
    assert not np.allclose(b.cell.cellpar(), a.cell.cellpar())


def test_run_bench_plan_orders_steps_and_needs_an_identity():
    import argparse
    from eval.day_bench.run_bench import plan
    a = argparse.Namespace(out_dir='o', refcode='IMAZOL', random=[40], model=['m=ck.pt,cfg.yaml,40,uniform'],
                           samples=['mcf=some/dir'], groups='2,14', landscapes='L', corrected=None, window=10.0,
                           report_window=8.0, depths='0,10,500', energy='exp6', f_tol=0.01, tolerance=0.09,
                           calibrate=False, level='15/20', seed=0, device='cpu', panel=None)
    steps = [(s, w) for s, w, _, _ in plan(a)]
    assert steps[:2] == [('reference', None), ('reference_refine', None)]
    assert steps[-2:] == [('score', None), ('report', None)]
    assert ('refine', 'mcf') in steps and ('samples', 'mcf') not in steps
    ref_refine = plan(a)[1][3]
    assert ref_refine[ref_refine.index('--depths') + 1] == '0,500'   # the reference goes to the samplers' cap
    a.tolerance = None
    with pytest.raises(ValueError):
        plan(a)


def test_placement_modes_and_agreement():
    from eval.day_bench.protocol_placement import agreement, nearest_modes
    lab_of = np.array([0, 0, 1])                       # minima 0 and 1 form one mode, minimum 2 another
    D = np.array([[0.05, 0.20, 0.30], [0.30, 0.04, 0.50], [0.40, 0.30, 0.20]])
    i, d, m = nearest_modes(D, lab_of, 0.1)
    assert list(i) == [0, 1, 2] and list(m) == [0, 0, -1]  # the third is 0.2 from its nearest: no mode
    s = agreement([0, 0, -1, 1], [0, 1, -1, -1], [0.05, 0.3, 0.2, 0.08], 0.1)
    assert (s['same_mode'], s['different'], s['both_none'], s['one_only']) == (0.25, 0.25, 0.25, 0.25)
    assert s['endpoints_within_tol'] == 0.5


def test_landscape_drops_corrections_with_broken_uncertainty(tmp_path):
    """A numerically broken correction (dunven's -2e29 kJ/mol at uncertainty 6e29) must not become the zero of the
    corrected ranking; its structure keeps its FIT+DMA energy only."""
    d = tmp_path / 'abc'
    d.mkdir()
    head = 'id,spacegroup,density,energy,minimization_step,trial_number,minimization_time,metadata\n'
    (d / 'abc.csv').write_text(head + 'abc-1,14,1.2,-80.0,3,1,1.0,\nabc-2,14,1.2,-79.0,3,2,1.0,\n')
    (d / 'abc.cif').write_text(_block('abc-1') + _block('abc-2'))
    corr = tmp_path / 'corrected.csv'
    corr.write_text('structure,zprime,energy,uncertainty,raw_energy,corrected_energy_kjmol,corrected_energy_eV\n'
                    'abc-1,4,0,1.0,0,-90.0,0\nabc-2,5,0,6.3e29,0,-2.0e29,0\n')
    rows = landscape(str(d), str(corr), 'abc')
    assert rows['abc-1']['corrected_rel'] == 0.0
    assert rows['abc-2']['corrected'] is None and rows['abc-2']['corrected_rel'] is None


def test_exp6_sanity_pieces():
    from eval.day_bench.exp6_sanity import day_rank, fake_candidates, on_cell
    # fake basins: deep AND far; deep-but-near and far-but-shallow are not
    idx = fake_candidates(e=[-80.0, -80.0, -74.0, -70.0], dmin=[0.2, 0.05, 0.3, 0.3], e_ref_min=-75.0, tol=0.09,
                          margin=3.0)
    assert list(idx) == [0]
    assert day_rank({'corrected_rel': '2.5', 'fitdma_rel': '0.0'}) == 2.5
    assert day_rank({'corrected_rel': '', 'fitdma_rel': '1.0'}) == 1.0
    # on_cell keeps each molecule rigid and its fractional centroid
    a = Atoms('C2C2', positions=[[1.0, 1.0, 1.0], [1.5, 1.0, 1.0], [3.0, 3.0, 3.0], [3.5, 3.0, 3.0]],
              cell=np.diag([5.0, 5.0, 5.0]), pbc=True)
    a.arrays['bb_indices'] = np.array([0, 0, 1, 1])
    b = on_cell(a, np.diag([6.0, 5.5, 5.0]))
    assert np.allclose(b.positions[1] - b.positions[0], a.positions[1] - a.positions[0])
    frac_a = np.linalg.solve(np.asarray(a.cell).T, a.positions[2:].mean(0))
    frac_b = np.linalg.solve(np.asarray(b.cell).T, b.positions[2:].mean(0))
    assert np.allclose(frac_a, frac_b)


def test_report_colours_are_distinct_per_source():
    from eval.day_bench.protocol_report import NEUTRAL, PALETTE, SLOT, colours
    c = colours(['random', 'pv_r25_decay', 'mcf', 'MolCrystalFlow', 'long_ctl', 'clari-h', 'sala'])
    assert c['random'] == NEUTRAL['random'] and c['pv_r25_decay'] == PALETTE[0]   # first arm of ours: slot 1
    assert c['mcf'] == PALETTE[SLOT['mcf']] and c['clari-h'] == PALETTE[SLOT['clari-h']]
    assert c['sala'] == PALETTE[SLOT['sala']]
    assert len(set(c.values())) == len(c)   # MolCrystalFlow (mcf's slot taken) and long_ctl get free colours
    # a sampler keeps its colour when other sources come and go
    assert colours(['sala'])['sala'] == colours(['random', 'clari-m', 'sala'])['sala']


def test_oblique_cell_is_reduced_into_the_builder_range_with_molecules_whole():
    from eval.day_bench.protocol_refine import out_of_range, reduced
    # a monoclinic cell with beta 158 deg (fowbau's Day QR-14-9823-3 has 158.2): the builder would clip it to 144
    a_, b_, c_, beta = 23.9, 5.4, 10.8, np.radians(158.2)
    cell = np.array([[a_, 0, 0], [0, b_, 0], [c_ * np.cos(beta), 0, c_ * np.sin(beta)]])
    # one two-atom molecule straddling the cell's far corner: whole in Cartesian space, its bond 1.4 A
    a = Atoms('C2', positions=[[0.5, 0.5, 0.5], [0.5 - 1.4, 0.5, 0.5]], cell=cell, pbc=True)
    a.arrays['bb_indices'] = np.array([0, 0])
    assert out_of_range(a)
    b = reduced(a)
    ang = b.cell.cellpar()[3:]
    assert not out_of_range(b) and (ang >= 36).all() and (ang <= 144).all()
    assert abs(b.cell.volume - a.cell.volume) < 1e-6
    assert abs(np.linalg.norm(b.positions[0] - b.positions[1]) - 1.4) < 1e-9   # rejoined, not split by the wrap


def test_report_space_group_views_restrict_and_split_the_reference():
    from eval.day_bench.protocol_report import modes_inside, restrict
    z = dict(ref_sg=np.array([2, 14, 33, 61]), ref_e=np.array([0.0, 1.0, 2.0, 3.0]),
             D_ref=np.arange(16, dtype=float).reshape(4, 4), D=np.arange(12, dtype=float).reshape(3, 4),
             label=np.array(['a', 'a', 'b']))
    r = restrict(z, [2, 14, 61])
    assert list(r['ref_sg']) == [2, 14, 61] and list(r['ref_e']) == [0.0, 1.0, 3.0]
    assert r['D_ref'].shape == (3, 3) and r['D_ref'][2, 2] == z['D_ref'][3, 3] and r['D_ref'][0, 2] == z['D_ref'][0, 3]
    assert r['D'].shape == (3, 3) and list(r['D'][1]) == [4.0, 5.0, 7.0] and list(r['label']) == ['a', 'a', 'b']
    # modes: {0, 2} (P-1 with Pca2_1) and {1} (P2_1/c) and {3} (Pbca); inside {2, 14} -> mode 0 (one member) and mode 1
    assert list(modes_inside(z, np.array([0, 1, 0, 2]), [2, 14])) == [True, True, False]


def test_conformer_fit_places_day_conformer_on_heavy_atoms_with_mirror_images():
    from ase.io import read as ase_read
    from eval.day_bench.conformer_fit import DayConformer, fit_crystal
    # a chiral molecule: CHFClBr is not CHNOF, so use a rigid chiral stand-in with H: (R)-CH(F)(OH)NH2-like tetrahedron
    conf = Atoms('CFONHHHH', positions=[[0, 0, 0], [1.35, 0, 0], [-0.45, 1.27, 0], [-0.45, -0.64, 1.1],
                                         [-0.45, -0.64, -1.1], [-1.4, 1.3, 0], [-1.4, -0.6, 1.2], [0.1, -1.5, 1.4]])
    day = DayConformer(conf)
    rot = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    copies = [conf.positions @ rot(0.7).T + [2.0, 2.0, 2.0],
              (conf.positions * [-1, 1, 1]) @ rot(2.1).T + [7.5, 7.0, 6.5]]   # the second copy is the mirror image
    full = Atoms(numbers=np.tile(conf.numbers, 2), positions=np.concatenate(copies), cell=np.eye(3) * 10, pbc=True)
    heavy = full[full.numbers > 1]
    heavy.positions += [5.0, 5.0, 5.0]
    heavy.wrap()   # the second molecule now straddles the cell edge
    placed, rmsd, mirrored = fit_crystal(heavy, day)
    assert len(rmsd) == 2 and max(rmsd) < 1e-6 and mirrored == 1
    assert len(placed) == 2 * len(conf) and list(np.unique(placed.arrays['bb_indices'])) == [0, 1]
    # every placed hydrogen sits where the generating copy had it, up to the lattice
    ref = full.copy(); ref.positions += [5.0, 5.0, 5.0]
    for h in np.nonzero(placed.numbers == 1)[0]:
        d = (ref.positions[ref.numbers == 1] - placed.positions[h]) @ np.linalg.inv(ref.cell)
        d -= np.round(d)
        assert np.linalg.norm(d @ ref.cell, axis=1).min() < 1e-6
