"""Store-file frame repair (data_processing/store_frame_repair.py) on the tiny net fixture of test_store_file.py: two
conditions (two molecules, sg 14, 60 rows each) in one store file.

What each test would catch:
  * a condition whose stored molecule is a mirror image of the frame its rows were scored in not being found, its
    rewritten rows not re-scoring to their stored E and stored-terms log R through the trainer's load check, or the
    other condition's columns being touched;
  * the rewrite's orientation algebra (proper T: orientation R T; improper T: the inversion image, centroid -t and
    orientation -R T) being wrong for a transform that is not symmetric;
  * a condition whose frame cannot be found being rewritten instead of left untouched and listed.

    python -m pytest -q tests/crystal/test_store_frame_repair.py
"""
import math

import pytest
import torch

import store_file as SF
from data_processing import net_to_store as NS
from data_processing import store_frame_repair as FR
from test_store_file import _args, _energy, _modeller, _tiny_net

pytestmark = pytest.mark.fast
T_K = 2.5   # _args' temperature


def _two_condition_store(tmp_path):
    path, _, split, table = _tiny_net(tmp_path)
    parts, _ = NS.shard(str(path), split, radius=None, window_kT=1e9)
    return NS.concat([parts['train'], parts['heldout']]), table


def _with_molecule(data, k, mol):
    mols = list(data['molecules'])
    mols[int(data['mol_of_key'][k])] = mol
    return dict(data, molecules=mols)


def _gaps(ef, data, rows):
    """(|live - stored E|, |live - stored-terms log R|) of file rows `rows`, scored as Modeller._load_store_file does."""
    c = data['condition'][rows].long()
    sg = SF.key_space_groups(data)[c]
    x = SF.pack(ef.fd_layout, data['s'][rows], sg)
    with ef.allow_unreferenced():
        en, b = ef.analyze_crystal_batch(x, SF.condition_templates(data).subsample_new_batch(c),
                                         T_K * torch.ones(rows.numel()), return_batch=True)
    log_ref, _ = SF.open_box_log_ref(data, rows, sg, SF.key_radius(data)[c])
    terms = SF.row_terms(ef, data['E'][rows], data['packing'][rows], log_ref, SF.key_mol_volume(data)[c])
    lr = ef.log_r_from_terms(data['E'][rows], terms, math.log10(T_K)).double()
    return (b.mol_energy.double().flatten() - data['E'][rows].double()).abs(), (-en.double() / T_K - lr).abs()


def _bar(data, rows):
    return FR.E_TOL + FR.E_REL * data['E'][rows].double().abs()


def test_a_mirrored_condition_is_rewritten_and_the_trainer_load_check_passes(tmp_path, capsys):
    store, table = _two_condition_store(tmp_path)
    ef = _energy(_args(capsys, table, tmp_path / 'unused.pt'))
    k = 1   # the fixture's second molecule (CC1CN(C2CC2)C1); the first is linear (C#CC#CC#CC#C)
    rows = torch.nonzero(store['condition'] == k).flatten()
    other = torch.nonzero(store['condition'] != k).flatten()
    assert bool((_gaps(ef, store, rows)[0] <= _bar(store, rows)).all())      # the fixture re-scores as stored
    M = store['molecules'][int(store['mol_of_key'][k])]
    V, _, c = FR.principal_frame(M)
    for i in range(3):     # the stored molecule mirrored through a principal plane: its rows now miss
        bad = _with_molecule(store, k, FR.transform_molecule(M, FR.reflection(V[:, i]), c))
        if float(_gaps(ef, bad, rows)[0].min()) > 1.0:
            break
    else:
        pytest.skip('no principal-plane mirror of this molecule moves every row by 1 kJ/mol')
    torch.save(bad, tmp_path / 'bad.pt')
    m = _modeller(_args(capsys, table, tmp_path / 'bad.pt'))
    data = SF.load(str(tmp_path / 'bad.pt'))
    m._store_file_templates(data)
    with pytest.raises(ValueError, match='miss their stored values'):
        m._load_store_file(data)

    out, report = FR.repair(bad, ef, T_K, device='cpu', sample=16, classify_rows=3, seed=0, log=lambda *a: None)
    assert report['counts']['candidates'] == 1 and report['counts']['repaired'] == 1
    assert report['counts']['rows_rewritten'] == rows.numel() and report['counts']['rows_refused'] == 0
    assert report['repaired'][0]['transform']['det'] == -1
    e_gap, lr_gap = _gaps(ef, out, rows)
    assert bool((e_gap <= _bar(out, rows)).all()) and float(lr_gap.max()) <= FR.LOG_R_TOL
    assert not torch.equal(out['s'][rows], bad['s'][rows])
    for col in ('s', 'log_ref'):                    # the other condition: bit-identical
        assert torch.equal(out[col][other], bad[col][other])
    for col in ('E', 'packing', 'group', 'condition', 'mol_of_key', 'E_min'):
        assert torch.equal(out[col], bad[col])
    assert out['molecules'] is bad['molecules'] and out['keys'] is bad['keys']
    assert SF.is_store_file(out)

    torch.save(out, tmp_path / 'fixed.pt')         # the trainer's own load check now passes
    m2 = _modeller(_args(capsys, table, tmp_path / 'fixed.pt'))
    fixed = SF.load(str(tmp_path / 'fixed.pt'))
    m2._store_file_templates(fixed)
    energy, _ = m2._load_store_file(fixed)
    assert bool(torch.isfinite(energy).all())


@pytest.mark.parametrize('improper', [False, True])
def test_rewrite_reproduces_rows_for_a_transform_that_is_not_symmetric(tmp_path, capsys, improper):
    store, table = _two_condition_store(tmp_path)
    ef = _energy(_args(capsys, table, tmp_path / 'unused.pt'))
    k = 1
    rows = torch.nonzero(store['condition'] == k).flatten()[:20]
    M = store['molecules'][int(store['mol_of_key'][k])]
    _, _, c = FR.principal_frame(M)
    T = FR.axis_rotation(torch.tensor([0.3, -0.5, 0.8], dtype=torch.float64), 1.1)
    if improper:
        T = T @ FR.reflection(torch.tensor([0.6, 0.2, -0.3], dtype=torch.float64))
    # the stored molecule M2 = T^-1 M: the rows were scored on T M2 = M
    moved = _with_molecule(store, k, FR.transform_molecule(M, torch.linalg.inv(T), c))
    assert float(_gaps(ef, moved, rows)[0].min()) > 0.1
    sg = int(SF.key_space_groups(store)[k])
    s_new, log_ref, ok, status = FR.rewrite_rows(store['s'][rows], sg, SF.key_radius(store)[k].repeat(rows.numel()), T)
    assert bool(ok.all()), status
    new = dict(moved, s=moved['s'].clone(), log_ref=moved['log_ref'].clone())
    new['s'][rows], new['log_ref'][rows] = s_new, log_ref
    e_gap, lr_gap = _gaps(ef, new, rows)
    assert bool((e_gap <= _bar(new, rows)).all()) and float(lr_gap.max()) <= FR.LOG_R_TOL


def test_a_near_symmetric_mirrored_condition_with_no_row_over_the_bar_is_found_by_the_mirror_screen(tmp_path, capsys):
    """The fixture's second molecule has an exact principal-plane mirror; one hydrogen (outside the heavy-atom frame,
    so the frame gate still fires) moved 5e-4 A off it gives a near-symmetric molecule A. Rows re-scored on A and
    stored with A's mirror image miss by a median ~6e-4 kJ/mol and at most ~0.3 of the bar: no sampled row can flag
    the condition, only the mirror screen's median rule. The linear first molecule fits every frame within float noise
    (an exact symmetry) and must stay below the screen's floor."""
    store, table = _two_condition_store(tmp_path)
    ef = _energy(_args(capsys, table, tmp_path / 'unused.pt'))
    k = 1
    rows = torch.nonzero(store['condition'] == k).flatten()
    M = store['molecules'][int(store['mol_of_key'][k])]
    V, _, c = FR.principal_frame(M)
    z = torch.as_tensor(M.z).reshape(-1)
    lowest, first, _ = FR.scan_file(store)
    sg = SF.key_space_groups(store)[k].repeat(rows.numel())
    zero = torch.zeros(rows.numel(), dtype=torch.long)
    exact = [i for i in range(3) if float(FR._Ctx(store, ef, T_K, 'cpu', 512, 1.0).screen(
        k, first, M, c, [FR.reflection(V[:, i])], rows)[0].max()) < 1e-3]
    assert exact, 'the fixture molecule lost its exact mirror plane'
    n = V[:, exact[0]]
    A = M.clone()
    pos = A.pos.double().clone()
    pos[int(torch.nonzero(z == 1).flatten()[0])] += 5e-4 * n
    A.pos = pos.to(M.pos.dtype)
    E_A, _ = FR.score(ef, T_K, store['s'][rows], sg, FR.templates(store, torch.tensor([k]), first, [A]), zero, 'cpu')
    E = store['E'].clone()
    E[rows] = E_A.float()
    bad = _with_molecule(dict(store, E=E), k, FR.transform_molecule(A, FR.reflection(n), c))
    before = _gaps(ef, bad, rows)[0]
    assert bool((before <= _bar(bad, rows)).all()) and float(before.median()) > 2e-4   # under the bar, above noise

    out, report = FR.repair(bad, ef, T_K, device='cpu', sample=16, classify_rows=3, seed=0, log=lambda *a: None)
    cnt = report['counts']
    assert cnt['classify_row_misses'] == 0 and cnt['screen_row_misses'] == 0
    assert cnt['screened_conditions'] == 2 and cnt['screen_mirror_fits'] == 1
    assert cnt['candidates'] == 1 and cnt['repaired'] == 1 and cnt['rows_rewritten'] == rows.numel()
    e_gap, lr_gap = _gaps(ef, out, rows)
    assert float(e_gap.median()) * 5 < float(before.median())
    assert bool((e_gap <= _bar(out, rows)).all()) and float(lr_gap.max()) <= FR.LOG_R_TOL
    other = torch.nonzero(store['condition'] != k).flatten()
    for col in ('s', 'log_ref'):
        assert torch.equal(out[col][other], bad[col][other])


def test_screen_rule_on_store_dec04_medians():
    """The mirror screen's rules on medians (kJ/mol; stored molecule, three mirrors) read off store_dec04 conditions:
    a mirrored condition under the bar (stored 6e-4, mirror 6e-5), an exact symmetry (both at float noise, a 2x ratio
    below the floor), a symmetric top turned by a fraction of a degree (no mirror fits), the same at float noise, and a
    lone row over the bar."""
    inf = float('inf')
    med = torch.tensor([[6e-4, 300., 6e-5, 90.], [6e-5, 3e-5, 200., 80.], [1e-3, 140., 140., 1.3e-3],
                        [1e-4, 140., 140., 90.], [1.2e-4, 50., inf, 60.]], dtype=torch.float64)
    worst = torch.tensor([0.3, 0.1, 0.9, 0.1, 1.7], dtype=torch.float64)
    floor = FR.SCREEN_FLOOR * torch.full((5,), 0.0105, dtype=torch.float64)
    deg = torch.tensor([False, False, True, True, False])
    by_mirror, by_turn, by_row = FR.screen_rule(med, worst, floor, deg)
    assert by_mirror.tolist() == [True, False, False, False, False]
    assert by_turn.tolist() == [False, False, True, False, False]
    assert by_row.tolist() == [False, False, False, False, True]


def test_a_condition_with_no_frame_found_is_left_untouched(tmp_path, capsys):
    store, table = _two_condition_store(tmp_path)
    ef = _energy(_args(capsys, table, tmp_path / 'unused.pt'))
    k = 1   # the fixture's second molecule (CC1CN(C2CC2)C1); the first is linear (C#CC#CC#CC#C)
    M = store['molecules'][int(store['mol_of_key'][k])]
    _, moments, c = FR.principal_frame(M)
    assert not FR.degenerate_axes(moments)      # else the rotation scan could find it
    Q = FR.axis_rotation(torch.tensor([0.3, -0.5, 0.8], dtype=torch.float64), 1.1)
    bad = _with_molecule(store, k, FR.transform_molecule(M, Q, c))
    out, report = FR.repair(bad, ef, T_K, device='cpu', sample=16, classify_rows=3, seed=0, log=lambda *a: None)
    assert report['counts']['candidates'] == 1 and report['counts']['repaired'] == 0
    assert report['counts']['unrepaired'] == 1
    assert report['unrepaired'][0]['stored_frame_reproduces_sample'] is False
    for col in ('s', 'log_ref', 'E'):
        assert torch.equal(out[col], bad[col])
