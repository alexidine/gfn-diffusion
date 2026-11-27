"""noised_prior.py: the load-time selection of a pre-noised prior file (docs/design/prior_dataset_build.md)."""
import types

import pytest
import torch

import noised_prior as NP

pytestmark = pytest.mark.fast


def _batch(identifier, sg, zp, **tags):
    b = types.SimpleNamespace(identifier=list(identifier), sg_ind=torch.tensor(sg), z_prime=torch.tensor(zp))
    for k, v in tags.items():
        setattr(b, k, torch.tensor(v))
    return b


def _settings(**over):
    s = NP.settings(types.SimpleNamespace(noised_prior=types.SimpleNamespace(**over)))
    return s


def test_a_condition_is_identifier_space_group_and_z_prime():
    b = _batch(['a', 'a', 'b', 'a', 'a'], [2, 2, 2, 14, 2], [1, 1, 1, 1, 2])
    g = NP.condition_groups(b)
    assert g.tolist() == [0, 0, 1, 2, 3]


def test_the_floor_is_taken_over_eligible_rows_only():
    e = torch.tensor([5.0, 1.0, 3.0, 7.0], dtype=torch.float64)
    g = torch.tensor([0, 0, 1, 1])
    eligible = torch.tensor([True, False, True, True])
    assert NP.condition_floor(e, g, eligible).tolist() == [5.0, 5.0, 3.0, 3.0]


def test_selection_keeps_training_children_inside_both_windows():
    T = 2.0
    e = torch.tensor([0.0, 1.0, 13.0, 2.0, 0.5, 1.0], dtype=torch.float64)    # floor 0 (row 0, a training anchor)
    packing = torch.tensor([0.7, 0.7, 0.7, 0.99, 0.7, 0.7], dtype=torch.float64)
    kinds = torch.tensor([NP.KIND_ANCHOR, NP.KIND_CHILD, NP.KIND_CHILD, NP.KIND_CHILD, NP.KIND_ANCHOR, NP.KIND_CHILD])
    splits = torch.tensor([0, 0, 0, 0, 1, 1])
    groups = torch.zeros(6, dtype=torch.long)
    masks, floor = NP.select_rows(e, packing, kinds, splits, groups, T, _settings(window_kT=6.0))
    assert floor.tolist() == [0.0] * 6
    # row 1: a training child within 6 kT (12 energy units); row 2 beyond it; row 3 outside the packing window
    assert masks['train'].tolist() == [False, True, False, False, False, False]
    assert masks['heldout'].tolist() == [False, False, False, False, False, True]
    assert masks['anchors'].tolist() == [True, False, False, False, False, False]
    # the prior buffer's seed: every scored training row inside both windows, the anchor as well as the child
    assert masks['buffer'].tolist() == [True, True, False, False, False, False]


def test_the_buffer_seed_takes_every_scored_kind_whatever_mle_trains_on():
    """An MLE run on anchors (with a live kernel) still hands its children, scored at build, to the buffer-fed
    stages; harvested rows and held-out rows never enter (owner 2026-11-04: the noised set carries from MLE to TB)."""
    e = torch.zeros(4, dtype=torch.float64)
    packing = torch.full((4,), 0.7, dtype=torch.float64)
    kinds = torch.tensor([NP.KIND_ANCHOR, NP.KIND_CHILD, NP.KIND_HARVESTED, NP.KIND_CHILD])
    splits = torch.tensor([0, 0, 0, 1])
    for kinds_trained in (['anchor'], ['child'], ['anchor', 'child']):
        masks, _ = NP.select_rows(e, packing, kinds, splits, torch.zeros(4, dtype=torch.long), 1.0,
                                  _settings(train_kinds=kinds_trained))
        assert masks['buffer'].tolist() == [True, True, False, False]
        assert not bool((masks['train'] & ~masks['buffer']).any())   # the MLE set is always inside the seed


def test_held_out_rows_never_set_the_floor():
    e = torch.tensor([10.0, -50.0, 11.0], dtype=torch.float64)
    packing = torch.full((3,), 0.7, dtype=torch.float64)
    kinds = torch.tensor([NP.KIND_ANCHOR, NP.KIND_ANCHOR, NP.KIND_CHILD])
    splits = torch.tensor([0, 1, 0])
    masks, floor = NP.select_rows(e, packing, kinds, splits, torch.zeros(3, dtype=torch.long), 1.0, _settings())
    assert floor[0] == 10.0
    assert masks['train'].tolist() == [False, False, True]


def test_no_energy_window_and_anchor_training():
    e = torch.tensor([0.0, 1e6], dtype=torch.float64)
    packing = torch.full((2,), 0.7, dtype=torch.float64)
    kinds = torch.tensor([NP.KIND_ANCHOR, NP.KIND_CHILD])
    splits = torch.zeros(2, dtype=torch.long)
    masks, _ = NP.select_rows(e, packing, kinds, splits, torch.zeros(2, dtype=torch.long), 1.0,
                              _settings(window_kT=None, train_kinds=['anchor', 'child']))
    assert masks['train'].tolist() == [True, True]


def test_settings_defaults_and_refusals():
    s = NP.settings(types.SimpleNamespace())
    assert s['window_kT'] == 6.0 and s['train_kinds'] == ('child',) and s['check_rows'] == NP.CHECK_ROWS
    from energies.molecular_crystal import PACKING_COEFF_WINDOW
    assert s['packing_window'] == tuple(PACKING_COEFF_WINDOW)
    with pytest.raises(ValueError, match='unknown keys'):
        _settings(window_kt=6)
    with pytest.raises(ValueError, match='train_kinds'):
        _settings(train_kinds=['noise'])


def test_check_rows_cover_every_stratum():
    kinds = [NP.KIND_ANCHOR] * 5 + [NP.KIND_CHILD] * 995
    splits = [0] * 3 + [1] * 2 + [0] * 900 + [1] * 95
    b = _batch(['a'] * 1000, [2] * 1000, [1] * 1000, noised_kind=kinds, noised_split=splits)
    idx = NP.check_rows(b, n=64, seed=0)
    k, s = torch.tensor(kinds)[idx], torch.tensor(splits)[idx]
    for kind in (NP.KIND_ANCHOR, NP.KIND_CHILD):
        for split in (0, 1):
            assert bool(((k == kind) & (s == split)).any()), (kind, split)
    assert len(set(idx.tolist())) == len(idx) <= 64


def test_identity_mismatch_names_each_difference():
    a = dict(energy_function='elj', lj_coeff=0.36, cutoff=10)
    b = dict(energy_function='elj', lj_coeff=1.0, cutoff=10)
    assert NP.identity_mismatch(a, a) == []
    assert NP.identity_mismatch(a, b) == ["lj_coeff: file 0.36, run 1.0"]
    # a file's space groups and Z' may be a subset of the run's (each row was scored under its own), not a superset
    f = dict(a, space_groups=[2], z_primes=[1])
    assert NP.identity_mismatch(f, dict(f, space_groups=[2, 14])) == []
    assert NP.identity_mismatch(dict(f, space_groups=[2, 14]), f) == ["space_groups: file [2, 14], run [2]"]
    assert NP.identity_mismatch(f, dict(f, space_groups=[14])) == ["space_groups: file [2], run [14]"]


def test_compare_terms_passes_float_noise_and_fails_a_real_miss():
    stored = types.SimpleNamespace(elj=torch.tensor([-100.0, -50.0]), reduction_en=torch.zeros(2),
                                   packing_coeff=torch.tensor([0.7, 0.7]), cell_volume=torch.tensor([900.0, 800.0]))
    near = types.SimpleNamespace(elj=stored.elj + 0.05, reduction_en=stored.reduction_en,
                                 packing_coeff=stored.packing_coeff, cell_volume=stored.cell_volume + 0.01)
    ratio, _, _ = NP.compare_terms(stored, near, 'elj')
    assert ratio <= 1.0
    far = types.SimpleNamespace(**{**vars(near), 'elj': stored.elj + torch.tensor([0.0, 2.0])})
    ratio, worst, per = NP.compare_terms(stored, far, 'elj')
    assert ratio > 1.0 and abs(worst - 2.0) < 1e-6 and abs(per['elj'] - 2.0) < 1e-6


def test_compare_terms_widens_the_uma_energy_bar_only():
    """UMA runs TF32: a 0.3 kJ/mol re-score drift passes on the uma term and fails on any other energy term."""
    rest = dict(reduction_en=torch.zeros(2), packing_coeff=torch.tensor([0.7, 0.7]), cell_volume=torch.tensor([9e2, 8e2]))
    e = torch.tensor([-100.0, -50.0])
    for name, passes in (('uma', True), ('mace', False)):
        stored = types.SimpleNamespace(**{name: e}, **rest)
        fresh = types.SimpleNamespace(**{name: e + 0.3}, **rest)
        ratio, _, _ = NP.compare_terms(stored, fresh, name)
        assert (ratio <= 1.0) == passes
    stored = types.SimpleNamespace(uma=e, **rest)
    assert NP.compare_terms(stored, types.SimpleNamespace(uma=e + 5.0, **rest), 'uma')[0] > 1.0


def test_identity_compares_the_current_definition_only():
    current = dict(energy_function='elj', lj_coeff=1.0)
    assert NP.identity_mismatch({**current, 'crystal_coordinates': 'latent'}, current) == []
    assert NP.identity_mismatch({'energy_function': 'elj'}, current) == ["lj_coeff: file None, run 1.0"]


def _record_modeller(T=2.5, **block):
    args = types.SimpleNamespace(energy_config=types.SimpleNamespace(temperature=T), prior_path='p.pt',
                                 noised_prior=types.SimpleNamespace(**block))
    return types.SimpleNamespace(args=args, NOISED_PRIOR_RECORD=_modeller_cls().NOISED_PRIOR_RECORD)


def _modeller_cls():
    from train import Modeller
    return Modeller


def test_a_block_on_a_plain_prior_is_inert_and_printed(capsys):
    rec = _modeller_cls()._noised_prior_record(_record_modeller(window_kT=6.0), None)
    assert rec == {'data/prior_prenoised': 0}
    assert 'noised_prior block inert: prior_path is not a pre-noised build' in capsys.readouterr().out
    m = _record_modeller()
    del m.args.noised_prior
    _modeller_cls()._noised_prior_record(m, None)
    assert 'inert' not in capsys.readouterr().out


def test_a_typo_in_the_block_refuses_a_plain_prior_too():
    with pytest.raises(ValueError, match='unknown keys'):
        _modeller_cls()._noised_prior_record(_record_modeller(window_kt=6.0), None)


def test_a_build_records_its_manifest_and_warns_on_another_temperature(capsys):
    manifest = dict(k=10, log_lo=-2.5, log_hi=-1.5, window_kT_target=6.0, temperature=2.5)
    rec = _modeller_cls()._noised_prior_record(_record_modeller(T=2.5), manifest)
    assert rec == {'data/prior_prenoised': 1, 'data/prior_noised_k': 10, 'data/prior_noised_log_lo': -2.5,
                   'data/prior_noised_log_hi': -1.5, 'data/prior_noised_window_kT_target': 6.0,
                   'data/prior_noised_build_T': 2.5}
    assert 'WARNING' not in capsys.readouterr().out
    _modeller_cls()._noised_prior_record(_record_modeller(T=6.9), manifest)
    assert 'built at T 2.5' in capsys.readouterr().out


def test_harvest_keeps_high_error_rows_and_records_and_drops_the_rest():
    resid = torch.tensor([0.2, -3.0, 0.1, float('nan'), 0.0])
    log_r = torch.tensor([-10.0, -10.0, -1.0, -10.0, float('-inf')])
    floor = torch.tensor([0.0, 0.0, 3.0, 0.0, 0.0])          # row 2: energy 1 x T 2 = 2 <= 3, a record
    keep = NP.harvest_mask(resid, log_r, 2.0, 1.0, floor)
    assert keep.tolist() == [False, True, True, False, False]
    assert NP.harvest_mask(resid, log_r, 2.0, 1.0).tolist() == [False, True, False, False, False]


def test_the_builder_builds_on_the_latent_or_fd_chart_and_fd_takes_the_metric_kick_only():
    """build_noised_prior.check_chart: the chart is energy_config.crystal_coordinates ('latent' when absent); an FD
    build kicks with --child_kernel metric only (iso and basin draw in the trainer latent); any other chart refuses."""
    from types import SimpleNamespace
    from energy_sampling.data_processing.build_noised_prior import check_chart
    cfg = lambda **ec: SimpleNamespace(energy_config=SimpleNamespace(**ec))
    arg = lambda kernel, k=10: SimpleNamespace(child_kernel=kernel, k=k)
    assert check_chart(cfg(crystal_coordinates='latent'), arg('iso')) == 'latent'
    assert check_chart(cfg(), arg('basin')) == 'latent'
    assert check_chart(cfg(crystal_coordinates='fd'), arg('metric')) == 'fd'
    assert check_chart(cfg(crystal_coordinates='fd'), arg('iso', k=0)) == 'fd'      # no children, no kick
    for kernel in ('iso', 'basin'):
        with pytest.raises(SystemExit, match='an FD build kicks with --child_kernel metric'):
            check_chart(cfg(crystal_coordinates='fd'), arg(kernel))
    with pytest.raises(SystemExit, match='latent or FD chart'):
        check_chart(cfg(crystal_coordinates='asu'), arg('metric'))


def test_basin_rows_that_do_not_rescore_are_dropped_and_too_many_refuse():
    """build_noised_prior --basins: a row whose rescored energy misses its basin's converted energy has no faithful
    chart point (the latent clip rebuilds another crystal); it is dropped, and more than 20% such rows refuse."""
    from types import SimpleNamespace
    from energy_sampling.data_processing.build_noised_prior import check_basin_energies
    want = torch.arange(10, dtype=torch.float64)
    got = want.clone()
    got[3] += 50.0
    keep = check_basin_energies(SimpleNamespace(mol_energy=got), {'tags': {'basin_E': want}}, 0.05)
    assert keep.tolist() == [i != 3 for i in range(10)]
    got[:3] += 1.0
    with pytest.raises(SystemExit, match='does not rescore'):
        check_basin_energies(SimpleNamespace(mol_energy=got), {'tags': {'basin_E': want}}, 0.05)


def test_basin_kernel_children_are_windowed_by_their_basin():
    """A basin-kernel build (manifest child_kernel 'basin') windows each child on its basin's anchor's energy, keyed on
    (condition group, basin_id) so a subset of the file's rows still finds its anchors; any other build windows each row
    on its own energy; a child whose basin has no anchor among the rows raises."""
    seed = torch.tensor([0.0, 10.0, 3.0, 20.0, 12.0], dtype=torch.float64)   # anchors of basins 7, 9; children 7, 7, 9
    kinds = torch.tensor([0, 0, 1, 1, 1])
    zeros = torch.zeros(5, dtype=torch.long)
    bid = torch.tensor([7, 9, 7, 7, 9])
    assert torch.equal(NP.window_energy(seed, kinds, zeros, bid, {'child_kernel': 'iso'}), seed)
    assert torch.equal(NP.window_energy(seed, kinds, zeros, None, None), seed)
    we = NP.window_energy(seed, kinds, zeros, bid, {'child_kernel': 'basin'})
    assert we.tolist() == [0.0, 10.0, 0.0, 0.0, 10.0]
    # the same rows reordered and subset (anchor of basin 9 and its child only): still found by basin_id
    sub = torch.tensor([4, 1])
    assert NP.window_energy(seed[sub], kinds[sub], zeros[:2], bid[sub], {'child_kernel': 'basin'}).tolist() == [10.0, 10.0]
    with pytest.raises(ValueError, match='no anchor'):
        NP.window_energy(seed[2:], kinds[2:], zeros[2:], bid[2:], {'child_kernel': 'basin'})
    packing = torch.full((5,), 0.7, dtype=torch.float64)
    s = _settings(window_kT=2.0)
    by_basin, floor = NP.select_rows(seed, packing, kinds, zeros, zeros, 1.0, s, window_e=we)
    assert by_basin['train'].tolist() == [False, False, True, True, False]
    assert floor.tolist() == [0.0] * 5
    by_row, _ = NP.select_rows(seed, packing, kinds, zeros, zeros, 1.0, s)
    assert by_row['train'].tolist() == [False] * 5



def test_window_by_parent_windows_a_child_at_its_anchors_energy():
    # rows: anchor 0 (E 0), anchor 1 (E 10), child of 0 at E 50 (a long kick), child of 1 at E 0.5
    seed = torch.tensor([0.0, 10.0, 50.0, 0.5], dtype=torch.float64)
    kinds = torch.tensor([0, 0, 1, 1])
    parents = torch.tensor([0, 1, 0, 1])
    zeros = torch.zeros(4, dtype=torch.long)
    assert torch.equal(NP.window_energy(seed, kinds, zeros, None, {'child_kernel': 'metric'}), seed)
    we = NP.window_energy(seed, kinds, zeros, None, {'child_kernel': 'metric'}, by='parent', parents=parents)
    assert we.tolist() == [0.0, 10.0, 0.0, 10.0]
    packing = torch.full((4,), 0.7, dtype=torch.float64)
    s = _settings(window_kT=2.0, window_by='parent')
    by_parent, _ = NP.select_rows(seed, packing, kinds, zeros, zeros, 1.0, s, window_e=we)
    assert by_parent['train'].tolist() == [False, False, True, False]    # the long kick of the low minimum stays
    by_row, _ = NP.select_rows(seed, packing, kinds, zeros, zeros, 1.0, _settings(window_kT=2.0))
    assert by_row['train'].tolist() == [False, False, False, True]       # each row by its own energy
    with pytest.raises(ValueError, match='needs'):
        NP.window_energy(seed, kinds, zeros, None, None, by='parent')
    with pytest.raises(ValueError, match='not an anchor'):
        NP.window_energy(seed, kinds, zeros, None, None, by='parent', parents=torch.tensor([0, 1, 3, 1]))
    with pytest.raises(ValueError, match='window_by'):
        _settings(window_by='anchor')

def test_the_builder_refuses_kernel_flags_its_child_kernel_does_not_read():
    from data_processing.build_noised_prior import build_parser, check_child_kernel_args
    base = ['--config', 'c.yaml', '--out', 'o.pt']
    for extra, msg in ((['--basins', 'b', '--tau', '0.5'], 'basin only'),
                       (['--basins', 'b', '--child_kernel', 'basin', '--log_lo', '-2'], 'takes no'),
                       (['--source', 's', '--child_kernel', 'basin'], 'needs --basins'),
                       (['--basins', 'b', '--child_kernel', 'basin', '--tau', '0'], 'finite and > 0'),
                       (['--basins', 'b', '--child_kernel', 'basin', '--redraws', '-1'], '>= 0')):
        with pytest.raises(SystemExit, match=msg):
            check_child_kernel_args(build_parser().parse_args(base + extra))
    a = build_parser().parse_args(base + ['--basins', 'b', '--child_kernel', 'basin'])
    check_child_kernel_args(a)
    assert (a.tau, a.shape, a.caps, a.redraws) == (1.0, 'hessian', list(NP.DEFAULTS['live_caps']),
                                                    NP.DEFAULTS['live_redraws'])
    a = build_parser().parse_args(base + ['--source', 's'])
    check_child_kernel_args(a)
    assert a.log_lo == -2.5


def test_a_band_set_tags_its_descent_group_and_no_hessian():
    """build_noised_prior.basin_tags: a set without H (a band set, the search's endpoint mode) carries no basin_H; a
    band set's group_id becomes basin_group; energies and Hessians take the factor to run units."""
    from data_processing.build_noised_prior import basin_tags
    c = dict(basin_id=torch.arange(3), p=torch.zeros(3, 12), p_handedness=torch.ones(3),
             live_mask=torch.ones(3, 12, dtype=torch.bool), E=torch.tensor([1.0, 2.0, 3.0]))
    t = basin_tags(c, 2.0)
    assert 'basin_H' not in t and 'basin_group' not in t and t['basin_E'].tolist() == [2.0, 4.0, 6.0]
    t = basin_tags(dict(c, H=torch.eye(12).repeat(3, 1, 1), group_id=torch.tensor([5, 5, 7])), 2.0)
    assert float(t['basin_H'][0, 0, 0]) == 2.0 and t['basin_group'].tolist() == [5, 5, 7]


def test_held_out_by_descent_group_keeps_groups_whole():
    """heldout_mask: without units, one draw per anchor (the earlier rule, its draws in the same order); with units,
    each (condition, unit) is held out whole and the lowest anchor's unit never is."""
    import numpy as np
    from data_processing.build_noised_prior import heldout_mask
    groups = torch.tensor([0] * 6 + [1] * 4)
    e = torch.tensor([3.0, 1.0, 2.0, 5.0, 4.0, 6.0, 0.5, 2.0, float('nan'), 1.0])
    plain = heldout_mask(groups, e, 0.5, np.random.default_rng(0))
    lowest = [1, 6]
    ref = torch.as_tensor(np.random.default_rng(0).random(10) < 0.5)
    ref[lowest] = False
    assert plain.tolist() == ref.tolist()
    units = torch.tensor([0, 0, 1, 1, 2, 2, 0, 0, 1, 1])
    held = heldout_mask(groups, e, 0.9, np.random.default_rng(1), units=units)
    for g, u in {(int(a), int(b)) for a, b in zip(groups, units)}:
        sel = (groups == g) & (units == u)
        assert len(set(held[sel].tolist())) == 1  # whole groups
    assert not bool(held[(groups == 0) & (units == 0)].any()) and not bool(held[(groups == 1) & (units == 0)].any())
    assert bool(held.any())


def test_an_unconditional_build_holds_out_nothing_by_default():
    """heldout_frac_default: a build of one condition holds out no state unless asked (owner 2026-11-27); one of
    several conditions keeps the conditional fraction"""
    import numpy as np
    from data_processing.build_noised_prior import HELDOUT_FRAC_CONDITIONAL, heldout_frac_default, heldout_mask
    one = torch.zeros(50, dtype=torch.long)
    assert heldout_frac_default(one) == 0.0
    e = torch.linspace(0, 1, 50)
    assert not bool(heldout_mask(one, e, heldout_frac_default(one), np.random.default_rng(0),
                                 units=torch.arange(50)).any())
    assert heldout_frac_default(torch.tensor([0, 0, 1, 1])) == HELDOUT_FRAC_CONDITIONAL > 0
