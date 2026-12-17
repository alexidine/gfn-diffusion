"""train.py Modeller's backward eval sets on frozen lists: _eval_panels cuts the training, held-out and test lists once
by the one selection rule (eval_panels.panel_rows), bwd_eval_sampling reads the training list and bwd_heldout_readouts
the two held-out lists, all through the shared backward eval draw (_panel_draws -> _bwd_eval_draw), on a Modeller built
without __init__ around stub rows, a stub energy function and a stub policy. What each test would catch:

  * a held-out set's statistics missing, under the wrong set name, or at the wrong level;
  * the lists read on different row counts, or not capped at eval_num_samples;
  * the rows redrawn between evals (the curve would carry row-sampling noise), including when the eval draw shrinks;
  * the training set read off anything but its frozen list;
  * a held-out set present with no source rows;
  * an OOM that never shrinks the eval draw (step 0) spinning the readout forever;
  * a non-OOM error swallowed;
  * on a run over several space groups, a group's sg<g>/ mean taken over another group's rows, or the split shown on a
    single-group run (train.group_split_means); a list without equal space-group shares, or holding a molecule
    missing from a group;
  * the frozen lists taken by a toy (non-crystal) run.

CPU, synthetic rows, no energy computed.

    python -m pytest -q tests/crystal/test_bwd_heldout_readouts.py
"""
import math
from types import SimpleNamespace

import pytest
import torch

from energy_sampling.train import Modeller

pytestmark = pytest.mark.fast

DIM, LOG_Z = 3, 5.0


class _Rows:
    """Stored rows: latent x, prebuilt log R, one molecule per row, space group 2, Z' 1."""
    device = torch.device('cpu')

    def __init__(self, x, log_r, sg=None, mol=None):
        self.x, self.log_r = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(log_r, dtype=torch.float32)
        self.num_graphs = len(self.log_r)
        self.ptr = torch.arange(self.num_graphs + 1)
        self.sg_ind = torch.full((self.num_graphs,), 2) if sg is None else torch.as_tensor(sg)
        self.z_prime = torch.ones(self.num_graphs, dtype=torch.long)
        self.mol_id = torch.arange(self.num_graphs) if mol is None else torch.as_tensor(mol)
        self.packing_coeff = torch.full((self.num_graphs,), 0.7)

    def subsample_new_batch(self, idx):
        return _Rows(self.x[idx], self.log_r[idx], self.sg_ind[idx], self.mol_id[idx])

    def to(self, device):
        return self


class _Ef:
    """Condition id = x[:, 2] (0 unless a test sets it)."""
    is_crystal = True

    def condition_samples(self, mol_batch, temperature, **kw):
        n = int(mol_batch.num_graphs)
        return mol_batch, torch.log10(temperature), torch.zeros(n, 1), mol_batch.x[:, 2].long()

    def prebuilt_sample_to_reward(self, mol_batch, temperature):
        return mol_batch.log_r


class _Policy:
    """Backward rollout of two steps: sum log P_F = x[:, 0], sum log P_B = 0, log Z = LOG_Z on every row."""
    device = torch.device('cpu')
    conditional = True

    def __init__(self, fail=None):
        self.fail, self.seen = fail, []

    def get_traj_bwd(self, x, discretizer, condition, mol_batch, return_gauss_params=False):
        if self.fail is not None:
            raise self.fail
        self.seen.append(x.clone())
        n = x.shape[0]
        log_pfs = torch.stack([0.5 * x[:, 0], 0.5 * x[:, 0]], 1)
        log_flow = torch.full((n, 3), LOG_Z)
        return torch.zeros(n, 3, DIM), log_pfs, torch.zeros(n, 2), log_flow, {}


def _rows(n, delta, offset):
    """Rows whose TB residual is exactly `delta`: x[:, 0] = log R - LOG_Z + delta. offset tags the rows by x[:, 1]."""
    log_r = torch.linspace(-3.0, 3.0, n)
    x = torch.zeros(n, DIM)
    x[:, 0] = log_r - LOG_Z + delta
    x[:, 1] = offset + torch.arange(n, dtype=torch.float32)
    return _Rows(x, log_r)


def _modeller(n_held=7, n_train=20, batch_size=16, fail=None, step_ind=5, n_test=0, eval_num_samples=1000):
    m = Modeller.__new__(Modeller)
    m.args = SimpleNamespace(seed=0, energy_config=SimpleNamespace(temperature=10.0), oom_batch_shrink_factor=0.5,
                             eval_num_samples=eval_num_samples, conditional_worst_quantile=0.9,
                             bwd_loss_coeffs=SimpleNamespace(beta=None))
    m.gfn_model = _Policy(fail)
    m.energy_function = _Ef()
    m.device = torch.device('cpu')
    m.batch_size, m.step_ind = batch_size, step_ind
    m.optimizers = {}
    m._batch_latents = lambda b: b.x
    m._stored_reward_terms = lambda b: (-b.log_r.double(), b.log_r.double())   # seed energy = -log R (T = 1)
    m.prior_heldout_batch = _rows(n_held, -2.0, 1000.0) if n_held else None
    m.prior_dataset = SimpleNamespace(batch=_rows(n_train, 0.0, 0.0))
    if n_test:
        m.test_mol_dataset = SimpleNamespace(batch=_rows(n_test, -3.0, 2000.0))
    return m


def test_heldout_sets_publish_the_full_statistics_at_their_level():
    m = _modeller(n_test=11)
    out = m.bwd_heldout_readouts(None)
    for prefix, level in (('eval_bwd_heldout/', -2.0), ('eval_bwd_test/', -3.0)):
        assert math.isclose(out[prefix + 'tb_resid'], level, abs_tol=1e-5)
        assert {prefix + k for k in ('tb_err', 'scatter_err', 'jensen_z', 'emp_z', 'under_coverage',
                                     'over_coverage', 'relative_under', 'slope_err', 'intercept_err')} <= set(out)
    held, test = m.gfn_model.seen
    assert held.shape[0] == test.shape[0] == 7                                   # n = the smallest list's
    assert bool((held[:, 1] >= 1000).all() & (held[:, 1] < 2000).all()) and bool((test[:, 1] >= 2000).all())


def test_training_set_reads_its_frozen_list_on_the_shared_row_count():
    m = _modeller(n_test=11)
    pooled = m.bwd_eval_sampling(None)
    train, = m.gfn_model.seen
    assert train.shape[0] == 7 and bool((train[:, 1] < 1000).all())
    d = Modeller._panel_deltas(pooled)
    assert torch.allclose(d, torch.zeros_like(d), atol=1e-5)


def test_lists_are_capped_at_eval_num_samples():
    m = _modeller(n_held=0, n_train=20, eval_num_samples=6)
    m.bwd_eval_sampling(None)
    assert m.gfn_model.seen[0].shape[0] == 6


def test_rows_stay_fixed_when_the_draw_shrinks():
    m = _modeller(batch_size=5)
    m.bwd_heldout_readouts(None)
    first = torch.cat(m.gfn_model.seen)[:, 1]
    assert [len(s) for s in m.gfn_model.seen] == [5, 2]                          # chunked at the eval draw
    m.gfn_model.seen.clear()
    m.eval_batch_cap = 2                                                         # an eval OOM cut the draw
    m.bwd_heldout_readouts(None)
    assert [len(s) for s in m.gfn_model.seen] == [2, 2, 2, 1]
    assert torch.equal(torch.cat(m.gfn_model.seen)[:, 1], first)                # the same rows, in the same order


def test_absent_without_heldout_rows():
    m = _modeller(n_held=0)
    assert m.bwd_heldout_readouts(None) == {}
    assert m.gfn_model.seen == []


def test_toy_runs_keep_their_own_draws():
    m = _modeller()
    m.energy_function.is_crystal = False
    assert m.bwd_heldout_readouts(None) == {}
    assert not hasattr(m, '_eval_panel_rows')


@pytest.mark.parametrize('step_ind', [0, 5])
def test_an_oom_that_never_fits_drops_the_readout_at_a_draw_of_1(step_ind):
    """each OOM halves the eval draw (16 8 4 2 1); at 1 the held-out set is dropped, and the test set, starting at the
    draw of 1 the first left, drops on its first OOM. Step 0 as any other: the draw shrinks there too"""
    m = _modeller(fail=RuntimeError('CUDA out of memory. Tried to allocate'), step_ind=step_ind, n_test=5)
    assert m.bwd_heldout_readouts(None) == {}
    assert m.batch_oom_events == 5 + 1
    assert m.eval_draw_size() == 1 and m.batch_size == 16                     # the train batch is untouched


def test_a_non_oom_error_is_raised():
    m = _modeller(fail=ValueError('bad condition'))
    with pytest.raises(ValueError, match='bad condition'):
        m.bwd_heldout_readouts(None)


def test_group_split_means_is_per_space_group_and_only_on_multi_group_runs():
    from types import SimpleNamespace
    from energy_sampling.train import group_split_means
    v = torch.tensor([1.0, 3.0, 10.0, 20.0, float('nan')])
    sg = torch.tensor([2, 2, 14, 14, 14])
    two = SimpleNamespace(space_groups=[2, 14])
    assert group_split_means('k', v, sg, None, two) == {'sg2/k': 2.0, 'sg14/k': 15.0}
    assert group_split_means('k', v, sg, torch.tensor([True, False, True, True, True]), two) == {'sg2/k': 1.0,
                                                                                                'sg14/k': 15.0}
    assert group_split_means('k', v, sg, None, two, stat='median')['sg14/k'] == 15.0
    assert group_split_means('k', v, sg, None, SimpleNamespace(space_groups=[2])) == {}


def test_tb_readouts_split_by_space_group_on_a_multi_group_run():
    m = _modeller(n_held=8, n_test=8)
    m.args.space_groups = [2, 14]
    for b in (m.prior_heldout_batch, m.prior_dataset.batch, m.test_mol_dataset.batch):
        b.sg_ind = torch.tensor([2, 14] * (int(b.num_graphs) // 2))
        b.mol_id = torch.arange(int(b.num_graphs)) // 2                          # each molecule in both groups
    out = m.bwd_heldout_readouts(None)
    assert math.isclose(out['sg2/eval_bwd_heldout/tb_resid'], -2.0, abs_tol=1e-5)
    assert math.isclose(out['sg14/eval_bwd_test/tb_resid'], -3.0, abs_tol=1e-5)
    assert {k for k in out if k.startswith('sg')} == {'sg2/eval_bwd_heldout/tb_resid', 'sg14/eval_bwd_heldout/tb_resid',
                                                      'sg2/eval_bwd_test/tb_resid', 'sg14/eval_bwd_test/tb_resid'}
    rows = m._eval_panels()
    for name in ('train', 'heldout', 'test'):                                    # equal space-group shares per list
        b, r = rows[name]
        assert int((b.sg_ind[r] == 2).sum()) == int((b.sg_ind[r] == 14).sum()) == 4


def test_a_molecule_missing_from_a_space_group_is_not_listed():
    m = _modeller(n_held=0, n_train=20)
    m.args.space_groups = [2, 14]
    b = m.prior_dataset.batch
    b.sg_ind = torch.tensor([2, 14] * 10)
    b.mol_id = torch.arange(20) // 2
    b.sg_ind[18:] = 2                                                            # molecule 9: both rows in group 2
    batch, rows = m._eval_panels()['train']
    assert 9 not in b.mol_id[rows].tolist() and rows.numel() == 18


def test_a_conditions_file_without_chart_points_is_scored_on_a_copy():
    """On the FD chart a test_molecules_path file carries no fd_state: its seed energies are read on a copy with the
    chart reference attached (the resident batch is a template and must not carry it), and a row without a chart
    point is never listed (2026-12-12: the store-file route crashed at its first eval on fd_log_reference)."""
    m = _modeller(n_held=0, n_train=8, n_test=8)
    m.energy_function.crystal_coordinates = 'fd'
    m.prior_dataset.batch.fd_state = m.prior_dataset.batch.x                    # stored rows carry their chart row
    seen = []

    def attach(b):
        b.fd_state, b.fd_log_reference = b.x, torch.zeros(int(b.num_graphs))
        ok = torch.ones(int(b.num_graphs), dtype=torch.bool)
        ok[0] = False
        return ok

    def terms(b):
        seen.append(hasattr(b, 'fd_log_reference'))
        return -b.log_r.double(), b.log_r.double()
    m._attach_fd_reference, m._stored_reward_terms = attach, terms
    test = m.test_mol_dataset.batch
    batch, rows = m._eval_panels()['test']
    assert batch is test and not hasattr(test, 'fd_state')                       # the resident batch is untouched
    assert seen == [False, True] and 0 not in rows.tolist()                     # train as stored; test on a copy


def test_eval_gaps_are_matched_heldout_minus_training_worse_is_higher():
    from energy_sampling.train import eval_gaps
    m = {'eval_bwd/mle': 5.0, 'eval_bwd/mle_heldout_rows': 5.3, 'eval_bwd_test_random/mle': 5.6, 'eval_bwd/r2': 0.9,
         'eval_bwd_heldout/r2': 0.8, 'eval_bwd/tb_resid': 6.0, 'eval_bwd_heldout/tb_resid': 5.0,
         'eval_bwd/scatter_err': 4.0, 'eval_bwd_heldout/scatter_err': 4.5,
         'eval_fwd/tb_resid': 2.0, 'eval_test/tb_resid': -2.5, 'eval_fwd/jensen_z': -4.0,
         'eval_fwd/emp_z': -3.5, 'eval_bwd/jensen_z': -2.0, 'eval_fwd/excess_stored_kT_p50': 3.0,
         'eval_test/excess_stored_kT_p50': 4.5,
         'eval_test/mle': 3.0, 'eval_bwd_test/tb_resid': 11.0}       # the test_molecules_path crystals: unmatched
    g = eval_gaps(m)
    assert g['gap/nll_unseen_crystals'] == pytest.approx(0.3)
    assert g['gap/nll_new_molecules'] == pytest.approx(0.6)
    assert g['gap/tb_offset_unseen_crystals'] == pytest.approx(-1.0)         # |5| - |6|: held-out closer to log Z
    assert g['gap/tb_spread_unseen_crystals'] == pytest.approx(0.5)
    assert g['gap/tb_unexplained_unseen_crystals'] == pytest.approx(0.1)     # (1 - 0.8) - (1 - 0.9): r2 fell
    assert g['gap/tb_offset_draws_new_molecules'] == pytest.approx(0.5)      # |-2.5| - |2|: the other side, further
    assert g['gap/energy_p50_kT_draws_new_molecules'] == pytest.approx(1.5)
    assert not any(k.endswith('minus_train') for k in g)
    assert g['top/fwd_z_gap'] == pytest.approx(0.5) and g['top/J_b_minus_J_f'] == pytest.approx(2.0)
    assert not any('new_scaffolds' in k for k in g)                             # a side absent: no gap
    assert not any(k.startswith('gap/') and 'test' in k for k in g)            # the unmatched file: no gap


def test_stored_excess_is_the_draws_energy_above_the_best_stored_crystal():
    lr = torch.tensor([-1.0, -3.0, -5.0, 0.0])
    ceiling = torch.tensor([0.0, 0.0, 0.0, float('nan')])
    assert Modeller._stored_excess_p50(lr, ceiling) == pytest.approx(3.0)       # median of 1, 3, 5; NaN row left out
    assert Modeller._stored_excess_p50(lr, torch.full((4,), float('nan'))) is None
