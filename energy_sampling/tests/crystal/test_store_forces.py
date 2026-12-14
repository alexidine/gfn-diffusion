"""store_forces.py (2026-12-14): the force column a store file gets from the search's own gradients.

What each test would catch:
  * attach writing a task's forces onto another task's rows (the store's shard order not followed, or a count or E
    mismatch let through);
  * a row that frame repair rewrote, or a NaN-energy row, keeping a force computed for the search's frame;
  * nonzero values past a group's chart width (store_file.pack refuses them);
  * the live raw columns of a group not matching its chart width.

The conversion itself (dE/ds from the search gradient) is checked against autograd on the real energy by
`python -m data_processing.store_forces check ...` (module docstring), not here: it needs a search slim.

    python -m pytest -q tests/crystal/test_store_forces.py
"""
import pytest
import torch

import store_file as SF
from data_processing import store_forces as F

pytestmark = pytest.mark.fast


def _store(rows_per_run, sgs):
    """A store dict over runs a, b (shard order b then a, as a merge's sorted glob could give)."""
    keys = [('m0', sgs[0], 1), ('m1', sgs[1], 1)]
    n = sum(rows_per_run.values())
    g = torch.Generator().manual_seed(0)
    cond = torch.cat([torch.full((m,), i, dtype=torch.int32) for i, m in enumerate(rows_per_run.values())])
    s = torch.rand(n, SF.CHART_WIDTH, generator=g)
    for i, sg in enumerate(sgs):
        s[cond == i, SF.chart_dim(sg):] = 0.0
    return dict(format=SF.FORMAT, keys=keys, molecules=[], mol_of_key=torch.tensor([0, 1], dtype=torch.int32),
                E_min=torch.zeros(2), split=[], condition=cond, s=s, E=torch.randn(n, generator=g),
                packing=torch.full((n,), 0.7), log_ref=torch.zeros(n), group=torch.zeros(n, dtype=torch.int32),
                record=dict(shard_files=[f'{r}_train.pt' for r in rows_per_run]))


def _task_files(tmp_path, data, rows_per_run):
    at = 0
    for run, m in rows_per_run.items():
        f = torch.arange(m * SF.CHART_WIDTH, dtype=torch.float32).reshape(m, SF.CHART_WIDTH) + 1.0
        blk = dict(force=f, s=data['s'][at:at + m].clone(), E=data['E'][at:at + m].clone())
        torch.save(dict(format=F.FORMAT, run=run, record={}, train=blk, heldout=dict(
            force=torch.zeros(0, SF.CHART_WIDTH), s=torch.zeros(0, SF.CHART_WIDTH), E=torch.zeros(0))),
            tmp_path / f'{run}_force.pt')
        at += m


def test_attach_follows_the_shard_order_and_drops_rewritten_rows(tmp_path):
    runs = {'b': 3, 'a': 4}
    data = _store(runs, (14, 2))
    _task_files(tmp_path, data, runs)
    data['s'][1, 0] += 0.25            # frame repair moved this row of run b
    data['E'][5] = float('nan')        # and refused this one of run a
    torch.save(data, tmp_path / 'store.pt')
    F.attach(str(tmp_path), str(tmp_path / 'store.pt'), str(tmp_path / 'out.pt'))
    out = SF.load(str(tmp_path / 'out.pt'))
    f = out['force']
    assert f.shape == (7, SF.CHART_WIDTH)
    nan_rows = torch.isnan(f[:, 0])
    assert nan_rows.tolist() == [False, True, False, False, False, True, False]
    d14 = SF.chart_dim(14)
    assert bool((f[:3, d14:] == 0).all()) and SF.chart_dim(2) == SF.CHART_WIDTH
    assert torch.equal(f[0, :d14], torch.arange(d14, dtype=torch.float32) + 1.0)        # run b's first row
    assert torch.equal(f[3, :], torch.arange(SF.CHART_WIDTH, dtype=torch.float32) + 1.0)  # run a's first row
    assert out['record']['forces']['rewritten_rows'] == 1 and out['record']['forces']['nan_energy_rows'] == 1


def test_attach_refuses_rows_that_do_not_line_up(tmp_path):
    runs = {'b': 3, 'a': 4}
    data = _store(runs, (14, 2))
    _task_files(tmp_path, data, runs)
    data['E'][2] += 1.0
    torch.save(data, tmp_path / 'store.pt')
    with pytest.raises(SystemExit, match='do not line up'):
        F.attach(str(tmp_path), str(tmp_path / 'store.pt'), str(tmp_path / 'out.pt'))
    data['E'][2] -= 1.0
    data['record']['shard_files'] = ['a_train.pt', 'b_train.pt']     # the wrong order: E no longer matches
    torch.save(data, tmp_path / 'store2.pt')
    with pytest.raises(SystemExit):
        F.attach(str(tmp_path), str(tmp_path / 'store2.pt'), str(tmp_path / 'out2.pt'))


def test_live_raw_columns_match_each_groups_chart_width():
    for sg in (2, 14, 19, 61):
        assert len(F.live_columns(sg)) == SF.chart_dim(sg)
    with pytest.raises(NotImplementedError):
        F.live_columns(225)
