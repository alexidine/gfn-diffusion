"""train.py Modeller._store_energy_readouts: the store's energy distribution by row kind, as excess over each row's
condition floor in kT (store/<kind>/excess_kT_*), on a stub store (tests/crystal/store_stub.py). What each test would
catch: a kind's quantiles read over another kind's rows; the excess not referenced to the row's own condition floor or
not divided by T; a kind with no rows publishing zeros; readouts emitted before any floor exists.

    python -m pytest -q tests/crystal/test_store_energy_readouts.py
"""
import pytest
import torch

from energy_sampling.tests.crystal import store_stub

pytestmark = pytest.mark.fast


def test_quantiles_per_kind_over_the_rows_own_condition_floor():
    m = store_stub.build()
    st, T = m.row_store, float(m.args.energy_config.temperature)
    floor = torch.tensor([-1.0, -2.0, -3.0, -4.0], dtype=torch.float64)
    m._condition_energy_floor = lambda cid: floor[torch.as_tensor(cid).long()]
    out = m._store_energy_readouts()
    hw = st.high_water
    for k, name in ((store_stub.CS.ANCHOR, 'anchor'), (store_stub.CS.CHILD, 'child')):
        at = torch.nonzero(st.kind[:hw] == k).flatten()
        u = -st.log_r[at].double() - floor[st.cid[at].long()] / T
        assert out[f'store/{name}/n'] == at.numel()
        assert out[f'store/{name}/excess_kT_p50'] == pytest.approx(float(torch.quantile(u, 0.5)))
        assert out[f'store/{name}/excess_kT_mean'] == pytest.approx(float(u.mean()))
    assert not any(k.startswith('store/onpolicy/') for k in out)               # no on-policy row yet


def test_nothing_before_a_floor_exists():
    m = store_stub.build()
    m._condition_energy_floor = lambda cid: None
    assert m._store_energy_readouts() == {}
