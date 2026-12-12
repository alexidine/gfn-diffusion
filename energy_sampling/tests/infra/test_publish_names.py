"""The crystal trainer's published names (publish_names.py): what one report becomes on wandb."""
import pytest

import publish_names as P

pytestmark = pytest.mark.fast


def test_renames_drops_and_unmatched_keys():
    out = P.publish({'samples_per_sec': 480.0, 'Batch Size': 156, 'phase': 1, 'Bwd Frac': 1.0,
                     'lr_bwd': 2.5e-5, 'lr_ctrl/scale': 0.2, 'lr_ctrl/divergences': 0.0,
                     'loss_coeffs/bwd_/mle': 1.0, 'energy_func//temperature': 2.5,
                     'progress/reason': 0.0, 'bwd/mle': 3.0, 'opt/lr': 2.5e-5})
    assert out == {'cost/samples_per_s': 480.0, 'opt/batch_size': 156, 'stage/index': 1, 'stage/w_bwd': 1.0,
                   'opt/divergences': 0.0, 'bwd/mle': 3.0, 'opt/lr': 2.5e-5}


def test_detail_keys_need_the_switch():
    m = {'vram/reserved_mb': 7966.0, 'batch/sizer_phase': 0.0, 'energy/mace_forward_s': 1.2}
    assert P.publish(m) == {}
    assert P.publish(m, detail=True) == {'cost/vram/reserved_mb': 7966.0, 'cost/batch/sizer_phase': 0.0,
                                         'cost/energy/mace_forward_s': 1.2}


def test_merged_counts_sum():
    out = P.publish({'energy/implausible_rows': 1.0, 'energy/mlip_guarded_rows': 2.0,
                     'energy/uma_crash_rows': 3.0, 'energy/uma_crash_calls': 1.0})
    assert out == {'cost/energy/screened_rows': 3.0, 'cost/energy/crash_rows': 3.0,
                   'cost/energy/crash_calls': 1.0}


def test_gated_families():
    # one step kind in the window: the split equals step_s and is not published
    assert P.publish({'train_step_time': 0.3, 'train_step_time_replay': 0.3}) == {'cost/time/step_s': 0.3}
    both = P.publish({'train_step_time_rollout': 0.5, 'train_step_time_replay': 0.2})
    assert both == {'cost/time/step_rollout_s': 0.5, 'cost/time/step_other_s': 0.2}
    # no rollout yet this stage: the zero counts are not published
    assert P.publish({'rollout/n': 0.0, 'rollout/n_z_pin': 0.0}) == {}
    assert P.publish({'rollout/n': 2.0, 'rollout/rate': 0.2}) == {'cost/rollout/n': 2.0, 'cost/rollout/rate': 0.2}
    assert P.publish({'z_cal/frac_of_step': 0.0}, z_cal_on=False) == {}


def test_published_name_is_the_old_run_lookup():
    assert P.published_name('train_step_time') == 'cost/time/step_s'
    assert P.published_name('vram/cached_mb') == 'cost/vram/cached_mb'   # detail keys still map
    assert P.published_name('lr_fused') is None                          # dropped
    assert P.published_name('energy/uma_crash_rows') is None             # merged
    assert P.published_name('bwd/mle') == 'bwd/mle'
