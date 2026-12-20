"""The crystal trainer's published names (publish_names.py): what one report becomes on wandb."""
from pathlib import Path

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
    assert P.publish({'z_cal/frac_of_step': 0.0}) == {}                     # z bookkeeping: level 4


def test_published_name_is_the_old_run_lookup():
    assert P.published_name('train_step_time') == 'cost/time/step_s'
    assert P.published_name('vram/cached_mb') == 'cost/vram/cached_mb'   # detail keys still map
    assert P.published_name('lr_fused') is None                          # dropped
    assert P.published_name('energy/uma_crash_rows') is None             # merged
    assert P.published_name('bwd/mle') == 'bwd/mle'


def test_tb_sets_publish_under_the_five_eval_set_names():
    """Level 2: forward draws on training / held-out molecules, and the three stored-crystal sets."""
    assert P.published_name('eval_fwd/tb_err') == 'eval_fwd_train/tb_err'
    assert P.published_name('eval_test/tb_err') == 'eval_fwd_test/tb_err'
    assert P.published_name('eval_bwd/tb_err') == 'eval_bwd_train/tb_err'
    assert P.published_name('eval_bwd/mle') == 'eval_bwd_train/mle'
    assert P.published_name('eval_test/mle_ref') == 'eval_bwd_test/mle_ref'        # stored crystals, not draws
    assert P.published_name('eval_bwd/mle_heldout_rows_p90') == 'eval_bwd_heldout/mle_p90'
    assert P.published_name('eval_bwd/mle_heldout_gap') == 'eval_bwd_heldout/mle_gap'
    assert P.published_name('eval_bwd_test/tb_resid') == 'eval_bwd_test/tb_resid'
    assert P.published_name('sg14/eval_fwd/jensen_z') == 'sg/eval_fwd_train/logz_meanlog_sg14'


def test_tb_statistics_one_list_estimator_in_the_log_z_name():
    assert P.published_name('fwd/emp_z') == 'fwd/logz_lme'
    assert P.published_name('eval_test/jensen_z') == 'eval_fwd_test/logz_meanlog'
    # log Z estimates only on the policy's own draws; backward and replay sets keep tb_resid as their level
    for writer in ('bwd', 'replay', 'eval_bwd', 'eval_bwd_heldout', 'eval_bwd_test', 'eval_bwd_test_random',
                   'eval_bwd_test_scaffold', 'sg14/eval_bwd', 'sg14/replay'):
        for stat in ('emp_z', 'jensen_z'):
            assert P.published_name(f'{writer}/{stat}') is None, (writer, stat)
        assert P.published_name(f'{writer}/tb_resid') is not None, writer
    raw = {'eval_bwd/jensen_z': -1.0, 'eval_fwd/jensen_z': -3.0}
    from train import eval_gaps
    out = P.publish({**raw, **eval_gaps(raw)})
    assert out['top/J_b_minus_J_f'] == 2.0 and 'eval_bwd_train/logz_meanlog' not in out
    for kept in ('scatter_err', 'slope_err', 'intercept_err', 'r2', 'relative_under', 'relative_under_wcen',
                 'relative_under_rise150', 'under_coverage_rise150', 'tb_err_worst', 'vg_lb', 'loss'):
        assert P.published_name(f'bwd/{kept}') == f'bwd/{kept}'
    for dropped in ('huber_z', 'tb_resid_clipped', 'z_gap', 'r2_unexplained', 'resid_p95', 'ess_frac', 'logpf_mean',
                    'vg_n_groups', 'tb_train_rows', 'mle_anchors_ref', 'mle_mol_crystals'):
        assert P.published_name(f'eval_bwd/{dropped}') is None, dropped
    assert P.published_name('tb_gap') is None and P.published_name('tb_resid_std') is None


def test_logw_std_gives_way_to_the_within_condition_spread():
    out = P.publish({'eval_fwd/logw_std': 1.0, 'eval_fwd/logw_std_within': 2.0, 'fwd/logw_std': 3.0})
    assert out == {'eval_fwd_train/logw_std_within': 2.0, 'fwd/logw_std': 3.0}


def test_level3_sample_match_store_xcond_names():
    assert P.published_name('Excess Energy Nats P50') == 'sample/excess_kT_p50'
    assert P.published_name('sg14/Reasonable Sample Fraction') == 'sg/sample/reasonable_frac_sg14'
    assert P.published_name('eval_test/Reasonable Sample Fraction') == 'eval_fwd_test/reasonable_frac'
    assert P.published_name('Total Var') == 'sample/latent_var'
    assert P.published_name('Effective Dimension') == 'sample/effective_dim'
    assert P.published_name('wass_debiased') == 'match/wass'
    assert P.published_name('w1r/worst') == 'match/w1r_worst'
    assert P.published_name('store/child/excess_kT_p90') == 'store/child/excess_kT_p90'
    assert P.published_name('data/mle_passes') == 'draw/mle_passes'
    assert P.published_name('xcond/accuracy') == 'xcond/own_cond_top1'
    for dropped in ('wass', 'wass_null', 'w1r/n_live', 'w1e/median', 'E/ref_median', 'Nonthermal Fraction',
                    'Cond Reasonable Bar', 'Forward TB Residual vs R', 'Backward VG Error', 'Reduction Energy'):
        assert P.published_name(dropped) is None, dropped
    detail = {'store/anchors': 1, 'xcond/row_frac': 0.1, 'Mean density_energy': 2.0, 'live_kernel/physical_redrawn': 3}
    assert P.publish(detail) == {}
    assert set(P.publish(detail, detail=True)) == {'store/anchors', 'xcond/row_frac', 'sample/mean_density_energy',
                                                   'store/live_kernel_physical_redrawn'}


def test_level4_z_discovery_traj_gradient_names():
    assert P.published_name('zsg/head_p_sg14') == 'zsg/head_p_sg14'
    assert P.published_name('zsg_test/head_entropy_nats') == 'zsg_test/head_entropy_nats'
    for dropped in ('zsg/head_level_sg2', 'tracker/z_bias_rms', 'zmatch/delta_mean', 'z_fill/eval_refused_head',
                    'condition_log_z_gap_hist', 'condition_tb_err_median', 'log Z learned', 'sg2/log_Z_learned',
                    'mmd_mean', 'nn_sep_max', 'fwd_outside_bwd_auc', 'policy_ratio_std', 'fwd Mean F Rho',
                    'lr_bracket/phase'):
        assert P.published_name(dropped) is None, dropped
    assert P.published_name('condition_minima_rate_ema') == 'store/minima_rate'
    assert P.published_name('condition_best_energy_median') == 'store/best_energy_median'
    assert P.published_name('bwd Mean B Drift') == 'traj/bwd_drift_b'
    assert P.published_name('fwd Mean F Var') == 'traj/fwd_var_f'
    assert P.published_name('nn_sep_final') == 'traj/nn_sep_final'
    assert P.published_name('bwd_outside_fwd_final') == 'traj/bwd_outside_fwd'
    assert P.published_name('grad_norm_pre_clip') == 'opt/grad_norm'
    assert P.published_name('gradclip/fused_tau') == 'opt/clip_threshold_fused'
    assert P.publish({'gradnorm/flow_model': 1.0, 'pooled/pooled_vg': 2.0}) == {}
    assert P.publish({'gradnorm/flow_model': 1.0}, detail=True) == {'opt/gradnorm_flow_model': 1.0}


def test_unbuilt_figures_are_all_unpublished():
    """A figure the crystal trainer stops building must be one it does not publish."""
    for name in P.UNBUILT_FIGURES - {'Cond Frac'}:
        assert P.published_name(name) is None, name
    for name in ('Cond Reasonable Frac', 'Cond Nonthermal (equipartition) Frac'):
        assert P.published_name(name) is None, name


def test_overfit_reading_keys():
    """The row store's overfit readings and controllers (overfit_control.py): tether keys under cost/rollout/ without
    the rollout/ gate, the readings under replay/, fwd/ and store/, the store refresh's rate, action, target and energy
    rows under store/, counts and the stored side's draw and age in detail."""
    out = P.publish({'tether/k_eff': 15.4, 'tether/act': 1.0, 'replay/gap_nats': -2.0, 'replay/misfit_med_nats': 9.0,
                     'fwd/misfit_med_nats': 11.0, 'replay/gap_floor_nats': -1.1, 'replay/gap_readings': 25.0,
                     'replay/gap_stored_drawn_share': 0.4, 'replay/gap_stored_age_steps': 300.0,
                     'store/overfit_nats': 0.3, 'store/overfit_drawn_share': 0.2, 'store/overfit_drawn_nats': 0.6,
                     'store/twin_rows': 8192.0, 'store/overfit_pairs': 4000.0, 'store/growth_dropped': 0.0,
                     'store/refresh_n': 41.6, 'store/refresh_act': 1.0, 'store/overfit_target_nats': 0.1,
                     'store/refresh_rows': 9000.0, 'store/refresh_kept': 3.0, 'store/refresh_dropped': 0.0,
                     'store/refresh_replaced': 8000.0, 'store/refresh_twins': 900.0, 'energy/rows': 2200.0})
    assert out == {'cost/rollout/k_eff': 15.4, 'cost/rollout/tether_act': 1.0, 'replay/gap_nats': -2.0,
                   'replay/misfit_med_nats': 9.0, 'fwd/misfit_med_nats': 11.0, 'replay/gap_floor_nats': -1.1,
                   'store/overfit_nats': 0.3, 'store/overfit_drawn_share': 0.2, 'store/twin_rows': 8192.0,
                   'store/refresh_n': 41.6, 'store/refresh_act': 1.0, 'store/overfit_target_nats': 0.1,
                   'store/refresh_rows': 9000.0, 'cost/energy/rows': 2200.0}
    for k in ('replay/gap_readings', 'replay/gap_stored_drawn_share', 'replay/gap_stored_age_steps',
              'store/overfit_drawn_nats', 'store/overfit_pairs', 'store/growth_dropped', 'fwd/resid_signed_med_nats',
              'replay/resid_signed_med_nats', 'store/refresh_kept', 'store/refresh_dropped', 'store/refresh_replaced',
              'store/refresh_twins'):
        assert P.published_name(k) == k                                              # detail
        assert k not in P.publish({k: 1.0})
        assert P.publish({k: 1.0}, detail=True) == {k: 1.0}


def test_space_group_splits_share_one_section():
    assert P.published_name('sg2/eval_bwd/tb_resid') == 'sg/eval_bwd_train/tb_resid_sg2'
    assert P.published_name('sg61/store_share') == 'sg/store_share_sg61'
    assert P.published_name('sg14/fwd/tb_err') == 'sg/fwd/tb_err_sg14'
    assert P.publish({'sg2/bwd/mle': 1.0}) == {'sg/bwd/mle_sg2': 1.0}


def test_level5_constant_keys_out_draw_section_xcond_names():
    for dropped in ('Cond Reasonable Worst', 'eval_test/Cond Reasonable Worst', 'Cond Nonthermal (equipartition) Worst',
                    'eval_bwd/over_coverage', 'bwd/over_coverage', 'eval_bwd_heldout/over_coverage', 'store/epoch'):
        assert P.published_name(dropped) is None, dropped
    assert P.published_name('eval_fwd/over_coverage') == 'eval_fwd_train/over_coverage'
    assert P.publish({'eval_bwd/mle_nonfinite_frac': 0.0}) == {}
    assert P.published_name('store/replay_draw_age_mean') == 'draw/replay_age_mean'
    assert P.published_name('data/mle_passes') == 'draw/mle_passes'
    assert P.published_name('store/onpolicy') == 'store/policy_rows'
    assert P.published_name('store/onpolicy/excess_kT_p50') == 'store/policy/excess_kT_p50'
    assert P.published_name('xcond/accuracy') == 'xcond/own_cond_top1'
    assert P.published_name('xcond/diag_lift_nats') == 'xcond/own_cond_lift'
    assert P.published_name('xcond/interaction_frac') == 'xcond/cond_dependence_frac'
    assert P.publish({'nn_sep_final': 0.3, 'xcond/noise_sd': 0.0}, exact_density=True) == {}
    assert P.publish({'xcond/noise_sd': 0.2}, detail=True) == {'xcond/noise_sd': 0.2}


def test_topline_copies_the_first_present_source():
    out = P.publish({'eval_fwd/jensen_z': -3.0, 'gap/nll_new_molecules': 0.2,
                     'gap/nll_unseen_crystals': 0.1, 'fwd/tb_err': 1.5, 'top/J_b_minus_J_f': 0.7})
    assert out['top/J_f'] == -3.0 and out['top/gap_nll_new_molecules'] == 0.2
    assert out['top/gap_nll_unseen_crystals'] == 0.1
    assert out['top/tb_err_fwd'] == 1.5 and out['top/J_b_minus_J_f'] == 0.7
    assert out['eval_fwd_train/logz_meanlog'] == -3.0                         # the source is still published too
    assert 'top/tb_err_replay' not in out


def test_xcond_settings_go_to_the_config_not_the_stream():
    for k in P.CONFIG_KEYS:
        assert P.published_name(k) is None, k
    assert P.publish({'xcond/n_conditions': 20, 'xcond/accuracy': 0.9}) == {'xcond/own_cond_top1': 0.9}


def test_the_trainer_writes_the_settings_to_the_config_once_per_value(monkeypatch):
    """Modeller._log_metrics: the CONFIG_KEYS go to the run config (again only when a value changes) and the rest to
    wandb.log under their published names."""
    from types import SimpleNamespace
    import energy_sampling.train as T
    logged, configs = [], []
    run = SimpleNamespace(config=SimpleNamespace(update=lambda d, allow_val_change=False: configs.append(dict(d))))
    monkeypatch.setattr(T, 'wandb', SimpleNamespace(run=run, log=lambda m, step=None, commit=True: logged.append(m)))
    m = T.Modeller.__new__(T.Modeller)
    m.args, m.step_ind, m.gfn_model = SimpleNamespace(log_detail=False), 10, SimpleNamespace(log_density=None)
    m._log_metrics({'xcond/n_conditions': 20, 'xcond/accuracy': 0.5})
    m._log_metrics({'xcond/n_conditions': 20, 'xcond/accuracy': 0.6})
    m._log_metrics({'xcond/n_conditions': 30})
    assert configs == [{'xcond/n_conditions': 20}, {'xcond/n_conditions': 30}]
    assert all('xcond/n_conditions' not in x for x in logged) and logged[0]['xcond/own_cond_top1'] == 0.5


def test_every_key_is_logged_on_the_global_step(monkeypatch):
    """Modeller._log_metrics: wandb's own step is global_step = step_ind + step_offset, so after a weights-only load
    (step_offset > 0) a chart on _step and one on global_step read the same axis, and on a fresh run or a full resume
    (step_offset 0) both are step_ind."""
    from types import SimpleNamespace
    import energy_sampling.train as T
    calls = []
    monkeypatch.setattr(T, 'wandb', SimpleNamespace(run=None, log=lambda m, step=None, commit=True: calls.append((m, step))))
    for offset, want in ((0, 10), (235340, 235350), (None, 10)):
        m = T.Modeller.__new__(T.Modeller)
        m.args, m.step_ind, m.gfn_model = SimpleNamespace(log_detail=False), 10, SimpleNamespace()
        if offset is not None:
            m.step_offset = offset
        m._log_metrics({'eval_fwd/tb_err': 1.0, 'top/J_b_minus_J_f': 0.5})
        logged, step = calls[-1]
        assert step == want and logged['global_step'] == want


def test_config_diff_lists_only_the_settings_that_differ(tmp_path):
    from energy_sampling.train import config_diff, _flat_config
    from types import SimpleNamespace
    assert _flat_config(SimpleNamespace(a=1, b=SimpleNamespace(c=[1, 2], d='x'))) == {'a': 1, 'b_c': [1, 2], 'b_d': 'x'}
    canon = Path(__file__).resolve().parents[2] / 'configs' / 'mk_dev.yaml'
    text = canon.read_text(encoding='utf-8')
    assert config_diff(canon, canon) == {}
    line = next(l for l in text.splitlines() if l.startswith('eval_period:'))
    run = tmp_path / 'run.yaml'
    run.write_text(text.replace(line, 'eval_period: 123', 1), encoding='utf-8')
    assert config_diff(run, canon) == {'eval_period': 123}


def test_mixed_xcond_keys():
    for k in ('xcond/mixed_lift_train', 'xcond/mixed_lift_heldout', 'xcond/mixed_top1_train',
              'xcond/mixed_top1_heldout', 'xcond/heldout_captured_by_train'):
        assert P.published_name(k) == k
        assert P.publish({k: 1.0}) == {k: 1.0}
    for k in ('xcond/mixed_lift_heldout_se', 'xcond/train_captured_by_heldout'):
        assert P.publish({k: 1.0}) == {} and P.publish({k: 1.0}, detail=True) == {k: 1.0}
    assert 'xcond/n_heldout_conditions' in P.CONFIG_KEYS and P.publish({'xcond/n_heldout_conditions': 16.0}) == {}
    for k in ('xcond/mixed_top1_chance', 'xcond/heldout_captured_chance'):
        assert k in P.CONFIG_KEYS and P.publish({k: 0.5}) == {}
