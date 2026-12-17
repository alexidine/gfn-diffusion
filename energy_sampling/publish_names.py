"""The crystal trainer's published wandb names.

The trainer's writers keep their own key names (the tracker, protocol terms and
every in-memory reader use those). `publish` turns one metrics dict into what
`Modeller._log_metrics` sends to wandb: each key is renamed, dropped, published
only under `log_detail`, or summed into a merged key, by the first rule in
`RULES` whose pattern matches the whole key. A key no rule matches is published
unchanged.

The same table is the old -> new lookup for reading runs logged before a rename
(`published_name`, used by analysis/pull.py and analysis/keys.resolve).

Applied to the crystal trainer only (`Modeller._log_metrics` checks the class):
the INN and conformer trainers share the publish code and keep their own names.

Level 1 of the key review (owner, 2026-12-12): timing, throughput, batch, GPU,
energy-call cost, learning rate, stage weights and settings echoes (RULES).
Level 2 (owner, 2026-12-12): TB statistics. Every set a TB statistic is read on
publishes one list of statistics under its set's name (_tb_rule): the training
branches fwd/, bwd/, replay/ and five eval sets,
  eval_fwd_train/    forward draws on training molecules      (writer eval_fwd/)
  eval_fwd_test/     forward draws on held-out molecules      (writer eval_test/)
  eval_bwd_train/    stored training crystals, frozen list    (writer eval_bwd/)
  eval_bwd_heldout/  held-out crystals of training molecules  (writer eval_bwd_heldout/, eval_bwd/mle_heldout_rows*)
  eval_bwd_test/     stored crystals of held-out molecules    (writer eval_bwd_test/, eval_test/mle*)
  eval_bwd_test_random/, eval_bwd_test_scaffold/   the same under cfg:test_crystals_path, by the molecules' split
and sg<g>/<set>/<stat> for the space-group splits.
Level 3 (owner, 2026-12-12): eval-time observables. The forward draws' sample
quality under sample/, their match to the stored crystals under match/, the
store under store/ (its energy quantiles by row kind among the kept keys), xcond/
cut to its readable keys; figures that repeat another are not published.
Level 4 (owner, 2026-12-13): auxiliary observables. Of the Z bookkeeping only the
space-group head's shares and entropy (zsg/, zsg_test/); the tracker's minima
discovery under store/; the forward-backward trajectory diagnostics under traj/,
one copy each; gradient norms and clipping under opt/ (per-module norms in detail).
Level 5 (owner, 2026-12-14): constant keys out (worst-condition shares, backward
over_coverage, traj/ on a one-step policy); the store's draws under draw/; xcond
keys named by meaning; gap/ (held-out minus training) and top/ (the one screen).
"""

from __future__ import annotations

import re
from typing import Optional

DROP = 'drop'
RENAME = 'rename'
DETAIL = 'detail'    # renamed, published only when log_detail is true
MERGE = 'merge'      # summed into the named key with every other key naming it

#: (pattern, action, target). Patterns match the whole key; targets may use the
#: pattern's groups (\1).
RULES = (
    # ---- time and throughput
    (r'initialization_time', RENAME, 'cost/time/init_s'),
    (r'inter_eval_time', RENAME, 'cost/time/between_evals_s'),
    (r'eval_step_time', RENAME, 'cost/time/eval_s'),
    (r'eval_(sampling|figs|wrapup)_time', RENAME, r'cost/time/eval_\1_s'),
    (r'train_step_time', RENAME, 'cost/time/step_s'),
    (r'train_step_time_rollout', RENAME, 'cost/time/step_rollout_s'),
    (r'train_step_time_replay', RENAME, 'cost/time/step_other_s'),
    (r'samples_per_sec', RENAME, 'cost/samples_per_s'),
    (r'updates_per_sec', RENAME, 'cost/updates_per_s'),
    # ---- batch
    (r'Batch Size', RENAME, 'opt/batch_size'),
    (r'batch/oom_events', RENAME, 'opt/oom_events'),
    (r'batch/accum_target', DROP, None),
    (r'batch/(eval_draw|oom_ceiling|oom_min|ceiling_expiries|sizer_retests|sizer_phase|sizer_reason|sizer_rungs'
     r'|med_step_s|sps_rung)', DETAIL, r'cost/batch/\1'),
    # ---- GPU and VRAM
    (r'gpu/(util_recent|util_policy)', RENAME, r'cost/gpu/\1'),
    (r'vram/(live_mb|peak_train_phase_mb)', DROP, None),
    (r'vram/(reserved_mb|cached_mb|peak_train_mb|peak_reserved_mb)', DETAIL, r'cost/vram/\1'),
    # ---- energy calls
    (r'energy/seconds_in_step', DROP, None),
    (r'energy/lambda_mix', RENAME, 'stage/lambda_mix'),
    (r'energy/(calls|rows|seconds|ms_per_sample|frac_of_step|frac_outside_step)', RENAME, r'cost/energy/\1'),
    (r'energy/(implausible_rows|mlip_guarded_rows|mlip_contact_rows)', MERGE, 'cost/energy/screened_rows'),
    (r'energy/(?:mace|uma)_crash_(rows|calls)', MERGE, r'cost/energy/crash_\1'),
    (r'energy/(.+)', DETAIL, r'cost/energy/\1'),
    # ---- learning rate (opt/lr is written at source by ten_step_reporting)
    (r'lr_(fwd|bwd|replay|fused|flow|fused_flow)', DROP, None),
    (r'lr_ctrl/divergences', RENAME, 'opt/divergences'),
    (r'lr_ctrl/(cut|scale|segment|moderate_fires|lr_floored_groups|lr_capped_groups)', DROP, None),
    (r'hot/drawdown', RENAME, 'opt/hot_drawdown'),
    (r'hot/fires_total', RENAME, 'opt/hot_fires'),
    (r'hot/fired', DROP, None),
    # ---- stage
    (r'phase', RENAME, 'stage/index'),
    (r'Fwd Frac', RENAME, 'stage/w_fwd'),
    (r'Bwd Frac', RENAME, 'stage/w_bwd'),
    (r'Replay Frac', RENAME, 'stage/w_replay'),
    (r'protocol/max_steps_frac', DROP, None),
    (r'gates/progress_done|progress/.+|heldout_gate/.+', DROP, None),
    (r'rollout/(.+)', RENAME, r'cost/rollout/\1'),
    # the replay-gap tether (stage.replay_tether): its rollout period and action, written at evaluations under tether/
    # so publish's rollout/ gate (keys published once rollout/rate exists) does not drop them on an off-grid eval
    (r'tether/k_eff', RENAME, 'cost/rollout/k_eff'),
    (r'tether/act', RENAME, 'cost/rollout/tether_act'),
    (r'replay/gap_(readings|stored_drawn_share|stored_age_steps)', DETAIL, r'replay/gap_\1'),
    (r'(fwd|replay)/resid_signed_med_nats', DETAIL, r'\1/resid_signed_med_nats'),
    # ---- level 3: sample quality of the forward draws (sample/)
    (r'Excess Energy Nats P(50|90)', RENAME, r'sample/excess_kT_p\1'),
    (r'sg(\d+)/Excess Energy Nats P50', RENAME, r'sg\1/sample/excess_kT_p50'),
    (r'sg\d+/Excess Energy Nats Mean', DROP, None),
    (r'Excess Energy Nats (Mean|Max|P99)', DETAIL, r'sample/excess_kT_\1'),
    (r'Excess Energy Nats Per DoF (Mean|P50)', DETAIL, r'sample/excess_kT_per_dof_\1'),
    (r'Excess Energy Referenced Fraction', DETAIL, 'sample/excess_referenced_frac'),
    (r'Nonthermal Fraction \(equipartition\)', RENAME, 'sample/nonthermal_frac'),
    (r'Nonthermal Threshold \(equipartition\) Mean', DETAIL, 'sample/nonthermal_bar_mean'),
    (r'Nonthermal Fraction|Nonthermal Threshold', DROP, None),
    (r'(eval_test/)?Cond .+', DROP, None),   # worst-condition shares saturate at 0 / 1 with 0-2 draws a condition
    (r'Reasonable Sample Fraction', RENAME, 'sample/reasonable_frac'),
    (r'sg(\d+)/Reasonable Sample Fraction', RENAME, r'sg\1/sample/reasonable_frac'),
    (r'eval_test/Reasonable Sample Fraction', RENAME, 'eval_fwd_test/reasonable_frac'),
    (r'Mean mol_energy', RENAME, 'sample/energy_mean'),
    (r'Mean Packing Coeff', RENAME, 'sample/packing_mean'),
    (r'Packing Below 0\.55 Fraction', RENAME, 'sample/packing_below_0p55_frac'),
    (r'Packing Below 0\.35 Fraction', RENAME, 'sample/packing_below_0p35_frac'),
    (r'Mean Sample Energy', DETAIL, 'sample/gfn_energy_mean'),
    (r'Mean Sample Reward', DETAIL, 'sample/log_r_mean'),
    (r'Mean (.+)', DETAIL, r'sample/mean_\1'),
    (r'Max (.+)', DETAIL, r'sample/max_\1'),
    (r'Total Mean', RENAME, 'sample/latent_mean'),
    (r'Total Var', RENAME, 'sample/latent_var'),
    (r'Effective Dimension', RENAME, 'sample/effective_dim'),
    (r'Reduced Valid Fraction|Crystal Mean Log Temperature', DROP, None),
    # ---- level 3: the forward draws against the stored crystals (match/)
    (r'wass_debiased', RENAME, 'match/wass'),
    (r'wass|wass_null|wass_anchor.*', DROP, None),
    (r'w1r/(median|worst)', RENAME, r'match/w1r_\1'),
    (r'w1r/.+|w1e/.+', DROP, None),
    (r'E/emarg_(w1_kT|overlap)', RENAME, r'match/emarg_\1'),
    (r'E/.+', DROP, None),
    # ---- level 3: the store (store/) and the data it is drawn from
    # what training draws from the store (draw/), apart from what the store holds (store/; owner, 2026-12-14)
    (r'store/replay_draw_(age|reuse)_mean', RENAME, r'draw/replay_\1_mean'),
    (r'data/mle_passes', RENAME, 'draw/mle_passes'),
    (r'store/bwd_draw_kicked_frac', DETAIL, 'draw/bwd_kicked_frac'),
    (r'store/(bwd_aligned_frac|bwd_target_missing_frac)', DETAIL, r'draw/\1'),
    (r'store/onpolicy_(drawn_frac|draws_mean|per_cond_median)', DETAIL, r'draw/policy_\1'),
    (r'store/replay_w_(.+)', DETAIL, r'draw/replay_w_\1'),
    # on-policy rows: the policy's own rollouts written to the store, the rows replay draws
    (r'store/onpolicy', RENAME, 'store/policy_rows'),
    (r'store/onpolicy_cond_frac', RENAME, 'store/policy_cond_frac'),
    (r'store/onpolicy/(n|excess_kT_p10|excess_kT_p50|excess_kT_p90|excess_kT_mean)', RENAME, r'store/policy/\1'),
    (r'store/(rows|conditions|kicks_drawn|kicks_scored|kick_in_window_frac|conditions_improved'
     r'|overfit_nats|overfit_drawn_share|twin_rows|overfit_target_nats|refresh_n|refresh_act|refresh_rows)', RENAME,
     r'store/\1'),
    (r'store/(anchor|child)/(n|excess_kT_p10|excess_kT_p50|excess_kT_p90|excess_kT_mean)', RENAME, r'store/\1/\2'),
    (r'store/epoch', DROP, None),
    (r'store/(.+)', DETAIL, r'store/\1'),
    (r'eval/pool_(.+)', DETAIL, r'store/eval_pool_\1'),
    (r'live_kernel/(.+)', DETAIL, r'store/live_kernel_\1'),
    # ---- level 3: cross-condition scoring (xcond/)
    (r'xcond/(accuracy_chance|logpost_chance|n_conditions|n_per_condition|n_heldout_conditions|mixed_top1_chance|heldout_captured_chance|skipped)', DROP, None),   # CONFIG_KEYS
    (r'xcond/accuracy', RENAME, 'xcond/own_cond_top1'),
    (r'xcond/diag_lift_nats', RENAME, 'xcond/own_cond_lift'),
    (r'xcond/diag_lift_(se|worst)', RENAME, r'xcond/own_cond_lift_\1'),
    (r'xcond/interaction_frac', RENAME, 'xcond/cond_dependence_frac'),
    # the mixed training + held-out matrix (eval/xcond.py::mixed_xcond_metrics); its _se and the train-side capture
    # share fall to the detail switch below
    (r'xcond/mixed_(lift|top1)_(train|heldout)', RENAME, r'xcond/mixed_\1_\2'),
    (r'xcond/heldout_captured_by_train', RENAME, 'xcond/heldout_captured_by_train'),
    (r'xcond/(.+)', DETAIL, r'xcond/\1'),
    # ---- level 3: figures that repeat another or are not read
    (r'(Forward|Backward) TB Residual vs R|(Forward|Backward) VG Error|Sample Scatter|Crystal Log Temperature'
     r'|Reduction Energy', DROP, None),
    # ---- level 4: Z bookkeeping, of which only the space-group head is read
    (r'zsg(_test)?/head_(p_sg\d+|entropy_nats)', RENAME, r'zsg\1/head_\2'),
    (r'zsg(_test)?/.+', DROP, None),
    (r'tracker/.+|zmatch/.+|z_fill/.+|z_cal/.+|condition_log_z_.+', DROP, None),
    (r'condition_(tb_err|z_bias|z_grad|logw_std)_(hist|median)|Condition Tracker Histograms', DROP, None),
    (r'log Z learned|sg\d+/log_Z_learned', DROP, None),
    (r'pooled/(.+)', DETAIL, r'pooled/\1'),
    # ---- level 4: minima discovery (the tracker's per-condition best energies), under the store
    (r'condition_minima_improved_last_window', RENAME, 'store/minima_improved'),
    (r'condition_minima_rate_ema', RENAME, 'store/minima_rate'),
    (r'condition_minima_depth_rate_ema', RENAME, 'store/minima_depth_rate'),
    (r'condition_best_energy_median', RENAME, 'store/best_energy_median'),
    (r'condition_minima_(.+)', DETAIL, r'store/minima_\1'),
    (r'condition_best_energy_hist', DETAIL, 'store/best_energy_hist'),
    # ---- level 4: forward-backward trajectory diagnostics (traj/), one copy of each
    *((rf'{p} Mean {d} Drift', RENAME, f'traj/{p}_drift_{d.lower()}') for p in ('fwd', 'bwd') for d in ('F', 'B')),
    *((rf'{p} Mean {d} Var', RENAME, f'traj/{p}_var_{d.lower()}') for p in ('fwd', 'bwd') for d in ('F', 'B')),
    (r'(fwd|bwd) Mean F (Diag Var|Rho)', DROP, None),
    (r'(mmd|nn_sep)_final', RENAME, r'traj/\1_final'),
    (r'(mmd|nn_sep)_(mean|max)', DROP, None),
    (r'delta_overlap', RENAME, 'traj/delta_overlap'),
    (r'policy_ratio_mean', RENAME, 'traj/policy_ratio_mean'),
    (r'policy_ratio_std', DROP, None),
    (r'(fwd_outside_bwd|bwd_outside_fwd)_final', RENAME, r'traj/\1'),
    (r'(fwd_outside_bwd|bwd_outside_fwd)_auc', DROP, None),
    # ---- level 4: gradients (opt/); the per-module norms check for dead connections, on demand
    (r'grad_norm_pre_clip', RENAME, 'opt/grad_norm'),
    (r'gradclip/(fused|bwd)_fire_rate', RENAME, r'opt/clip_fire_rate_\1'),
    (r'gradclip/(fused|bwd)_tau', RENAME, r'opt/clip_threshold_\1'),
    (r'gradnorm/nonfinite_steps', RENAME, 'opt/nonfinite_steps'),
    (r'gradnorm/(.+)', DETAIL, r'opt/gradnorm_\1'),
    (r'gradclip/(.+)', DETAIL, r'opt/gradclip_\1'),
    (r'lr_bracket/.+', DROP, None),
    (r'Boltzmann Temp Estimate', RENAME, 'sample/boltzmann_T'),
    # ---- settings: the run config / run summary carry them (Modeller.log_metrics)
    (r'loss_coeffs/.+', DROP, None),
    (r'energy_func/.+', DROP, None),
    (r'dead_rows/probe_verified', DROP, None),
)

_COMPILED = tuple((re.compile(p + r'\Z'), action, target) for p, action, target in RULES)

#: readout settings that cannot move within a run (owner, 2026-12-15): Modeller._log_metrics writes them to the run
#: config when their value changes, and they are not published as series (RULES drops them)
CONFIG_KEYS = frozenset({'xcond/accuracy_chance', 'xcond/logpost_chance', 'xcond/n_conditions',
                         'xcond/n_per_condition', 'xcond/n_heldout_conditions',
                         'xcond/mixed_top1_chance', 'xcond/heldout_captured_chance', 'xcond/skipped'})

#: the topline section (owner, 2026-12-14): top/<name> is a copy of the first of its writer keys the report holds (each
#: also published in its own section); train.py::eval_gaps writes top/fwd_z_gap and top/J_b_minus_J_f itself
TOP = (
    ('top/J_f', ('eval_fwd/jensen_z',)),
    ('top/log_Z_learned', ('bwd/log_Z_learned', 'fwd/log_Z_learned')),
    ('top/tb_err_fwd', ('fwd/tb_err',)),
    ('top/tb_err_bwd', ('bwd/tb_err',)),
    ('top/tb_err_replay', ('replay/tb_err',)),
    ('top/gap_nll_unseen_crystals', ('gap/nll_unseen_crystals',)),
    ('top/gap_nll_new_molecules', ('gap/nll_new_molecules',)),
)

#: figures and histogram arrays the crystal trainer does not build (Modeller passes them to eval_figs as `skip` and
#: gates its own writers on them): every one is dropped above, and building it cost evaluation time
UNBUILT_FIGURES = frozenset({
    'Forward VG Error', 'Backward VG Error', 'Forward TB Residual vs R', 'Backward TB Residual vs R', 'Sample Scatter',
    'Crystal Log Temperature', 'Reduction Energy', 'Condition Tracker Histograms', 'Cond Frac'})

#: level 2: writer set prefix -> published set prefix
_TB_SETS = {'fwd': 'fwd', 'bwd': 'bwd', 'replay': 'replay', 'eval_fwd': 'eval_fwd_train', 'eval_test': 'eval_fwd_test',
            'eval_bwd': 'eval_bwd_train', 'eval_bwd_heldout': 'eval_bwd_heldout', 'eval_bwd_test': 'eval_bwd_test',
            'eval_bwd_test_random': 'eval_bwd_test_random', 'eval_bwd_test_scaffold': 'eval_bwd_test_scaffold'}
#: level 2: statistics no set publishes (Huber-beta copies, identities and derivable differences, tail percentiles,
#: bookkeeping), and the held-out panels' old names (the backward eval sets replace them)
_TB_DROP = re.compile(
    r'(cond_tb_err|tb_resid_clipped|z_grad_worst|huber_z|huber_z_se|huber_z_frac_unclipped|z_gap|emp_z_err'
    r'|jensen_z_err|r2_unexplained|resid_p05|resid_p95|resid_skew|under_coverage_uniform|ess_frac|logpf_mean'
    r'|logpb_mean|logr_mean|box_violation|box_contact_frac|condition_log_z_visited_frac|vg_live_frac|vg_n_groups'
    r'|vg_group_size_mean'
    r'|tb_(?:train|heldout)_rows(?:_std|_std_within)?|tb_heldout_gap|tb_rows(?:_std|_std_within|_gap)?'
    r'|mle_anchors.*|mle_mol_crystals.*)\Z')
#: level 2: statistic renames (the estimator in the name)
_TB_STAT = {'emp_z': 'logz_lme', 'jensen_z': 'logz_meanlog'}
#: the writers whose rows are the policy's own draws: the only sets on which the two pool log Z (mean-log below it,
#: log-mean-exp approaching it from below with more draws). Backward and replay rows come from the store, a file or
#: older policies, so their pooled log w depends on which rows the set holds; their level is tb_resid
_TB_Z_SETS = ('fwd', 'eval_fwd', 'eval_test')
_TB_KEY = re.compile(r'(sg\d+/)?(fwd|bwd|replay|eval_fwd|eval_test|eval_bwd|eval_bwd_heldout|eval_bwd_test'
                     r'|eval_bwd_test_random|eval_bwd_test_scaffold)/(.+)\Z')
#: bare duplicates of eval_fwd_train/tb_resid and eval_fwd_train/logw_std
_TB_BARE_DROP = ('tb_gap', 'tb_resid_std')


def _tb_rule(key: str):
    """(action, target) of a TB-statistic key (level 2), or None for a key outside the TB sets."""
    if key in _TB_BARE_DROP:
        return DROP, None
    m = _TB_KEY.match(key)
    if m is None:
        return None
    sg, writer, stat = m.group(1) or '', m.group(2), m.group(3)
    if _TB_DROP.match(stat):
        return DROP, None
    if stat == 'over_coverage' and writer.startswith(('bwd', 'eval_bwd')):   # 0 on stored rows: no over-sampling
        return DROP, None
    if stat in _TB_STAT and writer not in _TB_Z_SETS:   # pooled log w of rows not drawn from the policy
        return DROP, None
    out_set = _TB_SETS[writer]
    if writer == 'eval_test' and stat.startswith('mle'):        # the held-out molecules' stored crystals
        out_set = 'eval_bwd_test'
    elif writer == 'eval_bwd' and stat.startswith('mle_heldout_'):   # held-out crystals of training molecules
        out_set, stat = 'eval_bwd_heldout', 'mle' + stat[len('mle_heldout_rows'):] if stat.startswith(
            'mle_heldout_rows') else 'mle_gap'
    stat = _TB_STAT.get(stat, stat)
    target = f'{sg}{out_set}/{stat}'
    if stat.endswith('nonfinite_frac'):
        return DETAIL, target
    return (RENAME, target) if target != key else (None, key)

#: Published only while every source key of the pair is present: one alone means
#: every step in the window was of one kind, and it then equals cost/time/step_s.
_STEP_SPLIT = ('train_step_time_rollout', 'train_step_time_replay')


_SG_SPLIT = re.compile(r'sg(\d+)/(.+)\Z')


def _sg_grouped(name: str) -> str:
    """A space-group split sg<g>/<rest> published as sg/<rest>_sg<g>: one wandb section for every group, each
    quantity's groups side by side (owner, 2026-12-13)."""
    m = _SG_SPLIT.match(name)
    return f'sg/{m.group(2)}_sg{m.group(1)}' if m else name


def _rule(key: str):
    action, target = None, key
    for rx, act, tgt in _COMPILED:
        m = rx.match(key)
        if m:
            action, target = act, (m.expand(tgt) if tgt else None)
            break
    else:
        action, target = _tb_rule(key) or (None, key)
    if target is not None:
        grouped = _sg_grouped(target)
        if grouped != key:
            action, target = (action if action in (RENAME, DETAIL, MERGE) else RENAME), grouped
    return action, target


def published_name(key: str) -> Optional[str]:
    """The name a writer key is published under, ignoring the detail switch and
    the gates in `publish`; None for a dropped or merged key. The old -> new
    lookup for runs logged before a rename."""
    action, target = _rule(key)
    if action in (DROP, MERGE):
        return None
    return target if action in (RENAME, DETAIL) else key


def publish(metrics: dict, *, detail: bool = False, exact_density: bool = False) -> dict:
    """The dict to send to wandb for one report. `detail` = config `log_detail`. `exact_density` = the policy has an
    exact density and no trajectory (the one-step NF): the traj/ diagnostics and xcond/noise_sd are 0 by construction
    and not published."""
    out = {}
    split_on = all(k in metrics for k in _STEP_SPLIT)
    rollouts_on = 'rollout/rate' in metrics   # present from the stage's first rollout on
    for key, value in metrics.items():
        if key in _STEP_SPLIT and not split_on:
            continue
        if key.startswith('rollout/') and not rollouts_on:
            continue
        if key.endswith('/logw_std') and key + '_within' in metrics:   # conditional: the within-condition spread
            continue
        action, target = _rule(key)
        if action == DROP or (action == DETAIL and not detail):
            continue
        if exact_density and ((target or '').startswith('traj/') or target == 'xcond/noise_sd'):
            continue
        if action == MERGE:
            out[target] = out.get(target, 0.0) + float(value)
            continue
        out[target if action in (RENAME, DETAIL) else key] = value
    for name, sources in TOP:
        src = next((k for k in sources if k in metrics), None)
        if src is not None:
            out[name] = metrics[src]
    return out
