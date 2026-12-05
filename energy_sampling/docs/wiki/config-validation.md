# Config validation

*Drift: **C** (code-bound). Verified against commit `a637e70`, 2026-09-20; the ten `conformer_*` rule rows and the paragraph after the rule table re-verified on 2026-09-26 against commit `5f4828d` plus uncommitted working-tree changes that are in no commit yet; the `physical_kernel_is_reward_free` row written 2026-11-22 against commit `347921b6` plus the change that adds it; the `conditional_z_settings_are_conditional` paragraph and row written 2026-11-23 against commit `6dc6aa6a` plus the change that adds the fused-stage and forward `freeze_z` conditions; the `row_store_is_well_formed` row and the card's store row sources written 2026-11-23 against commit `ab921158` plus the merge edits. Sources at the end.*

A run is a YAML file. `utils.py::get_train_args` takes one named argument, `--config PATH`, and returns `resolve_derived_config(preflight_config(dict2namespace(load_yaml(path))))`; nothing else in `train.py` reads the file. Between the text on disk and the object the trainer holds, the nested dicts become an `argparse.Namespace` tree, the config is refused if it carries a retired key or a stale state stamp, and values written `auto` become numbers. This page covers those gates, the rules that report without gating, and the versioning that repairs an old file.

## The canonical config

`configs/mk_dev.yaml` carries `cfg:project_state_version` at 10, the run identity, every block the trainer reads, and both protocols under `cfg:protocols` with the live one named in `cfg:protocol`. The generator takes it as the base (`configs/generate.py::CANONICAL`) and stamps its hash into every arm as `canonical_sha` (`configs/generate.py::stamp`, `canonical_hash`); the mode-safety and snapshot suites perturb it rather than a fixture. A key read as `getattr(cfg, 'name', default)` and absent from this file resolves to the fallback, and no reader of the canonical config can see that it exists. Generation itself is [battery-generation](battery-generation.md).

## The load path

```mermaid
flowchart TD
  Y["load_yaml"] --> N["dict2namespace"] --> P["preflight_config"]
  P --> R1{"retired key present?"}
  R1 -- yes --> X1["raise: each key, its reason,<br/>the migrate command"]
  R1 -- no --> SV["_check_state_version"]
  SV -- "ahead of code" --> X2["raise"]
  SV -- "behind code" --> X3["notice at state 1,<br/>raise once CURRENT_STATE_VERSION > 1"]
  SV --> INV["_report_config_invariants:<br/>prints, never raises"]
  INV --> ET{"eval_T == integrator.T?<br/>(conformer configs)"}
  ET -- no --> X4["raise"]
  ET -- yes --> D["resolve_derived_config"]
```

The trajectory length is read by `utils.py::trajectory_T`: `cfg:model.T` (`model.sde.T` in `mk_dev.yaml`), else `cfg:integrator.T`, which the conformer configs set. Off the conformer route, `config_invariants.py::trajectory_length_problems` refuses a top-level `cfg:eval_T` or an `integrator` block, and a missing or non-positive `cfg:model.T` unless `cfg:policy.kind` is `nf`; the rule reports it at load and `train.py::Modeller.init_gfn` raises on it, so an older battery file carrying the old keys still loads for `config_snapshot` comparison. The `eval_T == integrator.T` gate applies where both keys are set, which after that refusal is the conformer route.

`utils.py::resolve_derived_config` takes $T$ from `trajectory_T` and $W$ = `cfg:model.policy_hidden_dim`. Each key in `utils.py::_LR_KEYS` that is `auto`, null or absent (`utils.py::_is_auto`) is overwritten with `cfg:lr_control.seed_lr`, or with a module-level seed when that key is unset, and its name recorded on `args.lr_servo_managed`, since after the overwrite `auto` and an explicit float are the same value; `utils.py::_require_lr_control` then raises if nothing can move a managed rate. `cfg:lr_flow` is not in `_LR_KEYS` and must be an explicit number. `cfg:gradient_norm_clip` under the same `_is_auto` test resolves to `_CLIP_ANCHOR * grad_median(T)/grad_median(25) * sqrt(W/512)`, and raises when $T$ or $W$ is unset; the learning rates need neither. What was derived is printed.

`config_snapshot.py::snapshot` runs that same path and captures what it produced: the resolved tree, `lr_servo_managed` as a per-key boolean map, the resolved periodic-centroid axes (on a `cfg:energy_config.crystal_coordinates` `'fd'` config, the state's rows as a wrapped-or-not map over the space groups' slot layout, `config_snapshot.py::_fd_wrap_rows`, and no axes), and a summary per active stage including effective loss coefficients computed by `protocol.py::StageProtocol.coeffs` over a stub modeller. A config that fails to load returns `load_error` rather than raising. `compare` flattens two snapshots to dotted paths and sorts differences into CHANGED, ADDED, REMOVED and ENVIRONMENT; `_shape_changes` files a path that is a leaf on one side and a subtree on the other as CHANGED, because `Comparison.behaviour_preserved` reads CHANGED only.

`python -m config_snapshot <cfg> --check` calls `contract`, which composes the load, every invariant rule, and the requirement that the active protocol resolve to at least one stage whose coefficients computed without error. It cannot be combined with the comparison or snapshot-output options, and its issue list includes BASELINE violations. On a passing contract it also prints, for every protocol under `cfg:protocols`, `config_snapshot.py::describe_protocol`: one paragraph per stage from `describe_stage`, which reads `_stage_summary` and the `protocol.py::Stage` attributes the summary does not carry. The first sentence names, per branch, the parameters it trains (from the effective `freeze_policy`/`freeze_z`), its data source, its nonzero loss-term weights from `_LOSS_TERMS` and its entry share, or that it carries no loss weight (judged against the stage's `deactivate_threshold`, else `cfg:controller.deactivate_threshold`, as `train.py::Modeller._fwd_gates` is); the second the rollout cadence and triggers, the aligned condition draw, the balance kind and its metrics, any `coeff_schedule` and the flags set true; the third `skip_if`, `on_enter`, the exit terms, `max_steps`, `on_exit` and the successor. Stage keys in `_TAIL_KEYS`, stage `loss_coeffs` overrides outside `_PHRASED_COEFFS` and balance keys the balance clause does not phrase follow verbatim after `also:`. An inactive protocol's coefficients come from `StageProtocol.coeffs` with that protocol selected on a copy of the args. A description that raises prints `DESCRIPTION FAILED` and does not change the exit code.

`python -m config_snapshot <cfg> --card PATH` runs the same `contract` and, on a pass, writes the active protocol as an HTML page through `protocol_card.py::render_html`: a panel per stage with one row per branch (data source, nonzero loss-term weights, trained parameters, share), the pooled term and its centre, then rollout cadence, condition draw, balance, learning-rate schedule, entry actions, flags and exit. `protocol_card.py::stage_card` reads the same `_stage_summary` overlay as `describe_stage`, and `tests/config/test_protocol_card.py` holds the two to the same trained parameters. Three readings go beyond the prose. Each branch's row source carries its selection rule: the stage-1 MLE draw reads `cfg:noised_prior.train_kinds` inside `cfg:noised_prior.window_kT`, while the stage-2 prior buffer is seeded from every scored training row (`train.py::Modeller._prior_buffer_seed_source`) and is static under `cfg:buffers.prior_buffer.static`; the replay row gives the replay buffer's admission, residence, cap and prioritisation. With `cfg:buffers.store.enabled` true, the bwd and replay rows name the store's pools instead (`config_snapshot.py::store_row_sources`). `vg_by_condition` is not a weight: it appears as 'by condition' on the terms it groups (`vg_lb`, `vg_lme`, and forward `emp_z`), and nowhere else. A lexicographic balance whose every rule boosts the default mix, with `anneal_coeffs` already at their targets in `cfg:energy_config.lambda_mix`, reads OFF.

## The invariant rules

`config_invariants.py` holds pure functions of a raw config dict: no torch, no model construction, so they run over a YAML file on disk as readily as over a loaded run. A rule receives the whole config and returns a list of `Violation`, each carrying a severity, the rule's name and a detail string. `ERROR` is a relation wrong under any circumstances; `BASELINE` is a project default a run may knowingly depart from. Stage-scoped rules read `active_stages`, which resolves `cfg:protocol` against `cfg:protocols` and returns `[]` when it cannot, rather than raising.

A rule abstains where it cannot know: `_num` returns `None` for `auto`, and a rule with a `None` input returns `[]`. That does not extend to a key with a code fallback, where an unset key is not an unmade choice but the fallback value. `conditional_z_settings_are_conditional` judges absence for that reason: a stage that sets `tb_z_source` nowhere on a conditional route is reported, because `train.py::Modeller.tb_z_source` falls back to `learned`. A resolved `learned` is not reported on a bwd or replay branch for which `config_invariants.py::_z_head_pinned_by_sidecar` holds; the unset case is reported there as well.

The rules in `config_invariants.py::RULES`, each against the config relation it refuses:

| rule | what it refuses |
|---|---|
| `protocol_selector_resolves` | a selector naming an absent or stageless protocol, which leaves every stage rule vacuous |
| `every_protocol_parses` | a protocol, selected or not, with no stages, with a stage that fails `Stage` parsing, or with a repeated stage name |
| `vargrad_needs_groups` | VarGrad where grouping cannot give 2 rows per group |
| `conditional_z_settings_are_conditional` | unconditional Z settings on a conditional route, except `learned` on a bwd or replay branch at `tb` > 0 and `freeze_z` > 0.5 on a fused `cfg:stage.fwd_z_sidecar` stage whose forward `freeze_z` is not above 0.5 (BASELINE) |
| `energy_reference_is_consistent` | `cfg:energy_config.energy_reference` outside null and `seed_min`; `cfg:condition_log_z.untrusted_z` outside `head` and `global`; `global` with a null reference; a reference with `cfg:temperature_conditioning` true |
| `heldout_gate_is_well_formed` | a `cfg:heldout_gate` block that `progress_metrics.py::parse_heldout_gate` refuses: an unknown key, an empty `source`, `evals` or `smooth` not an integer of at least 1, `nats` negative; `train.py::Modeller.__init__` raises on the same block |
| `auto_lr_requires_lr_control` | an `auto` rate with no `lr_control` block, or with `cfg:lr_control.mode` other than `fixed` (absent reads as `fixed`) |
| `lr_control_is_well_formed` | `cfg:lr_control.mode` other than `fixed` (absent reads as `fixed`; `bracket` was deleted 2026-10-28); a negative `cfg:lr_control.hard_failure.cruise_settle_steps`; no `cfg:lr_control.schedule` (on the conformer route the keys it replaced stand in for it, and carrying both is refused); a schedule `config_invariants.py::lr_schedule_problems` refuses; a non-hold `steps: null` segment run by a stage with no `max_steps` and no `lr_schedule` of its own |
| `lr_schedule_replaces_burn_in_keys` | off the conformer route, any key of `config_invariants.py::LR_SCHEDULE_REPLACED_KEYS` (`burn_in_steps`, `burn_in_scale`, `promotion_ramp_steps`, `fixed_scale`) under `lr_control`; `controller.py::LRController._check_schema` raises on the same condition |
| `lr_bracket_keys_are_retired` | off the conformer route, any key of `config_invariants.py::LR_CONTROL_RETIRED_KEYS` under `lr_control` (the deleted bracket's grid, trial, confirmation, re-bracket and bias-correction keys); `controller.py::LRController._check_schema` raises on the same condition |
| `periodic_centroids_needs_one_crystal_space_group` | that feature with other than one crystal space group (abstains on `cfg:energy_config.crystal_coordinates` `'fd'`, where it is not read) |
| `loaded_data_paths_are_not_null` | `prior_path` or `molecules_path` null where a loader `torch.load`s them |
| `lr_probe_is_retired` | an `lr_probe` block, gated here rather than by a transition |
| `trajectory_length_is_model_T` | off the conformer route and where `cfg:energy_function` is set: a top-level `cfg:eval_T` or an `integrator` block, or, unless `cfg:policy.kind` is `nf`, `cfg:model.T` absent or not a positive integer (`config_invariants.py::trajectory_length_problems`); `train.py::Modeller.init_gfn` raises on the same condition |
| `step_cadence_keys_are_retired` | off the conformer route, `cfg:figs_period` or `cfg:xcond_eval.period` present, null included (`config_invariants.py::STEP_CADENCE_KEYS`; replaced by `cfg:figs_every_n_evals` and `cfg:xcond_eval.every_n_evals`); `train.py::Modeller.init_gfn` raises on the same condition |
| `ema_decay_is_conformer_only` | off the conformer route, a non-null `cfg:ema_decay`: only ConformerModeller keeps an EMA model (`utils.py::keeps_ema_copy`), and `train.py::Modeller.init_gfn` raises on the same condition |
| `exit_patience_is_reachable` | a patience counting more metric writes than the schedule produces; a patience above 1 on a metric written less often than the exit tick (BASELINE) |
| `exit_bar_is_within_measured_range` | a bar outside its metric's measured range, or within one sigma of the measured minimum (BASELINE) |
| `util_target_actuable` | `batch_util_target` with growth off, no headroom, or outside the fraction range |
| `figs_period_fires` | on the conformer route, `figs_period` not a multiple of `eval_period` |
| `batch_ceiling_above_floor` | `max_batch_size` below `batch_size` |
| `dplr_is_well_formed` | `dplr_rho_max` outside $[0,1)$; DPLR unmasked where angular dims are implied |
| `deactivate_threshold_is_sane` | a threshold at or above 1/3, which can empty a three-way split |
| `pinned_frac_matches_fracs` | `balance.pinned.<mode>` disagreeing with the stage's `fracs.<mode>` |
| `effective_batch_meets_baseline` | an effective batch below `MIN_EFFECTIVE_BATCH` (BASELINE) |
| `fwd_rollout_cadence_is_well_formed` | a cadenced stage whose other settings undo the cadence; `fwd_rollout_triggers` with an unknown or negative bar, or armed on a stage with no cadence; the retired stage key `fwd_rollout_drift_max` |
| `z_fill_mode_is_well_formed` | a malformed fill mode, variance, reset or `fill_from_eval` |
| `batch_root_forward_is_well_formed` | `tb_z_source: batch_root` on bwd or replay, with no cadence, or with the forward policy frozen |
| `replay_seat_is_well_formed` | the replay-seat keys, an audit twin of `Modeller.set_loss_coeffs` |
| `physical_kernel_is_reward_free` | `cfg:noised_prior.live_kernel` `'physical'` on a `bwd_sampling_mode` `'dataset'` stage that reads log R, an audit twin of `Modeller.set_loss_coeffs` |
| `condition_draw_is_well_formed` | the two condition draws, likewise |
| `row_store_is_well_formed` | an enabled `cfg:buffers.store` off `model.kind` nf, beside a setting it does not serve, or with an unknown or malformed key: the full list is `config_invariants.py::row_store_problems`, grouped under Refusals in [row-store](row-store.md). `config_invariants.py::row_store_settings` returns `None` for a block whose `enabled` is not true, before reading any other key. `train.py::Modeller.init_row_store` raises on its ERRORs ([row-store](row-store.md)) |
| `crystal_prior_model_is_retired` | off the conformer route: a non-null `cfg:prior_model_name`; `cfg:buffers.prior_buffer.source` other than `anchors`, absence included (code default `prior_model`); `skip_if: prior_loaded` or a `snapshot_prior` action in an active stage |
| `conformer_dplr_is_off_on_a_set` | DPLR under a set policy; DPLR under a flat policy over a `cfg:molecules_path` set (BASELINE) |
| `conformer_set_policy_is_conditioned` | a set policy over a set without `cfg:embedding_conditioning`; under a conditional set policy, a `cfg:embedding_conditioning_dim` that is not a positive even integer |
| `conformer_level_and_force_field_are_stated` | `cfg:energy_config.level` absent or outside `ConformerTorsions.LEVELS`; `cfg:energy_config.force_field` absent or null |
| `conformer_energy_config_keys_are_read` | an `energy_config` key outside the `ConformerTorsions.__init__` signature, `_NON_ENERGY_KEYS` and `temperature` |
| `conformer_protocol_omits_snapshot_prior` | `snapshot_prior` in an active stage's `on_enter` or `on_exit` |
| `conformer_prior_model_name_is_null` | a non-null `cfg:prior_model_name` |
| `conformer_set_policy_is_not_scrambled` | `scramble_conditions` in an active stage under a set policy |
| `conformer_set_clips_energy` | a set with `cfg:energy_config.energy_clip` null or absent (BASELINE) |
| `conformer_set_xcond_is_off` | `cfg:xcond_eval.enabled` on a conditional set (BASELINE) |
| `conformer_set_policy_is_not_compiled` | a truthy `cfg:compile_policy` under a set policy (BASELINE) |

The ten `conformer_*` rules return `[]` unless `cfg:energy_function` is in `_CONFORMER_ENERGY_FUNCTIONS` (`conformer_torsions`), so no crystal verdict moves. They call a config whose `cfg:molecules_path` is a non-empty string a *set*. Whether a set is a carrier (members padded to one width) depends on the conditions file's contents, which a torch-free rule cannot read, so the clauses whose hazard exists only on a carrier or above some member count are BASELINE, `conformer_set_policy_is_not_compiled` is BASELINE, and the rest are ERROR.

`conformer_level_and_force_field_are_stated` and `conformer_energy_config_keys_are_read` take their vocabulary from `config_invariants.py::_conformer_energy_contract`, which parses by AST `energies/conformer_torsions.py::ConformerTorsions.__init__`, `ConformerTorsions.LEVELS` and `conformer_modeller.py::_NON_ENERGY_KEYS`, the sets `ConformerModeller.init_energy_function` filters `energy_config` with. The second rule also admits `temperature`, which that route drops and `utils.py::problem_slug` reads. A source file that is missing or has lost the expected shape is reported as an ERROR saying the check did not run. An admitted key is not necessarily read: `init_energy_function` overwrites four constructor parameters, `device`, `temperature_conditioning`, `embedding_conditioning` and `embedding_conditioning_dim`, from the top-level config, so an `energy_config` value for one of them passes the rule and is not used. `reference_positions` is also a constructor parameter and passes the rule, and `init_energy_function` exits when `energy_config` carries it.

`conformer_set_policy_is_not_compiled` is labelled a working assumption in its docstring, with a cluster measurement of compile on this route named as the condition for revisiting it. At init, `ConformerModeller._refuse_compiled_set_policy` raises on every truthy setting this rule reports, the quoted strings `'off'` and `'false'` included. `tests/config/test_conformer_route_rules.py` shows each rule firing alone on a one-key change to a minimal conditional conformer config, and every rule staying silent on `configs/mk_dev.yaml`.

One rule set, three severities by entry point. At load, `utils.py::_report_config_invariants` prints everything, raises nothing, and swallows its own exception. At generation, `configs/generate.py::validate` makes ERROR fatal and returns BASELINE for reporting. Under `--check`, both are failures.

## Retired keys

`utils.py::_RETIRED_KEYS` maps 68 dotted paths to the reason each was deleted. `preflight_config` walks every one with `_walk_key` and raises if any is present, naming each key with its reason and pointing at `python -m config_state migrate`. The check is at load, not at first use, and is a hard failure rather than a warning.

Because the key is refused at load, it is absent from every loadable config by construction, so runtime code reading one through `getattr(cfg, key, False)` sits behind a branch that can never be taken. `tests/config/test_no_gating_on_retired_keys.py` reconstructs dotted paths from the AST of twelve runtime modules and fails on any such read, matching by path rather than by leaf because a relocated entry's leaf is live at its new home.

## Project state and migrations

`config_state.py` holds the semantic history and the executable migrations as one artifact. `CHANGES` is a tuple of `Change` records, each carrying the state it landed in, a summary, components, invariants and validation. A change carries a `Transition` if and only if it moves the state integer, the test being whether a config or checkpoint written before it could be read wrong afterwards: a rename, a removal, a reinterpretation, a default whose meaning moved, but not a bug fix or a refactor. `CURRENT_STATE_VERSION` is the maximum state over `CHANGES`, currently 10, derived rather than written as a literal.

A `Transition` carries `added`, `renamed`, `removed`, `manual`, `moved` and an optional `migrate_fn`. `migrate` deep-copies the config and applies each transition between the declared and target states in add, rename, remove order, then the escape hatch, then the version stamp. Keys in `manual` are left as found and reported in `MigrationReport.needs_judgment`, and the CLI refuses `--write` while any item needs judgment; `moved` is declaration only, because `removed` pops before `migrate_fn` runs. A config ahead of the code raises in both `migrate` and `_check_state_version`; behind the code it is a printed notice while `CURRENT_STATE_VERSION` is 1 and a raise thereafter, so at state 10 a stale stamp is fatal at load. `render_history_markdown` generates `docs/change_history.md`, and `tests/config/test_config_state.py` fails when that file is stale.

## Absence

An absent key is the code's fallback. An absent block is a disabled feature, with no error: `grad_clip_guard.py::GradClipGuard.from_config` returns a disabled guard for a `None` config, so a config with no `cfg:grad_clip_guard` block runs on the static `cfg:gradient_norm_clip` bar; `train.py` reads `getattr(self.args, 'z_calibration', None)` at five sites, of which four return early on `None` and `train.py::Modeller.replay_in_play` reads `mode` off the block with a `None` default; a stage with no `lr_sensor` block runs no sensor, which `config_snapshot.py::_stage_summary` records as the string `absent (no sensor)` so that a dropped block reads as a CHANGED value. An *unknown* key inside such a block is a hard error, in `GradClipGuard.from_config`, in `protocol.py::Stage.__init__`'s closed key set, and in `StageProtocol.coeffs` for an override with no base entry, while the block's absence is checked nowhere.

## Identity and paths

Problem identity is a separate axis: `utils.py::get_problem_definition` versions what problem is being solved so a resume can refuse a checkpoint trained under different physics, and a migration across `cfg:project_state_version` leaves it untouched ([checkpoints-and-resume](checkpoints-and-resume.md)).

Nothing in the load path or the rules judges whether a path is reachable from the machine that will run the config. `loaded_data_paths_are_not_null` refuses an explicitly null `cfg:prior_path` or `cfg:molecules_path` and states that absent is not null; no rule tests where a path string points, so a drive-letter path is refused nowhere in the load path. The shared generator performs no drive-letter scan, and `assert_no_local_paths` is defined separately in fourteen battery `make.py` files under `configs/`.

## Owner choices

*No owner decision recorded yet. Three buckets: bullets bitten, design choices, priorities.*

## Config keys

`cfg:project_state_version`, `cfg:protocol`, `cfg:protocols`, `cfg:model.T`, `cfg:integrator.T`, `cfg:eval_T`, `cfg:policy.kind`, `cfg:model.policy_hidden_dim`, `cfg:lr_policy`, `cfg:lr_back`, `cfg:lr_replay`, `cfg:lr_fused`, `cfg:lr_flow`, `cfg:lr_control.seed_lr`, `cfg:lr_control.mode`, `cfg:lr_control.schedule`, `cfg:gradient_norm_clip`, `cfg:grad_clip_guard`, `cfg:z_calibration`, `cfg:prior_path`, `cfg:molecules_path`, `cfg:energy_function`, `cfg:batch_size`, `cfg:max_batch_size`, `cfg:grow_batch_size`, `cfg:batch_util_target`, `cfg:figs_period`, `cfg:figs_every_n_evals`, `cfg:xcond_eval.period`, `cfg:xcond_eval.every_n_evals`, `cfg:eval_period`, `cfg:model.dplr_rank`, `cfg:model.dplr_mask_angular`, `cfg:model.periodic_centroids`, `cfg:space_groups`, `cfg:fwd_loss_coeffs.tb_z_source`, `cfg:model.policy_kind`, `cfg:embedding_conditioning`, `cfg:embedding_conditioning_dim`, `cfg:energy_config.{level, force_field, energy_clip}`, `cfg:energy_config.energy_reference`, `cfg:condition_log_z.untrusted_z`, `cfg:temperature_conditioning`, `cfg:prior_model_name`, `cfg:compile_policy`, `cfg:xcond_eval.enabled`, `cfg:heldout_gate`.

Code: `utils.py::get_train_args`, `load_yaml`, `dict2namespace`, `preflight_config`, `resolve_derived_config`, `_RETIRED_KEYS`, `_walk_key`, `_check_state_version`, `_report_config_invariants`, `_require_lr_control`, `_LR_KEYS`, `_is_auto`, `get_problem_definition`; `config_snapshot.py::snapshot`, `contract`, `compare`, `flatten`, `_shape_changes`, `_stage_summary`, `describe_stage`, `describe_protocol`, `_LOSS_TERMS`, `_PHRASED_COEFFS`, `_TAIL_KEYS`, `Comparison.behaviour_preserved`; `config_invariants.py::check`, `errors`, `RULES`, `Violation`, `active_stages`, `row_store_settings`, `store_row_limit`, `_z_head_pinned_by_sidecar`, `STEP_CADENCE_KEYS`, `retired_step_cadence_keys`, and the rules named above; `config_state.py::CHANGES`, `Change`, `Transition`, `migrate`, `MigrationReport`, `render_history_markdown`, `CURRENT_STATE_VERSION`; `configs/generate.py::CANONICAL`, `canonical_hash`, `stamp`, `validate`; `grad_clip_guard.py::GradClipGuard.from_config`; `protocol.py::Stage.__init__`, `StageProtocol.coeffs`; `train.py::Modeller.set_loss_coeffs`, `Modeller.tb_z_source`, `Modeller.replay_in_play`, `Modeller.init_gfn`; `tests/config/test_no_gating_on_retired_keys.py`; `config_invariants.py::_conformer_energy_contract`, `_CONFORMER_ENERGY_FUNCTIONS`; `conformer_modeller.py::_NON_ENERGY_KEYS`, `ConformerModeller.init_energy_function`, `ConformerModeller._refuse_compiled_set_policy`; `energies/conformer_torsions.py::ConformerTorsions.__init__`, `ConformerTorsions.LEVELS`; `utils.py::problem_slug`; `tests/config/test_conformer_route_rules.py`.

## Could be tooling

Coverage of the canonical config is mechanical from what is already here: an AST walk collecting every `getattr(X, 'name', default)` where `X` is a config object, resolved to a dotted path the way `test_no_gating_on_retired_keys.py` already resolves receivers, set-differenced against the flattened keys of `configs/mk_dev.yaml`. Every name in the difference is a live key with a silent default, and the walk also yields each fallback, which is what a rule needs in order to judge absence. Absent blocks fall out of the same walk, as receivers read with a `None` default and an early return. Path reachability is the third: one drive-letter scan in `configs/generate.py` replaces the per-battery copies.

## Sources

The code above, read at the stamped commit, and `configs/mk_dev.yaml` and `docs/change_history.md` as they stand there. Memory files located the code and were not used as evidence: feedback_mk_dev_carries_every_live_key, feedback_invariants_must_judge_absence, feedback_no_runtime_gate_on_a_retired_key, project_config_snapshot_drift_audit, project_infrastructure_stabilization, project_local_paths_pass_local_preflight.
