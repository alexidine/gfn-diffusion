"""
Tests for `tierc_smoke` -- the tier-C instrument.

WHAT THESE ARE FOR. The harness's whole value is that a pass means something, so
the tests that matter are the ones that pin its ability to FAIL. Every check
here was written by breaking the thing it guards and requiring a failure; the
three that came from real defects during the build are marked, because a test
whose bug is hypothetical and one whose bug actually shipped are different
evidence.

The end-to-end behaviour -- null zero, negative control non-zero -- is not
tested here. It needs a GPU, the data drive and ~90 s per run, and it is run as
a command (`python -m tierc_smoke --null <cfg>`), which is the form the plan
asks for. What IS tested here is everything that decides whether that command's
verdict can be believed.
"""
import copy
import math

import pytest

import tierc_smoke as T


# --------------------------------------------------------------- the trap ---

def test_epochs_is_an_absolute_index_not_a_count():
    """`epochs` is where a smoke harness silently measures nothing.

    `trange(init_step, epochs + 1)` runs `epochs - init_step + 1` steps, so the
    budget has to be expressed against the resume step AND carry the -1. A
    warm-started config given a raw count runs zero steps and reports clean."""
    assert T.epochs_for_steps(0, 30) == 29          # trange(0, 30) -> 30 steps
    assert T.epochs_for_steps(6680, 30) == 6709     # not 30, and not 6710
    # The registry's own formula omits the -1; that is the off-by-one this
    # harness has to correct rather than inherit.
    from benchmarks import registry
    w = registry.benchmark(T.BENCHMARK_ID)['work']
    n = w['warmup_steps'] + w['measure_steps']
    assert registry.epochs_for(T.BENCHMARK_ID, 6680) == T.epochs_for_steps(6680, n) + 1


def _trace(n_steps=30, n_logged=3, loss=1.0):
    return {
        'meta': {'executed_steps': n_steps, 'init_step': 0,
                 'epochs': T.epochs_for_steps(0, n_steps),
                 'final_step_ind': T.epochs_for_steps(0, n_steps)},
        'steps': [{'step': i, 'step_type': 'bwd', 'loss': loss + i,
                   'batch_size': 1000, 'lr': {'bwd': 1e-5}}
                  for i in range(n_steps)],
        'logged': [{'step': 10 * i, 'values': {'bwd/loss': 1.0 * i,
                                               'train_step_time': 0.2 + i}}
                   for i in range(n_logged)],
    }


def test_zero_steps_is_reported_as_the_trap_it_is():
    tr = _trace(n_steps=0)
    tr['meta']['executed_steps'] = 0
    ok, msg = T.verify_step_count(tr, 30)
    assert not ok
    assert 'ZERO STEPS' in msg


def test_step_count_verifier_catches_a_short_run():
    tr = _trace(n_steps=30)
    tr['meta']['executed_steps'] = 29
    ok, msg = T.verify_step_count(tr, 30)
    assert not ok and 'executed 29' in msg


def test_step_count_verifier_catches_a_mis_set_epochs():
    """The three readings must AGREE. A budget that is right by accident while
    `epochs` is wrong is a budget that stops being right at the next resume."""
    tr = _trace(n_steps=30)
    tr['meta']['epochs'] = 30                       # the missing -1
    ok, msg = T.verify_step_count(tr, 30)
    assert not ok and 'epochs=30' in msg


def test_step_count_verifier_passes_a_good_run():
    ok, msg = T.verify_step_count(_trace(), 30)
    assert ok, msg


def test_a_record_the_train_step_wrapper_did_not_write_is_caught():
    """THE DEFECT THIS WAS WRITTEN FOR. The fused sub-loss hook fires from
    INSIDE `train_step`, so `recorded_steps[-1]` is still the previous step when
    it runs. Appending on that mismatch turned 1200 executed steps into 2019
    records -- one extra per fused step, and the error is UPWARD, so it reads as
    more work rather than as a broken instrument.

    It also shows why the null had to be re-established at the longer length:
    the 30-step window never leaves the bwd stage, so this hook never fires
    there and no amount of running the short null would have found it."""
    tr = _trace(n_steps=30)
    tr['steps'].append({'step': 29, 'sub_losses': {'bwd': 1.0}})
    tr['meta']['executed_steps'] = 31
    ok, msg = T.verify_step_count(tr, 30)
    assert not ok
    assert 'not written by the train_step wrapper' in msg


# ------------------------------------------------------ capture, not count ---

def test_empty_capture_fails_even_though_the_run_completed():
    """THE DEFECT THIS WAS WRITTEN FOR. The first build of this harness ran all
    30 steps, verified the count, and captured zero metrics: `wandb.init`
    rebinds `wandb.log` and replaced the wrapper. Nothing raised, and two empty
    captures compare equal -- so the null test would have passed and certified
    an instrument that was recording nothing."""
    tr = _trace(n_logged=0)
    ok, msg = T.verify_capture(tr, 30)
    assert not ok
    assert 'detached' in msg


def test_capture_passes_when_the_reporting_grid_is_covered():
    ok, msg = T.verify_capture(_trace(n_steps=30, n_logged=3), 30)
    assert ok, msg


def test_capture_rejects_a_non_finite_loss():
    tr = _trace()
    tr['steps'][7]['loss'] = float('nan')
    ok, msg = T.verify_capture(tr, 30)
    assert not ok and 'non-finite' in msg


def test_capture_rejects_a_step_record_with_no_loss():
    tr = _trace()
    del tr['steps'][3]['loss']
    ok, msg = T.verify_capture(tr, 30)
    assert not ok and 'no loss' in msg


# ------------------------------------------------------------ comparison ----

def test_identical_traces_compare_identical():
    assert T.compare_traces(_trace(), _trace()).identical


def test_one_changed_float_is_caught():
    """The bar the negative control is held to, in miniature: a single value
    moving by one float32 ulp must register."""
    a, b = _trace(), _trace()
    b['steps'][17]['loss'] = a['steps'][17]['loss'] * (1 + 1e-7)
    cmp = T.compare_traces(a, b)
    assert not cmp.identical
    assert any(p == 'steps[17].loss' for p, _, _ in cmp.diffs)


def test_nan_equals_nan_but_nan_does_not_equal_a_number():
    """The NaN fold must not become a general tolerance.

    `zmatch/*_level` is NaN in every short run, and `nan != nan` reported it as
    a difference on both sides -- a comparator bug, not a finding. Folding it is
    correct; folding it too far would hide a metric that WENT NaN, which is one
    of the loudest things a config change can do."""
    a, b = _trace(), _trace()
    a['logged'][1]['values']['zmatch/fwd_level'] = float('nan')
    b['logged'][1]['values']['zmatch/fwd_level'] = float('nan')
    assert T.compare_traces(a, b).identical

    b['logged'][1]['values']['zmatch/fwd_level'] = 0.0
    cmp = T.compare_traces(a, b)
    assert not cmp.identical, 'a metric that went from NaN to a number was missed'


def test_a_key_present_on_only_one_side_is_reported_not_ignored():
    a, b = _trace(), _trace()
    b['logged'][1]['values']['lr_ctrl/calibrations'] = 0.3
    cmp = T.compare_traces(a, b)
    assert not cmp.identical
    assert 'logged[1].values.lr_ctrl/calibrations' in cmp.only_b


def test_a_differing_step_count_is_never_identical():
    assert not T.compare_traces(_trace(30), _trace(29)).identical


def test_wallclock_values_do_not_make_traces_differ():
    """Two identical runs disagree on `train_step_time` every time. If that
    counted, the null could never be zero and tier C could not be an exact
    test."""
    a, b = _trace(), _trace()
    for e in b['logged']:
        e['values']['train_step_time'] += 1.5
    assert T.compare_traces(a, b).identical


# ------------------------------------------------------- classification -----

@pytest.mark.parametrize('name', [
    'train_step_time', 'eval_sampling_time', 'samples_per_sec',
    'gpu/util_recent', 'gpu/util_policy', 'vram/peak_reserved_mb',
    'energy/seconds', 'energy/ms_per_sample', 'energy/frac_of_step',
    'initialization_time', 'energy/seconds_gpu',
    'cost/time/step_s', 'cost/time/eval_sampling_s', 'cost/samples_per_s', 'cost/updates_per_s',
    'cost/gpu/util_recent', 'cost/gpu/util_policy', 'cost/vram/peak_reserved_mb', 'cost/energy/seconds',
    'cost/energy/ms_per_sample', 'cost/energy/frac_of_step', 'cost/time/init_s', 'cost/energy/seconds_gpu',
    'cost/time/train_share', 'cost/time/eval_share', 'cost/batch/sps_rung',
])
def test_timing_and_occupancy_are_not_compared(name):
    assert T.is_wallclock(name, T.registry_wallclock_metrics())


@pytest.mark.parametrize('name', [
    'bwd/loss', 'bwd/mle', 'bwd/tbc', 'lr_bwd', 'lr_ctrl/peak_scale',
    'phase', 'gradnorm/nonfinite_steps', 'batch/oom_events', 'energy/calls',
    'Batch Size', 'opt/batch_size', 'opt/lr', 'stage/index', 'opt/oom_events', 'cost/energy/calls',
    'cost/rollout/n', 'cost/energy/screened_rows', 'opt/nonfinite_steps', 'opt/grad_norm',
])
def test_deterministic_quantities_are_compared(name):
    assert not T.is_wallclock(name, T.registry_wallclock_metrics())


def test_millisecond_timers_are_excluded_and_rms_metrics_are_not():
    """THE DEFECT THIS WAS WRITTEN FOR, and the reason the rule is narrow.

    `probe/churn_add_ms_max` and `probe/churn_purge_ms_max` were millisecond
    timers that matched none of the original rules. They were the ENTIRE content
    of a 42-value non-zero null at 600 steps -- the first length that reaches the
    buffer-churn code they timed, which is why the 30-step null passed without
    them. Both keys were retired on 2026-08-23 and are kept here as the rule's
    regression case: `is_wallclock` is a pure function of the NAME, so the rule
    must keep classifying that shape whether or not anything emits it today.

    NOTE: nothing does. `RegionProfiler.report()` defaults to prefix `perf`, but
    its only production caller passes `prefix='energy_gpu'` and keeps just one
    key, so the `_ms` suffix has ZERO live instances. The rule is retained
    against the shape returning, not against a current key.

    The `_ms` rule must not catch `_rms`. `tracker/logw_std_rms` and its three
    siblings are deterministic statistics, and excluding them would drop real
    signal while looking like a tightening."""
    reg = T.registry_wallclock_metrics()
    assert T.is_wallclock('probe/churn_add_ms_max', reg)
    assert T.is_wallclock('probe/churn_purge_ms_max', reg)
    assert T.is_wallclock('perf/energy_ms', reg)      # the shape, not a live key
    for name in ('tracker/logw_std_rms', 'tracker/tb_err_rms',
                 'tracker/z_bias_rms', 'tracker/z_grad_rms'):
        assert not T.is_wallclock(name, reg), name


def test_batch_size_survives_the_registrys_cost_grouping():
    """`opt/batch_size` (the trainer's `Batch Size`) sits in the registry's `cost` group because it is a
    throughput DENOMINATOR, not because it is a timing. Classifying it as
    wallclock would blind the comparison to a config that changed the batch --
    which changes everything downstream of it."""
    assert 'opt/batch_size' in T.registry_wallclock_metrics()
    assert not T.is_wallclock('opt/batch_size', T.registry_wallclock_metrics())


def test_split_keeps_both_halves():
    det, wall = T.split_trace(_trace())
    assert det['logged'][1]['values'] == {'bwd/loss': 1.0}
    assert 'train_step_time' in wall['logged'][1]['values'], (
        'the wallclock half must be RECORDED, not dropped -- a key that '
        'vanishes from a trace reads as a key that never existed')


# ------------------------------------------------------------- overrides ----

def test_registry_neutralisers_survive_into_the_overrides():
    """The settings that silently unfix a run's work quantity. Two of them are
    actuated by wall clock, which is why an exact comparison needs them off and
    not merely constant. (`auto_batch_throughput_opt` used to be the third; the
    throughput walk was retired at state 8, so the key is now retired too and
    must NOT reappear in the overrides.)"""
    ov, _ = T.registry_overrides()
    assert ov['checkpoint_read_only'] is True
    assert ov['grow_batch_size'] is False
    assert 'auto_batch_throughput_opt' not in ov
    assert ov['max_step_seconds'] == 0
    assert ov['archive_period'] == 0


def test_the_shipping_registry_sets_no_retired_key():
    """THE DEFECT THIS WAS WRITTEN FOR, now fixed at the source.
    `benchmarks/registry.yaml` used to set `ray_calibration.enabled: false`, and
    both that key and its parent are retired under current code -- so applying
    the registry verbatim hard-failed at preflight, and `_validate_defaults`
    meanwhile REQUIRED the key, so the two halves could not both be satisfied.
    The registry no longer sets it (the probe arms from the stage declarations
    and an override cannot reach them). Nothing should be dropped now, because
    there is nothing retired left to drop."""
    ov, dropped = T.registry_overrides()
    assert 'ray_calibration' not in ov
    assert T._retired_paths_in(ov) == []
    assert dropped == [], f'registry has drifted again: {dropped}'


def test_a_retired_override_is_dropped_and_reported(monkeypatch):
    """The drop machinery itself, exercised on an injected retirement rather
    than on the registry's own drift.

    Pinned separately BECAUSE the test above now passes trivially: with a clean
    registry, `registry_overrides` returning the identity would satisfy it, and
    the day the registry drifts again the drop path would be running for the
    first time. A silent drop is how that drift stops being visible, so the
    report is asserted alongside the removal.

    The parent/child pair is the case that needs the ordering: both
    `ray_calibration` and `ray_calibration.enabled` are retired, and popping the
    parent first leaves the child dangling -- while popping only the child
    leaves `ray_calibration: {}`, which is still the retired top-level key,
    since preflight fires on PRESENCE and not on value."""
    from benchmarks import registry
    monkeypatch.setattr(registry, 'resolved_overrides',
                        lambda _bid: {'checkpoint_read_only': True,
                                      'ray_calibration': {'enabled': False}})
    ov, dropped = T.registry_overrides()
    assert 'ray_calibration' not in ov, 'the emptied parent block survived'
    assert ov['checkpoint_read_only'] is True, 'a live override was collateral'
    assert any('ray_calibration.enabled' in d for d in dropped)
    assert any('ray_calibration' in d for d in dropped)
    assert T._retired_paths_in(ov) == []


def test_retired_key_detection_reads_the_shipping_table():
    """Not a second copy of the list. A second list goes stale exactly when it
    matters."""
    import utils
    probe = {k: 1 for k in list(utils._RETIRED_KEYS)[:1] if '.' not in k}
    if not probe:
        pytest.skip('no top-level retired key to probe with')
    assert T._retired_paths_in(probe)
    assert T._retired_paths_in({'definitely_not_retired_xyz': 1}) == []


# ---------------------------------------------------------------- merge -----

def test_deep_merge_does_not_drop_the_other_half_of_a_block():
    base = {'energy_config': {'temperature': 1.0, 'lj_coeff': 1.0}}
    T._deep_merge(base, {'energy_config': {'temperature': 2.0}})
    assert base['energy_config'] == {'temperature': 2.0, 'lj_coeff': 1.0}


def test_deep_merge_replaces_lists_wholesale():
    """Load-bearing for the negative control: stage lists are merged as whole
    lists, so a sparse patch would delete every stage it omitted -- and a config
    with one stage missing still runs."""
    base = {'stages': [{'name': 'a'}, {'name': 'b'}]}
    T._deep_merge(base, {'stages': [{'name': 'a'}]})
    assert base['stages'] == [{'name': 'a'}]


def test_stage_patch_returns_every_stage():
    stages = [{'name': 'one', 'loss_coeffs': {'bwd': {'mle': 1.0}}},
              {'name': 'two', 'loss_coeffs': {'fwd': {'tb': 1.0}}}]
    out = T._stage_patch(stages, 'one', 'bwd', 'mle', 2.0)
    assert len(out) == 2, 'a stage was dropped by the perturbation patch'
    assert out[0]['loss_coeffs']['bwd']['mle'] == 2.0
    assert stages[0]['loss_coeffs']['bwd']['mle'] == 1.0, 'input was mutated'


# ------------------------------------------------------------ the LR pin ----

#: A config as `config_state.migrate` leaves a historical one: the `adaptive_lr`
#: block has been lifted to `lr_control` in `mode: bracket` (deleted 2026-10-28),
#: carrying seed_lr -- so nothing can move the four `auto` rates and the config
#: does not load.
_UNMANAGED = {
    'lr_policy': 'auto', 'lr_back': 'auto', 'lr_replay': 'auto',
    'lr_fused': 'auto',
    'lr_control': {'mode': 'bracket', 'seed_lr': 1.25e-4},
    'protocol': 'p',
    'protocols': {'p': {'stages': [{'name': 's', 'train_mode': 'bwd'}]}},
}


def test_pin_translates_an_unmanaged_auto_into_the_rate_it_trained_at():
    cfg = copy.deepcopy(_UNMANAGED)
    notes = T.pin_auto_lr_without_sensor(cfg)
    assert notes and notes[0].startswith('REPAIR:')
    assert cfg['lr_policy'] == pytest.approx(1.25e-4)
    assert cfg['lr_fused'] == pytest.approx(1.25e-4)
    # ...and the rate policy is stated in the vocabulary that now exists: a
    # fixed scale of exactly 1.0 over the base rate is what that config did.
    assert cfg['lr_control']['mode'] == 'fixed'
    assert cfg['lr_control']['schedule'] == [{'to': 1.0, 'steps': 0, 'kind': 'hold'}]


def test_pin_is_inert_when_fixed_mode_can_already_move_the_rate():
    """It must fire ONLY on the config that cannot load."""
    cfg = copy.deepcopy(_UNMANAGED)
    cfg['lr_control']['mode'] = 'fixed'
    assert T.pin_auto_lr_without_sensor(cfg) == []
    assert cfg['lr_policy'] == 'auto'


def test_pin_drops_the_deleted_bracket_keys():
    cfg = copy.deepcopy(_UNMANAGED)
    cfg['lr_control']['candidate_scales'] = [0.05, 0.2, 0.8]
    cfg['lr_control']['trial_steps'] = 150
    assert T.pin_auto_lr_without_sensor(cfg)
    assert 'candidate_scales' not in cfg['lr_control']
    assert 'trial_steps' not in cfg['lr_control']
    assert cfg['lr_control']['seed_lr'] == pytest.approx(1.25e-4)


def test_pin_is_inert_when_the_rates_are_already_explicit():
    cfg = copy.deepcopy(_UNMANAGED)
    for k in ('lr_policy', 'lr_back', 'lr_replay', 'lr_fused'):
        cfg[k] = 3e-4
    assert T.pin_auto_lr_without_sensor(cfg) == []


def test_pin_refuses_rather_than_inventing_a_rate():
    """No seed to pin to means what the config trained at cannot be
    reconstructed. Picking a plausible number produces a config that loads and
    trains on a value nobody chose -- the same reason `config_state.migrate`
    reports judgment cases instead of guessing them."""
    cfg = copy.deepcopy(_UNMANAGED)
    cfg['lr_control']['seed_lr'] = None
    with pytest.raises(ValueError, match='no number to pin'):
        T.pin_auto_lr_without_sensor(cfg)


# -------------------------------------------------------------- assembly ----

def test_the_assembled_canonical_config_carries_no_retired_key():
    """`build_config` raises on one, so reaching the assertion is the test. The
    check exists because generating a config is not loading it: retired keys
    fire on PRESENCE, and every layer above the base file can introduce one."""
    cfg, prov = T.build_config('configs/mk_dev.yaml', steps=30)
    assert T._retired_paths_in(cfg) == []
    assert cfg['epochs'] == T.epochs_for_steps(0, 30)
    assert cfg['energy_function'] == 'latent_gaussian'
    assert cfg['continue_from_checkpoint'] is False
    assert cfg['checkpoint_read_only'] is True
    assert prov['notes'], 'the assembly departs from the file on disk and must say so'


def test_the_assembled_config_preflights():
    """The instrument's own smoke test. If this fails, every run fails ~15 s in
    with a stack trace instead of a config error."""
    import json

    import utils
    cfg, _ = T.build_config('configs/mk_dev.yaml', steps=30)
    args = utils.dict2namespace(json.loads(json.dumps(cfg)))
    utils.resolve_derived_config(utils.preflight_config(args))


def test_the_trajectory_length_is_model_T_alone():
    """Off the conformer route `eval_T` and `integrator` are refused at load
    (config_invariants.trajectory_length_problems); the benchmark's T reaches
    the one key, model.sde.T."""
    import config_invariants as ci
    cfg, _ = T.build_config('configs/mk_dev.yaml', steps=30)
    assert 'eval_T' not in cfg and 'integrator' not in cfg
    resolved = ci.canonical_model_section(cfg)
    assert resolved['model']['T'] == 10
    assert ci.trajectory_length_problems(resolved) == []


def test_the_problem_overlay_is_read_from_problems_yaml():
    ov = T.problem_overlay('latent_gaussian')
    assert ov['energy_function'] == 'latent_gaussian'
    assert 'description' not in ov, 'prose would be injected as a config key'


def test_the_problem_overlay_is_translated_not_merged_flat():
    """THE TRAP THIS HARNESS SAT ON. The registry is written flat, so
    `temperature` and `analyze_kwargs` name TOP-LEVEL keys there and
    `energy_config` ones in a config. Merging the entry as it stands puts both
    somewhere nothing reads.

    It was invisible while the registry carried `analyze_kwargs: {}` -- the gap
    fill supplied the real value under the real path and masked it. The day the
    registry started carrying the target's true centre (2026-09-09), a flat merge
    would have put 0.5 into a dead key and scored the run against
    `latent_harmonic_en`'s default centre of 0, against a prior drawn at 0.5:
    finite, plausible, and a wrong log Z. Delegating to
    `generate.problem_block` is what removes the second translation."""
    ov = T.problem_overlay('latent_gaussian')
    assert 'temperature' not in ov, 'flat key left where nothing reads it'
    assert 'analyze_kwargs' not in ov, 'flat key left where nothing reads it'
    assert ov['energy_config']['temperature'] == 1.0
    assert math.isclose(ov['energy_config']['analyze_kwargs']['width'], 0.1)


def test_the_registry_now_supplies_what_it_used_to_leave_null():
    """`prior_path`, `molecules_path` and `analyze_kwargs` were the gap until
    2026-09-09 -- an entry that generated a config which validated clean and died
    at startup on `torch.load(None)`. They come from the registry now, so they
    must NOT be in the fill: a fill that keeps supplying them would mask the
    registry regressing back to null."""
    ov = T.problem_overlay('latent_gaussian')
    assert ov['prior_path'] and ov['molecules_path']
    assert ov['energy_config']['analyze_kwargs']['c']
    fill, _ = T.problem_gap_fill('latent_gaussian')
    assert 'prior_path' not in fill and 'molecules_path' not in fill
    assert 'analyze_kwargs' not in fill['energy_config']


def test_the_remaining_gap_is_declared_rather_than_patched_quietly():
    """What is left is the three settings that deform the analytic target and are
    tuning knobs elsewhere, so `test_problems.py`'s whitelist rejects them:
    `reward_range` (an active clip is a nonlinear rescale), a non-degenerate
    `log_temperature_range` (T over a range makes the target a mixture), and
    `bounding_coeff` (k is in the rows-live closed form). The harness fills them
    and REPORTS the fill -- a gap patched invisibly is a gap that never gets
    closed."""
    fill, notes = T.problem_gap_fill('latent_gaussian')
    ec = fill['energy_config']
    assert ec['reward_range'] is None
    assert ec['log_temperature_range'] == [0.0, 0.0]
    assert math.isclose(ec['bounding_coeff'], 1.0)
    assert 'hold_dead_latent_rows' not in fill['model']  # retired: rows are always held
    assert len(notes) == 2
    assert any('reward_range' in n for n in notes)


def test_the_built_config_carries_the_target_at_the_path_that_scores_it():
    """The end-to-end statement the two layers exist to make: whatever supplies
    it, the config the harness runs must score at the width and centre the prior
    on disk was drawn at."""
    cfg, _ = T.build_config('configs/mk_dev.yaml', steps=30)
    kwargs = cfg['energy_config']['analyze_kwargs']
    assert math.isclose(kwargs['width'], 0.1)
    assert set(kwargs['c']) == {0.5, 0.0}
    assert cfg['prior_path'] and cfg['molecules_path']
    assert cfg['energy_config']['reward_range'] is None
