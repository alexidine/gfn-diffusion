"""exp6_dec11: crystal training on the exp-6 prior store (pool8x6_dec03 store_dec04), store route.

  mle   unified_nov23's model, prior handling and MLE stage on the exp-6 store, then stop:
        energy        exp6 (tuned_v2, MMFF charges from SMILES via energy_config.exp6_smiles)
        data          store_train_framefix.pt (store_train.pt, 91.24M rows, 67,449 molecules, with the rows of 321
                      conditions whose search frame was the mirror of the stored molecule rewritten into the stored
                      frame: data_processing/store_frame_repair.py), conditions.pt, test_no_smiles_leak.pt (test.pt
                      without the 136 held-out molecules whose stereo-free canonical SMILES is a training molecule's,
                      stereoisomers the trainer's held-out check refuses: 363 molecules, 11,616 crystals)
        groups        P-1, P2_1/c, P2_12_12_1, Pbca (2, 14, 19, 61), every training molecule in all four
        flow          N_BLOCKS blocks, prefix row tokens on every chart-order block (merge 2c2c85ca)
        MLE           live physical kicks of the anchors, log-uniform radius 10^[-2.0, -0.375] A
                      (owner 2026-12-11: isotropic A kicks), MLE_STEPS steps
        store         ram_gb RAM_GB (also #SBATCH --mem)
  The TB stage follows once its ports land (weight averaging, relative clip, SOAP).

The base is the committed mk_dev (git show HEAD) through unified_nov23/make.py, whatever the working tree holds.

usage: python configs/exp6_dec11/make.py                (mle.yaml, submit_exp6_dec11.sbatch: cluster)
       python configs/exp6_dec11/make.py --tb-ctl-from CK [--out DIR]
                                         (the overfit-reading arms TB_CTL_ARMS at peak TB_CTL_PEAK: cluster)
       python configs/exp6_dec11/make.py --tb-ctl-lr-from CK [--group G] [--out DIR]
                                         (the lower-peak arms of TB_CTL_LR_GROUPS[G]: cluster)
       python configs/exp6_dec11/make.py --local DIR --ckdir CK --molecules N --batch B --mle-steps M
                                         [--ram-gb G] [--eval-period P] [--smoke]
                                         (a local run on N molecules of the pulled store)"""
import argparse
import importlib.util
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('unified_nov23', HERE.parent / 'unified_nov23' / 'make.py')
uni = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(uni)

TAG = 'exp6_dec11'
ARM = 'mle'
N_BLOCKS = 3
MLE_STEPS = 150000
# GiB, #SBATCH --mem and buffers.store.ram_gb. Store slots are 2 x (4 d + 43) + 20 B (config_invariants.py
# row-store capacity), about 202 B at d 12, and take ram_frac 0.5 of ram_gb: 96 GiB holds ~255M slots against
# 182.5M for the 91.24M anchors and their self-children, leaving ~70M for kept rollouts and growth kicks. The
# other 48 GiB is the file read and load transient. The cluster smoke records the peak; resize from it.
RAM_GB = 96
STORE = '/scratch/mk8347/data/crystal_datasets/conditional/pool8x6_dec03/store_dec04/store'
SMILES = '/scratch/mk8347/data/crystal_datasets/conditional/pool8_nov09/mols/pool8_mols.tsv'
LOCAL_STORE = 'D:/crystal_datasets/conditional/pool8x6_dec03_pull/store_dec04'
LOCAL_SMILES = 'D:/crystal_datasets/conditional/pool8_nov09/mols/pool8_mols.tsv'
LOCAL_RUNS = uni.LOCAL_RUNS


def files(store):
    return {'prior': f'{store}/store_train_framefix.pt', 'conditions': f'{store}/conditions.pt', 'test': f'{store}/test_no_smiles_leak.pt'}


def exp6_route(cfg, smiles):
    """unified_nov23's config on the exp-6 energy (SMILES charges) with N_BLOCKS flow blocks and live A kicks."""
    assert cfg['energy_function'] == 'elj', cfg['energy_function']
    assert cfg['energy_config'].get('exp6_smiles') is None, cfg['energy_config'].get('exp6_smiles')
    assert cfg['energy_config']['exp6_kwargs']['params'].endswith('tuned_v2.json'), cfg['energy_config']['exp6_kwargs']
    assert cfg['energy_config']['exp6_kwargs']['charges'] == 'mmff', cfg['energy_config']['exp6_kwargs']
    cfg['energy_function'] = 'exp6'
    # sharp cutoff by design: the pool8x6 store was scored without the switch, and run and store must score one energy
    cfg['energy_config']['exp6_kwargs']['envelope'] = None
    cfg['energy_config']['exp6_smiles'] = smiles
    nf = cfg['model']['nf']
    assert nf['n_blocks'] == 1 and nf['row_tokens'] == 'prefix' and nf['block_orders'] == 'auto', nf
    nf['n_blocks'] = N_BLOCKS
    np_cfg = cfg['noised_prior']
    assert np_cfg['live_kernel'] == 'physical' and np_cfg['live_log_range'] == [-2.0, -0.375], np_cfg
    return cfg


#: MLE stage lr_schedule (multipliers on seed_lr 1.25e-4): 200 steps at 0.05, geometric to 0.2 (2.5e-5) over 1,000,
#: then held. Replaces the run-wide hold at 0.05 for 3,000 steps (local 4k-step runs spent 3/4 of the stage there);
#: 2.5e-5 trained cleanly in the dec11 checks, 1.25e-4 did not.
MLE_LR_SCHEDULE = [{'to': 0.05, 'steps': 200, 'kind': 'hold'}, {'to': 0.2, 'steps': 1000, 'kind': 'geometric'},
                   {'to': 0.2, 'steps': None, 'kind': 'hold'}]


def mle(store, smiles, batch=uni.BATCH, mle_steps=MLE_STEPS, ram_gb=RAM_GB):
    cfg = uni.unified(files(store), batch=batch, mle_steps=mle_steps, tb_steps=0, ram_gb=ram_gb)
    exp6_route(cfg, smiles)
    stages = cfg['protocols'][cfg['protocol']]['stages']
    assert [s['name'] for s in stages] == ['train_prior', 'tb'], [s['name'] for s in stages]
    first = stages[0]
    first['on_exit'] = ['snapshot:phase1_exit', 'stop']
    first['lr_schedule'] = [dict(seg) for seg in MLE_LR_SCHEDULE]
    cfg['protocols'][cfg['protocol']]['stages'] = [first]
    assert cfg.get('ema_decay') is None, cfg.get('ema_decay')
    cfg['ema_decay'] = 0.999    # the MLE weight average the TB arms start from (toy mle_ema, tb_from_ema)
    cfg.update(tag=TAG, run_name=ARM, epochs=mle_steps + uni.LOOP_MARGIN)
    return cfg


#: MLE LR continuation arms (--mle-lr-from): held MLE learning rates, absolute; the 2.5e-5 arm is the control (the
#: source run's own rate, with the same optimiser reset as the others)
MLE_LR_ARMS = {'mle_lr25e-6': 2.5e-5, 'mle_lr5e-5': 5e-5, 'mle_lr1e-4': 1e-4}
MLE_LR_STEPS = 40000   # stage steps after the source's; the source ran ~1.6 steps/s on the cluster, so ~7 h


def mle_lr(store, smiles, name, lr, source, batch=uni.BATCH, steps=MLE_LR_STEPS, ram_gb=RAM_GB):
    """An MLE LR continuation arm: weights (and weight average) from the MLE run's checkpoint `source`, fresh Adam,
    the MLE stage run again for `steps` with its LR held at `lr` (absolute) after the same start as the source's
    stage (200 steps at 0.05 x seed_lr, geometric over 1,500: never a jump on a fresh optimiser). Curves continue the
    source's step count (step_offset)."""
    cfg = mle(store, smiles, batch=batch, mle_steps=steps, ram_gb=ram_gb)
    first = cfg['protocols'][cfg['protocol']]['stages'][0]
    first['skip_if'] = None    # the stage IS the continuation (and with one stage the skip never applies anyway)
    mult = lr / float(cfg['lr_control']['seed_lr'])
    first['lr_schedule'] = [{'to': 0.05, 'steps': 200, 'kind': 'hold'}, {'to': mult, 'steps': 1500, 'kind': 'geometric'},
                            {'to': mult, 'steps': None, 'kind': 'hold'}]
    cfg.update(run_name=name, checkpoint_name=source, load_weights_only=True)
    return cfg


TB_STEPS = 20000   # local smoke dec12: TB ~10x the per-sample cost of MLE (50 vs 530 samples/s); the cluster MLE runs 1,820/s at batch 1000, so TB ~0.18 steps/s and 20k steps ~31 h inside the 48 h limit (estimate: a small-batch local ratio)
TB_PEAKS = {'lr5e-6': 5e-6, 'lr2e-5': 2e-5, 'lr8e-5': 8e-5}   # absolute peak TB learning rates of the sweep
TB_FLOOR_HOLD, TB_RAMP = 200, 1500     # steps at 0.01 x peak (the tripwire's root window), then the ramp to peak
TB_DECAY_FRAC = 1 / 6                  # cosine to 0.1 x peak over the last sixth (toy recipe)
TB_FRACS = {'fwd': 0.0, 'bwd': 0.2, 'replay': 0.8}   # loss weights: stored rows 0.2, replay 0.8 (toy 64 of 320)
TB_KNEES = {'bwd': 10.0, 'replay': 2.0}             # Huber knees, nats: stored 10, fresh/replay 2 (toy recipe)


def tb_schedule(peak_mult, steps):
    """lr_schedule multipliers on seed_lr: hold 0.01 x peak, geometric ramp to peak, hold, cosine to 0.1 x peak."""
    decay = int(round(steps * TB_DECAY_FRAC))
    hold = steps - TB_FLOOR_HOLD - TB_RAMP - decay
    assert hold > 0, (steps, decay)
    return [{'to': 0.01 * peak_mult, 'steps': TB_FLOOR_HOLD, 'kind': 'hold'},
            {'to': peak_mult, 'steps': TB_RAMP, 'kind': 'geometric'},
            {'to': peak_mult, 'steps': hold, 'kind': 'hold'},
            {'to': 0.1 * peak_mult, 'steps': None, 'kind': 'cosine'}]


def tb(store, smiles, name, peak, source, batch=uni.BATCH, tb_steps=TB_STEPS, ram_gb=RAM_GB):
    """A TB arm: weights-only start from the MLE run's checkpoint `source` (its MLE stage skips on weights_loaded and
    the TB stage starts from its weight average), with the toy recipe: weight averaging 0.999, relative gradient clip,
    SOAP, Huber knees 10 / 2, stored-row share 0.2, peak LR `peak` (absolute) ramped as tb_schedule."""
    cfg = uni.unified(files(store), batch=batch, mle_steps=MLE_STEPS, tb_steps=tb_steps, ram_gb=ram_gb)
    exp6_route(cfg, smiles)
    stages = cfg['protocols'][cfg['protocol']]['stages']
    assert [s['name'] for s in stages] == ['train_prior', 'tb'], [s['name'] for s in stages]
    assert stages[0]['skip_if'] == 'weights_loaded', stages[0]
    t = stages[1]
    assert t['on_enter'] == ['set_lr_flow:1.0e-4', 'bootstrap_z:offset'], t['on_enter']
    t['on_enter'] = ['start_from_ema'] + t['on_enter']
    seed = float(cfg['lr_control']['seed_lr'])
    t['lr_schedule'] = tb_schedule(peak / seed, tb_steps)
    assert t['fracs'] == {'fwd': 0.0, 'bwd': 0.5, 'replay': 0.5}, t['fracs']
    t['fracs'] = dict(TB_FRACS)
    for branch, knee in TB_KNEES.items():
        t['loss_coeffs'][branch]['beta'] = knee
    cfg['ema_decay'] = 0.999
    assert cfg['grad_clip_guard']['enabled'] is True, cfg['grad_clip_guard']
    cfg['grad_clip_guard']['mode'] = 'rel'
    assert cfg.get('optimizer', 'adam') == 'adam' and cfg['use_weight_decay'] is False, cfg.get('optimizer')
    cfg['optimizer'] = 'soap'
    cfg.update(tag=TAG, run_name=name, checkpoint_name=source, load_weights_only=True)
    return cfg


#: the overfit-reading battery (--tb-ctl-from): the TB arm at one peak LR, every arm with the held-out-twin readout
#: (stage.twin_readout), growth decoupled from the cadence (buffers.store.growth_per_step = tb_growth_per_step) and
#: log_detail on; each arm's stage.replay_tether block, stage.fwd_rollout_every and stage.store_refresh block (None =
#: off). ctl and k5 read the tether at floor 0 (sensor only) at periods 20 and 5; f10 and f30 run the tether controller;
#: r05 and r50 run the store refresh at targets 0.05 and 0.50 nats with the tether at floor 0.
TB_CTL_PEAK = 8e-5
TB_CTL_TWIN_ROWS = 4096
#: store_refresh.n_max, re-kicks per training step: 4 x the arms' growth rate of 100 kicks per step
TB_CTL_REFRESH_N_MAX = 400.0
_SENSOR = {'floor': 0.0, 'floor_rel': 0.0}
TB_CTL_ARMS = {
    'tbctl_ctl': (_SENSOR, 20, None),
    'tbctl_k5': (_SENSOR, 5, None),
    'tbctl_f10': ({'floor': -0.1, 'floor_rel': 0.10}, 20, None),
    'tbctl_f30': ({'floor': -0.1, 'floor_rel': 0.30}, 20, None),
    'tbctl_r05': (_SENSOR, 20, {'n': 0.0, 'target': 0.05, 'n_max': TB_CTL_REFRESH_N_MAX}),
    'tbctl_r50': (_SENSOR, 20, {'n': 0.0, 'target': 0.50, 'n_max': TB_CTL_REFRESH_N_MAX}),
}


def tb_stage(cfg):
    t = cfg['protocols'][cfg['protocol']]['stages'][1]
    assert t['name'] == 'tb', t['name']
    return t


def tb_growth_per_step(cfg):
    """Growth kicks per training step at the tb() config's own rate: the rollout rows of one rollout (batch_size x the
    TB stage's forward repeats) per fwd_rollout_every steps."""
    t = tb_stage(cfg)
    reps = t['loss_coeffs'].get('fwd', {}).get('repeats', cfg['fwd_loss_coeffs']['repeats'])
    return float(cfg['batch_size']) * float(reps) / float(t['fwd_rollout_every'])


def controllers(cfg, tether, every, refresh=None, twin_rows=TB_CTL_TWIN_ROWS):
    """On a tb() config: the TB stage's replay_tether (None = off), fwd_rollout_every, store_refresh (None = off) and
    twin_readout {rows}, and buffers.store.growth_per_step at the config's rate before the period changes
    (tb_growth_per_step)."""
    r = tb_growth_per_step(cfg)
    t = tb_stage(cfg)
    t['replay_tether'] = None if tether is None else dict(tether)
    t['fwd_rollout_every'] = int(every)
    t['twin_readout'] = {'rows': int(twin_rows)}
    t['store_refresh'] = None if refresh is None else dict(refresh)
    cfg['buffers']['store']['growth_per_step'] = r
    return cfg


def tb_ctl(store, smiles, name, source, batch=uni.BATCH, tb_steps=TB_STEPS, ram_gb=RAM_GB, peak=TB_CTL_PEAK,
           settings=None):
    """An overfit-reading arm: tb() at peak LR `peak` with the settings TB_CTL_ARMS[settings or name], log_detail on."""
    cfg = controllers(tb(store, smiles, name, peak, source, batch=batch, tb_steps=tb_steps, ram_gb=ram_gb),
                      *TB_CTL_ARMS[settings or name])
    cfg['log_detail'] = True
    return cfg


#: the lower-peak arm groups (--tb-ctl-lr-from CK --group G): per arm (absolute peak TB learning rate, the
#: TB_CTL_ARMS entry whose settings it takes, TB steps); the group's sbatch is submit_exp6_dec11_<G>.sbatch.
#: tbctl_night: sized to finish in ~7.5 h at the dec13 cluster rates (0.67 steps/s at period 20, 0.52 at period 5)
TB_CTL_LR_GROUPS = {
    'tbctl_lr': {'tbctl_lr4e-5': (4e-5, 'tbctl_ctl', TB_STEPS), 'tbctl_lr2e-5': (2e-5, 'tbctl_ctl', TB_STEPS)},
    'tbctl_night': {'tbctl_lr1e-5': (1e-5, 'tbctl_ctl', 18000), 'tbctl_lr2e-5_k5': (2e-5, 'tbctl_k5', 14000)},
}


#: the dec15 hypothesis tests beside the long arms (--tests-from CK, CK = tbctl_k5's source exp6_dec11_mle_src_dec13.pt):
#: tbctl_k5_rerun = tbctl_k5 on the current code (the control both tests read against: rules out code drift since
#: dec13); tbctl_k5_r1 = tbctl_k5 with ONE forward rollout per condition (fwd repeats 1: ~40% fewer energy calls per
#: step, half the fresh on-policy rows; growth kicks kept at tbctl_k5's 100 per step). Both on submit_exp6_dec11_tbtest.
#: mlemore_lr1e-4 = a FULL resume of mle_lr1e-4's final snapshot (weights, Adam, weight average, LR clock at its held
#: 1e-4, step count) with its MLE stage extended by MLE_MORE_STEPS, so it ends at global step 150,000 like the main MLE
#: run (submit_exp6_dec11_mlemore.sbatch); tbctl_k5_mlemore = tbctl_k5 from mlemore's final weights
#: (submit_exp6_dec11_mlemore_tb.sbatch: submit after mlemore finishes; the template refuses a missing source).
TEST_GROUP = ('tbctl_k5_rerun', 'tbctl_k5_r1')
MLE_MORE_SOURCE = 'exp6_dec11_mle_lr1e-4_exp6-store_train_framefix-T2.5-a858dc_final.pt'
MLE_MORE_STEPS = 33700
MLE_MORE_NAME = 'mlemore_lr1e-4'
MLE_MORE_FINAL = f'{TAG}_{MLE_MORE_NAME}_exp6-store_train_framefix-T2.5-a858dc_final.pt'
#: the tbtest sbatch's extra preflight: the single-row forward Z target the r1 arm needs
R1_PREFLIGHT = """if ! grep -q 'min_group_count=1 if freeze_policy' ${WORKDIR}/gflownet_losses.py; then
    echo "FATAL: ${WORKDIR} lacks the single-row forward Z target (fwd repeats 1 under the Z sidecar) -- git pull gfn-diffusion" >&2; exit 1
fi
"""


def tb_ctl_r1(store, smiles, name, source):
    """tbctl_k5 with fwd repeats 1. growth_per_step is set by controllers() at repeats 2 (100 per step) and kept."""
    cfg = tb_ctl(store, smiles, name, source, settings='tbctl_k5')
    tb_stage(cfg)['loss_coeffs']['fwd']['repeats'] = 1.0
    assert cfg['buffers']['store']['growth_per_step'] == 100.0, cfg['buffers']['store']['growth_per_step']
    return cfg


def mle_more(store, smiles, name=MLE_MORE_NAME, source=MLE_MORE_SOURCE, steps=MLE_MORE_STEPS):
    """A FULL resume of the mle_lr1e-4 arm's final snapshot, its MLE stage cap raised by `steps`. The LR schedule's last
    segment is an open hold at 1e-4 and the stage clock is restored, so the LR stays at 1e-4 with Adam's moments kept:
    no jump and no ramp needed. fresh_on_switch: MLE reads file anchors only, so the source run's sidecar is skipped."""
    cfg = mle_lr(store, smiles, name, MLE_LR_ARMS['mle_lr1e-4'], source)
    first = cfg['protocols'][cfg['protocol']]['stages'][0]
    first['max_steps'] = MLE_LR_STEPS + steps
    cfg.update(load_weights_only=False, epochs=MLE_LR_STEPS + steps + uni.LOOP_MARGIN)
    cfg['buffers']['fresh_on_switch'] = True
    return cfg


#: the resume probe (--resume-probe): a FULL load (load_weights_only false) of tbctl_ctl's tb_exit snapshot under a new
#: run name, its TB stage extended by PROBE_STEPS with the LR held at the snapshot's last value (the cosine given its
#: explicit length, then a hold at its end value: no jump). It exercises what a resumed leg of a long arm loads on the
#: exp-6 store: weights, SOAP state, weight average, stage position, tether state and the row store's compact sidecar.
PROBE_SOURCE = 'exp6_dec11_tbctl_ctl_exp6-store_train_framefix-T2.5-a858dc_tb_exit.pt'
PROBE_STEPS = 500
PROBE_WALL = '02:00:00'


def resume_probe(store, smiles, source=PROBE_SOURCE, steps=PROBE_STEPS):
    cfg = tb_ctl(store, smiles, 'resume_probe', source, settings='tbctl_ctl')
    t = tb_stage(cfg)
    sched = t['lr_schedule']
    assert [s['kind'] for s in sched] == ['hold', 'geometric', 'hold', 'cosine'] and sched[3]['steps'] is None, sched
    assert t['max_steps'] == TB_STEPS and 'stop' in t['on_exit'], t
    sched[3]['steps'] = TB_STEPS - sum(s['steps'] for s in sched[:3])
    sched.append({'to': sched[3]['to'], 'steps': None, 'kind': 'hold'})
    t['max_steps'] = TB_STEPS + steps
    # epochs keeps the tb() convention, every stage cap counted (row_store_is_well_formed); the stage's stop ends it
    cfg.update(load_weights_only=False, smoke=True, epochs=MLE_STEPS + TB_STEPS + steps + uni.LOOP_MARGIN)
    return cfg


#: the week-long arms (--long-from CK): weights-only from a finished TB arm's snapshot CK, peak LR LONG_PEAK ramped as
#: tb_schedule, wall LONG_WALL, --mem and buffers.store.ram_gb LONG_RAM_GB (383M store rows, so no thin before the end:
#: the control adds ~520 rows per step to 173.4M seeded). Per arm: (the TB_CTL_ARMS entry whose settings it takes,
#: the TB stage fracs or None = TB_FRACS, TB steps). Steps sized to end by 2026-12-20 22:00 ET from a 2026-12-14 15:00
#: start (148 h of training after load and margin) at rates between the dec13 cluster figures (0.52 steps/s at period
#: 5, 0.58 for tbctl_f30) and those projected with the cheaper tether sensor of 1de58281 (rollout step 4.3 -> ~3.1 s:
#: ~0.63 and ~0.68): 0.56 and 0.60 steps/s.
#: Each arm also gets <arm>_resume.yaml for a requeue after a crash: a full load of the run's own running checkpoint,
#: named (checkpoint_name), so a missing file fails at load instead of starting fresh; archive_period LONG_RESUME_ARCHIVE.
#: Resubmitting the arm yaml itself would restart from CK and overwrite the run: the long sbatch carries --no-requeue
#: and refuses an arm whose running checkpoint already exists (LONG_GUARD).
LONG_PEAK = 2e-5
#: the long arms' store noising (owner 2026-12-14): the three-point curvature kick for every growth child, its trial
#: log-uniform over 0.1-0.4 A, at a fixed 100 kicks per step on every arm (a quarter of the 400 fresh rollout rows a
#: step at period 5: batch 1000 x 2 forward repeats / 5); no twin readout and no store refresh (both still kick by the
#: log-uniform law, which curv refuses beside them)
LONG_KICK = {'growth_kick_law': 'curv', 'curv_log_range': [-1.0, -0.39794000867203766], 'growth_per_step': 100.0}
LONG_RAM_GB = 144
LONG_WALL = '7-00:00:00'
#: the resume twins' archive cadence (TB steps): a full ~3.7 GB copy each, vs the arms' 5000
LONG_RESUME_ARCHIVE = 25000
#: long_ctl_T5 (owner 2026-12-14): long_ctl at energy_config.temperature 5.0 (the store's rows were cut within
#: 5 kT of the search's kT 2.494, so 2.5 kT at T 5.0; its growth kicks fill to window_kT x 5.0 above the floor)
LONG_ARMS = {
    'long_ctl': ('tbctl_k5', None, 300000, None),
    'long_bwd50': ('tbctl_k5', {'fwd': 0.0, 'bwd': 0.5, 'replay': 0.5}, 300000, None),
    'long_f30': ('tbctl_f30', None, 320000, None),
    'long_ctl_T5': ('tbctl_k5', None, 300000, 5.0),
}
#: cancelled by the owner 2026-12-15 (long_bwd50 0.77 nats behind long_ctl at ~30k; long_ctl_T5's packing tail, rerun
#: as LONG_T5_WALL): left out of the resume array, so a requeue cannot revive them or rewrite long_ctl_T5's running
#: checkpoint, which long_T5_wall loads
LONG_CANCELLED = ('long_bwd50', 'long_ctl_T5')


def long_arm(store, smiles, name, source, settings, fracs, steps, temperature=None, peak=LONG_PEAK):
    cfg = tb_ctl(store, smiles, name, source, tb_steps=steps, ram_gb=LONG_RAM_GB, peak=peak, settings=settings)
    if temperature is not None:
        cfg['energy_config']['temperature'] = float(temperature)
        # the temperature is part of the problem identity: a weights-only load from CK (another temperature) is
        # refused unless exempted (checkpointing.Checkpointer.WARM_START_EXEMPTIBLE)
        cfg['warm_start_ignore_problem_keys'] = ['energy_config.temperature']
    if fracs is not None:
        t = tb_stage(cfg)
        assert t['fracs'] == TB_FRACS and set(fracs) == set(TB_FRACS) and abs(sum(fracs.values()) - 1) < 1e-9, fracs
        t['fracs'] = dict(fracs)
    t = tb_stage(cfg)
    t['twin_readout'] = None
    assert t['store_refresh'] is None, t['store_refresh']
    cfg['buffers']['store'].update(LONG_KICK)
    return cfg


#: long_T5_wall (owner 2026-12-15): long_ctl_T5 continued weights-only from its own running checkpoint (cancelled at
#: ~30k TB steps, its packing tail below 0.55 grown 1.2% -> 12%) with a temperature-matched, stiffer density wall:
#: energy_config.density_reference_temperature 2.5 makes the wall cost density_coeff x wall / 2.5 nats at every T,
#: and density_coeff LONG_T5_WALL_COEFF puts that at about 3.2 nats at packing 0.45 (0.73 at 0.50, 16 at 0.35), vs
#: 0.08 / 0.02 / 0.41 for the cancelled arm. Same temperature as its source, so no warm-start exemption.
LONG_T5_WALL = 'long_T5_wall'
LONG_T5_WALL_COEFF = 200.0
LONG_T5_WALL_REF = 2.5
WALL_PREFLIGHT = """if ! grep -q 'density_reference_temperature: Optional' ${WORKDIR}/energies/molecular_crystal.py; then
    echo "FATAL: ${WORKDIR} lacks energy_config.density_reference_temperature -- git pull gfn-diffusion" >&2; exit 1
fi
"""


def long_t5_wall(store, smiles, source, steps=300000):
    settings, fracs, _, temperature = LONG_ARMS['long_ctl_T5']
    cfg = long_arm(store, smiles, LONG_T5_WALL, source, settings, fracs, steps, temperature)
    cfg['warm_start_ignore_problem_keys'] = None   # its source is at T 5.0 too
    cfg['energy_config'].update(density_coeff=LONG_T5_WALL_COEFF, density_reference_temperature=LONG_T5_WALL_REF)
    return cfg


#: the capacity test (--cap, owner 2026-12-15): long_ctl's running checkpoint copied to CAP_SOURCE by CAP_PREFLIGHT when
#: the first array task starts (an existing copy is reused, and the preflight prints its date and size), loaded
#: weights-only so the TB stage starts from its weight average (start_from_ema), continued for CAP_STEPS TB steps at
#: long_ctl's settings on
#: noised_prior.train_molecules molecules (None = all; capall is the restart control for cap500), with the gradient
#: noise probe every CAP_PROBE_EVERY steps. cap500's bound gap still falling well below its start says the network can
#: represent 500 molecules (the full run is short of updates per condition); a stall near its start says capacity.
CAP_ARMS = {'cap500': 500, 'capall': None}
CAP_STEPS = 10000
CAP_PROBE_EVERY = 100
CAP_WALL = '12:00:00'
CAP_SOURCE = f'{TAG}_long_ctl_cap_src.pt'
CAP_PREFLIGHT = """if ! grep -q 'def _grad_noise_probe' ${WORKDIR}/train.py; then
    echo "FATAL: ${WORKDIR} lacks grad_noise_probe -- git pull gfn-diffusion" >&2; exit 1
fi
if [ ! -s ${CKDIR}/@SRC@ ]; then
    cp ${CKDIR}/@RUNNING@ ${CKDIR}/@SRC@.tmp.${SLURM_JOB_ID} && mv -n ${CKDIR}/@SRC@.tmp.${SLURM_JOB_ID} ${CKDIR}/@SRC@
    rm -f ${CKDIR}/@SRC@.tmp.${SLURM_JOB_ID}
fi
if [ ! -s ${CKDIR}/@SRC@ ]; then
    echo "FATAL: no ${CKDIR}/@SRC@ (copy of @RUNNING@)" >&2; exit 1
fi
echo "cap source: $(ls -l --time-style=+%Y-%m-%dT%H:%M ${CKDIR}/@SRC@)"
"""


def cap_arm(store, smiles, name, n_mol, steps=CAP_STEPS):
    cfg = long_arm(store, smiles, name, CAP_SOURCE, 'tbctl_k5', None, steps)
    cfg['noised_prior']['train_molecules'] = n_mol
    cfg['grad_noise_probe'] = {'every': CAP_PROBE_EVERY}
    cfg['archive_period'] = None   # 10k steps: the stage's tb_exit snapshot is the only save worth keeping
    return cfg


#: the plateau forks (--fork, owner 2026-12-16): capall with one knob changed, so the finished capall run is every
#: arm's control: the same start (CAP_SOURCE, which must already exist: FORK_PREFLIGHT refuses to make a fresh copy,
#: a later start than capall's), CAP_STEPS steps, the gradient noise probe on. Per arm: peak TB LR (absolute, ramped
#: as tb_schedule), Huber knees in nats overriding TB_KNEES, and top-level config keys set (the optimizer group: capall
#: is SOAP at config_invariants.SOAP_DEFAULTS; adam is torch Adam at its default betas 0.9 / 0.999). Per group, one
#: sbatch.
FORK_ARMS = {
    'fork_lr2e-6': (2e-6, {}, {}),
    'fork_knee_replay5': (LONG_PEAK, {'replay': 5.0}, {}),
    'fork_knee_bwd25': (LONG_PEAK, {'bwd': 25.0}, {}),
    'fork_adam': (LONG_PEAK, {}, {'optimizer': 'adam'}),
    'fork_soap_b2_99': (LONG_PEAK, {}, {'soap': {'betas': [0.95, 0.99]}}),
    'fork_soap_f10': (LONG_PEAK, {}, {'soap': {'precondition_frequency': 10}}),
    # round 2 (owner 2026-12-16): on top of the round-1 winner, replay knee 5, so fork_knee_replay5 is the control
    'fork_knee_replay10': (LONG_PEAK, {'replay': 10.0}, {}),
    'fork_knee_r5_bwd5': (LONG_PEAK, {'replay': 5.0, 'bwd': 5.0}, {}),
    'fork_resid_r5': (LONG_PEAK, {'replay': 5.0}, {}),
}
#: per arm, buffers.store keys set: fork_resid_r5 swaps the replay draw rule duty for crystal_store.residual
FORK_STORE = {'fork_resid_r5': {'replay_weight': 'residual'}}
FORK_GROUPS = {'fork_lr': ['fork_lr2e-6'], 'fork_knee': ['fork_knee_replay5', 'fork_knee_bwd25'],
               'fork_opt': ['fork_adam', 'fork_soap_b2_99', 'fork_soap_f10'],
               'fork_knee2': ['fork_knee_replay10', 'fork_knee_r5_bwd5'], 'fork_resid': ['fork_resid_r5']}
#: extra preflight per group: the cluster checkout must hold the rule the group's arms name
FORK_GROUP_PREFLIGHT = {'fork_resid': """if ! grep -q "'residual': residual" ${WORKDIR}/crystal_store.py; then
    echo "FATAL: ${WORKDIR} lacks the residual replay rule -- git pull gfn-diffusion" >&2; exit 1
fi
"""}
FORK_PREFLIGHT = """if ! grep -q 'def _grad_noise_probe' ${WORKDIR}/train.py; then
    echo "FATAL: ${WORKDIR} lacks grad_noise_probe -- git pull gfn-diffusion" >&2; exit 1
fi
if [ ! -s ${CKDIR}/@SRC@ ]; then
    echo "FATAL: no ${CKDIR}/@SRC@: the forks start where capall started, and a fresh copy of long_ctl's running checkpoint would not" >&2; exit 1
fi
echo "fork source: $(ls -l --time-style=+%Y-%m-%dT%H:%M ${CKDIR}/@SRC@)"
"""


def fork_arm(store, smiles, name, peak, knees, top, steps=CAP_STEPS):
    cfg = cap_arm(store, smiles, name, None, steps)
    assert cfg['optimizer'] == 'soap' and cfg.get('soap') is None, (cfg['optimizer'], cfg.get('soap'))
    cfg.update(top)
    t = tb_stage(cfg)
    t['lr_schedule'] = tb_schedule(peak / float(cfg['lr_control']['seed_lr']), steps)
    for branch, knee in knees.items():
        assert t['loss_coeffs'][branch]['beta'] == TB_KNEES[branch], (branch, t['loss_coeffs'][branch])
        t['loss_coeffs'][branch]['beta'] = float(knee)
    for key, value in FORK_STORE.get(name, {}).items():
        assert key in cfg['buffers']['store'], key
        cfg['buffers']['store'][key] = value
    return cfg


#: the capacity MLE leg (--cap-mle, owner 2026-12-16): fresh MLE arms of the production recipe (mle()) with one
#: model.nf change each, all at batch 1000 and the held MLE LR, so a wall cut ends no schedule early. Each arm runs
#: until CAPMLE_STEPS or the CAPMLE_WALL job limit, whichever comes first (no trainer wall stop: a wall-cut arm keeps
#: its archives every archive_period steps); read at matched steps and at matched wall. capmle_ctl is the control and a
#: replicate of the dec11 mle run. Width arms keep 64 dims per head.
CAPMLE_ARMS = {
    'capmle_ctl': {},
    'capmle_deep16': {'tf_layers': 16},
    'capmle_w768': {'tf_width': 768, 'tf_heads': 12},
    'capmle_w1024l12': {'tf_width': 1024, 'tf_layers': 12, 'tf_heads': 16},
    'capmle_bn32': {'cond_bottleneck': 32},
    'capmle_bn8': {'cond_bottleneck': 8},
    # owner 2026-12-16: every block in the chart's own order, so all three read the prefix row features (under 'auto'
    # a conditional policy alternates id / rev / permutation and only the id block is typed)
    'capmle_ord_id3': {'block_orders': 'id,id,id'},
}
#: one sbatch per group: capmle_ord_id3 was added after the first six were pushed
CAPMLE_GROUPS = {'capmle': ['capmle_ctl', 'capmle_deep16', 'capmle_w768', 'capmle_w1024l12', 'capmle_bn32', 'capmle_bn8'],
                 'capmle_ord': ['capmle_ord_id3']}
CAPMLE_STEPS = 75000
CAPMLE_WALL = '12:00:00'


def capmle_arm(store, smiles, name, nf_over, steps=CAPMLE_STEPS, lr=None):
    """`lr` (absolute): the MLE stage's held LR in place of the schedule's 0.2 x seed_lr, reached by the same ramp
    (200 steps at 0.05 x seed_lr, then geometric over 1,000 steps)."""
    cfg = mle(store, smiles, mle_steps=steps)
    nf = cfg['model']['nf']
    assert (nf['tf_width'], nf['tf_layers'], nf['tf_heads'], nf['n_blocks']) == (512, 8, 8, 3), nf
    assert not nf.get('cond_bottleneck'), nf.get('cond_bottleneck')
    assert nf['block_orders'] == 'auto', nf['block_orders']
    nf.update(nf_over)
    if lr is not None:
        sched = cfg['protocols'][cfg['protocol']]['stages'][0]['lr_schedule']
        assert [g['to'] for g in sched] == [0.05, 0.2, 0.2], sched
        mult = lr / float(cfg['lr_control']['seed_lr'])
        sched[1]['to'] = sched[2]['to'] = mult
    cfg['run_name'] = name
    return cfg


#: the capacity MLE leg's second round (owner 2026-12-17; arms A-E of the pitch): same recipe, 12 h wall, read against
#: capmle_ctl at matched steps and matched wall. (nf override, held MLE LR or None = the control's 2.5e-5)
#: nb6 / nb4: explicit orders so only block 0 is in the chart's own order (typed_blocks: only id blocks read the
#: prefix features, at ~0.1 s a step each); the permutations are fixed lists of the 12 FD slot rows (P1, P2, P1 reversed)
CAPMLE_P1, CAPMLE_P2 = '6.5.7.0.8.2.10.3.9.11.4.1', '1.6.7.11.10.0.9.3.4.8.5.2'
CAPMLE_P1R = '.'.join(reversed(CAPMLE_P1.split('.')))
CAPMLE_R2_ARMS = {
    'capmle_lr1e-4': ({}, 1e-4),
    'capmle_w768_lr1e-4': ({'tf_width': 768, 'tf_heads': 12}, 1e-4),
    'capmle_w1024l6': ({'tf_width': 1024, 'tf_layers': 6, 'tf_heads': 16}, None),
    'capmle_nb6': ({'n_blocks': 6, 'block_orders': f'id,rev,{CAPMLE_P1},{CAPMLE_P2},rev,{CAPMLE_P1R}'}, None),
    'capmle_nb4': ({'n_blocks': 4, 'block_orders': f'id,rev,{CAPMLE_P1},rev'}, None),
}

#: the capacity MLE leg's third round (owner 2026-12-17): capmle_lr1e-4 sat at the top of the bracket twice (dec13 and
#: the capacity leg), so the held MLE LR goes one step higher, same recipe, ramp and wall; read against capmle_lr1e-4
CAPMLE_R3_ARMS = {
    'capmle_lr2e-4': ({}, 2e-4),
}

#: the capacity MLE leg's schedule-free arms (--cap-mle-sf, owner 2026-12-17): capmle_lr1e-4's recipe and model with
#: optimizer schedule_free (schedulefree_adamw.AdamWScheduleFree on the policy; evaluations and checkpoints read its
#: average x) in place of Adam and the weight average (ema_decay null), at the held MLE LR (absolute) reached by the same
#: ramp; read against capmle_lr1e-4 and capmle_lr2e-4
CAPMLE_SF_ARMS = {'capmle_sf1e-4': 1e-4, 'capmle_sf2e-4': 2e-4}


def capmle_sf_arm(store, smiles, name, lr):
    cfg = capmle_arm(store, smiles, name, {}, lr=lr)
    assert cfg['optimizer'] == 'adam' and cfg['ema_decay'] == 0.999, (cfg['optimizer'], cfg['ema_decay'])
    cfg['optimizer'] = 'schedule_free'
    cfg['ema_decay'] = None
    return cfg


#: the capacity MLE leg's SOAP arms (--cap-mle-soap, owner 2026-12-19): capmle_lr1e-4's and capmle_lr2e-4's recipe,
#: model, ramp and weight average with optimizer soap (soap_optim.SOAP on the policy, the `soap` block at its code
#: defaults, as the TB arms run it) in place of Adam; every MLE arm before these ran Adam; read against capmle_lr1e-4 and
#: capmle_lr2e-4 at matched wall
CAPMLE_SOAP_ARMS = {'capmle_soap_lr1e-4': 1e-4, 'capmle_soap_lr2e-4': 2e-4}


def capmle_soap_arm(store, smiles, name, lr):
    cfg = capmle_arm(store, smiles, name, {}, lr=lr)
    assert cfg.get('optimizer', 'adam') == 'adam' and cfg.get('soap') is None, (cfg.get('optimizer'), cfg.get('soap'))
    assert cfg['ema_decay'] == 0.999 and cfg['use_weight_decay'] is False, (cfg['ema_decay'], cfg['use_weight_decay'])
    cfg['optimizer'] = 'soap'
    return cfg


#: the recipe battery (--recipe-dec19, owner 2026-12-19), three groups, one sbatch each:
#: recipe_fork: plateau forks from capall's start (CAP_SOURCE, as FORK_ARMS) combining the fork winners: Huber knees
#: (replay, stored rows) in nats, peak TB LR (absolute), and the replay tether {floor, floor_rel, ceiling} at
#: fwd_rollout_every 20 (None = the fixed period 5 of tbctl_k5); read against fork_knee_replay10 and fork_knee_r5_bwd5
RECIPE_TETHER = {'floor': -0.1, 'floor_rel': 0.15, 'ceiling': 0.5}
RECIPE_FORK_ARMS = {
    'fork3_r10_b5': ({'replay': 10.0, 'bwd': 5.0}, LONG_PEAK, None),
    'fork3_r20_b5': ({'replay': 20.0, 'bwd': 5.0}, LONG_PEAK, None),
    'fork3_r10_b2': ({'replay': 10.0, 'bwd': 2.0}, LONG_PEAK, None),
    'fork3_r10_b5_lr5e-6': ({'replay': 10.0, 'bwd': 5.0}, 5e-6, None),
    'fork3_r10_b5_tether': ({'replay': 10.0, 'bwd': 5.0}, LONG_PEAK, RECIPE_TETHER),
}
#: recipe_tbmle: TB from an MLE checkpoint (weights only, the TB stage from its weight average) at long_ctl's settings
#: with the fork3_r10_b5 knees, RECIPE_TBMLE_STEPS steps: the pair differs only in the MLE start, both 150k MLE steps
#: from the same run, mle_src_dec13 at 2.5e-5 throughout and mlemore_lr1e-4 at 1e-4 from ~76k
RECIPE_TBMLE_ARMS = {'tbmle_src': 'exp6_dec11_mle_src_dec13.pt', 'tbmle_more': MLE_MORE_FINAL}
RECIPE_TBMLE_STEPS = 20000
RECIPE_TBMLE_WALL = '16:00:00'
#: recipe_mle: the two MLE wins together (width 768 and held LR 2e-4), read against capmle_lr2e-4 and
#: capmle_w768_lr1e-4 at matched wall
RECIPE_MLE_ARMS = {'capmle_w768_lr2e-4': ({'tf_width': 768, 'tf_heads': 12}, 2e-4)}
RECIPE_GROUPS = {'recipe_fork': list(RECIPE_FORK_ARMS), 'recipe_tbmle': list(RECIPE_TBMLE_ARMS),
                 'recipe_mle': list(RECIPE_MLE_ARMS)}


def set_knees(cfg, knees):
    t = tb_stage(cfg)
    for branch, knee in knees.items():
        assert t['loss_coeffs'][branch]['beta'] == TB_KNEES[branch], (branch, t['loss_coeffs'][branch])
        t['loss_coeffs'][branch]['beta'] = float(knee)
    return cfg


def recipe_fork(store, smiles, name, knees, peak, tether):
    cfg = set_knees(fork_arm(store, smiles, name, peak, {}, {}), knees)
    if tether is not None:
        t = tb_stage(cfg)
        assert t['fwd_rollout_every'] == 5 and t['replay_tether'] == _SENSOR, (t['fwd_rollout_every'], t['replay_tether'])
        t['fwd_rollout_every'] = 20
        t['replay_tether'] = dict(tether)
        assert cfg['buffers']['store']['growth_per_step'] == LONG_KICK['growth_per_step']   # kicks unchanged by the period
    return cfg


def recipe_tbmle(store, smiles, name, source, steps=RECIPE_TBMLE_STEPS, knees=RECIPE_FORK_ARMS['fork3_r10_b5'][0],
                 peak=LONG_PEAK):
    cfg = set_knees(long_arm(store, smiles, name, source, 'tbctl_k5', None, steps, peak=peak), knees)
    cfg['archive_period'] = None   # the stage's tb_exit snapshot is the save worth keeping
    return cfg


#: the capacity MLE continuations (--cap-mle-more, owner 2026-12-17: run the bottleneck arms and their control on until
#: the held-out gap shows, past ~100k steps): a FULL load of each arm's own running checkpoint (weights, optimiser, weight
#: average, step count and the stage clock, so the LR stays at its held 2.5e-5: no jump and no ramp) under the run name
#: <arm>_more, the MLE stage cap raised to CAPMLE_MORE_STEPS, and the held-out molecules' stored crystals added
#: (test_crystals_path: eval_bwd_test_random/ and eval_bwd_test_scaffold/, the scaffold split being the gap that opened
#: by 100-135k steps in the dec13 study). fresh_on_switch: MLE reads file anchors only (as mle_more). Archives every
#: LONG_RESUME_ARCHIVE steps (full checkpoints: /scratch is tight). Each arm also gets <arm>_more_resume.yaml
#: (resume_of: a full load of the continuation's OWN running checkpoint) for a requeue after a wall cut or crash; the
#: first sbatch refuses an arm whose continuation already has a running checkpoint (rerunning it from the source would
#: overwrite that progress) and neither sbatch requeues itself.
#: capmle_w768 (owner 2026-12-17, arm F): the leg's wall-time winner, run on to the same cap; appended last so the
#: array indices of the three submitted first are unchanged
CAPMLE_MORE = ('capmle_ctl', 'capmle_bn8', 'capmle_bn32', 'capmle_w768')
CAPMLE_MORE_STEPS = 200000
CAPMLE_MORE_WALL = '36:00:00'
HELDOUT_STORE = f'{STORE}/store_heldout.pt'
#: the continuation sbatch's extra preflight: the mixed xcond code, the held-out store file, and a source that is no
#: longer being written (a running checkpoint is saved every 50 steps; one touched in the last 10 minutes is a live run)
CAPMLE_MORE_PREFLIGHT = """if ! grep -q 'def mixed_xcond_metrics' ${WORKDIR}/eval/xcond.py; then
    echo "FATAL: ${WORKDIR} lacks the mixed xcond matrix -- git pull gfn-diffusion" >&2; exit 1
fi
if [ ! -s @HELDOUT@ ]; then
    echo "FATAL: no held-out store file @HELDOUT@ (test_crystals_path)" >&2; exit 1
fi
for ARM in ${GROUP}; do
    SRC=$(awk '/^checkpoint_name:/{print $2}' ${ARMS}/${ARM}.yaml)
@OWN_GUARD@    if [ -n "$(find ${CKDIR}/${SRC} -mmin -10 2>/dev/null)" ]; then
        echo "FATAL: ${ARM}'s source ${CKDIR}/${SRC} was written in the last 10 minutes: its run is still going -- submit after it ends" >&2; exit 1
    fi
    echo "${ARM} source: $(ls -l --time-style=+%Y-%m-%dT%H:%M ${CKDIR}/${SRC} 2>/dev/null)"
done
"""


def capmle_more(store, smiles, arm, steps=CAPMLE_MORE_STEPS):
    cfg = capmle_arm(store, smiles, arm, CAPMLE_ARMS[arm], steps=steps)
    first = cfg['protocols'][cfg['protocol']]['stages'][0]
    assert first['max_steps'] == steps, first['max_steps']
    assert cfg['test_crystals_path'] is None and cfg['test_molecules_path'], cfg['test_molecules_path']
    cfg.update(run_name=f'{arm}_more', continue_from_checkpoint=False, load_weights_only=False,
               checkpoint_name=running_name(HERE / f'{arm}.yaml'), warm_start_ignore_problem_keys=None,
               test_crystals_path=HELDOUT_STORE)
    cfg['buffers']['fresh_on_switch'] = True
    cfg['archive_period'] = LONG_RESUME_ARCHIVE
    return cfg


#: the first continuation sbatch's guard: a continuation that already has its own running checkpoint is requeued with
#: the resume sbatch, never rerun from the source
CAPMLE_MORE_OWN_GUARD = """    RUN=$(awk '/^run_name:/{print $2}' ${ARMS}/${ARM}.yaml)
    if ls ${CKDIR}/@TAG@_${RUN}_exp6-*_running.pt > /dev/null 2>&1; then
        echo "FATAL: ${ARM} would restart run @TAG@_${RUN} from its source, but ${CKDIR} already holds its running checkpoint -- requeue with submit_@TAG@_capmle_more_resume.sbatch" >&2; exit 1
    fi
"""


def no_requeue(text):
    line = next(l for l in text.splitlines() if l.startswith('#SBATCH --array='))
    return text.replace(line, line + '\n#SBATCH --no-requeue', 1)


def resume_of(cfg, running):
    """The requeue twin of an arm: a full load of this run's own running checkpoint `running`, named, so a missing
    file raises at load (continue_from_checkpoint without a name starts fresh when no matching file is found)."""
    cfg = dict(cfg)
    cfg.update(continue_from_checkpoint=False, checkpoint_name=running, load_weights_only=False,
               warm_start_ignore_problem_keys=None, archive_period=LONG_RESUME_ARCHIVE)
    return cfg


def running_name(path):
    """The running checkpoint's file name for the arm config at `path`: <tag>_<run_name>_<problem slug>_running.pt,
    the slug computed by the trainer's own utils.problem_slug (Checkpointer.path_for)."""
    import utils
    a = utils.resolve_derived_config(utils.preflight_config(utils.dict2namespace(utils.load_yaml(str(path)))))
    return f'{a.tag}_{a.run_name}_{utils.problem_slug(a, utils.get_problem_definition(a))}_running.pt'


#: the long sbatch's per-arm guard, after the template's checkpoint lines: an arm that loads weights from a source
#: (load_weights_only true) whose run already has a running checkpoint is refused (a resubmit or requeue would restart
#: it from the source and overwrite that file); the glob is anchored on the energy so long_ctl does not match long_ctl_T5
LONG_GUARD = """    if [ "$(awk '/^load_weights_only:/{print $2}' ${ARMS}/${ARM}.yaml)" = "true" ]; then
        RUN=$(awk '/^run_name:/{print $2}' ${ARMS}/${ARM}.yaml)
        if ls ${CKDIR}/@TAG@_${RUN}_exp6-*_running.pt > /dev/null 2>&1; then
            echo "FATAL: ${ARM} would restart run @TAG@_${RUN} from its source, but ${CKDIR} already holds its running checkpoint -- requeue with the resume sbatch" >&2; exit 1
        fi
    fi
"""


def long_sbatch(text, requeue):
    """The long arms' sbatch: LONG_GUARD after the template's checkpoint checks, the resume check's glob anchored
    on the energy, and --no-requeue unless `requeue`."""
    at = '    cp ${ARMS}/${ARM}.yaml ${LOGS}/${ARM}_${SLURM_JOB_ID}.yaml\n'
    assert text.count(at) == 1, 'template copy line'
    text = text.replace(at, LONG_GUARD.replace('@TAG@', TAG) + at)
    glob = f'${{CKDIR}}/{TAG}_${{RUN}}_*_running.pt'
    assert text.count(glob) == 1, 'template resume glob'
    text = text.replace(glob, f'${{CKDIR}}/{TAG}_${{RUN}}_exp6-*_running.pt')
    if not requeue:
        line = next(l for l in text.splitlines() if l.startswith('#SBATCH --array='))
        text = text.replace(line, line + '\n#SBATCH --no-requeue', 1)
    return text


def walled(text, wall, ram_gb):
    assert text.count('#SBATCH --time=2-00:00:00') == 1 and text.count(f'#SBATCH --mem={RAM_GB}G') == 1, 'template'
    return text.replace('#SBATCH --time=2-00:00:00', f'#SBATCH --time={wall}').replace(
        f'#SBATCH --mem={RAM_GB}G', f'#SBATCH --mem={ram_gb}G')


#: the tbctl sbatch's extra preflight: the code its arms' keys need, in the style of the template's own checks
TBCTL_PREFLIGHT = """if [ ! -s ${WORKDIR}/overfit_control.py ] || ! grep -q twin_readout ${WORKDIR}/train.py || ! grep -q growth_per_step ${WORKDIR}/train.py || ! grep -q store_refresh ${WORKDIR}/train.py; then
    echo "FATAL: ${WORKDIR} lacks overfit_control.py / stage.twin_readout / buffers.store.growth_per_step / stage.store_refresh -- git pull gfn-diffusion" >&2; exit 1
fi
"""


def localize(cfg, ckdir, molecules, eval_period, smoke):
    cfg = uni.localize(cfg, ckdir, eval_samples=10 * cfg['batch_size'], eval_period=eval_period)
    cfg['tag'] = f'{TAG}_local'
    cfg['noised_prior']['train_molecules'] = molecules
    cfg['smoke'] = smoke
    return cfg


def write(cfg, out=HERE, name=ARM):
    (out / f'{name}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8', newline='\n')


def sbatch(arms=(ARM,), preflight=''):
    """The array job from unified_nov23's submit_template.sbatch; `preflight` is inserted before the per-arm checks."""
    text = (uni.HERE / 'submit_template.sbatch').read_text(encoding='utf-8')
    if preflight:
        at = text.index('for ARM in ${GROUP}; do')
        text = text[:at] + preflight + text[at:]
    return (text.replace('@TAG@', TAG).replace('@ARMS@', ' '.join(arms)).replace('@NARMS@', str(len(arms) - 1))
            .replace('@RAM_GB@', str(RAM_GB)))


#: the SOAP MLE leg's second round (--cap-mle-soap2, owner 2026-12-20), both with the held-out molecules' stored
#: crystals (test_crystals_path HELDOUT_STORE: eval_bwd_test_random/ and eval_bwd_test_scaffold/):
#: capmle_soap_lr4e-4 = capmle_soap_lr2e-4 at held LR 4e-4 (2e-4 topped the 1e-4 / 2e-4 bracket), fresh, CAPMLE_WALL;
#: capmle_soap_lr2e-4_more = a FULL load of capmle_soap_lr2e-4's running checkpoint (weights, SOAP state, weight
#: average, step count and stage clock: the LR stays at its held 2e-4, no jump, no ramp), the MLE stage cap raised to
#: CAPMLE_MORE_STEPS, fresh_on_switch as capmle_more, CAPMLE_MORE_WALL, with a _resume twin for a requeue
CAPMLE_SOAP2_FRESH = {'capmle_soap_lr4e-4': 4e-4}
CAPMLE_SOAP2_MORE = ('capmle_soap_lr2e-4', 2e-4)
HELDOUT_PREFLIGHT = """if [ ! -s @HELDOUT@ ]; then
    echo "FATAL: no held-out store file @HELDOUT@ (test_crystals_path)" >&2; exit 1
fi
"""


def with_heldout(cfg):
    assert cfg['test_crystals_path'] is None and cfg['test_molecules_path'], cfg['test_molecules_path']
    cfg['test_crystals_path'] = HELDOUT_STORE
    return cfg


def capmle_soap_more(store, smiles, arm, lr, steps=CAPMLE_MORE_STEPS):
    cfg = with_heldout(capmle_soap_arm(store, smiles, arm, lr))
    first = cfg['protocols'][cfg['protocol']]['stages'][0]
    first['max_steps'] = steps
    cfg.update(run_name=f'{arm}_more', continue_from_checkpoint=False, load_weights_only=False,
               checkpoint_name=running_name(HERE / f'{arm}.yaml'), warm_start_ignore_problem_keys=None,
               epochs=steps + uni.LOOP_MARGIN)
    cfg['buffers']['fresh_on_switch'] = True
    cfg['archive_period'] = LONG_RESUME_ARCHIVE
    return cfg


#: tbsoap100k (--tb-soap, owner 2026-12-21): TB from the SOAP MLE continuation's 100k-step archive (weights only, the TB
#: stage from its weight average) at the settings the fork battery picked: Huber knees replay 10 / stored 2, peak LR
#: 5e-6, 100 kicks a step, the held-out molecules' stored crystals evaluated (with_heldout). Per arm (fwd_rollout_every,
#: TB steps): a step costs ~0.5 h per 1,000 at period 5 and ~1 h at period 1 (fork3_r10_b5_tether at k_eff 1), so the
#: step counts give both arms ~20 h and each its LR decay over its own last sixth
TBSOAP_SOURCE = ('capmle_soap_lr2e-4_more', 100000)
TBSOAP_KNEES = {'replay': 10.0, 'bwd': 2.0}
TBSOAP_PEAK = 5e-6
TBSOAP_ARMS = {'tbsoap100k_k5': (5, 40000), 'tbsoap100k_k1': (1, 20000)}
TBSOAP_WALL = '28:00:00'


def archive_name(path, step):
    """The step archive's file name for the arm config at `path` (Checkpointer.archive: <run>_<slug>_step<step>.pt)."""
    name = running_name(path)
    assert name.endswith('_running.pt'), name
    return name[:-len('running.pt')] + f'step{step}.pt'


def tbsoap(store, smiles, name, every, steps, source):
    cfg = with_heldout(recipe_tbmle(store, smiles, name, source, steps=steps, knees=TBSOAP_KNEES, peak=TBSOAP_PEAK))
    t = tb_stage(cfg)
    assert t['fwd_rollout_every'] == 5 and t['replay_tether'] == _SENSOR, (t['fwd_rollout_every'], t['replay_tether'])
    t['fwd_rollout_every'] = every
    assert cfg['buffers']['store']['growth_per_step'] == LONG_KICK['growth_per_step']   # kicks unchanged by the period
    return cfg


#: tbsoap100k_k5_wall62 (--tb-soap-wall, owner 2026-12-21): tbsoap100k_k5 with a harder density wall that starts at
#: packing 0.62 (energy_config.density_wall_start) at coefficient 1000: 1.0 kT at packing 0.59, 5.7 at 0.55, 18.5 at
#: 0.50, against 0, 0 and 0.04 under tbsoap100k_k5's wall (10 from 0.55). Nothing else differs
WALL62 = {'density_coeff': 1000.0, 'density_wall_start': 0.62}
WALL62_ARM = 'tbsoap100k_k5_wall62'
WALL_START_PREFLIGHT = """if ! grep -q 'density_wall_start: Optional' ${WORKDIR}/energies/molecular_crystal.py; then
    echo "FATAL: ${WORKDIR} lacks energy_config.density_wall_start -- git pull gfn-diffusion" >&2; exit 1
fi
"""


def tbsoap_wall(store, smiles, source):
    cfg = tbsoap(store, smiles, WALL62_ARM, *TBSOAP_ARMS['tbsoap100k_k5'], source)
    ec = cfg['energy_config']
    assert (ec['density_coeff'], ec['density_reference_temperature'], ec['temperature']) == (10.0, 2.5, 2.5), ec
    ec.update(WALL62)
    return cfg


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--local', default=None, help='write a local config into this directory')
    p.add_argument('--ckdir', default=None, help='local: checkpoints directory')
    p.add_argument('--molecules', type=int, default=None, help='local: noised_prior.train_molecules')
    p.add_argument('--batch', type=int, default=None, help='local: batch size')
    p.add_argument('--mle-steps', type=int, default=None, help='local: MLE stage steps')
    p.add_argument('--ram-gb', type=float, default=8.0, help='local: buffers.store.ram_gb')
    p.add_argument('--eval-period', type=int, default=None, help='local: eval_period (default a quarter of the steps)')
    p.add_argument('--name', default='mle_local', help='local: run_name and file name')
    p.add_argument('--smoke', action='store_true', help='local: smoke true (wandb tag smoke)')
    p.add_argument('--tb-from', default=None, help='cluster: write the TB LR-sweep arms (tb_<peak>.yaml, '
                                                    'submit_exp6_dec11_tb.sbatch) loading this MLE checkpoint name')
    p.add_argument('--tb-ctl-from', default=None, help='cluster: write the overfit-reading arms (tbctl_*.yaml, '
                                                        'submit_exp6_dec11_tbctl.sbatch) loading this MLE checkpoint '
                                                        'name')
    p.add_argument('--tb-ctl-lr-from', default=None, help='cluster: write the lower-peak arms of --group '
                                                           '(TB_CTL_LR_GROUPS, submit_exp6_dec11_<group>.sbatch) '
                                                           'loading this MLE checkpoint name')
    p.add_argument('--group', default='tbctl_lr', choices=list(TB_CTL_LR_GROUPS),
                   help='--tb-ctl-lr-from: the arm group')
    p.add_argument('--out', default=None, help='--tb-ctl-from / --tb-ctl-lr-from: write into this directory '
                                               '(default: beside make.py)')
    p.add_argument('--mle-lr-from', default=None, help='cluster: write the MLE LR continuation arms (mle_lr*.yaml, '
                                                        'submit_exp6_dec11_mlelr.sbatch) loading this MLE checkpoint name')
    p.add_argument('--tests-from', default=None, help='cluster: write the dec15 test arms (tbctl_k5_rerun, '
                   'tbctl_k5_r1, mlemore_lr1e-4, tbctl_k5_mlemore) and their three sbatches; CK = tbctl_k5\'s source')
    p.add_argument('--resume-probe', action='store_true', help='cluster: write resume_probe.yaml and '
                                                                'submit_exp6_dec11_probe.sbatch (wall PROBE_WALL)')
    p.add_argument('--long-from', default=None, help='cluster: write the week-long arms LONG_ARMS (long_*.yaml, '
                                                      'long_*_resume.yaml, submit_exp6_dec11_long.sbatch and '
                                                      'submit_exp6_dec11_long_resume.sbatch) loading this TB snapshot')
    p.add_argument('--t5-wall', action='store_true', help='cluster: write long_T5_wall.yaml (+ _resume) and '
                   'submit_exp6_dec11_t5wall[_resume].sbatch, loading long_ctl_T5\'s running checkpoint')
    p.add_argument('--cap', action='store_true', help='cluster: write the capacity-test arms CAP_ARMS (cap*.yaml, '
                   'submit_exp6_dec11_cap.sbatch), loading a copy of long_ctl\'s running checkpoint made at job start')
    p.add_argument('--fork', action='store_true', help='cluster: write the plateau forks FORK_ARMS (fork_*.yaml, '
                   'submit_exp6_dec11_<group>.sbatch per FORK_GROUPS), loading capall\'s start CAP_SOURCE')
    p.add_argument('--cap-mle', action='store_true', help='cluster: write the capacity MLE leg CAPMLE_ARMS '
                   '(capmle_*.yaml, submit_exp6_dec11_capmle.sbatch, wall CAPMLE_WALL), fresh MLE from scratch')
    p.add_argument('--cap-mle-more', action='store_true', help='cluster: write the capacity MLE continuations CAPMLE_MORE '
                   '(<arm>_more.yaml, submit_exp6_dec11_capmle_more.sbatch, wall CAPMLE_MORE_WALL), each a full load '
                   'of its arm\'s running checkpoint')
    p.add_argument('--cap-mle-r2', action='store_true', help='cluster: write the capacity MLE leg\'s second round '
                   'CAPMLE_R2_ARMS (submit_exp6_dec11_capmle_r2.sbatch, wall CAPMLE_WALL), fresh MLE from scratch')
    p.add_argument('--cap-mle-r3', action='store_true', help='cluster: write the capacity MLE leg\'s third round '
                   'CAPMLE_R3_ARMS (submit_exp6_dec11_capmle_r3.sbatch, wall CAPMLE_WALL), fresh MLE from scratch')
    p.add_argument('--cap-mle-sf', action='store_true', help='cluster: write the capacity MLE leg\'s schedule-free arms '
                   'CAPMLE_SF_ARMS (submit_exp6_dec11_capmle_sf.sbatch, wall CAPMLE_WALL), fresh MLE from scratch')
    p.add_argument('--cap-mle-soap', action='store_true', help='cluster: write the capacity MLE leg\'s SOAP arms '
                   'CAPMLE_SOAP_ARMS (submit_exp6_dec11_capmle_soap.sbatch, wall CAPMLE_WALL), fresh MLE from scratch')
    p.add_argument('--recipe-dec19', action='store_true', help='cluster: write the recipe battery RECIPE_GROUPS '
                   '(submit_exp6_dec11_recipe_{fork,tbmle,mle}.sbatch)')
    p.add_argument('--tb-soap-wall', action='store_true', help='cluster: write WALL62_ARM (tbsoap100k_k5 with the '
                   'harder density wall WALL62) and submit_exp6_dec11_tbsoap_wall.sbatch')
    p.add_argument('--tb-soap', action='store_true', help='cluster: write TBSOAP_ARMS (TB from the SOAP MLE '
                   'continuation\'s archive TBSOAP_SOURCE) and submit_exp6_dec11_tbsoap.sbatch')
    p.add_argument('--cap-mle-soap2', action='store_true', help='cluster: write CAPMLE_SOAP2_FRESH '
                   '(submit_exp6_dec11_capmle_soap2.sbatch) and capmle_soap_lr2e-4_more (+ _resume; '
                   'submit_exp6_dec11_capmle_soap_more[_resume].sbatch)')
    a = p.parse_args()
    if a.tb_soap_wall:
        run, step = TBSOAP_SOURCE
        source = archive_name(HERE / f'{run}.yaml', step)
        write(tbsoap_wall(STORE, SMILES, source), name=WALL62_ARM)
        pre = TBCTL_PREFLIGHT + HELDOUT_PREFLIGHT.replace('@HELDOUT@', HELDOUT_STORE) + WALL_START_PREFLIGHT
        (HERE / f'submit_{TAG}_tbsoap_wall.sbatch').write_text(
            long_sbatch(walled(sbatch([WALL62_ARM], pre), TBSOAP_WALL, LONG_RAM_GB), requeue=False),
            encoding='utf-8', newline='\n')
        print(f'{WALL62_ARM} and submit_{TAG}_tbsoap_wall.sbatch in {HERE}, from {source}')
    elif a.tb_soap:
        run, step = TBSOAP_SOURCE
        source = archive_name(HERE / f'{run}.yaml', step)
        for name, (every, steps) in TBSOAP_ARMS.items():
            write(tbsoap(STORE, SMILES, name, every, steps, source), name=name)
        pre = TBCTL_PREFLIGHT + HELDOUT_PREFLIGHT.replace('@HELDOUT@', HELDOUT_STORE)
        (HERE / f'submit_{TAG}_tbsoap.sbatch').write_text(
            long_sbatch(walled(sbatch(list(TBSOAP_ARMS), pre), TBSOAP_WALL, LONG_RAM_GB), requeue=False),
            encoding='utf-8', newline='\n')
        print(f'{", ".join(TBSOAP_ARMS)} and submit_{TAG}_tbsoap.sbatch in {HERE}, from {source}')
    elif a.cap_mle_soap2:
        for name, lr in CAPMLE_SOAP2_FRESH.items():
            write(with_heldout(capmle_soap_arm(STORE, SMILES, name, lr)), name=name)
        (HERE / f'submit_{TAG}_capmle_soap2.sbatch').write_text(
            walled(sbatch(list(CAPMLE_SOAP2_FRESH), HELDOUT_PREFLIGHT.replace('@HELDOUT@', HELDOUT_STORE)),
                   CAPMLE_WALL, RAM_GB), encoding='utf-8', newline='\n')
        arm, lr = CAPMLE_SOAP2_MORE
        cfg = capmle_soap_more(STORE, SMILES, arm, lr)
        write(cfg, name=f'{arm}_more')
        write(resume_of(cfg, running_name(HERE / f'{arm}_more.yaml')), name=f'{arm}_more_resume')
        pre = CAPMLE_MORE_PREFLIGHT.replace('@HELDOUT@', HELDOUT_STORE)
        guard = CAPMLE_MORE_OWN_GUARD.replace('@TAG@', TAG).replace('capmle_more_resume', 'capmle_soap_more_resume')
        for suffix, arms, g in (('', [f'{arm}_more'], guard), ('_resume', [f'{arm}_more_resume'], '')):
            (HERE / f'submit_{TAG}_capmle_soap_more{suffix}.sbatch').write_text(
                no_requeue(walled(sbatch(arms, pre.replace('@OWN_GUARD@', g)), CAPMLE_MORE_WALL, RAM_GB)),
                encoding='utf-8', newline='\n')
        print(f'{", ".join(CAPMLE_SOAP2_FRESH)}, {arm}_more (+ _resume) and submit_{TAG}_capmle_soap2 / '
              f'capmle_soap_more[_resume].sbatch in {HERE}')
    elif a.recipe_dec19:
        for name, (knees, peak, tether) in RECIPE_FORK_ARMS.items():
            write(recipe_fork(STORE, SMILES, name, knees, peak, tether), name=name)
        for name, source in RECIPE_TBMLE_ARMS.items():
            write(recipe_tbmle(STORE, SMILES, name, source), name=name)
        for name, (over, lr) in RECIPE_MLE_ARMS.items():
            write(capmle_arm(STORE, SMILES, name, over, lr=lr), name=name)
        fork_pre = TBCTL_PREFLIGHT + FORK_PREFLIGHT.replace('@SRC@', CAP_SOURCE)
        for group, text in (
                ('recipe_fork', long_sbatch(walled(sbatch(RECIPE_GROUPS['recipe_fork'], fork_pre), CAP_WALL, LONG_RAM_GB),
                                            requeue=False)),
                ('recipe_tbmle', long_sbatch(walled(sbatch(RECIPE_GROUPS['recipe_tbmle'], TBCTL_PREFLIGHT),
                                                    RECIPE_TBMLE_WALL, LONG_RAM_GB), requeue=False)),
                ('recipe_mle', walled(sbatch(RECIPE_GROUPS['recipe_mle']), CAPMLE_WALL, RAM_GB))):
            (HERE / f'submit_{TAG}_{group}.sbatch').write_text(text, encoding='utf-8', newline='\n')
        print(f'{", ".join(n for g in RECIPE_GROUPS.values() for n in g)} and submit_{TAG}_{{{",".join(RECIPE_GROUPS)}}}'
              f'.sbatch in {HERE}')
    elif a.cap_mle_soap:
        for name, lr in CAPMLE_SOAP_ARMS.items():
            write(capmle_soap_arm(STORE, SMILES, name, lr), name=name)
        (HERE / f'submit_{TAG}_capmle_soap.sbatch').write_text(walled(sbatch(list(CAPMLE_SOAP_ARMS)), CAPMLE_WALL,
                                                                          RAM_GB), encoding='utf-8', newline='\n')
        print(f'{", ".join(CAPMLE_SOAP_ARMS)} and submit_{TAG}_capmle_soap.sbatch in {HERE}')
    elif a.cap_mle_sf:
        for name, lr in CAPMLE_SF_ARMS.items():
            write(capmle_sf_arm(STORE, SMILES, name, lr), name=name)
        (HERE / f'submit_{TAG}_capmle_sf.sbatch').write_text(walled(sbatch(list(CAPMLE_SF_ARMS)), CAPMLE_WALL, RAM_GB),
                                                              encoding='utf-8', newline='\n')
        print(f'{", ".join(CAPMLE_SF_ARMS)} and submit_{TAG}_capmle_sf.sbatch in {HERE}')
    elif a.cap_mle_r3:
        for name, (over, lr) in CAPMLE_R3_ARMS.items():
            write(capmle_arm(STORE, SMILES, name, over, lr=lr), name=name)
        (HERE / f'submit_{TAG}_capmle_r3.sbatch').write_text(walled(sbatch(list(CAPMLE_R3_ARMS)), CAPMLE_WALL, RAM_GB),
                                                              encoding='utf-8', newline='\n')
        print(f'{", ".join(CAPMLE_R3_ARMS)} and submit_{TAG}_capmle_r3.sbatch in {HERE}')
    elif a.cap_mle_r2:
        for name, (over, lr) in CAPMLE_R2_ARMS.items():
            write(capmle_arm(STORE, SMILES, name, over, lr=lr), name=name)
        (HERE / f'submit_{TAG}_capmle_r2.sbatch').write_text(walled(sbatch(list(CAPMLE_R2_ARMS)), CAPMLE_WALL, RAM_GB),
                                                              encoding='utf-8', newline='\n')
        print(f'{", ".join(CAPMLE_R2_ARMS)} and submit_{TAG}_capmle_r2.sbatch in {HERE}')
    elif a.cap_mle_more:
        names = [f'{arm}_more' for arm in CAPMLE_MORE]
        for arm in CAPMLE_MORE:
            cfg = capmle_more(STORE, SMILES, arm)
            write(cfg, name=f'{arm}_more')
            write(resume_of(cfg, running_name(HERE / f'{arm}_more.yaml')), name=f'{arm}_more_resume')
        pre = CAPMLE_MORE_PREFLIGHT.replace('@HELDOUT@', HELDOUT_STORE)
        for suffix, arms, guard in (('', names, CAPMLE_MORE_OWN_GUARD.replace('@TAG@', TAG)),
                                    ('_resume', [f'{n}_resume' for n in names], '')):
            (HERE / f'submit_{TAG}_capmle_more{suffix}.sbatch').write_text(
                no_requeue(walled(sbatch(arms, pre.replace('@OWN_GUARD@', guard)), CAPMLE_MORE_WALL, RAM_GB)),
                encoding='utf-8', newline='\n')
        print(f'{", ".join(names)} (+ _resume) and submit_{TAG}_capmle_more[_resume].sbatch in {HERE}')
    elif a.cap_mle:
        for name, over in CAPMLE_ARMS.items():
            write(capmle_arm(STORE, SMILES, name, over), name=name)
        assert sorted(sum(CAPMLE_GROUPS.values(), [])) == sorted(CAPMLE_ARMS), CAPMLE_GROUPS
        for group, names in CAPMLE_GROUPS.items():
            (HERE / f'submit_{TAG}_{group}.sbatch').write_text(walled(sbatch(names), CAPMLE_WALL, RAM_GB),
                                                               encoding='utf-8', newline='\n')
        print(f'{", ".join(CAPMLE_ARMS)} and submit_{TAG}_{{{",".join(CAPMLE_GROUPS)}}}.sbatch in {HERE}')
    elif a.fork:
        for name, (peak, knees, top) in FORK_ARMS.items():
            write(fork_arm(STORE, SMILES, name, peak, knees, top), name=name)
        for group, names in FORK_GROUPS.items():
            pre = TBCTL_PREFLIGHT + FORK_PREFLIGHT.replace('@SRC@', CAP_SOURCE) + FORK_GROUP_PREFLIGHT.get(group, '')
            (HERE / f'submit_{TAG}_{group}.sbatch').write_text(
                long_sbatch(walled(sbatch(names, pre), CAP_WALL, LONG_RAM_GB), requeue=False),
                encoding='utf-8', newline='\n')
        print(f'{", ".join(FORK_ARMS)} and submit_{TAG}_{{{",".join(FORK_GROUPS)}}}.sbatch in {HERE}, from {CAP_SOURCE}')
    elif a.cap:
        names = list(CAP_ARMS)
        for name, n_mol in CAP_ARMS.items():
            write(cap_arm(STORE, SMILES, name, n_mol), name=name)
        pre = (TBCTL_PREFLIGHT + CAP_PREFLIGHT.replace('@SRC@', CAP_SOURCE)
               .replace('@RUNNING@', running_name(HERE / 'long_ctl.yaml')))
        (HERE / f'submit_{TAG}_cap.sbatch').write_text(
            long_sbatch(walled(sbatch(names, pre), CAP_WALL, LONG_RAM_GB), requeue=False),
            encoding='utf-8', newline='\n')
        print(f'{", ".join(names)} and submit_{TAG}_cap.sbatch in {HERE}, from {CAP_SOURCE}')
    elif a.t5_wall:
        source = running_name(HERE / 'long_ctl_T5.yaml')
        cfg = long_t5_wall(STORE, SMILES, source)
        write(cfg, name=LONG_T5_WALL)
        write(resume_of(cfg, running_name(HERE / f'{LONG_T5_WALL}.yaml')), name=f'{LONG_T5_WALL}_resume')
        for suffix, names, requeue in (('t5wall', [LONG_T5_WALL], False),
                                       ('t5wall_resume', [f'{LONG_T5_WALL}_resume'], True)):
            (HERE / f'submit_{TAG}_{suffix}.sbatch').write_text(
                long_sbatch(walled(sbatch(names, TBCTL_PREFLIGHT + WALL_PREFLIGHT), LONG_WALL, LONG_RAM_GB), requeue),
                encoding='utf-8', newline='\n')
        print(f'{LONG_T5_WALL} (+ _resume) and submit_{TAG}_t5wall[_resume].sbatch in {HERE}, from {source}')
    elif a.long_from:
        arms = list(LONG_ARMS)
        for name in arms:
            settings, fracs, steps, temperature = LONG_ARMS[name]
            cfg = long_arm(STORE, SMILES, name, a.long_from, settings, fracs, steps, temperature)
            write(cfg, name=name)
            write(resume_of(cfg, running_name(HERE / f'{name}.yaml')), name=f'{name}_resume')
        live = [n for n in arms if n not in LONG_CANCELLED]
        for suffix, names, requeue in (('long', arms, False), ('long_resume', [f'{n}_resume' for n in live], True)):
            (HERE / f'submit_{TAG}_{suffix}.sbatch').write_text(
                long_sbatch(walled(sbatch(names, TBCTL_PREFLIGHT), LONG_WALL, LONG_RAM_GB), requeue),
                encoding='utf-8', newline='\n')
        print(f'{", ".join(arms)} (+ _resume) and submit_{TAG}_long[_resume].sbatch in {HERE}, from {a.long_from}')
    elif a.tests_from:
        write(tb_ctl(STORE, SMILES, 'tbctl_k5_rerun', a.tests_from, settings='tbctl_k5'), name='tbctl_k5_rerun')
        write(tb_ctl_r1(STORE, SMILES, 'tbctl_k5_r1', a.tests_from), name='tbctl_k5_r1')
        write(mle_more(STORE, SMILES), name=MLE_MORE_NAME)
        write(tb_ctl(STORE, SMILES, 'tbctl_k5_mlemore', MLE_MORE_FINAL, settings='tbctl_k5'), name='tbctl_k5_mlemore')
        for arms, sb, pre in ((list(TEST_GROUP), 'tbtest', TBCTL_PREFLIGHT + R1_PREFLIGHT), ([MLE_MORE_NAME], 'mlemore', ''),
                              (['tbctl_k5_mlemore'], 'mlemore_tb', TBCTL_PREFLIGHT)):
            (HERE / f'submit_{TAG}_{sb}.sbatch').write_text(long_sbatch(sbatch(arms, pre), requeue=False),
                                                            encoding='utf-8', newline='\n')
        print(f'tbctl_k5_rerun, tbctl_k5_r1 (submit_{TAG}_tbtest), {MLE_MORE_NAME} (submit_{TAG}_mlemore) and '
              f'tbctl_k5_mlemore (submit_{TAG}_mlemore_tb, after {MLE_MORE_FINAL} exists) in {HERE}')
    elif a.resume_probe:
        write(resume_probe(STORE, SMILES), name='resume_probe')
        text = sbatch(['resume_probe'], TBCTL_PREFLIGHT)
        assert text.count('#SBATCH --time=2-00:00:00') == 1, 'template wall line changed'
        text = text.replace('#SBATCH --time=2-00:00:00', f'#SBATCH --time={PROBE_WALL}')
        (HERE / f'submit_{TAG}_probe.sbatch').write_text(text, encoding='utf-8', newline='\n')
        print(f'resume_probe.yaml and submit_{TAG}_probe.sbatch in {HERE}, from {PROBE_SOURCE}')
    elif a.tb_ctl_from:
        out = Path(a.out) if a.out else HERE
        out.mkdir(parents=True, exist_ok=True)
        arms = list(TB_CTL_ARMS)
        for name in arms:
            write(tb_ctl(STORE, SMILES, name, a.tb_ctl_from), out=out, name=name)
        (out / f'submit_{TAG}_tbctl.sbatch').write_text(sbatch(arms, TBCTL_PREFLIGHT), encoding='utf-8',
                                                         newline='\n')
        print(f'{", ".join(arms)} and submit_{TAG}_tbctl.sbatch in {out}, from {a.tb_ctl_from}')
    elif a.tb_ctl_lr_from:
        out = Path(a.out) if a.out else HERE
        out.mkdir(parents=True, exist_ok=True)
        group = TB_CTL_LR_GROUPS[a.group]
        arms = list(group)
        for name in arms:
            peak, settings, steps = group[name]
            write(tb_ctl(STORE, SMILES, name, a.tb_ctl_lr_from, tb_steps=steps, peak=peak, settings=settings),
                  out=out, name=name)
        (out / f'submit_{TAG}_{a.group}.sbatch').write_text(sbatch(arms, TBCTL_PREFLIGHT), encoding='utf-8',
                                                             newline='\n')
        print(f'{", ".join(arms)} and submit_{TAG}_{a.group}.sbatch in {out}, from {a.tb_ctl_lr_from}')
    elif a.mle_lr_from:
        arms = list(MLE_LR_ARMS)
        for name in arms:
            write(mle_lr(STORE, SMILES, name, MLE_LR_ARMS[name], a.mle_lr_from), name=name)
        (HERE / f'submit_{TAG}_mlelr.sbatch').write_text(sbatch(arms), encoding='utf-8', newline='\n')
        print(f'{", ".join(arms)} and submit_{TAG}_mlelr.sbatch in {HERE}, from {a.mle_lr_from}')
    elif a.local:
        assert a.ckdir and a.molecules and a.batch and a.mle_steps, '--local needs --ckdir, --molecules, --batch, --mle-steps'
        for path in (a.local, a.ckdir):    # on D: only under LOCAL_RUNS, never beside data (owner, 2026-11-30)
            p_ = path.replace('\\', '/').upper()
            if p_.startswith(('D:', '/D/')):
                assert p_.replace('/D/', 'D:/', 1).startswith(LOCAL_RUNS.upper() + '/'), \
                    f'local outputs on D: go under {LOCAL_RUNS}/ ({path})'
        out = Path(a.local)
        out.mkdir(parents=True, exist_ok=True)
        c = mle(LOCAL_STORE, LOCAL_SMILES, batch=a.batch, mle_steps=a.mle_steps, ram_gb=a.ram_gb)
        c = localize(c, a.ckdir, a.molecules, a.eval_period or max(10, a.mle_steps // 4), a.smoke)
        c['run_name'] = a.name
        write(c, out, a.name)
        print(f'{out / (a.name + ".yaml")}: {a.molecules} molecules, batch {a.batch}, MLE {a.mle_steps}, '
              f'ram_gb {a.ram_gb}, smoke {a.smoke}')
    elif a.tb_from:
        arms = [f'tb_{k}' for k in TB_PEAKS]
        for (k, peak), name in zip(TB_PEAKS.items(), arms):
            write(tb(STORE, SMILES, name, peak, a.tb_from), name=name)
        (HERE / f'submit_{TAG}_tb.sbatch').write_text(sbatch(arms), encoding='utf-8', newline='\n')
        print(f'{", ".join(arms)} and submit_{TAG}_tb.sbatch in {HERE}, from {a.tb_from}')
    else:
        write(mle(STORE, SMILES))
        (HERE / f'submit_{TAG}.sbatch').write_text(sbatch(), encoding='utf-8', newline='\n')
        print(f'{ARM}.yaml and submit_{TAG}.sbatch in {HERE}')
