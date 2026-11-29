"""pool4_nov29: around pool4_nov28 pv_r25 (pooled VarGrad, stored share 0.25) at T 2.5 from mle4 (owner go 2026-11-29).

Every arm but fv_only and pv_r25_long is pool4_nov28's pooled() (configs/pool4_nov28/make.py) with one change:
  pv_r25          pool4_nov28 pv_r25 again: the control, on this code
  pv_r10          pooled_ratio 0.1 (stored share)
  fv_only         no stored rows in the loss: the forward branch's own condition-grouped VarGrad (fwd vg_lb 1, knee
                  pooled_beta's 40) on the fresh rows alone, at the full weight (fracs fwd 1, bwd 0); pooled_vg off
  pv_r25_rep4     4 fresh rows per condition (fwd repeats 4): half as many conditions per step, the same rows
  pv_r25_nogrow   no growth kicks (stored children = the prior's only): half the energy calls per step
  pv_r25_fwdmean  pooled_center fwd_mean: fresh rows centred on their own mean (detached), stored rows scored
                  against it at the knee
  pv_r25_long     pv_r25's settings, weights-only from pool4_nov28 pv_r25's tb_exit (PV_R25_EXIT), LONG_STEPS more
                  TB steps with the LR ramped again; its curves read on from that run's global step (step_offset)
  pv_r25_lr2      the TB LR ramped to 0.4 x base (pv_r25: 0.2), the same 2,000-step ramp
  pv_r25_lr4      ramped to 0.8 x base
  pv_r25_decay    ramped to 0.2 x base, then decayed geometrically to 0.02 x base over DECAY_STEPS
smoke_*: `smoke: true`, SMOKE_STEPS TB steps with the LR ramp cut to SMOKE_RAMP steps, an eval every SMOKE_EVAL steps
and an archive at SMOKE_ARCHIVE, so the ramp's end, the evals, an archive and the tb_exit snapshot all run inside it."""
import copy
import importlib.util
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('n28', HERE.parent / 'pool4_nov28' / 'make.py')
n28 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(n28)
p4 = n28.p4

TAG = 'pool4_nov29'
TB_STEPS = 40000
LONG_STEPS = 60000             # pv_r25_long: global steps 190,000 -> 250,000
SMOKE_STEPS, SMOKE_RAMP, SMOKE_DECAY, SMOKE_EVAL, SMOKE_ARCHIVE = 60, 20, 30, 20, 40
DECAY_STEPS = 36000            # pv_r25_decay: ramp to 0.2 over RAMP_STEPS, then 0.2 -> 0.02 by TB step 38,000
POOLED_BETA = 40.0             # pool4_nov28's pooled knee (fwd_loss_coeffs.pooled_beta default)
#: pool4_nov28 pv_r25's TB exit (snapshot:tb_exit), named as the trainer names a snapshot:
#: <tag>_<run_name>_<problem slug>_<snapshot>.pt, the slug that of mle4's problem (pv_r25 shares it). CHECK the file is
#: in the cluster CKDIR under this name before submitting (the sbatch refuses a missing checkpoint_name).
PV_R25_EXIT = 'pool4_nov28_pv_r25_elj-pool8_4sg_train_k4_metric-T2.5-1d2dd7_tb_exit.pt'


def _tb(cfg):
    return p4._tb(cfg)


def _tag(cfg):
    cfg['tag'] = TAG
    return cfg


def pooled(name, steps, ratio=0.25, **kw):
    return _tag(n28.pooled(name, steps, ratio, **kw))


def rep4(name, steps):
    cfg = pooled(name, steps)
    _tb(cfg)['loss_coeffs']['fwd']['repeats'] = 4.0
    return cfg


def fwdmean(name, steps):
    cfg = pooled(name, steps)
    _tb(cfg)['loss_coeffs']['fwd']['pooled_center'] = 'fwd_mean'
    return cfg


def fv_only(name, steps):
    cfg = pooled(name, steps)
    tb = _tb(cfg)
    fwd = tb['loss_coeffs']['fwd']
    fwd.update(pooled_vg=0.0, vg_lb=1.0, vg_by_condition=1.0, beta=POOLED_BETA)
    tb['fracs'] = {'fwd': 1.0, 'bwd': 0.0, 'replay': 0.0}
    return cfg


def lr(name, steps, to, decay_to=None):
    """pv_r25 with the TB LR ramped (the same RAMP_STEPS ramp) to `to` x the base LR instead of 0.2; with `decay_to`,
    a geometric decay from there to decay_to x the base over DECAY_STEPS, then held."""
    cfg = pooled(name, steps)
    sched = p4.ramp(to)
    if decay_to is not None:
        sched.append({'to': decay_to, 'steps': DECAY_STEPS, 'kind': 'geometric'})
    _tb(cfg)['lr_schedule'] = sched
    return cfg


def long(name, steps):
    cfg = pooled(name, steps)
    p4._set(cfg, 'checkpoint_name', PV_R25_EXIT)
    assert cfg['load_weights_only'] is True
    return cfg


ARMS = {
    'pv_r25': lambda s: pooled('pv_r25', s),
    'pv_r10': lambda s: pooled('pv_r10', s, 0.1),
    'fv_only': lambda s: fv_only('fv_only', s),
    'pv_r25_rep4': lambda s: rep4('pv_r25_rep4', s),
    'pv_r25_nogrow': lambda s: pooled('pv_r25_nogrow', s, growth=False),
    'pv_r25_fwdmean': lambda s: fwdmean('pv_r25_fwdmean', s),
    'pv_r25_long': lambda s: long('pv_r25_long', s),
    'pv_r25_lr2': lambda s: lr('pv_r25_lr2', s, 0.4),
    'pv_r25_lr4': lambda s: lr('pv_r25_lr4', s, 0.8),
    'pv_r25_decay': lambda s: lr('pv_r25_decay', s, 0.2, decay_to=0.02),
}
STEPS = {'pv_r25_long': LONG_STEPS}


def smoke(cfg):
    """The arm's LR schedule with its ramp cut to SMOKE_RAMP steps and any later segment to SMOKE_DECAY, so every
    segment's end runs inside the smoke."""
    tb = _tb(cfg)
    sched = tb['lr_schedule']
    assert sched[0]['kind'] == 'hold' and sched[1]['steps'] == p4.RAMP_STEPS, sched
    tb['lr_schedule'] = ([dict(sched[0]), dict(sched[1], steps=SMOKE_RAMP)]
                         + [dict(s, steps=SMOKE_DECAY) for s in sched[2:]])
    cfg.update(run_name=f"smoke_{cfg['run_name']}", smoke=True, eval_period=SMOKE_EVAL, archive_period=SMOKE_ARCHIVE)
    return cfg


def configs():
    out = {}
    for name, build in ARMS.items():               # smokes first: they take the first array indices
        sm = smoke(build(SMOKE_STEPS))
        out[sm['run_name']] = sm
    for name, build in ARMS.items():
        out[name] = build(STEPS.get(name, TB_STEPS))
        out[name]['run_name'] = name
    return out


def _write(cfgs):
    for name, cfg in cfgs.items():
        assert cfg['run_name'] == name and cfg['tag'] == TAG, (name, cfg['run_name'], cfg['tag'])
        (HERE / f'{name}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8', newline='\n')
    (HERE / f'submit_{TAG}.sbatch').write_text(p4.sbatch(list(cfgs)).replace(p4.TAG, TAG), encoding='utf-8',
                                               newline='\n')
    full = [n for n in cfgs if not n.startswith('smoke_')]
    for name in full:
        cfg = copy.deepcopy(cfgs[name])
        cfg.update(continue_from_checkpoint=True, checkpoint_name=None, load_weights_only=False)
        (HERE / f'{name}_resume.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8', newline='\n')
    (HERE / f'submit_{TAG}_resume.sbatch').write_text(
        p4.sbatch([f'{n}_resume' for n in full]).replace(p4.TAG, TAG), encoding='utf-8', newline='\n')
    return list(cfgs)


if __name__ == '__main__':
    print(' '.join(_write(configs())))
