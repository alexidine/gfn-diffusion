"""pool4_lr_nov30: the TB learning rate for pool4_nov29's pv_r25 (pooled VarGrad, stored share 0.25, T 2.5, TB from mle4).
In pool4_nov29 every arm gained while the LR ramp was below about 5e-6 (steps 300-1,500) and partly lost it once the
LR reached its target (2.5e-5 = 0.2 x base; 1e-4 in pv_r25_lr4 lost the most); pv_r25_long, from a TB checkpoint on
the same loss, reversed at the same step. Every arm is pv_r25 (pool4_nov29's pooled()) with only the TB LR schedule
changed, STEPS TB steps; pool4_nov29 pv_r25 (0.2 x base, the same 2,000-step ramp) is the control over the same steps.
  lr001     ramped over RAMP_STEPS to 0.01 x base (1.25e-6), then held
  lr002     to 0.02 x base (2.5e-6)
  lr004     to 0.04 x base (5e-6)
  lr008     to 0.08 x base (1e-5)
  slowramp  ramped geometrically from 0.002 to 0.2 x base over all STEPS steps: an LR range test (the LR passes
            0.02 x base near step STEPS/2 and 0.08 near step 0.8 x STEPS), read as where the gains stop
smoke_*: `smoke: true`, SMOKE_STEPS TB steps with the ramp cut to SMOKE_RAMP steps, an eval every SMOKE_EVAL steps and
an archive at SMOKE_ARCHIVE (pool4_nov29's smoke settings)."""
import copy
import importlib.util
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('n29', HERE.parent / 'pool4_nov29' / 'make.py')
n29 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(n29)
p4 = n29.p4

TAG = 'pool4_lr_nov30'
STEPS = 8000
RAMP_STEPS = p4.RAMP_STEPS


def arm(name, steps, to, ramp_steps=RAMP_STEPS):
    cfg = n29.pooled(name, steps)
    cfg['tag'] = TAG
    n29._tb(cfg)['lr_schedule'] = p4.ramp(to, steps=ramp_steps)
    return cfg


ARMS = {
    'lr001': lambda s: arm('lr001', s, 0.01),
    'lr002': lambda s: arm('lr002', s, 0.02),
    'lr004': lambda s: arm('lr004', s, 0.04),
    'lr008': lambda s: arm('lr008', s, 0.08),
    'slowramp': lambda s: arm('slowramp', s, 0.2, ramp_steps=s),
}


def smoke(cfg):
    """The arm with its ramp cut to SMOKE_RAMP steps, so the ramp's end, the evals, an archive and tb_exit run."""
    tb = n29._tb(cfg)
    sched = tb['lr_schedule']
    assert len(sched) == 2 and sched[0]['kind'] == 'hold', sched
    tb['lr_schedule'] = [dict(sched[0]), dict(sched[1], steps=n29.SMOKE_RAMP)]
    cfg.update(run_name=f"smoke_{cfg['run_name']}", smoke=True, eval_period=n29.SMOKE_EVAL,
               archive_period=n29.SMOKE_ARCHIVE)
    return cfg


def configs():
    out = {}
    for name, build in ARMS.items():               # smokes first: they take the first array indices
        sm = smoke(build(n29.SMOKE_STEPS))
        out[sm['run_name']] = sm
    for name, build in ARMS.items():
        out[name] = build(STEPS)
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
