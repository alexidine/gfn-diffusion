"""pool4_lr_nov30: which LR schedule TB needs, for pool4_nov29's pv_r25 (pooled VarGrad, stored share 0.25, T 2.5, TB
from mle4). In pool4_nov29 every arm gained while the ramp's LR was below about 5e-6 (steps 300-1,500) and partly lost
it once the LR reached its target (2.5e-5 = 0.2 x base; 1e-4 lost the most). pv_r25_long (from a TB checkpoint) and
pv_r25_nogrow (no growth kicks) reversed at the same step. Competing readings, each arm built to separate them:
  A  the target LR is too high (a level effect: progress needs a lower LR throughout)
  B  something that changes with time since the start reverses it, whatever the LR
  C  only the early phase needs a low LR; once settled, a high LR is fine (and faster)
  D  a high LR adds a noise floor that a lower LR removes again (the overfit test's loss-vs-LR reading)
Every arm is pv_r25 (pool4_nov29's pooled()) with only the TB LR schedule changed, STEPS TB steps; pool4_nov29 pv_r25
(2,000-step ramp to 0.2 x base, held) is the control over the same steps. Every change of level ramps geometrically.
  lr002      2,000-step ramp to 0.02 x base (2.5e-6), held             A: keeps gaining past step 2k
  lr004      2,000-step ramp to 0.04 x base (5e-6), held               A, and where between 0.02 and 0.2 it breaks
  slowramp   0.002 -> 0.2 x base over all STEPS steps (0.02 near step 4k, 0.08 near 6.4k): an LR range test.
             Reverses near step 2k (LR ~1e-6) -> B; reverses when the LR crosses a level (~1e-5) -> A
  lateraise  ramp to 0.02 by step 2k, held to 4k, then up to 0.2 by 6k, held: reverses when the LR rises -> A;
             keeps gaining at 0.2 -> C
  stepdown   the control's ramp to 0.2 by 2k, held to 3k, then down to 0.02 by 4k, held: recovers within ~1k steps
             of the drop -> D (a reversible noise floor); stays down -> the high-LR phase did lasting damage
smoke_*: `smoke: true`, SMOKE_STEPS TB steps with every schedule segment shortened (SMOKE_RAMP for the first ramp,
SMOKE_DECAY for each later segment), an eval every SMOKE_EVAL steps and an archive at SMOKE_ARCHIVE."""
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


def arm(name, steps, to, ramp_steps=RAMP_STEPS, then=()):
    """pv_r25 with the TB LR ramped geometrically from to / 100 to `to` x base over ramp_steps, then the segments
    `then` (each {'to', 'steps', 'kind'})."""
    cfg = n29.pooled(name, steps)
    cfg['tag'] = TAG
    n29._tb(cfg)['lr_schedule'] = p4.ramp(to, steps=ramp_steps) + [dict(seg) for seg in then]
    return cfg


ARMS = {
    'lr002': lambda s: arm('lr002', s, 0.02),
    'lr004': lambda s: arm('lr004', s, 0.04),
    'slowramp': lambda s: arm('slowramp', s, 0.2, ramp_steps=s),
    'lateraise': lambda s: arm('lateraise', s, 0.02, then=({'to': 0.02, 'steps': 2000, 'kind': 'hold'},
                                                          {'to': 0.2, 'steps': 2000, 'kind': 'geometric'})),
    'stepdown': lambda s: arm('stepdown', s, 0.2, then=({'to': 0.2, 'steps': 1000, 'kind': 'hold'},
                                                       {'to': 0.02, 'steps': 1000, 'kind': 'geometric'})),
}


def smoke(cfg):
    """The arm with its first ramp cut to SMOKE_RAMP steps and each later segment to SMOKE_DECAY, so every segment's
    end, the evals, an archive and tb_exit run inside it."""
    tb = n29._tb(cfg)
    sched = tb['lr_schedule']
    assert sched[0]['kind'] == 'hold' and sched[0]['steps'] == 0, sched
    tb['lr_schedule'] = ([dict(sched[0]), dict(sched[1], steps=n29.SMOKE_RAMP)]
                         + [dict(seg, steps=n29.SMOKE_DECAY) for seg in sched[2:]])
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
