"""pool4_lrlong_dec01: pool4_nov29's pv_r25 (pooled VarGrad, stored share 0.25, T 2.5, TB from mle4) at the TB LR
pool4_lr_nov30 found, run long. There every arm whose LR stayed at or below ~5e-6 gained without the step-2k dip, the
arm that reached the old 2.5e-5 dipped and recovered once lowered, and an arm raised past ~1e-5 late began to dip:
the dip is the LR's level. These arms ask how far a low TB LR gets over STEPS steps, and whether a slow decay helps
as the policy sharpens (the LR it tolerates may fall as its minima narrow). pool4_nov29 pv_r25 (0.2 x base) is the
control over the same steps.
  lr004_long    2,000-step ramp to 0.04 x base (5e-6), held                                    (pool4_lr_nov30 lr004)
  lr004_decay   the same ramp, held to step 10,000, then geometric to 0.008 x base (1e-6) by STEPS
smoke_*: pool4_lr_nov30's smoke (SMOKE_STEPS TB steps, every schedule segment shortened)."""
import copy
import importlib.util
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('lr30', HERE.parent / 'pool4_lr_nov30' / 'make.py')
lr30 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lr30)
n29, p4 = lr30.n29, lr30.p4

TAG = 'pool4_lrlong_dec01'
STEPS = 40000


def arm(name, steps, then=()):
    cfg = lr30.arm(name, steps, 0.04, then=then)
    cfg['tag'] = TAG
    return cfg


ARMS = {
    'lr004_long': lambda s: arm('lr004_long', s),
    'lr004_decay': lambda s: arm('lr004_decay', s, then=(
        {'to': 0.04, 'steps': 8000, 'kind': 'hold'},
        {'to': 0.008, 'steps': max(s - 10000, 1), 'kind': 'geometric'})),
}


def configs():
    out = {}
    for name, build in ARMS.items():               # smokes first: they take the first array indices
        sm = lr30.smoke(build(n29.SMOKE_STEPS))
        sm['tag'] = TAG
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
