"""pool4_fourier_nov29: pool4_nov29's pv_r25 (pooled VarGrad, stored share 0.25, T 2.5, TB from mle4) with Fourier
features in the policy's conditioner (model.nf.fourier_k: sin and cos of 2^j pi x, j = 1..k, of every row; their
weights start at zero, so each arm starts at mle4's density). Short arms: TB_STEPS, compared with pool4_nov29 pv_r25
and pv_r25_lr2 (the same settings without the features) over the same steps.
  pv_r25_ff4       fourier_k 4
  pv_r25_ff6       fourier_k 6
  pv_r25_ff8       fourier_k 8
  pv_r25_ff6_lr2   fourier_k 6, the TB LR ramped to 0.4 x base (pool4_nov29 pv_r25_lr2's schedule)
smoke_*: pool4_nov29's smoke (SMOKE_STEPS TB steps, the ramp cut short, an eval, an archive and the exit snapshot)."""
import copy
import importlib.util
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('n29', HERE.parent / 'pool4_nov29' / 'make.py')
n29 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(n29)
p4 = n29.p4

TAG = 'pool4_fourier_nov29'
TB_STEPS = 15000


def ff(name, steps, k, lr_to=None):
    cfg = n29.lr(name, steps, lr_to) if lr_to is not None else n29.pooled(name, steps)
    cfg['model']['nf']['fourier_k'] = int(k)
    cfg['tag'] = TAG
    return cfg


ARMS = {
    'pv_r25_ff4': lambda s: ff('pv_r25_ff4', s, 4),
    'pv_r25_ff6': lambda s: ff('pv_r25_ff6', s, 6),
    'pv_r25_ff8': lambda s: ff('pv_r25_ff8', s, 8),
    'pv_r25_ff6_lr2': lambda s: ff('pv_r25_ff6_lr2', s, 6, lr_to=0.4),
}


def configs():
    out = {}
    for name, build in ARMS.items():               # smokes first: they take the first array indices
        sm = n29.smoke(build(n29.SMOKE_STEPS))
        out[sm['run_name']] = sm
    for name, build in ARMS.items():
        out[name] = build(TB_STEPS)
        out[name]['run_name'] = name
    return out


def _write(cfgs):
    for name, cfg in cfgs.items():
        assert cfg['run_name'] == name and cfg['tag'] == TAG, (name, cfg['run_name'], cfg['tag'])
        assert cfg['model']['nf']['fourier_k'] > 0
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
