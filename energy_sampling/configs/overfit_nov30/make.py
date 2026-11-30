"""overfit_nov30: where the overfit floor comes from and what moves it. overfit_nov29's test (a fresh policy flow fitted to
the stored children of 50 conditions by condition-grouped backward VarGrad alone; analysis/overfit_fit/run_fit.py) ended
at a training loss of about 0.20-0.22 nats^2 in every arm (Fourier conditioner features, 64 bins, 16 conditioner layers,
seeds), worse at 4x LR. One change each from `plain` (overfit_nov29's plain, 20k steps, batch 100, groups of 8, LR
ramped to 0.25 x base then geometric to 0.025 x base):
  plain       control
  t5          temperature 5.0, window_kT 5.0: the same rows (window 25 energy units), log R contrast about halved
  t125        temperature 1.25, window_kT 20.0: the same rows, contrast about doubled
  lrend001    the decay ends at 0.0025 x base instead of 0.025
  wsd         LR held at 0.25 x base to step 15k, then geometric to 0.025 by 19k
  b400        batch 400 (groups of 8 still: about 4x the condition groups per step)
  ff6_rand    fourier_k 6 with the added input weights initialised N(0, 1/2) (fourier_init normal), not zero
  free_deriv  free knot derivatives (tied_derivatives false): no cap on the density's fall inside a bin
  bins256     n_bins 256
  knee05      the bwd loss a Huber with knee 0.5 nats (loss_coeffs.bwd.beta 0.5) instead of quadratic
  win5        window_kT 5.0 at temperature 2.5: rows more than 5 kT above their condition's floor dropped
              (the 50 conditions are re-picked among those with >= 40 rows left)
smoke: plain, SMOKE_STEPS steps. --local DIR writes every arm on the local pool4_test prior at LOCAL_STEPS steps (the
local preflight: each arm must build and step before the battery is pushed)."""
import argparse
import importlib.util
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('uni', HERE.parent / 'unified_nov23' / 'make.py')
uni = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(uni)
ref = uni.ref

TAG = 'overfit_nov30'
STEPS, SMOKE_STEPS, LOCAL_STEPS = 20000, 300, 30
BATCH, BLOCK_M = 100, 8
LR_TO = 0.25
NCOND, FIT_EVERY = 50, 1000
TIME = '03:00:00'
CLUSTER_FILES = {'prior': f'{ref.sg4.DATA}/{ref.sg4.PRIOR}', 'conditions': f'{ref.sg4.DATA}/{ref.sg4.CONDITIONS}',
                 'test': f'{ref.sg4.DATA}/{ref.sg4.TEST}'}


def schedule(steps, lr_to=LR_TO, end=None, hold_to=None):
    """Ramp from lr_to / 100 to lr_to over 1,000 steps, then geometric to `end` (default lr_to / 10) by step
    steps - 1000 and held there; with hold_to, held at lr_to to step hold_to first."""
    end = lr_to / 10 if end is None else end
    s = [{'to': lr_to / 100, 'steps': 0, 'kind': 'hold'}, {'to': lr_to, 'steps': 1000, 'kind': 'geometric'}]
    if hold_to:
        s.append({'to': lr_to, 'steps': hold_to - 1000, 'kind': 'hold'})
    s.append({'to': end, 'steps': max(steps - 1000 - (hold_to or 1000), 1), 'kind': 'geometric'})
    return s


def base(name, steps=STEPS, files=CLUSTER_FILES, batch=BATCH, sched=None, beta=1.0e9, T=None, window_kT=None,
         local=None, **nf):
    c = uni.unified(files, batch=batch, mle_steps=1, tb_steps=steps,
                    **({'ram_gb': uni.LOCAL_RAM_GB} if local else {}))
    proto = c['protocols'][c['protocol']]
    fit = next(s for s in proto['stages'] if s['name'] == 'tb')
    fit.update(name='fit', fracs={'fwd': 0.0, 'bwd': 1.0, 'replay': 0.0}, min_fracs={'fwd': 0.0},
               fwd_z_sidecar=False, fwd_rollout_every=0, max_steps=steps, on_enter=['set_lr_flow:1.0e-4'],
               lr_schedule=sched or schedule(steps), on_exit=['snapshot:fit_exit', 'stop'])
    fit['loss_coeffs'] = {
        'fwd': {'tb': 0.0, 'vg_lb': 0.0, 'vg_by_condition': 0.0, 'emp_z': 0.0, 'freeze_policy': 1.0},
        'bwd': {'tb': 0.0, 'mle': 0.0, 'vg_lb': 1.0, 'vg_by_condition': 1.0, 'condition_block_m': BLOCK_M,
                'freeze_z': 1.0, 'repeats': 1.0, 'beta': float(beta)},
        'replay': {'tb': 0.0, 'vg_by_condition': 0.0},
    }
    proto['stages'] = [fit]
    c['checkpoint_name'] = None
    c.update(load_weights_only=False, continue_from_checkpoint=False, tag=TAG, run_name=name, batch_size=batch,
             fused_grad_accum_min_samples=batch, epochs=steps + 50, eval_num_samples=512, test_eval_num_samples=512,
             eval_period=2000, archive_period=10 ** 6, smoke=name == 'smoke')
    if T is not None:
        assert c['energy_config']['temperature'] == 2.5, c['energy_config']['temperature']
        c['energy_config']['temperature'] = float(T)
    if window_kT is not None:
        assert c['noised_prior']['window_kT'] == 10.0, c['noised_prior']['window_kT']
        c['noised_prior']['window_kT'] = float(window_kT)
    c['model']['nf'].update(nf)
    if local:
        uni.localize(c, local, 512, 1000)
        c.update(tag=f'{TAG}_local', cuda_memory_fraction=0.4)
    return c


ARMS = {
    'smoke': lambda s, **k: base('smoke', min(s, SMOKE_STEPS), **k),
    'plain': lambda s, **k: base('plain', s, **k),
    't5': lambda s, **k: base('t5', s, T=5.0, window_kT=5.0, **k),
    't125': lambda s, **k: base('t125', s, T=1.25, window_kT=20.0, **k),
    'lrend001': lambda s, **k: base('lrend001', s, sched=schedule(s, end=LR_TO / 100), **k),
    'wsd': lambda s, **k: base('wsd', s, sched=schedule(s, hold_to=max(s - 5000, 1001)), **k),
    'b400': lambda s, **k: base('b400', s, batch=400, **k),
    'ff6_rand': lambda s, **k: base('ff6_rand', s, fourier_k=6, fourier_init='normal', **k),
    'free_deriv': lambda s, **k: base('free_deriv', s, tied_derivatives=False, **k),
    'bins256': lambda s, **k: base('bins256', s, n_bins=256, **k),
    'knee05': lambda s, **k: base('knee05', s, beta=0.5, **k),
    'win5': lambda s, **k: base('win5', s, window_kT=5.0, **k),
}

SBATCH = (HERE.parent / 'overfit_nov29' / 'make.py')


def sbatch(names):
    spec = importlib.util.spec_from_file_location('o29', SBATCH)
    o29 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(o29)
    text = o29.SBATCH
    for a, b in (('@TIME@', TIME), ('@RAM_GB@', str(uni.RAM_GB)), ('@TAG@', TAG), ('@NARMS@', str(len(names) - 1)),
                 ('@ARMS@', ' '.join(names)), ('@NCOND@', str(NCOND)), ('@FIT_EVERY@', str(FIT_EVERY))):
        text = text.replace(a, b)
    assert '@' not in text.replace('mjakilgour@gmail.com', ''), 'unfilled placeholder'
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--local', default=None, help='write every arm for the local pool4_test prior into this directory')
    a = p.parse_args()
    names = []
    if a.local:
        out = Path(a.local)
        for name, build in ARMS.items():
            d = out / name
            (d / 'ck').mkdir(parents=True, exist_ok=True)
            c = build(LOCAL_STEPS, files=uni.LOCAL_FILES, local=str(d / 'ck'))
            (d / f'{name}.yaml').write_text(yaml.safe_dump(c, sort_keys=False), encoding='utf-8', newline='\n')
            names.append(name)
    else:
        for name, build in ARMS.items():
            c = build(STEPS)
            assert c['run_name'] == name and c['tag'] == TAG
            (HERE / f'{name}.yaml').write_text(yaml.safe_dump(c, sort_keys=False), encoding='utf-8', newline='\n')
            names.append(name)
        (HERE / f'submit_{TAG}.sbatch').write_text(sbatch(names), encoding='utf-8', newline='\n')
    print(' '.join(names))


if __name__ == '__main__':
    main()
