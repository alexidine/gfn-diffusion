"""overfit_nov29: can the policy flow memorise log R? A fresh policy flow (no MLE, no fresh draws, no replay) fitted by
condition-grouped backward VarGrad alone (blocks of BLOCK_M rows of one condition, the level frozen, no knee) to the
stored training children of NCOND conditions of the pool8 4-SG prior, BATCH rows per step, with the fit readout of
analysis/overfit_fit/run_fit.py. The local ladder (2026-11-29, pool4_test prior): plain flow 0.18 nats^2 after 20k
steps (flat q 2.29), Fourier conditioner features k = 6 0.22 at 7k where the plain flow was at 0.40, 64 bins 0.43 at 5k
(plain 0.48). Every arm: LR ramped (geometric) from LR_TO / 100 to LR_TO x base over 1,000 steps, then geometric to
LR_TO / 10 by the end; one change each from `plain`:
  smoke           ff6, SMOKE_STEPS steps (index 0: fails fast)
  plain           the policy flow as pool4_nov29 trains it
  plain_s2        plain, seed 2
  ff4 / ff6 / ff8 model.nf.fourier_k 4 / 6 / 8 (sin/cos of 2^j pi x, j = 1..k, read by the conditioner)
  ff6_s2          ff6, seed 2
  bins64          model.nf.n_bins 64
  bins64_ff6      n_bins 64 and fourier_k 6
  blocks2         model.nf.n_blocks 2
  tf16            model.nf.tf_layers 16 (conditioner depth: capacity)
  ff6_lr1         fourier_k 6, LR ramped to 1.0 x base (the plain flow's full-LR run reset twice locally)
  ff6_long        fourier_k 6, LONG_STEPS steps"""
import importlib.util
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('uni', HERE.parent / 'unified_nov23' / 'make.py')
uni = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(uni)
ref = uni.ref

TAG = 'overfit_nov29'
STEPS, LONG_STEPS, SMOKE_STEPS = 20000, 60000, 300
BATCH, BLOCK_M = 100, 8
LR_TO = 0.25
NCOND, FIT_EVERY = 50, 1000
TIME = '12:00:00'


def base(name, steps=STEPS, lr_to=LR_TO, seed=None, **nf):
    c = uni.unified({'prior': f'{ref.sg4.DATA}/{ref.sg4.PRIOR}', 'conditions': f'{ref.sg4.DATA}/{ref.sg4.CONDITIONS}',
                     'test': f'{ref.sg4.DATA}/{ref.sg4.TEST}'}, batch=BATCH, mle_steps=1, tb_steps=steps)
    proto = c['protocols'][c['protocol']]
    fit = next(s for s in proto['stages'] if s['name'] == 'tb')
    fit.update(name='fit', fracs={'fwd': 0.0, 'bwd': 1.0, 'replay': 0.0}, min_fracs={'fwd': 0.0},
               fwd_z_sidecar=False, fwd_rollout_every=0, max_steps=steps, on_enter=['set_lr_flow:1.0e-4'],
               lr_schedule=[{'to': lr_to / 100, 'steps': 0, 'kind': 'hold'},
                            {'to': lr_to, 'steps': 1000, 'kind': 'geometric'},
                            {'to': lr_to / 10, 'steps': max(steps - 2000, 1), 'kind': 'geometric'}],
               on_exit=['snapshot:fit_exit', 'stop'])
    fit['loss_coeffs'] = {
        'fwd': {'tb': 0.0, 'vg_lb': 0.0, 'vg_by_condition': 0.0, 'emp_z': 0.0, 'freeze_policy': 1.0},
        'bwd': {'tb': 0.0, 'mle': 0.0, 'vg_lb': 1.0, 'vg_by_condition': 1.0, 'condition_block_m': BLOCK_M,
                'freeze_z': 1.0, 'repeats': 1.0, 'beta': 1.0e9},
        'replay': {'tb': 0.0, 'vg_by_condition': 0.0},
    }
    proto['stages'] = [fit]
    c['checkpoint_name'] = None
    c.update(load_weights_only=False, continue_from_checkpoint=False, tag=TAG, run_name=name, batch_size=BATCH,
             fused_grad_accum_min_samples=BATCH, epochs=steps + 50, eval_num_samples=512, test_eval_num_samples=512,
             eval_period=2000, archive_period=10 ** 6, smoke=name == 'smoke')
    if seed is not None:
        c['seed'] = int(seed)
    c['model']['nf'].update(nf)
    return c


ARMS = {
    'smoke': lambda: base('smoke', SMOKE_STEPS, fourier_k=6),
    'plain': lambda: base('plain'),
    'plain_s2': lambda: base('plain_s2', seed=2),
    'ff4': lambda: base('ff4', fourier_k=4),
    'ff6': lambda: base('ff6', fourier_k=6),
    'ff8': lambda: base('ff8', fourier_k=8),
    'ff6_s2': lambda: base('ff6_s2', seed=2, fourier_k=6),
    'bins64': lambda: base('bins64', n_bins=64),
    'bins64_ff6': lambda: base('bins64_ff6', n_bins=64, fourier_k=6),
    'blocks2': lambda: base('blocks2', n_blocks=2),
    'tf16': lambda: base('tf16', tf_layers=16),
    'ff6_lr1': lambda: base('ff6_lr1', lr_to=1.0, fourier_k=6),
    'ff6_long': lambda: base('ff6_long', LONG_STEPS, fourier_k=6),
}

SBATCH = r'''#!/bin/bash
#SBATCH --time=@TIME@
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=@RAM_GB@G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=@TAG@
#SBATCH --array=0-@NARMS@
#SBATCH --output=/scratch/mk8347/projects/gfn_cond/gfn-diffusion/energy_sampling/configs/@TAG@/joblogs/%x_%A_%a.out

# @TAG@ (make.py): one overfit arm per array index: @ARMS@. Each arm runs analysis/overfit_fit/run_fit.py on a copy
# of its yaml in its own directory joblogs/<arm>_<array job id>/, which collects run.log, metrics.jsonl, fit.jsonl,
# diag.json and rows.pt.
module purge
IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
WORKDIR=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
ARMS=${WORKDIR}/configs/@TAG@
LOGS=${ARMS}/joblogs
mkdir -p ${LOGS}
ARM_LIST=(@ARMS@)
ARM="${ARM_LIST[${SLURM_ARRAY_TASK_ID:?array task id}]}"
OUT=${LOGS}/${ARM}_${SLURM_ARRAY_JOB_ID}
mkdir -p ${OUT}
if ! grep -q GROWN_FEATURE_KEYS ${WORKDIR}/models/nf_policy.py || [ ! -s ${WORKDIR}/analysis/overfit_fit/run_fit.py ]; then
    echo "FATAL: ${WORKDIR} lacks nf fourier_k or the overfit harness -- git pull gfn-diffusion" >&2; exit 1
fi
for KEY in prior_path molecules_path test_molecules_path; do
    f=$(awk -v k="${KEY}:" '$1 == k {print $2}' ${ARMS}/${ARM}.yaml)
    if [ -z "${f}" ] || [ ! -s "${f}" ]; then echo "FATAL: ${ARM} ${KEY} '${f}' is missing or empty" >&2; exit 1; fi
done
cp ${ARMS}/${ARM}.yaml ${OUT}/${ARM}.yaml
{ nvidia-smi -L; echo "host: $(hostname)"
  echo "gfn-diffusion $(git -C ${PROJECT_ROOT}/gfn-diffusion rev-parse HEAD 2>&1)  MXtalTools $(git -C ${PROJECT_ROOT}/MXtalTools rev-parse HEAD 2>&1)"
} > ${OUT}/info.txt 2>&1
set -o pipefail
srun singularity exec --nv \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    --bind /tmp:/tmp \
    --pwd ${WORKDIR} \
    ${IMAGE} \
    /bin/bash -c "
        source /ext3/env.sh
        export PYTHONPATH=${PROJECT_ROOT}/MXtalTools:${PROJECT_ROOT}/gfn-diffusion:${WORKDIR}:\$PYTHONPATH
        export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 NCOND=@NCOND@ FIT_EVERY=@FIT_EVERY@
        python -u analysis/overfit_fit/run_fit.py ${OUT}/${ARM}.yaml
    " 2>&1 | tee ${OUT}/run.log
grep -E '^(FIT|DIAG|RUN FINISHED)' ${OUT}/run.log | tail -n 8
'''


def main():
    names = []
    for name, build in ARMS.items():
        c = build()
        assert c['run_name'] == name and c['tag'] == TAG
        (HERE / f'{name}.yaml').write_text(yaml.safe_dump(c, sort_keys=False), encoding='utf-8', newline='\n')
        names.append(name)
    text = (SBATCH.replace('@TIME@', TIME).replace('@RAM_GB@', str(uni.RAM_GB)).replace('@TAG@', TAG)
            .replace('@NARMS@', str(len(names) - 1)).replace('@ARMS@', ' '.join(names))
            .replace('@NCOND@', str(NCOND)).replace('@FIT_EVERY@', str(FIT_EVERY)))
    (HERE / f'submit_{TAG}.sbatch').write_text(text, encoding='utf-8', newline='\n')
    print(' '.join(names))


if __name__ == '__main__':
    main()
