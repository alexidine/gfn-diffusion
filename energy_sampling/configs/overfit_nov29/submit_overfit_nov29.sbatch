#!/bin/bash
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=224G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=overfit_nov29
#SBATCH --array=0-12
#SBATCH --output=/scratch/mk8347/projects/gfn_cond/gfn-diffusion/energy_sampling/configs/overfit_nov29/joblogs/%x_%A_%a.out

# overfit_nov29 (make.py): one overfit arm per array index: smoke plain plain_s2 ff4 ff6 ff8 ff6_s2 bins64 bins64_ff6 blocks2 tf16 ff6_lr1 ff6_long. Each arm runs analysis/overfit_fit/run_fit.py on a copy
# of its yaml in its own directory joblogs/<arm>_<array job id>/, which collects run.log, metrics.jsonl, fit.jsonl,
# diag.json and rows.pt.
module purge
IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
WORKDIR=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
ARMS=${WORKDIR}/configs/overfit_nov29
LOGS=${ARMS}/joblogs
mkdir -p ${LOGS}
ARM_LIST=(smoke plain plain_s2 ff4 ff6 ff8 ff6_s2 bins64 bins64_ff6 blocks2 tf16 ff6_lr1 ff6_long)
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
        export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 NCOND=50 FIT_EVERY=1000
        python -u analysis/overfit_fit/run_fit.py ${OUT}/${ARM}.yaml
    " 2>&1 | tee ${OUT}/run.log
grep -E '^(FIT|DIAG|RUN FINISHED)' ${OUT}/run.log | tail -n 8
