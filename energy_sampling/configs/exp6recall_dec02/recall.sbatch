#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=32
#SBATCH --tasks-per-node=1
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=exp6recall
#SBATCH --array=0-19
#SBATCH --output=/scratch/mk8347/projects/gfn_cond/gfn-diffusion/energy_sampling/configs/exp6recall_dec02/joblogs/%x_%A_%a.out

# exp6recall_dec02: search recall of tuned_v2 exp-6 against the Day FIT+DMA landscapes (eval/exp6_calibration/
# recall_day.py), CPU only. Array task a = Day molecule a of STEMS. Its space groups are split over WORKERS processes
# (THREADS threads each; 8 workers in 64 GB were OOM-killed at 2,000 starts, 2026-12-02): Day structures relaxed under exp-6 (reference), then N random starts per group (search);
# then the molecule's readout (DATA/<stem>_recall.json). The data folder was prepared locally (seeds, molecule files,
# panel.json). Resumable: a resubmission redoes only runs without minima files.
#   sbatch recall.sbatch            (from this directory)
module purge 2>/dev/null

IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
PYLIBS=/scratch/mk8347/pylibs
WORKDIR=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
BATTERY=${WORKDIR}/configs/exp6recall_dec02
DATA=/scratch/mk8347/data/crystal_datasets/exp6_recall_day_dec02
PARAMS=/scratch/mk8347/data/crystal_datasets/exp6_calibration_nov30/tuned_v2.json
N=${N:-2000}
WORKERS=${WORKERS:-4}
THREADS=${THREADS:-8}
STEMS=(debfoi keqsoq vanlax ocydeo tifxov magxav txctdd waptow spirdo ruhtev backey hermib eqixei ticjeu fafkom gilxad pigwek caxpun cpflur izalom)
STEM=${STEMS[${SLURM_ARRAY_TASK_ID:-0}]}
LOGS=${BATTERY}/joblogs
mkdir -p ${LOGS}

for F in "${DATA}/panel.json" "${PARAMS}" "${WORKDIR}/eval/exp6_calibration/recall_day.py"; do
    if [ ! -s "${F}" ]; then echo "FATAL: ${F} is missing or empty (git pull gfn-diffusion / upload the data folder)" >&2; exit 1; fi
done
if ! grep -q "'compute'" ${WORKDIR}/eval/exp6_calibration/recall_day.py; then
    echo "FATAL: recall_day.py predates the compute step -- git pull gfn-diffusion" >&2; exit 1
fi
J=${LOGS}/exp6recall_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_${STEM}
INNER=${J}_inner.sh
{
    echo 'source /ext3/env.sh'
    echo "export PYTHONPATH=${PROJECT_ROOT}/MXtalTools:${WORKDIR}:${PYLIBS}:\$PYTHONPATH"
    echo "export CUDA_VISIBLE_DEVICES=-1 EXP6CAL_SITE=cluster OMP_NUM_THREADS=${THREADS} MKL_NUM_THREADS=${THREADS} PYTHONUNBUFFERED=1"
    echo "python -c 'import mxtaltools.analysis.exp6_ff, eval.exp6_calibration.recall_day, eval.exp6_calibration.evaluate, eval.exp6_recall.basins' || { echo 'FATAL: an import fails in this container' >&2; exit 1; }"
    echo "grep -q '\"stem\": \"${STEM}\"' ${DATA}/panel.json || { echo '${STEM}: no prepared space groups (skipped at prepare); nothing to do'; exit 0; }"
    echo 'FAIL=0; PIDS=()'
    echo "for w in \$(seq 0 $((WORKERS - 1))); do"
    echo "  python -u -m eval.exp6_calibration.recall_day ${DATA} ${PARAMS} compute --stems ${STEM} --n ${N} --threads ${THREADS} --worker \$w --workers ${WORKERS} > ${J}_w\${w}.log 2>&1 & PIDS+=(\$!)"
    echo 'done'
    echo 'for p in "${PIDS[@]}"; do wait $p || FAIL=1; done'
    echo "python -u -m eval.exp6_calibration.recall_day ${DATA} ${PARAMS} readout --stems ${STEM} --threads ${THREADS} > ${J}_readout.log 2>&1 || FAIL=1"
    echo 'exit ${FAIL}'
} > ${INNER}

set -o pipefail
srun singularity exec \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    --bind ${PYLIBS}:${PYLIBS} \
    --pwd ${WORKDIR} \
    ${IMAGE} \
    /bin/bash ${INNER} 2>&1 | tee ${J}.log
