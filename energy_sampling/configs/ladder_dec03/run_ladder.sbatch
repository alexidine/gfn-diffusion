#!/bin/bash
#SBATCH --time=10:00:00
#SBATCH --array=0-1
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=20
#SBATCH --tasks-per-node=1
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=ladder
#SBATCH --output=/scratch/mk8347/projects/gfn_cond/gfn-diffusion/energy_sampling/configs/ladder_dec03/%x_%A_%a.out

# ladder_dec03 (owner, 2026-12-03): the crystal-like hierarchical toy ladder (analysis/toy_ladder/target.py hier_layout;
# zoo.py levels 7 and 8), two A100 jobs under NVIDIA MPS, one zoo level each:
#   task 0 = level 7 (option A): rungs H1-H5 at 40k steps (recipe, LR decayed to 0 over the run), 1 / 2 / 3 flow
#            blocks, 2 seeds: 30 runs. Does the high-energy mass keep falling to thermal or level off?
#   task 1 = level 8 (option B): one-knob changes the effects map favoured (48 / 64 bins, peak LR 2e-4 / 5e-4,
#            batch 1024, EMA 0.9995, width 384) and the recipe, on H2-H5, 10k steps, 2 seeds: 64 runs.
# Designed configs only (no sampling). A run stops itself at 480 min (level 7) / 120 min (level 8); no launch after
# ZOO_HOURS. Outputs: ${TOY_ROOT}/zoo7/, ${TOY_ROOT}/zoo8/. Resubmitting resumes (finished runs are skipped).
#   sbatch energy_sampling/configs/ladder_dec03/run_ladder.sbatch          (WORKERS defaults to 16)
module purge 2>/dev/null

IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
PYLIBS=/scratch/mk8347/pylibs
WORKDIR=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
BATTERY=${WORKDIR}/configs/ladder_dec03
TOY_ROOT=/scratch/mk8347/data/toy_ladder
LOGS=${BATTERY}/joblogs
WORKERS=${WORKERS:-16}
ZOO_HOURS=${ZOO_HOURS:-8.5}
A=${SLURM_ARRAY_TASK_ID:-0}
LEVEL=$((7 + A))

for F in analysis/toy_ladder/zoo.py analysis/toy_ladder/zoo_data.py analysis/toy_ladder/run.py analysis/toy_ladder/target.py; do
    if [ ! -f ${WORKDIR}/${F} ]; then echo "FATAL: ${WORKDIR}/${F} is missing -- git pull gfn-diffusion" >&2; exit 1; fi
done
if ! grep -q "if LEVEL == 8:" ${WORKDIR}/analysis/toy_ladder/zoo.py; then
    echo "FATAL: zoo.py has no levels 7-8 -- git pull gfn-diffusion" >&2; exit 1
fi
if ! grep -q "TOY_ROOT" ${WORKDIR}/analysis/toy_ladder/run.py; then
    echo "FATAL: run.py still writes to D:/ -- git pull gfn-diffusion" >&2; exit 1
fi
mkdir -p ${LOGS} ${TOY_ROOT}
J=${LOGS}/ladder_L${LEVEL}_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_${A}

export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_${SLURM_JOB_ID}
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_${SLURM_JOB_ID}
mkdir -p ${CUDA_MPS_PIPE_DIRECTORY} ${CUDA_MPS_LOG_DIRECTORY}
if command -v nvidia-cuda-mps-control >/dev/null 2>&1 && nvidia-cuda-mps-control -d; then MPS=on; else
    MPS=off; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{printf "%.1f", $1 / 1024}')
{ nvidia-smi -L; echo "array task ${A} (zoo level ${LEVEL})  MPS: ${MPS}  workers ${WORKERS}  card ${GPU_GB} GB  stop launching after ${ZOO_HOURS} h"
  echo "gfn-diffusion $(git -C ${PROJECT_ROOT}/gfn-diffusion rev-parse HEAD 2>&1)"
} > ${J}.info 2>&1
epilogue() { if [ "${MPS}" = "on" ]; then echo quit | nvidia-cuda-mps-control 2>/dev/null; fi; }
trap epilogue EXIT TERM

INNER=${J}_inner.sh
{
    echo 'source /ext3/env.sh'
    echo "export PYTHONPATH=${WORKDIR}:${PROJECT_ROOT}/gfn-diffusion:${PYLIBS}:\$PYTHONPATH"
    echo "export TOY_ROOT=${TOY_ROOT} ZOO_LEVEL=${LEVEL} ZOO_HOURS=${ZOO_HOURS} ZOO_GPU_GB=${GPU_GB} ZOO_OMP=1 PYTHONUNBUFFERED=1"
    echo "cd ${WORKDIR}/analysis/toy_ladder"
    # every import the runs need, before any work: a missing package costs seconds and names itself
    echo "python -c 'import torch, numpy, zoo, zoo_data, run; assert torch.cuda.is_available()' || { echo 'FATAL: an import fails in this container' >&2; exit 1; }"
    # the dashboard's data, every 10 min while the sampler runs (CPU only), and once at the end
    echo "nvidia-smi dmon -s um -d 60 > ${J}_dmon.log 2>&1 & DMON_PID=\$!"
    # the dashboard's data for this task's level, every 10 min and once at the end
    echo "( while true; do sleep 600; CUDA_VISIBLE_DEVICES=-1 python zoo_data.py --out ${TOY_ROOT}/zoo${LEVEL}/data.json > ${J}_data.log 2>&1; done ) & DATA_PID=\$!"
    echo "python -u zoo.py run --jobs ${WORKERS}; RC=\$?"
    echo "kill \${DATA_PID} \${DMON_PID} 2>/dev/null"
    echo "CUDA_VISIBLE_DEVICES=-1 python zoo_data.py --out ${TOY_ROOT}/zoo${LEVEL}/data.json"
    echo 'exit ${RC}'
} > ${INNER}

set -o pipefail
srun singularity exec --nv \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    --bind ${PYLIBS}:${PYLIBS} \
    --bind /tmp:/tmp \
    --pwd ${WORKDIR} \
    ${IMAGE} \
    /bin/bash ${INNER} 2>&1 | tee ${J}.log
