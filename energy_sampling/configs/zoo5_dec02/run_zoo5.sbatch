#!/bin/bash
#SBATCH --time=08:00:00
#SBATCH --array=0-3
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=20
#SBATCH --tasks-per-node=1
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=zoo5
#SBATCH --output=/scratch/mk8347/projects/gfn_cond/gfn-diffusion/energy_sampling/configs/zoo5_dec02/%x_%A_%a.out

# zoo5_dec02 (owner, 2026-12-02): the toy run zoo's level 5 (analysis/toy_ladder/zoo.py, ZOO_LEVEL=5) overnight, as an
# array of 4 A100 jobs under NVIDIA MPS. Baseline = the stabilised recipe (weight averaging 0.999, 1000-step warm-up,
# Adam beta2 0.99, LR decayed to 0 over the rest of the run), with the old baseline as a reference config; then
# configs sampled around the recipe (1-4 of 15 knobs: capacity, schedule, spline, input features), 2 seeds each, on
# seven problems (U-Str, U-Rot, U-Many64, U-Dim12, U-Narrow, U-RotMany, U-Dim16). Each array task runs its own sampler
# (ZOO_ARRAY = task id: own index file, config ids a<k>z..., own random stream); task 0 also runs the baseline and the
# reference. No launch after ZOO_HOURS; a run stops itself at 90 min. GPU utilisation is logged every 60 s (_dmon.log)
# to choose the stacking for later levels. Outputs: ${TOY_ROOT}/zoo5/. Resubmitting resumes.
#   sbatch energy_sampling/configs/zoo5_dec02/run_zoo5.sbatch                 (WORKERS defaults to 16)
module purge 2>/dev/null

IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
PYLIBS=/scratch/mk8347/pylibs
WORKDIR=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
BATTERY=${WORKDIR}/configs/zoo5_dec02
TOY_ROOT=/scratch/mk8347/data/toy_ladder
LOGS=${BATTERY}/joblogs
WORKERS=${WORKERS:-16}
ZOO_HOURS=${ZOO_HOURS:-6.4}
A=${SLURM_ARRAY_TASK_ID:-0}

for F in analysis/toy_ladder/zoo.py analysis/toy_ladder/zoo_data.py analysis/toy_ladder/run.py analysis/toy_ladder/target.py; do
    if [ ! -f ${WORKDIR}/${F} ]; then echo "FATAL: ${WORKDIR}/${F} is missing -- git pull gfn-diffusion" >&2; exit 1; fi
done
if ! grep -q "if LEVEL == 5:" ${WORKDIR}/analysis/toy_ladder/zoo.py; then
    echo "FATAL: zoo.py has no level 5 -- git pull gfn-diffusion" >&2; exit 1
fi
if ! grep -q "TOY_ROOT" ${WORKDIR}/analysis/toy_ladder/run.py; then
    echo "FATAL: run.py still writes to D:/ -- git pull gfn-diffusion" >&2; exit 1
fi
mkdir -p ${LOGS} ${TOY_ROOT}
J=${LOGS}/zoo5_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_${A}

export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_${SLURM_JOB_ID}
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_${SLURM_JOB_ID}
mkdir -p ${CUDA_MPS_PIPE_DIRECTORY} ${CUDA_MPS_LOG_DIRECTORY}
if command -v nvidia-cuda-mps-control >/dev/null 2>&1 && nvidia-cuda-mps-control -d; then MPS=on; else
    MPS=off; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{printf "%.1f", $1 / 1024}')
{ nvidia-smi -L; echo "array task ${A}  MPS: ${MPS}  workers ${WORKERS}  card ${GPU_GB} GB  stop launching after ${ZOO_HOURS} h"
  echo "gfn-diffusion $(git -C ${PROJECT_ROOT}/gfn-diffusion rev-parse HEAD 2>&1)"
} > ${J}.info 2>&1
epilogue() { if [ "${MPS}" = "on" ]; then echo quit | nvidia-cuda-mps-control 2>/dev/null; fi; }
trap epilogue EXIT TERM

INNER=${J}_inner.sh
{
    echo 'source /ext3/env.sh'
    echo "export PYTHONPATH=${WORKDIR}:${PROJECT_ROOT}/gfn-diffusion:${PYLIBS}:\$PYTHONPATH"
    echo "export TOY_ROOT=${TOY_ROOT} ZOO_LEVEL=5 ZOO_ARRAY=${A} ZOO_HOURS=${ZOO_HOURS} ZOO_GPU_GB=${GPU_GB} ZOO_OMP=1 PYTHONUNBUFFERED=1"
    echo "cd ${WORKDIR}/analysis/toy_ladder"
    # every import the runs need, before any work: a missing package costs seconds and names itself
    echo "python -c 'import torch, numpy, zoo, zoo_data, run; assert torch.cuda.is_available()' || { echo 'FATAL: an import fails in this container' >&2; exit 1; }"
    # the dashboard's data, every 10 min while the sampler runs (CPU only), and once at the end
    echo "nvidia-smi dmon -s um -d 60 > ${J}_dmon.log 2>&1 & DMON_PID=\$!"
    # the dashboard's data (merging every task's index), from task 0 only, every 10 min and once at the end
    echo "DATA_PID=; if [ ${A} -eq 0 ]; then ( while true; do sleep 600; CUDA_VISIBLE_DEVICES=-1 python zoo_data.py --out ${TOY_ROOT}/zoo5/data.json > ${J}_data.log 2>&1; done ) & DATA_PID=\$!; fi"
    echo "python -u zoo.py run --jobs ${WORKERS}; RC=\$?"
    echo "kill \${DATA_PID} \${DMON_PID} 2>/dev/null"
    echo "if [ ${A} -eq 0 ]; then CUDA_VISIBLE_DEVICES=-1 python zoo_data.py --out ${TOY_ROOT}/zoo5/data.json; fi"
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
