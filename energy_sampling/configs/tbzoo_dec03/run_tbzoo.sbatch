#!/bin/bash
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=20
#SBATCH --tasks-per-node=1
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=tbzoo
#SBATCH --output=/scratch/mk8347/projects/gfn_cond/gfn-diffusion/energy_sampling/configs/tbzoo_dec03/%x_%j.out

# tbzoo_dec03 (owner, 2026-12-03): the TB trick zoo (analysis/toy_ladder/zoo.py level 9) continued on one A100 under
# NVIDIA MPS while the local GPU pauses: random 1-2-knob TB configs (LR, warm-up, decay, weight averaging, level,
# stored/fresh rows per step, stored-row law, start heat, MLE term, switch, knees, adaptive grad clip) on U-Base,
# U-Many, U-Str, U-Dim8, 1 seed each. ZOO_ARRAY=1: its own index (index_a1.jsonl) and config ids (a1z...), so its runs
# merge with the local level-9 runs on one dashboard; the baseline stays the local one. No launch after ZOO_HOURS;
# a run stops itself at 120 min. Outputs: ${TOY_ROOT}/zoo9/. Resubmitting resumes.
#   sbatch energy_sampling/configs/tbzoo_dec03/run_tbzoo.sbatch          (WORKERS defaults to 16)
module purge 2>/dev/null

IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
PYLIBS=/scratch/mk8347/pylibs
WORKDIR=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
BATTERY=${WORKDIR}/configs/tbzoo_dec03
TOY_ROOT=/scratch/mk8347/data/toy_ladder
LOGS=${BATTERY}/joblogs
WORKERS=${WORKERS:-16}
ZOO_HOURS=${ZOO_HOURS:-3.5}
A=1
LEVEL=9

for F in analysis/toy_ladder/zoo.py analysis/toy_ladder/zoo_data.py analysis/toy_ladder/run.py analysis/toy_ladder/target.py; do
    if [ ! -f ${WORKDIR}/${F} ]; then echo "FATAL: ${WORKDIR}/${F} is missing -- git pull gfn-diffusion" >&2; exit 1; fi
done
if ! grep -q "tb_clip_rel" ${WORKDIR}/analysis/toy_ladder/zoo.py; then
    echo "FATAL: zoo.py has no level-9 clip knob -- git pull gfn-diffusion" >&2; exit 1
fi
if ! grep -q "TOY_ROOT" ${WORKDIR}/analysis/toy_ladder/run.py; then
    echo "FATAL: run.py still writes to D:/ -- git pull gfn-diffusion" >&2; exit 1
fi
mkdir -p ${LOGS} ${TOY_ROOT}
J=${LOGS}/tbzoo_${SLURM_JOB_ID}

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
    echo "export TOY_ROOT=${TOY_ROOT} ZOO_LEVEL=${LEVEL} ZOO_ARRAY=${A} ZOO_HOURS=${ZOO_HOURS} ZOO_GPU_GB=${GPU_GB} ZOO_OMP=1 PYTHONUNBUFFERED=1"
    echo "cd ${WORKDIR}/analysis/toy_ladder"
    # every import the runs need, before any work: a missing package costs seconds and names itself
    echo "python -c 'import torch, numpy, zoo, zoo_data, run; assert torch.cuda.is_available()' || { echo 'FATAL: an import fails in this container' >&2; exit 1; }"
    # the dashboard's data, every 10 min while the sampler runs (CPU only), and once at the end
    echo "nvidia-smi dmon -s um -d 60 > ${J}_dmon.log 2>&1 & DMON_PID=\$!"
    # the dashboard's data for this task's level, every 10 min and once at the end
    echo "( while true; do sleep 600; CUDA_VISIBLE_DEVICES=-1 python zoo_data.py --out ${TOY_ROOT}/zoo${LEVEL}/data_a1.json > ${J}_data.log 2>&1; done ) & DATA_PID=\$!"
    echo "python -u zoo.py run --jobs ${WORKERS}; RC=\$?"
    echo "kill \${DATA_PID} \${DMON_PID} 2>/dev/null"
    echo "CUDA_VISIBLE_DEVICES=-1 python zoo_data.py --out ${TOY_ROOT}/zoo${LEVEL}/data_a1.json"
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
