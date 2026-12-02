#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --tasks-per-node=1
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=zoo3
#SBATCH --output=/scratch/mk8347/projects/gfn_cond/gfn-diffusion/energy_sampling/configs/zoo3_dec02/joblogs/%x_%j.out

# zoo3_dec02 (owner, 2026-12-02): the toy run zoo's level 3 (analysis/toy_ladder/zoo.py, ZOO_LEVEL=3) on one A100 for
# 4 hours, as a first test of stacking many small runs on one card under NVIDIA MPS. MLE on fresh exact target draws;
# the crystal NF baseline (2 seeds) on seven toy problems, then random configs changing 2-5 of 20 knobs, each run on
# every problem, WORKERS runs at a time. The sampler launches nothing after ZOO_HOURS and every run stops itself at 30
# min, so the job ends inside its time limit. Outputs: ${TOY_ROOT}/zoo3/ (one folder per run, index.jsonl, data.json
# re-exported every 10 min for the dashboard). Resubmitting resumes: finished runs are not run again.
#   sbatch configs/zoo3_dec02/run_zoo3.sbatch                 (WORKERS defaults to 12)
#   sbatch --export=ALL,WORKERS=16 configs/zoo3_dec02/run_zoo3.sbatch
module purge 2>/dev/null

IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
PYLIBS=/scratch/mk8347/pylibs
WORKDIR=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
BATTERY=${WORKDIR}/configs/zoo3_dec02
TOY_ROOT=/scratch/mk8347/data/toy_ladder
LOGS=${BATTERY}/joblogs
WORKERS=${WORKERS:-12}
ZOO_HOURS=${ZOO_HOURS:-3.4}

for F in analysis/toy_ladder/zoo.py analysis/toy_ladder/zoo_data.py analysis/toy_ladder/run.py analysis/toy_ladder/target.py; do
    if [ ! -f ${WORKDIR}/${F} ]; then echo "FATAL: ${WORKDIR}/${F} is missing -- git pull gfn-diffusion" >&2; exit 1; fi
done
if ! grep -q "if LEVEL == 3:" ${WORKDIR}/analysis/toy_ladder/zoo.py; then
    echo "FATAL: zoo.py has no level 3 -- git pull gfn-diffusion" >&2; exit 1
fi
if ! grep -q "TOY_ROOT" ${WORKDIR}/analysis/toy_ladder/run.py; then
    echo "FATAL: run.py still writes to D:/ -- git pull gfn-diffusion" >&2; exit 1
fi
mkdir -p ${LOGS} ${TOY_ROOT}
J=${LOGS}/zoo3_${SLURM_JOB_ID}

export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_${SLURM_JOB_ID}
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_${SLURM_JOB_ID}
mkdir -p ${CUDA_MPS_PIPE_DIRECTORY} ${CUDA_MPS_LOG_DIRECTORY}
if command -v nvidia-cuda-mps-control >/dev/null 2>&1 && nvidia-cuda-mps-control -d; then MPS=on; else
    MPS=off; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{printf "%.1f", $1 / 1024}')
{ nvidia-smi -L; echo "MPS: ${MPS}  workers ${WORKERS}  card ${GPU_GB} GB  stop launching after ${ZOO_HOURS} h"
  echo "gfn-diffusion $(git -C ${PROJECT_ROOT}/gfn-diffusion rev-parse HEAD 2>&1)"
} > ${J}.info 2>&1
epilogue() { if [ "${MPS}" = "on" ]; then echo quit | nvidia-cuda-mps-control 2>/dev/null; fi; }
trap epilogue EXIT TERM

INNER=${J}_inner.sh
{
    echo 'source /ext3/env.sh'
    echo "export PYTHONPATH=${WORKDIR}:${PROJECT_ROOT}/gfn-diffusion:${PYLIBS}:\$PYTHONPATH"
    echo "export TOY_ROOT=${TOY_ROOT} ZOO_LEVEL=3 ZOO_HOURS=${ZOO_HOURS} ZOO_GPU_GB=${GPU_GB} ZOO_OMP=1 PYTHONUNBUFFERED=1"
    echo "cd ${WORKDIR}/analysis/toy_ladder"
    # every import the runs need, before any work: a missing package costs seconds and names itself
    echo "python -c 'import torch, numpy, zoo, zoo_data, run; assert torch.cuda.is_available()' || { echo 'FATAL: an import fails in this container' >&2; exit 1; }"
    # the dashboard's data, every 10 min while the sampler runs (CPU only), and once at the end
    echo "( while true; do sleep 600; CUDA_VISIBLE_DEVICES=-1 python zoo_data.py --out ${TOY_ROOT}/zoo3/data.json > ${J}_data.log 2>&1; done ) & DATA_PID=\$!"
    echo "python -u zoo.py run --jobs ${WORKERS}; RC=\$?"
    echo "kill \${DATA_PID} 2>/dev/null"
    echo "CUDA_VISIBLE_DEVICES=-1 python zoo_data.py --out ${TOY_ROOT}/zoo3/data.json"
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
