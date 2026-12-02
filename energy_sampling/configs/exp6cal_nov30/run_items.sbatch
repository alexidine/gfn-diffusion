#!/bin/bash
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=exp6cal
#SBATCH --output=/scratch/mk8347/projects/gfn_cond/gfn-diffusion/energy_sampling/configs/exp6cal_nov30/joblogs/%x_%A_%a.out

# exp6cal_nov30: the exp-6 calibration (docs/design/exp6_calibration_plan.md) as array jobs. Each array task takes one
# A100 and runs WORKERS processes on it under NVIDIA MPS, each at GPU_FRACTION of the card; worker w of array task a
# runs items (a * WORKERS + w), stepping by (array size * WORKERS), of MANIFEST (one "ITEM NAME" per line,
# eval/exp6_calibration/task.py). Every item is resumable: a resubmission redoes only what has no output.
# Submit through submit_all.sh (it passes MANIFEST and N_ARRAY); by hand:
#   sbatch --array=0-3 --export=ALL,MANIFEST=manifest_data.txt,N_ARRAY=4 run_items.sbatch
module purge 2>/dev/null

IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
PYLIBS=/scratch/mk8347/pylibs
WORKDIR=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
BATTERY=${WORKDIR}/configs/exp6cal_nov30
DATA=/scratch/mk8347/data/crystal_datasets/exp6_calibration_nov30
MODEL=/scratch/mk8347/models/day_models/mace_csp_25.2_large.model
LOGS=${BATTERY}/joblogs
WORKERS=${WORKERS:-4}
GPU_FRACTION=${GPU_FRACTION:-0.22}
MANIFEST=${BATTERY}/${MANIFEST:?set MANIFEST}
N_ARRAY=${N_ARRAY:?set N_ARRAY (the array size)}
A=${SLURM_ARRAY_TASK_ID:-0}

for F in "${MANIFEST}" "${DATA}/settings.json" "${DATA}/panel.json" "${MODEL}"; do
    if [ ! -s "${F}" ]; then echo "FATAL: ${F} is missing or empty" >&2; exit 1; fi
done
for F in eval/exp6_calibration/task.py eval/exp6_calibration/collect.py eval/exp6_calibration/evaluate.py; do
    if [ ! -f ${WORKDIR}/${F} ]; then echo "FATAL: ${WORKDIR}/${F} is missing -- git pull gfn-diffusion" >&2; exit 1; fi
done
if ! grep -q "mace_csp='/scratch/mk8347/models/day_models/mace_csp_25.2_large.model'" ${WORKDIR}/eval/exp6_recall/make_configs.py; then
    echo "FATAL: make_configs.SITES has no cluster MACE-CSP path -- git pull gfn-diffusion" >&2; exit 1
fi
if ! grep -q "def _tie_lattice" ${PROJECT_ROOT}/MXtalTools/mxtaltools/crystal_search/minima.py; then
    echo "FATAL: MXtalTools predates _tie_lattice (MLIP minima in tetragonal/trigonal/hexagonal cells are dropped) -- git pull MXtalTools" >&2; exit 1
fi
if ! grep -q "exp6_kwargs" ${PROJECT_ROOT}/MXtalTools/mxtaltools/crystal_search/stream_search.py; then
    echo "FATAL: MXtalTools predates the stream's exp6_kwargs (3b8b7ef2) -- git pull MXtalTools" >&2; exit 1
fi
mkdir -p ${LOGS}
J=${LOGS}/exp6cal_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_${A}

export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_${SLURM_JOB_ID}
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_${SLURM_JOB_ID}
mkdir -p ${CUDA_MPS_PIPE_DIRECTORY} ${CUDA_MPS_LOG_DIRECTORY}
if command -v nvidia-cuda-mps-control >/dev/null 2>&1 && nvidia-cuda-mps-control -d; then MPS=on; else
    MPS=off; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
{ nvidia-smi -L; echo "MPS: ${MPS}  workers ${WORKERS} at ${GPU_FRACTION} of the card  manifest ${MANIFEST}"
  echo "gfn-diffusion $(git -C ${PROJECT_ROOT}/gfn-diffusion rev-parse HEAD 2>&1)  MXtalTools $(git -C ${PROJECT_ROOT}/MXtalTools rev-parse HEAD 2>&1)"
} > ${J}.info 2>&1
epilogue() { if [ "${MPS}" = "on" ]; then echo quit | nvidia-cuda-mps-control 2>/dev/null; fi; }
trap epilogue EXIT TERM

INNER=${J}_inner.sh
{
    echo 'source /ext3/env.sh'
    echo "export PYTHONPATH=${PROJECT_ROOT}/MXtalTools:${WORKDIR}:${PYLIBS}:\$PYTHONPATH"
    echo "export EXP6CAL_SITE=cluster GPU_FRACTION=${GPU_FRACTION} OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1"
    # every import the items need, before any work: a missing package costs seconds and names itself
    echo "python -c 'import mace, torch_dftd.nn.dftd3_module, torch_dftd.dftd3_xc_params, rdkit, spglib, scipy; import mxtaltools.mlip_interfaces.dispersion, mxtaltools.analysis.exp6_ff; import eval.exp6_calibration.task, eval.exp6_calibration.evaluate' || { echo 'FATAL: an import fails in this container' >&2; exit 1; }"
    echo 'FAIL=0; PIDS=()'
    echo "for w in \$(seq 0 $((WORKERS - 1))); do"
    echo "  python -u -m eval.exp6_calibration.task ${DATA} --manifest ${MANIFEST} --worker \$((${A} * ${WORKERS} + w)) --workers $((N_ARRAY * WORKERS)) > ${J}_w\${w}.log 2>&1 & PIDS+=(\$!)"
    echo 'done'
    echo 'for p in "${PIDS[@]}"; do wait $p || FAIL=1; done'
    echo 'exit ${FAIL}'
} > ${INNER}

set -o pipefail
srun singularity exec --nv \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    --bind /scratch/mk8347/models:/scratch/mk8347/models \
    --bind ${PYLIBS}:${PYLIBS} \
    --bind /tmp:/tmp \
    --pwd ${WORKDIR} \
    ${IMAGE} \
    /bin/bash ${INNER} 2>&1 | tee ${J}.log
