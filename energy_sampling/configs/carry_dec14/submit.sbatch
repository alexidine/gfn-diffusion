#!/bin/bash
#SBATCH --time=03:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=carry_dec14
#SBATCH --output=/scratch/mk8347/logs/%x-%A_%a.out
#SBATCH --array=0-22

# carry_dec14 (carry.py docstring), CPU only. 180 tasks (task T = target T // 3, arm R, Dn, Dr by T % 3); array job j
# runs tasks 8j .. 8j+7 side by side, one core each: `carry.py run T` writes the task's molecule and seed files under
# DATA and runs MXtalTools run_search with pool8x6_dec03's settings. A task whose <run>_minima.pt exists is skipped,
# so resubmitting the same array finishes only what is left. When every task is done, the readout (one job):
#   sbatch --array=0 --export=ALL,STEP=readout submit.sbatch
module purge

TASKS_PER_JOB=8
N_TASKS=180
STEP=${STEP:-run}
IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PYLIBS=/scratch/mk8347/pylibs
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
MXT_ROOT=${PROJECT_ROOT}/MXtalTools
WORKDIR=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
HERE=${WORKDIR}/configs/carry_dec14
DATA=/scratch/mk8347/data/crystal_datasets/conditional/carry_dec14
JOB=${SLURM_ARRAY_TASK_ID:?array task id}
mkdir -p ${DATA}/joblogs
for F in ${HERE}/seeds.pt ${HERE}/carry.py ${MXT_ROOT}/configs/crystal_searches/pool8x6_dec03/tuned_v2.json; do
    [ -s "${F}" ] || { echo "FATAL: ${F} missing (git pull gfn-diffusion and MXtalTools)"; exit 1; }
done
# the standard-frame rule the pool8 molecules and the store's rows were built with (as pool8x6_dec03)
FRAME_BLOB=ff4e836e446452b74dadf3c83ce01a7b8a000513
[ "$(git -C "${MXT_ROOT}" hash-object mxtaltools/common/geometry_utils.py)" = "${FRAME_BLOB}" ] \
    || { echo "FATAL: mxtaltools/common/geometry_utils.py is not the store's frame rule (blob ${FRAME_BLOB})"; exit 1; }
echo "JOB ${SLURM_ARRAY_JOB_ID}_${JOB} step ${STEP} gfn=$(git -C ${WORKDIR} rev-parse --short=12 HEAD) mxt=$(git -C ${MXT_ROOT} rev-parse --short=12 HEAD) start=$(date -Is)"

srun singularity exec \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    --bind ${PYLIBS}:${PYLIBS} \
    --pwd ${WORKDIR} \
    ${IMAGE} \
    /bin/bash -c "
        source /ext3/env.sh
        export PYTHONPATH=${MXT_ROOT}:${WORKDIR}:${PYLIBS}:\$PYTHONPATH
        export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
        python -c 'import torch, spglib, yaml, rdkit, mxtaltools.crystal_search.stream_search, store_file' \
            || { echo 'FATAL: import check failed in the container'; exit 1; }
        if [ ${STEP} = readout ]; then
            export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
            python -u ${HERE}/carry.py readout --site cluster > ${DATA}/joblogs/readout.log 2>&1
            echo \"readout: status \$? \$(date -Is)\"; exit 0
        fi
        PIDS=(); TS=()
        for J in \$(seq 0 $(( TASKS_PER_JOB - 1 ))); do
            T=\$(( ${JOB} * ${TASKS_PER_JOB} + J ))
            [ \$T -lt ${N_TASKS} ] || break
            python -u ${HERE}/carry.py run \$T --site cluster > ${DATA}/joblogs/task_\$T.log 2>&1 & PIDS+=(\$!); TS+=(\$T)
        done
        FAIL=0
        for k in \${!PIDS[@]}; do
            wait \${PIDS[\$k]}; RC=\$?
            echo \"task \${TS[\$k]}: status \$RC \$(date -Is)\"
            [ \$RC -eq 0 ] || FAIL=1
        done
        exit \$FAIL
    "
