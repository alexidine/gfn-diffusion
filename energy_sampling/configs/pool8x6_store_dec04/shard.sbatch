#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=p8x6store
#SBATCH --output=/scratch/mk8347/logs/%x-%A_%a.out
#SBATCH --array=0-45%100

# pool8x6_dec03 net files -> store-file shards (data_processing/net_to_store.py shard: 0.5 A ball net over each
# condition within 5 kT (owner 2026-12-04), FD chart points, v1 split routing). Space group from the environment:
#   sbatch --export=ALL,SG=2 shard.sbatch
# One array job runs 64 tasks on 8 lanes; a task whose two shard files exist is skipped, so resubmitting finishes what is
# left. Each task logs to store_dec04/logs/<run>.log. Then merge.sbatch.
module purge
SG=${SG:?set SG, e.g. sbatch --export=ALL,SG=2 shard.sbatch}
RADIUS=${RADIUS:-0.5}
WINDOW_KT=${WINDOW_KT:-5}
TASKS_PER_JOB=64
LANES=8
N_TASKS=2899
IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PYLIBS=/scratch/mk8347/pylibs
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
MXT_ROOT=${PROJECT_ROOT}/MXtalTools
GFN_ROOT=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
DATA=/scratch/mk8347/data/crystal_datasets/conditional
SPLIT=${SPLIT:-${DATA}/pool8_nov09/mols/pool8_mols.tsv}
NET=${DATA}/pool8x6_dec03/net02/sg${SG}
OUT=${DATA}/pool8x6_dec03/store_dec04/shards
LOGS=${DATA}/pool8x6_dec03/store_dec04/logs
JOB=${SLURM_ARRAY_TASK_ID:?array task id}
COMMIT=$(git -C "${GFN_ROOT}" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
mkdir -p "${OUT}" "${LOGS}"
echo "JOB ${SLURM_ARRAY_JOB_ID}_${JOB} sg ${SG} tasks $(( JOB * TASKS_PER_JOB ))..$(( JOB * TASKS_PER_JOB + TASKS_PER_JOB - 1 )) gfn=${COMMIT} start=$(date -Is)"

srun singularity exec \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    --pwd ${GFN_ROOT} \
    ${IMAGE} \
    /bin/bash -c "
        source /ext3/env.sh
        export PYTHONPATH=${MXT_ROOT}:${PROJECT_ROOT}/gfn-diffusion:${PYLIBS}:\$PYTHONPATH
        export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
        python -c 'import torch, mxtaltools.crystal_search.minima, store_file' \
            || { echo 'FATAL: import check failed in the container'; exit 1; }
        run_task() {
            local T=\$1 RUN=pool8x6sg${SG}_c\$1
            [ -f ${NET}/\$RUN'_net.pt' ] || { echo \"task \$T: no ${NET}/\$RUN'_net.pt'\"; return 1; }
            python -u -m data_processing.net_to_store shard ${NET}/\$RUN'_net.pt' --out_dir ${OUT} --split ${SPLIT} \
                --radius ${RADIUS} --window_kT ${WINDOW_KT} >> ${LOGS}/\$RUN.log 2>&1
            local RC=\$?
            echo \"task \$T \$RUN: status \$RC \$(date -Is)\"
            return \$RC
        }
        lane() {
            local L=\$1 FAIL=0 T
            for (( T = ${JOB} * ${TASKS_PER_JOB} + L; T < (${JOB} + 1) * ${TASKS_PER_JOB} && T < ${N_TASKS}; T += ${LANES} )); do
                run_task \$T || FAIL=1
            done
            return \$FAIL
        }
        PIDS=()
        for L in \$(seq 0 \$(( ${LANES} - 1 ))); do lane \$L & PIDS+=(\$!); done
        FAIL=0
        for P in \"\${PIDS[@]}\"; do wait \$P || FAIL=1; done
        exit \$FAIL"
RC=$?
echo "JOB ${SLURM_ARRAY_JOB_ID}_${JOB} status=${RC} end=$(date -Is)"
exit ${RC}
