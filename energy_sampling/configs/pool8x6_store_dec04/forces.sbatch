#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=p8x6force
#SBATCH --output=/scratch/mk8347/logs/%x-%A_%a.out
#SBATCH --array=0-45%100

# Per-row forces for the pool8x6 store from the searches' own gradients (data_processing/store_forces.py task: each
# store row's dE/ds from its slim state's d(E/kT)/dp through the chart map's Jacobian; no energy call). One file per
# search task in store_dec04/forces/, then attach.sbatch writes the store with a force column. Space group from the
# environment; the same RADIUS / WINDOW_KT / SPLIT as the store's shard.sbatch (0.5 A, 5 kT, v1 split):
#   sbatch --export=ALL,SG=14 forces.sbatch
# Cost per row (local, one thread): the chart map's 2d + 1 calls, P2_1/c ~2.4 ms, Pbca ~0.3 ms, P-1 ~67 ms (the
# triclinic reduction; 0.076 ms per call on a GPU). P-1 on a GPU, four lanes sharing it:
#   sbatch --gres=gpu:1 --export=ALL,SG=2,DEVICE=cuda,LANES=4,CHUNK=20000 forces.sbatch
# One array job runs 64 tasks on LANES lanes; a task whose file exists is skipped, so resubmitting finishes what is
# left. Each task logs to store_dec04/logs_forces/<run>.log.
module purge
SG=${SG:?set SG, e.g. sbatch --export=ALL,SG=14 forces.sbatch}
RADIUS=${RADIUS:-0.5}
WINDOW_KT=${WINDOW_KT:-5}
DEVICE=${DEVICE:-cpu}
LANES=${LANES:-8}
CHUNK=${CHUNK:-5000}
TASKS_PER_JOB=64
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
SLIM=${DATA}/pool8x6_dec03/search/sg${SG}
OUT=${DATA}/pool8x6_dec03/store_dec04/forces
LOGS=${DATA}/pool8x6_dec03/store_dec04/logs_forces
JOB=${SLURM_ARRAY_TASK_ID:?array task id}
COMMIT=$(git -C "${GFN_ROOT}" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
NV=""; [ "${DEVICE}" = cpu ] || NV="--nv"
VISIBLE=-1; [ "${DEVICE}" = cpu ] || VISIBLE=0
mkdir -p "${OUT}" "${LOGS}"
echo "JOB ${SLURM_ARRAY_JOB_ID}_${JOB} sg ${SG} device ${DEVICE} lanes ${LANES} tasks $(( JOB * TASKS_PER_JOB ))..$(( JOB * TASKS_PER_JOB + TASKS_PER_JOB - 1 )) gfn=${COMMIT} start=$(date -Is)"

# singularity directly, not srun: on some nodes (partition 'all') srun refuses to start (restampP 23723658, 2026-11-19)
singularity exec ${NV} \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    --pwd ${GFN_ROOT} \
    ${IMAGE} \
    /bin/bash -c "
        source /ext3/env.sh
        export PYTHONPATH=${MXT_ROOT}:${PROJECT_ROOT}/gfn-diffusion:${PYLIBS}:\$PYTHONPATH
        export CUDA_VISIBLE_DEVICES=${VISIBLE} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
        python -c 'import torch, mxtaltools.crystal_search.minima, store_file' \
            || { echo 'FATAL: import check failed in the container'; exit 1; }
        run_task() {
            local T=\$1 RUN=pool8x6sg${SG}_c\$1
            [ -f ${NET}/\$RUN'_net.pt' ] || { echo \"task \$T: no ${NET}/\$RUN'_net.pt'\"; return 1; }
            [ -f ${SLIM}/\$RUN'_slim.pt' ] || { echo \"task \$T: no ${SLIM}/\$RUN'_slim.pt'\"; return 1; }
            python -u -m data_processing.store_forces task ${NET}/\$RUN'_net.pt' ${SLIM}/\$RUN'_slim.pt' \
                --split ${SPLIT} --radius ${RADIUS} --window_kT ${WINDOW_KT} --out_dir ${OUT} --device ${DEVICE} \
                --chunk ${CHUNK} >> ${LOGS}/\$RUN.log 2>&1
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
