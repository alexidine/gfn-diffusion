#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=p8x6attach
#SBATCH --output=/scratch/mk8347/logs/%x-%j.out

# The pool8x6 training store with a force column (data_processing/store_forces.py attach): the task files of
# forces.sbatch (all four space groups) in the store's shard order, rows checked to line up (count, E bit for bit);
# rows frame repair rewrote get no force. Writes OUT next to the store; the source is not touched.
#   sbatch configs/pool8x6_store_dec04/attach_forces.sbatch
module purge
set -e
IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PYLIBS=/scratch/mk8347/pylibs
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
GFN_ROOT=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
STORE_DIR=/scratch/mk8347/data/crystal_datasets/conditional/pool8x6_dec03/store_dec04
STORE=${STORE:-${STORE_DIR}/store/store_train_framefix.pt}
OUT=${OUT:-${STORE%.pt}_forces.pt}
N=$(ls ${STORE_DIR}/forces/*_force.pt 2>/dev/null | wc -l)
if [ "${N}" != "11596" ]; then echo "FATAL: ${STORE_DIR}/forces holds ${N} of 11596 task files (4 groups x 2899)" >&2; exit 1; fi
echo "attach: ${STORE} -> ${OUT}; gfn $(git -C ${GFN_ROOT} rev-parse --short=12 HEAD)"

singularity exec \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    --pwd ${GFN_ROOT} \
    ${IMAGE} \
    /bin/bash -c "
        set -e
        source /ext3/env.sh
        export PYTHONPATH=${PROJECT_ROOT}/MXtalTools:${PROJECT_ROOT}/gfn-diffusion:${PYLIBS}:\$PYTHONPATH
        export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
        python -u -m data_processing.store_forces attach ${STORE_DIR}/forces ${STORE} ${OUT} --part train
    "
