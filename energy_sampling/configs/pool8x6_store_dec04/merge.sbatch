#!/bin/bash
#SBATCH --time=06:00:00
#SBATCH --mem=200G
#SBATCH --cpus-per-task=4
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=p8x6storemerge
#SBATCH --output=/scratch/mk8347/logs/%x-%j.out

# Merge every store-file shard of shard.sbatch (all space groups) into store_dec04/store/: store_train.pt (prior_path),
# store_heldout.pt, conditions.pt (molecules_path), test.pt (test_molecules_path), manifest.json. Run once every group
# has 2899 x 2 shard files: for g in 2 14 19 61; do ls shards/pool8x6sg${g}_c*_train.pt | wc -l; done
module purge
IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PYLIBS=/scratch/mk8347/pylibs
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
MXT_ROOT=${PROJECT_ROOT}/MXtalTools
GFN_ROOT=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
BASE=/scratch/mk8347/data/crystal_datasets/conditional/pool8x6_dec03/store_dec04
for g in 2 14 19 61; do
    n=$(ls ${BASE}/shards/pool8x6sg${g}_c*_train.pt 2>/dev/null | wc -l)
    [ "$n" -eq 2899 ] || { echo "FATAL: sg ${g} has ${n} of 2899 train shards"; exit 1; }
done
srun singularity exec \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    --pwd ${GFN_ROOT} \
    ${IMAGE} \
    /bin/bash -c "
        source /ext3/env.sh
        export PYTHONPATH=${MXT_ROOT}:${PROJECT_ROOT}/gfn-diffusion:${PYLIBS}:\$PYTHONPATH
        export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
        python -u -m data_processing.net_to_store merge ${BASE}/shards --out_dir ${BASE}/store"
RC=$?
echo "merge status=${RC} end=$(date -Is)"
exit ${RC}
