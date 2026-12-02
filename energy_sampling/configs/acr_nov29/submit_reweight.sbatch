#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=acr_nov29_reweight
#SBATCH --array=0-4
#SBATCH --output=/scratch/mk8347/projects/gfn_cond/gfn-diffusion/energy_sampling/configs/acr_nov29/joblogs/%x_%A_%a.out

# acr_nov29 Boltzmann-generator reweighting: one model per array index scores, under its own TRAINING reward
# (eval/model_compare/score_rewards.py), its sampler's 20,000 draws (tag own) and 10,000 pooled draws of all five
# samplers (tag mix). Inputs (exported locally, Globus): ${DATA}/in/<model>.pt. Outputs: ${DATA}/out/<tag>_<model>_<k>.npz,
# resumable (finished chunks are skipped on a resubmit).
module purge

IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
WORKDIR=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
ARMS=${WORKDIR}/configs/acr_nov29
DATA=/scratch/mk8347/data/crystal_datasets/acridine/analysis/acr_nov29_reweight
mkdir -p ${ARMS}/joblogs ${DATA}/out

ARM_LIST=(macecspl maceoff24m umas1p1 umas1p2 esens)
MODEL="${ARM_LIST[${SLURM_ARRAY_TASK_ID:?array task id}]}"
case ${MODEL} in   # the model's extra PYTHONPATH (as in submit_acr_nov29.sbatch)
    *macecspl*) PYEXTRA=/scratch/mk8347/pylibs_dftd ;;
    *umas1p2*) PYEXTRA=/scratch/mk8347/pylibs_fc216 ;;
    *umas1p1*) PYEXTRA=/scratch/mk8347/pylibs_fc216 ;;
    *) PYEXTRA= ;;
esac
if [ ! -s ${DATA}/in/${MODEL}.pt ]; then echo "FATAL: input ${DATA}/in/${MODEL}.pt is missing" >&2; exit 1; fi
if [ ! -s ${WORKDIR}/eval/model_compare/score_rewards.py ]; then echo "FATAL: score_rewards.py missing -- git pull gfn-diffusion" >&2; exit 1; fi
MLIP=$(awk '/^mlip_path:/{print $2}' ${ARMS}/${MODEL}.yaml)
if [ ! -s "${MLIP}" ]; then echo "FATAL: ${MODEL} mlip_path '${MLIP}' is missing" >&2; exit 1; fi
echo "gfn-diffusion $(git -C ${PROJECT_ROOT}/gfn-diffusion rev-parse HEAD 2>&1)  MXtalTools $(git -C ${PROJECT_ROOT}/MXtalTools rev-parse HEAD 2>&1)  model ${MODEL}  host $(hostname)"
nvidia-smi -L

srun singularity exec --nv \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    --bind /tmp:/tmp \
    --pwd ${WORKDIR} \
    ${IMAGE} \
    /bin/bash -c "
        source /ext3/env.sh
        export PYTHONPATH=${PYEXTRA:+${PYEXTRA}:}${PROJECT_ROOT}/MXtalTools:${PROJECT_ROOT}/gfn-diffusion:${WORKDIR}:\$PYTHONPATH
        export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
        python eval/model_compare/score_rewards.py --model ${MODEL} --input ${DATA}/in/${MODEL}.pt \
            --config ${ARMS}/${MODEL}.yaml --out_dir ${DATA}/out --device cuda --batch 32
    "
