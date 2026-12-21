#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=day_relax
#SBATCH --output=/scratch/mk8347/logs/%x-%A_%a.out

# Relaxes and scores the published samplers' draws on CPU (owner 2026-12-20: off the local machine). One molecule per
# task, its four samplers at once (2 threads each), with the local run's protocol: protocol_refine at depths 0-500,
# exp6_tuned, f_tol 1.93; SALA placements fitted with Day's conformer first. Then one protocol_score of every relaxed
# sampler (Clari-M, relaxed locally, included) against the same reference minima.
#   in:   $WORK/inputs.tar (pack.py) and the raw draws the *_cluster kits left under $DRAWS
#   out:  $WORK/results/<mol>.tar.gz (relaxed draws + score_new.npz + logs), $WORK/results/<mol>.check.txt (PASS/FAIL)
#   work: $WORK/job_<jobid>/<mol>, a fresh folder per job (nothing is deleted)
# No array index = the smoke: the first molecule, after a check that 24 draws relaxed here end at the energies the
# local run got. A task whose check.txt says PASS exits at once, so a resubmit redoes only what failed.
# submit: see README.md
module purge
IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PYLIBS=/scratch/mk8347/pylibs
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
MXT_ROOT=${PROJECT_ROOT}/MXtalTools
GFN_ROOT=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
DRAWS=/scratch/mk8347/data/crystal_datasets/day_bench
WORK=${DRAWS}/relax_score_dec20
KIT=${GFN_ROOT}/eval/day_bench/relax_score_cluster

[ -s ${WORK}/inputs.tar ] || { echo "FATAL: ${WORK}/inputs.tar is missing"; exit 1; }
git -C ${MXT_ROOT} merge-base --is-ancestor ccd338056 HEAD || { echo "FATAL: MXtalTools lacks ccd338056: git pull it"; exit 1; }
MOL=$(tar -xOf ${WORK}/inputs.tar molecules.txt | sed -n "$((${SLURM_ARRAY_TASK_ID:-0} + 1))p")
[ -n "${MOL}" ] || { echo "FATAL: no molecule for index ${SLURM_ARRAY_TASK_ID:-0}"; exit 1; }
mkdir -p ${WORK}/results
grep -qs '^PASS' ${WORK}/results/${MOL}.check.txt && { echo "${MOL}: already PASS"; exit 0; }
echo "${MOL} on $(hostname), start $(date -Is), gfn $(git -C ${GFN_ROOT} rev-parse --short HEAD), mxt $(git -C ${MXT_ROOT} rev-parse --short HEAD)"

singularity exec --overlay ${OVERLAY}:ro --bind /scratch/mk8347:/scratch/mk8347 --pwd ${GFN_ROOT} ${IMAGE} /bin/bash -c "
    source /ext3/env.sh
    export PYTHONPATH=${MXT_ROOT}:${PROJECT_ROOT}/gfn-diffusion:${GFN_ROOT}:${PYLIBS}:\$PYTHONPATH
    export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
    export SMOKE=$([ -z "${SLURM_ARRAY_TASK_ID}" ] && echo 1)
    bash ${KIT}/molecule.sh ${MOL} ${WORK} ${DRAWS} ${WORK}/job_${SLURM_JOB_ID}"
RC=$?
echo "${MOL} status=${RC} end=$(date -Is)"
exit ${RC}
