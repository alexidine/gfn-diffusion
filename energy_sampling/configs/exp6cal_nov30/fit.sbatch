#!/bin/bash
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=exp6cal_fit
#SBATCH --output=/scratch/mk8347/projects/gfn_cond/gfn-diffusion/energy_sampling/configs/exp6cal_nov30/joblogs/%x_%j.out

# exp6cal_nov30, between the two array stages: merge the molecules' frame files (frames.pt for the fit set,
# frames_panel.pt for the held-out set), fit exp-6 to MACE-CSP (fit.py with settings.json's fit block; writes the
# tuned parameter file settings.json names), and the baseline errors on the held-out frames (evaluate.py baseline).
# The fit refuses an existing output file: delete DATA/tuned.json to refit.
module purge 2>/dev/null

IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
PYLIBS=/scratch/mk8347/pylibs
WORKDIR=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
BATTERY=${WORKDIR}/configs/exp6cal_nov30
DATA=/scratch/mk8347/data/crystal_datasets/exp6_calibration_nov30
LOGS=${BATTERY}/joblogs
mkdir -p ${LOGS}
J=${LOGS}/exp6cal_fit_${SLURM_JOB_ID}

INNER=${J}_inner.sh
{
    echo 'source /ext3/env.sh'
    echo "export PYTHONPATH=${PROJECT_ROOT}/MXtalTools:${WORKDIR}:${PYLIBS}:\$PYTHONPATH"
    echo 'export EXP6CAL_SITE=cluster GPU_FRACTION=0.9 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1'
    echo 'set -e'
    echo "python -u -m eval.exp6_calibration.task ${DATA} merge"
    echo "ARGS=\$(python -c \"import json; f = json.load(open('${DATA}/settings.json'))['fit']; print(' '.join(f'--{k} {v}' for k, v in f.items()))\")"
    echo "TUNED=\$(python -c \"import json; print(json.load(open('${DATA}/settings.json'))['tuned'])\")"
    echo "[ -f ${DATA}/\${TUNED} ] || python -u -m eval.exp6_calibration.fit ${DATA}/frames.pt ${DATA}/\${TUNED} \${ARGS}"
    echo "python -u -m eval.exp6_calibration.evaluate ${DATA} baseline"
} > ${INNER}

set -o pipefail
srun singularity exec --nv \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    --bind /scratch/mk8347/models:/scratch/mk8347/models \
    --bind ${PYLIBS}:${PYLIBS} \
    --pwd ${WORKDIR} \
    ${IMAGE} \
    /bin/bash ${INNER} 2>&1 | tee ${J}.log
