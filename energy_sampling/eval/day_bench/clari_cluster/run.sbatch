#!/bin/bash
#SBATCH --time=10:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=day_clari
#SBATCH --output=/scratch/mk8347/logs/%x-%A_%a.out

# Clari-H on the 36 scoreable small-tier molecules, and Clari-M on the three whose local draws the 2026-12-20 crash cut
# short (wehyak, yapmei, zasguy), on CPU (owner 2026-12-21). One molecule per task: draw (Clari's own CLI and settings of
# the local run: 142/328/30 draws in P1 cells of 2/4/8 molecules, batch 25, seed 1000 Z, 50 steps, EMA), then relax and
# score with ../relax_score_cluster/molecule.sh.
#   needs: the CrystAF kit's environment (it holds Clari 0.1.10; its inference code equals the local 0.1.11), and by Globus
#          $GEN/ckpt/clari-huge.ckpt, $WORK/benzen_clari-m_z8_local.tar; last night's inputs.tar
#   out:   $DRAWS/clari/small_dec17/<mol>/p1gen/raw_clari-{h,m}/z{2,4,8}, $WORK/results/<mol>.{tar.gz,check.txt}
# No array index = the smoke (minutes): both models open; Clari-M redraws benzen's 30 cells of 8 and compares them with
# the local ones; Clari-H makes 25 draws, which gives the time per draw.
# A resubmit redoes only molecules without PASS and keeps finished draws. submit: see README.md
module purge
IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PYLIBS=/scratch/mk8347/pylibs
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
MXT_ROOT=${PROJECT_ROOT}/MXtalTools
GFN_ROOT=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
VENV=${PROJECT_ROOT}/crystaf/venv/bin
GEN=/scratch/mk8347/data/day_bench_gen/crystaf
DRAWS=/scratch/mk8347/data/crystal_datasets/day_bench
WORK=${DRAWS}/clari_dec21
SMALL=${GFN_ROOT}/eval/day_bench/panel/small_inputs
INPUTS=${DRAWS}/relax_score_dec20/inputs.tar
HUGE_SHA=906df82279e3735ae8bab9e6aee6757ee0b3239e897b65a72f053629272990ef
declare -A CKPT=([clari-h]=${GEN}/ckpt/clari-huge.ckpt [clari-m]=${GEN}/ckpt/clari-med.ckpt)
MISSING_M=" wehyak yapmei zasguy "

die() { echo "FATAL: $*"; exit 1; }
for f in ${VENV}/clari ${CKPT[clari-h]} ${CKPT[clari-m]} ${INPUTS} ${SMALL}/molecules.txt; do [ -s $f ] || die "$f is missing"; done
for v in $(env | grep -oE '^(CRYSTAF|MEANFLOW)_[A-Z_]*'); do unset $v; done   # these would swap CrystAF in for Clari
unset PYTHONPATH PYTHONHOME
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p ${WORK}/results
echo "$(hostname), start $(date -Is), gfn $(git -C ${GFN_ROOT} rev-parse --short HEAD)"

draw() {  # $1 model, $2 request json, $3 output folder, $4 seed, $5 draws expected
    local n t0=$(date +%s)
    n=$(ls $3/cifs 2>/dev/null | wc -l)
    [ "$n" -eq "$5" ] && { echo "$3: $n draws, kept"; return 0; }
    [ -e $3 ] && mv $3 $3.partial_$(date +%s)
    ${VENV}/clari --config $2 --model ${CKPT[$1]} --output-dir $3 --batch-size 25 --device cpu --torch-threads 8 --seed $4 --no-pbar
    n=$(ls $3/cifs 2>/dev/null | wc -l)
    echo "$1 $(basename $3): $n of $5 draws in $(( $(date +%s) - t0 )) s"
    [ "$n" -eq "$5" ] && ${VENV}/python - $3/config.json <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
want = dict(device='cpu', batch_size=25, n_steps=50, use_ema=True, use_bf16=False, filter_clashing=False)
bad = {k: c.get(k) for k, v in want.items() if c.get(k) != v}
print('settings as the local run' if not bad else f'settings differ from the local run: {bad}')
sys.exit(bool(bad))
PY
}

if [ -z "${SLURM_ARRAY_TASK_ID}" ]; then
    echo "${HUGE_SHA}  ${CKPT[clari-h]}" | sha256sum -c - || die "clari-huge.ckpt differs from the local file"
    S=${WORK}/smoke_${SLURM_JOB_ID}; mkdir -p ${S}/local
    tar -xf ${WORK}/benzen_clari-m_z8_local.tar -C ${S}/local || die "no local draws to compare with"
    draw clari-m ${SMALL}/benzen/clari_8.json ${S}/clari-m_z8 8000 30 || die "Clari-M drew nothing usable"
    ${VENV}/python - ${S} <<'PY'
import glob, os, sys
import gemmi
import numpy as np
def cell(p):
    b = gemmi.cif.read(p).sole_block()
    return [float(b.find_value(f'_cell_{k}')) for k in ('length_a', 'length_b', 'length_c', 'angle_alpha', 'angle_beta', 'angle_gamma')]
new, old = ({os.path.basename(p): cell(p) for p in glob.glob(f'{sys.argv[1]}/{d}/cifs/*.cif')} for d in ('clari-m_z8', 'local'))
both = sorted(set(new) & set(old))
x = np.array([np.abs(np.array(new[f]) / np.array(old[f]) - 1).max() for f in both])
print(f'Clari-M against the local draws: {len(both)} cells; largest relative difference of a cell parameter: median {np.median(x):.1e}, '
      f'max {x.max():.1e} -> ' + ('SAME DRAWS' if np.median(x) < 1e-2 else 'DIFFERENT DRAWS (another random stream or build; still valid draws)'))
PY
    sed 's/"samples": *[0-9]*/"samples": 25/' ${SMALL}/benzen/clari_4.json > ${S}/h.json
    draw clari-h ${S}/h.json ${S}/clari-h_z4 4000 25 || die "Clari-H drew nothing usable"
    echo "PASS smoke"; exit 0
fi

MOL=$(tar -xOf ${INPUTS} molecules.txt | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
[ -n "${MOL}" ] || die "no molecule for index ${SLURM_ARRAY_TASK_ID}"
grep -qs '^PASS' ${WORK}/results/${MOL}.check.txt && { echo "${MOL}: already PASS"; exit 0; }
MODELS=clari-h
case "${MISSING_M}" in *" ${MOL} "*) MODELS="clari-h clari-m" ;; esac
R=${DRAWS}/clari/small_dec17/${MOL}/p1gen; mkdir -p $R
for model in ${MODELS}; do for zn in 2:142 4:328 8:30; do
    z=${zn%:*}; draw ${model} ${SMALL}/${MOL}/clari_${z}.json $R/raw_${model}/z${z} $((z * 1000)) ${zn#*:} \
        || die "${MOL} ${model} z${z}: draws incomplete"
done; done

singularity exec --overlay ${OVERLAY}:ro --bind /scratch/mk8347:/scratch/mk8347 --pwd ${GFN_ROOT} ${IMAGE} /bin/bash -c "
    source /ext3/env.sh
    export PYTHONPATH=${MXT_ROOT}:${PROJECT_ROOT}/gfn-diffusion:${GFN_ROOT}:${PYLIBS}:\$PYTHONPATH
    export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
    export INPUTS=${INPUTS} SAMPLERS='${MODELS}' SCORE='${MODELS}'
    bash ${GFN_ROOT}/eval/day_bench/relax_score_cluster/molecule.sh ${MOL} ${WORK} ${DRAWS} ${WORK}/job_${SLURM_JOB_ID}"
RC=$?
echo "${MOL} status=${RC} end=$(date -Is)"
exit ${RC}
