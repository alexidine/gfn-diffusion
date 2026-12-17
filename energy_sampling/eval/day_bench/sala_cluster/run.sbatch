#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=sala_small
#SBATCH --output=/scratch/mk8347/logs/%x-%j.out

# SALA raw draws for the day_bench small tier (dec17), generation only: one molecule per array task, the local
# runs_dec15/gpu2.sh SALA loop on one A100. Per molecule: space groups P-1 / P2_1/c / P2_1 2_1 2_1 / Pbca with 101 / 248
# / 119 / 32 draws (CSD weights), seed = 1000 x space-group number, Flow-2M 24 steps, Z' = 1, one process per space
# group (sala_run.py here = ../generators/sala_run.py with the checkpoint as an argument and no 30% GPU memory cap).
# Fitting the conformer, relaxing and scoring happen locally after the Globus pull. Needs setup.sh (setup.done).
#   sbatch --export=ALL,SMOKE=1 --time=00:20:00 --job-name=sala_smoke run.sbatch
#        smoke: the first molecule of molecules.txt, 4 draws per space group, into .../sala/smoke_dec17/<mol>
#   sbatch --array=0-37%8 run.sbatch                 panel: task i = line i+1 of panel/small_inputs/molecules.txt
#   MOL=<refcode> sbatch --export=ALL run.sbatch     one named molecule (a rerun), no array
#   DRY=1 [MOL=<refcode>] [SLURM_ARRAY_TASK_ID=i] [REPO=<checkout>] bash run.sbatch
#        prints the commands for one molecule and exits; touches nothing (works off the cluster)
# Output (per molecule, OUT = .../sala/small_dec17/<mol>), the local raw layout that conformer_fit reads:
#   p1gen/raw_sala/sg<g>/{generated/smiles_target/sample_###.cif, generated_results.pt, input.json, manifest.json,
#   summary.json}; logs/sala_sg<g>.log (one per space group, as locally), logs/sala_task.log (this script's output),
#   logs/sala_sg_status.txt (space group, exit, wall s), logs/sala_gpu.csv (utilisation/memory every 10 s),
#   check.txt (first line PASS or FAIL). A molecule whose check.txt says PASS is not rerun. A space group with its full CIF count and a
#   summary.json is kept on a rerun; any other existing space-group folder is moved to OUT/stale/ (outside p1gen, so
#   conformer_fit's recursive CIF glob never sees it) and regenerated. Every wait is bounded by the job's --time.
module purge 2>/dev/null

BASE=/scratch/mk8347/projects/gfn_cond/sala
GEN=/scratch/mk8347/data/day_bench_gen/sala
CLONE=${GEN}/SALA
CKPT=${GEN}/sala_ckpt/sala_ema.ckpt
SALA_COMMIT=9caf868aae426cdcc417d16fe389fa4878d3ff73
CKPT_SHA256=453db9f2dc8af7047d117b156ff3e8568789fbff349f2f3063577620b290804f
CKPT_BYTES=1945255862
PY=${BASE}/venv/bin/python
REPO=${REPO:-/scratch/mk8347/projects/gfn_cond/gfn-diffusion}
KIT=${REPO}/energy_sampling/eval/day_bench/sala_cluster
INPUTS=${REPO}/energy_sampling/eval/day_bench/panel/small_inputs
ROOT=/scratch/mk8347/data/crystal_datasets/day_bench/sala
if [ "${SMOKE:-0}" = 1 ]; then
    OUTROOT=${ROOT}/smoke_dec17; N_SMOKE=${N_SMOKE:-4}
    PLAN="2:${N_SMOKE} 14:${N_SMOKE} 19:${N_SMOKE} 61:${N_SMOKE}"
    IDX=${SLURM_ARRAY_TASK_ID:-0}
else
    OUTROOT=${ROOT}/small_dec17
    PLAN="2:101 14:248 19:119 61:32"     # space group : draws, from runs_dec15/gpu2.sh
    IDX=${SLURM_ARRAY_TASK_ID:-}
fi

if [ -z "${MOL:-}" ]; then
    [ -n "${IDX}" ] || { echo "FATAL: not an array task; submit with --array or set MOL=<refcode>"; exit 1; }
    [ -f ${INPUTS}/molecules.txt ] || { echo "FATAL: ${INPUTS}/molecules.txt missing (git pull?)"; exit 1; }
    MOL=$(sed -n "$((IDX + 1))p" ${INPUTS}/molecules.txt | tr -d '\r[:space:]')
    [ -n "${MOL}" ] || { echo "FATAL: line $((IDX + 1)) of ${INPUTS}/molecules.txt is empty or absent"; exit 1; }
fi
OUT=${OUTROOT}/${MOL}
R=${OUT}/p1gen/raw_sala
SMIF=${INPUTS}/${MOL}/smiles.txt

if [ "${DRY:-0}" = 1 ]; then
    SMI=$( [ -f ${SMIF} ] && head -n 1 ${SMIF} | tr -d '\r' || echo "<line 1 of ${SMIF}>" )
    echo "# DRY: molecule ${MOL} (task ${IDX:-none}), smoke=${SMOKE:-0}, output ${OUT}"
    echo "# checks: ${BASE}/setup.done; ${CLONE} at ${SALA_COMMIT}, tracked files clean (core.autocrlf=true);"
    echo "#         ${CKPT} is ${CKPT_BYTES} bytes; skip if ${OUT}/check.txt starts with PASS"
    echo "export PYTHONPATH=${CLONE} HF_HUB_OFFLINE=1 WANDB_MODE=disabled TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2"
    for gn in ${PLAN}; do
        g=${gn%:*}; n=${gn#*:}
        echo "${PY} -u ${KIT}/sala_run.py \"${SMI}\" ${g} ${n} $((g * 1000)) ${R}/sg${g} ${CKPT} > ${OUT}/logs/sala_sg${g}.log 2>&1"
    done
    exit 0
fi

[ -f ${BASE}/setup.done ] || { echo "FATAL: ${BASE}/setup.done missing -- run setup.sh first"; exit 1; }
[ "$(git -C ${CLONE} rev-parse HEAD)" = "${SALA_COMMIT}" ] || { echo "FATAL: ${CLONE} is not at ${SALA_COMMIT}"; exit 1; }
[ -z "$(git -c core.autocrlf=true -C ${CLONE} status --porcelain --untracked-files=no)" ] \
    || { echo "FATAL: tracked files in ${CLONE} differ from ${SALA_COMMIT}"; exit 1; }
[ "$(stat -c %s ${CKPT} 2>/dev/null)" = "${CKPT_BYTES}" ] || { echo "FATAL: ${CKPT} missing or not ${CKPT_BYTES} bytes"; exit 1; }
if grep -q '^PASS' ${OUT}/check.txt 2>/dev/null; then echo "passed before (${OUT}/check.txt); move ${OUT} to rerun"; exit 0; fi
[ -f ${SMIF} ] || { echo "FATAL: ${SMIF} missing (git pull?)"; exit 1; }
SMI=$(head -n 1 ${SMIF} | tr -d '\r')
[ -n "${SMI}" ] || { echo "FATAL: ${SMIF} is empty"; exit 1; }

mkdir -p ${OUT}/logs ${R}
exec > >(tee -a ${OUT}/logs/sala_task.log) 2>&1
unset PYTHONPATH PYTHONHOME HF_HOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE LAYERNORM_TYPE
export PYTHONPATH=${CLONE} HF_HUB_OFFLINE=1 WANDB_MODE=disabled TQDM_DISABLE=1   # checkpoint is local: no network
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2                                       # as gpu2.sh
cd ${OUT}/logs   # any stray file a library writes lands beside the logs, never in the checkout

{ hostname; nvidia-smi -L; nvidia-smi --query-gpu=driver_version,memory.total --format=csv,noheader; } 2>&1
echo "SALA ${SALA_COMMIT}  molecule ${MOL}  smiles ${SMI}  plan ${PLAN}  smoke=${SMOKE:-0}  start=$(date -Is)"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 > ${OUT}/logs/sala_gpu.csv 2>&1 &
SMIPID=$!
for gn in ${PLAN}; do
    g=${gn%:*}; n=${gn#*:}; S=${R}/sg${g}
    if [ -f ${S}/summary.json ] && [ "$(ls ${S}/generated/smiles_target/*.cif 2>/dev/null | wc -l)" -eq ${n} ]; then
        echo "sg${g}: complete before, kept"; continue
    fi
    if [ -e ${S} ]; then
        mkdir -p ${OUT}/stale; mv ${S} ${OUT}/stale/sg${g}_$(date +%s); echo "sg${g}: unfinished earlier output moved to ${OUT}/stale"
    fi
    T0=$(date +%s)
    timeout 1500 ${PY} -u ${KIT}/sala_run.py "${SMI}" ${g} ${n} $((g * 1000)) ${S} ${CKPT} > ${OUT}/logs/sala_sg${g}.log 2>&1
    RC=$?
    echo "${g} ${RC} $(( $(date +%s) - T0 ))" >> ${OUT}/logs/sala_sg_status.txt
    echo "sg${g}: exit ${RC}, $(( $(date +%s) - T0 )) s, $(tail -n 1 ${OUT}/logs/sala_sg${g}.log)"
done
kill ${SMIPID} 2>/dev/null

${PY} - ${OUT} "${PLAN}" ${CKPT_SHA256} "${SMI}" ${MOL} <<'PY' | tee ${OUT}/check.txt
import glob, json, os, sys
out, plan, sha, smi, mol = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
plan = [tuple(int(x) for x in gn.split(":")) for gn in plan.split()]
status = {}
if os.path.exists(f"{out}/logs/sala_sg_status.txt"):
    for line in open(f"{out}/logs/sala_sg_status.txt"):   # last run of each space group wins
        g, rc, wall = line.split()
        status[int(g)] = (rc, wall)
rows, ok_all = [], True
for g, n in plan:
    s_dir = f"{out}/p1gen/raw_sala/sg{g}"
    cifs = len(glob.glob(f"{s_dir}/generated/smiles_target/*.cif"))
    try:
        s = json.load(open(f"{s_dir}/summary.json"))
    except (OSError, ValueError):
        s = {}
    c = s.get("conditioning", {})
    settings_ok = (s.get("sampling_seed") == 1000 * g and s.get("num_steps") == 24 and s.get("checkpoint_sha256") == sha
                   and c.get("spacegroup") == g and c.get("copies_in_asymmetric_unit") == 1 and c.get("smiles") == smi)
    ok = cifs == n and s.get("num_generated") == n and settings_ok
    ok_all &= ok
    rc, wall = status.get(g, ("-", "-"))
    rows.append((g, n, cifs, s.get("num_generated", "-"), s.get("sampling_seed", "-"), "yes" if settings_ok else "NO",
                 rc, wall, "ok" if ok else "FAIL"))
print(("PASS" if ok_all else "FAIL") + f": {mol}, {sum(r[2] for r in rows)} SALA draws written of {sum(n for _, n in plan)} "
      f"requested over {len(plan)} space groups")
print(f"SALA raw draws for {mol} (SMILES {smi}), one row per space group, each one sala_run.py process (Flow-2M, "
      f"24 steps, Z' = 1). 'CIFs' counts generated/smiles_target/*.cif; 'summary n' is summary.json num_generated; "
      f"'settings' = summary seed is 1000 x space group, 24 steps, checkpoint sha256 {sha[:12]}..., and the "
      f"conditioning echoes this space group, Z' = 1 and the input SMILES. 'exit' and 'wall' are from the last run of "
      f"that space group ('-' = kept from an earlier job). A row is ok when CIFs = summary n = draws requested and the "
      f"settings match.")
print(f"{'space group':>11s} {'draws requested':>15s} {'CIFs':>5s} {'summary n':>9s} {'seed':>6s} {'settings':>8s} "
      f"{'exit':>4s} {'wall (s)':>8s} {'verdict':>7s}")
for r in rows:
    print(f"{r[0]:>11d} {r[1]:>15d} {r[2]:>5d} {str(r[3]):>9s} {str(r[4]):>6s} {r[5]:>8s} {r[6]:>4s} {r[7]:>8s} {r[8]:>7s}")
sys.exit(0 if ok_all else 1)
PY
CHECK=${PIPESTATUS[0]}
echo "end=$(date -Is) check=${CHECK}"
[ ${CHECK} -eq 0 ]
