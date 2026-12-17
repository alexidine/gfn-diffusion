#!/bin/bash
#SBATCH --time=02:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=packora_small
#SBATCH --output=/scratch/mk8347/logs/%x-%A_%a.out

# Packora-L raw draws for the day_bench small tier (38 molecules), generation only: one array task per molecule, 500
# draws (Z 2/4/8 = 142/328/30 from <mol>/z_plan.json; seeds Z*100000 + i, as runs_dec15/gpu2.sh), each one call of
# Packora's published API (EMA weights, EDM-Heun 200 steps, one sample per call). NPROC worker processes share the GPU,
# each taking a contiguous block of the molecule's (Z, seed) list; every draw is seeded on its own
# (L.seed_everything(seed) inside each call), so the split does not change any draw. Needs setup.sh (setup.done).
#   smoke: sbatch --export=ALL,SMOKE=1 --job-name=packora_smoke --time=00:40:00 <this>   (molecule 0, 4 draws per Z)
#   array: sbatch --array=0-37%8 <this>                                                   (line i+1 of molecules.txt)
#   print the commands for one molecule without running anything (works locally too):
#          DRY=1 SLURM_ARRAY_TASK_ID=0 bash <this>
# Output per molecule in OUT/<mol>/: p1gen/raw_packora/z{2,4,8}/{cifs,json,timing.json} (the local raw layout that
# protocol_p1gen collect reads), logs/worker<k>.log, gpu.csv (utilisation and memory every 10 s), check.txt (first line
# PASS or FAIL). A molecule whose check.txt starts with PASS is not rerun; an unfinished one is moved aside first.
module purge 2>/dev/null

BASE=/scratch/mk8347/projects/gfn_cond/packora
GEN=/scratch/mk8347/data/day_bench_gen/packora
REPO=${REPO:-/scratch/mk8347/projects/gfn_cond/gfn-diffusion}
PY=${BASE}/.venv/bin/python
CLONE=${GEN}/packora
CKPT=${GEN}/packora_ckpt
CACHE_PKL=${GEN}/featurized/small_dec17.pkl
DRIVER=${REPO}/energy_sampling/eval/day_bench/packora_cluster/packora_cluster.py
INPUTS=${REPO}/energy_sampling/eval/day_bench/panel/small_inputs
PACKORA_COMMIT=81679f891c72fb22f857ebbc91f71d248aca524c
NPROC=${NPROC:-4}               # worker processes on the one GPU
THREADS=${THREADS:-2}           # CPU threads per worker (NPROC x THREADS <= --cpus-per-task)
MEM_FRAC=${MEM_FRAC:-0.2}       # per-worker cap on the GPU allocator (local peak 1.1 GB per process; A100 40/80 GB)
WORKER_LIMIT_S=${WORKER_LIMIT_S:-8400}   # each worker is killed after this (2 h 20 min) so the check still runs in --time
if [ "${SMOKE:-0}" = 1 ]; then
    OUT=${OUT:-/scratch/mk8347/data/crystal_datasets/day_bench/packora/smoke_dec17}
    IDX=${SLURM_ARRAY_TASK_ID:-0}; PLAN_N="2:4,4:4,8:4"; WORKER_LIMIT_S=${SMOKE_LIMIT_S:-1800}
else
    OUT=${OUT:-/scratch/mk8347/data/crystal_datasets/day_bench/packora/small_dec17}
    IDX=${SLURM_ARRAY_TASK_ID:?"run as an array (--array=0-37%8), or with SMOKE=1"}; PLAN_N=""
fi
if [ -f ${INPUTS}/molecules.txt ]; then
    MOL=$(sed -n "$((IDX + 1))p" ${INPUTS}/molecules.txt | tr -d '[:space:]')
else
    [ -n "${DRY:-}" ] || { echo "FATAL: ${INPUTS}/molecules.txt missing (git pull?)"; exit 1; }
    MOL=${DRY_MOL:-benzen}; echo "# DRY: ${INPUTS}/molecules.txt missing here; showing ${MOL}"
fi
[ -n "${MOL}" ] || { echo "FATAL: task ${IDX} has no molecule in ${INPUTS}/molecules.txt"; exit 1; }
M=${OUT}/${MOL}
R=${M}/p1gen/raw_packora

# the Z plan: z_plan.json, which must be the run's 142/328/30 (gpu2.sh); the smoke takes the first 4 seeds of each Z
PYH=${PY}; [ -x ${PYH} ] || PYH=$(command -v python || command -v python3)   # DRY runs off the cluster
if [ -n "${DRY:-}" ] && [ ! -f ${INPUTS}/${MOL}/z_plan.json ]; then
    ZPLAN="2:142,4:328,8:30"; echo "# DRY: ${INPUTS}/${MOL}/z_plan.json missing here; showing the run's plan"
else
    ZPLAN=$(${PYH} - ${INPUTS}/${MOL} <<'PY'
import json, sys
d = json.load(open(sys.argv[1] + "/z_plan.json"))
smi = open(sys.argv[1] + "/smiles.txt").read().strip().splitlines()[0].strip()
assert d["smiles"] == smi, f"z_plan.json SMILES {d['smiles']!r} differs from smiles.txt {smi!r}"
print(",".join(f"{z}:{n}" for z, n in sorted((int(k), int(v)) for k, v in d["z"].items())))
PY
)
fi
[ "${ZPLAN}" = "2:142,4:328,8:30" ] || { echo "FATAL: ${MOL} z_plan.json gives '${ZPLAN}', the run is 2:142,4:328,8:30"; exit 1; }
PLAN_N=${PLAN_N:-${ZPLAN}}

if [ -n "${DRY:-}" ]; then
    PYD=${PYH}
    echo "# molecule ${MOL} (task ${IDX}), plan ${PLAN_N}, ${NPROC} workers, output ${M}"
    echo "cd ${CLONE}"
    echo "export PACKORA_DATA_ROOT=${GEN}/packora_data OMP_NUM_THREADS=${THREADS} MKL_NUM_THREADS=${THREADS}"
    k=0
    for wplan in $(${PYD} ${DRIVER} plan --plan ${PLAN_N} --nproc ${NPROC}); do
        echo "timeout ${WORKER_LIMIT_S} ${PY} -u ${DRIVER} sample --cache ${CACHE_PKL} --mol ${MOL}" \
             "--smiles_file ${INPUTS}/${MOL}/smiles.txt --plan ${wplan} --out_root ${R} --ckpt_root ${CKPT}" \
             "--tag w${k} --threads ${THREADS} --mem_frac ${MEM_FRAC} > ${M}/logs/worker${k}.log 2>&1 &"
        k=$((k + 1))
    done
    echo "wait"
    echo "${PY} ${DRIVER} check --cache ${CACHE_PKL} --mol ${MOL} --out_root ${R} --plan ${PLAN_N}"
    exit 0
fi

[ -f ${BASE}/setup.done ] || { echo "FATAL: ${BASE}/setup.done missing -- run setup.sh first"; exit 1; }
head=$(git -c safe.directory='*' -C ${CLONE} rev-parse HEAD 2>/dev/null || cat ${CLONE}/.git/HEAD)
[ "${head}" = "${PACKORA_COMMIT}" ] || { echo "FATAL: ${CLONE} is at ${head}, not ${PACKORA_COMMIT}"; exit 1; }
[ "$(cut -d' ' -f1 ${CACHE_PKL}.sha256)" = "$(sha256sum ${CACHE_PKL} | cut -d' ' -f1)" ] \
    || { echo "FATAL: featurization cache does not match its .sha256"; exit 1; }
if grep -q '^PASS' ${M}/check.txt 2>/dev/null; then echo "passed before (${M}/check.txt); move ${M} to rerun"; exit 0; fi
[ -d ${M} ] && { echo "moving an unfinished earlier output aside"; mv ${M} ${M}.stale_$(date +%s); }
mkdir -p ${M}/logs

unset PYTHONPATH PYTHONHOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE LAYERNORM_TYPE
unset PACKORA_MAX_ATOMS PACKORA_NUM_STEPS PACKORA_MODEL_MANIFEST PACKORA_GPU_DEVICE PACKORA_M_CHECKPOINT PACKORA_L_CHECKPOINT
export PACKORA_DATA_ROOT=${GEN}/packora_data     # the scaler reads csd_clari/dataset_stats.json from here
export OMP_NUM_THREADS=${THREADS} MKL_NUM_THREADS=${THREADS}
export WANDB_MODE=disabled

{ hostname; nvidia-smi -L; nvidia-smi --query-gpu=driver_version,memory.total --format=csv,noheader; } 2>&1
echo "Packora ${PACKORA_COMMIT}  molecule=${MOL} (task ${IDX})  plan=${PLAN_N}  workers=${NPROC}  start=$(date -Is)"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 > ${M}/gpu.csv 2>&1 &
SMI=$!
T0=$(date +%s)
PIDS=(); k=0
cd ${CLONE} || { echo "FATAL: cannot cd to ${CLONE}"; exit 1; }
for wplan in $(${PY} ${DRIVER} plan --plan ${PLAN_N} --nproc ${NPROC}); do
    echo "worker ${k}: ${wplan}"
    timeout ${WORKER_LIMIT_S} ${PY} -u ${DRIVER} sample --cache ${CACHE_PKL} --mol ${MOL} \
        --smiles_file ${INPUTS}/${MOL}/smiles.txt --plan ${wplan} --out_root ${R} --ckpt_root ${CKPT} \
        --tag w${k} --threads ${THREADS} --mem_frac ${MEM_FRAC} > ${M}/logs/worker${k}.log 2>&1 &
    PIDS+=($!); k=$((k + 1))
done
RC=0
for p in "${PIDS[@]}"; do wait ${p} || RC=$?; done     # bounded: each worker runs under timeout WORKER_LIMIT_S
WALL=$(( $(date +%s) - T0 ))
kill ${SMI} 2>/dev/null
echo "workers status=${RC} wall=${WALL} s"
for f in ${M}/logs/worker*.log; do echo "--- ${f}"; tail -n 3 ${f}; done

${PY} ${DRIVER} check --cache ${CACHE_PKL} --mol ${MOL} --out_root ${R} --plan ${PLAN_N}
CHECK=$?
N=$(ls ${R}/z*/cifs/*.cif 2>/dev/null | wc -l)
GPU=$(awk -F', ' 'NR > 1 { gsub(/ %/, "", $2); s += $2; n++ } END { if (n) printf "%.0f", s / n; else print "-" }' ${M}/gpu.csv)
echo "throughput: ${N} draws in ${WALL} s with ${NPROC} workers = $(( N * 3600 / (WALL > 0 ? WALL : 1) )) draws/h; mean GPU utilisation ${GPU} %" \
    | tee -a ${M}/check.txt
echo "end=$(date -Is) workers=${RC} check=${CHECK}"
[ ${RC} -eq 0 ] && [ ${CHECK} -eq 0 ]
