#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=12
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=packora_small
#SBATCH --output=/scratch/mk8347/logs/%x-%A_%a.out

# Packora-L raw draws for the day_bench small tier (38 molecules), generation only: one array task per molecule, 500
# draws (Z 2/4/8 = 142/328/30 from <mol>/z_plan.json; seeds Z*100000 + i, as runs_dec15/gpu2.sh), each one call of
# Packora's published API (EMA weights, EDM-Heun 200 steps, one sample per call). NPROC (default 10) worker processes
# are stacked on the one GPU, each taking a contiguous block of the molecule's (Z, seed) list; every draw is seeded on
# its own (L.seed_everything(seed) inside each call), so the split does not change any draw. One draw keeps the GPU
# busy only part of the time (launch-bound), so the stacked workers fill each other's gaps. The job first tries to run
# them through an MPS daemon it starts itself (no root; pipe and log under $TMPDIR; MPS=0 skips it) and falls back to
# plain concurrent processes; the log and check.txt say which mode ran. Needs setup.sh (setup.done).
#   smoke: sbatch --export=ALL,SMOKE=1 --job-name=packora_smoke --time=00:40:00 <this>   (molecule 0, 20 draws per Z)
#   array: sbatch --array=0-37%8 <this>                                                   (line i+1 of molecules.txt)
#   print the commands for one molecule without running anything (works locally too):
#          DRY=1 SLURM_ARRAY_TASK_ID=0 bash <this>
# Output per molecule in OUT/<mol>/: p1gen/raw_packora/z{2,4,8}/{cifs,json,timing.json} (the local raw layout that
# protocol_p1gen collect reads), logs/worker<k>.log, logs/mps_probe.log, gpu.csv (utilisation and memory every 10 s),
# check.txt (first line PASS or FAIL; last line throughput, mean GPU utilisation and sharing mode). A molecule whose
# check.txt starts with PASS is not rerun; an unfinished one is moved aside first.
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
NPROC=${NPROC:-10}              # worker processes stacked on the one GPU (NPROC x THREADS + 2 <= --cpus-per-task)
THREADS=${THREADS:-1}           # CPU threads per worker: the CPU side is kernel launches, one core each
MEM_FRAC=${MEM_FRAC:-0.07}      # per-worker cap on the GPU allocator: 2.8 GB on a 40 GB A100 (local peak reserved
                                # 1.1 GB per process, flat in Z); 10 x (2.8 + ~0.5 CUDA context) GB < 40 GB
MPS=${MPS:-1}                   # 1: try a job-local MPS daemon first; 0: plain concurrent processes
WORKER_LIMIT_S=${WORKER_LIMIT_S:-6600}   # each worker is killed after this (110 min) so the check still runs in --time
if [ "${SMOKE:-0}" = 1 ]; then
    OUT=${OUT:-/scratch/mk8347/data/crystal_datasets/day_bench/packora/smoke_dec17}
    IDX=${SLURM_ARRAY_TASK_ID:-0}; PLAN_N="2:20,4:20,8:20"; WORKER_LIMIT_S=${SMOKE_LIMIT_S:-1800}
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

# the Z plan: z_plan.json, which must be the run's 142/328/30 (gpu2.sh); the smoke takes the first 20 seeds of each Z
# (6 draws per worker, so its gpu.csv and throughput line measure the stacked workers, not just model loading)
PYH=${PY}; [ -x ${PYH} ] || PYH=$(command -v python || command -v python3)   # DRY runs off the cluster
if [ -n "${DRY:-}" ] && [ ! -f ${INPUTS}/${MOL}/z_plan.json ]; then
    ZPLAN="2:142,4:328,8:30"; echo "# DRY: ${INPUTS}/${MOL}/z_plan.json missing here; showing the run's plan"
else
    ZPLAN=$("${PYH}" - ${INPUTS}/${MOL} <<'PY'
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
    echo "# molecule ${MOL} (task ${IDX}), plan ${PLAN_N}, ${NPROC} workers stacked on one GPU, output ${M}"
    [ "${MPS}" = 1 ] && echo "# MPS: nvidia-cuda-mps-control -d with CUDA_MPS_PIPE_DIRECTORY/CUDA_MPS_LOG_DIRECTORY under" \
        "\${TMPDIR}/packora_mps_<job>_<task>, probed with one CUDA allocation; on failure quit it and run without MPS"
    echo "cd ${CLONE}"
    echo "export PACKORA_DATA_ROOT=${GEN}/packora_data OMP_NUM_THREADS=${THREADS} MKL_NUM_THREADS=${THREADS}"
    k=0
    for wplan in $("${PYD}" ${DRIVER} plan --plan ${PLAN_N} --nproc ${NPROC}); do
        echo "timeout ${WORKER_LIMIT_S} ${PY} -u ${DRIVER} sample --cache ${CACHE_PKL} --mol ${MOL}" \
             "--smiles_file ${INPUTS}/${MOL}/smiles.txt --plan ${wplan} --out_root ${R} --ckpt_root ${CKPT}" \
             "--tag w${k} --threads ${THREADS} --mem_frac ${MEM_FRAC} > ${M}/logs/worker${k}.log 2>&1 &"
        k=$((k + 1))
    done
    echo "wait   # every worker is bounded by timeout ${WORKER_LIMIT_S}"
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

{ hostname; nvidia-smi -L; nvidia-smi --query-gpu=driver_version,memory.total,compute_mode --format=csv,noheader; } 2>&1
cd ${CLONE} || { echo "FATAL: cannot cd to ${CLONE}"; exit 1; }

# GPU sharing mode. MPS lets the workers' kernels run side by side; without it the GPU time-slices between them, which
# still fills the idle gaps of launch-bound workers. The daemon is job-local and needs no root; any failure falls back.
SMI=""; MODE=shared; MPS_UP=0
stop_mps() {   # quit the job's daemon; later CUDA calls (none expected) then run without it
    [ ${MPS_UP} = 1 ] && echo quit | timeout 30 nvidia-cuda-mps-control >/dev/null 2>&1
    MPS_UP=0; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
}
trap 'stop_mps; [ -n "${SMI}" ] && kill ${SMI} 2>/dev/null' EXIT
if [ "${MPS}" = 1 ] && command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    MPSD=${TMPDIR:-/tmp}/packora_mps_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}
    mkdir -p ${MPSD}/pipe ${MPSD}/log
    export CUDA_MPS_PIPE_DIRECTORY=${MPSD}/pipe CUDA_MPS_LOG_DIRECTORY=${MPSD}/log
    if nvidia-cuda-mps-control -d >/dev/null 2>&1; then
        MPS_UP=1; MODE=mps
        timeout 300 ${PY} -c "import torch; x = torch.ones(1, device='cuda'); assert float(x.sum()) == 1.0; print('ok')" \
            > ${M}/logs/mps_probe.log 2>&1 || { echo "MPS probe failed (${M}/logs/mps_probe.log)"; stop_mps; MODE=shared; }
    fi
    [ "${MODE}" = mps ] || stop_mps
fi
CMODE=$(nvidia-smi --query-gpu=compute_mode --format=csv,noheader 2>/dev/null | head -n 1)
if [ "${MODE}" = shared ] && [[ "${CMODE}" == *Exclusive* ]]; then
    echo "WARNING: GPU compute mode ${CMODE} without MPS allows one process: running 1 worker"; NPROC=1
fi
echo "GPU sharing mode: ${MODE} (compute mode ${CMODE:-unknown})"
echo "Packora ${PACKORA_COMMIT}  molecule=${MOL} (task ${IDX})  plan=${PLAN_N}  workers=${NPROC}  start=$(date -Is)"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 > ${M}/gpu.csv 2>&1 &
SMI=$!
T0=$(date +%s)
PIDS=(); k=0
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
kill ${SMI} 2>/dev/null; SMI=""
stop_mps
echo "workers status=${RC} wall=${WALL} s"
for f in ${M}/logs/worker*.log; do echo "--- ${f}"; tail -n 3 ${f}; done

${PY} ${DRIVER} check --cache ${CACHE_PKL} --mol ${MOL} --out_root ${R} --plan ${PLAN_N}
CHECK=$?
N=$(ls ${R}/z*/cifs/*.cif 2>/dev/null | wc -l)
GPU=$(awk -F', ' 'NR > 1 { gsub(/ %/, "", $2); s += $2; n++ } END { if (n) printf "%.0f", s / n; else print "-" }' ${M}/gpu.csv)
GMAX=$(awk -F', ' 'NR > 1 { gsub(/ MiB/, "", $3); if ($3 + 0 > m) m = $3 + 0 } END { print m + 0 }' ${M}/gpu.csv)
echo "throughput: ${N} draws in ${WALL} s with ${NPROC} workers (${MODE}) = $(( N * 3600 / (WALL > 0 ? WALL : 1) )) draws/h;" \
     "mean GPU utilisation ${GPU} % over the workers' run (gpu.csv, 10 s samples); peak GPU memory ${GMAX} MiB" \
    | tee -a ${M}/check.txt
echo "end=$(date -Is) workers=${RC} check=${CHECK}"
[ ${RC} -eq 0 ] && [ ${CHECK} -eq 0 ]
