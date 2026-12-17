#!/bin/bash
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=16
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=mcf_smoke
#SBATCH --output=/scratch/mk8347/logs/%x-%j.out

# MolCrystalFlow raw draws for the day_bench small tier (38 molecules), generation only. Same command, settings and seeds
# as the local panel run (generators/runs_dec15/gpu.sh): packing_gen --axis_flip --z_values Z --num_samples N
# --seed Z*1000 --formula mol --device cuda, omc25-mcf checkpoint, Day's rigid conformer, Z:N = 2:142, 4:328, 8:30.
# Needs setup.sh to have finished (setup.done). Fitting, relaxation and scoring happen locally after the Globus pull.
# STACKING: a task runs its K molecules CONCURRENTLY on its one GPU, one process chain per molecule (its three packing_gen
# calls in turn), each process with OMP/MKL threads 2 and a GPU allocator cap of 0.9/K of the card. One draw per call, as
# locally, is latency-bound (GPU ~25-35% busy for one process), so K=8 side by side fill the GPU. Sharing mode, logged:
# MPS if the daemon starts without root, else plain concurrent processes, else (GPU in Exclusive_Process mode and no MPS)
# one molecule at a time. Seeds, counts and every packing_gen flag are unchanged, so the draws are the same distribution.
#   sbatch run.sbatch                          smoke: 8 molecules concurrently, 32 draws per Z, into .../smoke_dec17
#   sbatch --array=0-4%8 --job-name=mcf_small --export=ALL,SMOKE=0 run.sbatch
#                                              array: task t runs molecules.txt lines 8t+1 .. 8t+8 at full counts
#   MOLS=kemzil,ethlen sbatch --job-name=mcf_rerun --export=ALL,SMOKE=0 run.sbatch     (rerun of named molecules)
#   DRY=1 bash run.sbatch                      print this task's concurrent commands; runs nothing (for an array task
#                                              locally: DRY=1 SMOKE=0 SLURM_ARRAY_TASK_ID=4 SLURM_ARRAY_TASK_MAX=4 IN=... bash run.sbatch)
# Outputs, per molecule, in OUT_ROOT/<mol>/ (the local raw layout protocol_p1gen collect reads):
#   p1gen/raw_mcf/z<Z>/mol/generated/crystals_z<Z>.xyz  (+ pred_combined.xyz, z<Z>/mol/molecule.xyz, as packing_gen writes)
#   logs/mcf_z<Z>.log, check.txt (first line PASS or FAIL). A molecule whose check.txt says PASS is not rerun; any
#   other earlier output for it is moved aside to <mol>.stale_<epoch> first. The task exits 0 only if all its molecules PASS.
# Per task, in OUT_ROOT/logs/: gpu_<jobid>.csv (utilisation and memory every 10 s) and gpu_apps_<jobid>.csv (memory per
# GPU process every 30 s); the job log ends with the task's mean GPU utilisation and peak memory.
module purge 2>/dev/null

REPO=${REPO:-/scratch/mk8347/projects/gfn_cond/gfn-diffusion}
BASE=/scratch/mk8347/projects/gfn_cond/molcrystalflow
SRC=/scratch/mk8347/data/day_bench_gen/molcrystalflow
MCFDIR=${SRC}/MolCrystalFlow/csp-pipeline                  # cwd of the run, as locally (MCFDIR in runs_dec15/env.sh)
CKPT=${SRC}/omc25-mcf/best.ckpt
CKPT_SHA=c607fee8eef6821dcc25bb37bbc2a0e5a43dcc1427d06544ef316ec1fafb7d85
MCF_COMMIT=3c493f8ddcfe8f3ea2d1e9bdba82c26b0f43516e
VENV=${BASE}/venv
PY=${VENV}/bin/python
IN=${IN:-${REPO}/energy_sampling/eval/day_bench/panel/small_inputs}       # <mol>/conformer.xyz, <mol>/z_plan.json, molecules.txt
SET=${SET:-${REPO}/energy_sampling/eval/day_bench/panel/small_random_set.csv}
DATA=/scratch/mk8347/data/crystal_datasets/day_bench/molcrystalflow
ZN="2:142 4:328 8:30"                  # Z:draws, exactly the list in runs_dec15/gpu.sh; z_plan.json must agree (checked)
K=${K:-8}                              # molecules per task, run concurrently (--cpus-per-task = 2K, --mem ~5 GB x K)
CALL_TIMEOUT=${CALL_TIMEOUT:-1800}     # s; bound on one packing_gen call (local, alone: <= 6 min for Z=4, 328 draws)
CHECK_TIMEOUT=600                      # s; bound on one molecule's check
VRAM_FRAC=$(awk -v k=${K} 'BEGIN { printf "%.4f", 0.9 / k }')   # per-process cap on torch's GPU allocator (of the card)
# the packing_gen module run as `python -m` does, after capping torch's allocator for this process
CAPPED="import os, runpy, torch; torch.cuda.set_per_process_memory_fraction(float(os.environ['MCF_VRAM_FRAC'])); runpy.run_module('molcrystalflow_gen.packing_gen', run_name='__main__', alter_sys=True)"

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then SMOKE=${SMOKE:-0}; else SMOKE=${SMOKE:-1}; fi
if [ "${SMOKE}" = 1 ]; then
    OUT_ROOT=${OUT_ROOT:-${DATA}/smoke_dec17}; N_PER_Z=${N_PER_Z:-32}
    MOLS=${MOLS:-benzen,uracil,bnzqui,cimnuh,furane,imazol,pymdon,zasguy}   # K=8 ordinary ones, run as one stacked task
else
    OUT_ROOT=${OUT_ROOT:-${DATA}/small_dec17}; N_PER_Z=${N_PER_Z:-}
fi

# molecules of this task
if [ -n "${MOLS:-}" ]; then
    MOL_LIST=$(echo "${MOLS}" | tr ',' ' ')
elif [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    [ -f ${IN}/molecules.txt ] || { echo "FATAL: ${IN}/molecules.txt missing (git pull?)"; exit 1; }
    NMOL=$(grep -c . ${IN}/molecules.txt)
    T=${SLURM_ARRAY_TASK_ID}
    if [ -n "${SLURM_ARRAY_TASK_MAX:-}" ] && [ $(( (SLURM_ARRAY_TASK_MAX + 1) * K )) -lt ${NMOL} ]; then
        echo "FATAL: array 0-${SLURM_ARRAY_TASK_MAX} x ${K} molecules per task does not cover ${NMOL} molecules"; exit 1
    fi
    MOL_LIST=$(grep . ${IN}/molecules.txt | tr -d '\r' | sed -n "$(( T * K + 1 )),$(( T * K + K ))p" | tr '\n' ' ')
    [ -n "${MOL_LIST// /}" ] || { echo "FATAL: array task ${T} has no molecule (${NMOL} molecules, ${K} per task)"; exit 1; }
else
    echo "FATAL: no MOLS and not an array task"; exit 1
fi

MOL_ARR=(${MOL_LIST}); NM=${#MOL_ARR[@]}
LANES=$(( NM < K ? NM : K ))           # concurrent processes; molecule i runs in lane i mod LANES (lowered to 1 below if
                                       # the GPU is Exclusive_Process and MPS cannot start)

gen_cmd() {  # $1 molecule, $2 Z, $3 draws, $4 output dir -> the packing_gen command line, as gpu.sh runs it (plus the cap)
    echo "cd ${MCFDIR} && PATH=${VENV}/bin:\$PATH MCF_VRAM_FRAC=${VRAM_FRAC} timeout ${CALL_TIMEOUT} ${PY} -c \"${CAPPED}\"" \
         "--xyz ${IN}/$1/conformer.xyz --ckpt_path ${CKPT} --z_values $2 --num_samples $3 --axis_flip" \
         "--seed $(( $2 * 1000 )) --output_dir $4/p1gen/raw_mcf/z$2 --formula mol --device cuda"
}

echo "MolCrystalFlow ${MCF_COMMIT:0:8}  smoke=${SMOKE}  out=${OUT_ROOT}  molecules (${NM}): ${MOL_LIST}  draws per Z: ${N_PER_Z:-${ZN}}"
echo "stacking: ${LANES} concurrent processes (K=${K}), allocator cap ${VRAM_FRAC} of the GPU each, OMP/MKL threads 2 each"
if [ "${DRY:-0}" = 1 ]; then
    for (( l = 0; l < LANES; l++ )); do
        for (( i = l; i < NM; i += LANES )); do
            m=${MOL_ARR[$i]}; D=${OUT_ROOT}/${m}
            echo "DRY lane ${l}: ${m} (in background; stdout+stderr of each call to ${D}/logs/mcf_z<Z>.log, then the check -> ${D}/check.txt)"
            for zn in ${ZN}; do z=${zn%:*}; n=${N_PER_Z:-${zn#*:}}; echo "  ( $(gen_cmd ${m} ${z} ${n} ${D}) )"; done
        done
    done
    echo "DRY: then wait for all ${LANES} lanes"
    exit 0
fi

# pre-flight: environment, code, weights, inputs for all 38 (so the smoke also gates the array on complete inputs)
[ -f ${BASE}/setup.done ] || { echo "FATAL: ${BASE}/setup.done missing -- run setup.sh first"; exit 1; }
[ "$(git -C ${SRC}/MolCrystalFlow rev-parse HEAD)" = "${MCF_COMMIT}" ] || { echo "FATAL: clone is not at ${MCF_COMMIT}"; exit 1; }
[ "$(sha256sum ${CKPT} | cut -c1-64)" = "${CKPT_SHA}" ] || { echo "FATAL: ${CKPT} sha256 differs from the local checkpoint"; exit 1; }
unset PYTHONPATH PYTHONHOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE VIRTUAL_ENV
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2      # as gpu.sh. Its PYTORCH_CUDA_ALLOC_CONF=expandable_segments was inert on
                                                # Windows (torch warns "not supported on this platform"), so it is not set
${PY} - ${IN} ${SET} ${MOL_LIST} <<'PY' || { echo "FATAL: inputs incomplete"; exit 1; }
import csv, json, os, sys
inp, setf, mine = sys.argv[1], sys.argv[2], sys.argv[3:]
mols = [l.strip() for l in open(os.path.join(inp, "molecules.txt")) if l.strip()]
ref = [r["refcode"].strip().lower() for r in csv.DictReader(open(setf))]
assert len(mols) == len(set(mols)) and sorted(mols) == sorted(ref), f"molecules.txt ({len(mols)}) != small_random_set.csv ({len(ref)})"
missing = [f"{m}/{f}" for m in mols for f in ("conformer.xyz", "z_plan.json") if not os.path.isfile(os.path.join(inp, m, f))]
assert not missing, f"missing inputs: {missing}"
assert set(mine) <= set(mols), f"molecules not in the set: {set(mine) - set(mols)}"
print(f"inputs OK: {len(mols)} molecules, conformer.xyz and z_plan.json for each")
PY

{ hostname; nvidia-smi -L; nvidia-smi --query-gpu=driver_version,memory.total,compute_mode --format=csv,noheader; } 2>&1
[ "${SLURM_CPUS_PER_TASK:-$(( 2 * LANES ))}" -ge $(( 2 * LANES )) ] || echo "WARNING: ${SLURM_CPUS_PER_TASK} CPUs for ${LANES} processes x 2 threads"
mkdir -p ${OUT_ROOT}/logs
GPUCSV=${OUT_ROOT}/logs/gpu_${SLURM_JOB_ID:-local}.csv; APPCSV=${OUT_ROOT}/logs/gpu_apps_${SLURM_JOB_ID:-local}.csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,nounits -l 10 > ${GPUCSV} 2>&1 &
SMI=$!
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,nounits -l 30 > ${APPCSV} 2>&1 &
SMI2=$!
MPS=0
cleanup() {
    kill ${SMI} ${SMI2} 2>/dev/null
    [ ${MPS} = 1 ] && echo quit | timeout 30 nvidia-cuda-mps-control >/dev/null 2>&1
}
trap cleanup EXIT

# sharing mode: MPS if a user-level daemon starts and a CUDA client connects through it; otherwise plain sharing
MODE=plain
if [ "${NO_MPS:-0}" != 1 ] && [ ${LANES} -gt 1 ] && command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    export CUDA_MPS_PIPE_DIRECTORY=${TMPDIR:-/tmp}/mcf_mps_${SLURM_JOB_ID:-$$}/pipe CUDA_MPS_LOG_DIRECTORY=${TMPDIR:-/tmp}/mcf_mps_${SLURM_JOB_ID:-$$}/log
    mkdir -p ${CUDA_MPS_PIPE_DIRECTORY} ${CUDA_MPS_LOG_DIRECTORY}
    if nvidia-cuda-mps-control -d >/dev/null 2>&1; then
        MPS=1
        if timeout 120 ${PY} -c "import torch; torch.zeros(1, device='cuda'); torch.cuda.synchronize()" >/dev/null 2>&1; then
            MODE=mps
        else
            echo quit | timeout 30 nvidia-cuda-mps-control >/dev/null 2>&1; MPS=0; sleep 2
        fi
    fi
    [ ${MODE} = mps ] || unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
fi
if [ ${MODE} = plain ] && nvidia-smi --query-gpu=compute_mode --format=csv,noheader | grep -qi exclusive; then
    echo "FATAL: GPU in exclusive-process mode and MPS did not start: stacked molecules cannot share it (serial would overrun --time)"; exit 1
fi
export SHARE_INFO="${MODE}, ${LANES} concurrent processes on the GPU"
echo "sharing mode: ${SHARE_INFO}"

run_mol() {  # $1 molecule: three packing_gen calls, then the check; returns the check's status
    local m=$1 D=${OUT_ROOT}/$1 zn z n rc t0 calls=""
    if grep -q '^PASS' ${D}/check.txt 2>/dev/null; then echo "${m}: passed before (${D}/check.txt); move it to rerun"; return 0; fi
    [ -e ${D} ] && { echo "${m}: moving an unfinished earlier output aside"; mv ${D} ${D}.stale_$(date +%s); }
    mkdir -p ${D}/logs
    for zn in ${ZN}; do
        z=${zn%:*}; n=${N_PER_Z:-${zn#*:}}
        t0=$(date +%s)
        ( eval "$(gen_cmd ${m} ${z} ${n} ${D})" ) > ${D}/logs/mcf_z${z}.log 2>&1
        rc=$?
        calls="${calls} ${z}:${n}:${rc}:$(( $(date +%s) - t0 ))"
        echo "[$(date '+%H:%M:%S')] ${m} Z=${z}: ${n} draws asked, exit ${rc}"
    done
    timeout ${CHECK_TIMEOUT} ${PY} - ${D} ${m} ${IN}/${m}/conformer.xyz ${IN}/${m}/z_plan.json "${ZN}" ${calls} <<'PY' > ${D}/check.txt
import hashlib, json, os, re, sys
import numpy as np
from ase.io import read
d, mol, xyz, plan_path, spec_s, *calls = sys.argv[1:]
spec = {int(a): int(b) for a, b in (t.split(":") for t in spec_s.split())}
conf = read(xyz)
sym = conf.get_chemical_symbols()
nat, heavy = len(sym), sum(s != "H" for s in sym)
plan = {int(k): int(v) for k, v in json.load(open(plan_path))["z"].items()}
rows, ok_all = [], plan == spec
for c in calls:
    z, n, rc, wall = map(int, c.split(":"))
    f = f"{d}/p1gen/raw_mcf/z{z}/mol/generated/crystals_z{z}.xyz"
    txt = open(f"{d}/logs/mcf_z{z}.log", errors="replace").read()
    dev = "cuda" if "Model loaded on cuda" in txt else ("cpu" if "Model loaded on cpu" in txt else "-")
    m = re.search(r"Basic features: \[([-0-9.e+]+),", txt)
    feat = float(m.group(1)) if m else -1.0
    frames = read(f, ":", format="extxyz") if os.path.isfile(f) else []
    good = sum(len(a) == z * nat and a.get_chemical_symbols() == sym * z and "bb_indices" in a.arrays
               and np.isfinite(a.positions).all() and a.get_volume() > 0 for a in frames)
    ok = rc == 0 and dev == "cuda" and feat == heavy and len(frames) == n and good == n
    ok_all &= ok
    rows.append((z, n, len(frames), good, rc, dev, f"{feat:g}", wall, "ok" if ok else "BAD"))
sha = hashlib.sha256(open(xyz, "rb").read()).hexdigest()
print(("PASS" if ok_all else "FAIL") + f": {mol}, {sum(r[2] for r in rows)} draws written of {sum(r[1] for r in rows)} asked; "
      f"z_plan.json {'agrees with' if plan == spec else 'DIFFERS from'} the run list {spec} (z_plan: {plan})")
print(f"MolCrystalFlow draws for {mol} ({nat} atoms, {heavy} heavy; conformer.xyz sha256 {sha[:16]}), one row per Z "
      f"(molecules per P1 cell), one packing_gen call each, --axis_flip, seed Z*1000. 'complete' = frames with Z x {nat} atoms "
      f"in the conformer's element order, molecule labels (bb_indices), finite positions and a cell of positive volume. "
      f"'heavy-atom feature' = MolCrystalFlow's num_heavy_atoms input, read from the log; it must equal {heavy}, else "
      f"obabel failed and the model ran on zeroed basic/chemical features. Expected: written = complete = asked, exit 0, cuda.")
print(f"{'Z':>3s} {'draws asked':>12s} {'draws written':>14s} {'complete':>9s} {'exit code':>10s} {'device':>7s} "
      f"{'heavy-atom feature':>19s} {'wall (s)':>9s} {'verdict':>8s}")
for r in rows:
    print(f"{r[0]:3d} {r[1]:12d} {r[2]:14d} {r[3]:9d} {r[4]:10d} {r[5]:>7s} {r[6]:>19s} {r[7]:9d} {r[8]:>8s}")
print(f"GPU sharing during these calls: {os.environ.get('SHARE_INFO', '-')}; wall (s) includes waiting on the shared GPU.")
sys.exit(0 if ok_all else 1)
PY
    local rc=$?
    echo "[$(date '+%H:%M:%S')] ${m}: $(head -1 ${D}/check.txt 2>/dev/null || echo 'FAIL: no check.txt')"
    return ${rc}
}

# K molecules at once: lane l runs molecules l, l+LANES, ... in turn; every call and check inside is bounded by a timeout,
# so each lane ends; Slurm's --time bounds the whole task
T0=$(date +%s); L0=$(wc -l < ${GPUCSV}); PIDS=""
for (( l = 0; l < LANES; l++ )); do
    ( for (( i = l; i < NM; i += LANES )); do run_mol ${MOL_ARR[$i]}; done ) &
    PIDS="${PIDS} $!"
    sleep 5                               # stagger the checkpoint loads a little
done
wait ${PIDS}
FAILED=""
for m in ${MOL_LIST}; do grep -q '^PASS' ${OUT_ROOT}/${m}/check.txt 2>/dev/null || FAILED="${FAILED} ${m}"; done
kill ${SMI} ${SMI2} 2>/dev/null; sleep 1
echo "end=$(date -Is) wall=$(( $(date +%s) - T0 )) s  sharing: ${SHARE_INFO}  molecules: ${MOL_LIST}  failed:${FAILED:- none}"
awk -F', *' -v l0=${L0} 'NR > 1 && $2 ~ /^[0-9]+$/ { a += $2; n++; if (NR > l0) { g += $2; m++ }; if ($3 > p) p = $3 }
    END { if (n) printf "GPU utilisation (nvidia-smi, every 10 s): mean %.0f %% over the job (%d samples), %.0f %% during generation (%d samples); peak memory used %d MiB\n", a / n, n, (m ? g / m : 0), m, p
          else print "GPU utilisation: no samples" }' ${GPUCSV}
awk -F', *' 'NR > 1 && $2 ~ /^[0-9]+$/ { if ($2 > p[$1]) p[$1] = $2 } END { for (k in p) { n++; s = s " " p[k] }; printf "peak GPU memory per process (MiB, %d processes seen):%s\n", n, s }' ${APPCSV}
[ -z "${FAILED}" ]
