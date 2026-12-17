#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=oxtal_smoke
#SBATCH --output=/scratch/mk8347/logs/%x-%j.out

# OXtal smoke for the day_bench published-generator pilot (dec15): 20 clusters for each of the six panel molecules,
# one GPU, at the sampler settings of OXtal's model/default.yaml (the paper's B.2.4 values: 200 steps, gamma0 0.8,
# noise scale 1.003, step scale 1.5) and the paper's sampling protocol (one sample per seed; 30 copies per cluster,
# the count in every examples/*.json entry). Needs setup.sh to have finished (setup.done).
#   sbatch energy_sampling/eval/day_bench/oxtal/smoke.sbatch                      (smoke: 20 clusters per molecule)
#   sbatch --time=08:00:00 --job-name=oxtal_panel --export=ALL,N_SEEDS=500,OUT=<dir> energy_sampling/eval/day_bench/oxtal/smoke.sbatch
#                                                                                (panel: 500 clusters per molecule)
#   sbatch --array=0-37%8 --time=02:00:00 --cpus-per-task=16 --mem=64G --job-name=oxtal_small --export=ALL,PANEL=small,N_SEEDS=500 energy_sampling/eval/day_bench/oxtal/smoke.sbatch
#                                                                                (small set: the 38 molecules of
#   panel/small_inputs/molecules.txt, array index = line - 1, SMILES from <mol>/smiles.txt, OUT default small_dec17/<mol>)
# PANEL=small stacks PROCS (default 4) inference processes on the one GPU: the seeds 0..N_SEEDS-1 are cut into PROCS
# contiguous blocks, one process each, all writing the same OUT (cifs/ names carry the seed, so nothing collides). Every
# seed is drawn once with the same settings, so the draws are those of one process. Each process gets its own MASTER_PORT
# (OXtal's Fabric DDP opens a TCP store; Lightning's SLURM default port is per job, so stacked processes would collide),
# SLURM_CPUS_PER_TASK/PROCS CPU threads, and a PROC_TIMEOUT (default 5400 s) after which it is killed. MPS is started
# inside the job when the user may (MPS=0 skips it), with a per-process VRAM cap VRAM_CAP (default 8G); otherwise the
# processes share the GPU by time-slicing, uncapped. The mode, per-process draw times and the GPU utilisation are written
# to concurrency.txt. PROCS=1 runs one process as before.
# DRY=1 (with PANEL=small) writes panel.json for the selected molecule(s), prints the inference command(s) and stops: no
# setup/commit checks, no GPU; set REPO or INPUTS and OUT to point it at a test tree.
# Outputs in OUT: panel.json (input), cifs/<name>_seed<s>_sample_0.cif (one heavy-atom cluster each, mmCIF, one chain
# per molecule copy), ERR/ (per-input failures), inference.log, gpu.csv (utilisation/memory every 10 s), check.txt
# (first line PASS or FAIL). A finished smoke (check.txt PASS) is not rerun; move OUT away to rerun.
# Runs on the node itself, not in the CUDA 12.6 image: the venv carries its own CUDA 12.8 runtime and cuDNN (torch
# cu128 wheels) and nothing here needs nvcc; python directly, not srun (srun refuses to start on some nodes).
module purge 2>/dev/null

BASE=/scratch/mk8347/projects/gfn_cond/oxtal
OX=${BASE}/OXtal
PY=${OX}/.venv/bin/python
OXTAL_COMMIT=ca982aeb7ccd2d87a6df03e8d0475c9f2e685f3b
N_SEEDS=${N_SEEDS:-20}   # clusters per molecule = seeds 0..N_SEEDS-1 x sample_diffusion.N_sample 1; the panel run sets 500
COUNT=30        # molecule copies per cluster
SMILES_DIR=     # empty = the six pilot molecules and their SMILES hard-coded below; set by PANEL=small
if [ "${PANEL:-}" = "small" ]; then   # the 38-molecule small set: names from molecules.txt, SMILES from <mol>/smiles.txt
    REPO=${REPO:-/scratch/mk8347/projects/gfn_cond/gfn-diffusion}
    INPUTS=${INPUTS:-${REPO}/energy_sampling/eval/day_bench/panel/small_inputs}
    OUT=${OUT:-/scratch/mk8347/data/crystal_datasets/day_bench/oxtal/small_dec17}
    [ -s ${INPUTS}/molecules.txt ] || { echo "FATAL: ${INPUTS}/molecules.txt missing or empty"; exit 1; }
    mapfile -t _L < <(tr -d '\r' < ${INPUTS}/molecules.txt | grep -v '^[[:space:]]*$')
    if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then   # array index = line number - 1
        [ ${SLURM_ARRAY_TASK_ID} -lt ${#_L[@]} ] || { echo "FATAL: array task ${SLURM_ARRAY_TASK_ID} but ${INPUTS}/molecules.txt has ${#_L[@]} molecules"; exit 1; }
        MOLS=${_L[$SLURM_ARRAY_TASK_ID]}; OUT=${OUT}/${MOLS}
    else   # not an array: MOLS (comma list) must name the molecules; never all 38 in one job
        [ -n "${MOLS:-}" ] || { echo "FATAL: PANEL=small needs an array job or MOLS=<comma list>"; exit 1; }
    fi
    for _m in ${MOLS//,/ }; do
        [ -s ${INPUTS}/${_m}/smiles.txt ] || { echo "FATAL: ${INPUTS}/${_m}/smiles.txt missing or empty"; exit 1; }
    done
    SMILES_DIR=${INPUTS}
else
OUT=${OUT:-/scratch/mk8347/data/crystal_datasets/day_bench/oxtal/smoke_dec15}   # override with --export=ALL,OUT=...
MOLS=${MOLS:-dihixl,dunven,fowbau,lijfug,mexcup,xdhurc}   # molecules this job runs (comma list)
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then   # array job: one molecule per task, own output folder
    IFS=, read -ra _M <<< "${MOLS}"; MOLS=${_M[$SLURM_ARRAY_TASK_ID]}; OUT=${OUT}/${MOLS}
    [ -n "${MOLS}" ] || { echo "FATAL: array task ${SLURM_ARRAY_TASK_ID} has no molecule"; exit 1; }
fi
fi

if [ -z "${DRY:-}" ]; then
[ -f ${BASE}/setup.done ] || { echo "FATAL: ${BASE}/setup.done missing -- run setup.sh first"; exit 1; }
[ "$(git -C ${OX} rev-parse HEAD)" = "${OXTAL_COMMIT}" ] || { echo "FATAL: ${OX} is not at ${OXTAL_COMMIT}"; exit 1; }
git -C ${OX} diff --quiet HEAD || { echo "FATAL: local changes in ${OX}"; exit 1; }
if grep -q '^PASS' ${OUT}/check.txt 2>/dev/null; then echo "passed before (${OUT}/check.txt); move ${OUT} to rerun"; exit 0; fi
[ -d ${OUT}/cifs ] && { echo "moving an unfinished earlier output aside"; mv ${OUT} ${OUT}.stale_$(date +%s); }
else
PY=${DRY_PY:-python}   # dry run: any python with json; nothing below the panel.json step runs
fi
mkdir -p ${OUT}

unset PYTHONPATH HF_HUB_CACHE HUGGINGFACE_HUB_CACHE
export HF_HOME=${BASE}/hf_home HF_HUB_OFFLINE=1     # weights from the setup.sh cache; the node needs no network
export WANDB_MODE=disabled
export CUBLAS_WORKSPACE_CONFIG=:4096:8              # inference.yaml sets deterministic: true
export PYTHONPATH=${OX}
export SLURM_PROCID=${SLURM_PROCID:-0} SLURM_LOCALID=${SLURM_LOCALID:-0} SLURM_NODEID=${SLURM_NODEID:-0}  # Lightning reads these
unset LAYERNORM_TYPE    # unset = torch layer norm (openfold primitives.LayerNorm); "fast_layernorm" JIT-builds the fused kernel

SMILES_DIR=${SMILES_DIR} ${PY} - ${OUT}/panel.json ${COUNT} ${MOLS} <<'PY' || { echo "FATAL: could not write panel.json"; exit 1; }
import json, os, sys
panel = {"dihixl": "O1N=CC2ON=CC12", "dunven": "O=C1CC(=O)NN1", "fowbau": "O=C1OC(=O)C2CC12",
         "lijfug": "O=C1CCCC(=O)O1", "mexcup": "C=C1CC(=O)OC1=O", "xdhurc": "O=C1CONC(=O)N1"}
if os.environ.get("SMILES_DIR"):   # PANEL=small: SMILES from <SMILES_DIR>/<mol>/smiles.txt (first line)
    panel = {n: open(os.path.join(os.environ["SMILES_DIR"], n, "smiles.txt")).read().split()[0]
             for n in sys.argv[3].split(",")}
rows = [{"sequences": [{"ligand": {"ligand": s, "count": int(sys.argv[2]), "id_key": "ligand"}}],
         "modelSeeds": [], "assembly_id": "1", "name": n} for n, s in panel.items() if n in sys.argv[3].split(",")]
assert rows, "no known molecule in MOLS"
json.dump(rows, open(sys.argv[1], "w"), indent=2)
PY

SEEDS="[$(seq -s, 0 $(( N_SEEDS - 1 )))]"
if [ "${PANEL:-}" = "small" ]; then   # stacked processes: process j draws seeds LO[j]..HI[j] (contiguous blocks)
    PROCS=${PROCS:-4}; PROC_TIMEOUT=${PROC_TIMEOUT:-5400}; VRAM_CAP=${VRAM_CAP:-8G}
    [[ "${PROCS}" =~ ^[1-9][0-9]*$ ]] && [ ${PROCS} -le ${N_SEEDS} ] || { echo "FATAL: PROCS=${PROCS} must be 1..N_SEEDS (${N_SEEDS})"; exit 1; }
    THR=$(( ${SLURM_CPUS_PER_TASK:-8} / PROCS )); [ ${THR} -ge 1 ] || THR=1
    LO=(); HI=()
    for (( j = 0; j < PROCS; j++ )); do LO[j]=$(( j * N_SEEDS / PROCS )); HI[j]=$(( (j + 1) * N_SEEDS / PROCS - 1 )); done
    small_args() {   # sets SA = the inference.py overrides of process $1 (run from ${OX}); $2 = the seeds value
        SA=(input_json_path=${OUT}/panel.json sample_diffusion.N_sample=1 "seeds=$2" dump_dir=${OUT}
            use_deepspeed_evo_attention=false logger=csv paths.base_dir=${OUT}/run_s$1 hydra.run.dir=${OUT}/hydra_s$1)
    }
fi
if [ -n "${DRY:-}" ] && [ "${PANEL:-}" = "small" ]; then
    echo "DRY: MOLS=${MOLS} OUT=${OUT} N_SEEDS=${N_SEEDS} count=${COUNT} PROCS=${PROCS} threads/process=${THR}" \
         "timeout/process=${PROC_TIMEOUT} s VRAM cap (MPS only)=${VRAM_CAP}"
    cat ${OUT}/panel.json; echo
    for (( j = 0; j < PROCS; j++ )); do
        small_args $j "[${LO[$j]}..${HI[$j]}]"
        echo "DRY[$j]: cd ${OX} && MASTER_PORT=<free port $j> OMP_NUM_THREADS=${THR} timeout -k 60 ${PROC_TIMEOUT}" \
             "${PY} -u runner/inference.py ${SA[*]} > ${OUT}/inference_s$j.log"
    done
    exit 0
fi
if [ -n "${DRY:-}" ]; then
    echo "DRY: MOLS=${MOLS} OUT=${OUT} N_SEEDS=${N_SEEDS} seeds=${SEEDS:0:20}...${SEEDS: -12} count=${COUNT}"
    cat ${OUT}/panel.json; echo
    echo "DRY: cd ${OX} && ${PY} -u runner/inference.py input_json_path=${OUT}/panel.json sample_diffusion.N_sample=1" \
         "\"seeds=[0..$(( N_SEEDS - 1 ))]\" dump_dir=${OUT} use_deepspeed_evo_attention=false logger=csv" \
         "paths.base_dir=${OUT}/run hydra.run.dir=${OUT}/hydra > ${OUT}/inference.log"
    exit 0
fi
{ hostname; nvidia-smi -L; nvidia-smi --query-gpu=driver_version,memory.total --format=csv,noheader; } 2>&1
echo "OXtal ${OXTAL_COMMIT}  seeds=${SEEDS}  count=${COUNT}  start=$(date -Is)"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 > ${OUT}/gpu.csv 2>&1 &
SMI=$!
if [ "${PANEL:-}" = "small" ]; then   # GPU sharing mode for the stacked processes: MPS if the user may start it
    MODE=plain; MPS_ENV=()
    CMODE=$(nvidia-smi --query-gpu=compute_mode --format=csv,noheader 2>/dev/null | head -n 1)
    if [ ${PROCS} -gt 1 ] && [ "${MPS:-1}" = "1" ] && command -v nvidia-cuda-mps-control > /dev/null 2>&1; then
        _MD=${TMPDIR:-/tmp}; [ ${#_MD} -le 60 ] || _MD=/tmp   # the pipe directory holds a unix socket (path <= 108 chars)
        export CUDA_MPS_PIPE_DIRECTORY=${_MD}/mps_pipe_${SLURM_JOB_ID:-$$} CUDA_MPS_LOG_DIRECTORY=${_MD}/mps_log_${SLURM_JOB_ID:-$$}
        mkdir -p ${CUDA_MPS_PIPE_DIRECTORY} ${CUDA_MPS_LOG_DIRECTORY}
        # MPS counts only if a CUDA client starts under it and the control daemon then lists a server
        if nvidia-cuda-mps-control -d > /dev/null 2>&1 && \
           CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=0=${VRAM_CAP} timeout 300 ${PY} - > ${OUT}/mps_probe.log 2>&1 <<'PY'
import subprocess, sys, torch
x = torch.ones(1 << 20, device="cuda"); torch.cuda.synchronize()
servers = subprocess.run(["nvidia-cuda-mps-control"], input="get_server_list\n", capture_output=True, text=True,
                         timeout=60).stdout.split()
print("MPS probe: CUDA client ok, servers", servers)
sys.exit(0 if servers else 1)
PY
        then MODE=mps; MPS_ENV=(CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=0=${VRAM_CAP})
        else echo quit | timeout 30 nvidia-cuda-mps-control > /dev/null 2>&1; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
        fi
    fi
    trap 'kill ${SMI} 2>/dev/null; [ "${MODE}" = mps ] && echo quit | timeout 30 nvidia-cuda-mps-control > /dev/null 2>&1' EXIT
    if [ ${MODE} = plain ] && [ ${PROCS} -gt 1 ] && [[ "${CMODE}" == *Exclusive* ]]; then
        echo "FATAL: GPU compute mode ${CMODE} admits one process and MPS did not start (${OUT}/mps_probe.log); rerun with PROCS=1"
        exit 1
    fi
    PORTS=($(${PY} - ${PROCS} <<'PY'
import socket, sys
socks = [socket.socket() for _ in range(int(sys.argv[1]))]
for s in socks: s.bind(("", 0))   # held open together, so the ports are distinct
print(" ".join(str(s.getsockname()[1]) for s in socks))
PY
))
    [ ${#PORTS[@]} -eq ${PROCS} ] || { echo "FATAL: could not pick ${PROCS} free ports"; exit 1; }
    echo "stacked: PROCS=${PROCS} mode=${MODE} (compute mode ${CMODE}; VRAM cap per process ${VRAM_CAP} under MPS, none" \
         "when plain) threads/process=${THR} timeout/process=${PROC_TIMEOUT} s ports=${PORTS[*]}"
fi
T0=$(date +%s)
if [ "${PANEL:-}" = "small" ]; then   # PROCS processes on the one GPU, each its own seed block, log and port
    PIDS=()
    for (( j = 0; j < PROCS; j++ )); do
        small_args $j "[$(seq -s, ${LO[$j]} ${HI[$j]})]"
        ( cd ${OX} && exec env "${MPS_ENV[@]}" MASTER_PORT=${PORTS[$j]} OMP_NUM_THREADS=${THR} MKL_NUM_THREADS=${THR} \
            timeout -k 60 ${PROC_TIMEOUT} ${PY} -u runner/inference.py "${SA[@]}" ) > ${OUT}/inference_s$j.log 2>&1 &
        PIDS[j]=$!
        echo "process $j: pid ${PIDS[$j]} seeds ${LO[$j]}..${HI[$j]} port ${PORTS[$j]}"
    done
    RC=0; RCS=()
    for (( j = 0; j < PROCS; j++ )); do   # bounded: each process is killed by its own timeout
        wait ${PIDS[$j]}; RCS[j]=$?; [ ${RCS[$j]} -eq 0 ] || RC=${RCS[$j]}
    done
else
( cd ${OX} && ${PY} -u runner/inference.py \
    input_json_path=${OUT}/panel.json \
    sample_diffusion.N_sample=1 \
    "seeds=${SEEDS}" \
    dump_dir=${OUT} \
    use_deepspeed_evo_attention=false \
    logger=csv \
    paths.base_dir=${OUT}/run \
    hydra.run.dir=${OUT}/hydra ) > ${OUT}/inference.log 2>&1
RC=$?
fi
WALL=$(( $(date +%s) - T0 ))
kill ${SMI} 2>/dev/null
if [ "${PANEL:-}" = "small" ]; then
    echo "inference status per process (124 = timed out): ${RCS[*]}"
    # GPU use and draw times of the stacked run -> concurrency.txt, before the per-process logs are merged
    ${PY} - ${OUT} ${PROCS} ${MODE} ${WALL} <<'PY' | tee ${OUT}/concurrency.txt
import re, statistics, sys
from datetime import datetime
out, procs, mode, wall = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
done = []   # per process: times (s since epoch) of each "succeeded." line
for j in range(procs):
    t = []
    for line in open(f"{out}/inference_s{j}.log", errors="replace"):
        m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d+)\].* succeeded\.", line)
        if m:
            t.append(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp() + int(m.group(2)) / 1e3)
    done.append(t)
gpu = []   # (time, utilisation %, memory MiB)
for line in open(f"{out}/gpu.csv", errors="replace"):
    f = [x.strip() for x in line.split(",")]
    if len(f) == 3 and f[1].endswith("%"):
        gpu.append((datetime.strptime(f[0].split(".")[0], "%Y/%m/%d %H:%M:%S").timestamp(),
                    float(f[1].rstrip(" %")), float(f[2].rstrip(" MiB"))))
lo = max((t[0] for t in done if t), default=None)    # every process past its first draw
hi = min((t[-1] for t in done if t), default=None)   # before the first process finishes
mean = lambda v: sum(v) / len(v) if v else float("nan")
steady = [u for (t, u, _) in gpu if lo is not None and lo <= t <= hi]
n = sum(len(t) for t in done)
print(f"Stacked OXtal run, mode {mode}, {procs} processes, wall {wall} s, {n} draws.")
print(f"GPU utilisation (nvidia-smi, every 10 s): mean over the whole run {mean([u for _, u, _ in gpu]):.0f}% "
      f"({len(gpu)} samples); mean while all processes were drawing {mean(steady):.0f}% ({len(steady)} samples); "
      f"peak GPU memory {max((m for *_, m in gpu), default=0):.0f} MiB. Reference: one process alone averaged "
      f"36-41% on the Dec 16 panel; the cluster cancels jobs below ~54% over 2 h.")
print(f"Seconds per draw: one row per process, median gap between successive finished draws; the last row is the "
      f"whole task, wall / draws. Reference: one process alone took 8.3-10.3 s per draw (Dec 16 panel, A100).")
print(f"{'process':>8s} {'draws':>6s} {'s per draw':>11s}")
for j, t in enumerate(done):
    gaps = [b - a for a, b in zip(t, t[1:])]
    print(f"{j:8d} {len(t):6d} {statistics.median(gaps) if gaps else float('nan'):11.1f}")
print(f"{'task':>8s} {n:6d} {wall / max(n, 1):11.1f}")
PY
    for (( j = 0; j < PROCS; j++ )); do   # one inference.log, as for a single process
        echo "### process $j of ${PROCS}: seeds ${LO[$j]}..${HI[$j]}, exit ${RCS[$j]}"; cat ${OUT}/inference_s$j.log
    done > ${OUT}/inference.log && rm -f ${OUT}/inference_s*.log
fi
echo "inference status=${RC} wall=${WALL} s"
tail -n 25 ${OUT}/inference.log

SMILES_DIR=${SMILES_DIR} ${PY} - ${OUT} ${N_SEEDS} ${COUNT} ${WALL} ${MOLS} <<'PY' | tee ${OUT}/check.txt
import glob, os, sys
import numpy as np
from biotite.structure.io import pdbx
from rdkit import Chem
out, n_seeds, count, wall = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
panel = {"dihixl": "O1N=CC2ON=CC12", "dunven": "O=C1CC(=O)NN1", "fowbau": "O=C1OC(=O)C2CC12",
         "lijfug": "O=C1CCCC(=O)O1", "mexcup": "C=C1CC(=O)OC1=O", "xdhurc": "O=C1CONC(=O)N1"}
size_note = "these 7-8 heavy-atom molecules"
if os.environ.get("SMILES_DIR"):   # PANEL=small: the same SMILES the panel.json step read
    panel = {n: open(os.path.join(os.environ["SMILES_DIR"], n, "smiles.txt")).read().split()[0]
             for n in sys.argv[5].split(",")}
    size_note = "small (2-8 heavy-atom) molecules"
panel = {k: v for k, v in panel.items() if k in sys.argv[5].split(",")}
rows, ok_all, n_files = [], True, 0
for name, smi in panel.items():
    heavy = Chem.MolFromSmiles(smi).GetNumHeavyAtoms()
    files = sorted(f for f in glob.glob(f"{out}/cifs/{name}_seed*_sample_*.cif") if "_wounresol" not in f)
    n_files += len(files)
    good, cell, nn = 0, 0, []
    for f in files:
        cif = pdbx.CIFFile.read(f)
        block = cif.block
        cell += "cell" in block
        arr = pdbx.get_structure(cif, model=1)
        chains = np.unique(arr.chain_id)
        good += (arr.array_length() == count * heavy and len(chains) == count and not (arr.element == "H").any())
        cen = np.stack([arr.coord[arr.chain_id == c].mean(0) for c in chains])
        d = np.linalg.norm(cen[:, None] - cen[None], axis=-1) + np.eye(len(cen)) * 1e9
        nn.append(np.median(d.min(1)))
    err = os.path.exists(f"{out}/ERR/{name}.txt")
    ok = len(files) == n_seeds and good == n_seeds and not err
    ok_all &= ok
    rows.append((name, heavy, len(files), good, cell, f"{np.median(nn):.2f}" if nn else "-", "yes" if err else "no"))
print(("PASS" if ok_all else "FAIL") + f": {n_files} clusters written of {n_seeds * len(panel)} expected; "
      f"inference wall {wall} s ({wall / max(n_files, 1):.1f} s per cluster incl. model load)")
print(f"Clusters per panel molecule ({n_seeds} seeds x 1 sample, {count} copies each). 'complete' = heavy atoms = "
      f"{count} x molecule heavy atoms, {count} chains, no H. 'with cell' counts files carrying a _cell block (expected 0). "
      f"'NN centroid' = median over clusters of the median nearest-neighbour molecule-centroid distance; a packed "
      f"cluster of {size_note} should sit near 4-7 A, far above that means an exploded cluster.")
print(f"{'molecule':10s} {'heavy atoms/mol':>16s} {'clusters found':>15s} {'complete':>9s} {'with cell':>10s} "
      f"{'NN centroid (A)':>16s} {'ERR file':>9s}")
for r in rows:
    print(f"{r[0]:10s} {r[1]:16d} {r[2]:15d} {r[3]:9d} {r[4]:10d} {r[5]:>16s} {r[6]:>9s}")
sys.exit(0 if ok_all else 1)
PY
CHECK=${PIPESTATUS[0]}
echo "end=$(date -Is) inference=${RC} check=${CHECK}"
[ ${RC} -eq 0 ] && [ ${CHECK} -eq 0 ]
