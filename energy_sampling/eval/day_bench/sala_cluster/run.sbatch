#!/bin/bash
#SBATCH --time=01:40:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=12
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=sala_small
#SBATCH --output=/scratch/mk8347/logs/%x-%j.out

# SALA raw draws for the day_bench small tier (dec17), generation only. One array task runs K molecules (default 5) AT
# ONCE on its single A100, one chain of processes per molecule, because a single SALA process (one draw per forward
# pass) leaves the GPU mostly idle and Torch cancels jobs whose GPU utilisation stays low. Per molecule the chain is the
# local runs_dec15/gpu2.sh SALA loop, unchanged: space groups P-1 / P2_1/c / P2_1 2_1 2_1 / Pbca with 101 / 248 / 119 / 32
# draws (CSD weights), seed = 1000 x space-group number, Flow-2M 24 steps, Z' = 1, one sala_run.py process per space
# group, in that order. Sharing the GPU changes no sampler input, so the draws are the same distribution as one at a
# time. Each process caps its own GPU memory at VRAM_GB (default 6 GB; measured peak 2.9 GB). The GPU is shared through
# MPS when the MPS daemon starts inside the job without root, else by plain concurrent processes (logged either way).
# Fitting the conformer, relaxing and scoring happen locally after the Globus pull. Needs setup.sh (setup.done).
#   sbatch --export=ALL,SMOKE=1 --time=00:20:00 --job-name=sala_smoke run.sbatch
#        smoke: the first 2 molecules of molecules.txt at once (K_SMOKE), 16 draws per space group (N_SMOKE),
#        into .../sala/smoke_dec17/<mol>; it measures concurrency and GPU utilisation
#   sbatch --array=0-$(( (N + 4) / 5 - 1 ))%8 run.sbatch      panel, N = molecules in molecules.txt (38 -> 0-7):
#        task i runs molecules i, i+T, i+2T, ... (0-based lines of molecules.txt, T = ceil(N / K) = number of tasks)
#   MOL=<refcode>[,<refcode>...] sbatch --export=ALL run.sbatch      named molecules at once (a rerun), no array
#   DRY=1 [SMOKE=1] [MOL=...] [SLURM_ARRAY_TASK_ID=i] [K=k] [REPO=<checkout>] bash run.sbatch
#        prints the task's molecules and their concurrent commands and exits; touches nothing (works off the cluster)
# Output per molecule (OUT = .../sala/small_dec17/<mol>), the local raw layout that conformer_fit reads:
#   p1gen/raw_sala/sg<g>/{generated/smiles_target/sample_###.cif, generated_results.pt, input.json, manifest.json,
#   summary.json}; logs/sala_sg<g>.log (one per space group, as locally), logs/sala_task.log (this molecule's chain),
#   logs/sala_sg_status.txt (space group, exit, wall s), check.txt (first line PASS or FAIL). A molecule whose check.txt
#   says PASS is not rerun. A space group with its full CIF count and a summary.json is kept on a rerun; any other
#   existing space-group folder is moved to OUT/stale/ (outside p1gen, so conformer_fit's recursive CIF glob never sees
#   it) and regenerated.
# Output per task (.../sala/<small_dec17|smoke_dec17>/tasks/<tag>/): task.log (this script; ends with the mean GPU
#   utilisation and each molecule's verdict), gpu.csv (utilisation and memory every 30 s).
# Termination: every sala_run.py call runs under `timeout` (60 s + 10 s per draw, 4x the local 2.4 s per draw), the MPS
#   probe and shutdown are under `timeout`, and the job's --time bounds the rest; the chain sum is 87 min < 100 min.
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
VRAM_GB=${VRAM_GB:-6}          # per-process GPU memory cap (torch caching allocator), read by sala_run.py
if [ "${SMOKE:-0}" = 1 ]; then
    OUTROOT=${ROOT}/smoke_dec17; N_SMOKE=${N_SMOKE:-48}; K=${K_SMOKE:-5}
    PLAN="2:${N_SMOKE} 14:${N_SMOKE} 19:${N_SMOKE} 61:${N_SMOKE}"
    IDX=0
else
    OUTROOT=${ROOT}/small_dec17; K=${K:-5}
    PLAN="2:101 14:248 19:119 61:32"     # space group : draws, from runs_dec15/gpu2.sh
    IDX=${SLURM_ARRAY_TASK_ID:-}
fi
[[ "${K}" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: K=${K} is not a positive integer"; exit 1; }

# The molecules of this task. molecules.txt lines with a letter or digit, CR and blanks stripped (the README's array
# range counts the same lines).
if [ -n "${MOL:-}" ]; then
    MOLS=$(echo "${MOL}" | tr ',' ' '); TAG=mol_${SLURM_JOB_ID:-$$}
else
    [ -f ${INPUTS}/molecules.txt ] || { echo "FATAL: ${INPUTS}/molecules.txt missing (git pull?)"; exit 1; }
    mapfile -t ALL < <(grep '[[:alnum:]]' ${INPUTS}/molecules.txt | tr -d '\r[:blank:]')
    N=${#ALL[@]}
    if [ "${SMOKE:-0}" = 1 ]; then
        MOLS="${ALL[*]:0:K}"; TAG=smoke_${SLURM_JOB_ID:-$$}
    else
        [ -n "${IDX}" ] || { echo "FATAL: not an array task; submit with --array or set MOL=<refcode>"; exit 1; }
        T=$(( (N + K - 1) / K ))
        [ "${IDX}" -lt "${T}" ] || { echo "FATAL: task ${IDX} out of range: ${N} molecules / K=${K} -> tasks 0-$((T - 1))"; exit 1; }
        if [ -n "${SLURM_ARRAY_TASK_MAX:-}" ] && [ "${SLURM_ARRAY_TASK_MAX}" -ne $((T - 1)) ]; then
            echo "WARNING: array max ${SLURM_ARRAY_TASK_MAX} != $((T - 1)) (${N} molecules, K=${K}); molecules may be missed"
        fi
        MOLS=""; for (( j = IDX; j < N; j += T )); do MOLS="${MOLS} ${ALL[j]}"; done
        TAG=task${IDX}_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-$$}}
    fi
fi
MOLS=$(echo ${MOLS})
[ -n "${MOLS}" ] || { echo "FATAL: no molecules for this task"; exit 1; }
TDIR=${OUTROOT}/tasks/${TAG}

if [ "${DRY:-0}" = 1 ]; then
    echo "# DRY: task ${IDX:-none}, smoke=${SMOKE:-0}, K=${K}, molecules (run at once): ${MOLS}"
    echo "# checks: ${BASE}/setup.done; ${CLONE} at ${SALA_COMMIT}, tracked files clean (core.autocrlf=true);"
    echo "#         ${CKPT} is ${CKPT_BYTES} bytes; a molecule is skipped if its check.txt starts with PASS"
    echo "# task files: ${TDIR}/{task.log,gpu.csv}; GPU sharing: MPS if it starts, else plain concurrent processes"
    echo "export PYTHONPATH=${CLONE} HF_HUB_OFFLINE=1 WANDB_MODE=disabled TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 SALA_VRAM_GB=${VRAM_GB}"
    for m in ${MOLS}; do
        SMIF=${INPUTS}/${m}/smiles.txt; OUT=${OUTROOT}/${m}; R=${OUT}/p1gen/raw_sala
        SMI=$( [ -f ${SMIF} ] && head -n 1 ${SMIF} | tr -d '\r' || echo "<line 1 of ${SMIF}>" )
        echo "# molecule ${m}: one background chain, these calls in order"
        echo "( "
        for gn in ${PLAN}; do
            g=${gn%:*}; n=${gn#*:}
            echo "  timeout -k 60 $((60 + 10 * n)) ${PY} -u ${KIT}/sala_run.py \"${SMI}\" ${g} ${n} $((g * 1000)) ${R}/sg${g} ${CKPT} > ${OUT}/logs/sala_sg${g}.log 2>&1"
        done
        echo ") &"
    done
    echo "wait"
    exit 0
fi

[ -f ${BASE}/setup.done ] || { echo "FATAL: ${BASE}/setup.done missing -- run setup.sh first"; exit 1; }
[ "$(git -C ${CLONE} rev-parse HEAD)" = "${SALA_COMMIT}" ] || { echo "FATAL: ${CLONE} is not at ${SALA_COMMIT}"; exit 1; }
[ -z "$(git -c core.autocrlf=true -C ${CLONE} status --porcelain --untracked-files=no)" ] \
    || { echo "FATAL: tracked files in ${CLONE} differ from ${SALA_COMMIT}"; exit 1; }
[ "$(stat -c %s ${CKPT} 2>/dev/null)" = "${CKPT_BYTES}" ] || { echo "FATAL: ${CKPT} missing or not ${CKPT_BYTES} bytes"; exit 1; }
TODO=""
for m in ${MOLS}; do
    if grep -q '^PASS' ${OUTROOT}/${m}/check.txt 2>/dev/null; then
        echo "${m}: passed before (${OUTROOT}/${m}/check.txt); move it to rerun"; continue
    fi
    SMIF=${INPUTS}/${m}/smiles.txt
    [ -f ${SMIF} ] || { echo "FATAL: ${SMIF} missing (git pull?)"; exit 1; }
    [ -n "$(head -n 1 ${SMIF} | tr -d '\r')" ] || { echo "FATAL: ${SMIF} is empty"; exit 1; }
    TODO="${TODO} ${m}"
done
TODO=$(echo ${TODO})
[ -n "${TODO}" ] || { echo "every molecule of this task passed before"; exit 0; }

# One molecule's chain: the four space groups in order, then its check.txt. Runs in a background subshell.
run_mol() {
    local m=$1 OUT=${OUTROOT}/$1 R=${OUTROOT}/$1/p1gen/raw_sala SMI g n S T0 RC CHECK
    SMI=$(head -n 1 ${INPUTS}/${m}/smiles.txt | tr -d '\r')
    cd ${OUT}/logs   # any stray file a library writes lands beside the logs, never in the checkout
    echo "SALA ${SALA_COMMIT}  molecule ${m}  smiles ${SMI}  plan ${PLAN}  smoke=${SMOKE:-0}  start=$(date -Is)"
    echo "shares its GPU with: ${TODO} (task files ${TDIR})"
    for gn in ${PLAN}; do
        g=${gn%:*}; n=${gn#*:}; S=${R}/sg${g}
        if [ -f ${S}/summary.json ] && [ "$(ls ${S}/generated/smiles_target/*.cif 2>/dev/null | wc -l)" -eq ${n} ]; then
            echo "sg${g}: complete before, kept"; continue
        fi
        if [ -e ${S} ]; then
            mkdir -p ${OUT}/stale; mv ${S} ${OUT}/stale/sg${g}_$(date +%s); echo "sg${g}: unfinished earlier output moved to ${OUT}/stale"
        fi
        T0=$(date +%s)
        timeout -k 60 $((60 + 10 * n)) ${PY} -u ${KIT}/sala_run.py "${SMI}" ${g} ${n} $((g * 1000)) ${S} ${CKPT} \
            > ${OUT}/logs/sala_sg${g}.log 2>&1
        RC=$?
        echo "${g} ${RC} $(( $(date +%s) - T0 ))" >> ${OUT}/logs/sala_sg_status.txt
        echo "sg${g}: exit ${RC}, $(( $(date +%s) - T0 )) s, $(tail -n 1 ${OUT}/logs/sala_sg${g}.log)"
    done

    ${PY} - ${OUT} "${PLAN}" ${CKPT_SHA256} "${SMI}" ${m} <<'PY' | tee ${OUT}/check.txt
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
    return ${CHECK}
}

mkdir -p ${TDIR}
for m in ${TODO}; do mkdir -p ${OUTROOT}/${m}/logs ${OUTROOT}/${m}/p1gen/raw_sala; done
exec > >(tee -a ${TDIR}/task.log) 2>&1
unset PYTHONPATH PYTHONHOME HF_HOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE LAYERNORM_TYPE
export PYTHONPATH=${CLONE} HF_HUB_OFFLINE=1 WANDB_MODE=disabled TQDM_DISABLE=1   # checkpoint is local: no network
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2                                       # as gpu2.sh, per process
export SALA_VRAM_GB=${VRAM_GB}
cd ${TDIR}

{ hostname; nvidia-smi -L; nvidia-smi --query-gpu=driver_version,memory.total,compute_mode --format=csv,noheader; } 2>&1
echo "SALA ${SALA_COMMIT}  task ${TAG}  molecules ${TODO}  K=${K}  plan ${PLAN}  smoke=${SMOKE:-0}  start=$(date -Is)"

# GPU sharing. MPS: the control daemon is started as this user with its pipe and log directories under $TMPDIR, then a
# CUDA probe must succeed through it within 180 s; on any failure the daemon is stopped and the processes share the GPU
# plainly. A GPU in exclusive-process mode cannot be shared plainly: then the molecules run one after another.
MODE=plain
CMODE=$(nvidia-smi --query-gpu=compute_mode --format=csv,noheader 2>/dev/null | head -n 1)
MPSDIR=${TMPDIR:-/tmp}/mps_${SLURM_JOB_ID:-$$}
mps_quit() { echo quit | timeout 30 nvidia-cuda-mps-control >/dev/null 2>&1; }
if [ "${MPS:-1}" = 1 ] && command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    export CUDA_MPS_PIPE_DIRECTORY=${MPSDIR}/pipe CUDA_MPS_LOG_DIRECTORY=${MPSDIR}/log
    mkdir -p ${CUDA_MPS_PIPE_DIRECTORY} ${CUDA_MPS_LOG_DIRECTORY}
    if nvidia-cuda-mps-control -d >/dev/null 2>&1 \
       && timeout -k 10 180 ${PY} -c "import torch; torch.zeros(1, device='cuda'); torch.cuda.synchronize()" >/dev/null 2>&1; then
        MODE=mps
    else
        mps_quit
        unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    fi
fi
CONC=${K}
if [ ${MODE} = plain ] && [[ "${CMODE}" == Exclusive* ]]; then echo "FATAL: GPU in ${CMODE} mode and MPS did not start: stacked molecules cannot share it (serial would overrun --time)"; exit 1; fi
echo "GPU sharing: ${MODE} (compute mode ${CMODE:-unknown}; MPS=${MPS:-1}); molecules at once: $( [ ${CONC} = 1 ] && echo 1 || echo $(echo ${TODO} | wc -w) )"

echo "timestamp, utilization.gpu [%], memory.used [MiB]" > ${TDIR}/gpu.csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 >> ${TDIR}/gpu.csv 2>&1 &
SMIPID=$!
cleanup() { kill ${SMIPID} 2>/dev/null; [ ${MODE} = mps ] && mps_quit; }
trap cleanup EXIT

declare -A PID RCS
for m in ${TODO}; do
    run_mol ${m} >> ${OUTROOT}/${m}/logs/sala_task.log 2>&1 &
    PID[${m}]=$!
    echo "${m}: started (pid ${PID[${m}]}) $(date -Is)"
    if [ ${CONC} = 1 ]; then wait ${PID[${m}]}; RCS[${m}]=$?; fi
done
for m in ${TODO}; do
    [ -n "${RCS[${m}]:-}" ] || { wait ${PID[${m}]}; RCS[${m}]=$?; }
    echo "${m}: finished $(date -Is), check exit ${RCS[${m}]}"
done
kill ${SMIPID} 2>/dev/null

awk -F', *' 'NR > 1 && $2 ~ /^[0-9]+$/ { s += $2; c++; if ($3 > m) m = $3 }
    END { if (c) printf "GPU utilisation over the task: mean %.0f%% over %d samples (30 s apart); peak memory %d MiB\n", s / c, c, m;
          else print "GPU utilisation over the task: no samples in gpu.csv" }' ${TDIR}/gpu.csv
FAILED=0
for m in ${TODO}; do
    echo "${m}: $(head -n 1 ${OUTROOT}/${m}/check.txt 2>/dev/null || echo 'FAIL: no check.txt')"
    [ "${RCS[${m}]}" -eq 0 ] || FAILED=$((FAILED + 1))
done
echo "end=$(date -Is) sharing=${MODE} molecules=$(echo ${TODO} | wc -w) failed=${FAILED}"
[ ${FAILED} -eq 0 ]
