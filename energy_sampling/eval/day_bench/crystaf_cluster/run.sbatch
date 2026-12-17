#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=crystaf_smoke
#SBATCH --output=/scratch/mk8347/logs/%x-%j.out

# CrystAF-UMA raw draws for the day_bench small tier (38 molecules; prepared 2026-12-17). Generation only: the draws go
# back to the PC by Globus and are collected, relaxed and scored there. Per molecule this is the local crystaf.sh
# sampling loop exactly: for Z (molecules per P1 cell) in 2, 4, 8, generators/crystaf_run.py on <mol>/clari_<Z>.json
# with --device cuda --batch-size 50 --seed Z*1000 --mem-frac 0.3 (NFE 32, interval flow-map sampler, power schedule,
# rho 1, EMA, FP32, no correctors: the driver's defaults), 142/328/30 draws = 500 per molecule.
# Needs setup.sh to have finished (setup.done).
#   sbatch run.sbatch                     smoke: the first molecule of molecules.txt, into OUT=.../crystaf/smoke_dec17
#   sbatch --array=0-3%8 run.sbatch       panel: task i runs molecules i*PER_TASK .. i*PER_TASK+PER_TASK-1 (PER_TASK 10)
#   DRY=1 bash run.sbatch                 print the commands for one molecule (the smoke's, or task SLURM_ARRAY_TASK_ID's
#                                         first); runs nothing, checks are reported instead of enforced
# Outputs, per molecule, in OUT/<mol>/ (the local pilot layout):
#   p1gen/clari_{2,4,8}.json, z_plan.json, smiles.txt   copies of the inputs the draws were made from
#   p1gen/raw_crystaf/z{2,4,8}/{cifs/sample_*.cif, predictions.parquet, config.json}   Clari's own export
#   logs/crystaf_z{2,4,8}.log, logs/status.txt          driver log per Z; exit code per Z
#   check.txt                                           first line PASS or FAIL, then a labelled table
# OUT/gpu_<job>_<task>.csv: GPU utilisation and memory every 10 s; the log ends with their mean. A molecule whose check.txt says PASS is not rerun;
# an unfinished earlier output is moved aside to <mol>.stale_<epoch>. The job exits 0 only if every molecule passes.
module purge 2>/dev/null

DRY=${DRY:-0}
BASE=${BASE:-/scratch/mk8347/projects/gfn_cond/crystaf}
GEN=${GEN:-/scratch/mk8347/data/day_bench_gen/crystaf}
REPO=${REPO:-/scratch/mk8347/projects/gfn_cond/gfn-diffusion}
KIT=${REPO}/energy_sampling/eval/day_bench/crystaf_cluster
INPUTS=${INPUTS:-${REPO}/energy_sampling/eval/day_bench/panel/small_inputs}
SET=${REPO}/energy_sampling/eval/day_bench/panel/small_random_set.csv
DATA=/scratch/mk8347/data/crystal_datasets/day_bench/crystaf
PY=${BASE}/venv/bin/python
CKPT_CLARI=${GEN}/ckpt/clari-med.ckpt                             # exported as CLARI_MED_CKPT below, after the
CKPT_CRYSTAF=${GEN}/ckpt/crystaf-uma-rl-seed929-epoch6.pt          # CRYSTAF_*/MEANFLOW_* clear (it would wipe CRYSTAF_CKPT)
PER_TASK=${PER_TASK:-10}   # molecules per array task (~1-2 min of GPU each); 38 molecules -> --array=0-3
N_EXPECT=38                # the frozen small tier (small_random_set.csv, sha256 7d7c81a0)
Z_TIMEOUT=1800             # seconds per driver call (local: ~30-60 s per call incl. model load); bounds a hang
FAILS=0

die() { if [ "${DRY}" = 1 ]; then echo "DRY: would stop here: $*"; else echo "FATAL: $*"; exit 1; fi; }
run() { if [ "${DRY}" = 1 ]; then echo "+ $*"; else "$@"; fi; }

# molecule list: molecules.txt, one refcode per line, must equal the frozen set's refcodes
mapfile -t ALL < <(tr -d '\r' < ${INPUTS}/molecules.txt 2>/dev/null | grep -v '^[[:space:]]*$')
[ ${#ALL[@]} -eq ${N_EXPECT} ] || die "${INPUTS}/molecules.txt lists ${#ALL[@]} molecules, expected ${N_EXPECT}"
SETMOLS=$(tail -n +2 ${SET} 2>/dev/null | tr -d '\r' | cut -d, -f1 | sort | tr '\n' ' ')
[ "$(printf '%s\n' "${ALL[@]}" | sort | tr '\n' ' ')" = "${SETMOLS}" ] || die "molecules.txt differs from ${SET}"
for m in "${ALL[@]}"; do
    for f in clari_2.json clari_4.json clari_8.json z_plan.json smiles.txt; do
        [ -s ${INPUTS}/${m}/${f} ] || die "input ${INPUTS}/${m}/${f} missing"
    done
done

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    OUT=${OUT:-${DATA}/small_dec17}
    MOLS=("${ALL[@]:$(( SLURM_ARRAY_TASK_ID * PER_TASK )):${PER_TASK}}")
    [ ${#MOLS[@]} -gt 0 ] || die "array task ${SLURM_ARRAY_TASK_ID} has no molecule (PER_TASK ${PER_TASK})"
    TAG=${SLURM_ARRAY_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID}
else
    OUT=${OUT:-${DATA}/smoke_dec17}
    MOLS=(${MOLS:-${ALL[0]}})
    TAG=${SLURM_JOB_ID:-x}_smoke
fi
[ "${DRY}" = 1 ] && MOLS=("${MOLS[0]}")

[ -f ${BASE}/setup.done ] || die "${BASE}/setup.done missing -- run setup.sh first"
for f in ${CKPT_CLARI} ${CKPT_CRYSTAF} ${KIT}/crystaf_run_linux.py ${REPO}/energy_sampling/eval/day_bench/generators/crystaf_run.py; do
    [ -f ${f} ] || die "${f} missing"
done

unset PYTHONPATH PYTHONHOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE LAYERNORM_TYPE
for v in $(env | grep -o '^\(CRYSTAF\|MEANFLOW\)_[A-Z_]*'); do unset ${v}; done   # driver sets MEANFLOW_*; rho via setdefault
export CLARI_MED_CKPT=${CKPT_CLARI} CRYSTAF_CKPT=${CKPT_CRYSTAF}   # read by crystaf_run_linux.py; set after the clear
export HF_HOME=${BASE}/hf_home HF_HUB_OFFLINE=1   # checkpoints are passed as paths; nothing is fetched
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2        # as crystaf.sh
export WANDB_MODE=disabled

echo "host $(hostname)  task ${TAG}  molecules ${MOLS[*]}  OUT ${OUT}  start $(date -Is)"
if [ "${DRY}" != 1 ]; then
    { nvidia-smi -L; nvidia-smi --query-gpu=driver_version,memory.total --format=csv,noheader; } 2>&1
    mkdir -p ${OUT}
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 > ${OUT}/gpu_${TAG}.csv 2>&1 &
    SMI=$!
fi

for m in "${MOLS[@]}"; do
    D=${OUT}/${m}
    if grep -q '^PASS' ${D}/check.txt 2>/dev/null; then echo "${m}: passed before (${D}/check.txt), skipped"; continue; fi
    [ -e ${D} ] && { echo "${m}: moving an unfinished earlier output aside"; run mv ${D} ${D}.stale_$(date +%s); }
    run mkdir -p ${D}/logs ${D}/p1gen
    run cp ${INPUTS}/${m}/clari_2.json ${INPUTS}/${m}/clari_4.json ${INPUTS}/${m}/clari_8.json \
        ${INPUTS}/${m}/z_plan.json ${INPUTS}/${m}/smiles.txt ${D}/p1gen/
    T0=$(date +%s)
    for z in 2 4 8; do
        if [ "${DRY}" = 1 ]; then
            echo "+ (cd ${D}/logs && timeout ${Z_TIMEOUT} ${PY} -u ${KIT}/crystaf_run_linux.py ${D}/p1gen/clari_${z}.json" \
                 "${D}/p1gen/raw_crystaf/z${z} --device cuda --batch-size 50 --seed $(( z * 1000 )) --mem-frac 0.3)" \
                 "> ${D}/logs/crystaf_z${z}.log 2>&1"
            continue
        fi
        ( cd ${D}/logs && timeout ${Z_TIMEOUT} ${PY} -u ${KIT}/crystaf_run_linux.py ${D}/p1gen/clari_${z}.json \
            ${D}/p1gen/raw_crystaf/z${z} --device cuda --batch-size 50 --seed $(( z * 1000 )) --mem-frac 0.3 ) \
            > ${D}/logs/crystaf_z${z}.log 2>&1
        echo "z${z} $?" >> ${D}/logs/status.txt
    done
    WALL=$(( $(date +%s) - T0 ))
    [ "${DRY}" = 1 ] && { echo "+ (check.txt for ${m}: see the python block below)"; continue; }

    ${PY} - ${D} ${WALL} ${CKPT_CLARI} <<'PY' > ${D}/check.txt
import glob, json, os, re, sys
import gemmi
import numpy as np
import polars as pl
from rdkit import Chem
d, wall, model = sys.argv[1], int(sys.argv[2]), sys.argv[3]
status = dict(l.split() for l in open(f"{d}/logs/status.txt")) if os.path.exists(f"{d}/logs/status.txt") else {}
smiles = open(f"{d}/p1gen/smiles.txt").read().strip()
mol = Chem.MolFromSmiles(smiles, sanitize=False)   # Clari's own parse (chem/crystal.py Crystal.from_smiles, add_hs=True)
mol.UpdatePropertyCache(strict=False)
n_mol = Chem.AddHs(mol).GetNumAtoms()
rows, ok_all, total = [], True, 0
for z in (2, 4, 8):
    req = json.load(open(f"{d}/p1gen/clari_{z}.json"))["requests"][0]
    raw = f"{d}/p1gen/raw_crystaf/z{z}"
    cifs = sorted(glob.glob(f"{raw}/cifs/*.cif"))
    good, vols = 0, []
    for f in cifs:
        try:
            b = gemmi.cif.read(f).sole_block()
            n = len(b.find_values("_atom_site_label"))
            cell = gemmi.UnitCell(*[float(b.find_value(f"_cell_{k}")) for k in
                                    ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")])
            good += n == z * n_mol
            vols.append(cell.volume / z)
        except Exception:
            pass
    try:
        n_pq = pl.read_parquet(f"{raw}/predictions.parquet").height
    except Exception:
        n_pq = -1
    try:
        c = json.load(open(f"{raw}/config.json"))
        cfg = (c["n_steps"] == 32 and c["use_ema"] is True and c["use_bf16"] is False and c["batch_size"] == 50
               and c["device"] == "cuda" and c["model"] == model)
    except Exception:
        cfg = False
    log = open(f"{d}/logs/crystaf_z{z}.log", errors="replace").read() if os.path.exists(f"{d}/logs/crystaf_z{z}.log") else ""
    student = bool(re.search(r"\[crystaf\] student loaded: .* steps=32 rho=1 ema=True", log))
    w = re.search(r"total wall ([0-9.]+) s", log)
    rc = status.get(f"z{z}", "none")
    ok = (rc == "0" and req["copies"] == z and len(cifs) == req["samples"] == good == n_pq and cfg and student)
    ok_all &= ok
    total += len(cifs)
    rows.append((f"z{z}", rc, req["samples"], len(cifs), good, n_pq, "yes" if cfg else "NO", "yes" if student else "NO",
                 f"{np.median(vols):.1f}" if vols else "-", w.group(1) if w else "-"))
name = os.path.basename(d.rstrip("/"))
print(("PASS" if ok_all else "FAIL") + f" {name}: {total} draws written of 500 expected; {smiles}, {n_mol} atoms per molecule with H; "
      f"molecule wall {wall} s")
print(f"CrystAF-UMA draws for {name} on one A100, by molecules per P1 cell (Z); one driver call per row, seed 1000 Z. "
      f"'complete' = CIFs holding Z x {n_mol} atoms; 'config ok' = Clari's config.json has n_steps 32, EMA on, bf16 off, "
      f"batch 50, cuda, the transferred clari-med.ckpt; 'student' = the log shows the CrystAF student swapped in at "
      f"steps 32, rho 1, EMA. Volume per molecule is a sanity read only (no pass threshold); compare across Z and "
      f"with the local pilot's draws. PASS needs exit 0 and requested = CIFs = complete = parquet rows on every row.")
print(f"{'Z':3s} {'exit':>5s} {'requested':>10s} {'CIFs':>6s} {'complete':>9s} {'parquet rows':>13s} {'config ok':>10s} "
      f"{'student':>8s} {'median vol/molecule (A^3)':>26s} {'driver wall (s)':>16s}")
for r in rows:
    print(f"{r[0]:3s} {r[1]:>5s} {r[2]:10d} {r[3]:6d} {r[4]:9d} {r[5]:13d} {r[6]:>10s} {r[7]:>8s} {r[8]:>26s} {r[9]:>16s}")
sys.exit(0 if ok_all else 1)
PY
    CHECK=$?
    head -n 1 ${D}/check.txt
    [ ${CHECK} -eq 0 ] || FAILS=$(( FAILS + 1 ))
done

if [ -n "${SMI:-}" ]; then   # mean of the 10 s samples; the scheduler judges a trailing ~2 h average (task is shorter)
    kill ${SMI} 2>/dev/null
    awk -F', *' 'NR > 1 && $2 ~ /^[0-9]/ {s += $2 + 0; n++}
        END {if (n) printf "GPU utilisation over the task: mean %.0f %% from %d samples every 10 s (%s)\n", s / n, n, FILENAME;
             else print "GPU utilisation over the task: no samples in " FILENAME}' ${OUT}/gpu_${TAG}.csv
fi
echo "end $(date -Is): ${#MOLS[@]} molecules, ${FAILS} failed"
[ "${DRY}" = 1 ] || [ ${FAILS} -eq 0 ]
