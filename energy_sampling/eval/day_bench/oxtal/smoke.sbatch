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
#   sbatch --array=0-37%8 --time=03:00:00 --job-name=oxtal_small --export=ALL,PANEL=small,N_SEEDS=500 energy_sampling/eval/day_bench/oxtal/smoke.sbatch
#                                                                                (small set: the 38 molecules of
#   panel/small_inputs/molecules.txt, array index = line - 1, SMILES from <mol>/smiles.txt, OUT default small_dec17/<mol>)
# DRY=1 (with PANEL=small) writes panel.json for the selected molecule(s), prints the inference command and stops: no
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
T0=$(date +%s)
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
WALL=$(( $(date +%s) - T0 ))
kill ${SMI} 2>/dev/null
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
