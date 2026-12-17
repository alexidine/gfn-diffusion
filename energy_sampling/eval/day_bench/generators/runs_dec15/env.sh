# shared settings for the overnight queue (2026-12-15)
cd /c/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling
export PYTHONPATH="C:/Users/mikem/Projects/mxt_gfn/mxtaltools;C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion;."
PY=/c/Users/mikem/venvs/csd_mxt_gfn/Scripts/python.exe
CLARI=/c/Users/mikem/venvs/clari_cpu/Scripts/clari.exe
MCFPY=/c/Users/mikem/venvs/molcrystalflow/Scripts/python.exe
MCFDIR=/c/Users/mikem/Projects/mxt_gfn/external_generators/MolCrystalFlow/csp-pipeline
MCFCKPT=C:/Users/mikem/Projects/mxt_gfn/external_generators/molcrystalflow_ckpt/model-checkpoints/omc25-mcf/best.ckpt
P=artifacts/generator_scouting_oct19/pilot_dec15
ROOT=C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling
CK=D:/crystal_datasets/cluster_pull_dec15/exp6_dec11_long_f30_exp6-store_train_framefix-T2.5-a858dc_step230000.pt
CFG=configs/exp6_dec11/long_f30.yaml
MOLS="mexcup lijfug dihixl dunven xdhurc fowbau"
G=2,14,19,61
REFINE="--depths 0,10,30,100,300,500 --energy exp6_tuned --f_tol 1.93"
stamp() { echo "[$(date '+%H:%M:%S')] $*"; }
# wait for a file, at most MAX seconds (every wait here is bounded: the queue never hangs on a step that died)
wait_for() { local f=$1 max=$2 t=0; while [ ! -e "$f" ] && [ $t -lt $max ]; do sleep 60; t=$((t + 60)); done; [ -e "$f" ]; }
