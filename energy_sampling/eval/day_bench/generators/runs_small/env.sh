# shared settings for the small-tier benchmark run (2026-12-16; owner: small tier only, semi-random set, CPU first)
cd /c/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling
export PYTHONPATH="C:/Users/mikem/Projects/mxt_gfn/mxtaltools;C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion;."
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3     # CPU only: the local GPU is reserved
PY=/c/Users/mikem/venvs/csd_mxt_gfn/Scripts/python.exe
CLARI=/c/Users/mikem/venvs/clari_cpu/Scripts/clari.exe
PF=/c/Users/mikem/venvs/packflow/Scripts/packflow.exe
PFM=C:/Users/mikem/Projects/mxt_gfn/external_generators/packflow_ckpt/packflow-pa/best_model.pt
P=artifacts/generator_scouting_oct19/small_dec17
SET=eval/day_bench/panel/small_random_set.csv   # frozen molecule list; sha256 in small_random_set.sha256
FITDMA=D:/crystal_datasets/day1000_fitdma/FIT-DMA_Landscapes
DML=C:/Users/mikem/Downloads/Delta-ML_Corr_Landscapes.zip
CK=D:/crystal_datasets/cluster_pull_dec15/exp6_dec11_long_f30_exp6-store_train_framefix-T2.5-a858dc_step230000.pt
CFG=configs/exp6_dec11/long_f30.yaml
G=2,14,19,61
REFINE="--depths 0,10,30,100,300,500 --energy exp6_tuned --f_tol 1.93 --device cpu"
MOLS=${MOLS:-$(tail -n +2 $SET | cut -d, -f1 | tr '\n' ' ')}  # MOLS=... in the environment overrides (a rerun of a few)
stamp() { echo "[$(date '+%a %H:%M:%S')] $*"; }
