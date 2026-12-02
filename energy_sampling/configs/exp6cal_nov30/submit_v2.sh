#!/bin/bash
# exp6cal_nov30 v2 (2026-12-02), chained (run from this directory on the login node). Needs MXtalTools with
# minima._tie_lattice (run_items.sbatch checks) and the data folder's settings.json at v2 (tuned tuned_v2.json,
# eval_tag _v2, fit w_min 5).
#   data  manifest_data_v2.txt: the 44 molecules whose MACE-CSP relaxation stored no minimum (tetragonal, trigonal,
#         hexagonal groups); each empty relaxation is set aside and redone, with its frames and labels
#   fit   merge, fit with the minimum term (writes tuned_v2.json), baseline errors on the held-out frames
#   eval  manifest_eval.txt under eval_tag _v2: 104 held-out round trips and 50 known crystals, fresh runs
set -e
cd "$(dirname "$0")"
N_DATA=${N_DATA:-2}
N_EVAL=${N_EVAL:-4}
mkdir -p joblogs
D=$(sbatch --parsable --array=0-$((N_DATA - 1)) --time=04:00:00 --export=ALL,MANIFEST=manifest_data_v2.txt,N_ARRAY=${N_DATA} run_items.sbatch)
F=$(sbatch --parsable --dependency=afterany:${D} fit.sbatch)
E=$(sbatch --parsable --array=0-$((N_EVAL - 1)) --dependency=afterok:${F} --export=ALL,MANIFEST=manifest_eval.txt,N_ARRAY=${N_EVAL} --time=08:00:00 run_items.sbatch)
echo "data ${D}  fit ${F}  eval ${E}"
