#!/bin/bash
# exp6cal_nov30: the three stages, chained (run from this directory on the login node).
#   data  manifest_data.txt: per molecule (104 fit + 104 held-out) the exp-6 search, the MACE-CSP relaxation of its
#         low exp-6 minima, its frames and labels; N_DATA A100s x 4 workers
#   fit   merge the frames, fit exp-6 to MACE-CSP, baseline errors on the held-out frames; after data (afterany: a
#         failed molecule is left out of the merge and listed in the fit log)
#   eval  manifest_eval.txt: round trips of the 104 held-out molecules and the 50 known crystals; after fit (afterok)
# Every item is resumable, so rerunning this script redoes only what has no output.
set -e
cd "$(dirname "$0")"
N_DATA=${N_DATA:-4}
N_EVAL=${N_EVAL:-4}
mkdir -p joblogs
D=$(sbatch --parsable --array=0-$((N_DATA - 1)) --export=ALL,MANIFEST=manifest_data.txt,N_ARRAY=${N_DATA} run_items.sbatch)
F=$(sbatch --parsable --dependency=afterany:${D} fit.sbatch)
E=$(sbatch --parsable --array=0-$((N_EVAL - 1)) --dependency=afterok:${F} --export=ALL,MANIFEST=manifest_eval.txt,N_ARRAY=${N_EVAL} --time=06:00:00 run_items.sbatch)
echo "data ${D}  fit ${F}  eval ${E}"
