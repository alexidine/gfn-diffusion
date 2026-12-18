#!/bin/bash
# Resume of the small-tier CPU run after its three worker.sh shells died with the app (Thu 17 Dec ~13:50).
# Two workers (owner cap 3 processes incl. other sessions; one slot is in use elsewhere). Worker K:
#   1. pass 1 (reference, random search, ours, PackFlow, refines, score + calibration) on the molecules whose pass 1
#      did not finish: K=0 jedvet pymdon pinxal gesnib, K=1 tetzol yapmei wehyak;
#   2. passes 2 and 3 (Clari-M, then Clari-H, each followed by its refine) on every other molecule of the frozen 38.
# The final score and reports are not run here: rerun_fixes.sh does them after the fixes (isotonic calibration refit,
# PackFlow refit, cychex/trizin rerun). Launched detached, so closing the app does not stop it.
# usage: bash resume_dec18.sh K      log: $P/worker_v2_K.log
export PATH=/usr/bin:/mingw64/bin:$PATH
K=$1
source "$(dirname "$0")/env.sh"
exec >> $P/worker_v2_$K.log 2>&1
W=eval/day_bench/generators/runs_small/worker_v2.sh
MOLS="jedvet tetzol pymdon yapmei pinxal wehyak gesnib" NW=2 PASSES=1 bash $W $K
NW=2 PASSES="2 3" bash $W $K
stamp "resume worker $K done"
