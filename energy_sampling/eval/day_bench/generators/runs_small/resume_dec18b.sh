# Restart after the 2026-12-18 17:47 machine crash, ONE worker only (owner, 2026-12-18): pass 1 finishes the three
# molecules left (pinxal and wehyak need their score + calibration again; gesnib never started), then Clari-M and
# Clari-H over all 38 molecules. Final scoring and reports are rerun_fixes.sh's job.
export PATH=/usr/bin:/mingw64/bin:$PATH
source "$(dirname "$0")/env.sh"
exec >> $P/worker_v2_0.log 2>&1
W=eval/day_bench/generators/runs_small/worker_v2.sh
stamp "resume after crash: one worker"
MOLS="pinxal wehyak gesnib" NW=1 PASSES=1 bash $W 0
NW=1 PASSES="2 3" bash $W 0
stamp "resume worker 0 done (single worker)"
