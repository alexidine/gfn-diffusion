# Clari-M draws and relaxation over all 38 molecules, ONE worker (owner, 2026-12-19: CPU work may resume). No scoring
# here: each new sampler is appended to score_all.npz later (protocol_score --append), not a full rescore.
export PATH=/usr/bin:/mingw64/bin:$PATH
source "$(dirname "$0")/env.sh"
exec >> $P/worker_v2_0.log 2>&1
W=eval/day_bench/generators/runs_small/worker_v2.sh
stamp "clari-m dec19: one worker, pass 2 only"
NW=1 PASSES=2 bash $W 0
stamp "clari-m dec19 done"
