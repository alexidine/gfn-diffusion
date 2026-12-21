#!/bin/bash
# Every data product the 'clean' small-tier report reads (owner 2026-12-20: "what I would actually show a human
# collaborator"), regenerated from the live run $P into one snapshot folder $I. $P is read only: the overnight jobs keep
# appending samplers to it, so the snapshot is rerun once they finish. Steps, in order; each step's exit code is stamped
# and a failed step does not stop the later ones (a step that needs a failed step's output fails on its own, stamped):
#   1. interim_report.sh: per molecule a copy of score_all.npz and of the scored samplers' relaxation records, the
#      isotonic tolerance refit, protocol_report in both views; panel_summary and headline_stats      ($I/interim.log)
#   2. interim_dash: $I/dash/{headline, reach, scorecard, effort, energy, groups, ledger, molecules, samplers}.csv
#   3. coverage_cube: dash/cube.csv         4. kernel_coverage: dash/kernel.csv
#   5. landing: dash/landing.csv and dash/ingroup.csv (spglib on $P's relaxed structures, scores from the snapshot)
#   6. mode_size: dash/mode_size.csv and dash/mode_reach.csv
#   7. sg_moves: dash/sg_draws.csv, sg_hits.csv, sg_moves.csv (our draws; about 15 s per molecule)
#   8. zsg_levels: dash/zsg.csv (our model's learned group preferences, checkpoint $CKPT)
#   9. report_stats: dash/{stats, curves, scores, group_stats, group_weights}.csv (coverage score, W, energies)
#  10, 11. sg_all: dash/sg_all.csv (space group of every draw, raw and relaxed; continues from $I/sg_all/<mol>.csv: delete a
#      molecule's file only if its structures changed, new samplers are added)
#  12. recall: dash/{recall, recall_curves, recall_energy, calibration}.csv (the report's coverage measures)
#  13. landscape_map features per MOLS_MAP molecule, the snapshot's samplers only: $I/landscape/<mol>_map.npz (the
#      structure maps; the report reads nothing else under landscape/, so no landscape_map report step).
# By hand (CSD licence, about 16 min): eval.day_bench.near_misses, dash/compack_near_misses.csv, which the report quotes.
# Then: python -m eval.day_bench.report_pdf $I/dash $I/report
# Steps 3-7 read the snapshot's score copies (--run $I). CPU only, one python process at a time, at most 2 threads.
# usage: [I=artifacts/...] [MOLS="a b"] [MOLS_MAP="dikpip jonsio ..."] [FROM=<step number>] bash clean_snapshot.sh
# log: $I/clean_snapshot.log (stamps); each step's own output in $I/logs_snapshot/<step>.log
export PATH=/usr/bin:/mingw64/bin:$PATH
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONIOENCODING=utf-8
export I=${I:-artifacts/generator_scouting_oct19/small_dec17_clean}
MOLS_MAP=${MOLS_MAP-dikpip jonsio xuldud tetraz facfaq benzen}   # MOLS_MAP="" makes no maps
FROM=${FROM:-1}
CKPT=${CKPT:-D:/crystal_datasets/cluster_pull_dec19/exp6_dec11_long_ctl_exp6-store_train_framefix-T2.5-a858dc_step385000.pt}
case "$(cd "$(dirname "$I")" && pwd)/$(basename "$I")" in
    "$(pwd)/$P") echo "clean_snapshot: I is the live run folder; refusing"; exit 2 ;;
esac
L=$I/logs_snapshot
mkdir -p $I $L
exec >> $I/clean_snapshot.log 2>&1
n=0
step() {  # step NAME CMD...: run unless before FROM, stamp the exit code
    local name=$1; shift; n=$((n + 1))
    [ $n -lt $FROM ] && { stamp "step $n $name: skipped (FROM=$FROM)"; return 0; }
    stamp "step $n $name: start"
    "$@" > $L/$name.log 2>&1
    local rc=$?
    stamp "step $n $name (exit $rc)$( [ $rc -ne 0 ] && echo ": $(tail -n 1 $L/$name.log)")"
}
stamp "clean snapshot into $I from $P: $(echo $MOLS | wc -w) molecules; maps: $MOLS_MAP"
step interim_report bash -c "bash $HERE/interim_report.sh >> $I/interim.log 2>&1"
step interim_dash $PY -m eval.day_bench.interim_dash $I $P
step coverage_cube $PY -m eval.day_bench.coverage_cube --run $I --interim $I
step kernel_coverage $PY -m eval.day_bench.kernel_coverage --run $I --interim $I
step landing $PY -m eval.day_bench.landing $P $I --scores $I
step mode_size $PY -m eval.day_bench.mode_size $I
step sg_moves $PY -m eval.day_bench.sg_moves $P $I
step zsg_levels $PY -m eval.day_bench.zsg_levels $P $I $CKPT configs/exp6_dec11/long_ctl.yaml
step report_stats $PY -m eval.day_bench.report_stats $I
step sg_all $PY -m eval.day_bench.sg_all draws $P $I
step sg_merge $PY -m eval.day_bench.sg_all merge $I
step recall $PY -m eval.day_bench.recall $P $I
maps() {
    local m srcs rc=0
    for m in $MOLS_MAP; do
        srcs=""
        for d in $I/$m/*_refined; do [ -d "$d" ] && srcs="$srcs,$(basename $d _refined)"; done
        srcs=${srcs#,}
        [ -n "$srcs" ] || { echo "$m: no samplers in the snapshot, no map"; rc=1; continue; }
        echo "== $m: $srcs"
        $PY -m eval.day_bench.landscape_map features $P $m $I/landscape --device cpu --energy exp6_tuned \
            --sources $srcs || { echo "$m: features FAILED"; rc=1; }
    done
    return $rc
}
step landscape_features maps
stamp "clean snapshot done"
