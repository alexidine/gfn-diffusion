#!/bin/bash
# Post-run repair of the small-tier run after the dec17 fix package (owner-approved). usage: [DRY=1] bash rerun_fixes.sh
# Runs only after worker.sh's three workers have each logged 'worker K done' in $P/worker<K>.log and the pinxal redo
# has logged 'worker K done' in PINXAL_LOG (default $P/worker_pinxal.log); otherwise it exits 1 (DRY=1 says so and
# goes on printing the plan). Nothing is deleted: superseded outputs are moved under $P/_superseded.
#   a. FRAME_MOLS (default cychex trizin; their reference rebuild changed with day_landscape.untied): ref_all's refine
#      csv and depth_*, every *_refined folder, score_all.npz, calibration/ and report_* move to
#      $P/_superseded/<mol>_frame_tie_dec17/ (skipped when that folder exists). Raw draws and Clari outputs stay.
#   b. every molecule with raw PackFlow output: conformer_fit (graph-scale ladder) into
#      $P/_superseded/packflow_refit_dec17/<mol>; when its placed set (fit.csv rows with ok True) differs from
#      packflow/fit.csv, packflow/ and packflow_refined/ move to $P/_superseded/<mol>_packflow_graph_scale_dec17/ and
#      the new placements become packflow/ (re-refined in step d); otherwise nothing changes.
#   c. every molecule but FRAME_MOLS whose calibration csv is from the logistic fit (no n_pass column): the csv moves
#      to $P/_superseded/<mol>_logistic_calibration_dec17/ and is refitted from its pairs file
#      (protocol_compack --refit). A molecule without a pairs file is left to step d.
#   d. worker_v2.sh, all passes, on three workers over disjoint molecule lists (FRAME_MOLS first): every output that
#      steps a-c removed or that is empty is redone (for FRAME_MOLS: reference refine, every refine, score, COMPACK
#      calibration), then every molecule is rescored and both reports written. Logs: $P/rerun_v2_worker<K>.log.
# ethlen and kemzil are not repaired (owner decision pending) and are left out of every step.
# DRY=1 prints every move and command (workers run one after another in DRY mode) and writes nothing.
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
shopt -s nullglob
FRAME_MOLS=${FRAME_MOLS:-cychex trizin}
SKIP="ethlen kemzil"
PINXAL_LOG=${PINXAL_LOG:-$P/pinxal_redo.log}
SUP=$P/_superseded

act() { if [ -n "$DRY" ]; then echo "  DRY: $*"; else "$@"; fi; }
has_files() { [ -d "$1" ] && [ -n "$(ls -A "$1" 2>/dev/null | head -1)" ]; }
inlist() { case " $2 " in *" $1 "*) return 0 ;; esac; return 1; }
aside() {  # $1 path, $2 folder: move the path into the folder (nothing when the path is absent)
    [ -e "$1" ] || return 0
    [ -e "$2/$(basename "$1")" ] && { stamp "  not moved, $2/$(basename "$1") exists: $1"; return 1; }
    act mkdir -p "$2" && act mv "$1" "$2/"
}
calline() { grep -h '15/20' "$1" 2>/dev/null | tail -1; }

stamp "ethlen and kemzil are NOT repaired (owner decision pending): left out of every step below"
ok=1
for K in 0 1 2; do
    grep -q "worker $K done" $P/worker$K.log 2>/dev/null || { stamp "worker $K has not logged 'worker $K done'"; ok=0; }
done
grep -qE 'worker [0-2] done' "$PINXAL_LOG" 2>/dev/null \
    || { stamp "pinxal redo not finished: no 'worker K done' line in $PINXAL_LOG (set PINXAL_LOG to its log)"; ok=0; }
if [ $ok -eq 0 ]; then
    [ -n "$DRY" ] || { stamp "not starting"; exit 1; }
    stamp "DRY: a real run would exit here; printing the plan"
fi

WORK=""
for m in $MOLS; do inlist $m "$SKIP" || WORK="$WORK $m"; done

stamp "a. moving aside what depends on the old reference rebuild: $FRAME_MOLS"
for m in $FRAME_MOLS; do
    D=$P/$m; dest=$SUP/${m}_frame_tie_dec17
    [ -e $dest ] && { stamp "  $m: $dest exists, already moved"; continue; }
    aside $D/ref_all/refine_exp6_tuned.csv $dest/ref_all
    for x in $D/ref_all/depth_*; do aside $x $dest/ref_all; done
    for x in $D/*_refined $D/score_all.npz $D/calibration $D/report_*; do aside $x $dest; done
done

stamp "b. PackFlow placements refitted with the graph-scale ladder"
for m in $WORK; do
    D=$P/$m; stage=$SUP/packflow_refit_dec17/$m; dest=$SUP/${m}_packflow_graph_scale_dec17
    has_files $D/p1gen/raw_packflow || { stamp "  $m: no raw PackFlow output, skipped"; continue; }
    [ -e $dest ] && { stamp "  $m: $dest exists, already replaced"; continue; }
    if [ ! -s $stage/fit.csv ]; then
        act mkdir -p $SUP/packflow_refit_dec17
        if [ -n "$DRY" ]; then
            echo "  DRY: $PY -m eval.day_bench.conformer_fit $D/p1gen/raw_packflow $stage $D/p1gen/conformer.xyz" \
                "> $stage.log 2>&1, then compare placed sets"
            continue
        fi
        $PY -m eval.day_bench.conformer_fit $D/p1gen/raw_packflow $stage $D/p1gen/conformer.xyz > $stage.log 2>&1
        rc=$?
        stamp "  $m packflow refit (exit $rc): $(tail -1 $stage.log)"
        [ $rc -eq 0 ] || continue
    fi
    cmp=$($PY -c "
import csv, sys
placed = lambda p: {r['file'] for r in csv.DictReader(open(p)) if r['ok'] == 'True'}
try:
    old = placed(sys.argv[1])
except FileNotFoundError:
    old = set()
new = placed(sys.argv[2])
print(('same' if old == new else 'differ') + f': {len(old)} placed before, {len(new)} now, '
      f'{len(old - new)} only before, {len(new - old)} only now')
" $D/packflow/fit.csv $stage/fit.csv)
    stamp "  $m packflow placed set $cmp"
    case "$cmp" in
        differ*) aside $D/packflow $dest && aside $D/packflow_refined $dest && act mv $stage $D/packflow ;;
        same*) ;;
        *) stamp "  $m: comparison failed, left as it is" ;;
    esac
done

stamp "c. calibrations refitted from their COMPACK pairs (isotonic fit)"
for m in $WORK; do
    inlist $m "$FRAME_MOLS" && continue
    D=$P/$m; cal=$D/calibration/compack_calibration.csv; pairs=$D/calibration/compack_calibration_pairs.csv
    [ -s $pairs ] || { stamp "  $m: no pairs file, left to step d"; continue; }
    [ -s $cal ] && head -1 $cal | grep -q n_pass && { stamp "  $m: already an isotonic fit: $(calline $cal)"; continue; }
    aside $cal $SUP/${m}_logistic_calibration_dec17 || continue
    if [ -n "$DRY" ]; then
        echo "  DRY: $PY -m eval.day_bench.protocol_compack --refit $pairs $cal > $D/logs/calibration_refit.log 2>&1"
        continue
    fi
    $PY -m eval.day_bench.protocol_compack --refit $pairs $cal > $D/logs/calibration_refit.log 2>&1
    rc=$?
    stamp "  $m refit (exit $rc): $(calline $D/logs/calibration_refit.log)"
done

ORDER="$FRAME_MOLS"   # the long redos first, so they land on different workers
for m in $WORK; do inlist $m "$FRAME_MOLS" || ORDER="$ORDER $m"; done
ORDER=$(echo $ORDER)
n=$(echo $ORDER | wc -w); [ $n -gt 3 ] && n=3
stamp "d. worker_v2 on $n workers over: $ORDER"
for ((K = 0; K < n; K++)); do
    if [ -n "$DRY" ]; then
        MOLS="$ORDER" DRY=1 bash "$HERE/worker_v2.sh" $K
    else
        MOLS="$ORDER" bash "$HERE/worker_v2.sh" $K > $P/rerun_v2_worker$K.log 2>&1 &
    fi
done
wait
for ((K = 0; K < n; K++)); do
    [ -n "$DRY" ] || grep -q "worker $K done" $P/rerun_v2_worker$K.log || stamp "worker $K did not finish: see its log"
done
stamp "ethlen and kemzil were NOT repaired (owner decision pending)"
stamp "rerun_fixes done"
