#!/bin/bash
# Step c of the owner-approved dec17 package (rerun_fixes.sh, which never ran), applied on 2026-12-19 after the rescore
# (rescore_dec19.sh): 1. the COMPACK calibration pairs whose stored RDF distance came from a mis-rebuilt structure take
# the rescored distance (calib_pairs_check --write; the old pairs file is kept beside it as *_pre_dec19.csv);
# 2. every calibration still from the logistic fit (no n_pass column) moves to $P/_superseded/<mol>_logistic_calibration_dec17/
# and is refitted from its pairs file with the isotonic fit (protocol_compack --refit; no COMPACK run).
# cychex and trizin are recalibrated by fixes_dec19.sh; ethlen and kemzil are left out (owner decision pending).
# usage: [DRY=1] bash calib_refit_dec19.sh      log: $P/calib_refit_dec19.log      seconds per molecule, one process
export PATH=/usr/bin:/mingw64/bin:$PATH
source "$(dirname "$0")/env.sh"
exec >> $P/calib_refit_dec19.log 2>&1
SUP=$P/_superseded
WORK="benzen bnzqui boxgea cimnuh civxio cukciu cyhexo dhurac dufbov facfaq fajgus furane glutim imazol jonsio meoxal pahyon uracil xuldud zzzsae"
act() { if [ -n "$DRY" ]; then echo "  DRY: $*"; else "$@"; fi; }
calline() { grep -h '15/20' "$1" 2>/dev/null | tail -1; }
stamp "calib refit dec19${DRY:+ (DRY)}"
stamp "1. pairs with a changed RDF distance after the rescore"
$PY -m eval.day_bench.calib_pairs_check $P $WORK $([ -z "$DRY" ] && echo --write)
stamp "2. calibrations refitted from their pairs (isotonic fit)"
for m in $WORK; do
    D=$P/$m; cal=$D/calibration/compack_calibration.csv; pairs=$D/calibration/compack_calibration_pairs.csv
    [ -s $pairs ] || { stamp "  $m: no pairs file, left"; continue; }
    [ -s $cal ] && head -1 $cal | grep -q n_pass && { stamp "  $m: already an isotonic fit: $(calline $cal)"; continue; }
    [ -e $SUP/${m}_logistic_calibration_dec17/compack_calibration.csv ] && { stamp "  $m: superseded copy exists, left"; continue; }
    old=$(calline $cal)
    act mkdir -p $SUP/${m}_logistic_calibration_dec17 && act mv $cal $SUP/${m}_logistic_calibration_dec17/
    [ -n "$DRY" ] && continue
    $PY -m eval.day_bench.protocol_compack --refit $pairs $cal > $D/logs/calibration_refit.log 2>&1
    stamp "  $m refit (exit $?): 15/20 was [$old] now [$(calline $cal)]"
done
stamp "calib refit dec19 done"
