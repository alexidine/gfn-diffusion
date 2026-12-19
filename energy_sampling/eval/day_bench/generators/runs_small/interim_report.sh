#!/bin/bash
# Interim report data for the small tier, from what the run has finished (owner 2026-12-18: "make up what you have, and
# we'll work through it"). Reads $P read-only and writes only under $I (a snapshot; the live run and rerun_fixes.sh are
# untouched). Per molecule with a finished pass 1, apart from SKIP:
#   - copies of the relaxation records (ref_all and every *_refined refine csv) into $I/<mol>/, which panel_summary reads;
#   - the COMPACK identity tolerance refitted from the saved pairs with the isotonic fit (protocol_compack --refit) into
#     $I/<mol>/calibration/ (the run's own csv may still be the older logistic fit; rerun_fixes.sh refits it later);
#   - protocol_report in both views (all groups with --inside G; four groups with --groups G) into $I/<mol>/report_*.
# Then panel_summary (--dash) and headline_stats for both views, over the molecules whose reports succeeded.
# One process, one thread (two run workers + another session already hold the CPU cap).
# usage: [MOLS="a b"] [DRY=1] bash interim_report.sh      log: $I/interim.log
export PATH=/usr/bin:/mingw64/bin:$PATH
source "$(dirname "$0")/env.sh"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
I=artifacts/generator_scouting_oct19/small_dec17_interim
SKIP="ethlen kemzil cychex trizin"   # no usable reference (ethlen, kemzil); frame-tie redo pending (cychex, trizin)
mkdir -p $I
run() { if [ -n "$DRY" ]; then echo "  DRY: $*"; else "$@"; fi; }
inlist() { case " $2 " in *" $1 "*) return 0 ;; esac; return 1; }
done_mols=""
for m in $MOLS; do
    D=$P/$m; O=$I/$m
    inlist $m "$SKIP" && { stamp "$m skipped (SKIP)"; continue; }
    pairs=$D/calibration/compack_calibration_pairs.csv
    [ -s $pairs ] && [ -s $D/score_all.npz ] && [ -s $D/calibration/compack_calibration.csv ] \
        || { stamp "$m skipped: pass 1 not finished (no finished calibration or score)"; continue; }
    src=""
    run mkdir -p $O/ref_all $O/calibration $O/logs
    run cp $D/ref_all/refine_exp6_tuned.csv $O/ref_all/
    for s in random random_all long_ctl packflow clari-m clari-h; do
        f=$D/${s}_refined/refine_exp6_tuned.csv
        [ -s $f ] || continue
        run mkdir -p $O/${s}_refined && run cp $f $O/${s}_refined/
        src="$src $s=$D/${s}_refined"
    done
    run $PY -m eval.day_bench.protocol_compack --refit $pairs $O/calibration/compack_calibration.csv \
        > $O/logs/calibration_refit.log 2>&1
    tol=$(awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) if ($i == "tolerance") c = i; next } $1 == "15/20" { print $c }' \
        $O/calibration/compack_calibration.csv 2>/dev/null)
    stamp "$m isotonic tolerance at 15/20: ${tol:-none}"
    ok=1
    for v in allgroups 4groups; do
        flag="--inside $G"; [ $v = 4groups ] && flag="--groups $G"
        run $PY -m eval.day_bench.protocol_report $D/score_all.npz $O/report_$v $src \
            --calibration $O/calibration/compack_calibration.csv --level 15/20 --window 8.0 --energy exp6_tuned $flag \
            > $O/logs/report_$v.log 2>&1
        rc=$?
        stamp "$m report_$v (exit $rc): $(grep -ohE '[0-9]+ reference minima -> [0-9]+ modes' $O/logs/report_$v.log \
            2>/dev/null | tail -1)$( [ $rc -ne 0 ] && tail -n 1 $O/logs/report_$v.log)"
        [ $rc -eq 0 ] || ok=0
    done
    [ $ok -eq 1 ] && done_mols="$done_mols,$m"
done
done_mols=${done_mols#,}
stamp "reports done for $(echo $done_mols | tr ',' '\n' | grep -c .) molecules: $done_mols"
[ -n "$done_mols" ] || exit 1
for v in allgroups 4groups; do
    run $PY -m eval.day_bench.panel_summary $I $I/panel_$v --mols $done_mols --dash --view $v > $I/panel_$v.log 2>&1
    stamp "panel_summary $v (exit $?)"
    run $PY -m eval.day_bench.headline_stats $I $I/headline_$v.csv --view $v --mols $done_mols > $I/headline_$v.log 2>&1
    stamp "headline_stats $v (exit $?)"
done
stamp "interim report data done"
