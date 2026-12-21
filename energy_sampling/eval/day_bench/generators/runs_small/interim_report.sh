#!/bin/bash
# Report data for the small tier, from what the run has finished (owner 2026-12-18: "make up what you have, and we'll
# work through it"; 2026-12-20: the 'clean' version, every sampler with scores). Reads $P read-only and writes only
# under $I (a snapshot; the live run and the overnight appends are untouched). Per molecule apart from SKIP, once
# pass 1 has finished:
#   - a copy of score_all.npz (the snapshot: every later step reads this copy, so a sampler appended to $P meanwhile
#     cannot enter half the products) and of the relaxation records: ref_all and every sampler's refine csv whose
#     label the copy holds (a sampler relaxed but not yet scored is stamped and left out, so it never counts as 0%);
#   - the COMPACK identity tolerance refitted from the saved pairs with the isotonic fit (protocol_compack --refit) into
#     $I/<mol>/calibration/;
#   - protocol_report in both views (all groups with --inside G; four groups with --groups G) into $I/<mol>/report_*,
#     unless the 15/20 tolerance is not a positive finite number (stamped; interim_dash reports the calibration's reason).
# Then panel_summary (--dash) and headline_stats for both views, over the molecules whose reports succeeded.
# One process, one thread.
# usage: [I=artifacts/...] [MOLS="a b"] [DRY=1] bash interim_report.sh      log: $I/interim.log
export PATH=/usr/bin:/mingw64/bin:$PATH
source "$(dirname "$0")/env.sh"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
I=${I:-artifacts/generator_scouting_oct19/small_dec17_clean}
SKIP="ethlen kemzil"   # no reference minimum rebuilds within 0.1 A
SAMPLERS="long_ctl random random_all packflow clari-m clari-h crystaf packora sala mcf oxtal"  # protocol_report.SAMPLER_NAMES
mkdir -p $I
run() { if [ -n "$DRY" ]; then echo "  DRY: $*"; else "$@"; fi; }
inlist() { case " $2 " in *" $1 "*) return 0 ;; esac; return 1; }
labels() { $PY -c "import numpy as np, sys; print(' '.join(sorted(set(np.load(sys.argv[1])['label'].astype(str)))))" "$1"; }
done_mols=""
for m in $MOLS; do
    D=$P/$m; O=$I/$m
    inlist $m "$SKIP" && { stamp "$m skipped (SKIP)"; continue; }
    pairs=$D/calibration/compack_calibration_pairs.csv
    [ -s $pairs ] && [ -s $D/score_all.npz ] && [ -s $D/calibration/compack_calibration.csv ] \
        || { stamp "$m skipped: pass 1 not finished (no finished calibration or score)"; continue; }
    run mkdir -p $O/ref_all $O/calibration $O/logs
    run rm -rf "${O:?}"/*_refined "${O:?}"/report_allgroups "${O:?}"/report_4groups   # a rerun rebuilds the molecule from scratch
    # an append swaps score_all.npz by two renames; a copy that finds it missing waits and tries again
    for try in 1 2 3; do cp $D/score_all.npz $O/score_all.npz 2>/dev/null && break; sleep 20; done
    [ -s $O/score_all.npz ] || { stamp "$m skipped: score_all.npz could not be copied"; continue; }
    run cp $D/ref_all/refine_exp6_tuned.csv $O/ref_all/
    have=" $(labels $O/score_all.npz) "
    src=""; names=""; left=""
    for s in $SAMPLERS; do
        f=$D/${s}_refined/refine_exp6_tuned.csv
        [ -s $f ] || continue
        inlist $s "$have" || { left="$left $s"; continue; }
        run mkdir -p $O/${s}_refined && run cp $f $O/${s}_refined/
        src="$src $s=$O/${s}_refined"; names="$names $s"
    done
    stamp "$m samplers:$names$( [ -n "$left" ] && echo "; relaxed but not scored, left out:$left")"
    run $PY -m eval.day_bench.protocol_compack --refit $pairs $O/calibration/compack_calibration.csv \
        > $O/logs/calibration_refit.log 2>&1
    tol=$(awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) if ($i == "tolerance") c = i; next } $1 == "15/20" { print $c }' \
        $O/calibration/compack_calibration.csv 2>/dev/null)
    stamp "$m isotonic tolerance at 15/20: ${tol:-none}"
    if ! awk -v t="$tol" 'BEGIN { exit !(t ~ /^[0-9.eE+-]+$/ && t + 0 > 0) }'; then
        stamp "$m reports skipped: no usable identity tolerance at 15/20 ($tol)"; continue
    fi
    ok=1
    for v in allgroups 4groups; do
        flag="--inside $G"; [ $v = 4groups ] && flag="--groups $G"
        run $PY -m eval.day_bench.protocol_report $O/score_all.npz $O/report_$v $src \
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
