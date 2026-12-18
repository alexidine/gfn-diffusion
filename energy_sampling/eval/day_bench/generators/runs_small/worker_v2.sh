#!/bin/bash
# One CPU worker of three, for reruns after worker.sh's live run (owner cap: 3 processes x 3 threads).
# usage: [MOLS="a b"] [PASSES="1 2 3 f"] [NW=3] [DRY=1] bash worker_v2.sh K   (K = 0 .. NW-1)
# NW (default 3) = the number of workers sharing MOLS: worker K takes molecules K, K+NW, K+2NW, ... of MOLS.
# Worker K takes every third molecule of MOLS (env.sh's frozen list unless MOLS is set), so a rerun of N molecules
# needs workers 0..min(N,3)-1. Steps and passes as worker.sh: pass 1 = reference, random search (four groups and all
# groups), ours, PackFlow, refines, then scoring and the COMPACK tolerance calibration; pass 2 = Clari-M; pass 3 =
# Clari-H; pass f = the final score and both reports. PASSES picks the passes to run (default all four).
# Differences from worker.sh:
# - every python / generator call's exit code is taken right after it and stamped; refine, score and report stamps
#   also carry the count read from the output (rows rebuilt and refined, structures scored, minima and modes);
# - an output counts as done only when it is non-empty: a refine csv with >= 1 rebuilt row, a sample folder's cifs/
#   with >= 1 file, a .done marker only beside a non-empty cifs/ (and written only then), a calibration only when its
#   15/20 tolerance is a positive finite number; the reference landscape (day_landscape) reruns only when ref_all has
#   no conformer.txt or no cifs, and its refine reruns when the refine csv has no rebuilt row;
# - pass 1 scores only when the calibration is not done (that score feeds the calibration), and calibrates only when
#   that score succeeded; pass f writes the reports only when its score succeeded;
# - a stale PackFlow placement folder is moved to $P/_superseded/<mol>_packflow_stale_<time>, not deleted;
# - DRY=1 prints each command (with its log) and the stamps, and runs and writes nothing.
source "$(dirname "$0")/env.sh"
K=$1
NW=${NW:-3}
[ "$K" -ge 0 ] 2>/dev/null && [ "$K" -lt "$NW" ] || { echo "worker_v2: K=$K must be in 0..$((NW - 1))"; exit 2; }
PASSES=${PASSES:-1 2 3 f}
mine=$(echo $MOLS | tr ' ' '\n' | awk -v k=$K -v nw=$NW '(NR - 1) % nw == k')
stamp "worker $K of $NW (v2, passes $PASSES${DRY:+, DRY}) molecules: $(echo $mine)"

run() {  # $1 log file, rest: the command; DRY prints it instead
    local log=$1; shift
    if [ -n "$DRY" ]; then echo "  DRY: $* > $log 2>&1"; return 0; fi
    "$@" > "$log" 2>&1
}
act() { if [ -n "$DRY" ]; then echo "  DRY: $*"; else "$@"; fi; }
want() { case " $PASSES " in *" $1 "*) return 0 ;; esac; return 1; }
has_files() { [ -d "$1" ] && [ -n "$(ls -A "$1" 2>/dev/null | head -1)" ]; }
nrebuilt() {  # rows with rebuilt == True in a protocol_refine csv (0 when absent)
    [ -s "$1" ] || { echo 0; return; }
    awk -F, 'NR > 1 && $3 == "True"' "$1" | wc -l
}
nrows() { [ -s "$1" ] && echo $(( $(wc -l < "$1") - 1 )) || echo 0; }
refined_ok() { [ "$(nrebuilt "$1")" -ge 1 ]; }
calibrated() {  # $1 calibration csv: the 15/20 tolerance is a positive finite number
    [ -s "$1" ] || return 1
    awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) if ($i == "tolerance") c = i; next }
             $1 == "15/20" && c { t = tolower($c) }
             END { exit !(t != "" && t !~ /nan|inf/ && t + 0 > 0) }' "$1"
}
lastline() { [ -n "$DRY" ] && echo "(dry)" || tail -1 "$1" 2>/dev/null; }

conf() { cat $P/$1/ref_all/conformer.txt; }
refine() {  # $1 molecule, $2 sampler
    local D=$P/$1 rc
    refined_ok $D/$2_refined/refine_exp6_tuned.csv && return 0
    has_files $D/$2/cifs || { stamp "$1 $2: no samples, not refined"; return 1; }
    run $D/logs/refine_$2.log $PY -m eval.day_bench.protocol_refine $D/$2 $D/$2_refined ${1^^} "$(conf $1)" $REFINE
    rc=$?
    stamp "$1 $2 refined (exit $rc): $(nrebuilt $D/$2_refined/refine_exp6_tuned.csv) of" \
        "$(nrows $D/$2_refined/refine_exp6_tuned.csv) rows rebuilt and refined"
    return $rc
}
sources() {  # every sampler with relaxed draws
    local D=$P/$1 s src=""
    for s in random random_all long_f30 packflow clari-m clari-h; do
        [ -e $D/${s}_refined/refine_exp6_tuned.csv ] && src="$src $s=$D/${s}_refined"
    done
    echo $src
}
score() {  # $1 molecule; succeeds only when protocol_score exits 0 and wrote the npz
    local D=$P/$1 rc n msg
    n=$(sources $1 | wc -w)
    run $D/logs/score_all.log $PY -m eval.day_bench.protocol_score $D/score_all.npz ${1^^} $D/ref_all $(sources $1) \
        --energy exp6_tuned --device cpu
    rc=$?
    [ -n "$DRY" ] && { stamp "$1 scored (dry): $n samplers"; return 0; }
    if [ $rc -eq 0 ] && ! grep -q '^wrote ' $D/logs/score_all.log; then rc=1; fi
    msg=$(grep -h 'structures rebuilt in' $D/logs/score_all.log | tail -1)
    [ $rc -eq 0 ] || msg="$msg | $(lastline $D/logs/score_all.log)"
    stamp "$1 scored (exit $rc): $n samplers; $msg"
    return $rc
}
calibrate() {  # $1 molecule
    local D=$P/$1 rc
    run $D/logs/calibration.log $PY -m eval.day_bench.protocol_compack $D/score_all.npz $D/calibration --per_bin 12 \
        --workers 1
    rc=$?
    [ -n "$DRY" ] && { stamp "$1 calibration (dry)"; return 0; }
    stamp "$1 calibration (exit $rc): $(grep -h '15/20' $D/logs/calibration.log 2>/dev/null | tail -1)"
}
report() {  # $1 molecule, $2 allgroups | 4groups, rest: the view flag
    local m=$1 v=$2 D=$P/$1 rc; shift 2
    run $D/logs/report_$v.log $PY -m eval.day_bench.protocol_report $D/score_all.npz $D/report_$v $(sources $m) \
        --calibration $D/calibration/compack_calibration.csv --level 15/20 --window 8.0 --energy exp6_tuned "$@"
    rc=$?
    [ -n "$DRY" ] && { stamp "$m report_$v (dry)"; return 0; }
    if [ $rc -eq 0 ]; then
        stamp "$m report_$v (exit 0): $(grep -ohE '[0-9]+ reference minima -> [0-9]+ modes' $D/logs/report_$v.log \
            2>/dev/null | tail -1)"
    else
        stamp "$m report_$v (exit $rc): $(lastline $D/logs/report_$v.log)"
    fi
}
clari() {  # $1 molecule, $2 clari-m | clari-h
    local D=$P/$1 z raws="" rc
    [ -e $D/$2.done ] && has_files $D/$2/cifs && return 0
    for z in 2 4 8; do
        if has_files $D/p1gen/raw_$2/z$z/cifs; then raws="$raws,$D/p1gen/raw_$2/z$z/cifs"; continue; fi  # Z already drawn
        run $D/logs/$2_z$z.log $CLARI --config $D/p1gen/clari_$z.json --model $2 --output-dir $D/p1gen/raw_$2/z$z \
            --batch-size 25 --device cpu --torch-threads 3 --seed $((z * 1000)) --no-pbar
        rc=$?
        stamp "$1 $2 z$z (exit $rc)"
        [ $rc -eq 0 ] && raws="$raws,$D/p1gen/raw_$2/z$z/cifs"
    done
    [ -n "$raws" ] || { stamp "$1 $2: every Z failed, nothing to collect"; return 1; }
    run $D/logs/$2_collect.log $PY -m eval.day_bench.protocol_p1gen collect clari ${raws#,} $D/$2
    rc=$?
    if [ $rc -eq 0 ] && has_files $D/$2/cifs; then act eval "date -Is > $D/$2.done"; fi
    stamp "$1 $2 collected (exit $rc): $(ls $D/$2/cifs 2>/dev/null | wc -l) samples"
}
packflow() {  # $1 molecule
    local m=$1 D=$P/$1 SMI zn z n rc
    [ -e $D/packflow.done ] && has_files $D/packflow/cifs && return 0
    SMI=$(cat $D/p1gen/smiles.txt)
    for zn in 2:142 4:328 8:30; do
        z=${zn%:*}; n=${zn#*:}
        [ -d $D/p1gen/raw_packflow/z$z ] && [ $(ls $D/p1gen/raw_packflow/z$z | wc -l) -ge $n ] && continue
        run $D/logs/packflow_z$z.log $PF predict --smiles "$SMI" --model $PFM --n_samples $n --n_steps 100 \
            --temperature 1.0 --z $z --device cpu --out_dir $(pwd)/$D/p1gen/raw_packflow/z$z
        rc=$?
        stamp "$m packflow z$z (exit $rc)"
    done
    act mkdir -p $P/_superseded
    [ -e $D/packflow ] && act mv $D/packflow $P/_superseded/${m}_packflow_stale_$(date +%Y%m%dT%H%M%S)
    run $D/logs/packflow_fit.log $PY -m eval.day_bench.conformer_fit $D/p1gen/raw_packflow $D/packflow \
        $D/p1gen/conformer.xyz
    rc=$?
    if [ $rc -eq 0 ] && has_files $D/packflow/cifs; then act eval "date -Is > $D/packflow.done"; fi
    stamp "$m packflow placed (exit $rc): $(lastline $D/logs/packflow_fit.log)"
}

want 1 && for m in $mine; do   # pass 1
    D=$P/$m; act mkdir -p $D/logs
    refined_ok $D/ref_all/refine_exp6_tuned.csv || {
        if [ ! -s $D/ref_all/conformer.txt ] || ! has_files $D/ref_all/cifs; then
            run $D/logs/reference_all.log $PY -m eval.day_bench.day_landscape $D/ref_all ${m^^} $FITDMA/$m \
                --window 10.0 --corrected $DML
            rc=$?
            stamp "$m reference landscape (exit $rc): $(ls $D/ref_all/cifs 2>/dev/null | wc -l) structures"
        fi
        run $D/logs/reference_all_refine.log $PY -m eval.day_bench.protocol_refine $D/ref_all $D/ref_all ${m^^} \
            "$(conf $m)" --depths 0,500 --energy exp6_tuned --f_tol 1.93 --device cpu
        rc=$?
        stamp "$m reference refined (exit $rc): $(nrebuilt $D/ref_all/refine_exp6_tuned.csv) of" \
            "$(nrows $D/ref_all/refine_exp6_tuned.csv) minima rebuilt and refined"; }
    [ -s $D/p1gen/smiles.txt ] || {
        run $D/logs/p1gen_prep.log $PY -m eval.day_bench.protocol_p1gen prep $D/p1gen ${m^^} "$(conf $m)"
        rc=$?; stamp "$m p1gen prep (exit $rc)"; }
    has_files $D/random/cifs || {
        run $D/logs/samples_random.log $PY -m eval.day_bench.protocol_random $D/random ${m^^} "$(conf $m)" csd:500 0 \
            --groups $G
        rc=$?; stamp "$m random sampled (exit $rc): $(ls $D/random/cifs 2>/dev/null | wc -l) samples"; }
    refine $m random
    has_files $D/random_all/cifs || {
        run $D/logs/samples_random_all.log $PY -m eval.day_bench.protocol_random $D/random_all ${m^^} "$(conf $m)" \
            csd:500 0
        rc=$?; stamp "$m random_all sampled (exit $rc): $(ls $D/random_all/cifs 2>/dev/null | wc -l) samples"; }
    refine $m random_all
    has_files $D/long_f30/cifs || {
        run $D/logs/samples_long_f30.log $PY -m eval.day_bench.protocol_model $D/long_f30 ${m^^} "$(conf $m)" $CK $CFG \
            500 0 --weights csd --device cpu
        rc=$?; stamp "$m long_f30 sampled (exit $rc): $(ls $D/long_f30/cifs 2>/dev/null | wc -l) samples"; }
    refine $m long_f30
    packflow $m
    refine $m packflow
    calibrated $D/calibration/compack_calibration.csv || { score $m && calibrate $m; }
done
want 2 && for m in $mine; do clari $m clari-m; refine $m clari-m; done     # pass 2
want 3 && for m in $mine; do clari $m clari-h; refine $m clari-h; done     # pass 3
want f && for m in $mine; do                                               # final score and reports
    D=$P/$m
    score $m || { stamp "$m reports skipped: the score failed"; continue; }
    report $m allgroups --inside $G
    report $m 4groups --groups $G
done
stamp "worker $K done"
