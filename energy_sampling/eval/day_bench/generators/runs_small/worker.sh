#!/bin/bash
# One CPU worker of three (owner cap: 3 processes x 3 threads). usage: bash worker.sh K   (K = 0, 1 or 2)
# Worker K takes every third molecule of the frozen list. Three passes, so every molecule has the cheap samplers before
# any Clari-H run starts: pass 1 = reference, random search (four groups and all groups), ours, PackFlow, scoring and
# the COMPACK tolerance calibration; pass 2 = Clari-M; pass 3 = Clari-H; then the final score and both reports.
# Every step checks its own output first, so a rerun resumes. Nothing waits on anything: steps run in sequence.
source "$(dirname "$0")/env.sh"
K=$1
mine=$(echo $MOLS | tr ' ' '\n' | awk -v k=$K '(NR - 1) % 3 == k')
stamp "worker $K molecules: $(echo $mine)"

conf() { cat $P/$1/ref_all/conformer.txt; }
refine() {  # $1 molecule, $2 sampler
    local D=$P/$1
    [ -e $D/$2_refined/refine_exp6_tuned.csv ] && return 0
    [ -d $D/$2/cifs ] || { stamp "$1 $2: no samples, not refined"; return 1; }
    $PY -m eval.day_bench.protocol_refine $D/$2 $D/$2_refined ${1^^} "$(conf $1)" $REFINE > $D/logs/refine_$2.log 2>&1
    stamp "$1 $2 refined (exit $?)"
}
sources() {  # every sampler with relaxed draws
    local D=$P/$1 s src=""
    for s in random random_all long_f30 packflow clari-m clari-h; do
        [ -e $D/${s}_refined/refine_exp6_tuned.csv ] && src="$src $s=$D/${s}_refined"
    done
    echo $src
}
score() {  # $1 molecule
    local D=$P/$1
    $PY -m eval.day_bench.protocol_score $D/score_all.npz ${1^^} $D/ref_all $(sources $1) --energy exp6_tuned --device cpu \
        > $D/logs/score_all.log 2>&1
    stamp "$1 scored: $(sources $1 | wc -w) samplers (exit $?)"
}
clari() {  # $1 molecule, $2 clari-m | clari-h
    local D=$P/$1 tag=${2#clari-} z raws=""
    [ -e $D/$2.done ] && return 0
    for z in 2 4 8; do
        $CLARI --config $D/p1gen/clari_$z.json --model $2 --output-dir $D/p1gen/raw_$2/z$z --batch-size 25 --device cpu \
            --torch-threads 3 --seed $((z * 1000)) --no-pbar > $D/logs/$2_z$z.log 2>&1 \
            || { stamp "$1 $2 z$z FAILED"; continue; }
        raws="$raws,$D/p1gen/raw_$2/z$z/cifs"
    done
    $PY -m eval.day_bench.protocol_p1gen collect clari ${raws#,} $D/$2 > $D/logs/$2_collect.log 2>&1 && date -Is > $D/$2.done
    stamp "$1 $2: $(ls $D/$2/cifs 2>/dev/null | wc -l) samples"
}

for m in $mine; do   # pass 1
    D=$P/$m; mkdir -p $D/logs
    [ -e $D/ref_all/refine_exp6_tuned.csv ] || {
        $PY -m eval.day_bench.day_landscape $D/ref_all ${m^^} $FITDMA/$m --window 10.0 --corrected $DML \
            > $D/logs/reference_all.log 2>&1
        $PY -m eval.day_bench.protocol_refine $D/ref_all $D/ref_all ${m^^} "$(conf $m)" --depths 0,500 --energy exp6_tuned \
            --f_tol 1.93 --device cpu > $D/logs/reference_all_refine.log 2>&1
        stamp "$m reference: $(tail -1 $D/logs/reference_all_refine.log)"; }
    [ -e $D/p1gen/smiles.txt ] || $PY -m eval.day_bench.protocol_p1gen prep $D/p1gen ${m^^} "$(conf $m)" > $D/logs/p1gen_prep.log 2>&1
    [ -d $D/random/cifs ] || $PY -m eval.day_bench.protocol_random $D/random ${m^^} "$(conf $m)" csd:500 0 --groups $G \
        > $D/logs/samples_random.log 2>&1
    refine $m random
    [ -d $D/random_all/cifs ] || $PY -m eval.day_bench.protocol_random $D/random_all ${m^^} "$(conf $m)" csd:500 0 \
        > $D/logs/samples_random_all.log 2>&1
    refine $m random_all
    [ -d $D/long_f30/cifs ] || $PY -m eval.day_bench.protocol_model $D/long_f30 ${m^^} "$(conf $m)" $CK $CFG 500 0 \
        --weights csd --device cpu > $D/logs/samples_long_f30.log 2>&1 || stamp "$m long_f30 sampling FAILED"
    refine $m long_f30
    if [ ! -e $D/packflow.done ]; then
        SMI=$(cat $D/p1gen/smiles.txt)
        for zn in 2:142 4:328 8:30; do
            z=${zn%:*}; n=${zn#*:}
            [ -d $D/p1gen/raw_packflow/z$z ] && [ $(ls $D/p1gen/raw_packflow/z$z | wc -l) -ge $n ] && continue
            $PF predict --smiles "$SMI" --model $PFM --n_samples $n --n_steps 100 --temperature 1.0 --z $z --device cpu \
                --out_dir $(pwd)/$D/p1gen/raw_packflow/z$z > $D/logs/packflow_z$z.log 2>&1 || stamp "$m packflow z$z FAILED"
        done
        rm -rf "${D:?}/packflow"
        $PY -m eval.day_bench.conformer_fit $D/p1gen/raw_packflow $D/packflow $D/p1gen/conformer.xyz > $D/logs/packflow_fit.log 2>&1 \
            && date -Is > $D/packflow.done
        stamp "$m packflow: $(tail -1 $D/logs/packflow_fit.log)"
    fi
    refine $m packflow
    score $m
    [ -e $D/calibration/compack_calibration.csv ] || {
        $PY -m eval.day_bench.protocol_compack $D/score_all.npz $D/calibration --per_bin 12 --workers 1 \
            > $D/logs/calibration.log 2>&1
        stamp "$m calibration: $(grep -h '15/20' $D/logs/calibration.log | tail -1)"; }
done
for m in $mine; do clari $m clari-m; refine $m clari-m; done     # pass 2
for m in $mine; do clari $m clari-h; refine $m clari-h; done     # pass 3
for m in $mine; do                                               # final score and reports
    D=$P/$m; score $m
    cal="--calibration $D/calibration/compack_calibration.csv --level 15/20 --window 8.0 --energy exp6_tuned"
    $PY -m eval.day_bench.protocol_report $D/score_all.npz $D/report_allgroups $(sources $m) $cal --inside $G \
        > $D/logs/report_allgroups.log 2>&1
    $PY -m eval.day_bench.protocol_report $D/score_all.npz $D/report_4groups $(sources $m) $cal --groups $G \
        > $D/logs/report_4groups.log 2>&1
    stamp "$m reports (exit $?)"
done
stamp "worker $K done"
