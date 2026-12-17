#!/bin/bash
# CrystAF-UMA on the six (smoke wrapper run_crystaf.py, prototype, not in the repo), 500 samples per molecule on the
# p1gen Z plan; relaxed on the GPU. Once the main GPU chain has finished (at most 12 h), every molecule is rescored and
# reported with all samplers, CrystAF included.
source "$(dirname "$0")/env.sh"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
CPY=/c/Users/mikem/venvs/crystaf/Scripts/python.exe
RUN=$ROOT/eval/day_bench/generators/crystaf_run.py
for m in $MOLS; do
    D=$P/$m; R=$D/p1gen/raw_crystaf; raws=""
    [ -d $D/crystaf/cifs ] && continue
    for z in 2 4 8; do
        $CPY $RUN $D/p1gen/clari_$z.json $ROOT/$R/z$z --device cuda --batch-size 50 --seed $((z * 1000)) --mem-frac 0.3 \
            > $D/logs/crystaf_z$z.log 2>&1 || { stamp "$m crystaf z$z FAILED"; continue; }
        raws="$raws,$R/z$z"
    done
    $PY -m eval.day_bench.protocol_p1gen collect clari ${raws#,} $D/crystaf > $D/logs/crystaf_collect.log 2>&1
    stamp "$m crystaf samples: $(ls $D/crystaf/cifs 2>/dev/null | wc -l)"
    CONF=$(cat $D/ref/conformer.txt)
    $PY -m eval.day_bench.protocol_refine $D/crystaf $D/crystaf_refined ${m^^} "$CONF" $REFINE --device cuda --vram 0.3 \
        > $D/logs/refine_crystaf.log 2>&1; stamp "$m crystaf refined (exit $?)"
done
wait_for_line() { local t=0; while ! grep -q "$1" "$2" 2>/dev/null && [ $t -lt $3 ]; do sleep 60; t=$((t + 60)); done; }
wait_for_line "GPU chain done" $(dirname "$0")/gpu.log 43200
for m in $MOLS; do
    D=$P/$m; src=""
    for s in random long_f30 mcf clari-m clari-h crystaf; do
        [ -e $D/${s}_refined/refine_exp6_tuned.csv ] && src="$src $s=$D/${s}_refined"
    done
    cal="--calibration $D/calibration/compack_calibration.csv --level 15/20 --window 8.0 --energy exp6_tuned"
    $PY -m eval.day_bench.protocol_score $D/score_all.npz ${m^^} $D/ref_all $src --energy exp6_tuned --device cuda \
        > $D/logs/score_all_final.log 2>&1 \
    && $PY -m eval.day_bench.protocol_report $D/score_all.npz $D/report_4groups $src $cal --groups $G \
        > $D/logs/report_4groups_final.log 2>&1 \
    && $PY -m eval.day_bench.protocol_report $D/score_all.npz $D/report_allgroups $src $cal --inside $G \
        > $D/logs/report_allgroups_final.log 2>&1
    stamp "$m final score and reports:$src (exit $?)"
done
stamp "crystaf chain done"
