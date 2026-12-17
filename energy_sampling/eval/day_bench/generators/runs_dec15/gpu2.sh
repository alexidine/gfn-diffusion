#!/bin/bash
# second GPU chain, after the CrystAF chain's generation (at most 3 h): SALA on the six (CSD space-group allocation
# over the four groups, Z' = 1: 2: 101, 14: 248, 19: 119, 61: 32), then Packora-L (p1gen Z plan) molecule by molecule,
# starting no new molecule after 07:00; each relaxed on the GPU (30%); then every molecule rescored with all samplers.
source "$(dirname "$0")/env.sh"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
SPY=/c/Users/mikem/venvs/sala/Scripts/python.exe
KPY=/c/Users/mikem/venvs/packora/Scripts/python.exe
KRUN=$ROOT/eval/day_bench/generators/packora_run.py
late() { local h=$(date +%H%M); [ $h -ge 0700 ] && [ $h -lt 1800 ]; }
t=0; while ! grep -q "fowbau crystaf refined" $(dirname "$0")/crystaf.log 2>/dev/null && [ $t -lt 10800 ]; do sleep 60; t=$((t + 60)); done
stamp "start (CrystAF generation finished or 3 h passed)"
refine() { local D=$P/$1 CONF; CONF=$(cat $P/$1/ref/conformer.txt)
    $PY -m eval.day_bench.protocol_refine $D/$2 $D/$2_refined ${1^^} "$CONF" $REFINE --device cuda --vram 0.3 \
        > $D/logs/refine_$2.log 2>&1; stamp "$1 $2 refined (exit $?)"; }
for m in $MOLS; do
    D=$P/$m; R=$D/p1gen/raw_sala; SMI=$(cat $D/p1gen/smiles.txt)
    [ -e $D/sala_refined/refine_exp6_tuned.csv ] && continue
    for gn in 2:101 14:248 19:119 61:32; do
        g=${gn%:*}; n=${gn#*:}
        [ -d $R/sg$g ] && continue
        $SPY eval/day_bench/generators/sala_run.py "$SMI" $g $n $((g * 1000)) $ROOT/$R/sg$g > $D/logs/sala_sg$g.log 2>&1 \
            || stamp "$m sala sg$g FAILED"
    done
    rm -rf "${D:?}/sala"
    $PY -m eval.day_bench.conformer_fit $R $D/sala $D/p1gen/conformer.xyz > $D/logs/sala_fit.log 2>&1
    stamp "$m sala: $(tail -1 $D/logs/sala_fit.log)"
    refine $m sala
done
for m in $MOLS; do
    late && { stamp "07:00 passed: no new Packora molecule"; break; }
    D=$P/$m; R=$D/p1gen/raw_packora; SMI=$(cat $D/p1gen/smiles.txt)
    [ -e $D/packora_refined/refine_exp6_tuned.csv ] && continue
    for zn in 2:142 4:328 8:30; do
        z=${zn%:*}; n=${zn#*:}
        ( cd /c/Users/mikem/Projects/mxt_gfn/external_generators/packora && \
          PACKORA_DATA_ROOT=C:/Users/mikem/Projects/mxt_gfn/external_generators/packora_data \
          $KPY $KRUN --smiles "$SMI" --name ${m^^} --out $ROOT/$R/z$z --n $n --z $z --seed0 $((z * 100000)) --mem_frac 0.15 ) \
            > $D/logs/packora_z$z.log 2>&1 || stamp "$m packora z$z FAILED"
    done
    $PY -m eval.day_bench.protocol_p1gen collect clari $R/z2/cifs,$R/z4/cifs,$R/z8/cifs $D/packora > $D/logs/packora_collect.log 2>&1
    stamp "$m packora samples: $(ls $D/packora/cifs 2>/dev/null | wc -l)"
    refine $m packora
done
# final: wait for the CPU chains and the CrystAF chain's own final pass (each at most 2 h more), then rescore everything
t=0; while { ! grep -q "packflow chain done" $(dirname "$0")/packflow.log || ! grep -q "crystaf chain done" $(dirname "$0")/crystaf.log; } 2>/dev/null && [ $t -lt 7200 ]; do sleep 60; t=$((t + 60)); done
for m in $MOLS; do
    D=$P/$m; src=""
    for s in random long_f30 mcf clari-m clari-h crystaf packora sala packflow; do
        [ -e $D/${s}_refined/refine_exp6_tuned.csv ] && src="$src $s=$D/${s}_refined"
    done
    cal="--calibration $D/calibration/compack_calibration.csv --level 15/20 --window 8.0 --energy exp6_tuned"
    $PY -m eval.day_bench.protocol_score $D/score_all.npz ${m^^} $D/ref_all $src --energy exp6_tuned --device cuda \
        > $D/logs/score_all_final2.log 2>&1 \
    && $PY -m eval.day_bench.protocol_report $D/score_all.npz $D/report_4groups $src $cal --groups $G \
        > $D/logs/report_4groups_final2.log 2>&1 \
    && $PY -m eval.day_bench.protocol_report $D/score_all.npz $D/report_allgroups $src $cal --inside $G \
        > $D/logs/report_allgroups_final2.log 2>&1
    stamp "$m final2 score and reports:$src (exit $?)"
done
stamp "gpu2 chain done"
