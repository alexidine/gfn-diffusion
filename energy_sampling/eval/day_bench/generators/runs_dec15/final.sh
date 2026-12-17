#!/bin/bash
# replaces the GPU chain's Clari second pass and the CrystAF chain's final pass (both stopped 05:40 while idle): one
# rescoring of every molecule with every sampler relaxed so far, molecules that are complete first. Relaxes lijfug's
# Clari-H once its marker appears (at most 2 h) and waits for lijfug's Packora relaxation (at most 1 h more). At the
# end writes the line the gpu2 chain's final pass waits on, so the two never score the same molecule at once.
source "$(dirname "$0")/env.sh"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
refine() {  # $1 molecule, $2 sampler
    local D=$P/$1 CONF; CONF=$(cat $P/$1/ref/conformer.txt)
    [ -e $D/$2_refined/refine_exp6_tuned.csv ] && return 0
    [ -d $D/$2/cifs ] || return 1
    $PY -m eval.day_bench.protocol_refine $D/$2 $D/$2_refined ${1^^} "$CONF" $REFINE --device cuda --vram 0.3 \
        > $D/logs/refine_$2.log 2>&1
}
score_report() {  # $1 molecule
    local m=$1 D=$P/$1 src="" s cal
    for s in random long_f30 mcf clari-m clari-h crystaf packora sala packflow; do
        [ -e $D/${s}_refined/refine_exp6_tuned.csv ] && src="$src $s=$D/${s}_refined"
    done
    cal="--calibration $D/calibration/compack_calibration.csv --level 15/20 --window 8.0 --energy exp6_tuned"
    $PY -m eval.day_bench.protocol_score $D/score_all.npz ${m^^} $D/ref_all $src --energy exp6_tuned --device cuda \
        > $D/logs/score_all_final1.log 2>&1 \
    && $PY -m eval.day_bench.protocol_report $D/score_all.npz $D/report_4groups $src $cal --groups $G \
        > $D/logs/report_4groups_final1.log 2>&1 \
    && $PY -m eval.day_bench.protocol_report $D/score_all.npz $D/report_allgroups $src $cal --inside $G \
        > $D/logs/report_allgroups_final1.log 2>&1
    stamp "$m final1 score and reports:$src (exit $?)"
}
for m in dunven xdhurc fowbau dihixl mexcup; do score_report $m; done
wait_for $P/lijfug/clari-h.done 7200 || stamp "lijfug clari-h: no marker after 2 h; scored without it"
refine lijfug clari-h; stamp "lijfug clari-h refined (exit $?)"
wait_for $P/lijfug/packora_refined/refine_exp6_tuned.csv 3600 || stamp "lijfug packora: not relaxed after 1 h; scored without it"
score_report lijfug
stamp "final1 done"
echo "[$(date '+%H:%M:%S')] crystaf chain done (final pass superseded by final1)" >> $(dirname "$0")/crystaf.log
