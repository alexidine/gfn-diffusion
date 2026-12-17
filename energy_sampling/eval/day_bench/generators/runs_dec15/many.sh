#!/bin/bash
# many-draw run (Dec 16, owner go): 5,000 fresh long_f30 draws per molecule (seed 1), relaxed and scored with the
# original 500 against the all-group reference; four-group report. One molecule at a time, small GPU share (another
# session's toy battery holds ~12 GB). Every step is a plain sequential call; nothing waits on anything else.
source "$(dirname "$0")/env.sh"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V=${VRAM:-0.15}
for m in ${MANY_MOLS:-$MOLS}; do
    D=$P/$m; CONF=$(cat $D/ref/conformer.txt)
    [ -d $D/long_f30_5k/cifs ] || $PY -m eval.day_bench.protocol_model $D/long_f30_5k ${m^^} "$CONF" $CK $CFG 5000 1 \
        --weights csd --device cuda --vram $V > $D/logs/samples_long_f30_5k.log 2>&1
    stamp "$m long_f30_5k draws: $(ls $D/long_f30_5k/cifs 2>/dev/null | wc -l)"
    [ -e $D/long_f30_5k_refined/refine_exp6_tuned.csv ] || $PY -m eval.day_bench.protocol_refine $D/long_f30_5k \
        $D/long_f30_5k_refined ${m^^} "$CONF" $REFINE --device cuda --vram $V > $D/logs/refine_long_f30_5k.log 2>&1
    stamp "$m long_f30_5k refined (exit $?)"
    src="long_f30=$D/long_f30_refined long_f30_5k=$D/long_f30_5k_refined"
    cal="--calibration $D/calibration/compack_calibration.csv --level 15/20 --window 8.0 --energy exp6_tuned"
    $PY -m eval.day_bench.protocol_score $D/score_5k.npz ${m^^} $D/ref_all $src --energy exp6_tuned --device cuda \
        --vram $V > $D/logs/score_5k.log 2>&1 \
    && $PY -m eval.day_bench.protocol_report $D/score_5k.npz $D/report_5k_4groups $src $cal --groups $G \
        > $D/logs/report_5k_4groups.log 2>&1
    stamp "$m long_f30_5k scored and reported (exit $?)"
done
stamp "many-draw chain done"
