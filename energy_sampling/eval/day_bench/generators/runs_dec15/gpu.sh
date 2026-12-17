#!/bin/bash
# the GPU chain: long_f30 draws, MolCrystalFlow samples, then relaxation (GPU, 30% of memory) and scoring of every
# sampler whose samples exist, per molecule; a second pass picks up the Clari samples once their markers appear.
source "$(dirname "$0")/env.sh"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m in $MOLS; do
    D=$P/$m; CONF=$(cat $D/ref/conformer.txt)
    [ -d $D/long_f30/cifs ] || $PY -m eval.day_bench.protocol_model $D/long_f30 ${m^^} "$CONF" $CK $CFG 500 0 \
        --weights csd --device cuda --vram 0.3 > $D/logs/samples_long_f30.log 2>&1
    stamp "$m long_f30 draws: $(ls $D/long_f30/cifs 2>/dev/null | wc -l)"
done
for m in $MOLS; do
    D=$P/$m; R=$D/p1gen/raw_mcf; raws=""
    [ -d $D/mcf/cifs ] && continue
    for zn in 2:142 4:328 8:30; do
        z=${zn%:*}; n=${zn#*:}
        ( cd $MCFDIR && PATH="/c/Users/mikem/venvs/molcrystalflow/Scripts:$PATH" $MCFPY -m molcrystalflow_gen.packing_gen \
            --xyz $ROOT/$D/p1gen/conformer.xyz --ckpt_path $MCFCKPT --z_values $z --num_samples $n --axis_flip \
            --seed $((z * 1000)) --output_dir $ROOT/$R/z$z --formula mol --device cuda ) > $D/logs/mcf_z$z.log 2>&1 \
            || { stamp "$m mcf z$z FAILED"; continue; }
        raws="$raws,$R/z$z/mol/generated/crystals_z$z.xyz"
    done
    $PY -m eval.day_bench.protocol_p1gen collect mcf ${raws#,} $D/mcf > $D/logs/mcf_collect.log 2>&1
    stamp "$m mcf samples: $(ls $D/mcf/cifs 2>/dev/null | wc -l)"
done
refine() {  # $1 molecule, $2 sampler
    local D=$P/$1 CONF; CONF=$(cat $P/$1/ref/conformer.txt)
    [ -e $D/$2_refined/refine_exp6_tuned.csv ] && return 0
    [ -d $D/$2/cifs ] || return 1
    $PY -m eval.day_bench.protocol_refine $D/$2 $D/$2_refined ${1^^} "$CONF" $REFINE --device cuda --vram 0.3 \
        > $D/logs/refine_$2.log 2>&1
}
score_report() {  # $1 molecule; scores and reports every refined sampler against the all-group reference
    local m=$1 D=$P/$1 src="" s cal
    for s in random long_f30 mcf clari-m clari-h; do
        [ -e $D/${s}_refined/refine_exp6_tuned.csv ] && src="$src $s=$D/${s}_refined"
    done
    cal="--calibration $D/calibration/compack_calibration.csv --level 15/20 --window 8.0 --energy exp6_tuned"
    $PY -m eval.day_bench.protocol_score $D/score_all.npz ${m^^} $D/ref_all $src --energy exp6_tuned --device cuda \
        > $D/logs/score_all_overnight.log 2>&1 \
    && $PY -m eval.day_bench.protocol_report $D/score_all.npz $D/report_4groups $src $cal --groups $G \
        > $D/logs/report_4groups_overnight.log 2>&1 \
    && $PY -m eval.day_bench.protocol_report $D/score_all.npz $D/report_allgroups $src $cal --inside $G \
        > $D/logs/report_allgroups_overnight.log 2>&1
    stamp "$m scored and reported:$src (exit $?)"
}
for m in $MOLS; do
    for s in long_f30 mcf; do refine $m $s; stamp "$m $s refined (exit $?)"; done
    # the all-group reference is relaxed by the earlier chain; wait for it, at most 3 h
    wait_for $P/$m/ref_all/refine_exp6_tuned.csv 10800 || { stamp "$m: no all-group reference after 3 h; skipped"; continue; }
    wait_for $P/$m/report_allgroups 600
    score_report $m
done
# second pass: Clari samples, as their markers appear (at most 12 h for the last one)
for s in clari-m clari-h; do
    for m in $MOLS; do
        wait_for $P/$m/$s.done 43200 || { stamp "$m $s: not ready after 12 h; skipped"; continue; }
        refine $m $s; stamp "$m $s refined (exit $?)"
        score_report $m
    done
done
stamp "GPU chain done"
