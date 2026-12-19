#!/bin/bash
# Add one sampler to every molecule's scores without rescoring the others (2026-12-19): per molecule, draw (only when
# NEWCK is set: our model from that checkpoint), relax, then protocol_score --append into score_all.npz. The old
# score_all.npz is kept as score_history/score_all_before_<LAB>.npz; DROP labels (a sampler this one supersedes) lose
# their rows in the merged file. A molecule whose score_all.npz predates the Dec 17 rebuild check (rescore_dec19.sh
# redoes those) is drawn and relaxed but not appended until it is rescored: passes repeat every 20 min while any
# molecule waits, at most MAXPASS (default 30) passes, then the waiting molecules are stamped and left. One process.
# usage: LAB=long_ctl NEWCK=D:/.../ckpt.pt NEWCFG=configs/exp6_dec11/long_ctl.yaml DROP=long_f30 bash sampler_append.sh
#        LAB=clari-m bash sampler_append.sh          (draws already made by worker_v2.sh pass 2)
#        [MOLS="a b"] [DRY=1]
export PATH=/usr/bin:/mingw64/bin:$PATH
source "$(dirname "$0")/env.sh"
[ -n "$LAB" ] || { echo "sampler_append: LAB is required"; exit 2; }
if [ -n "$NEWCK" ]; then
    [ -s "$NEWCK" ] || { echo "sampler_append: no checkpoint at $NEWCK"; exit 2; }
    [ -s "$NEWCFG" ] || { echo "sampler_append: no config at $NEWCFG"; exit 2; }
fi
exec >> $P/append_$LAB.log 2>&1
run() { local log=$1; shift; if [ -n "$DRY" ]; then echo "  DRY: $* > $log 2>&1"; return 0; fi; "$@" > "$log" 2>&1; }
has_files() { [ -d "$1" ] && [ -n "$(ls -A "$1" 2>/dev/null | head -1)" ]; }
nrebuilt() { [ -s "$1" ] || { echo 0; return; }; awk -F, 'NR > 1 && $3 == "True"' "$1" | wc -l; }
conf() { cat $P/$1/ref_all/conformer.txt; }
old_schema() { $PY -c "import numpy as np, sys; sys.exit(0 if 'dropped_kind' not in np.load('$1').files else 1)"; }
stamp "append $LAB${NEWCK:+ (draws from $NEWCK)}${DROP:+, dropping $DROP}${DRY:+, DRY}: $(echo $MOLS | wc -w) molecules"
todo=$MOLS
for pass in $(seq 1 ${MAXPASS:-30}); do
waiting=""
for m in $todo; do
    D=$P/$m
    [ -s $D/score_all.npz ] || { stamp "$m: no score_all.npz, skipped"; continue; }
    if [ -n "$NEWCK" ] && ! has_files $D/$LAB/cifs; then
        run $D/logs/samples_$LAB.log $PY -m eval.day_bench.protocol_model $D/$LAB ${m^^} "$(conf $m)" $NEWCK $NEWCFG \
            500 0 --weights csd --device cpu
        stamp "$m $LAB sampled (exit $?): $(ls $D/$LAB/cifs 2>/dev/null | wc -l) samples"
    fi
    has_files $D/$LAB/cifs || { stamp "$m $LAB: no samples, skipped"; continue; }
    if [ "$(nrebuilt $D/${LAB}_refined/refine_exp6_tuned.csv)" -lt 1 ]; then
        run $D/logs/refine_$LAB.log $PY -m eval.day_bench.protocol_refine $D/$LAB $D/${LAB}_refined ${m^^} \
            "$(conf $m)" $REFINE
        stamp "$m $LAB refined (exit $?): $(nrebuilt $D/${LAB}_refined/refine_exp6_tuned.csv) rows rebuilt and refined"
    fi
    [ "$(nrebuilt $D/${LAB}_refined/refine_exp6_tuned.csv)" -ge 1 ] || { stamp "$m $LAB: nothing refined"; continue; }
    if [ -e $D/score_history/score_all_before_$LAB.npz ]; then stamp "$m $LAB: already appended"; continue; fi
    if old_schema $D/score_all.npz; then waiting="$waiting $m"; continue; fi
    run $D/logs/score_append_$LAB.log $PY -m eval.day_bench.protocol_score $D/score_new_$LAB.npz ${m^^} $D/ref_all \
        $LAB=$D/${LAB}_refined --energy exp6_tuned --device cpu --append $D/score_all.npz ${DROP:+--drop $DROP}
    rc=$?
    [ -n "$DRY" ] && continue
    if [ $rc -eq 0 ] && grep -q '^wrote ' $D/logs/score_append_$LAB.log && [ -s $D/score_new_$LAB.npz ]; then
        mkdir -p $D/score_history
        mv $D/score_all.npz $D/score_history/score_all_before_$LAB.npz && mv $D/score_new_$LAB.npz $D/score_all.npz
        stamp "$m $LAB appended: $(grep -h '^merge:' $D/logs/score_append_$LAB.log | tail -1)"
    else
        stamp "$m $LAB append FAILED (exit $rc): $(tail -1 $D/logs/score_append_$LAB.log)"
    fi
done
[ -z "$waiting" ] && break
stamp "pass $pass: waiting for the rescore of$waiting"
todo=$waiting
[ -n "$DRY" ] && break
sleep 1200
done
[ -n "$waiting" ] && stamp "gave up waiting after ${MAXPASS:-30} passes:$waiting (not appended)"
stamp "append $LAB done"
