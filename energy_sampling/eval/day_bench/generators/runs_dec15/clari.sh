#!/bin/bash
# one CPU process: Clari model ($1: clari-m | clari-h) on the molecules given after it, 3 threads, CPU only.
# Writes $P/<mol>/clari-<m|h>/cifs and the marker $P/<mol>/clari-<m|h>.done.
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
model=$1; shift
tag=${model#clari-}
for m in "$@"; do
    D=$P/$m; R=$D/p1gen/raw_clari-$tag; S=$D/clari-$tag
    [ -e $D/clari-$tag.done ] && { stamp "$m $model done before"; continue; }
    raws=""
    for z in 2 4 8; do
        $CLARI --config $D/p1gen/clari_$z.json --model $model --output-dir $R/z$z --batch-size 25 --device cpu \
            --torch-threads 3 --seed $((z * 1000)) --no-pbar > $D/logs/clari-${tag}_z$z.log 2>&1 \
            || { stamp "$m $model z$z FAILED (log $D/logs/clari-${tag}_z$z.log)"; continue; }
        raws="$raws,$R/z$z/cifs"
    done
    $PY -m eval.day_bench.protocol_p1gen collect clari ${raws#,} $S > $D/logs/clari-${tag}_collect.log 2>&1 \
        && date -Is > $D/clari-$tag.done
    stamp "$m $model: $(ls $S/cifs 2>/dev/null | wc -l) samples"
done
