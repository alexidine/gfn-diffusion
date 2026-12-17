#!/bin/bash
# side GPU process (05:15): relax the Clari-H samples that are ready while the GPU chain waits on lijfug; reverse order
# of the chain's queue, dihixl left to the chain so the two never relax the same molecule. Scoring stays with the chains.
source "$(dirname "$0")/env.sh"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
refine() {  # $1 molecule, $2 sampler
    local D=$P/$1 CONF; CONF=$(cat $P/$1/ref/conformer.txt)
    [ -e $D/$2_refined/refine_exp6_tuned.csv ] && return 0
    [ -d $D/$2/cifs ] || return 1
    $PY -m eval.day_bench.protocol_refine $D/$2 $D/$2_refined ${1^^} "$CONF" $REFINE --device cuda --vram 0.3 \
        > $D/logs/refine_$2.log 2>&1
}
for m in ${SIDE_MOLS:-fowbau xdhurc dunven}; do refine $m clari-h; stamp "$m clari-h refined by the side process (exit $?)"; done
