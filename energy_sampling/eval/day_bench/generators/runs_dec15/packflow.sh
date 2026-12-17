#!/bin/bash
# CPU process: PackFlow (packflow-pa, README defaults: 100 steps, temperature 1.0; no seed option) on the six, the
# p1gen Z plan (2: 142, 4: 328, 8: 30); Day's conformer fitted onto its heavy atoms (conformer_fit); relaxed on CPU.
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PF=/c/Users/mikem/venvs/packflow/Scripts/packflow.exe
PFM=C:/Users/mikem/Projects/mxt_gfn/external_generators/packflow_ckpt/packflow-pa/best_model.pt
for m in $MOLS; do
    D=$P/$m; R=$D/p1gen/raw_packflow; SMI=$(cat $D/p1gen/smiles.txt)
    [ -e $D/packflow.done ] && continue
    for zn in 2:142 4:328 8:30; do
        z=${zn%:*}; n=${zn#*:}
        [ -d $R/z$z ] && [ $(ls $R/z$z | wc -l) -ge $n ] && continue
        $PF predict --smiles "$SMI" --model $PFM --n_samples $n --n_steps 100 --temperature 1.0 --z $z --device cpu \
            --out_dir $ROOT/$R/z$z > $D/logs/packflow_z$z.log 2>&1 || stamp "$m packflow z$z FAILED"
    done
    rm -rf "${D:?}/packflow"
    $PY -m eval.day_bench.conformer_fit $R $D/packflow $D/p1gen/conformer.xyz > $D/logs/packflow_fit.log 2>&1
    stamp "$m packflow: $(tail -1 $D/logs/packflow_fit.log)"
    CONF=$(cat $D/ref/conformer.txt)
    $PY -m eval.day_bench.protocol_refine $D/packflow $D/packflow_refined ${m^^} "$CONF" $REFINE --device cpu \
        > $D/logs/refine_packflow.log 2>&1 && date -Is > $D/packflow.done
    stamp "$m packflow refined"
done
stamp "packflow chain done"
