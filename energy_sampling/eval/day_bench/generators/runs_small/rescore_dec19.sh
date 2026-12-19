#!/bin/bash
# Full rescore, with the current scorer, of every molecule whose score_all.npz predates the Dec 17 rebuild check (no
# dropped_kind key): that scorer took a sample's first P1 rebuild without checking its residual, and a few structures
# per molecule were scored as a different crystal (benzen: 3 of ~3,000 random-search rows, rebuild error 1.9-2.2 A;
# the reduced-cell retry rebuilds them to 0.002 A). Sources: the four first-pass samplers only (Clari runs append
# later). The old file is kept as score_history/score_all_pre_dec17.npz. One CPU process.
# usage: [MOLS="a b"] [DRY=1] bash rescore_dec19.sh
export PATH=/usr/bin:/mingw64/bin:$PATH
source "$(dirname "$0")/env.sh"
exec >> $P/rescore_dec19.log 2>&1
old_schema() { $PY -c "import numpy as np, sys; sys.exit(0 if 'dropped_kind' not in np.load('$1').files else 1)"; }
stamp "rescore dec19${DRY:+ (DRY)}"
for m in $MOLS; do
    D=$P/$m
    [ -s $D/score_all.npz ] && old_schema $D/score_all.npz || continue
    src=""
    for s in random random_all long_f30 packflow; do
        [ -e $D/${s}_refined/refine_exp6_tuned.csv ] && src="$src $s=$D/${s}_refined"
    done
    if [ -n "$DRY" ]; then stamp "$m DRY: score$src"; continue; fi
    $PY -m eval.day_bench.protocol_score $D/score_rescored.npz ${m^^} $D/ref_all $src --energy exp6_tuned --device cpu \
        > $D/logs/score_rescore_dec19.log 2>&1
    rc=$?
    if [ $rc -eq 0 ] && grep -q '^wrote ' $D/logs/score_rescore_dec19.log && [ -s $D/score_rescored.npz ]; then
        mkdir -p $D/score_history
        mv $D/score_all.npz $D/score_history/score_all_pre_dec17.npz && mv $D/score_rescored.npz $D/score_all.npz
        stamp "$m rescored: $(grep -h 'structures rebuilt in' $D/logs/score_rescore_dec19.log | cut -c1-160)"
    else
        stamp "$m rescore FAILED (exit $rc): $(tail -1 $D/logs/score_rescore_dec19.log)"
    fi
done
stamp "rescore dec19 done"
