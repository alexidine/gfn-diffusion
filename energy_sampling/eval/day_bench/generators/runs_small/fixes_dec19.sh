#!/bin/bash
# The dec17 fix package (owner-approved; rerun_fixes.sh never ran) applied on 2026-12-19 without rerunning everything:
# starts once rescore_dec19.sh has logged 'rescore dec19 done' AND the long_ctl run (long_ctl_dec19.sh) has finished,
# so no two jobs ever write one molecule's score_all.npz (checked every 5 min, at most 16 h, else exits 1); one CPU
# process. Last, once worker_v2's Clari-M pass has logged 'clari-m dec19 done' (at most 30 h more), Clari-M is appended
# to every molecule (sampler_append.sh, LAB=clari-m). Nothing is deleted: superseded outputs move under $P/_superseded.
#   b. PackFlow placements refitted with the graph-scale ladder (conformer_fit) for every molecule with raw PackFlow
#      output; where the placed set differs, packflow/ and packflow_refined/ move aside, the new placements become
#      packflow/, and packflow is re-relaxed and appended to score_all.npz (sampler_append.sh, LAB=packflow).
#   a. cychex and trizin (their reference rebuild changed with day_landscape.untied): ref_all's refine csv and depth_*,
#      every *_refined folder but long_ctl_refined and clari-*_refined (made after the fix), score_all.npz and
#      calibration/ move to $P/_superseded/<mol>_frame_tie_dec19/; then the reference and random, random_all and
#      packflow are re-relaxed, scored together (with long_ctl when relaxed), and calibrated (COMPACK, started only
#      with >= 12 GB RAM free, checked every 5 min for at most 2 h); long_ctl is then drawn/relaxed/appended by
#      sampler_append.sh. The superseded long_f30 is not redone for them.
# ethlen and kemzil are left out (owner decision pending).  usage: [DRY=1] bash fixes_dec19.sh   log: $P/fixes_dec19.log
export PATH=/usr/bin:/mingw64/bin:$PATH
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
exec >> $P/fixes_dec19.log 2>&1
SUP=$P/_superseded
FRAME_MOLS="cychex trizin"
WORK=$(echo $MOLS | tr ' ' '\n' | grep -v -x -e ethlen -e kemzil | tr '\n' ' ')
act() { if [ -n "$DRY" ]; then echo "  DRY: $*"; else "$@"; fi; }
has_files() { [ -d "$1" ] && [ -n "$(ls -A "$1" 2>/dev/null | head -1)" ]; }
nrebuilt() { [ -s "$1" ] || { echo 0; return; }; awk -F, 'NR > 1 && $3 == "True"' "$1" | wc -l; }
conf() { cat $P/$1/ref_all/conformer.txt; }
aside() { [ -e "$1" ] || return 0; act mkdir -p "$2" && act mv "$1" "$2/"; }
free_gb() { powershell.exe -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)" | tr -d '\r'; }

ready() {  # the rescore and the long_ctl run have both finished (the long_ctl log's first 'done' line is a DRY run's)
    tail -1 $P/rescore_dec19.log | grep -q "rescore dec19 done" && tail -1 $P/append_long_ctl.log | grep -q "append long_ctl done" \
        && [ "$(grep -c 'append long_ctl done' $P/append_long_ctl.log)" -ge 2 ]
}
stamp "fixes dec19${DRY:+ (DRY)}: waiting for the rescore and the long_ctl run"
for i in $(seq 1 192); do ready && break; [ -n "$DRY" ] && break; sleep 300; done
ready || [ -n "$DRY" ] || { stamp "rescore or long_ctl run not done after 16 h: exit"; exit 1; }

stamp "b. PackFlow placements refitted with the graph-scale ladder"
replaced=""
for m in $WORK; do
    D=$P/$m; stage=$SUP/packflow_refit_dec19/$m; dest=$SUP/${m}_packflow_graph_scale_dec19
    has_files $D/p1gen/raw_packflow || { stamp "  $m: no raw PackFlow output"; continue; }
    [ -e $dest ] && { stamp "  $m: already replaced"; replaced="$replaced $m"; continue; }  # a rerun still appends it
    if [ ! -s $stage/fit.csv ]; then
        act mkdir -p $SUP/packflow_refit_dec19
        if [ -n "$DRY" ]; then echo "  DRY: conformer_fit $D/p1gen/raw_packflow -> $stage"; continue; fi
        $PY -m eval.day_bench.conformer_fit $D/p1gen/raw_packflow $stage $D/p1gen/conformer.xyz > $stage.log 2>&1
        rc=$?
        stamp "  $m packflow refit (exit $rc): $(tail -1 $stage.log)"
        [ $rc -eq 0 ] || continue
    fi
    cmp=$($PY -c "
import csv, sys
placed = lambda p: {r['file'] for r in csv.DictReader(open(p)) if r['ok'] == 'True'}
try:
    old = placed(sys.argv[1])
except FileNotFoundError:
    old = set()
new = placed(sys.argv[2])
print(('same' if old == new else 'differ') + f': {len(old)} placed before, {len(new)} now')
" $D/packflow/fit.csv $stage/fit.csv)
    stamp "  $m packflow placed set $cmp"
    case "$cmp" in
        differ*) aside $D/packflow $dest && aside $D/packflow_refined $dest && act mv $stage $D/packflow \
                     && replaced="$replaced $m" ;;
    esac
done
stamp "  placements replaced:${replaced:- none}"
pf=$(echo $replaced | tr ' ' '\n' | grep -v -x -e cychex -e trizin | tr '\n' ' ')
[ -n "$(echo $pf)" ] && act env LAB=packflow MOLS="$pf" MAXPASS=1 bash $HERE/sampler_append.sh
stamp "  packflow re-relaxed and appended for: ${pf:-none} (see append_packflow.log)"

stamp "a. cychex and trizin redone on the untied reference frame"
for m in $FRAME_MOLS; do
    D=$P/$m; dest=$SUP/${m}_frame_tie_dec19
    if [ ! -e $dest ]; then
        aside $D/ref_all/refine_exp6_tuned.csv $dest/ref_all
        for x in $D/ref_all/depth_*; do aside $x $dest/ref_all; done
        for x in $D/random_refined $D/random_all_refined $D/packflow_refined $D/long_f30_refined $D/score_all.npz \
                 $D/calibration $D/score_history; do aside $x $dest; done
    fi
    if [ "$(nrebuilt $D/ref_all/refine_exp6_tuned.csv)" -lt 1 ]; then
        act $PY -m eval.day_bench.protocol_refine $D/ref_all $D/ref_all ${m^^} "$(conf $m)" --depths 0,500 \
            --energy exp6_tuned --f_tol 1.93 --device cpu > $D/logs/reference_all_refine_dec19.log 2>&1
        stamp "  $m reference refined (exit $?): $(nrebuilt $D/ref_all/refine_exp6_tuned.csv) minima rebuilt"
    fi
    for s in random random_all packflow; do
        [ "$(nrebuilt $D/${s}_refined/refine_exp6_tuned.csv)" -ge 1 ] && continue
        act $PY -m eval.day_bench.protocol_refine $D/$s $D/${s}_refined ${m^^} "$(conf $m)" $REFINE \
            > $D/logs/refine_${s}_dec19.log 2>&1
        stamp "  $m $s refined (exit $?): $(nrebuilt $D/${s}_refined/refine_exp6_tuned.csv) rows rebuilt"
    done
    src=""
    for s in random random_all packflow long_ctl; do
        [ -e $D/${s}_refined/refine_exp6_tuned.csv ] && src="$src $s=$D/${s}_refined"
    done
    act $PY -m eval.day_bench.protocol_score $D/score_all.npz ${m^^} $D/ref_all $src --energy exp6_tuned --device cpu \
        > $D/logs/score_all_dec19.log 2>&1
    stamp "  $m scored (exit $?):$src | $(grep -h 'structures rebuilt in' $D/logs/score_all_dec19.log 2>/dev/null | cut -c1-120)"
    for i in $(seq 1 24); do [ -n "$DRY" ] || [ "$(free_gb)" -ge 12 ] && break; sleep 300; done
    act $PY -m eval.day_bench.protocol_compack $D/score_all.npz $D/calibration --per_bin 12 --workers 1 \
        > $D/logs/calibration_dec19.log 2>&1
    stamp "  $m calibration (exit $?): $(grep -h '15/20' $D/logs/calibration_dec19.log 2>/dev/null | tail -1)"
done
act env LAB=long_ctl NEWCK=D:/crystal_datasets/cluster_pull_dec19/exp6_dec11_long_ctl_exp6-store_train_framefix-T2.5-a858dc_step385000.pt \
    NEWCFG=configs/exp6_dec11/long_ctl.yaml DROP=long_f30 MOLS="$FRAME_MOLS" MAXPASS=1 bash $HERE/sampler_append.sh
stamp "Clari-M: waiting for its draws and relaxation (worker_v2_0.log 'clari-m dec19 done', at most 30 h)"
for i in $(seq 1 360); do grep -q "clari-m dec19 done" $P/worker_v2_0.log && break; [ -n "$DRY" ] && break; sleep 300; done
if grep -q "clari-m dec19 done" $P/worker_v2_0.log || [ -n "$DRY" ]; then
    act env LAB=clari-m MAXPASS=1 bash $HERE/sampler_append.sh
    stamp "Clari-M appended (see append_clari-m.log)"
else
    stamp "Clari-M not finished after 30 h: not appended"
fi
stamp "fixes dec19 done"
