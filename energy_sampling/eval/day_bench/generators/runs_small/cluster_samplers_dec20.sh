#!/bin/bash
# Bring the four periodic cluster samplers (CrystAF-UMA, MolCrystalFlow, Packora-L, SALA; raw draws made on Torch from
# the *_cluster kits, pulled by Globus to $PULL) into every molecule's scores (owner 2026-12-20: run locally overnight).
# Several copies of this script run at once; each claims work items with an atomic mkdir, so no item runs twice:
#   1. relax: per (sampler, molecule): copy the raw draws to <mol>/p1gen/raw_<s>, collect them into <mol>/<s>/cifs
#      (SALA: fit Day's conformer first, as in the Dec 15 panel), then protocol_refine on DEVICE.
#   2. score: once no relax item is left unclaimed or running (at most 16 h) and the fix chain has stamped
#      "fixes dec19 done" (at most 16 h; it appends Clari-M to the same score files), per molecule:
#      LAB=<s> sampler_append.sh for each of the four samplers in turn.
# Stops at once if the RAM guard has stopped anything. A failed item is stamped and left; the rest go on.
# usage: DEVICE=cpu|cuda WORKER=<name> bash cluster_samplers_dec20.sh      [DRY=1] [MOLS="a b"] [START_AFTER_CLARI=1]
export PATH=/usr/bin:/mingw64/bin:$PATH
source "$(dirname "$0")/env.sh"
HERE=eval/day_bench/generators/runs_small
PULL=D:/crystal_datasets/cluster_pull_dec20
DEVICE=${DEVICE:-cpu}; WORKER=${WORKER:-$DEVICE}
[ "$DEVICE" = cuda ] && { export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; DEV="--device cuda --vram 0.3"; } \
    || DEV="--device cpu"
SAMPLERS="mcf crystaf sala packora"   # in the order their Globus pulls finish
declare -A SRC=([crystaf]=crystaf [mcf]=molcrystalflow [packora]=packora [sala]=sala)
CL=$P/_claims_dec20${DRY:+_dry}; mkdir -p $CL
exec >> $P/cluster_samplers_dec20.log 2>&1
say() { stamp "[$WORKER] $*"; }
guard_tripped() { grep -q "stopping" $P/ram_guard_dec20.log 2>/dev/null; }
run() { local log=$1; shift; if [ -n "$DRY" ]; then echo "  DRY: $* > $log 2>&1"; return 0; fi; "$@" > "$log" 2>&1; }
nrebuilt() { [ -s "$1" ] || { echo 0; return; }; awk -F, 'NR > 1 && $3 == "True"' "$1" | wc -l; }
nfiles() { ls "$1" 2>/dev/null | wc -l; }

relax() {  # $1 sampler, $2 molecule
    local s=$1 m=$2 D=$P/$2 R=$P/$2/p1gen/raw_$1 S="$PULL/${SRC[$1]}/$2/p1gen/raw_$1" raws="" z rc
    [ "$(nrebuilt $D/${s}_refined/refine_exp6_tuned.csv)" -ge 1 ] && { say "$m $s: already relaxed"; return 0; }
    [ -d "$S" ] || { say "$m $s: no pulled draws at $S"; return 1; }
    [ -n "$DRY" ] || { mkdir -p $D/p1gen $D/logs; rm -rf "${R:?}" "${D:?}/$s" "${D:?}/${s}_refined"; cp -r "$S" $R; }
    case $s in
        crystaf) for z in 2 4 8; do raws="$raws,$R/z$z"; done
                 run $D/logs/${s}_collect.log $PY -m eval.day_bench.protocol_p1gen collect clari ${raws#,} $D/$s ;;
        packora) for z in 2 4 8; do raws="$raws,$R/z$z/cifs"; done
                 run $D/logs/${s}_collect.log $PY -m eval.day_bench.protocol_p1gen collect clari ${raws#,} $D/$s ;;
        mcf)     for z in 2 4 8; do raws="$raws,$R/z$z/mol/generated/crystals_z$z.xyz"; done
                 run $D/logs/${s}_collect.log $PY -m eval.day_bench.protocol_p1gen collect mcf ${raws#,} $D/$s ;;
        sala)    run $D/logs/${s}_fit.log $PY -m eval.day_bench.conformer_fit $R $D/$s $D/p1gen/conformer.xyz ;;
    esac
    rc=$?
    say "$m $s collected (exit $rc): $(nfiles $D/$s/cifs) samples"
    [ -n "$DRY" ] || [ "$(nfiles $D/$s/cifs)" -gt 0 ] || return 1
    guard_tripped && return 1
    run $D/logs/refine_$s.log $PY -m eval.day_bench.protocol_refine $D/$s $D/${s}_refined ${m^^} \
        "$(cat $D/ref_all/conformer.txt)" $REFINE $DEV
    rc=$?
    say "$m $s refined on $DEVICE (exit $rc): $(nrebuilt $D/${s}_refined/refine_exp6_tuned.csv) rows rebuilt and refined"
    return $rc
}

if [ -n "$START_AFTER_CLARI" ]; then  # an extra worker: start once Clari-M's draws are done (at most 12 h)
    t=0; until grep -q "clari-m dec19 done" $P/worker_v2_0.log; do
        [ $t -ge 43200 ] && { say "Clari-M not done after 12 h: extra worker not started"; exit 1; }
        sleep 300; t=$((t + 300)); done
fi
say "start: device $DEVICE${DRY:+, DRY}; $(echo $MOLS | wc -w) molecules x $(echo $SAMPLERS | wc -w) samplers"
for s in $SAMPLERS; do
    t=0; until [ -e $PULL/${SRC[$s]}/PULLED ] || [ -n "$DRY" ]; do  # written by pull_wait_dec20.sh once Globus succeeds
        [ $t -ge 36000 ] && { say "$s: pull not finished after 10 h, skipped"; continue 2; }
        sleep 120; t=$((t + 120)); done
    for m in $MOLS; do
    guard_tripped && { say "RAM guard stopped day_bench jobs: exit"; exit 1; }
    mkdir $CL/relax_${s}_$m 2>/dev/null || continue
    relax $s $m; echo $? > $CL/relax_${s}_$m/rc
    done
done
say "relax items all claimed"

# wait: every claimed relax item finished (rc file), and the fix chain done; each bounded at 16 h
t=0; while [ $t -lt 57600 ]; do
    open=0; for c in $CL/relax_*; do [ -e $c/rc ] || open=$((open + 1)); done
    [ $open -eq 0 ] && break; sleep 120; t=$((t + 120))
done
[ $open -eq 0 ] || say "WARNING: $open relax items still running after 16 h; scoring what is relaxed"
t=0; until sed -n '/real restart below/,$p' $P/fixes_dec19.log | grep -q "fixes dec19 done"; do
    [ $t -ge 57600 ] && { say "fix chain not done after 16 h: no scoring (it appends to the same files)"; exit 1; }
    [ -n "$DRY" ] && { say "DRY: would wait for the fix chain"; break; }
    sleep 300; t=$((t + 300))
done

for m in $MOLS; do
    guard_tripped && { say "RAM guard stopped day_bench jobs: exit"; exit 1; }
    mkdir $CL/score_$m 2>/dev/null || continue
    for s in $SAMPLERS; do
        if [ -n "$DRY" ]; then say "DRY: LAB=$s MOLS=$m MAXPASS=1 sampler_append.sh"; continue; fi
        LAB=$s MOLS=$m MAXPASS=1 bash $HERE/sampler_append.sh
        say "$m $s: $(grep " $m $s " $P/append_$s.log | tail -1 | cut -c 21-)"
    done
    echo 0 > $CL/score_$m/rc
done
say "done"
