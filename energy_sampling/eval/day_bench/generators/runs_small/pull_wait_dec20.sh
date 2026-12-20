#!/bin/bash
# Waits on the four Globus pulls of the cluster samplers' raw draws (2026-12-20) and writes <PULL>/<sampler>/PULLED once
# a pull has SUCCEEDED, which releases that sampler in cluster_samplers_dec20.sh. A pull that fails or is still running
# after 10 h gets no marker (its sampler is then skipped). log: <P>/cluster_samplers_dec20.log
export PATH=/usr/bin:/mingw64/bin:$PATH
source "$(dirname "$0")/env.sh"
G=/c/Users/mikem/venvs/globus/Scripts/globus.exe; PULL=/d/crystal_datasets/cluster_pull_dec20
exec >> $P/cluster_samplers_dec20.log 2>&1
for st in molcrystalflow:a4351a23-fcbf-11f1-816c-0afff8405ccd crystaf:a3029647-fcbf-11f1-8740-0afff8405ccd \
          sala:a5498df0-fcbf-11f1-a048-0effe8d0743d packora:a64ba4da-fcbf-11f1-809d-0afff8405ccd; do
    s=${st%%:*}; id=${st#*:}; t=0
    while [ $t -lt 36000 ]; do
        status=$(timeout 55 $G task show $id -F unix 2>/dev/null | awk -F': *' '$1 ~ /^status$/ {print $2}')
        [ -z "$status" ] && status=$(timeout 55 $G task show $id 2>/dev/null | awk -F': *' '/^Status/ {print $2}' | tr -d ' ')
        case "$status" in SUCCEEDED|FAILED|INACTIVE) break;; esac
        sleep 300; t=$((t + 300))
    done
    if [ "$status" = SUCCEEDED ]; then touch $PULL/$s/PULLED; stamp "[pull] $s pulled: $(find $PULL/$s -type f | wc -l) files"
    else stamp "[pull] $s: Globus status '$status' after $((t / 60)) min; no marker, sampler skipped"; fi
done
stamp "[pull] done"
