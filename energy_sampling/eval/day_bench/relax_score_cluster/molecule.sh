#!/bin/bash
# One molecule of run.sbatch, inside the container: molecule.sh MOL WORK DRAWS JOBDIR
# SMOKE=1: first compare 24 relaxed draws with the local run's energies. Nothing is deleted: JOBDIR is new per job and a
# failed attempt's folder is renamed. Environment: SAMPLERS, the samplers to relax (default the four of run.sbatch); SCORE, the
# relaxed samplers to score (default Clari-M from inputs.tar and SAMPLERS); INPUTS, the inputs archive.
MOL=${1:?}; WORK=${2:?}; DRAWS=${3:?}; RUN=${4:?}
INPUTS=${INPUTS:-${WORK}/inputs.tar}; SAMPLERS=${SAMPLERS:-crystaf mcf packora sala}; SCORE=${SCORE:-clari-m ${SAMPLERS}}
D=${RUN}/${MOL}; L=${D}/logs; OUT=${WORK}/results
declare -A SRC=([crystaf]=crystaf [mcf]=molcrystalflow [packora]=packora [sala]=sala [clari-h]=clari [clari-m]=clari)
REFINE="--depths 0,10,30,100,300,500 --energy exp6_tuned --f_tol 1.93 --device cpu"
CSV=refine_exp6_tuned.csv
say() { echo "[$(date '+%H:%M:%S')] ${MOL} $*"; }
fail() { say "FAIL: $*"; echo "FAIL ${MOL}: $*" > ${OUT}/${MOL}.check.txt; exit 1; }
nrows() { if [ -s "$1" ]; then awk -F, 'NR > 1 && $3 == "True"' "$1" | wc -l; else echo 0; fi; }
mcf_raw() { local z r=""; for z in 2 4 8; do r="$r,${DRAWS}/molcrystalflow/small_dec17/${MOL}/p1gen/raw_mcf/z$z/mol/generated/crystals_z$z.xyz"; done; echo ${r#,}; }

python -c "import ase, networkx, spglib, torch, rdkit; print('ase', ase.__version__, 'spglib', spglib.__version__, 'torch', torch.__version__, 'rdkit', rdkit.__version__)" \
    || fail "a python package is missing"
[ -e ${D} ] && fail "${D} already exists"
mkdir -p ${RUN}
tar -xf ${INPUTS} -C ${RUN} ${MOL} || fail "${INPUTS} has no ${MOL}"
mkdir -p ${L}
CONF=saved:${D}/reference.json

if [ -n "${SMOKE}" ]; then
    { python -m eval.day_bench.protocol_p1gen collect mcf $(mcf_raw) ${D}/check_raw \
        && python -m eval.day_bench.protocol_refine ${D}/check_raw ${D}/check_refined ${MOL^^} ${CONF} ${REFINE} --limit 24; } \
        > ${L}/smoke.log 2>&1 || { tail -5 ${L}/smoke.log; fail "smoke relaxation"; }
    python - ${D}/check_refined/${CSV} ${D}/mcf_refined/${CSV} <<'PY' || fail "energies differ from the local run"
import csv, sys
import numpy as np
new, old = ({r['file']: r for r in csv.DictReader(open(p)) if r['rebuilt'] == 'True'} for p in sys.argv[1:3])
both = sorted(set(new) & set(old))
raw, end = (np.array([abs(float(new[f][k]) - float(old[f][k])) for f in both]) for k in ('e_0', 'e_500'))
print(f'smoke: {len(both)} draws relaxed here and locally; |energy difference| (kJ/mol per molecule), raw: median '
      f'{np.median(raw):.2e}, max {raw.max():.2e}; relaxed: median {np.median(end):.2e}, max {end.max():.2e}')
# a relaxation can end in another minimum when batches differ, so the relaxed test is on the median
sys.exit(0 if len(both) >= 20 and np.median(raw) < 1e-2 and np.median(end) < .05 else 1)
PY
fi

relax() {  # $1 sampler; two attempts (the optimiser died twice with a segfault on 2026-12-20, and a retry passed)
    local s=$1 R=${DRAWS}/${SRC[$1]}/small_dec17/${MOL}/p1gen/raw_$1 try rc
    [ "$(nrows ${D}/${s}_refined/${CSV})" -ge 1 ] && { say "$s: relaxed locally, kept"; return 0; }
    case $s in
        sala) python -m eval.day_bench.conformer_fit $R ${D}/$s ${D}/conformer.xyz ;;
        mcf) python -m eval.day_bench.protocol_p1gen collect mcf $(mcf_raw) ${D}/$s ;;
        crystaf) python -m eval.day_bench.protocol_p1gen collect clari $R/z2,$R/z4,$R/z8 ${D}/$s ;;
        packora|clari-h|clari-m) python -m eval.day_bench.protocol_p1gen collect clari $R/z2/cifs,$R/z4/cifs,$R/z8/cifs ${D}/$s ;;
    esac > ${L}/collect_$s.log 2>&1 || { say "$s: collecting the raw draws failed: $(tail -1 ${L}/collect_$s.log)"; return 1; }
    for try in 1 2; do
        python -m eval.day_bench.protocol_refine ${D}/$s ${D}/${s}_refined ${MOL^^} ${CONF} ${REFINE} > ${L}/refine_${s}_$try.log 2>&1
        rc=$?
        say "$s: $(ls ${D}/$s/cifs | wc -l) draws, $(nrows ${D}/${s}_refined/${CSV}) relaxed (attempt $try, exit $rc)"
        [ $rc -eq 0 ] && [ "$(nrows ${D}/${s}_refined/${CSV})" -ge 1 ] && return 0
        mv ${D}/${s}_refined ${D}/failed${try}_$s
    done
    return 1
}
given=" $(cd ${D} && ls -d *_refined 2>/dev/null | tr '\n' ' ') "   # relaxed before, from the inputs: not sent back
for s in ${SAMPLERS}; do relax $s & done; wait

src=""; missing=""; pack=""
for s in ${SCORE}; do
    if [ "$(nrows ${D}/${s}_refined/${CSV})" -ge 1 ]; then
        src="$src $s=${D}/${s}_refined"
        case "$given" in *" ${s}_refined "*) ;; *) pack="$pack ${MOL}/${s}_refined" ;; esac
    else case " ${SAMPLERS} " in *" $s "*) missing="$missing $s" ;; esac; fi
done
[ -n "$src" ] || fail "nothing relaxed"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python -m eval.day_bench.protocol_score ${D}/score_new.npz ${MOL^^} ${D}/ref_all $src --conformer ${CONF} \
    --energy exp6_tuned --device cpu > ${L}/score.log 2>&1 || { tail -5 ${L}/score.log; fail "scoring"; }
grep -E "rebuilt in|left out by|RDFs|distances|wrote" ${L}/score.log
tar -czf ${OUT}/${MOL}.tar.gz.part -C ${RUN} ${MOL}/score_new.npz ${MOL}/logs $pack \
    && mv ${OUT}/${MOL}.tar.gz.part ${OUT}/${MOL}.tar.gz || fail "packing the results"
[ -z "$missing" ] || fail "scored without$missing"
echo "PASS ${MOL}: scored$(echo "$src" | sed -E 's/=[^ ]*//g')" | tee ${OUT}/${MOL}.check.txt
