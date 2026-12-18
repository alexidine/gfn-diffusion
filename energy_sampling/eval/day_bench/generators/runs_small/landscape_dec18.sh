# RDF-feature maps (UMAP) for a few small-tier molecules, CPU, 2 threads; for the report's embedding figures
export PATH=/usr/bin:/mingw64/bin:$PATH
source "$(dirname "$0")/env.sh"
O=artifacts/generator_scouting_oct19/small_dec17_interim/landscape
mkdir -p $O
exec >> $O/features.log 2>&1
for m in ${MOLS_MAP:-dikpip xuldud}; do
  stamp "features $m"
  $PY -m eval.day_bench.landscape_map features $P $m $O --device cpu --energy exp6_tuned || stamp "features $m FAILED"
done
stamp "landscape features done"
