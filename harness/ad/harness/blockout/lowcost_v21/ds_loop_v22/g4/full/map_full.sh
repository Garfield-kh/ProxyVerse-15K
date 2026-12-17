#!/bin/bash
D=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22; F=$D/g4/full; GI=$D/g4/g12/mods/ground_inputs; GPY=${PV_PY_GEOMCHK:-python}; KF=$1
export OMP_NUM_THREADS=1
mkdir -p $GI/map $GI/gr2 $F/logs
cd $F/map_tools; nice -n 5 $GPY export_fp_full.py --keys $KF >> $F/logs/map_export.log 2>&1
grep waymo $KF | nice -n 5 xargs -P 8 -I{} sh -c "$GPY build_waymo_roadpoly_full.py {} --out $F/gr2 >> $F/logs/gr2_{}.log 2>&1 || echo GR2FAIL {} >> $F/logs/gr2_fail.txt"
for k in $(cat $KF); do
  s=$F/map/gt_footprints_nullfixed/$k.json
  if [ -s $s ] && [ ! -e $GI/map/$k.json ]; then cp $s $GI/map/$k.json && echo -e "map\t$s\t$GI/map/$k.json\tFULL READINESS (official map export, new key, additive)" >> $GI/MANIFEST.tsv; fi
  [ -s $s ] || echo "MAPFAIL $k" >> $F/logs/map_fail.txt
  if [[ $k == waymo* ]]; then g=$F/gr2/$k.json
    if [ -s $g ] && [ ! -e $GI/gr2/$k.json ]; then cp $g $GI/gr2/$k.json && echo -e "gr2\t$g\t$GI/gr2/$k.json\tFULL READINESS (GR2 auto, no visual review, additive)" >> $GI/MANIFEST.tsv; fi; fi
done; echo "MAP_FULL_DONE $(date +%H:%M)" >> $F/logs/map_export.log
