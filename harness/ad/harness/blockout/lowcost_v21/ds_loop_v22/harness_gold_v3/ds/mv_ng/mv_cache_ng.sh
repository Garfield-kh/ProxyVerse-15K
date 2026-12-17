#!/bin/bash
N=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/mv_ng; PY=${PV_PY_MAIN:-python}
KF=$1; L=$2; NP=${3:-8}; mkdir -p $L $MV_ROOT/nuscenes $MV_ROOT/waymo; : > $L/todo.txt
for k in $(cat $KF); do ds=${k%%_*}; cl=${k#*_}; [ -f $MV_ROOT/$ds/$cl/objects_gt_360.json ] || echo $k >> $L/todo.txt; done
echo "$(date +%H:%M) todo $(wc -l < $L/todo.txt)"; [ -s $L/todo.txt ] || exit 0
export OMP_NUM_THREADS=4 NPROC=$NP; cd $N
NK=$(grep "^nuscenes_" $L/todo.txt | sed "s/^nuscenes_//" | tr "\n" " "); WK=$(grep "^waymo_" $L/todo.txt | sed "s/^waymo_//")
if [ -n "$NK" ]; then
  $PY nus_meta_ng.py $(grep "^nuscenes_" $KF | tr "\n" " ") > $L/nus_meta.log 2>&1; echo "$(date +%H:%M) nus_meta rc=$?"
  $PY nus_mv_ng.py $NK > $L/nus_mv.log 2>&1; echo "$(date +%H:%M) nus_mv rc=$?"
fi
if [ -n "$WK" ]; then echo "$WK" | xargs -P $NP -I{} sh -c "$PY waymo_mv_ng.py {} >> $L/waymo_mv.log 2>&1"; echo "$(date +%H:%M) waymo_mv done"; fi
TAG=_ng $PY gt360_ng.py $(cat $L/todo.txt) > $L/gt360.log 2>&1; echo "$(date +%H:%M) gt360 rc=$?"
echo MV_CACHE_DONE
