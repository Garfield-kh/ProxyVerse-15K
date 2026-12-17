#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; K=$1; IN=$2; O=$3; mkdir -p $O/h $O/r $O/l; G=${PV_PY_GEOMCHK:-python}; R=$PP/gold/roadsmooth_v34/code
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2 CUDA_VISIBLE_DEVICES= RL_VEHMIN=0 RL_NARROW=1 LL_ADD=1
C=$IN
$G -W ignore $PP/code/r_v34/r33m/m_road_hold2.py --key $K --in $C --out $O/h > $O/h/l.log 2>&1 0<&-; [ -s $O/h/scene.json ] && C=$O/h/scene.json
$G -W ignore $R/m_road_line2.py --in $C --out $O/r > $O/r/l.log 2>&1 0<&-; [ -s $O/r/scene.json ] && C=$O/r/scene.json
A=--no-add; [ "$(cat $PP/r_v34/r22/wet/$K.txt 2>/dev/null)" = DRY ] && A=
$G -W ignore $R/m_lane_line.py --in $C --out $O/l $A > $O/l/l.log 2>&1 0<&-; [ -s $O/l/scene.json ] && C=$O/l/scene.json
python3 - "$C" "$O/scene.json" <<PY
import json,sys,collections
S=json.load(open(sys.argv[1])); c=collections.Counter()
for o in S["objects"]:
    i=str(o.get("id")); c[i]+=1
    if c[i]>1: o["id"]=f"{i}_d{c[i]}"
json.dump(S,open(sys.argv[2],"w"))
PY
