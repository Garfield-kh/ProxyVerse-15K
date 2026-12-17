#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; K=$1; IN=$2; O=$3; mkdir -p $O; export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
A=--no-add; [ "$(cat $PP/r_v34/r22/wet/$K.txt 2>/dev/null)" = DRY ] && A=
LL_ADD=1 ${PV_PY_GEOMCHK:-python} -W ignore $PP/gold/roadsmooth_v34/code/m_lane_line.py --in $IN --out $O $A > $O/ll.log 2>&1 0<&-
cmp -s $IN $O/scene.json && mv $O/scene.json $O/scene_same.json; true
