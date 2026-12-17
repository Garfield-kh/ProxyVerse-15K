#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; H=$PP/../harness_gold_v3/ds/runs; K=$1; IN=$2; O=$3; mkdir -p $O; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
REF=$H/PHYSAI_V169_AH/$K/final/scene.json; [ -f $REF ] || REF=$IN
${PV_PY_GEOMCHK:-python} -W ignore $PP/code/r_v34/m_veh_ztrack3.py --key $K --in $IN --ref $REF --out $O > $O/zt.log 2>&1 0<&- || exit 1
exit 0
