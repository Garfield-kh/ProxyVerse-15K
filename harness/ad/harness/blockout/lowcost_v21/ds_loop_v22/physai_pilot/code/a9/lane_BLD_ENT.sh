#!/bin/bash
# [BLD_ENT physai lane: code/a10/m_bld_ent rotated-rect building entities]
PP=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; K=$1; IN=$2; O=$3; mkdir -p $O; export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
${PV_PY_GEOMCHK:-python} $PP/code/a10/m_bld_ent.py --key $K --in $IN --out $O/be > $O/be.log 2>&1 0<&- || exit 1
cp $O/be/scene.json $O/scene.json
