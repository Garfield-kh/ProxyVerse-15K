#!/bin/bash
# [ROAD_CARR7: ROAD_CARR6 with code/a10/m_road_carriage_v7 (bands may not delete measured road)]
PP=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; G=${PV_PY_GEOMCHK:-python}
K=$1; IN=$2; O=$3; mkdir -p $O/rc; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= RT_KEY=$1
$G $PP/code/r_v34/m_road_carriage_v7c.py --in $IN --out $O/rc > $O/rc/rc.log 2>&1 0<&- || exit 1
$G $PP/code/a9/m_d46_own_flatten_v2.py --key $K --base $IN --in $O/rc/scene.json --out $O/fl --gz_always --no_reflatten --revert_local > $O/fl.log 2>&1 0<&- || exit 1
$G $PP/code/a9/m_ground_newhole_fill.py --base $IN --in $O/fl/scene.json --out $O/nh > $O/nh.log 2>&1 0<&- || exit 1
$G $PP/code/a5/bld/m_ground_skirt_physai.py --key $K --in $O/nh/scene.json --out $O/sk > $O/sk.log 2>&1 0<&- || exit 1
cp $O/sk/scene.json $O/scene.json
