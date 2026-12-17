#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; G=${PV_PY_GEOMCHK:-python}
K=$1; IN=$2; O=$3; mkdir -p $O/r45; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
$G $PP/code/road45/m_road45_v7.py --in $IN --key $K --out $O/r45 > $O/r45/r45.log 2>&1 0<&- || exit 1
$G $PP/code/a9/m_d46_own_flatten_v2.py --key $K --base $IN --in $O/r45/scene.json --out $O/fl --gz_always --no_reflatten --revert_local > $O/fl.log 2>&1 0<&- || exit 1
$G $PP/code/a5/bld/m_ground_skirt_physai.py --key $K --in $O/fl/scene.json --out $O/sk > $O/sk.log 2>&1 0<&- || exit 1
cp $O/sk/scene.json $O/scene.json
