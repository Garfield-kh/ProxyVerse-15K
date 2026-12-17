#!/bin/bash
K=$1; IN=$2; O=$3; mkdir -p $O; GPY=${PV_PY_GEOMCHK:-python}; export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
$GPY $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/a5/tree/m_crown_carve_v5_physai.py --key $K --scene $IN --out $O/carve > $O/carve.log 2>&1 || exit 1
$GPY $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot/../g4/full/qa_tree/m_float_crown_v1.py --key $K --scene $O/carve/scene.json --out $O/float > $O/float.log 2>&1 || exit 1
cp $O/float/scene.json $O/scene.json
