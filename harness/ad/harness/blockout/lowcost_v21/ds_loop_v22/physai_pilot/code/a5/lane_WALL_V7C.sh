#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot
K=$1; IN=$2; O=$3; mkdir -p $O; GPY=${PV_PY_GEOMCHK:-python}; export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
$GPY $PP/code/a5/bld/m_thin_bldfloat_v7c_physai.py --key $K --scene $IN --out $O/v7c > $O/v7c.log 2>&1 || exit 1
cp $O/v7c/scene.json $O/scene.json
