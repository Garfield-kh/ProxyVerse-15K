#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot
K=$1; IN=$2; O=$3; mkdir -p $O; OPY=${PV_PY_MAIN:-python}; GPY=${PV_PY_GEOMCHK:-python}; export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
$GPY $PP/code/a5/bld/m_traj_bld_physai.py --in $IN --out $O/tb --key $K > $O/tb.log 2>&1 || exit 1
cp $O/tb/scene.json $O/scene.json
