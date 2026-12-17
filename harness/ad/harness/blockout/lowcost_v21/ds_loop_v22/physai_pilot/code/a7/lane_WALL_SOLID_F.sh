#!/bin/bash
K=$1; IN=$2; O=$3; mkdir -p $O; G=${PV_PY_GEOMCHK:-python}; C=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/a7
OMP_NUM_THREADS=2 FACADE_NEIGHBOUR=1 FACADE_GOLDD=$C/gold_depth.json $G $C/m_facade_solid_v2.py --in $IN --out $O/fs2 --key $K > $O/fs2.log 2>&1 0<&- || exit 1
cp $O/fs2/scene.json $O/scene.json
