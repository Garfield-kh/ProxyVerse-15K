#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot
K=$1; IN=$2; O=$3; mkdir -p $O; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
${PV_PY_GEOMCHK:-python} $PP/code/a9/m_wall_fill.py --key $K --scene $IN --out $O > $O/wf.log 2>&1 0<&- || exit 1
grep -q "walls.: 0," $O/wf.log && mv $O/scene.json $O/scene_nochange.json
exit 0
