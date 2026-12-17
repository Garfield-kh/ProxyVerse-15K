#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot
K=$1; IN=$2; O=$3; mkdir -p $O; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
${PV_PY_GEOMCHK:-python} $PP/code/road45/m_road45_v5.py --in $IN --key $K --out $O > $O/r45.log 2>&1 0<&- || exit 1
