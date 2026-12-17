#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot
K=$1; IN=$2; O=$3; mkdir -p $O; GPY=${PV_PY_GEOMCHK:-python}; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
$GPY $PP/code/a6/m_coplanar_a6_v2.py --scene $IN --out $O --mode contained > $O/coplanar.log 2>&1 || exit 1
