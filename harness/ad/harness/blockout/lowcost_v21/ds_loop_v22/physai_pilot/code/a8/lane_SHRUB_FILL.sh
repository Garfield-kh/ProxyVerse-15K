#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot
K=$1; IN=$2; O=$3; mkdir -p $O; GPY=${PV_PY_GEOMCHK:-python}; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
$GPY $PP/code/a8/m_shrubfill_v1.py --key $K --scene $IN --out $O > $O/shrubfill.log 2>&1 0<&- || exit 1
