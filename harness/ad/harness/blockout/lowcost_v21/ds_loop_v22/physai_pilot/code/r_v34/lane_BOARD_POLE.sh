#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; K=$1; IN=$2; O=$3; mkdir -p $O; export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= BT_SEASON=0
${PV_PY_GEOMCHK:-python} -W ignore $PP/code/r_v34/r26m/m_board_pole.py --key $K --in $IN --out $O > $O/l.log 2>&1 0<&-
