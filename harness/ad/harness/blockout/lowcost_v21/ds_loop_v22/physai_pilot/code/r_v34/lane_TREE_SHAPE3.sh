#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; K=$1; IN=$2; O=$3; mkdir -p $O; export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
${PV_PY_GEOMCHK:-python} $PP/code/r_v34/tree_shape/m_tree_shape3.py --in $IN --out $O/w > $O/w.log 2>&1 0<&- || exit 1
python3 -c "import json,sys;sys.exit(0 if json.load(open('$O/w/tree_shape_log.json')) else 1)" && cp $O/w/scene.json $O/scene.json; exit 0
