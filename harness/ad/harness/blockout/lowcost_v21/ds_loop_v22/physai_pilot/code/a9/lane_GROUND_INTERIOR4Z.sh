#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot
K=$1; IN=$2; O=$3; mkdir -p $O; GPY=${PV_PY_GEOMCHK:-python}; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
$GPY $PP/code/a9/m_ground_interior_v4.py --key $K --scene $IN --out $O/gi > $O/gi.log 2>&1 0<&- || exit 1
[ -s $O/gi/scene.json ] && ! grep -q '"n_regions": 0' $O/gi.log || exit 0
$GPY $PP/code/a9/m_gzfix.py --key $K --in $O/gi/scene.json --out $O/gz > $O/gz.log 2>&1 0<&- || exit 1
cp $O/gz/scene.json $O/scene.json
