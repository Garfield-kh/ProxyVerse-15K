#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; H=$PP/../harness_gold_v3; C=$PP/code/a7
K=$1; IN=$2; O=$3; mkdir -p $O; GPY=${PV_PY_GEOMCHK:-python}; OPY=${PV_PY_MAIN:-python}; export OMP_NUM_THREADS=2
CUDA_VISIBLE_DEVICES= $GPY $PP/code/a5/bld/m_comb_merge_physai_v5.py --key $K --in $IN --out $O/cm > $O/cm.log 2>&1 0<&- || exit 1
FACADE_NEIGHBOUR=1 FACADE_GOLDD=$C/gold_depth.json $GPY $C/m_facade_solid_v2.py --in $O/cm/scene.json --out $O/fs2 --key $K > $O/fs2.log 2>&1 0<&- || exit 1
$OPY $H/code/GR3/m_float_land.py --in $O/fs2/scene.json --key $K --out $O/fl > $O/fl.log 2>&1 0<&-
f=$O/fl/scene.json; [ -s $f ] || f=$O/fs2/scene.json; cp $f $O/scene.json
