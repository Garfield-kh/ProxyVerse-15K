#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; G=${PV_PY_GEOMCHK:-python}
K=$1; IN=$2; O=$3; mkdir -p $O; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
$G $PP/code/a9/m_wall_far.py --in $IN --out $O/wf --thr $PP/code/a9/gold_wall_dist.json --thick $PP/code/a7/gold_thick.json > $O/wf.log 2>&1 0<&- || exit 1
$G $PP/code/a9/m_box_upright.py --in $O/wf/scene.json --out $O/up > $O/up.log 2>&1 0<&- || exit 1
$G $PP/code/a9/m_facade_mass_v3.py --key $K --in $O/up/scene.json --out $O/fm --thr $PP/code/a7/gold_thick.json > $O/fm.log 2>&1 0<&- || exit 1
$G $PP/code/a9/m_wall_far_thin_drop.py --in $O/fm/scene.json --out $O/td > $O/td.log 2>&1 0<&- || exit 1
$G $PP/code/a9/m_bld_group_touching.py --key $K --in $O/td/scene.json --out $O/g1 > $O/g1.log 2>&1 0<&- || exit 1
$G $PP/code/a9/m_thin_bld_physai_v2.py --no_b --key $K --in $O/g1/scene.json --out $O/tb > $O/tb.log 2>&1 0<&- || exit 1
$G $PP/code/a9/m_bld_group_touching.py --key $K --in $O/tb/scene.json --out $O/g2 > $O/g2.log 2>&1 0<&- || exit 1
$G $PP/code/a9/m_bld_float_revert.py --key $K --base $IN --in $O/g2/scene.json --out $O/fr > $O/fr.log 2>&1 0<&- || exit 1
$G $PP/code/a9/m_wall_far_unfixed_revert.py --key $K --base $IN --in $O/fr/scene.json --out $O/ur > $O/ur.log 2>&1 0<&- || exit 1
cp $O/ur/scene.json $O/scene.json
