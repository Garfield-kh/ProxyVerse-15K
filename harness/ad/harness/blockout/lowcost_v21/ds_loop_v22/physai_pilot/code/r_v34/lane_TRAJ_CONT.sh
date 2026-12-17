#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; K=$1; IN=$2; O=$3; mkdir -p $O/_w; G=${PV_PY_GEOMCHK:-python}; D=$PP/code/r_v34/trajcont; cd $PP
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2 CUDA_VISIBLE_DEVICES=
$G -W ignore $D/det_dyn_traj.py --scene $IN --key $K --line ds --out $O/_w/det_pre.json > $O/_w/det_pre.log 2>&1 0<&- || { echo DET_FAILED; exit 1; }
$G -W ignore $D/m_dyn_traj_fix.py --in $IN --key $K --det $O/_w/det_pre.json --out $O/_w/fix > $O/_w/fix.log 2>&1 0<&- || { echo FIX_FAILED; exit 1; }
$G -W ignore $D/det_dyn_traj.py --scene $O/_w/fix/scene.json --key $K --line ds --out $O/_w/det_post.json > $O/_w/det_post.log 2>&1 0<&- || { echo DET_FAILED; exit 1; }
$G -c "import json,sys; a=json.load(open(sys.argv[1]));b=json.load(open(sys.argv[2])); sys.exit(0 if a['objects']==b['objects'] else 3)" $IN $O/_w/fix/scene.json && { echo NO_CHANGE; exit 0; }
cp $O/_w/fix/scene.json $O/scene.json
