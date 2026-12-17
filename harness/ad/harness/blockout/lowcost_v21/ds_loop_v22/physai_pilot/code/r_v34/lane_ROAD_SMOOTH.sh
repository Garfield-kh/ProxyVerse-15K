#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; K=$1; IN=$2; O=$3; mkdir -p $O/rs; G=${PV_PY_GEOMCHK:-python}; RG=${PV_PY_RGBD:-python}; D=$PP/code/r_v34/road_smooth
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2 CUDA_VISIBLE_DEVICES= RT_KEY=$K
TRIG=${RS_TRIG:-1.0}
RS_PAR=1 $RG $D/road_smooth_det.py $O/det_pre.tsv pre:$K:$IN > $O/det_pre.log 2>&1 0<&- || { echo DET_FAILED; exit 1; }
e0=$(awk -F'\t' 'NR==2{print $8}' $O/det_pre.tsv); echo "pre ehf90=$e0 trig=$TRIG"
[ -n "$e0" ] && awk -v a="$e0" -v b="$TRIG" 'BEGIN{exit !(a>b)}' || { echo NO_TRIGGER; exit 0; }
$G -W ignore $D/m_road_smooth.py --in $IN --out $O/rs > $O/rs.log 2>&1 0<&- || { echo LANE_FAILED; exit 1; }
$G -W ignore $PP/code/a9/m_d46_own_flatten_v2.py --key $K --base $IN --in $O/rs/scene.json --out $O/fl --gz_always --no_reflatten --revert_local > $O/fl.log 2>&1 0<&- || exit 1
$G -W ignore $PP/code/a9/m_ground_newhole_fill.py --base $IN --in $O/fl/scene.json --out $O/nh > $O/nh.log 2>&1 0<&- || exit 1
$G -W ignore $PP/code/a5/bld/m_ground_skirt_physai.py --key $K --in $O/nh/scene.json --out $O/sk > $O/sk.log 2>&1 0<&- || exit 1
RS_PAR=1 $RG $D/road_smooth_det.py $O/det_post.tsv post:$K:$O/sk/scene.json > $O/det_post.log 2>&1 0<&- || { echo DET_FAILED; exit 1; }
e1=$(awk -F'\t' 'NR==2{print $8}' $O/det_post.tsv); echo "post ehf90=$e1"
awk -v a="$e1" -v b="$e0" 'BEGIN{exit !(a<b)}' || { echo NOT_IMPROVED; exit 0; }
cp $O/sk/scene.json $O/scene.json
