#!/bin/bash
# Finish of the outdoor gold branch (same steps as the production finish): vehicle kinematics (kin56, bicycle model
# only: KIN_ENDS=0) -> object tape adaptation (tape_objects) -> relative seal (seal_rel) -> render (rr_v39b: per-frame
# blockout video + orbit).  GPU=N bash fin_gold.sh TEACHER_OUT DIR TAG
#   TEACHER_OUT = --out of the last teacher round (final/scene.json); DIR gets kin.json, scene.json (the gold scene), view/.
set -e
A=$1; D=$2; t=$3; P=${V2B_PROJ:?}; PY=${PV_PY_MAIN:-python}
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 KIN_ENDS=0
mkdir -p $D
if [ ! -f $D/scene.json ]; then
  CUDA_VISIBLE_DEVICES=${GPU:-0} HG_TORCH_GPUS=${GPU:-0} $PY $P/data/_scout/gold_distill/code/cap5/w56/kin56.py $A/final/scene.json $D/kin.json $D/kin_rep.json > $D/kin.out 2>&1
  $PY $P/code/common/v2b_templates/tape_objects.py $D/kin.json $D/scene.tape.json $D/tape.json > $D/tape.out 2>&1
  $PY $P/code/common/v2b_templates/seal_rel.py $D/scene.tape.json $D/scene.json > $D/seal.out 2>&1
fi
# shipped scenes keep the portable "$V2B_PROJ" prefix in frames[].image; the renderer reads a copy with it expanded
sed "s#\$V2B_PROJ#$P#g" $D/scene.json > $D/.scene_render.json
GPU=${GPU:-0} bash $P/data/_scout/walk80_gold/q60/r39/code/rr_v39b.sh $D/.scene_render.json $D/view "$t gold" > $D/view.log 2>&1
rm -f $D/.scene_render.json
test -f $D/view/render/blockout_full.mp4
echo "FIN_GOLD_OK $t $D"
