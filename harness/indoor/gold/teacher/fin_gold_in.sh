#!/bin/bash
# Finish of the indoor (Nymeria) gold branch: the round-2 scene is the gold scene; render the row video (photo | start | round 1 |
# round 2 | orbit, post/render_in.py, same as production) and run the indoor checks W200-W207 on it (report).
#   GPU=N bash fin_gold_in.sh KEY R1_OUT R2_OUT DIR
#   R1_OUT / R2_OUT = --out of teacher rounds 1 and 2; DIR gets scene.json (the gold scene), row.mp4 and chk/.
set -e
K=$1; R1=$2; R2=$3; D=$4; P=${V2B_PROJ:?}; PY=${PV_PY_MAIN:-python}; O=$P/data/indoor_v30/gold; G=${GPU:-0}
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
[ -n "$FFMPEG" ] && export PATH="$(dirname "$FFMPEG"):$PATH"
mkdir -p $D/chk
cp $R2/final/scene.json $D/scene.json
# shipped sample scenes keep the portable "$V2B_PROJ" prefix in frames[].image; renderer and checks read copies with it expanded
sed "s#\$V2B_PROJ#$P#g" $R1/final/scene.json > $D/.r1.json; sed "s#\$V2B_PROJ#$P#g" $D/scene.json > $D/.fb.json
cd $P/code/blockout_gold/indoor_v30/post
CUDA_VISIBLE_DEVICES=$G HG_TORCH_GPUS=$G $PY render_in.py --start $O/starts/$K/init_scene.json --std $D/.r1.json --fb $D/.fb.json \
    --out $D --tag $K > $D/render.log 2>&1
EX=""; [ -d $O/_pkgs/$K/materials/sensor_depth ] || EX="--w200_unobserved skip"
cd $P/code/blockout_gold/indoor_v30/harness
CUDA_VISIBLE_DEVICES=$G HG_TORCH_GPUS=$G OMP_NUM_THREADS=4 $PY chk_in.py --scene $D/.fb.json --start $O/starts/$K/init_scene.json \
    --pkg $O/_pkgs/$K --out $D/chk --key ${K}_gold $EX > $D/chk/run.log 2>&1
sed -i "s#$D/.fb.json#$D/scene.json#g" $D/chk/chk_in.json; rm -f $D/.r1.json $D/.fb.json
ls $D/*.mp4 >/dev/null
echo "FIN_GOLD_IN_OK $K $D"
