#!/bin/bash
# driving shared upstream, step 1-2 for one nuScenes scene in the nuScenes test tree:
# raw -> gt_blockout scene dir (conv_nuscenes: CAM_FRONT video, cameras, GT boxes, ground ribbon) -> Cityscapes segmentation (seg_nuscenes)
set -eo pipefail
N=${AD_ROOT:?set AD_ROOT to the driving work root (it holds env.sh)}; . $N/env.sh
S=${1:-scene-0061}; G=${GPU:-7}; D=$V2B_PROJ/data/_unused/gt_blockout/nuscenes/$S
mkdir -p $D
cd $V2B_PROJ/code/common/scripts
echo "== conv (${SECONDS} s)"
[ -s $D/scene.json ] || CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PV_PY_MAIN conv_nuscenes.py --scene-name $S --out $D \
    --root $V2B_PROJ/data/nuscenes/trainval --version v1.0-trainval 2>&1 | tail -n 5
echo "== seg (${SECONDS} s)"
CUDA_VISIBLE_DEVICES=$G $PV_PY_MAIN seg_nuscenes.py --scene-dir $D --shard 0 --nshard 1 2>&1 | tail -n 3
$PV_PY_MAIN seg_nuscenes.py --scene-dir $D --finalize 2>&1 | tail -n 2
echo "NUS_UP1_DONE $S $(ls $D/seg | wc -l) seg frames"
