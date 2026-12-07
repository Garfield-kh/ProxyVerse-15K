#!/bin/bash
# Waymo driving upstream, steps 1-4 for one segment (production make_gt_waymo.sh order + map + pseudo depth + label-pack stage A):
#   conv_waymo (L0 scene, FRONT frames) -> seg_nuscenes (SegFormer) -> conv_waymo_env --seg (GT lidar + semantics; _lidar_pts cache)
#   -> waymo_map (frame-0 map record -> map.json) -> lidar_pseudo waymo -> adapter_waymo (stage A clips)
set -eo pipefail
N=${AD_ROOT:?set AD_ROOT to the driving work root (it holds env.sh)}; . $N/env.sh
export PATH="$(dirname "$FFMPEG"):$PATH"   # the converters call ffmpeg from PATH
S=${1:-3644145307034257093_3000_400_3020_400}; G=${GPU:-6}; D=$V2B_PROJ/data/_unused/gt_blockout/waymo/$S
mkdir -p $D
cd $V2B_PROJ/code/common/scripts
echo "== conv (${SECONDS} s)"
# conv writes scene.json (L0); env keeps a copy as scene_L0.json and writes L1 into scene.json
if [ ! -s $D/scene.json ]; then CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PV_PY_MAIN -u conv_waymo.py --segment $S --out $D 2>&1 | tail -n 4; fi
test -s $D/scene.json
echo "== seg (${SECONDS} s)"
CUDA_VISIBLE_DEVICES=$G $PV_PY_MAIN seg_nuscenes.py --scene-dir $D --shard 0 --nshard 1 2>&1 | tail -n 2
$PV_PY_MAIN seg_nuscenes.py --scene-dir $D --finalize 2>&1 | tail -n 2
echo "== env (${SECONDS} s)"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 ${PV_PY_GT:-$PV_PY_MAIN} -u conv_waymo_env.py --segment $S --seg   # needs scikit-image (PV_PY_GT) 2>&1 | tail -n 6
test -s $V2B_PROJ/data/waymo/_lidar_pts/$S.npz
test -s $D/scene_L0.json
echo "== map (${SECONDS} s)"
CUDA_VISIBLE_DEVICES= $PV_PY_MAIN waymo_map.py $S 2>&1 | tail -n 2
test -s $V2B_PROJ/data/waymo/map_v143/$S.map.json
echo "== pseudo (${SECONDS} s)"
cd $PV_WORK/ext/pv_src/projects/ext_rgbd/workspace/pseudo/v2
CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=6 $PV_PY_RGBD -u lidar_pseudo.py waymo 0 1 $S 2>&1 | tail -n 3
echo "== stage A (${SECONDS} s)"
cd $V2B_PROJ/code/labelpack
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PV_PY_MAIN adapter_waymo.py $S 2>&1 | tail -n 4
ls -d $V2B_PROJ/labels/waymo/${S}_c*
echo "WAY_UP1_DONE $S"
