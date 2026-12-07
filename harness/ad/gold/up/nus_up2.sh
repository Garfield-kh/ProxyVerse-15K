#!/bin/bash
# driving shared upstream, steps 3-4 for one nuScenes scene: LiDAR-anchored pseudo depth (pseudo/v2/lidar_pseudo.py, models of
# run_models.py) -> label-pack stage A (labelpack/adapter_nuscenes.py: frames, cameras, merged depth, GT boxes, segmentation)
set -eo pipefail
N=${AD_ROOT:?set AD_ROOT to the driving work root (it holds env.sh)}; . $N/env.sh
S=${1:-scene-0061}; G=${GPU:-7}
echo "== pseudo (${SECONDS} s)"
cd $PV_WORK/ext/pv_src/projects/ext_rgbd/workspace/pseudo/v2
CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=6 $PV_PY_RGBD -u lidar_pseudo.py nuscenes 0 1 $S 2>&1 | tail -n 5
ls $PV_EXT/ext_rgbd/data/pseudo_v2/nuscenes/$S | head -3
echo "== stage A (${SECONDS} s)"
mkdir -p $V2B_PROJ/labels/_shared/ad
cd $V2B_PROJ/code/labelpack
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PV_PY_MAIN adapter_nuscenes.py $S 2>&1 | tail -n 5
ls $V2B_PROJ/labels/nuscenes/ | head
echo "NUS_UP2_DONE $S"
