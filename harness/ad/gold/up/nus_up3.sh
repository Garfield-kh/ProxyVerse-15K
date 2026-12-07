#!/bin/bash
# driving shared upstream, clip stage B for one nuScenes scene: SAM3 instance layer per clip (labelpack/inst_ad.py: GT-box prompts +
# text prompts for static classes, depth/pose warp association, fitted static boxes) -> <clip>/{inst/, objects.json, inst_stats.json, STAGE_B_DONE}
set -eo pipefail
N=${AD_ROOT:?set AD_ROOT to the driving work root (it holds env.sh)}; . $N/env.sh
S=${1:-scene-0061}; G=${GPU:-7}
mkdir -p $PV_EXT/ext_models/third_party
[ -d $PV_EXT/ext_models/third_party/sam3 ] || { echo "missing $PV_EXT/ext_models/third_party/sam3 (README: models)"; exit 2; }
find $PV_EXT/ext_models -name __pycache__ -type d -prune -exec rm -r {} +
CL=$(cd $V2B_PROJ/labels/nuscenes && ls -d ${S}_c* | paste -sd,)
echo "== stage B $CL (${SECONDS} s)"
cd $V2B_PROJ/code/labelpack
CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 TQDM_DISABLE=1 $PV_PY_SAM3 -u inst_ad.py accept nuscenes --clips $CL 2>&1 | grep -v -i warn | tail -n 8
for c in ${CL//,/ }; do ls $V2B_PROJ/labels/nuscenes/$c/STAGE_B_DONE; done
echo "NUS_UP3_DONE $S"
