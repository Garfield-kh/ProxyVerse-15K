#!/bin/bash
# nuScenes people layer, production redo order (redo_nus_worker): Multi-HMR hmin 40 with the nuScenes person names (tc_v17b_ad_v22/mh40_ad.py)
# -> humans_tc_v17b_ad (pose inter / write of the first pass reused)
set -eo pipefail
N=${AD_ROOT:?set AD_ROOT to the driving work root (it holds env.sh)}; . $N/env.sh
S=${1:-scene-0061}; G=${GPU:-6}
R=$V2B_PROJ/labels/_tc_v17b_ad_v22; export POSE_V2_OUT=$R/run TQDM_DISABLE=1
cd $V2B_PROJ/code/labelpack/tc_v17b_ad_v22
CUDA_VISIBLE_DEVICES=$G $PV_PY_V2B_HMR mh40_ad.py --list $R/lists/$S.txt --hmin 40 > $R/logs/mh40ad_$S.log 2>&1
grep -v -i warn $R/logs/mh40ad_$S.log | tail -n 2
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= $PV_PY_V2B_HMR humans_tc_v17b_ad.py --list $R/lists/$S.txt > $R/logs/tc2_$S.log 2>&1
tail -n 1 $R/logs/tc2_$S.log
test -s $R/nuscenes/$S/humans_tc_v17b.json
echo "NUS_MH40_REDO_DONE $S"
