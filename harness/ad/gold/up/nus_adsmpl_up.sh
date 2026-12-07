#!/bin/bash
# driving gold finish, people layer of one nuScenes scene (production ad_smpl run_gpu_worker order, independent of the gold scene):
#   mirror labels/_tc_v17b_ad_v22/nuscenes/SCENE (symlinks to the seqrun dir; new layer files land in the mirror)
#   -> Human3R at sequence level (pose_v2/h3r_infer) -> Multi-HMR hmin 40 (tc_v17b/mh40_tc_v17b) -> pose_tc_v17_seq (inter + write)
#   -> humans_tc_v17b_ad  =>  mirror/humans_tc_v17b.json
set -eo pipefail
N=${AD_ROOT:?set AD_ROOT to the driving work root (it holds env.sh)}; . $N/env.sh
S=${1:-scene-0061}; G=${GPU:-6}
L=$V2B_PROJ/labels; C=$V2B_PROJ/code/labelpack; R=$L/_tc_v17b_ad_v22; M=$R/nuscenes/$S; SQ=$L/_seqrun_v19/nuscenes/$S
test -f $SQ/QC_DONE
mkdir -p $M $R/lists $R/logs
for e in $SQ/*; do [ -e $M/$(basename $e) ] || ln -s $e $M/$(basename $e); done
echo "_tc_v17b_ad_v22/nuscenes $S" > $R/lists/$S.txt
export POSE_V2_OUT=$R/run TQDM_DISABLE=1
echo "== h3r (${SECONDS} s)"
(cd $C/pose_v2 && CUDA_VISIBLE_DEVICES=$G $PV_PY_V2B_HUMAN3R h3r_infer.py --list $R/lists/$S.txt) > $R/logs/h3r_$S.log 2>&1
tail -n 2 $R/logs/h3r_$S.log
echo "== mh40 (${SECONDS} s)"
# nuScenes: mh40_ad.py (nuScenes person names human.pedestrian.*, production redo); Waymo: tc_v17b/mh40_tc_v17b.py
(cd $C/tc_v17b_ad_v22 && CUDA_VISIBLE_DEVICES=$G $PV_PY_V2B_HMR mh40_ad.py --list $R/lists/$S.txt --hmin 40) > $R/logs/mh40_$S.log 2>&1
tail -n 2 $R/logs/mh40_$S.log
echo "== pose seq (${SECONDS} s)"
(cd $C/tc_v17b_seq_v22 && OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= $PV_PY_V2B_HMR pose_tc_v17_seq.py --list $R/lists/$S.txt) > $R/logs/pose_$S.log 2>&1
tail -n 2 $R/logs/pose_$S.log
echo "== humans tc_v17b ad (${SECONDS} s)"
(cd $C/tc_v17b_ad_v22 && OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= $PV_PY_V2B_HMR humans_tc_v17b_ad.py --list $R/lists/$S.txt) > $R/logs/tc_$S.log 2>&1
tail -n 3 $R/logs/tc_$S.log
test -s $M/humans_tc_v17b.json
echo "NUS_ADSMPL_UP_DONE $S"
