#!/bin/bash
# driving shared upstream, clip level after stage B, one nuScenes scene (production order):
#   near-person pose v1 (pose/inventory -> Multi-HMR pose_infer -> pose_post, GT-box anchored) -> structure layer + link
#   (structure/struct_link_nus.py) -> ego-height correction of the clip packs (structure/zfix_clips_v16.py) -> static GT boxes
#   (structure/add_static_box_v16.py) -> pose v2 (Human3R h3r_infer -> pose_v2 inter / write)
set -eo pipefail
N=${AD_ROOT:?set AD_ROOT to the driving work root (it holds env.sh)}; . $N/env.sh
S=${1:-scene-0061}; G=${GPU:-7}; CAL=$(cd "$(dirname "$0")" && pwd)/calib
L=$V2B_PROJ/labels; C=$V2B_PROJ/code/labelpack; T=$N/work/up_$S; mkdir -p $T
# test copies of the external checkouts / weights / fixed calibration tables (read-only inputs, as the package ships them)
mkdir -p $V2B_PROJ/gitclone $V2B_PROJ/ckpt $L/_pose_v15/calib $L/_pose_v2_v16/calib
for r in multi-hmr dinov2 Human3R; do [ -d $V2B_PROJ/gitclone/$r ] || { echo "missing model checkout $V2B_PROJ/gitclone/$r (README: models)"; exit 2; }; done
for r in multihmr human3r smplx; do [ -d $V2B_PROJ/ckpt/$r ] || { echo "missing checkpoint $V2B_PROJ/ckpt/$r (README: models)"; exit 2; }; done
find $V2B_PROJ/gitclone -name __pycache__ -type d -prune -exec rm -r {} +
[ -s $L/_pose_v15/calib/calib.json ] || cp $CAL/calib.json $L/_pose_v15/calib/calib.json
[ -s $L/_pose_v2_v16/calib/calib_v2.json ] || cp $CAL/calib_v2.json $L/_pose_v2_v16/calib/calib_v2.json
CL=$(cd $L/nuscenes && ls -d ${S}_c*)
echo "== pose v1 (${SECONDS} s)"
cd $C/pose
CUDA_VISIBLE_DEVICES= $PV_PY_V2B_HMR inventory.py --ds nuscenes --nproc 4 2>&1 | tail -n 2
: > $T/pose_clips.txt
for c in $CL; do
  n=$($PV_PY_MAIN -c "import json,sys;print(json.load(open(sys.argv[1]))['_s']['n_persons'])" $L/_pose_v15/feats/nuscenes/$c.json)
  echo "$c persons $n"; [ "$n" -gt 0 ] && echo $c >> $T/pose_clips.txt
done
if [ -s $T/pose_clips.txt ]; then
  CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 $PV_PY_V2B_HMR pose_infer.py --ds nuscenes --clips $T/pose_clips.txt --hmin 130 --tmax 0.3 2>&1 | grep -v -i warn | tail -n 3
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PV_PY_V2B_HMR pose_post.py --ds nuscenes --clips $T/pose_clips.txt 2>&1 | tail -n 3
fi
echo "== structure + link (${SECONDS} s)"
cd $C/structure
CUDA_VISIBLE_DEVICES= $PV_PY_RGBD struct_link_nus.py $S 2>&1 | tail -n 4
echo "== zfix clips (${SECONDS} s)"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PV_PY_RGBD zfix_clips_v16.py --apply $CL 2>&1 | tail -n 4
CUDA_VISIBLE_DEVICES= $PV_PY_RGBD add_static_box_v16.py $CL 2>&1 | tail -n 2
for c in $CL; do ls $L/nuscenes/$c/ZFIX_CLIP_V16_DONE; done
echo "== pose v2 (${SECONDS} s)"
for c in $CL; do echo "nuscenes $c"; done > $T/pose_v2_list.txt
cd $C/pose_v2
CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 TQDM_DISABLE=1 $PV_PY_V2B_HUMAN3R h3r_infer.py --list $T/pose_v2_list.txt 2>&1 | grep -v -i warn | tail -n 4
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PV_PY_V2B_HMR pose_v2.py --list $T/pose_v2_list.txt --stage inter 2>&1 | tail -n 3
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PV_PY_V2B_HMR pose_v2.py --list $T/pose_v2_list.txt --stage write 2>&1 | tail -n 3
ls $L/nuscenes/${S}_c*/humans_pose*.json
echo "NUS_UP4_DONE $S"
