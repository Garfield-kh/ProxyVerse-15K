#!/bin/bash
# CPU post-processing of one segment (= the release v2p AD export chain: stitch -> ground BEV -> export -> fixrules -> persist -> fixground)
# + conversion to the renderer scene (to_ctl_scene.py).
# usage: bash pipeline/post.sh <W> <key> <v2p run dir> [cores]
# output <W>/scene/<key>/{traj/st, ground, exp_reg0, fix_reg0, pers, fixP, ctl/<key>/scene_cam.json}
set -u
source "$(dirname "$0")/../env.sh"
W=$1; k=$2; S=$3; C=${4:-}
H=$PROXYVERSE_ROOT/v2p/scripts; CF=$PROXYVERSE_ROOT/v2p/configs
PY="$(pin $C) $PY_V2P -B"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
O=$W/scene/$k; mkdir -p $O/dump $O/traj/raw $O/pers/$k $O/fixP; ST=$O/status; st() { echo "$(date '+%F %T') $*" >> $ST; }
CJ=$W/v2p_in/cams/$k.json; IT=$W/v2p_in/items.tsv
ln -sfn $S/evald/dump/$k.npz $O/dump/$k.npz; ln -sfn $S/traj/raw/$k.pkl $O/traj/raw/$k.pkl; ln -sfn $S/traj/raw/_meta.json $O/traj/raw/_meta.json
$PY $H/stitch.py stitch --run $O/traj --labels $W/v2p_in/labels_ad_test --name st --set $CF/stitch_fixed27.json --keys $k --workers 1 > $O/traj_stitch.log 2>&1; st "stitch rc $?"
$PY -W ignore $H/ground.py bev --pred $S/gpred --items $IT --allow_test --keys $k --out $O/ground > $O/bev.log 2>&1; st "ground bev rc $?"
$PY $H/export_ad.py --dump $O/dump --tracks $O/traj/st --keys $k --out $O/exp_reg0 --bnd_cut 1 --regularize 0 --ground_dir $O/ground > $O/export.log 2>&1; st "export rc $?"
$PY $H/fixrules.py --export $O/exp_reg0 --keys $k --out $O/fix_reg0 > $O/fixrules.log 2>&1; st "fixrules rc $?"
$PY $H/persist.py --scene $O/fix_reg0/$k/scene_r41.json --out $O/pers/$k/scene_r41.json --cams $CJ --cam_margin 2.5 > $O/pers.log 2>&1; st "persist rc $?"
$PY $H/fixground.py --no_g --key $k --export $O/pers/$k/scene_r41.json --pred $S/gpred --cams $CJ --out $O/fixP > $O/fixP.log 2>&1; st "fixground rc $?"
GJ=""; [ -f $O/fixP/$k/ground_r23.json ] && GJ=$O/fixP/$k/ground_r23.json
EXT_CAMS=$W/v2p_in/cams $PY $TOOL/pipeline/to_ctl_scene.py --key $k --export $O/fixP --ground "$GJ" --out $O/ctl > $O/ctl.log 2>&1; st "to_ctl rc $? ground [$GJ]"
st POST_END
