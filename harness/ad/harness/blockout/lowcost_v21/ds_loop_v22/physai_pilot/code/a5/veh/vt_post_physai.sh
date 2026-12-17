#!/bin/bash
set -e
P=$V2B_PROJ; W=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot/vtcache; C=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/a5/veh   # a5 physai copy: physai VT cache + W-patched replace_vehicles copy
K=$1; IN=$2; OUT=$3; VER=${4:-v4}
[ -n "$K" ] && [ -f "$IN" ] && [ -n "$OUT" ] || { echo "usage: vt_post.sh KEY IN_SCENE OUT_DIR [v1|v2|v3|v4]"; exit 2; }
[ -f $W/crops/$K/index.json ] && [ -f $W/vlm_head/$K.json ] || { echo "NO_VLM_CACHE $K (run crops.py / vlm_cls.py / vlm_head.py for it first)"; exit 3; }
case $VER in
  v1) RV=replace_vehicles.py ;;
  v2) RV=replace_vehicles_v2.py; [ -f $W/vlm_mpv/$K.json ] || { echo "NO_VLM_MPV_CACHE $K (run vlm_mpv.py for it first)"; exit 3; } ;;
  v3) RV=replace_vehicles_v3.py; [ -f $W/vlm_mpv/$K.json ] || { echo "NO_VLM_MPV_CACHE $K (run vlm_mpv.py for it first)"; exit 3; }
      [ -f $W/vlm_conv/$K.json ] && [ -f $W/vlm_conv_confirm/$K.json ] || echo "NOTE no vlm_conv cache for $K -> no convertible" >&2 ;;
  v4) RV=replace_vehicles_v4.py; [ -f $W/vlm_mpv/$K.json ] || { echo "NO_VLM_MPV_CACHE $K (run vlm_mpv.py for it first)"; exit 3; }
      [ -f $W/vlm_conv/$K.json ] && [ -f $W/vlm_conv_confirm/$K.json ] || echo "NOTE no vlm_conv cache for $K -> no convertible" >&2 ;;
  *) echo "unknown VERSION $VER (v1 | v2 | v3 | v4)"; exit 2 ;;
esac
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 ${PV_PY_MAIN:-python} $C/${RV%.py}_physai.py --key $K --scene $IN --out $OUT
