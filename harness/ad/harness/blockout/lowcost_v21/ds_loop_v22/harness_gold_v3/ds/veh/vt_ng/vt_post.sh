#!/bin/bash
# NG copy (VAL64) of code/blockout_gold/gold_seqrun_v20/vehicle_tmpl: env VT_W (cache root) / VT_R3 override; C -> this dir
# vehicle_tmpl post-process entry (rollout121) for ANY blockout scene of the 121 AD gold keys (gold or a DS result).
# Run it AFTER the gold-aligned post (ground fix v2 pick + ad_smpl, e.g. ds_loop align_post.sh), BEFORE comparing to the gold.
#   bash vt_post.sh KEY IN_SCENE.json OUT_DIR [VERSION]   VERSION = v1 (rollout121 templates) | v2 (rollout121_v2: mpv, SUV to tail, Waymo vote+size / box fallback)
#                                                           | v3 (rollout121_v3: v2 with SUV as v1 and the v1 generic wheeled fallback instead of the box;
#                                                                 size-nearest fallback for undetermined vehicles + photo convertible, needs $W/vlm_conv + vlm_conv_confirm)
#                                                           | v4 (rollout121_v4: v3 + 4 photo shape rules, needs $W/vlm_v4; DEFAULT)
#   default = v4 (G2 registration; was v1).   (CPU only, deterministic, ~0.2-2 s; no GPU, no model call)
# -> OUT_DIR/scene.json (vehicles redrawn with templates) + OUT_DIR/vehicle_report.json (per-vehicle template / head / evidence)
# Uses the cached per-key photo votes ($W/vlm, $W/vlm_head, $W/crops index) made once per key for the gold -- shared by gold and DS.
# Vehicles are matched to GT labels by id (nuScenes "nuscenes:<token>", Waymo "gt_"+sha256[:14]); unmatched ids are left as they are.
set -e
P=${V2B_PROJ}; W=${VT_W:-$P/blockout/gold_seqrun_v20/vehicle_tmpl}; C=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/veh/vt_ng
K=$1; IN=$2; OUT=$3; VER=${4:-v4}
[ -n "$K" ] && [ -f "$IN" ] && [ -n "$OUT" ] || { echo "usage: vt_post.sh KEY IN_SCENE OUT_DIR [v1|v2|v3|v4]"; exit 2; }
[ -f $W/crops/$K/index.json ] && [ -f $W/vlm_head/$K.json ] || { echo "NO_VLM_CACHE $K (run crops.py / vlm_cls.py / vlm_head.py for it first)"; exit 3; }
case $VER in
  v1) RV=replace_vehicles.py ;;
  v2) RV=replace_vehicles_v2.py; [ -f $W/vlm_mpv/$K.json ] || { echo "NO_VLM_MPV_CACHE $K (run vlm_mpv.py for it first)"; exit 3; } ;;
  v3) RV=replace_vehicles_v3.py; [ -f $W/vlm_mpv/$K.json ] || { echo "NO_VLM_MPV_CACHE $K (run vlm_mpv.py for it first)"; exit 3; }
      # a missing vlm_conv / vlm_conv_confirm cache = no convertible (replace_vehicles_v3 then keeps sedan etc.), not an error
      [ -f $W/vlm_conv/$K.json ] && [ -f $W/vlm_conv_confirm/$K.json ] || echo "NOTE no vlm_conv cache for $K -> no convertible" >&2 ;;
  v4) RV=replace_vehicles_v4.py; [ -f $W/vlm_mpv/$K.json ] || { echo "NO_VLM_MPV_CACHE $K (run vlm_mpv.py for it first)"; exit 3; }
      # v4 = v3 + straight truck / crew-cab pickup / nuScenes car pickups / construction machines (photo votes in $W/vlm_v4/{rear,doors,cons});
      # a missing vlm_conv or vlm_v4 cache = that rule does not fire (same as v3 for conv), not an error
      [ -f $W/vlm_conv/$K.json ] && [ -f $W/vlm_conv_confirm/$K.json ] || echo "NOTE no vlm_conv cache for $K -> no convertible" >&2 ;;
  *) echo "unknown VERSION $VER (v1 | v2 | v3 | v4)"; exit 2 ;;
esac
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 ${PV_PY_MAIN:-python} $C/$RV --key $K --scene $IN --out $OUT
