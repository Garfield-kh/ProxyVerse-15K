#!/bin/bash
# All per-clip proxy-to-video metrics of one method (resumable: existing json files are skipped).
# Usage:
#   METHOD=<name> GEN=<dir with <key>.mp4> INPUTS=<inputs dir> KEYS=<file, one key per line> OUT=<runs dir> GPU=<card> \
#   PY_PI3=<python with torch + Pi3> PY_LPIPS=<python with lpips> [PY_GDINO=<python with GroundingDINO>] \
#   [OBJ=1 MANIFEST=<test index> PAIRS=<seg->scene_json tsv> OBOX_TABLE=<tsv>] [FVD_SUBSETS=all] bash run_p2v_metrics.sh
# Environment needed by the scripts: PI3_REPO, PI3_CKPT (Pi3X); GDINO_REPO, GDINO_CKPT, GDINO_BERT (object recall); I3D (FVD weights).
# Writes $OUT/$METHOD/: metrics_a4.json (paper: camera on frames 4..48 anchored at frame 4), metrics_a0.json (anchor 0, supplementary),
#   lpips.json, struct.json, objpos.json (driving, OBJ=1), fvd_<subset>.json.
set -u
METHOD=${METHOD:?}; GEN=${GEN:?}; INPUTS=${INPUTS:?}; KEYS=${KEYS:?}; OUT=${OUT:?}; GPU=${GPU:?}; PY_PI3=${PY_PI3:?}; PY_LPIPS=${PY_LPIPS:?}
OBJ=${OBJ:-0}; FVD_SUBSETS=${FVD_SUBSETS:-all}; H=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
R=$OUT/$METHOD; mkdir -p "$R"; cp "$KEYS" "$R/keys.txt"
log() { echo "$(date +%T) $*"; }
IV=$R/_inputs_view; mkdir -p "$IV"; while read -r k; do [ -n "$k" ] && ln -sfn "$(cd "$INPUTS" && pwd)/$k" "$IV/$k"; done < "$KEYS"
GD="$METHOD=$GEN"
$PY_PI3 -B "$H/precheck.py" --inputs "$IV" --gen_dirs "$GD" --keys "@$KEYS" 0<&- || { log "precheck failed"; exit 1; }
run() { local out=$1; shift; [ -s "$out" ] && { log "exists $out"; return 0; }; log "== $(basename "$out")"; "$@" --out "$out.tmp" > "${out%.json}.log" 2>&1 0<&- && mv "$out.tmp" "$out" && log "ok $(basename "$out")" || log "FAILED $(basename "$out") (see ${out%.json}.log)"; }
run "$R/metrics_a4.json" $PY_PI3 -B -u "$H/video_metrics.py" --inputs "$IV" --gen_dirs "$GD" --cam_skip_first 1
run "$R/metrics_a0.json" $PY_PI3 -B -u "$H/video_metrics.py" --inputs "$IV" --gen_dirs "$GD" --cam_skip_first 0
run "$R/lpips.json" $PY_LPIPS -B -u "$H/lpips_metric.py" --inputs "$IV" --gen_dirs "$GD"
run "$R/struct.json" $PY_PI3 -B -u "$H/depth_edge.py" --inputs "$IV" --gen_dirs "$GD"
if [ "$OBJ" = 1 ]; then
  run "$R/objpos.json" ${PY_GDINO:?} -B -u "$H/object_recall.py" --inputs "$IV" --gen_dirs "$GD" --manifest "${MANIFEST:?}" --pairs "${PAIRS:?}" \
    --obox_module "$H/obox.py" --obox_table "${OBOX_TABLE:?}" --save_boxes
fi
IFS=, read -ra SS <<< "$FVD_SUBSETS"
for s in "${SS[@]}"; do
  if [ "$s" = all ]; then ks=$(grep . "$KEYS" | paste -sd,); else ks=$($PY_PI3 -B "$H/subset_keys.py" "${MANIFEST:?}" "$s" "$KEYS" 0<&-); fi
  [ -z "$ks" ] && continue
  run "$R/fvd_$s.json" $PY_PI3 -B -u "$H/fvd.py" --real "inputs:$IV" --gen_dirs "$GD" --start 1 --bootstrap 1000 --keys "$ks" --weights "${I3D:?}"
done
log METRICS_DONE "$METHOD"
