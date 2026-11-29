#!/bin/bash
# Outdoor camera metrics with the keyframe-based reference camera (paper setting for the outdoor Rot. / ATE columns), one method.
# Run after run_p2v_metrics.sh (same METHOD / OUT; reuses $OUT/$METHOD/_inputs_view, creates it if missing). Resumable.
# Usage:
#   METHOD=<name> GEN=<dir with <key>.mp4> INPUTS=<inputs dir> KEYS=<outdoor key list> OUT=<runs dir> GPU=<card> PY_PI3=<python A> \
#   [VARIANTS=C] [FRAME_FLAGS=scene|<flags json>] bash run_outdoor_keyframe_camera.sh
# Environment needed: PI3_REPO, PI3_CKPT (Pi3X).
# VARIANTS (comma list): C = keyframe + PnP frames (paper) -> metrics_kfC.json; I = keyframe + interpolated frames -> metrics_kfI.json;
#   A = keyframes only -> metrics_kfA.json; P = PnP frames only -> metrics_kfP.json. All with frame 0 dropped (--cam_skip_first 1).
# Table: python summarize_outdoor.py --index <test index> --runs $OUT --methods <a,b> --keys $KEYS
set -u
METHOD=${METHOD:?}; GEN=${GEN:?}; INPUTS=${INPUTS:?}; KEYS=${KEYS:?}; OUT=${OUT:?}; GPU=${GPU:?}; PY_PI3=${PY_PI3:?}
VARIANTS=${VARIANTS:-C}; FRAME_FLAGS=${FRAME_FLAGS:-scene}; H=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
R=$OUT/$METHOD; mkdir -p "$R"
log() { echo "$(date +%T) $*"; }
IV=$R/_inputs_view; mkdir -p "$IV"; while read -r k; do [ -n "$k" ] && ln -sfn "$(cd "$INPUTS" && pwd)/$k" "$IV/$k"; done < "$KEYS"
GD="$METHOD=$GEN"
$PY_PI3 -B "$H/precheck.py" --inputs "$IV" --gen_dirs "$GD" --keys "@$KEYS" 0<&- || { log "precheck failed"; exit 1; }
run() { local out=$1; shift; [ -s "$out" ] && { log "exists $out"; return 0; }; log "== $(basename "$out")"; "$@" --out "$out.tmp" > "${out%.json}.log" 2>&1 0<&- && mv "$out.tmp" "$out" && log "ok $(basename "$out")" || log "FAILED $(basename "$out") (see ${out%.json}.log)"; }
declare -A FLAGS=([C]=keyframe,pnp [I]=keyframe,interp [A]=keyframe [P]=pnp)
IFS=, read -ra VS <<< "$VARIANTS"
for v in "${VS[@]}"; do
  [ -n "${FLAGS[$v]:-}" ] || { log "unknown variant $v"; exit 1; }
  run "$R/metrics_kf$v.json" $PY_PI3 -B -u "$H/keyframe_camera.py" --inputs "$IV" --gen_dirs "$GD" --cam_skip_first 1 \
    --frame_flags "$FRAME_FLAGS" --kf_flags "${FLAGS[$v]}"
done
log OUTDOOR_KEYFRAME_CAMERA_DONE "$METHOD"
