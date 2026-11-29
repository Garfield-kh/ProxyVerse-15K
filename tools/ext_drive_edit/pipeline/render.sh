#!/bin/bash
# torch render (pipeline/edit_render.py, the AD scene renderer) of one scene. CUDA_VISIBLE_DEVICES "cpu" renders on the CPU (slow).
# usage: bash pipeline/render.sh <W> <key> <scene.json> <out.mp4> <CUDA_VISIBLE_DEVICES|cpu> [cores]
set -u
source "$(dirname "$0")/../env.sh"
W=$1; k=$2; SC=$3; OUT=$4; CARD=$5; C=${6:-}
if [ "$CARD" = cpu ]; then DEV="--device cpu"; else DEV="--device cuda --gpu $CARD"; fi
export CUDA_VISIBLE_DEVICES=$CARD EXT_CAMS=$W/v2p_in/cams EXT_FRAMES=$W/data/$k/frames OMP_NUM_THREADS=2
[ "$CARD" = cpu ] && export CUDA_VISIBLE_DEVICES=
mkdir -p $W/logs "$(dirname "$OUT")"
echo "$(date '+%F %T') render $k CUDA_VISIBLE_DEVICES=$CARD pid $$ -> $OUT" >> $W/logs/render.status
$(pin $C) $PY_RENDER -B $TOOL/pipeline/edit_render.py --key $k --scene $SC --out $OUT $DEV > $OUT.log 2>&1
echo "$(date '+%F %T') render $k CUDA_VISIBLE_DEVICES=$CARD rc $? $(tail -n 1 $OUT.log | cut -c1-200)" >> $W/logs/render.status
