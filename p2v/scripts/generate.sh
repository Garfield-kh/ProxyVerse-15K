#!/bin/bash
# Generate the test videos of one baseline, one process per GPU (sharded).
# Usage: P2V_BASE=<...> INDEX=<test index json> CKPT=<baseline .pt> INPUTS=<inputs dir> OUT=<output dir> GPUS=0,1,2,3 \
#        [CFG=3.0] [KEYS=<file with one key per line>] [CTL_MODE=real|blank] bash scripts/generate.sh
set -eu
: "${P2V_BASE:?}" "${INDEX:?}" "${CKPT:?}" "${INPUTS:?}" "${OUT:?}"
GPUS=${GPUS:-0}; CFG=${CFG:-3.0}; CTL_MODE=${CTL_MODE:-real}
cd "$(dirname "$0")/.."
KARG=""; [ -n "${KEYS:-}" ] && KARG="--keys $(grep . "$KEYS" | paste -sd,)"
IFS=, read -ra G <<< "$GPUS"; N=${#G[@]}; mkdir -p "$OUT"
for i in "${!G[@]}"; do
  CUDA_VISIBLE_DEVICES=${G[$i]} python -u generate.py --index "$INDEX" --model vace --ckpt "$CKPT" --ctl_mode $CTL_MODE --cfg $CFG --steps 40 \
    --inputs_dir "$INPUTS" --out "$OUT" --shard $i/$N $KARG > "$OUT/_gen_$i.log" 2>&1 &
done
wait; echo "done: $(ls "$OUT" | grep -c '\.mp4$') videos in $OUT"
