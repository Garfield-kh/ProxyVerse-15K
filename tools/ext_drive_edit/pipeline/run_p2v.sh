#!/bin/bash
# p2v (multi-domain m4 step020000, VACE, cfg 3.0, 40 steps) on the given index keys. Writes <W>/p2v/inputs/<k>/ and <W>/p2v/gen/<k>.mp4.
# usage: bash pipeline/run_p2v.sh <W> <index.json> <keys comma> <CUDA_VISIBLE_DEVICES> [cores] [tag]
set -u
source "$(dirname "$0")/../env.sh"; need P2V_CKPT P2V_BASE
W=$1; IDX=$2; KEYS=$3; CARD=$4; C=${5:-}; TAG=${6:-p2v}
export CUDA_VISIBLE_DEVICES=$CARD P2V_CACHE=$W/cache OMP_NUM_THREADS=4
mkdir -p $W/logs $W/cache
echo "$(date '+%F %T') p2v $TAG CUDA_VISIBLE_DEVICES=$CARD pid $$ keys $KEYS" >> $W/logs/p2v.status
cd $PROXYVERSE_ROOT/p2v
$(pin $C) $PY_P2V -u generate.py --index $IDX --model vace --ckpt $P2V_CKPT \
  --cfg 3.0 --steps 40 --inputs_dir $W/p2v/inputs --keys $KEYS --out $W/p2v/gen > $W/logs/p2v_$TAG.log 2>&1
echo "$(date '+%F %T') p2v $TAG CUDA_VISIBLE_DEVICES=$CARD rc $?" >> $W/logs/p2v.status
