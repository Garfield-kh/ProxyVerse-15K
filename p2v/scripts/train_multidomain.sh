#!/bin/bash
# Multi-domain baseline: two stages.
#   stage 1: driving + indoor index, domain weights ad=1, indoor=1, control branch only, steps 0 -> 8000
#   stage 2: driving + indoor + outdoor index, domain weights ad=1, indoor=1, outdoor=0.25; starts from the stage-1 step-8000
#            weights (fresh optimizer), adds backbone LoRA (rank 32), gradient accumulation 2, weight decay 0.1, control dropout 0.05,
#            steps 8000 -> 20000. The released multi-domain baseline is stage-2 step 20000.
# Usage: P2V_BASE=<...> STAGE1_INDEX=<driving+indoor train index> STAGE2_INDEX=<driving+indoor+outdoor train index> RUNS=<root> \
#        GPUS=0,1,2,3,4,5,6,7 bash scripts/train_multidomain.sh
# (STAGE1_INDEX / STAGE2_INDEX may each be a comma-separated list of index files; they are concatenated.)
set -eu
: "${P2V_BASE:?}" "${STAGE1_INDEX:?}" "${STAGE2_INDEX:?}" "${RUNS:?}"
GPUS=${GPUS:-0,1,2,3,4,5,6,7}; NP=$(echo "$GPUS" | tr ',' '\n' | grep -c .); PORT=${PORT:-29620}
cd "$(dirname "$0")/.."
COMMON="--ctl_mode real --workers 2 --lr 5e-5 --warmup 200 --seed 1234 --group_sampling 1 --group_power indoor=0.75 \
  --subset_weights nuscenes=23.32,physai=42.23,waymo=29.43 --save_every 1000 --save_min 100000"
export CUDA_VISIBLE_DEVICES=$GPUS
S1=$RUNS/multidomain_stage1; S2=$RUNS/multidomain_stage2
torchrun --nnodes 1 --nproc_per_node $NP --master_addr 127.0.0.1 --master_port $PORT train.py --index "$STAGE1_INDEX" --out $S1 $COMMON \
  --domain_weights ad=1,indoor=1 --max_steps 8000 --save_steps 2000,4000,8000 --sample_steps 200,500,1000
torchrun --nnodes 1 --nproc_per_node $NP --master_addr 127.0.0.1 --master_port $PORT train.py --index "$STAGE2_INDEX" --out $S2 $COMMON \
  --domain_weights ad=1,indoor=1,outdoor=0.25 --sample_train_fallback 1 --resume $S1/ckpt/step008000.pt --max_steps 20000 \
  --save_steps 10000,12000,14000,16000,18000,20000 --sample_steps 12000,16000,20000 \
  --accum 2 --weight_decay 0.1 --ctl_drop 0.05 --lora_rank 32 --lora_alpha 32 --lora_lr 1e-4
echo "multi-domain baseline: $S2/ckpt/step020000.pt"
