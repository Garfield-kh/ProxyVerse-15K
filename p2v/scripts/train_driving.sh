#!/bin/bash
# Driving-only baseline: two stages on the driving training index.
#   stage 1: control branch only, steps 0 -> 10000
#   stage 2: resume stage 1 (weights + optimizer), add backbone LoRA (rank 32), gradient accumulation 2, weight decay 0.1,
#            control dropout 0.05, steps 10000 -> 20000. The released driving-only baseline is stage-2 step 20000.
# Usage: P2V_BASE=<Wan2.2-TI2V-5B-Diffusers> DRIVING_INDEX=<driving train index json> RUNS=<output root> GPUS=0,1,2,3,4,5,6,7 bash scripts/train_driving.sh
set -eu
: "${P2V_BASE:?}" "${DRIVING_INDEX:?}" "${RUNS:?}"
GPUS=${GPUS:-0,1,2,3,4,5,6,7}; NP=$(echo "$GPUS" | tr ',' '\n' | grep -c .); PORT=${PORT:-29610}
cd "$(dirname "$0")/.."
COMMON="--ctl_mode real --workers 2 --lr 5e-5 --warmup 200 --seed 1234 --domain_weights ad=1 --group_sampling 1 --group_power indoor=0.75 \
  --subset_weights nuscenes=23.32,physai=42.23,waymo=29.43 --sample_train_fallback 0 --save_every 1000 --save_min 100000"
export CUDA_VISIBLE_DEVICES=$GPUS
S1=$RUNS/driving_stage1; S2=$RUNS/driving_stage2
torchrun --nnodes 1 --nproc_per_node $NP --master_addr 127.0.0.1 --master_port $PORT train.py --index "$DRIVING_INDEX" --out $S1 $COMMON \
  --max_steps 10000 --save_steps 2000,4000,6000,8000,10000 --sample_steps 1000,2000,4000,6000,8000,10000
torchrun --nnodes 1 --nproc_per_node $NP --master_addr 127.0.0.1 --master_port $PORT train.py --index "$DRIVING_INDEX" --out $S2 $COMMON \
  --resume $S1/ckpt/latest.pt --max_steps 20000 --save_steps 12000,14000,16000,18000,20000 --sample_steps 12000,16000,20000 \
  --accum 2 --weight_decay 0.1 --ctl_drop 0.05 --lora_rank 32 --lora_alpha 32 --lora_lr 1e-4
echo "driving-only baseline: $S2/ckpt/step020000.pt"
