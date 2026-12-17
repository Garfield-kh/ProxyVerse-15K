#!/bin/bash
# Example: start the large vision model server (OpenAI-compatible vLLM) that V2B_QWEN_BASE points to.
# Settings are the ones used for the released outdoor chain; adjust to your GPUs.
#   QWEN_MODEL_PATH   local checkpoint directory (required)
#   QWEN_PORT         listen port (default 8000); then V2B_QWEN_BASE=http://127.0.0.1:$QWEN_PORT
#   QWEN_TP           tensor-parallel size (default 4)
#   QWEN_GPUS         CUDA_VISIBLE_DEVICES (default 0,1,2,3)
#   QWEN_HOST         listen address (default 127.0.0.1 = this machine only; use another address only behind a firewall)
#   QWEN_API_KEY      optional API key, handed to vLLM as VLLM_API_KEY; requests must then send "Authorization: Bearer <key>"
#                     (the harness clients send no key: use it only when a proxy in front of the server adds the header)
#   QWEN_THINK_OFF    1 = thinking off unless a request asks for it (the outdoor launchers expect this)
#   VLLM              vllm executable (default: vllm on PATH)
#   VLLM_CACHE_ROOT   compile cache directory (optional)
# Run in the background, e.g.: setsid nohup bash serve_qwen_vllm.sh > qwen_vllm.log 2>&1 0<&- &
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${QWEN_GPUS:-0,1,2,3}
export VLLM_USE_FLASHINFER_SAMPLER=0
if [ -n "${QWEN_API_KEY:-}" ]; then export VLLM_API_KEY="$QWEN_API_KEY"; fi
EXTRA=(); if [ "${QWEN_THINK_OFF:-0}" = 1 ]; then EXTRA=(--default-chat-template-kwargs '{"enable_thinking": false}'); fi
if [ -n "${VLLM_CACHE_ROOT:-}" ]; then export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$VLLM_CACHE_ROOT/inductor}; mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR"; fi
exec ${VLLM:-vllm} serve "${QWEN_MODEL_PATH:?set QWEN_MODEL_PATH}" \
  --tensor-parallel-size ${QWEN_TP:-4} --max-model-len 65536 --gpu-memory-utilization 0.80 --max-num-seqs 32 \
  --enable-prefix-caching --reasoning-parser qwen3 --limit-mm-per-prompt '{"image": 32}' --trust-remote-code \
  --host "${QWEN_HOST:-127.0.0.1}" --port ${QWEN_PORT:-8000} --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-expert-parallel --served-model-name qwen3.8 qwen qwen3-vl-30b --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  ${EXTRA[@]+"${EXTRA[@]}"}
