#!/bin/bash
cd $V2B_PROJ/third_party/PromptHMR
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=${GPU:-1} TORCH_HOME=$V2B_PROJ/data/_scout/humans_temporal_r2/_phmr_cache/torch_hub HF_HOME=$V2B_PROJ/data/_scout/humans_temporal_r2/_phmr_cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
exec ${PV_PY_V2B_PHMR:-python} -u $V2B_PROJ/code/blockout_gold/indoor_v30/nymeria/nym_phmr_v2.py --list $1
