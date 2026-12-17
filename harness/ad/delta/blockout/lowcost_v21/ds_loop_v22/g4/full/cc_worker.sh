#!/bin/bash
# READINESS: camcache worker for FULL (queue $F/cc_queue_full.txt). cc_worker.sh sd|tree GPU TAG  (runs on the local host; output = g4/camcache/<k> canonical)
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; F=$D/g4/full; C=$D/g4/camcache; M=$1; G=$2; T=$3
export PYTHONPATH=${PV_EXT}/ext_rgbd/gitclone/Depth-Anything-3/src${PYTHONPATH:+:$PYTHONPATH} CUDA_VISIBLE_DEVICES=$G CC_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HOME="${PV_LOCAL_DIR:-/tmp}/hf_cc" TORCH_HOME="${PV_LOCAL_DIR:-/tmp}/torch_cc"
cd $C/_code
if [ $M = sd ]; then exec ${PV_PY_RGBD:-python} -u camcache.py --worker full_$T --gpu 0 --queue $F/cc_queue_full.txt
else exec ${PV_PY_SAM3:-python} -u camcache_tree.py --worker fulltree_$T --queue $F/cc_queue_full.txt --mem_gb 9; fi
