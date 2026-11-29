#!/bin/bash
# v2p (mixed model jmix27_r65f, step $V2P_STEP) on one items table written by prep.py: dense heads (A), trajectories (B), ground (C), BEV / dump (D).
# usage: bash pipeline/run_v2p.sh <W>/v2p_in/items_<key>.tsv <out dir> <CUDA_VISIBLE_DEVICES> [cores]
set -u
source "$(dirname "$0")/../env.sh"; need V2P_CKPT_DIR PI3_ROOT PI3X_CKPT
IT=$1; O=$2; CARD=$3; CORES=${4:-}
V=$(cd "$(dirname "$IT")" && pwd)   # v2p_in dir of prep.py (times.npz, bevlab_test/)
H=$PROXYVERSE_ROOT/v2p/scripts; CK=$V2P_CKPT_DIR; S=$V2P_STEP
PY="$(pin $CORES) $PY_V2P -B"
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4
mkdir -p $O; ST=$O/status; log() { echo "$(date '+%F %T') CUDA_VISIBLE_DEVICES=$CARD $*" >> $ST; }
log "start pid $$"
$PY $H/infer_dense.py infer --items $IT --allow_test --ckpt $CK/head_step$S.pt --out $O/pred_raw > $O/infer_A.log 2>&1; log "A rc $?"
$PY $H/infer_traj_cache.py --items $IT --allow_test 1 --ckpt $CK/head_step$S.pt --out $O/tc --stride 12 --percep r26 > $O/traj_cache.log 2>&1; log "Bcache rc $?"
$PY $H/infer_traj.py infer --times $V/times.npz --cache $O/tc --ckpt $CK/traj_step$S.pt --out $O/traj --allow_test 1 > $O/traj_infer.log 2>&1; log "B rc $?"
$PY $H/ground.py infer --items $IT --allow_test --ckpt $CK/ghead_step$S.pt --out $O/gpred > $O/infer_C.log 2>&1; log "C rc $? $(grep -c INFER_DONE $O/infer_C.log)"
$PY $H/infer_bev.py --ckpt $CK/joint_step$S.pt --items $IT --bev_root $V/bevlab_test --out $O/evald --peek 2 --dump 1 > $O/evald.log 2>&1; log "D rc $? $(grep -c EVALD_DONE $O/evald.log)"
log GPU_END
