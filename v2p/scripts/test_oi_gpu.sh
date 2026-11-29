#!/bin/bash
# GPU part of the outdoor / indoor test evaluation of one checkpoint (heads A, B, C, D), label-directory input.
# usage: bash scripts/test_oi_gpu.sh <CKPT_DIR> <STEP (6 digits)> <TEST_DATA> <OUT> <cards e.g. 0,1> [outdoor|indoor|both]
#   CKPT_DIR holds {head,traj,ghead,joint}_step<STEP>.pt.  TEST_DATA holds labels_<dom>_test/, ground_<dom>_test/, bev_test/test/, and the frame-time
#   file $TIMES (default <TEST_DATA>/times_test.npz).  Optional: KEYS_OUTDOOR / KEYS_INDOOR = comma separated subset of segment keys.  PY = python.
# Card plan: >= 3 cards -> 1st card runs head D only, the others share A / B-cache / C as shards; <= 2 cards -> every card is one shard and
# D runs on the 1st (outdoor) / 2nd (indoor) card.  Output flags: <OUT>/GPU_DONE (failed stages in gpu_bad).
set -u
H=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python}
export PYTHONUTF8=1 LC_ALL=C.UTF-8 LANG=C.UTF-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
R=$1; s=$2; T=$3; S=$4; CARDS=$5; DSEL=${6:-both}; TT=${TIMES:-$T/times_test.npz}
DOMS="outdoor indoor"; [ "$DSEL" = both ] || DOMS=$DSEL
mkdir -p $S; ST=$S/status; now() { date '+%F %T'; }
for f in head traj ghead joint; do [ -f $R/${f}_step$s.pt ] || { echo "missing $R/${f}_step$s.pt"; exit 2; }; done
IFS=, read -ra GL <<< "$CARDS"; n=${#GL[@]}
for dom in $DOMS; do
  L=$T/labels_${dom}_test; v=KEYS_${dom^^}; sel=${!v:-}
  $PY -B -c "
import json, glob, os, sys
ks = sorted(os.path.basename(p)[:-4] for p in glob.glob(sys.argv[1] + '/*.npz')); sel = [k for k in sys.argv[3].split(',') if k]
if sel: assert set(sel) <= set(ks), sorted(set(sel) - set(ks))[:5]; ks = [k for k in ks if k in sel]
json.dump(ks, open(sys.argv[2], 'w'))" $L $S/keys_$dom.json "$sel" || exit 2
done
echo "$(now) start run $R step $s domains [$DOMS] cards $CARDS out $S" >> $ST
SN=$n; [ $n -ge 3 ] && SN=$((n-1))
worker() {
  local i=$1 g=$2 bad="" si=$1; [ $n -ge 3 ] && si=$(( $1 - 1 ))
  export CUDA_VISIBLE_DEVICES=$g
  for dom in $DOMS; do
    want=0; [ $dom = indoor ] && [ $n = 2 ] && [ "$DOMS" != indoor ] && want=1; [ $i = $want ] || continue
    L=$T/labels_${dom}_test
    $PY -B $H/eval_bev_labels.py --ckpt $R/joint_step$s.pt --labels $L --keys_file $S/keys_$dom.json --out $S/evald_$dom --peek 2 --dump 1 \
      --split test_holdout --bev_root $T/bev_test --bev_split test > $S/evald_$dom.log 2>&1
    grep -q EVALD_DONE $S/evald_$dom.log || bad="$bad D_$dom"; echo "$(now) card $g D $dom bad [$bad]" >> $ST
  done
  [ $si -ge 0 ] && for dom in $DOMS; do
    L=$T/labels_${dom}_test; K=$S/keys_$dom.json; KC=$($PY -B -c "import json,sys;print(','.join(json.load(open(sys.argv[1]))))" $K); GR=$T/ground_${dom}_test
    $PY -B $H/infer_dense.py infer --labels $L@$K --ckpt $R/head_step$s.pt --out $S/pred_${dom}_raw --shard $si/$SN > $S/infer_${dom}_$si.log 2>&1
    grep -q INFER_DONE $S/infer_${dom}_$si.log || bad="$bad A_$dom"
    $PY -B $H/infer_traj_cache.py --labels $L --split test_holdout --ckpt $R/head_step$s.pt --out $S/tc_$dom --stride 12 --keys $KC --percep r26 --shard $si/$SN > $S/traj_cache_${dom}_$si.log 2>&1
    grep -q CACHE_DONE $S/traj_cache_${dom}_$si.log || bad="$bad Bcache_$dom"
    $PY -B $H/infer_ground_labels.py --labels $L --ground $GR --ckpt $R/ghead_step$s.pt --out $S/gpred_$dom --split test_holdout --keys $KC --shard $si/$SN > $S/ginfer_${dom}_$si.log 2>&1
    grep -q INFER_DONE $S/ginfer_${dom}_$si.log || bad="$bad C_$dom"
    echo "$(now) card $g A/B-cache/C $dom shard $si/$SN bad [$bad]" >> $ST
  done
  echo "$bad" > $S/W${i}_bad
}
for i in $(seq 0 $((n-1))); do worker $i ${GL[$i]} & done
wait
bad="$(cat $S/W*_bad | tr '\n' ' ')"
for dom in $DOMS; do
  g=${GL[0]}; [ $dom = indoor ] && [ $n -gt 1 ] && [ "$DOMS" != indoor ] && g=${GL[1]}
  ( CUDA_VISIBLE_DEVICES=$g $PY -B $H/infer_traj.py infer --times $TT --cache $S/tc_$dom --ckpt $R/traj_step$s.pt --out $S/traj_$dom --allow_test 1 > $S/traj_infer_$dom.log 2>&1
    grep -q INFER_DONE $S/traj_infer_$dom.log && echo ok > $S/BINF_${dom}_OK ) &
done
wait
for dom in $DOMS; do [ -f $S/BINF_${dom}_OK ] || bad="$bad Binfer_$dom"; done
echo "$DOMS" > $S/DOMAINS; echo "$bad" > $S/gpu_bad; echo ok > $S/GPU_DONE; echo "$(now) GPU_DONE failed stages [$bad]" >> $ST
