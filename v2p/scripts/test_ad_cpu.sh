#!/bin/bash
# CPU scoring of the driving test evaluation after scripts/test_ad_gpu.sh (reference = gold scenes of the evaluation set).
# usage: bash scripts/test_ad_cpu.sh <OUT of test_ad_gpu.sh> <EVALSET prefix (<p>.items.tsv, <p>.pairs.tsv, <p>.side.tsv)> <LABELS_DIR> <GROUND_DIR> [workers] [stitch set json]
#   A: filter_pred (thr 0.25) + eval_dense_ad (3D boxes vs gold, groups configs/groups_ad_baretree.json, far ignore waymo 60 / nuscenes 40 / physai 75 m)
#   B: eval_traj build (reference cache from the gold scenes) + stitch + eval_traj score.  Stitch set: the 6th argument, default
#      configs/stitch_fixed<N>.json with N = number of classes of the checkpoint (from <OUT>/g0/traj/raw/_meta.json): 27 = mixed, 15 = driving-only
#   C: eval_ground_items --every 2.  Every stage runs on all segments of the GPU run.  Flag <OUT>/CPU_DONE (cpu_bad).
set -u
H=$(cd "$(dirname "$0")" && pwd); C=$(dirname $H)/configs; PY=${PY:-python}; PY_AD=${PY_AD:-$PY}      # PY_AD: python of the box-scorer environment (requirements-eval-ad.txt)
export PYTHONUTF8=1 LC_ALL=C.UTF-8 LANG=C.UTF-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
S=$(readlink -f $1); EV=$2; LA=$3; GA=$4; EW=${5:-8}; THR=0.25; FAR="waymo:60,nuscenes:40,physai:75"; ST=$S/cpu_status; bad=""; now() { date '+%F %T'; }
[ -f $S/GPU_DONE ] || { echo "no GPU_DONE in $S"; exit 2; }
NS=$(cat $S/n_shards); mkdir -p $S/pred_raw $S/gpred $S/traj/raw
for i in $(seq 0 $((NS - 1))); do
  for d in $S/g$i/pred_raw/*/; do ln -sfn $d $S/pred_raw/$(basename $d); done
  for d in $S/g$i/gpred/*/; do ln -sfn $d $S/gpred/$(basename $d); done
  for f in $S/g$i/traj/raw/*.pkl; do ln -sfn $f $S/traj/raw/$(basename $f); done
done
cp $S/g0/traj/raw/_meta.json $S/traj/raw/_meta.json
NCLS=$($PY -B -c "import json,sys; print(len(json.load(open(sys.argv[1]))['cls']))" $S/traj/raw/_meta.json); SET=${6:-$C/stitch_fixed$NCLS.json}
[ -f "$SET" ] || { echo "no stitch set $SET for a $NCLS-class checkpoint: pass one as 6th argument"; exit 2; }; echo "$(now) classes $NCLS stitch set $SET" >> $ST
K=$(ls $S/pred_raw | paste -sd,); printf "%s\n" $(ls $S/pred_raw) > $S/keys.txt
$PY -B -W ignore $H/eval_ground_items.py --items $EV.items.tsv --labels $LA --ground $GA --pred $S/gpred --out $S/geval_all.json --every 2 --keys_file $S/keys.txt > $S/geval_all.log 2>&1 \
  && grep -q EVAL_DONE $S/geval_all.log || bad="$bad C"
$PY_AD -B $H/eval_traj.py build --items $EV.items.tsv --pairs $EV.pairs.tsv --ref_col gold_scene --oriented_tsv $EV.side.tsv --far_ign "$FAR" \
  --kpred $S/pred_raw --cache $S/cache_ref --workers $EW --allow_test --keys $K > $S/cache_build.log 2>&1 || bad="$bad B_cache"
$PY -B $H/stitch.py stitch --run $S/traj --labels $LA --name st --set $SET --workers $EW > $S/traj_stitch.log 2>&1 || bad="$bad B_stitch"
$PY_AD -B $H/eval_traj.py score --cache $S/cache_ref --pred_dir $S/traj/st --out $S/traj_ev_all.json --workers $EW --keys $K > $S/traj_ev_all.txt 2>&1 && grep -q "missing 0 " $S/traj_ev_all.txt || bad="$bad B"
$PY -B $H/filter_pred.py $S/pred_raw $S/pred $THR > $S/score_A.log 2>&1 || bad="$bad A_filter"
$PY_AD -B $H/eval_dense_ad.py --items $EV.items.tsv --pairs $EV.pairs.tsv --ref_col gold_scene --allow_test --oriented_tsv $EV.side.tsv --pred_dir $S/pred_t$THR \
  --out $S/eval_all --workers $EW --groups $C/groups_ad_baretree.json --far_ign "$FAR" --keys $K --note "driving test" >> $S/score_A.log 2>&1 \
  && $PY -B $H/valmon_tab.py 0 all $THR $S/eval_all > $S/rows_A_all.tsv || bad="$bad A"
echo "$bad" > $S/cpu_bad; echo ok > $S/CPU_DONE; echo "$(now) CPU_DONE failed [$bad]" >> $ST
