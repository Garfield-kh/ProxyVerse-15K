#!/bin/bash
# CPU scoring of the outdoor / indoor test evaluation after scripts/test_oi_gpu.sh (reference = gold test labels).
# usage: bash scripts/test_oi_cpu.sh <OUT of test_oi_gpu.sh> <TEST_DATA> [workers]
#   A: eval_dense (score thr 0.25, centre distance 1 / 2 m / half) -> rows_<dom>.tsv ; B: stitch (configs/stitch_fixed27.json) + eval_traj score with the
#   reference cache <TEST_DATA>/fcache_<dom> (scripts/eval_ref_cache.py) ; C: ground eval --every 2 in 12 shards + exact merge ; D: evald_<dom>/evald.json
#   from the GPU part ; then tab_test_oi -> TAB.json / TAB.md.  Flag <OUT>/CPU_DONE (failed stages in cpu_bad).
set -u
H=$(cd "$(dirname "$0")" && pwd); C=$(dirname $H)/configs; PY=${PY:-python}
export PYTHONUTF8=1 LC_ALL=C.UTF-8 LANG=C.UTF-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
S=$(readlink -f $1); T=$2; EW=${3:-12}; GP=12; ST=$S/cpu_status; bad=""; now() { date '+%F %T'; }
[ -f $S/GPU_DONE ] || { echo "no GPU_DONE in $S"; exit 2; }
for dom in $(cat $S/DOMAINS); do
  L=$T/labels_${dom}_test; GR=$T/ground_${dom}_test; KC=$($PY -B -c "import json,sys;print(','.join(json.load(open(sys.argv[1]))))" $S/keys_$dom.json)
  ( $PY -B $H/eval_dense.py $S/pred_${dom}_raw $L $S/pred_${dom}_raw/infer_meta.json $S/valmix_$dom.json 0.25 1,2,half $EW > $S/valmix_$dom.txt 2>&1 && \
    grep -q VALMIX_DONE $S/valmix_$dom.txt && $PY -B $H/valmon_tab.py 0 ${dom}test mix $S/valmix_$dom.json > $S/rows_$dom.tsv ) || bad="$bad A_$dom"
  ( $PY -B $H/stitch.py stitch --run $S/traj_$dom --labels $L --name st --set $C/stitch_fixed27.json --workers $EW > $S/traj_stitch_$dom.log 2>&1 && \
    $PY -B $H/eval_traj.py score --cache $T/fcache_$dom --pred_dir $S/traj_$dom/st --out $S/traj_ev_$dom.json --workers 8 --keys $KC > $S/traj_ev_$dom.txt 2>&1 && \
    grep -q "SCORE_DONE .* missing 0" $S/traj_ev_$dom.txt ) || bad="$bad B_$dom"
  pids=""; parts=""; cok=1
  for j in $(seq 0 $((GP-1))); do
    $PY -B $H/ground.py eval --labels $L --ground $GR --pred $S/gpred_$dom --out $S/geval_$dom.s$j.json --every 2 --split test_holdout --keys $KC --shard $j/$GP --raw 1 > $S/geval_$dom.s$j.log 2>&1 &
    pids="$pids $!"; parts="$parts $S/geval_$dom.s$j.json"
  done
  for p in $pids; do wait $p || cok=0; done
  { [ $cok = 1 ] && $PY -B $H/geval_merge.py $S/geval_$dom.json $parts > $S/geval_$dom.log 2>&1 && grep -q MERGE_DONE $S/geval_$dom.log; } || bad="$bad C_$dom"
  echo "$(now) $dom scored bad [$bad]" >> $ST
done
$PY -B $H/tab_test_oi.py $S > $S/tab.log 2>&1 || bad="$bad tab"
echo "$bad" > $S/cpu_bad; echo ok > $S/CPU_DONE; echo "$(now) CPU_DONE failed [$bad]" >> $ST
