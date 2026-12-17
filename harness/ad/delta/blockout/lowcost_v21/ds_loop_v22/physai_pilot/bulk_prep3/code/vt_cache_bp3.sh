#!/bin/bash
# bulk_prep3 copy of g4/full/vt_cache_full.sh. Same code, models, prompts and order. Changes, nothing else:
#  1. Each vLLM step retries on its own. On shared cards vLLM's start-up memory profile fails when other processes on the card change memory during the ~30 s window
#     ("Error in memory profiling" = someone released, "No available memory for the cache blocks" = someone allocated), and 30B fails with "Free memory on device" when the card is short.
#     A retry costs ~30 s; before this one such failure threw away the whole 6-9 min batch of 24 segments.
#  2. Before each attempt wait until the card has the free memory the step needs (VT30_UTIL=0.88 -> 69.8 GiB of 79.32).
#  3. A segment only counts as done when every step of a full run passed: marker $VT_DONE/<k>. todo = segments without the marker.
#     The old todo looked at vlm_head + vlm_mpv only and step return codes were ignored, so a retry after a failed cls/conv/v4 had an empty todo, exit 0, and the segment went ok with those caches missing.
#  usage: VT_W=... VT_R3=... VT_DONE=... vt_cache_bp3.sh KEYFILE SCENE_TMPL({k}) GPU4B GPU30B LOGDIR
H=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3; N=$H/ds/veh/vt_ng
PY=${PV_PY_MAIN:-python}; VPY=${PV_PY_V2B_VLLM:-python}
KF=$1; TM=$2; G4=$3; G30=$4; L=$5; mkdir -p $L $VT_R3 $VT_DONE; : > $L/todo.txt
STEP_TRIES=${VT_STEP_TRIES:-8}; WAIT_S=${VT_WAIT_S:-1200}; NEED4=16000; NEED30=72500
T() { date +%H:%M:%S; }
for k in $(cat $KF); do [ -f $VT_DONE/$k ] && continue; echo $k >> $L/todo.txt; done
echo "$(T) todo $(wc -l < $L/todo.txt)"; [ -s $L/todo.txt ] || exit 0
export PATH=${PV_BIN_V2B_VLLM:+$PV_BIN_V2B_VLLM:}$PATH OMP_NUM_THREADS=8
FATAL="Engine core initialization failed\|OutOfMemoryError\|CUDA out of memory"
free_mib() { nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9; }
snapshot() {  # who holds this card by CUDA_VISIBLE_DEVICES (container nvidia-smi shows host PIDs); no killing, log only
  { echo "--- $(T) gpu$1 free $(free_mib $1) MiB"; for p in /proc/[0-9]*; do tr "\0" "\n" < $p/environ 2>/dev/null | grep -qx "CUDA_VISIBLE_DEVICES=$1" || continue; echo "${p#/proc/} $(tr "\0" " " < $p/cmdline 2>/dev/null | cut -c1-160)"; done; } >> $L/gpu_who.log 2>/dev/null
}
# step NAME GPU NEED_MIB [UTIL] [ARGS...]: rc 0 ok; start-up/memory failures retried; a failed log moves to NAME.log.aN (not read by pw.py's vlm_*.log scan), the last one stays as NAME.log
step() {
  local s=$1 g=$2 need=$3 util=$4 i rc t0 n; shift 4
  for i in $(seq 1 $STEP_TRIES); do
    t0=$(date +%s); while n=$(free_mib $g); [ "${n:-0}" -lt $need ] && [ $(( $(date +%s) - t0 )) -lt $WAIT_S ]; do sleep 15; done
    [ "${n:-0}" -lt $need ] && { echo "$(T) $s gpu$g free $n < $need after ${WAIT_S}s"; snapshot $g; }
    if [ -n "$util" ]; then VLM_GPU_UTIL=$util CUDA_VISIBLE_DEVICES=$g $VPY $s.py "$@" > $L/$s.log 2>&1; rc=$?
    else CUDA_VISIBLE_DEVICES=$g $VPY $s.py "$@" > $L/$s.log 2>&1; rc=$?; fi
    grep -q "$FATAL" $L/$s.log || { echo "$(T) $s rc=$rc try=$i"; return $rc; }
    echo "$(T) $s RETRY try=$i rc=$rc $(grep -ohE 'Error in memory profiling|No available memory for the cache blocks|Free memory on device[^)]*\)|OutOfMemoryError|CUDA out of memory' $L/$s.log | head -1)"
    snapshot $g
    [ $i -lt $STEP_TRIES ] && { mv $L/$s.log $L/$s.log.a$i; sleep 20; }
  done
  echo "$(T) $s GAVE_UP tries=$STEP_TRIES"; return 3
}
cd $N; CUDA_VISIBLE_DEVICES= $PY crops.py $(cat $L/todo.txt) > $L/crops.log 2>&1; rc0=$?; echo "$(T) crops rc=$rc0"
: > $L/rc.txt
( for s in vlm_cls vlm_head vlm_mpv; do step $s $G4 $NEED4 "" $L/todo.txt; r=$?; echo "$s $r" >> $L/rc.txt; done ) &
( for s in vlm_conv vlm_conv_confirm; do step $s $G30 $NEED30 ${VT30_UTIL:-0.6} $L/todo.txt; r=$?; echo "$s $r" >> $L/rc.txt; done ) &
wait
for k in $(cat $L/todo.txt); do S=$(echo $TM | sed "s#{k}#$k#g"); bash $N/vt_post.sh $k $S $VT_R3/$k v3 > $L/v3_$k.log 2>&1 & done; wait; echo "$(T) v3 reports $(ls $VT_R3/*/vehicle_report.json 2>>$L/err.log | wc -l)"
step vlm_v4 $G30 $NEED30 ${VT30_UTIL:-0.6}; r=$?; echo "vlm_v4 $r" >> $L/rc.txt
bad=$(grep -l "Engine core initialization failed\|OutOfMemoryError\|Traceback" $L/vlm_*.log $L/crops.log 2>&1 | grep -v "No such" | tr "\n" " "); nz=$(awk '$2!=0{printf "%s=%s ",$1,$2}' $L/rc.txt)
[ "$rc0" != 0 ] && nz="crops=$rc0 $nz"
[ -n "$bad$nz" ] && { echo "VT_LOUD step failure in: $bad rc: $nz"; exit 3; }
for k in $(cat $L/todo.txt); do [ -f $VT_R3/$k/vehicle_report.json ] && : > $VT_DONE/$k || echo "NO_V3_REPORT $k"; done
echo VT_CACHE_DONE
