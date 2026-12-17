#!/bin/bash
# READINESS FULL copy of ds/veh/vt_cache_ng.sh: 30B steps get VLM_GPU_UTIL=${VT30_UTIL:-0.6} (default 0.18 cannot hold the 30B weights -> engine init failed silently in VAL64 too), 4B steps unchanged;
#   any vLLM engine failure / OOM in a step log -> LOUD (exit 3).
# NG chain step (VAL64): per-key photo-vote vehicle cache for keys without one (gold built it only for FINAL121) -> $VT_W (union root:
#   symlinks to the gold cache + real files for new keys).  Same code/models/prompts as gold (ds/veh/vt_ng = copy of vehicle_tmpl with VT_W/VT_R3):
#   crops.py -> vlm_cls / vlm_head / vlm_mpv (Qwen3-VL-4B) -> vlm_conv / vlm_conv_confirm (30B) -> vt_post v3 on the DS scene (vehicle_report -> $VT_R3/<k>) -> vlm_v4 (30B).
#   usage: VT_W=... VT_R3=... vt_cache_ng.sh KEYFILE SCENE_TMPL({k}) GPU4B GPU30B LOGDIR      (keys that already have vlm_head + vlm_mpv are skipped)
H=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3; N=$H/ds/veh/vt_ng
PY=${PV_PY_MAIN:-python}; VPY=${PV_PY_V2B_VLLM:-python}
KF=$1; TM=$2; G4=$3; G30=$4; L=$5; mkdir -p $L $VT_R3; : > $L/todo.txt
for k in $(cat $KF); do [ -f $VT_W/vlm_head/$k.json ] && [ -f $VT_W/vlm_mpv/$k.json ] && continue; echo $k >> $L/todo.txt; done
echo "$(date +%H:%M) todo $(wc -l < $L/todo.txt)"; [ -s $L/todo.txt ] || exit 0
export PATH=${PV_BIN_V2B_VLLM:+$PV_BIN_V2B_VLLM:}$PATH OMP_NUM_THREADS=8
cd $N; CUDA_VISIBLE_DEVICES= $PY crops.py $(cat $L/todo.txt) > $L/crops.log 2>&1; echo "$(date +%H:%M) crops rc=$?"
if [ "$G4" = "$G30" ]; then   # one GPU for both models: the 4B steps, then the 30B steps
  ( for s in vlm_cls vlm_head vlm_mpv; do CUDA_VISIBLE_DEVICES=$G4 $VPY $s.py $L/todo.txt > $L/$s.log 2>&1; echo "$(date +%H:%M) $s rc=$?"; done )
  ( for s in vlm_conv vlm_conv_confirm; do VLM_GPU_UTIL=${VT30_UTIL:-0.6} CUDA_VISIBLE_DEVICES=$G30 $VPY $s.py $L/todo.txt > $L/$s.log 2>&1; echo "$(date +%H:%M) $s rc=$?"; done )
else
  ( for s in vlm_cls vlm_head vlm_mpv; do CUDA_VISIBLE_DEVICES=$G4 $VPY $s.py $L/todo.txt > $L/$s.log 2>&1; echo "$(date +%H:%M) $s rc=$?"; done ) &
  ( for s in vlm_conv vlm_conv_confirm; do VLM_GPU_UTIL=${VT30_UTIL:-0.6} CUDA_VISIBLE_DEVICES=$G30 $VPY $s.py $L/todo.txt > $L/$s.log 2>&1; echo "$(date +%H:%M) $s rc=$?"; done ) &
  wait
fi
for k in $(cat $L/todo.txt); do S=$(echo $TM | sed "s#{k}#$k#g"); bash $N/vt_post.sh $k $S $VT_R3/$k v3 > $L/v3_$k.log 2>&1 & done; wait; echo "$(date +%H:%M) v3 reports $(ls $VT_R3/*/vehicle_report.json 2>>$L/err.log | wc -l)"
VLM_GPU_UTIL=${VT30_UTIL:-0.6} CUDA_VISIBLE_DEVICES=$G30 $VPY vlm_v4.py > $L/vlm_v4.log 2>&1; echo "$(date +%H:%M) vlm_v4 rc=$?"
bad=$(grep -l "Engine core initialization failed\|OutOfMemoryError\|Traceback" $L/vlm_*.log $L/crops.log 2>&1 | grep -v "No such" | tr "\n" " "); [ -n "$bad" ] && { echo "VT_LOUD step failure in: $bad"; exit 3; }
echo VT_CACHE_DONE
