#!/bin/bash
CODE=${V2B_CLEAN_CODE:-$(cd "$(dirname "$0")" && pwd)}   # [rel_pipe] code dir = this copy (override with V2B_CLEAN_CODE)
# lane_clean5.sh: = lane_clean4.sh, but the per-GPU start lock lasts GLOCK s (env, default 40). Pinned lanes on whole cards: GLOCK=12.
# lane_clean6.sh: = lane_clean5.sh but renders with rwin_clean_fast.sh (tile-culled raster, output bit-identical, checked on 8 windows).
# lane_clean7.sh: = lane_clean6.sh but waits PSLEEP (env, default 3) + 0-3 s between GPU picks instead of 20-40 s (pinned lanes lost 20-40 s per window).
# lane_clean4.sh "GPULIST" ORDERFILE (clean_v43,; lane_clean3.sh + GPU memory guard against OOM on shared cards):
# a window starts on the GPU of GPULIST with the most free memory only if it has >= MINFREE MiB (default 20000; one render peaks at 4-20 GB),
# and only one start per GPU per 40 s (lock dir C/glock/HOST_GPU), so simultaneous starts cannot all see the same free memory.
# OOM failures: claim removed and window appended to C/retry.txt (rendered again in a later sweep). Other failures -> C/fail.txt.
# Waits while C/HOLD_HOST exists. Stop: C/STOP, C/STOP_HOST, C/STOP_PID_<pid>. Log log/l2_HOST_PID.log.
PSLEEP=${PSLEEP:-3}; C=${V2B_HV}/clean_v43; GL=$1; Q=$2; MF=${MINFREE:-20000}; h=$(hostname); L=$C/log/l2_${h}_$$.log; mkdir -p $C/glock
stop(){ [ -e $C/STOP ] || [ -e $C/STOP_$h ] || [ -e $C/STOP_PID_$$ ]; }
pick(){ local f g; for g in $(for x in $GL; do echo "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $x 2>&-) $x"; done | sort -rn | awk -v m=$MF '$1>=m{print $2}'); do
  mkdir $C/glock/${h}_$g 2>&- && { ( sleep ${GLOCK:-40}; rmdir $C/glock/${h}_$g ) > $C/log/glock.out 2>&1 0<&- & echo $g; return; }; done; }
for w in $(cat $Q); do
  stop && break
  [ -s $C/wm/$w/final.mp4 ] && continue; [ -e $C/claim/$w ] && continue
  while [ -e $C/HOLD_$h ] && ! stop; do sleep 20; done; stop && break
  g=$(pick); while [ -z "$g" ] && ! stop; do sleep $((PSLEEP + RANDOM % 4)); g=$(pick); done; stop && break
  mkdir $C/claim/$w 2>&- || { rmdir $C/glock/${h}_$g 2>&-; continue; }; t0=$(date +%s)
  r=$(bash $CODE/rwin_clean_fast.sh $w $g 2>&1 | tail -n 1); echo "$(date +%H:%M:%S) $w $(( $(date +%s)-t0 ))s g$g $r" >> $L
  case "$r" in OK*) ;;
    *) if [ -f $C/wm/$w/render.log ] && grep -q OutOfMemory $C/wm/$w/render.log; then echo "$w" >> $C/retry.txt; rmdir $C/claim/$w; else echo "$w $h $g $r" >> $C/fail.txt; fi ;; esac
done
echo "$(date +%H:%M:%S) END" >> $L
