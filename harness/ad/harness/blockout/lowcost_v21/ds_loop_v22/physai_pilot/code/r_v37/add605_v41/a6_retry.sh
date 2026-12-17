#!/bin/bash
# a6_retry.sh KEY...: put failed segments back in queue (only segments with rc!=0 in state/end). Move end and claim into _trash; do not redo completed steps (done_ marker); do not rerun later segments already chain_done.
#  Each step marks done_ only after acceptance passes, so steps that fail acceptance rerun on retry, and a6_seg.sh first moves old output of that step into the segment directory _trash.
#  Segments where scene build failed: move the old partial output directory to _trash in the same directory (do not delete), then rebuild.
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/add605_v41/a6_env.sh
T=$PP/code/r_v34/ds_trial; ts=$(date +%s); mkdir -p $A/_trash/retry
for K in "$@"; do
  e=$A/state/end/$K; [ -e $e ] || { echo "$K: no end"; continue; }; grep -q "^[^ ]* rc=0 " $e && { echo "$K: rc=0, skip"; continue; }
  ls $A/state/run/*/$K 2>&- | grep -q . && { echo "$K: still running"; continue; }
  if [ ! -e $A/seg/$K/done_sample ]; then d=$T/ds/out/PHYSAI_DSF_A6; [ -e $d/$K ] && { mkdir -p $d/_trash; mv $d/$K $d/_trash/$K.$ts; }; r=$T/ds/runs/b30/PHYSAI_DSF_A6; [ -e $r/$K ] && { mkdir -p $r/_trash; mv $r/$K $r/_trash/$K.$ts; }
    [ -e "${PV_LOCAL_DIR:-/tmp}/dsloop_physai/b30/PHYSAI_DSF_A6/$K" ] && echo "$K: note there is an old run directory under ${PV_LOCAL_DIR:-/tmp}/dsloop_physai on this machine (move it if needed)"; fi
  mv $e $A/_trash/retry/$K.end.$ts; for c in c s; do [ -e $A/claim/$c/$K ] && mv $A/claim/$c/$K $A/_trash/retry/$K.$c.$ts; done
  echo -e "$K\tRETRY\t$(a6now)" >> $A/seg_done.txt; echo "$K: requeued"
done
