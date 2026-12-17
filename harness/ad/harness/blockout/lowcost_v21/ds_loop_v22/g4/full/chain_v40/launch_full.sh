#!/bin/bash
# launch_full.sh [prep|go|render]  -- one-shot full rollout launch (v6 final 1653 segments) (chain_v40). go starts the full rollout.
#   prep   : write the segment list $OUT/list.txt (the 225 ground-reconstruction segments first, longest first)
#   go     : run the chain over the list on this machine (run_chain.sh; renders while running unless RENDER=0)
#   render : render catch-up, repeatable: renders only segments already chain_done and never rendered (e.g. after go with RENDER=0)
# settings come from the environment as in run_chain.sh (NPAR, VLM_SLOTS, RENDER, RENDER_GPUS, GPU_JOBS); driving CPU load is
#   about 30 per 12 segments.  Several machines sharing the work tree: give each a disjoint part of list.txt (see run_chain.sh).
set -u
G4=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/full; CH=$G4/chain_v40
OUT=${OUT:-$CH/out_full}; EP=${VLM_EP:-${V2B_QWEN_BASE}/v1/chat/completions}
mkdir -p $OUT
case ${1:-prep} in
prep)
  awk '{print $1, $2}' $G4/final_map_full_v6.txt > $OUT/all.txt
  cut -f1 $G4/ground_frag_v39/list_r51_full.tsv > $OUT/gr51_keys.txt
  # ground segments first
  ( grep -F -f $OUT/gr51_keys.txt $OUT/all.txt; grep -v -F -f $OUT/gr51_keys.txt $OUT/all.txt ) > $OUT/list.txt
  wc -l $OUT/all.txt $OUT/list.txt ;;
go)
  [ -s $OUT/list.txt ] || { echo "run prep first"; exit 1; }
  cd $CH && (OUT=$OUT VLM_EP=$EP setsid nohup ./run_chain.sh $OUT/list.txt > $OUT/go.nohup 2>&1 0<&- &)
  echo "launched go $(date '+%m-%d %H:%M')" >> $OUT/launch.log ;;
render)
  [ -s $OUT/list.txt ] || { echo "run prep first"; exit 1; }
  cd $CH && (OUT=$OUT VLM_EP=$EP STEPS=none RENDER=1 setsid nohup ./run_chain.sh $OUT/list.txt > $OUT/render.nohup 2>&1 0<&- &) ;;
esac
