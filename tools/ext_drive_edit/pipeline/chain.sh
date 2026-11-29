#!/bin/bash
# Whole chain for one prepared segment (run prep.py first) on one GPU:
#   stage a: v2p -> post (CPU) -> torch render of the original scene -> projection check (CPU)
#   stage b: edits (CPU) -> torch render of each edited scene -> p2v index -> p2v -> four-panel compose (CPU)
# usage: bash pipeline/chain.sh <W> <key> <person|vehicle> <CUDA_VISIBLE_DEVICES> [cores]
# env:   STAGE=all|a|b (default all); EDIT_START=<frame> (vehicle edits: window start, default 0);
#        SKIP_EDIT=1 (stage b: keep the edit jsons already in <W>/edit/<key>/, e.g. after tuning the knobs by hand);
#        P2V_EDITS=orig,cutin,... (which clips go through p2v; default orig + all edits of the kind)
set -u
source "$(dirname "$0")/../env.sh"
W=$1; k=$2; KIND=$3; CARD=$4; C=${5:-}
case $KIND in person) EDITS=del,move,add;; vehicle) EDITS=cutin,turn,brake,aggr;; *) echo "kind must be person or vehicle"; exit 2;; esac
STAGE=${STAGE:-all}; P2V_EDITS=${P2V_EDITS:-orig,$EDITS}
PY="$(pin $C) $PY_V2P -B"; P=$TOOL/pipeline
mkdir -p $W/logs $W/render $W/check; ST=$W/logs/chain_$k.status; log() { echo "$(date '+%F %T') CUDA_VISIBLE_DEVICES=$CARD $*" >> $ST; }
log "chain $KIND stage $STAGE start pid $$"
if [ "$STAGE" = all ] || [ "$STAGE" = a ]; then
  IT=$W/v2p_in/items_$k.tsv; head -1 $W/v2p_in/items.tsv > $IT; awk -F'\t' -v k=$k '$1==k' $W/v2p_in/items.tsv >> $IT
  bash $P/run_v2p.sh $IT $W/v2p_out/$k $CARD $C; log "v2p $(tail -n 2 $W/v2p_out/$k/status | tr '\n' ' ')"
  bash $P/post.sh $W $k $W/v2p_out/$k $C; log "post $(grep -c 'rc 0' $W/scene/$k/status)/7 rc0"
  [ -f $W/scene/$k/ctl/$k/scene_cam.json ] || { log "FAIL no scene"; exit 1; }
  bash $P/render.sh $W $k $W/scene/$k/ctl/$k/scene_cam.json $W/render/${k}__orig.mp4 $CARD $C; log "render orig"
  FR=0,40,80,120; [ $(ls $W/data/$k/frames | wc -l) -lt 130 ] && FR=0,25,50,75
  CUDA_VISIBLE_DEVICES= $PY $TOOL/check/projcheck.py $W $k $W/render/${k}__orig.mp4 $W/check/$k.jpg $FR > $W/logs/proj_$k.log 2>&1; log "projcheck $(tail -n 1 $W/logs/proj_$k.log)"
  log CHAIN_A_END
fi
if [ "$STAGE" = all ] || [ "$STAGE" = b ]; then
  if [ "${SKIP_EDIT:-0}" != 1 ]; then
    if [ $KIND = person ]; then CUDA_VISIBLE_DEVICES= $PY $TOOL/edits/person.py $W $k > $W/logs/edit_$k.log 2>&1
    else CUDA_VISIBLE_DEVICES= $PY $TOOL/edits/vehicle.py $W $k ${EDIT_START:-0} > $W/logs/edit_$k.log 2>&1; fi
    log "edit $(tail -n 1 $W/logs/edit_$k.log | cut -c1-300)"
  fi
  for e in ${EDITS//,/ }; do [ -f $W/edit/$k/$e.json ] && bash $P/render.sh $W $k $W/edit/$k/$e.json $W/render/${k}__$e.mp4 $CARD $C; done; log "render $EDITS"
  IX=$W/p2v/index_$k.json; rm -f $IX
  CUDA_VISIBLE_DEVICES= $PY $P/p2v_index.py $W $k $IX --edits orig,$EDITS > $W/logs/index_$k.log 2>&1
  KS=$(echo $P2V_EDITS | tr "," "\n" | sed "s/^/${k}__/" | paste -sd,)
  bash $P/run_p2v.sh $W $IX $KS $CARD "$C" $k; log "p2v done $KS"
  CUDA_VISIBLE_DEVICES= $PY $TOOL/compose/compose.py $W $k > $W/logs/compose_$k.log 2>&1; log "compose $(tail -n 1 $W/logs/compose_$k.log)"
  log CHAIN_B_END
fi
log CHAIN_END
