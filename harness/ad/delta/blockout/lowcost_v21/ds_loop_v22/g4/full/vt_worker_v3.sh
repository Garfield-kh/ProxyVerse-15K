#!/bin/bash
# READINESS vt_worker_v3.sh (v3: candidate = sampled & not ok in done.txt & no fail marker; stale partial VT files of a candidate moved to _trash/vt_redo first so vt_cache redoes it; run with VT30_UTIL=0.88 on a dedicated 30B GPU)
# was: vt_worker_v2.sh (= vt_worker.sh with vt_cache_full.sh: 30B util fix + LOUD on engine failure) GPU4B GPU30B [BATCHMAX] : streaming NG vehicle-photo-vote cache (vt_cache_ng.sh, same code/models as VAL64) for FULL1 keys
#   whose DS sample is done (final/ROUNDS_UPLOAD_DONE) and that have no vlm_head+vlm_mpv yet. Batches of <= BATCHMAX, VT_W=$F/vtcache, VT_R3 per batch.
#   Stop: touch $F/STOP_VT.  Log: $F/logs/vt/worker.log ; per batch dir $F/logs/vt/bNNN
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; F=$D/g4/full; G4=$1; G30=$2; BM=${3:-150}
export VT_W=$F/vtcache; mkdir -p $VT_W/vlm_head $VT_W/vlm_mpv $F/logs/vt $F/vt_r3
n=$(ls $F/logs/vt | grep -c "^b"); WL=$F/logs/vt/worker.log
while [ ! -e $F/STOP_VT ]; do
  : > $F/logs/vt/cand.txt
  for k in $(cat $F/order_FULL1.txt); do [ -e $D/FULL1/$k/final/ROUNDS_UPLOAD_DONE ] || continue
    grep -q "^$k ok" $F/logs/vt/done.txt 2>>$WL && continue; [ -e $F/logs/vt/fail_$k ] && continue; echo $k >> $F/logs/vt/cand.txt; done
  nc=$(wc -l < $F/logs/vt/cand.txt)
  if [ $nc = 0 ]; then left=0; for k in $(cat $F/order_FULL1.txt); do grep -q "^$k ok" $F/logs/vt/done.txt 2>>$WL || [ -e $F/logs/vt/fail_$k ] || { left=1; break; }; done; [ $left = 0 ] && break; sleep 120; continue; fi
  n=$((n+1)); B=$F/logs/vt/b$(printf %03d $n); mkdir -p $B; head -$BM $F/logs/vt/cand.txt > $B/keys.txt
  echo "$(date +%H:%M) batch $n keys $(wc -l < $B/keys.txt) (cand $nc)" >> $WL
  for k in $(cat $B/keys.txt); do for s_ in vlm_head vlm_mpv vlm vlm_conv vlm_conv_confirm vlm_cls; do [ -e $VT_W/$s_/$k.json ] && { mkdir -p $F/_trash/vt_redo/b$n/$s_; mv $VT_W/$s_/$k.json $F/_trash/vt_redo/b$n/$s_/; }; done; done
  VT_R3=$F/vt_r3/b$(printf %03d $n) bash $D/g4/full/vt_cache_full.sh $B/keys.txt "$D/FULL1/{k}/final/scene.json" $G4 $G30 $B > $B/main.log 2>&1 0<&-
  vl=$(grep -c VT_LOUD $B/main.log)
  for k in $(cat $B/keys.txt); do if [ $vl = 0 ] && [ -f $VT_W/vlm_head/$k.json ] && [ -f $VT_W/vlm_mpv/$k.json ]; then echo "$k ok" >> $F/logs/vt/done.txt
    else echo "$k batch$n" > $F/logs/vt/fail_$k; echo -e "$k\tVT\t$(date +%m-%d_%H:%M)\tvt_cache_ng batch $n failed (VT_LOUD=$vl or no vlm_head/vlm_mpv; see $B/main.log)" >> $F/LOUD.tsv; fi; done
  echo "$(date +%H:%M) batch $n done: $(tail -3 $B/main.log | tr '\n' ' ')" >> $WL
done; echo "VT_WORKER_END $(date +%H:%M)" >> $WL
