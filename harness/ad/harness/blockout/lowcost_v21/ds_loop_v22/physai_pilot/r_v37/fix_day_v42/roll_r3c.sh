#!/bin/bash
# roll_r3c.sh (roll_r3b.sh calls run_r3m.sh (extra P0_ll step merging b2 lane lines); extra todo: segments in b2 list but P0_ll not merged yet (P0_ll/<segment>/log.json has no added); log roll3c.<HALF>.log)
# roll_r3b.sh HALF NPAR [SLEEP=600]: continuous third-round post-processing loop. roll_r3.sh adds HALF=0|1, splitting segments into two halves by cksum of the segment name (one host runs 0, the other 1). Each round re-lists all segments that finished the nine steps; segments r3 has not post_done yet go to run_r3m.sh (it skips segments not ready from the second round).
#  Output $FD/full/out_r3. Stop: touch $FD/full/out_r3/STOP_POST (exits after the current round finishes). Concurrency can be changed: echo N > $FD/full/out_r3/NPAR.<HALF>.
FD=$(cd "$(dirname "$0")" && pwd); OUT=$FD/full/out_r3; H=$1; NP=$2; SL=${3:-600}; mkdir -p $OUT/lists $OUT/state
while [ ! -e $OUT/STOP_POST ]; do
  [ -s $OUT/NPAR.$H ] && NP=$(cat $OUT/NPAR.$H)
  L=$OUT/lists/todo3c.$H.$(date +%H%M%S).txt
  TSV=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/full/physai_b2ll_v42/to_r3.tsv
  bash $FD/roll_list.sh $H | while read k R; do if [ "$(cat $OUT/state/$k 2>&-)" != post_done ]; then echo "$k $R"; elif grep -sq "^$k	" $TSV && ! grep -sq '"added"' $OUT/P0_ll/$k/log.json; then echo "$k $R"; fi; done > $L
  n=$(wc -l < $L); echo "$(date "+%m-%d %H:%M") todo=$n npar=$NP" >> $OUT/roll3c.$H.log
  [ "$n" -gt 0 ] && bash $FD/run_r3m.sh $L $OUT $NP >> $OUT/roll3c.$H.log 2>&1 0<&-
  echo "$(date "+%m-%d %H:%M") round end skip_lines=$(wc -l < $OUT/skip.tsv 2>&-)" >> $OUT/roll3c.$H.log
  sleep $SL
done
