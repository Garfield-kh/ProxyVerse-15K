#!/bin/bash
# roll_loop3.sh (roll_loop2.sh replaced by run_post4.sh (vb_fix_v2); stop file changed to STOP_POST4; todo = segments without post_done + segments where P3 is still v1 and v1 deleted vehicles; log roll_loop3.<HALF>.log)
# roll_loop2.sh (roll_loop.sh replaced by run_post4.sh with load gate; LIM env var = local load1 upper limit, default 88) HALF NPAR [SLEEP=600]: continuous post-processing. Each round re-list segments with nine steps done (this host's half), pass those without post_done to run_post2.sh.
#  output $FD/full/out. Stop: touch $FD/full/out/STOP_POST (exit after current round). NPAR can be changed anytime: echo N > $FD/full/out/NPAR.<HALF> (takes effect next round).
FD=$(cd "$(dirname "$0")" && pwd); OUT=$FD/full/out; H=$1; NP=$2; SL=${3:-600}; mkdir -p $OUT/lists $OUT/state
while [ ! -e $OUT/STOP_POST4 ]; do
  [ -s $OUT/NPAR.$H ] && NP=$(cat $OUT/NPAR.$H)
  L=$OUT/lists/todo3.$H.$(date +%H%M%S).txt
  bash $FD/roll_list.sh $H | while read k R; do if [ "$(cat $OUT/state/$k 2>&-)" != post_done ]; then echo "$k $R"; elif [ "$(cat $OUT/P3_vb/$k/ver 2>&-)" != v2 ] && grep -sq '"act": "delete"' $OUT/P3_vb/$k/log.json; then echo "$k $R"; fi; done > $L
  n=$(wc -l < $L); echo "$(date "+%m-%d %H:%M") half=$H todo=$n npar=$NP" >> $OUT/roll_loop3.$H.log
  [ "$n" -gt 0 ] && bash $FD/run_post4.sh $L $OUT $NP >> $OUT/roll_loop3.$H.log 2>&1 0<&-
  sleep $SL
done
