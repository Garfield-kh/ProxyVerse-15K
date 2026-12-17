#!/bin/bash
# roll_list.sh [HALF 0|1|all]: list all segments with all nine steps done: each line = segment name, chain output root. Read-only.
#  roots with state/ require state=chain_done, others count if final/ has files. HALF=0/1 splits into two halves by segment-name cksum parity (first host takes 0, second host takes 1). Same-name segment: keep first root seen.
G4=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/full; H=${1:-all}
for r in physai_p100_v41/out physai_p100_v41/out167 physai_fix555_v41/out288 physai_new20_v41/out physai_add605_v41/out; do R=$G4/$r
  for f in $R/final/physai_*; do k=${f##*/}; case $k in *.new) continue;; esac
    [ -d $R/state ] && [ -e $R/state/$k ] && [ "$(cat $R/state/$k)" != chain_done ] && continue
    echo "$k $R"; done; done | awk -v h=$H "!s[\$1]++" | while read k R; do
  if [ $H = all ]; then echo "$k $R"; else c=$(echo -n $k | cksum | cut -d" " -f1); [ $((c%2)) = $H ] && echo "$k $R"; fi; done
