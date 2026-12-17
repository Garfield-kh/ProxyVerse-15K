#!/bin/bash
# render_loop.sh LIST GPUS GPU_JOBS NPAR -- render-only loop (chain_v40): repeatedly scans LIST with run_chain.sh STEPS=none RENDER=1,
#  renders segments whose chain finished, final != input and not yet rendered; stops when every segment in LIST "has a final and (rendered, unchanged or failed)".
#  LISTs on different hosts must be disjoint (run_chain render locks are per host, not cross-host).
set -u
G4=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/full; CH=$G4/chain_v40
L=$1; G=$2; GJ=$3; NP=$4; OUT=${OUT:-$CH/out_full}
while :; do
  ( cd $CH && OUT=$OUT NPAR=$NP STEPS=none RENDER=1 RENDER_GPUS="$G" GPU_JOBS=$GJ ./run_chain.sh $L ) >> $OUT/render_loop_$(basename $L .txt).log 2>&1 0<&-
  left=0
  for k in $(cut -d' ' -f1 $L); do
    [ -f $OUT/final/$k ] || { left=$((left+1)); continue; }
    grep -sq "^$k	" $OUT/fail.tsv && continue
    f=$(cat $OUT/final/$k); o=$(readlink -f $(grep -m1 "^$k " $G4/final_map_full_v6.txt | cut -d' ' -f2))
    [ "$f" = "$o" ] && continue
    [ -s $OUT/render/$k.cmp.mp4 ] || left=$((left+1))
  done
  echo "$(date +%H:%M) left=$left" >> $OUT/render_loop_$(basename $L .txt).log
  [ $left = 0 ] && break
  sleep 60
done
echo "RENDER_LOOP_DONE $(date +%H:%M)" >> $OUT/render_loop_$(basename $L .txt).log
