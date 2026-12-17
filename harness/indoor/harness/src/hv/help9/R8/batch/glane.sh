#!/bin/bash
# glane.sh GPU : R8 batch GPU lane. People windows first (batch/pq.txt "KEY T0 T1" -> d22/ppw.sh), else render windows (batch/rq.txt "WIN MODE" -> rwin.sh).
#  A failed job is re-queued once; second failure -> batch/pfail/WIN or batch/rfail/WIN (kdrv.sh gives up on that key). Load >= 95: wait. Stop: batch/GSTOP.
. ${V2B_PROJ}/code/blockout_gold/indoor_v30/dsh_in/ds3/v13/env13.sh
export PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
g=$1; N=$H/R8/batch; hn=$(hostname | tail -c 6); mkdir -p $N/pfail $N/rfail $N/glog; echo "$(ts) GLANE_START g$g $hn" >> $N/lanes.log
while [ ! -e $N/GSTOP ]; do la=$(cut -d" " -f1 /proc/loadavg); [ ${la%.*} -ge 95 ] && { sleep 60; continue; }; did=0
  l=$(qpop $N/pq.txt); if [ -n "$l" ]; then set -- $l; w=${1}_${2}_${3}; did=1; cd $H
    [ -s pp10/$w/scene_r.json ] || timeout 1500 bash d22/ppw.sh $1 $2 $3 $g > $N/glog/p_$w.log 2>&1
    if [ ! -s pp10/$w/scene_r.json ]; then if grep -qx "$l" $N/pq_retry.txt 2>>$N/err.log; then echo "$(ts) $w" > $N/pfail/$w; else echo "$l" >> $N/pq_retry.txt; qadd $N/pq.txt "$l"; fi; fi; fi
  if [ $did = 0 ]; then l=$(qpop $N/rq.txt); if [ -n "$l" ]; then set -- $l; did=1
    bash $N/rwin.sh $1 $2 $g > $N/glog/r_$1.log 2>&1 || { if grep -qx "$l" $N/rq_retry.txt 2>>$N/err.log; then echo "$(ts) $1" > $N/rfail/$1; else echo "$l" >> $N/rq_retry.txt; qadd $N/rq.txt "$l"; fi; }; fi; fi
  [ $did = 0 ] && sleep 20
done; echo "$(ts) GLANE_END g$g $hn" >> $N/lanes.log
