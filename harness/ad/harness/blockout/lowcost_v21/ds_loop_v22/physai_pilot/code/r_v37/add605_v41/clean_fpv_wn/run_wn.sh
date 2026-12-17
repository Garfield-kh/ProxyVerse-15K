#!/bin/bash
# run_wn.sh TAG "card:n [card:n ...]" [JOBS] (fix #2): start clean_wn.py workers on this host (setsid, nice 10, 2 BLAS threads, x264 3 threads).
# Stop this host: touch $E/STOP_<TAG> (workers exit after the current segment); all hosts: touch $E/STOP. PIDs in $E/pids.<TAG>.
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; C=$D/physai_pilot/code/r_v37/add605_v41/clean_fpv_wn; E=$D/physai_pilot/r_v37/add605_v41/export/clean_fpv_wn
T=$1; J=${3:-$E/jobs_all.tsv}; mkdir -p $E/log; cd $C
for gn in $2; do g=${gn%%:*}; n=${gn#*:}
  for j in $(seq $n); do
    NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=${NT:-2} MKL_NUM_THREADS=${NT:-2} OPENBLAS_NUM_THREADS=${NT:-2} setsid nohup nice -n 10 ${PV_PY_MAIN:-python} $C/${PYF:-clean_wn.py} --gpu $g --jobs $J --out $E --tag $T >> $E/log/$T.nohup 2>&1 0<&- &
    echo "$! g$g $T $(date +%m-%d_%H:%M)" >> $E/pids.$T; sleep 3
  done; done
