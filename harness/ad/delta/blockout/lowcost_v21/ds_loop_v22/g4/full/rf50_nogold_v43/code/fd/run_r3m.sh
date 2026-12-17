#!/bin/bash
# [copy of run_r3m.sh; load1 gate -> cgroup gate cg_wait 98] only change: R2 (second-round output root) comes from an env var; fixlib in the same directory is a copy with gold emptied.
# run_r3m.sh: run_r3.sh plus P0_ll = ll_merge.py in front, merging the b2 lane-line infill lladd* (only segments in physai_b2ll_v42/to_r3.tsv are touched, otherwise unchanged); the rest is the same as run_r3.sh
# run_r3.sh LIST OUT [NPAR=3] (third round r3): on top of the second-round product (full/out/final/<seg>, P3=vb_fix_v2) run three more steps:
#  P4_zf (zf_fix.py roof skirt x building wall coplanar -> inset 5 cm) -> P5_bare (bare_fix.py when the whole segment is bare, remaining broadleaf trees become bare branches) -> P6_fl (fl_fix.py delete fully floating trees / move the trunk when crown and trunk are offset).
#  LIST per line: segment name, chain output root. Only segments with full/out/state=post_done and P3 already v2 (ver=v2, or v1 deleted no car = same result as v2) are processed (otherwise logged as not_ready and skipped, retried next round).
#  Output OUT/<step>/<seg>/{scene.json,log.json,run.log,input.txt,.done}; OUT/final/<seg>, OUT/state/<seg>=post_done, OUT/state/<seg>.src (= second-round product path),
#  OUT/changed/<seg> = which steps changed vs the second-round product (empty = no re-render needed). Skipped if .done exists and input matches. CPU nice 19; wait for load1 < LIM before each segment starts.
set -u
LIST=$1; export OUT=$2; NPAR=${3:-3}
case "$OUT" in /*) ;; *) echo "OUT must be absolute"; exit 2;; esac
export FD=$(cd "$(dirname "$0")" && pwd) R2=${R2:?rf50: set the second-round output root R2}
export PY=${PV_PY_GEOMCHK:-python} NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LIM=${LIM:-88} STEPS=${STEPS:-"P0_ll P4_zf P5_bare P6_fl"}
mkdir -p $OUT/final $OUT/state $OUT/changed
seg() { k=$1; root=$2; sleep $((RANDOM%10)); source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/add605_v41/common/cg_ok.sh; cg_wait 98 rf50_fd
  v2ok=0; [ "$(cat $R2/P3_vb/$k/ver 2>&-)" = v2 ] && v2ok=1; [ -s $R2/P3_vb/$k/log.json ] && ! grep -q '"act": "delete"' $R2/P3_vb/$k/log.json && v2ok=1
  if [ "$(cat $R2/state/$k 2>&-)" != post_done ] || [ $v2ok = 0 ]; then echo -e "$k\tnot_ready" >> $OUT/skip.tsv; return; fi
  src=$(cat $R2/final/$k 2>&-); cur=$src; ok=1; ch=""
  [ -s "$cur" ] || { echo -e "$k\tinput\tmissing" >> $OUT/fail.tsv; return; }
  for name in $STEPS; do
    case $name in P0_ll) scr="$FD/ll_merge.py"; ex="";; P4_zf) scr="$FD/zf_fix.py"; ex="";; P5_bare) scr="$FD/bare_fix.py"; ex="--chain $root";; P6_fl) scr="$FD/fl_fix.py"; ex="";; *) echo "bad step $name"; return;; esac
    d=$OUT/$name/$k; mkdir -p $d
    if [ ! -f $d/.done ] || [ ! -s $d/scene.json ] || [ "$(cat $d/input.txt 2>&-)" != "$cur" ]; then rm -f "$d"/.done
      t0=$(date +%s); nice -n 19 $PY $scr $cur $d/scene.json $k --log $d/log.json $ex > $d/run.log 2>&1 0<&- && [ -s $d/scene.json ] && echo $(($(date +%s)-t0)) > $d/secs && touch $d/.done || { echo -e "$k\t$name\t$(tail -c 200 $d/run.log | tr '\n\t' '  ')" >> $OUT/fail.tsv; ok=0; break; }
    fi
    echo $cur > $d/input.txt
    cmp -s $cur $d/scene.json || ch="$ch $name"
    cur=$d/scene.json
  done
  if [ $ok = 1 ]; then echo $cur > $OUT/final/$k.new && mv $OUT/final/$k.new $OUT/final/$k; echo "$ch" > $OUT/changed/$k.new && mv $OUT/changed/$k.new $OUT/changed/$k; echo "$src" > $OUT/state/$k.src; echo post_done > $OUT/state/$k.new && mv $OUT/state/$k.new $OUT/state/$k
  else echo post_fail > $OUT/state/$k.new && mv $OUT/state/$k.new $OUT/state/$k; fi
}
export -f seg
echo "start $(hostname) $(date '+%m-%d %H:%M') NPAR=$NPAR STEPS=$STEPS list=$LIST" >> $OUT/runs.log
xargs -P $NPAR -L 1 bash -c 'seg "$0" "$1"' < $LIST
echo "end $(hostname) $(date '+%m-%d %H:%M') done=$(grep -l post_done $OUT/state/* 2>&- | grep -v '\.src$' | wc -l) fail=$(cat $OUT/fail.tsv 2>&- | wc -l)" >> $OUT/runs.log
