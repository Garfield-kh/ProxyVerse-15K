#!/bin/bash
# [rf50 copy; the load1 gate is the cgroup gate cg_wait 98 of fix_day_v42/run_post4.sh, unchanged; fixlib in the same directory is a copy with gold blanked out]
# run_post4.sh: run_post3.sh with P3 replaced by vb_fix_v2.py (per-frame photo car protection, no longer wrongly deletes nearby large white vehicles); the P3 directory records ver=v2, P3 whose ver is not v2 is rerun, and before rerunning the old P3 directory is cp'd to $FD/_trash/P3_vb_v1/<seg>/ as a backup
# run_post3.sh: run_post2.sh plus a load gate: wait for local load1 < LIM before each segment starts, default 88
# run_post2.sh LIST OUT [NPAR=3] (driving fix): post-processing chain after the fixed chain, P2 uses cr_fix_v3.py, tree list tsr_keys_roll.txt. Does not rerun the nine steps, does not query any model.
#  LIST per line: segment name, chain output root (e.g. .../physai_fix555_v41/out288). Input = the scene.json that chain root/final/<seg> points to (read-only).
#  Steps: P1_tsr (wrong tree species -> revert each tree to the control version) -> P2_cr (nearby oversized tree crowns shrunk per the photo) -> P3_vb (cars intersecting buildings / cars behind walls). STEPS="P1_tsr P3_vb" runs only a subset.
#  Output OUT/<step>/<seg>/{scene.json,log.json,run.log,input.txt,.done}; only when all steps succeed write OUT/final/<seg> (pointing to the last step output) and OUT/state/<seg>=post_done; failures go to OUT/fail.tsv, final is not written.
#  OUT/changed/<seg> = names of steps that changed vs the chain final (empty file = this segment unchanged, no re-render needed). Skipped if .done exists and input matches. CPU: nice 19.
set -u
LIST=$1; export OUT=$2; NPAR=${3:-3}
case "$OUT" in /*) ;; *) echo "OUT must be absolute"; exit 2;; esac
export FD=$(cd "$(dirname "$0")" && pwd)
export PY=${PV_PY_GEOMCHK:-python} NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LIM=${LIM:-88}
export STEPS=${STEPS:-"P1_tsr P2_cr P3_vb"}
export TSR_MODE=list TSR_LIST=${TSR_LIST:-$FD/tsr_keys_roll.txt}
mkdir -p $OUT/final $OUT/state $OUT/changed
dup=$(awk 'NF{print $1}' $LIST | sort | uniq -d | head -3); [ -z "$dup" ] || { echo "duplicate keys: $dup"; exit 2; }
seg() { k=$1; root=$2; sleep $((RANDOM%15)); source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/add605_v41/common/cg_ok.sh; cg_wait 98 rf50_fd; src=$(cat $root/final/$k 2>&-); cur=$src; ok=1; ch=""
  [ -s "$cur" ] || { echo -e "$k\tinput\tmissing" >> $OUT/fail.tsv; return; }
  for name in $STEPS; do
    case $name in P1_tsr) scr="$FD/tsr_fix.py"; ex="--chain $root";; P2_cr) scr="$FD/cr_fix_v3.py"; ex="";; P3_vb) scr="$FD/vb_fix_v2.py"; ex="";; *) echo "bad step $name"; return;; esac
    d=$OUT/$name/$k; mkdir -p $d
    vbad=0; [ $name = P3_vb ] && [ "$(cat $d/ver 2>&-)" != v2 ] && vbad=1
    if [ $vbad = 1 ] && [ -f $d/.done ] && [ ! -e $FD/_trash/P3_vb_v1/$k/.done ]; then mkdir -p $FD/_trash/P3_vb_v1 && cp -a $d $FD/_trash/P3_vb_v1/$k; fi
    if [ $vbad = 1 ] || [ ! -f $d/.done ] || [ ! -s $d/scene.json ] || [ "$(cat $d/input.txt 2>&-)" != "$cur" ]; then rm -f "$d"/.done
      t0=$(date +%s); nice -n 19 $PY $scr $cur $d/scene.json $k --log $d/log.json $ex > $d/run.log 2>&1 0<&- && [ -s $d/scene.json ] && echo $(($(date +%s)-t0)) > $d/secs && touch $d/.done && { [ $name = P3_vb ] && echo v2 > $d/ver || true; } || { echo -e "$k\t$name\t$(tail -c 200 $d/run.log | tr '\n\t' '  ')" >> $OUT/fail.tsv; ok=0; break; }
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
