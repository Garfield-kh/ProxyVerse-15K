#!/bin/bash
# run_fix6b.sh (= run_fix6.sh + LIST second column may give input scene, calling fix6b.py --src) LIST STEPS [NPAR=4] [ASK] [OUT] (p19 ask6): run fix6.py on LIST (one segment name per line, first column), nice 19; do not start new segment when load1 >= LIM(95).
#  STEPS example: BARE_A or BARE_A,POLE_A,SIGN_A,FENCE_A,TREE_A (later steps run after completed steps; completed steps with unchanged input are reused directly).
#  Stop: touch OUT/STOP (do not start new segment). Automatically writes OUT/affected.tsv when done.
D=$(cd "$(dirname "$0")" && pwd); LIST=$1; STEPS=$2; NPAR=${3:-4}
A=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/r_v37/add605_v41
ASK=${4:-$A/p16_byp/ask_all}; OUT=${5:-$A/ask6fix/out}
export ASK6_N_MINASPECT=${ASK6_N_MINASPECT:-1.0} ASK6_REV_MAXASPECT=${ASK6_REV_MAXASPECT:-1.0} ASK6_FENCE_MINTRAJ=${ASK6_FENCE_MINTRAJ:-3.0}
export D STEPS ASK OUT LIM=${LIM:-95} NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=''
mkdir -p $OUT/log
one() { k=$1; s=$2; [ "$s" = "-" ] && s=""; [ -e $OUT/STOP ] && return; while [ $(cut -d. -f1 /proc/loadavg) -ge $LIM ]; do sleep 20; done
  nice -n 19 python3 $D/fix6b.py $k --steps $STEPS --ask $ASK --out $OUT ${s:+--src $s} >> $OUT/log/$k.log 2>&1 0<&- || echo -e "$k\trc=$?\t$(date +%H:%M)" >> $OUT/log/fail.tsv; }
export -f one
echo "start $(hostname | tail -c 8) $(date '+%m-%d %H:%M') steps=$STEPS n=$(awk 'NF' $LIST | wc -l) ask=$ASK" >> $OUT/runs.log
# LIST per line: segment name [input scene.json] (second column optional = take latest). If the second column is empty, fill "-"; otherwise xargs -L with trailing whitespace merges two lines into one.
awk 'NF{print $1, ($2 ~ /\.json$/ ? $2 : "-")}' $LIST | xargs -P $NPAR -L 1 bash -c 'one "$0" "$1"'
nice -n 19 python3 $D/mk_affected_b.py $OUT | tee -a $OUT/runs.log
echo "end $(date '+%m-%d %H:%M')" >> $OUT/runs.log
