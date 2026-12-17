#!/bin/bash
# [scr13 copy of code/r_v34/sb_v36/d77c/ask_hook77.sh] ask_hook77.sh STAGE K D (D77 copy, switchable): before a layer, ask flash using the current scene. Answers are in ASKROOT and reused if present (same as original).
#  D77_ASKPAR=0 (default): same as original; global lock D77_ASKLOCK (default r_v37/scr13/d77c/ask_serial.lock, not shared with the exam chain) allows only one ask process at a time.
#  D77_ASKPAR=1: no global lock; each segment asks independently; total in-flight requests limited by _d77ask slots (D77_ASK_SLOTS, default 6, shared by all processes using the slot dir); failed requests retried with backoff.
#  the ask script is a copy of the original r26m script; only urlopen is replaced by _d77ask.urlopen (with D77_ASKPAR=0 it is the original urlopen); question, image, temperature 0, and endpoint are unchanged.
PP=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; cd $PP; ST=$1; K=$2; D=$3; R=$(basename $(dirname $D)); M=code/r_v37/scr13/d77c/r26m; OPY=${PV_PY_MAIN:-python}
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2 ASKROOT=${ASKROOT:-$PP/r_v34/r26/ask} D77_ASK_LOCKDIR=${D77_ASK_LOCKDIR:-$PP/r_v37/scr13/d77c/askslots}; L=${D77_ASKLOG:-$PP/r_v37/scr13/d77c/ask_log}; mkdir -p $L $D/final; ln -sfn $(cat $D/cur.txt) $D/final/scene.json
WET=${D77_WETDIR:-$PP/r_v34/r22/wet}
# [scr13] image questions go through the scr13 gateway vg13: SIGN_VER (is it a sign) and LANE_LINE (road wet/dry) are simple -> y class (use 30B only if two runs agree, otherwise 180B); other scene-changing questions -> c class (180B qwen3.8)
case $ST in SIGN_VER|LANE_LINE) VC=y_$ST;; *) VC=c_$ST;; esac; export SB_ASK_EP=${S13_GW:?}/$K/$VC/v1/chat/completions
run() {
 case $ST in
  BARE_A) $OPY -W ignore $M/bare_ask_a.py $R $K; $OPY -W ignore $M/bare_vote.py $R $K;;
  POLE_A) [ -s $ASKROOT/pole/$K.json ] || $OPY -W ignore $M/pole_ask_a.py run $R $K;;
  SIGN_A) [ -e $ASKROOT/sign/$K.json ] || $OPY -W ignore $M/sign_ask_a.py run $R $K;;
  FENCE_A) $OPY -W ignore $M/fence_ask_a.py run $R $K;;
  SIGN_VER) $OPY -W ignore $M/sign_ver_ask.py $R $K;;
  TREE_A) $OPY -W ignore $M/tree_ask_a.py $R $K;;
  LANE_LINE) [ -s $WET/$K.txt ] || $OPY -W ignore $M/wet_ask.py $K;;
 esac; }
t0=$(date +%s)
if [ "${D77_ASKPAR:-0}" = 1 ]; then run >> $L/$K.log 2>&1 0<&-
else ( flock 9; run ) 9>${D77_ASKLOCK:-$PP/r_v37/scr13/d77c/ask_serial.lock} >> $L/$K.log 2>&1 0<&-; fi
echo -e "$K\t$ST\t$(( $(date +%s)-t0 ))s\t${D77_ASKPAR:-0}\t$(hostname | cut -c1-20)" >> $L/ask_times.tsv
