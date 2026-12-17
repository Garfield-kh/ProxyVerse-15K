#!/bin/bash
# roll_fix6b.sh (= roll_fix6.sh calling run_fix6b.sh / fix6b.py: CONIFER_REV, TREE_A crown-shape gate, guardrail distance-from-trajectory gate; STEPS defaults to CONIFER_REV,POLE_A,SIGN_A)
# roll_fix6.sh [NPAR=4] [SLEEP=600]: rolling post-processing. Each round: read OUT/STEPS (one line, comma-separated, default POLE_A,SIGN_A,FENCE_A),
#  From the Q&A log ASK/log/run.tsv select segments where at least one of these questions has rc=0, then run run_fix6b.sh (fix6 only accepts answers with rc=0 in the log; steps already done with unchanged inputs/answers are reused directly, so rerunning is cheap).
#  Sleep between rounds. Stop: touch OUT/STOP_ROLL (exit after the current round finishes). Change steps: echo BARE_A,POLE_A,SIGN_A,FENCE_A,TREE_A > OUT/STEPS (takes effect next round).
D=$(cd "$(dirname "$0")" && pwd); NPAR=${1:-4}; SL=${2:-600}
A=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/r_v37/add605_v41
ASK=${ASK:-$A/p16_byp/ask_all}; OUT=${OUT:-$A/ask6fix/out}; export ASK6_READYLOG=$ASK/log/run.tsv
mkdir -p $OUT/lists
while [ ! -e $OUT/STOP_ROLL ]; do
  ST=$(cat $OUT/STEPS 2>&- || echo CONIFER_REV,POLE_A,SIGN_A); ST=${ST%%[[:space:]]*}
  re=$(echo $ST | sed 's/,/|/g')
  L=$OUT/lists/roll.$(date +%H%M).txt
  awk -F'\t' -v re="^($re)\$" '$2 ~ re && $3=="rc=0" {print $1}' $ASK6_READYLOG | sort -u > $L
  # CONIFER_REV does not rely on answers: every segment that has completed the chain must pass it (full list from mk_list6)
  case ",$ST," in *,CONIFER_REV,*) [ -s $OUT/all.tsv ] && cut -f1 $OUT/all.tsv >> $L; sort -u -o $L $L;; esac
  echo "$(date '+%m-%d %H:%M') round steps=$ST n=$(wc -l < $L)" >> $OUT/roll.log
  LIM=${LIM:-95} bash $D/run_fix6b.sh $L $ST $NPAR $ASK $OUT >> $OUT/roll.log 2>&1 0<&-
  [ -e $OUT/STOP_ROLL ] && break
  sleep $SL
done
echo "$(date '+%m-%d %H:%M') stop" >> $OUT/roll.log
