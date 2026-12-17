#!/bin/bash
# [v169b: + phase A8 (code/a8: SHRUB_FILL, GROUND_INTERIOR), start = ${D77_RN:-PHYSAI_D77}_A7 final]
# V169 stage runner = code/a7/run_stage_a7.sh (same as a5/a6 runners) with the phase as an argument and V169 run names.
# usage: run_stage_v169.sh PHASE(A5|A6|A7|A8) STAGE KEY   (env GPU = errc card)
# phase start: A5 <- ${D77_RN:-PHYSAI_D77}_A4 final, A6 <- ${D77_RN:-PHYSAI_D77}_A5 final, A7 <- ${D77_RN:-PHYSAI_D77}_A6 final.  lane/env from code/a5|a6|a7 (RECLASS6 -> code/v169 copy).
PP=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; H=$PP/../harness_gold_v3
PH=$1; ST=$2; K=$3; GPY=${PV_PY_GEOMCHK:-python}; R=$H/ds/runs/${D77_RN:-PHYSAI_D77}_$PH
case $PH in A5) PREV=A4; LD=a5;; A6) PREV=A5; LD=a6;; A7) PREV=A6; LD=a7;; A8) PREV=A7; LD=a8;; *) echo "bad phase $PH"; exit 2;; esac
LANE=$PP/code/$LD/lane_$ST.sh; [ $ST = RECLASS6 ] && LANE=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/lane_RECLASS6_v169.sh
export PHYSAI_ERRC_GPU=${GPU:-3} OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
source $PP/code/$LD/stage_$ST.env || { echo "unknown stage $ST"; exit 2; }
O=$R/$K; mkdir -p $O
[ -s $O/cur.txt ] || { readlink -f $H/ds/runs/${D77_RN:-PHYSAI_D77}_$PREV/$K/final/scene.json > $O/cur.txt; echo $PP/qa_preshow/${D77_RN:-PHYSAI_D77}_$PREV/_raw/$K > $O/cur_raw.txt; }
IN=$(cat $O/cur.txt); BR=$(cat $O/cur_raw.txt); L=$O/$ST; t1=$(date +%s)
[ -d $L ] && mv $L $PP/_trash/v169_${PH}_${K}_${ST}_$(date +%H%M%S)
mkdir -p $L; bash $LANE $K $IN $L/lane > $L/lane.log 2>&1 0<&-
if [ -s $L/lane/scene.json ]; then
  $GPY $PP/code/r_v37/scr13/d77c/gate_a5_77.py $K $L/lane/scene.json $IN $L/gate --only $ONLY --owned $OWN --guard "$GUARD" --base_raw $BR $GATE_X > $L/gate.log 2>&1 0<&-
  v=$(python3 -c "import json;print('PASS' if json.load(open('$L/gate/verdict.json'))['passed'] else 'FAIL')" 2>&1 | tail -1)
else v=NOCAND; fi
if [ "$v" = PASS ]; then echo $L/lane/scene.json > $O/cur.txt; [ -d $L/gate/raw_cand ] && echo $L/gate/raw_cand > $O/cur_raw.txt; fi
echo -e "$K\t$ST\t$v\t$(($(date +%s)-t1))s\t$(date +%m-%d_%H:%M)\t$(cat $O/cur.txt)" >> $O/chain.tsv
echo -e "$K\t$PH\t$ST\t$v\t$(($(date +%s)-t1))s\t$(date +%m-%d_%H:%M)" >> ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/logs/v169/stages.tsv
