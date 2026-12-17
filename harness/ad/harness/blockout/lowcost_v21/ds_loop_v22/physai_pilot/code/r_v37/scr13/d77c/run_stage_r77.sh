#!/bin/bash
# [r_v34: run_stage_a9b with gate_r; chain.tsv verdict = decision PASS/REVIEW/VETO/FAIL, only PASS advances cur; lanes r_v34 first then a9]
# [A9B: copy of run_stage_a9n.sh; run $RUNB (default ${D77_RN:-PHYSAI_D77}_A9B), cur.txt must be seeded by seed_a9b.py; gate_a9b]
# [A9N copy: new-gold n-keys, start = ${D77_RN:-PHYSAI_D77}_A8 SHRUB_FILL, run ${D77_RN:-PHYSAI_D77}_A9]
# [A9 copy: start = A8 SHRUB_FILL result (before GROUND_INTERIOR), run PHYSAI_A9, gate_a9 with NOINC from the env; lanes/envs code/a9]
# [A8 copy: start = PHYSAI_A7 final, run PHYSAI_A8, lanes/envs code/a8]
# A7 chain stage runner (copy of code/a6/run_stage_a6.sh; start = A6 final, detector base = qa_preshow/PHYSAI_A7/_raw).
# state per key: $R/<K>/cur.txt (current scene; starts at PHYSAI_A4 final), cur_raw.txt (detector raw dir of the current scene)
# stage = lane script code/a5/lane_<STAGE>.sh KEY IN OUT + gate_a5 (owned/guard from code/a5/stage_<STAGE>.env); PASS -> cur = cand, else keep.
PP=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; H=$PP/../harness_gold_v3
R=$H/ds/runs/${RUNB:-${D77_RN:-PHYSAI_D77}_A9B}; GPY=${PV_PY_GEOMCHK:-python}; ST=$1; shift
export PHYSAI_ERRC_GPU=${GPU:-3} OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
source $PP/code/r_v34/stage_$ST.env 2>/dev/null || source $PP/code/a9/stage_$ST.env || { echo "unknown stage $ST"; exit 2; }
for K in "$@"; do
  [ -e $PP/STOP_R_v34 ] && exit 0
  O=$R/$K; mkdir -p $O
  [ -s $O/cur.txt ] || { echo no_seed $K; exit 3; }
  IN=$(cat $O/cur.txt); BR=$(cat $O/cur_raw.txt); L=$O/$ST; t1=$(date +%s)
  case "$IN" in $L/*) mkdir -p $O/_in; cp $IN $O/_in/${ST}_in.json; IN=$O/_in/${ST}_in.json; [ -d $BR ] && case "$BR" in $L/*) cp -a $BR $O/_in/${ST}_raw; BR=$O/_in/${ST}_raw;; esac;; esac  # input inside the stage dir being rerun (cur = this stage) -> keep a copy
  [ -d $L ] && mv $L $PP/_trash/a9_${K}_${ST}_$(date +%H%M%S)
  mkdir -p $L; LN=$PP/code/r_v34/lane_$ST.sh; [ -e $LN ] || LN=$PP/code/a9/lane_$ST.sh; bash $LN $K $IN $L/lane > $L/lane.log 2>&1
  if [ -s $L/lane/scene.json ]; then
    $GPY $PP/code/r_v37/scr13/d77c/gate_r77.py $K $L/lane/scene.json $IN $L/gate --stage $ST --chain $O/chain.tsv --only $ONLY --owned $OWN --guard "$GUARD" --base_raw $BR --noinc "$NOINC" $GATE_X > $L/gate.log 2>&1
    v=$(python3 -c "import json;print(json.load(open('$L/gate/verdict.json')).get('decision','FAIL'))" 2>&1 | tail -1)
  else v=NOCAND; fi
  if [ "$v" = PASS ] && { [ "$ST" = BLD_ENT ] || [ "$ST" = ROAD_CARR7 ]; }; then ad=$(python3 $PP/code/r_v34/adopt_r.py $ST $K $IN $L/lane/scene.json $L/adopt $BR $L/gate/raw_cand 2>$L/adopt.log | tail -n1); case "$ad" in ADOPT*) ;; *) v=REJECT;; esac; fi
  if [ "$v" = PASS ]; then echo $L/lane/scene.json > $O/cur.txt; [ -d $L/gate/raw_cand ] && echo $L/gate/raw_cand > $O/cur_raw.txt; fi
  echo -e "$K\t$ST\t$v\t$(($(date +%s)-t1))s\t$(date +%m-%d_%H:%M)\t$(cat $O/cur.txt)" >> $O/chain.tsv
  echo -e "$K\t$ST\t$v\t$(($(date +%s)-t1))s\t$(date +%m-%d_%H:%M)" >> ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/scr13/d77c/run/logs/times_A9B.tsv
done
