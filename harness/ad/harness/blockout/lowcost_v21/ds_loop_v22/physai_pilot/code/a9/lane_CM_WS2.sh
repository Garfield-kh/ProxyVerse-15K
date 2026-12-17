#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot
K=$1; IN=$2; O=$3; mkdir -p $O; GPY=${PV_PY_GEOMCHK:-python}
bash $PP/code/a7/lane_CM_WS.sh $K $IN $O/ws > $O/ws.log 2>&1 || exit 1
[ -s $O/ws/scene.json ] || exit 1
PQ_ONLY=reg bash $PP/code/preshow/one_key.sh A9R $K $IN $O/reg_in > $O/reg_in.log 2>&1 0<&-
PQ_ONLY=reg bash $PP/code/preshow/one_key.sh A9R $K $O/ws/scene.json $O/reg_ws > $O/reg_ws.log 2>&1 0<&-
$GPY $PP/code/a9/m_cm_revert.py --base $IN --cand $O/ws/scene.json --base_reg $O/reg_in/reg.json --cand_reg $O/reg_ws/reg.json --out $O/rv > $O/rv.log 2>&1 || exit 1
cp $O/rv/scene.json $O/scene.json
