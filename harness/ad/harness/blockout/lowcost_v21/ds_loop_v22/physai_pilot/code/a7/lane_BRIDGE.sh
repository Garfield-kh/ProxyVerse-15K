#!/bin/bash
K=$1; IN=$2; O=$3; mkdir -p $O; G=${PV_PY_GEOMCHK:-python}
OMP_NUM_THREADS=2 $G $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/a7/m_bridge_deck.py --in $IN --out $O/br --key $K > $O/br.log 2>&1 0<&- || exit 1
grep -q bridge_deck_a7 $O/br/scene.json && cp $O/br/scene.json $O/scene.json
exit 0
