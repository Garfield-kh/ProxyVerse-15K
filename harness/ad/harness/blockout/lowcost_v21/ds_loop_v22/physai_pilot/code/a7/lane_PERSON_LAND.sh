#!/bin/bash
K=$1; IN=$2; O=$3; mkdir -p $O; G=${PV_PY_GEOMCHK:-python}; PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot
OMP_NUM_THREADS=2 $G $PP/code/a7/m_person_land.py --in $IN --out $O/pl --pack $PP/_staging/$K > $O/pl.log 2>&1 0<&- || exit 1
grep -q "fixed 0 " $O/pl.log || cp $O/pl/scene.json $O/scene.json
exit 0
