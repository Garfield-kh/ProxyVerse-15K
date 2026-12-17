#!/bin/bash
K=$1; IN=$2; O=$3; mkdir -p $O; G=${PV_PY_GEOMCHK:-python}
$G $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/a7/m_tilt_vertical.py --in $IN --out $O/tv > $O/tv.log 2>&1 0<&- || exit 1
grep -q "parts 0 " $O/tv.log || cp $O/tv/scene.json $O/scene.json
exit 0
