#!/bin/bash
PP=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot; K=$1; IN=$2; O=$3; mkdir -p $O; export OMP_NUM_THREADS=2; C=$PP/code/a10b; OPY=${PV_PY_MAIN:-python}
export CUDA_VISIBLE_DEVICES=$(python3 $PP/code/r_v34/gpu_pick.py 0 8000)
$OPY $C/m_lidar_carve.py $K $IN $O/s.json $O/carve.json > /dev/null 2> $O/carve.log 0<&- || exit 1
$OPY $C/m_tunnel.py fix $K $O/s.json $O/s.t.json $O/tunnel.json > $O/tunnel.log 2>&1 0<&- || exit 1
python3 - $O <<'PY'
import json,os,sys
O=sys.argv[1]; c=json.load(open(O+'/carve.json')); t=json.load(open(O+'/tunnel.json')); print(c.get('n',0),t.get('runs_m'))
if t.get("runs_m"): os.replace(O+'/s.t.json' if os.path.exists(O+'/s.t.json') else O+'/s.json',O+'/scene.json')
PY
