#!/bin/bash
K=$1; IN=$2; O=$3; mkdir -p $O
GPY=${PV_PY_GEOMCHK:-python}
bash $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/a5/veh/m_veh_tmpl_physai_v2.sh $K $IN $O/veh > $O/veh.log 2>&1
cur=$IN; [ -s $O/veh/scene.json ] && cur=$O/veh/scene.json
CUDA_VISIBLE_DEVICES= $GPY $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/a5/veh/m_rider_physai.py --in $cur --out $O/rider --key $K > $O/rider.log 2>&1 && [ -s $O/rider/scene.json ] && cur=$O/rider/scene.json
cp $cur $O/scene.json
