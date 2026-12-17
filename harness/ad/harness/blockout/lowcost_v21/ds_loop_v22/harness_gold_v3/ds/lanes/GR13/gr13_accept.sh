#!/bin/bash
H=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3; K=$1; O=$H/ds/runs/GR13_dev/$K
GPY=${PV_PY_GEOMCHK:-python}; export CUDA_VISIBLE_DEVICES=
for V in $($GPY -c "import json;print(' '.join(json.load(open('$O/lane.json'))['abs_zero']))"); do
  [ -s $O/accept_$V/verdict.json ] && continue
  $GPY $H/ds/accept.py $K $O/$V/scene.json $H/ds/base_fast16/$K/scene.json $O/accept_$V --ground > $O/logs/accept_$V.log 2>&1 &
done; wait; echo done $K
