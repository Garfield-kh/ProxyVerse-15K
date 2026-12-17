#!/bin/bash
H=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3; R=$1; K=$2; shift 2; O=$R/$K
GPY=${PV_PY_GEOMCHK:-python}; export CUDA_VISIBLE_DEVICES=
VS="$*"; [ -z "$VS" ] && VS=$($GPY -c "import json;print(' '.join(json.load(open('$O/lane.json'))['abs_zero']))")
for V in $VS; do [ -s $O/accept_$V/verdict.json ] && continue
  $GPY $H/ds/accept.py $K $O/$V/scene.json $H/ds/base_fast16/$K/scene.json $O/accept_$V --ground > $O/logs/accept_$V.log 2>&1 & done; wait
