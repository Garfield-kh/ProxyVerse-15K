#!/bin/bash
# V169 phase finalize: ${D77_RN:-PHYSAI_D77}_<PHASE>/<K>/final/scene.json -> cur scene (old link -> _trash).  usage: fin_v169.sh PHASE KEY
PP=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot; R=$PP/../harness_gold_v3/ds/runs/${D77_RN:-PHYSAI_D77}_$1/$2
mkdir -p $R/final; [ -e $R/final/scene.json ] || [ -L $R/final/scene.json ] && mv $R/final/scene.json $PP/_trash/v169_final_$1_$2_$(date +%H%M%S).json
ln -s $(cat $R/cur.txt) $R/final/scene.json
