#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh ROAD_PILLAR "$1" "$2" "$3"
run_variant rm $GPY $H/ds/pillar/m_road_pillar_ds.py --in $IN --key $KEY --out $OUT/rm
$GPY -c "import json;d=json.load(open('$OUT/rm/m_road_pillar_log.json'));open('$OUT/variants.txt','w').write('rm\n' if d['n_fix'] else '');print('ROAD_PILLAR',d['n_fix'])" 2>/dev/null || : > $OUT/variants.txt
exit 0
