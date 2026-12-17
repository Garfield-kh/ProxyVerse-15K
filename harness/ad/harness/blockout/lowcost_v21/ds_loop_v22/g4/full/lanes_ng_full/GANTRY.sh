#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh GANTRY "$1" "$2" "$3"
run_variant gt2 $GPY $H/ds/pillar/m_gantry_ds_v2.py --in $IN --out $OUT/gt2 --key $KEY
$GPY -c "import json;d=json.load(open('$OUT/gt2/m_gantry_log.json'));open('$OUT/variants.txt','w').write('gt2\n' if d['added'] else '');print('GANTRY',len(d['added']))" 2>/dev/null || : > $OUT/variants.txt
exit 0
