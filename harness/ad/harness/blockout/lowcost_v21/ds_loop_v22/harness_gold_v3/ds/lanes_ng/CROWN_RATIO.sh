#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh CROWN_RATIO "$1" "$2" "$3"
run_variant cr $GPY $H/ds/veg/m_crown_ratio_ds.py --in $IN --out $OUT/cr
$GPY -c "import json,sys;d=json.load(open('$OUT/cr/m_crown_ratio_log.json'));open('$OUT/variants.txt','w').write('cr\n' if d['fixed'] else '');print('CROWN_RATIO',len(d['fixed']))" 2>/dev/null || : > $OUT/variants.txt
exit 0
