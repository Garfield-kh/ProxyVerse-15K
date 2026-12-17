#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh POLE_LAMP "$1" "$2" "$3"
run_variant lc $GPY $H/ds/pole/m_lamp_cobra_ds.py --in $IN --out $OUT/lc --key $KEY
$GPY -c "import json;d=json.load(open('$OUT/lc/m_lamp_cobra_log.json'));open('$OUT/variants.txt','w').write('lc\n' if d['lamps'] else '');print('POLE_LAMP',len(d['lamps']))" 2>/dev/null || : > $OUT/variants.txt
exit 0
