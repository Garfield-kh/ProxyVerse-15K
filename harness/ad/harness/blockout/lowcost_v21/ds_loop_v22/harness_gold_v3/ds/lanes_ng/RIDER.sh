#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh RIDER "$1" "$2" "$3"
run_variant rd $GPY $H/ds/veh/m_rider_ds_ng.py --in $IN --out $OUT/rd --key $KEY
$GPY -c "import json;d=json.load(open('$OUT/rd/m_rider_log.json'));open('$OUT/variants.txt','w').write('rd\n' if d['changed'] else '');print('RIDER',len(d['changed']))" 2>/dev/null || : > $OUT/variants.txt
exit 0
