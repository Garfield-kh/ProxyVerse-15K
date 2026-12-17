#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh PLINTH "$1" "$2" "$3"
run_variant pl bash -c "cd ${PV_RUN_CWD:-/tmp} && $GPY $H/ds/pillar/m_plinth_orphan_ds.py --key $KEY --in $IN --out $OUT/pl"
$GPY -c "
import json
d=json.load(open('$OUT/pl/plinth_log.json')); open('$OUT/variants.txt','w').write('pl\n' if d['removed'] else ''); print('PLINTH',len(d['removed']))" 2>/dev/null || : > $OUT/variants.txt
exit 0
