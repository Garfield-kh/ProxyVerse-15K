#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh OVERHEAD_CLEAR "$1" "$2" "$3"
run_variant oc $GPY $H/ds/pole/m_overhead_clear_ds.py --in $IN --out $OUT/oc --key $KEY
$GPY -c "import json;d=json.load(open('$OUT/oc/m_overhead_clear_log.json'));open('$OUT/variants.txt','w').write('oc\n' if d['fixed'] else '');print('OVERHEAD_CLEAR',len(d['fixed']))" 2>/dev/null || : > $OUT/variants.txt
exit 0
