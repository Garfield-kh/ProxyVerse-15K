#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh BARE_TREE2 "$1" "$2" "$3"
run_variant bare $GPY $H/ds/veg/m_bare_tree_ds_v2.py --in $IN --out $OUT/bare
$GPY -c "import json;d=json.load(open('$OUT/bare/m_bare_tree_log.json'));open('$OUT/variants.txt','w').write('bare\n' if d['fixed'] else '');print('BARE_TREE2',len(d['fixed']))" 2>/dev/null || : > $OUT/variants.txt
exit 0
