#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh VEH_CLASS "$1" "$2" "$3"
run_variant vc $GPY $H/ds/veh/m_veh_class_ds.py --in $IN --out $OUT/vc
$GPY -c "import json;d=json.load(open('$OUT/vc/m_veh_class_log.json'));open('$OUT/variants.txt','w').write('vc\n' if d['changed'] else '');print('VEH_CLASS',len(d['changed']))" 2>/dev/null || : > $OUT/variants.txt
exit 0
