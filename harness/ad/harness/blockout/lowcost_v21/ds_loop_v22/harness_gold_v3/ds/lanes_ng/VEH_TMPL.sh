#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh VEH_TMPL "$1" "$2" "$3"
run_variant vt bash $H/ds/veh/m_veh_tmpl_ds_ng.sh $KEY $IN $OUT/vt
$GPY -c "import json;d=json.load(open('$OUT/vt/m_veh_tmpl_log.json'));open('$OUT/variants.txt','w').write('vt\n' if d['changed'] or d['removed'] else '');print('VEH_TMPL',len(d['changed']))" 2>/dev/null || : > $OUT/variants.txt
exit 0
