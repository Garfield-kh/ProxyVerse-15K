#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh SHRUB_FIT "$1" "$2" "$3"
run_variant sf bash -c "cd ${PV_RUN_CWD:-/tmp} && $GPY $H/ds/veg/m_shrub_fit_ds.py --key $KEY --in $IN --out $OUT/sf"
[ -f $OUT/sf/scene.json ] && [ ! -f $OUT/sfs/scene.json ] && (cd ${PV_RUN_CWD:-/tmp} && $GPY $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/g4/g20/sink_tail.py --key $KEY --in $OUT/sf/scene.json --out $OUT/sfs > $OUT/sfs.log 2>&1)
$GPY -c "
import json
d=json.load(open('$OUT/sf/shrub_log.json')); n=len(d['fixed'])+len(d['removed'])
open('$OUT/variants.txt','w').write('sf\nsfs\n' if n else ''); print('SHRUB_FIT',len(d['fixed']),len(d['removed']))" 2>/dev/null || : > $OUT/variants.txt
exit 0
