#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh SHEET_MOUNT "$1" "$2" "$3"
run_variant sm $GPY $H/ds/sheet/m_sheet_mount_ds.py --in $IN --out $OUT/sm
$GPY -c "import json;d=json.load(open('$OUT/sm/m_sheet_mount_log.json'));open('$OUT/variants.txt','w').write('sm\n' if d['n_fix'] else '');print('SHEET_MOUNT',d['n_fix'])" 2>/dev/null || : > $OUT/variants.txt
exit 0
