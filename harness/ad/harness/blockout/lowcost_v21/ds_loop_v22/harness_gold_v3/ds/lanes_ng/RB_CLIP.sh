#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh RB_CLIP "$1" "$2" "$3"
run_variant rc $GPY $H/ds/rbclip/m_rb_clip_ds.py --in $IN --key $KEY --out $OUT/rc
touch $OUT/rc/tail_log.json
$GPY -c "import json;d=json.load(open('$OUT/rc/m_rb_clip_log.json'));open('$OUT/variants.txt','w').write('rc\n' if d['n_fix'] else '');print('RB_CLIP',d['n_fix'])" 2>/dev/null || : > $OUT/variants.txt
exit 0
