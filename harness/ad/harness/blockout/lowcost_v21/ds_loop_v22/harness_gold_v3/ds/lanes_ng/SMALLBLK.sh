#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh SMALLBLK "$1" "$2" "$3"
run_variant rm $GPY $H/ds/smallblk/m_smallblk_ds.py --in $IN --key $KEY --out $OUT/rm
touch $OUT/rm/tail_log.json
$GPY -c "import json;d=json.load(open(\"$OUT/rm/m_smallblk_log.json\"));open(\"$OUT/variants.txt\",\"w\").write(\"rm\n\" if d[\"n_fix\"] else \"\");print(\"SMALLBLK\",d[\"n_fix\"],d[\"removed\"])" 2>/dev/null || : > $OUT/variants.txt
exit 0
