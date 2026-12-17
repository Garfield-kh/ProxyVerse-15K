#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh RIDER_v2 "$1" "$2" "$3"
run_variant rd $GPY $H/ds/veh/m_rider_ds_ng.py --in $IN --out $OUT/rd --key $KEY
L=$OUT/rd/m_rider_log.json
[ -s "$L" ] || { echo "LOUD RIDER_v2 $KEY: module log missing $L (see $OUT/rd/run.log)" | tee $OUT/LOUD >&2; exit 2; }
$GPY -c "import json;d=json.load(open('$L'));open('$OUT/variants.txt','w').write('rd\n' if d['changed'] else '');print('RIDER',len(d['changed']))" 2>$OUT/rd/parse.err || { echo "LOUD RIDER_v2 $KEY: log parse failed (see $OUT/rd/parse.err)" | tee $OUT/LOUD >&2; exit 2; }
exit 0
