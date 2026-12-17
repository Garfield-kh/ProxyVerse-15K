#!/bin/bash
# GCLIP lane (GATE-RELAND): drop rebuilt ground pieces > 120 m from the camera path that do not overlap the pre-ground scene's ground
# (far floating DS buildings exposed / far apron bays).  module ds/reland/m_ground_clip_ds.py.  Chain: ground -> GCLIP -> RELAND.
# usage: GCLIP_REF=<pre-ground scene> GCLIP.sh KEY IN OUT   (falls back to RELAND_REF; no ref -> no-op)
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh GCLIP "$1" "$2" "$3"
REF=${GCLIP_REF:-$RELAND_REF}
[ -n "$REF" ] && run_variant gc $GPY $H/ds/reland/m_ground_clip_ds.py --in $IN --ref $REF --out $OUT/gc
mkdir -p $OUT/gc; touch $OUT/gc/tail_log.json
$GPY -c "import json;d=json.load(open(\"$OUT/gc/m_ground_clip_log.json\"));open(\"$OUT/variants.txt\",\"w\").write(\"gc\n\" if d[\"n_fix\"] else \"\");print(\"GCLIP\",d[\"n_fix\"])" 2>&1 || : > $OUT/variants.txt
exit 0
