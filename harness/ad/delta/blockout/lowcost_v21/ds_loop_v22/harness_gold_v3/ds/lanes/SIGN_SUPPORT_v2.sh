#!/bin/bash
# v2: log missing / parse error -> OUT/LOUD + exit 2 (asm aborts the key LOUD) instead of a silent empty variants.txt (NOOP); stderr -> OUT/ss/parse.err
# SIGN_SUPPORT lane (SIGN-SUPPORT, defect "floating road sign", nuScenes 0175 f116: STOP plate floating, no post).
# Floating sign / traffic-sign / plate (no ground contact, own post, pole/gantry/light mount, wall or supported-sign contact) ->
#   A attach to a pole-like shaft <= 1.5 m | L gold sign-pole template post on a LiDAR thin vertical column <= 1.0 m |
#   T template post behind the panel over sidewalk/terrain | X drop (carriageway / > 4 m, no evidence).
# module ds/signsup/m_sign_support_ds.py (DS scene + staging LiDAR only; no gold scene data).  usage: SIGN_SUPPORT.sh KEY IN OUT
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh SIGN_SUPPORT_v2 "$1" "$2" "$3"
run_variant ss $GPY $H/ds/signsup/m_sign_support_ds.py --fix --in $IN --key $KEY --out $OUT/ss
touch $OUT/ss/tail_log.json
L=$OUT/ss/m_sign_support_log.json
[ -s "$L" ] || { echo "LOUD SIGN_SUPPORT_v2 $KEY: module log missing $L (see $OUT/ss)" | tee $OUT/LOUD >&2; exit 2; }
$GPY -c "import json;d=json.load(open(\"$L\"));ok=[x for x in d[\"fixes\"] if x[\"action\"]!=\"S\"];open(\"$OUT/variants.txt\",\"w\").write(\"ss\n\" if ok else \"\");print(\"SIGN_SUPPORT\",len(ok),[(x[\"id\"],x[\"action\"]) for x in ok])" 2>$OUT/ss/parse.err || { echo "LOUD SIGN_SUPPORT_v2 $KEY: log parse failed (see $OUT/ss/parse.err)" | tee $OUT/LOUD >&2; exit 2; }
exit 0
