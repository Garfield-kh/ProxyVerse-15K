#!/bin/bash
# RELAND lane (GATE-RELAND, v4): support-relation reland onto the FINAL ground, chained right after the ground lanes (GR13/GR13H/GR5v3*).
#   rl  : ds/reland/m_support_reland_ds.py (gold f16_ground clusters + land_all unchanged; sunk rigid non-veg groups raised; LiDAR guard)
#   rla : rl -> gold W3 m_lamp_attach (unchanged, final121_v2 modules): heads / signs / arms left hanging by the ground swap re-attached to
#         their pole (A), small gaps landed (B), detached faces bracketed (E).  variants.txt: rla, rl (changed ones only).  usage: RELAND.sh KEY IN OUT
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh RELAND "$1" "$2" "$3"
M=${V2B_PROJ}/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules
run_variant rl $GPY $H/ds/reland/m_support_reland_ds.py --in $IN --key $KEY --out $OUT/rl ${RELAND_REF:+--ref $RELAND_REF}
touch $OUT/rl/tail_log.json
[ -s $OUT/rl/scene.json ] && run_variant rla ${PV_PY_MAIN:-python} $M/m_lamp_attach.py --in $OUT/rl/scene.json --out $OUT/rla --key $KEY
touch $OUT/rla/tail_log.json
$GPY - "$OUT" "$IN" <<'PY' 2>&1 || : > $OUT/variants.txt
import json, sys, hashlib, os
O, IN = sys.argv[1:3]; h = lambda p: hashlib.sha1(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else None
v = [x for x in ('rla', 'rl') if h(f'{O}/{x}/scene.json') and h(f'{O}/{x}/scene.json') != h(IN)]
if len(v) == 2 and h(f'{O}/rla/scene.json') == h(f'{O}/rl/scene.json'): v = ['rl']
open(f'{O}/variants.txt', 'w').write(''.join(x + '\n' for x in v)); print('RELAND variants', v)
PY
exit 0
