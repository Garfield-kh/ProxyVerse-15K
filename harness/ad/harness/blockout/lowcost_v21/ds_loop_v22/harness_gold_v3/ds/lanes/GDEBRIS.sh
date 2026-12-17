#!/bin/bash
# GDEBRIS lane (GDEBRIS, v8 = v7 with module v6; v7 = v6 + own-detector regression filter: a variant whose DEBRIS/FLOAT/STEP count rises vs IN is not offered): post-ground cleanup of ground-swap artifacts. modules ds/reland/m_ground_debris_v6.py + m_gdebris_rollback.py
#   STEP  : far-apron vs working-ground step at the ~150 m ROI boundary (4604 orbit white arc, 1003 f236 dark horizon strip) -> apron tapered
#           onto the working ground (D46 guard: apron slabs that turn into steep plates are reverted)
#   DEBRIS: kept pre-ground piece (same id+geometry) > 8 cm off the new ground -> dropped (covered) / clipped + draped
#   FLOAT : marking > 8 cm above ground -> draped (+2 cm); no ground under it -> dropped
# variants (preferred first, identical ones collapsed): gd = STEP+DEBRIS+FLOAT ; gdr = gd with per-object rollback of edits that carry a
#   ground-gate hit (frozen gt_extra detectors) ; gdnf = DEBRIS+FLOAT only ; gdnfr = gdnf + rollback
# usage: GDEBRIS_REF=<pre-ground scene> GDEBRIS.sh KEY IN OUT   (falls back to GCLIP_REF / RELAND_REF; no ref -> no DEBRIS)
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh GDEBRIS "$1" "$2" "$3"
REF=${GDEBRIS_REF:-${GCLIP_REF:-$RELAND_REF}}
run_variant gd $GPY $H/ds/reland/m_ground_debris_v6.py --in $IN ${REF:+--ref $REF} --out $OUT/gd --key $KEY &
run_variant gdnf $GPY $H/ds/reland/m_ground_debris_v6.py --in $IN ${REF:+--ref $REF} --out $OUT/gdnf --no-step &
wait
for v in gd gdnf; do mkdir -p $OUT/$v; touch $OUT/$v/tail_log.json; done
[ -s $OUT/gd/scene.json ] && run_variant gdr $GPY $H/ds/reland/m_gdebris_rollback.py $KEY $IN $OUT/gd/scene.json $OUT/gdr &
[ -s $OUT/gdnf/scene.json ] && run_variant gdnfr $GPY $H/ds/reland/m_gdebris_rollback.py $KEY $IN $OUT/gdnf/scene.json $OUT/gdnfr &
wait
for v in gdr gdnfr; do mkdir -p $OUT/$v; touch $OUT/$v/tail_log.json; done
DET="$GPY $H/ds/reland/m_ground_debris_v6.py ${REF:+--ref $REF} --detect"
$DET --in $IN --out $OUT/det_in > $OUT/det_in.log 2>&1 &
for v in gd gdr gdnf gdnfr; do [ -s $OUT/$v/scene.json ] && $DET --in $OUT/$v/scene.json --out $OUT/det_$v > $OUT/det_$v.log 2>&1 & done
wait
$GPY - "$OUT" "$IN" <<'PY' 2>&1 || : > $OUT/variants.txt
import json, sys, os, hashlib
O, IN = sys.argv[1], sys.argv[2]; h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else None
seen = {h(IN)}; vs = []; L = json.load(open(f"{O}/gd/m_ground_debris_v6_log.json"))
for v in ("gd", "gdr", "gdnf", "gdnfr"):
    x = h(f"{O}/{v}/scene.json")
    if not x or x in seen: continue
    seen.add(x); di = json.load(open(f"{O}/det_in/m_ground_debris_v6_log.json")); dv = json.load(open(f"{O}/det_{v}/m_ground_debris_v6_log.json"))
    if any(dv[c] > di[c] for c in ("STEP", "DEBRIS", "FLOAT")): print("drop", v, {c: (di[c], dv[c]) for c in ("STEP", "DEBRIS", "FLOAT")}); continue
    vs.append(v)
open(f"{O}/variants.txt", "w").write("".join(v + "\n" for v in vs))
print("GDEBRIS", vs, {k: L[k] for k in ("STEP", "DEBRIS", "FLOAT")})
PY
exit 0
