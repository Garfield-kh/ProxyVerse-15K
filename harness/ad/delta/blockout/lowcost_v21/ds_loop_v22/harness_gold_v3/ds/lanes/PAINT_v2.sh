#!/bin/bash
# PAINT_v2.sh (GROUNDFIX-2) = PAINT.sh with m_mark_drape4_ds (fine retile before guard revert); run as the LAST chain stage
# PAINT lane (G17, class C4 'paint off the street surface -> floating / upright line webs'): m_mark_drape3_ds = every paint cap
# re-draped onto the street surface under it (road caps first, else other ground), long paint tiled on a 2 m lattice. usage: PAINT.sh KEY IN OUT
source ${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh PAINT_v2 "$1" "$2" "$3"
run_variant drape $GPY $H/ds/paint/m_mark_drape4_ds.py --in $IN --out $OUT/drape
$GPY - "$IN" "$OUT" "$KEY" <<'PY'
import json,sys,hashlib,os
inp,out,key=sys.argv[1:4]; sha=lambda p: hashlib.sha256(open(p,'rb').read()).hexdigest()
p=f'{out}/drape/scene.json'; lg=f'{out}/drape/m_mark_drape4_log.json'
L=json.load(open(lg)) if os.path.exists(lg) else {}
ch=os.path.exists(p) and (L.get('redraped',0)+L.get('short_redraped',0)+L.get('retiled',0)+L.get('clip_off_street',0))>0 and sha(p)!=sha(inp)
open(f'{out}/variants.txt','w').write('drape\n' if ch else '')
json.dump(dict(lane='PAINT',key=key,inp=inp,variants=['drape'] if ch else [],log=L),open(f'{out}/lane.json','w'),indent=1)
print('PAINT',key,L)
PY
exit 0
