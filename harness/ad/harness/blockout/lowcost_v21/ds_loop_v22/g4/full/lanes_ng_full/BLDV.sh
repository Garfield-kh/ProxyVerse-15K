#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh BLDV "$1" "$2" "$3"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
declare -A ST=([full]=c6,land,c6b [c6]=c6,land [ev]=c6,land,c6b,nodef [c6b]=c6b)
VS="full c6 ev c6b"
for V in $VS; do run_variant $V $GPY $H/ds/bldv/m_bldv_ds.py --in $IN --out $OUT/$V --key $KEY --steps ${ST[$V]} & done; wait
$GPY - "$IN" "$OUT" "$KEY" $VS <<'PY'
import json, sys, os, hashlib
inp, out, key = sys.argv[1:4]; vs = sys.argv[4:]
h0 = hashlib.sha256(open(inp, 'rb').read()).hexdigest(); seen = set(); keep = []; L = {}
for v in vs:
    sc = f'{out}/{v}/scene.json'; lg = f'{out}/{v}/bldv_log.json'
    if not (os.path.exists(sc) and os.path.exists(lg)): L[v] = dict(error='missing'); continue
    l = json.load(open(lg)); L[v] = dict(before=l.get('before'), after=l.get('after'), n_new=l.get('n_new'), n_dropped=l.get('n_dropped'))
    h = hashlib.sha256(open(sc, 'rb').read()).hexdigest()
    if h == h0 or h in seen or not (l.get('n_new') or l.get('n_dropped')): continue
    seen.add(h); keep.append(v)
open(f'{out}/variants.txt', 'w').write(''.join(v + '\n' for v in keep))
json.dump(dict(lane='BLDV', key=key, inp=inp, variants=keep, log=L), open(f'{out}/lane.json', 'w'), indent=1)
print('BLDV', key, keep)
PY
exit 0
