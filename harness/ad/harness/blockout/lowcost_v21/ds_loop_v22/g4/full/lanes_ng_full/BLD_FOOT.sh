#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh BLD_FOOT "$1" "$2" "$3"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
M=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/g4/bldb/m_bld_foot_ds.py
declare -A AR=([footseen]="--mode foot --seen 1" [foot]="--mode foot" [footall]="--mode footall --seen 1")
VS="footseen foot footall"
cd ${PV_RUN_CWD:-/tmp}
for V in $VS; do run_variant $V $GPY $M --in $IN --out $OUT/$V --key $KEY ${AR[$V]} & done; wait
$GPY - "$IN" "$OUT" "$KEY" $VS <<'PY'
import json, sys, os, hashlib
inp, out, key = sys.argv[1:4]; vs = sys.argv[4:]
h0 = hashlib.sha256(open(inp, 'rb').read()).hexdigest(); seen = set(); keep = []; L = {}
for v in vs:
    sc = f'{out}/{v}/scene.json'; lg = f'{out}/{v}/foot_log.json'
    if not (os.path.exists(sc) and os.path.exists(lg)): L[v] = dict(error='missing'); continue
    l = json.load(open(lg)); L[v] = dict(before=l.get('before'), after=l.get('after'), n_new=l.get('n_blocks'), n_dropped=l.get('n_dropped'))
    h = hashlib.sha256(open(sc, 'rb').read()).hexdigest()
    if h == h0 or h in seen or not (l.get('n_blocks') or l.get('n_dropped')): continue
    seen.add(h); keep.append(v)
open(f'{out}/variants.txt', 'w').write(''.join(v + '\n' for v in keep))
json.dump(dict(lane='BLD_FOOT', key=key, inp=inp, variants=keep, log=L), open(f'{out}/lane.json', 'w'), indent=1)
print('BLD_FOOT', key, keep)
PY
exit 0
