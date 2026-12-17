#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh BLD2 "$1" "$2" "$3"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
M=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/g4/bld2/m_bld2_ds.py
declare -A AR=([cvt]="corr,vegwall,vegtop" [cvbt]="corr,vegwall,vegbox,vegtop" [t]="vegtop" [cvb]="corr,vegwall,vegbox" [cv]="corr,vegwall" [c]="corr" [v]="vegwall" [b]="vegbox" [hcv]="house,corr,vegwall" [h]="house")
VS=${BLD2_VARIANTS:-"cvt cv c v t b"}
cd ${PV_RUN_CWD:-/tmp}
for V in $VS; do run_variant $V $GPY $M --in $IN --out $OUT/$V --key $KEY --steps ${AR[$V]} & done; wait
$GPY - "$IN" "$OUT" "$KEY" $VS <<'PY'
import json, sys, os, hashlib
inp, out, key = sys.argv[1:4]; vs = sys.argv[4:]
h0 = hashlib.sha256(open(inp, 'rb').read()).hexdigest(); seen = set(); keep = []; L = {}
for v in vs:
    sc = f'{out}/{v}/scene.json'; lg = f'{out}/{v}/bld2_log.json'
    if not (os.path.exists(sc) and os.path.exists(lg)): L[v] = dict(error='missing'); continue
    l = json.load(open(lg)); L[v] = {k: l.get(k) for k in ('n_drop', 'n_new', 'n_landed', 'n_split')}
    h = hashlib.sha256(open(sc, 'rb').read()).hexdigest()
    if h == h0 or h in seen or not l.get('changed'): continue
    seen.add(h); keep.append(v)
open(f'{out}/variants.txt', 'w').write(''.join(v + '\n' for v in keep))
json.dump(dict(lane='BLD2', key=key, inp=inp, variants=keep, log=L), open(f'{out}/lane.json', 'w'), indent=1)
print('BLD2', key, keep)
PY
exit 0
