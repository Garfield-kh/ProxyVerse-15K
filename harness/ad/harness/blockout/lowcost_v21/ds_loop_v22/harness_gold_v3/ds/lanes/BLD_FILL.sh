#!/bin/bash
H=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3
KEY=$1; IN=$2; OUT=$3
GPY=${PV_PY_GEOMCHK:-python}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
mkdir -p "$OUT"; T0=$(date +%s)
INSHA=$(cat "$IN" $H/ds/bfill/m_bld_fill_ds.py $H/ds/lanes/BLD_FILL.sh | sha256sum | cut -c1-64)
if [ -f "$OUT/IN.sha" ] && [ "$(cat $OUT/IN.sha)" == "$INSHA" ] && [ -f "$OUT/lane.json" ]; then echo "reuse $OUT"; exit 0; fi
if [ -f "$OUT/IN.sha" ] || [ -f "$OUT/lane.json" ]; then mv "$OUT" "$OUT.bak_g18b_$(date +%H%M%S)"; mkdir -p "$OUT"; fi
echo "$INSHA" > "$OUT/IN.sha"
cd ${PV_RUN_CWD:-/tmp}
$GPY $H/ds/bfill/m_bld_fill_ds.py --in "$IN" --out "$OUT/fillT" --key "$KEY" --retree 1 > "$OUT/fillT.log" 2>&1 &
$GPY $H/ds/bfill/m_bld_fill_ds.py --in "$IN" --out "$OUT/fill" --key "$KEY" --retree 0 > "$OUT/fill.log" 2>&1 &
wait
$GPY - "$OUT" "$IN" "$T0" "$KEY" <<'PY'
import json, sys, os, time, hashlib
out, inp, t0, key = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
vs, seen, info = [], set(), {}
for v in ('fillT', 'fill'):
    lg = f'{out}/{v}/fill_log.json'; sc = f'{out}/{v}/scene.json'
    if not (os.path.exists(lg) and os.path.exists(sc)):
        info[v] = 'missing'; continue
    L = json.load(open(lg)); info[v] = dict(n_added=L['n_added'], area_added=L['area_added'], n_dropped_trees=L['n_dropped_trees'])
    h = hashlib.sha256(open(sc, 'rb').read()).hexdigest()
    if L['n_added'] > 0 and h not in seen:
        seen.add(h); vs.append(v)
open(f'{out}/variants.txt', 'w').write(''.join(v + '\n' for v in vs))
json.dump(dict(lane='BLD_FILL', key=key, inp=inp, secs=int(time.time()) - t0, variants=vs, module='ds/bfill/m_bld_fill_ds.py', info=info), open(f'{out}/lane.json', 'w'), indent=1)
print('BLD_FILL', key, vs, info)
PY
exit 0
