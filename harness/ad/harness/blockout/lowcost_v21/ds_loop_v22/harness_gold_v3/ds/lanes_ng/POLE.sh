#!/bin/bash
KEY=$1; IN=$2; OUT=$3
H=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3
GPY=${PV_PY_GEOMCHK:-python}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$OUT"
INSHA=$(cat "$IN" $H/ds/pole/m_pole_ds.py $H/ds/pole/post_pole.py "$0" | sha256sum | cut -c1-64)   # input + code version
if [ -f "$OUT/IN.sha" ] && [ "$(cat $OUT/IN.sha)" == "$INSHA" ] && [ -f "$OUT/lane.json" ]; then echo "reuse $OUT"; exit 0; fi
if [ -f "$OUT/IN.sha" ] || [ -f "$OUT/lane.json" ]; then B=$OUT.bak_g14_$(date +%H%M%S); mv "$OUT" "$B"; mkdir -p "$OUT"; fi
echo "$INSHA" > "$OUT/IN.sha"
T0=$(date +%s)
$GPY $H/ds/pole/m_pole_ds.py --key "$KEY" --in "$IN" --outdir "$OUT" --variants main,arm,full,nocol,signs > "$OUT/run.log" 2>&1
RC=$?
OPY=${PV_PY_MAIN:-python}
for V in main arm full nocol signs; do [ -f "$OUT/$V/scene.json" ] && $OPY $H/ds/pole/post_pole.py "$IN" "$OUT/$V" "$KEY" >> "$OUT/post.log" 2>&1; done
$GPY - "$OUT" "$IN" "$RC" "$T0" "$KEY" <<'PY'
import json, sys, os, hashlib, time
out, inp, rc, t0, key = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
summ = json.load(open(f'{out}/pole_summary.json')) if os.path.exists(f'{out}/pole_summary.json') else {}
seen = {sha(inp)}; vs = []
for v in ('main', 'nocol', 'signs', 'arm', 'full'):
    p = f'{out}/{v}/scene.json'
    if rc == 0 and os.path.exists(p) and summ.get('variants', {}).get(v, {}).get('changed') and any('m_pole_ds' in o for o in json.load(open(p))['objects']):
        h = sha(p)
        if h not in seen:
            seen.add(h); vs.append(v)
vs_all = list(vs)
OPT = ('arm', 'full')      # low-precision variants: always listed after main / nocol / signs, never first
vs = vs if any(v not in OPT for v in vs) else []   # an opt-in variant is never first: alone it is not offered (only in variants_optin.txt)
open(f'{out}/variants.txt', 'w').write(''.join(v + '\n' for v in vs))
open(f'{out}/variants_optin.txt', 'w').write(''.join(v + '\n' for v in vs_all if v in OPT))
json.dump(dict(lane='POLE', key=key, inp=inp, rc=rc, secs=int(time.time()) - t0, variants=vs, module='ds/pole/m_pole_ds.py', summary=summ,
               logs={v: [f'{out}/{v}/pole_log.json', f'{out}/{v}/post_log.json'] for v in vs}, post={v: json.load(open(f'{out}/{v}/post_log.json')) for v in vs if os.path.exists(f'{out}/{v}/post_log.json')}), open(f'{out}/lane.json', 'w'), indent=1)
print('POLE', key, 'rc', rc, 'variants', vs)
PY
exit 0
