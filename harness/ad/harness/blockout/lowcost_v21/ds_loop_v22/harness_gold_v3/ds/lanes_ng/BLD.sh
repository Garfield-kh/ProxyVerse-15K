#!/bin/bash
H=$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3
KEY=$1; IN=$2; OUT=$3
GPY=${PV_PY_GEOMCHK:-python}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$OUT"
INSHA=$(sha256sum "$IN" | cut -c1-64); T0=$(date +%s)
declare -A ST=([fullL]=thick,merge,height,hloose,remove [full]=thick,merge,height,remove [thickE]=thick,merge,noedge [thick]=thick,merge [hgtL]=height,hloose [hgt]=height)
VS="fullL full thickE thick hgtL hgt"
for V in $VS; do
  VD=$OUT/$V
  if [ -f "$VD/IN.sha" ] && [ "$(cat $VD/IN.sha)" != "$INSHA" ]; then mv "$VD" "$VD.bak_g14_$(date +%H%M%S)"; fi
  if [ -f "$VD/scene.json" ] && [ -f "$VD/IN.sha" ] && [ -f "$VD/MOD.sha" ] && [ "$(cat $VD/MOD.sha)" == "$(sha256sum $H/ds/bld/m_bld_lidar_ds.py | cut -c1-64)" ]; then echo "reuse $V"; continue; fi
  [ -d "$VD" ] && mv "$VD" "$VD.bak_g14_$(date +%H%M%S)"
  mkdir -p "$VD"; echo "$INSHA" > "$VD/IN.sha"; sha256sum $H/ds/bld/m_bld_lidar_ds.py | cut -c1-64 > "$VD/MOD.sha"
  ( t=$(date +%s); $GPY $H/ds/bld/m_bld_lidar_ds.py --in "$IN" --out "$VD" --key "$KEY" --steps ${ST[$V]} > "$VD/run.log" 2>&1; echo "rc=$? secs=$(( $(date +%s) - t ))" >> "$VD/run.log" ) &
done; wait
$GPY - "$KEY" "$IN" "$OUT" "$T0" $VS <<'PY'
import json, sys, os, time, hashlib
key, inp, out, t0 = sys.argv[1:5]; vs = sys.argv[5:]
h0 = hashlib.sha256(open(inp, 'rb').read()).hexdigest()
lane = dict(lane='BLD', key=key, in_scene=inp, secs=int(time.time() - int(t0)), variants={})
keep = []
for v in vs:
    sc = os.path.join(out, v, 'scene.json'); r = dict(steps=None)
    try:
        lg = json.load(open(os.path.join(out, v, 'bld_log.json'))); r.update({k: x for k, x in lg.items() if k.startswith('n_')}); r['steps'] = lg['steps']
        r['changed'] = hashlib.sha256(open(sc, 'rb').read()).hexdigest() != h0 and any(lg[k] for k in ('n_thick', 'n_merged', 'n_height', 'n_removed'))
    except Exception as e:
        r['error'] = repr(e); r['changed'] = False
    r['log_tail'] = open(os.path.join(out, v, 'run.log')).read()[-400:] if os.path.exists(os.path.join(out, v, 'run.log')) else ''
    lane['variants'][v] = r
    if r['changed']:
        sig = json.dumps({k: r.get(k) for k in ('n_thick', 'n_merged', 'n_height', 'n_removed')})
        keep.append(v)
seen, final = set(), []
for v in keep:
    hsh = hashlib.sha256(open(os.path.join(out, v, 'scene.json'), 'rb').read()).hexdigest()
    if hsh in seen: continue
    seen.add(hsh); final.append(v)
open(os.path.join(out, 'variants.txt'), 'w').write(''.join(v + '\n' for v in final))
json.dump(lane, open(os.path.join(out, 'lane.json'), 'w'), indent=1)
print(key, final)
PY
exit 0
