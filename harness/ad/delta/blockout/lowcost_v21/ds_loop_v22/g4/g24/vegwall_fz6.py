#!/usr/bin/env python
"""vegwall_fz6.py KEY IN OUT_DIR (FREEZE6-2; UF-B VEGWALL as a post stage of FREEZE6 final)
  = g4/g24/ufb/vegwall_uf.py 'fix' (imported unchanged: same flag rule wall / H>=2.5 m / >=50 sensor LiDAR pts / veg>=0.6 / struct<=0.25)
  + exclusion: walls whose id contains 'seq:' (annotated sequence walls) are never removed.
  Missing sensor staging (points_static_sem.npz) -> rc 3 + 'MISSING_INPUT' line (the lane turns it into LOUD; never a silent no-op).
  Writes OUT_DIR/scene.json + OUT_DIR/log.json; prints {"key","removed","excluded_seq"}."""
import json, os, sys
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g24/ufb'))
import vegwall_uf as V
key, inp, out = sys.argv[1:4]
npz = f'{V.STG}/{key}/materials/points_static_sem.npz'
if not os.path.exists(npz): print(f'MISSING_INPUT vegwall sensor staging {npz}'); sys.exit(3)
S = json.load(open(inp)); r = V.scan(S, key)
keep = [x for x in r if 'seq:' in str(x['id'])]; r = [x for x in r if 'seq:' not in str(x['id'])]; ids = {x['id'] for x in r}
S['objects'] = [o for o in S['objects'] if o.get('id') not in ids]; os.makedirs(out, exist_ok=True)
json.dump(S, open(out + '/scene.json', 'w')); json.dump(dict(key=key, inp=inp, removed=r, excluded_seq=keep), open(out + '/log.json', 'w'), indent=1)
print(json.dumps(dict(key=key, removed=len(r), excluded_seq=len(keep))))
