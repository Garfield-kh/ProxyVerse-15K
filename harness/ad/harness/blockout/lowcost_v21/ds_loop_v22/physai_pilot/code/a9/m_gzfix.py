

import argparse, json, os, sys
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/final121_v2/modules'))
import m_ground_z as GZ
ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
S = json.load(open(a.inp)); out, log = GZ.fix(S, dict(key=a.key)); os.makedirs(a.out, exist_ok=True)
json.dump(out, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/gzfix.json', 'w'), indent=1, default=str); print('GZFIX', json.dumps(log, default=str)[:300])
