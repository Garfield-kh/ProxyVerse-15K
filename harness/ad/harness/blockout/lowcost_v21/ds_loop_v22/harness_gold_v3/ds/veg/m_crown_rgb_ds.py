

import argparse, json, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
S = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True); log = dict(module='m_crown_rgb_ds', fixed=[])
T = lambda o: str(o.get('category', '')).lower() in ('tree', 'palm', 'palm tree')
crown = lambda p: p.get('role') in ('crown', 'tree_crown') or (p.get('role') is None and p.get('shape') == 'ell')
trunk = lambda p: p.get('role') == 'trunk' or (p.get('role') is None and p.get('shape') == 'cyl')
g = [p['rgb'] for o in S['objects'] if T(o) for p in o.get('parts') or [] if crown(p) and isinstance(p.get('rgb'), list) and len(p['rgb']) == 3 and p['rgb'][1] > p['rgb'][0]]
G = [round(float(x), 4) for x in np.median(np.asarray(g), 0)] if len(g) >= 3 else [0.34, 0.51, 0.29]
for o in S['objects']:
    if not T(o): continue
    n = 0
    for p in o.get('parts') or []:
        if 'rgb' in p: continue
        if crown(p): p['rgb'] = list(G); n += 1
        elif trunk(p): p['rgb'] = [0.32, 0.27, 0.22]
    if n:
        o.setdefault('w2_fix', []).append('m_crown_rgb_ds: crown without colour -> scene leafy crown rgb'); log['fixed'].append(o['id'])
log['rgb'] = G
json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_crown_rgb_log.json', 'w'), indent=1)
print(json.dumps(dict(fixed=len(log['fixed']), rgb=G)))
