

import argparse, json, os
import numpy as np
BROWN = [0.45, 0.39, 0.33]
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
S = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True); log = dict(module='m_bare_tree_ds_v2', fixed=[])
tm = lambda o: ((o.get('obj_tmpl') or {}).get('items') or [{}])[0].get('template')
cr = lambda p: p.get('role') in ('crown', 'tree_crown')
green = [p['rgb'] for o in S['objects'] if tm(o) != 'tree.bare' for p in o.get('parts') or [] if cr(p) and isinstance(p.get('rgb'), list) and len(p['rgb']) == 3 and p['rgb'] != BROWN and p['rgb'][1] > p['rgb'][0]]
G = [round(float(x), 4) for x in np.median(np.asarray(green), 0)] if len(green) >= 3 else [0.34, 0.51, 0.29]
log['crown_rgb'] = G; log['n_ref'] = len(green)
for o in S['objects']:
    if tm(o) != 'tree.bare':
        continue
    n = 0
    for p in o.get('parts') or []:
        if cr(p) and p.get('rgb') == BROWN:
            p['rgb_bare_g18'] = p['rgb']; p['rgb'] = list(G); n += 1
    if n:
        o.setdefault('w2_fix', []).append('m_bare_tree_ds_v2: bare-template brown crown drawn in the scene median leafy crown colour')
        log['fixed'].append(o['id'])
json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_bare_tree_log.json', 'w'), indent=1)
print(json.dumps(dict(fixed=len(log['fixed']), rgb=G)))
