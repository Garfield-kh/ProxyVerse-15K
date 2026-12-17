

import argparse, json, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
S = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True); log = dict(module='m_veh_class_ds', changed=[])
GENERIC = str(S.get('dataset', '')).lower().startswith('waymo')
for o in S['objects']:
    c = str(o.get('category', '')).lower()
    if not GENERIC or c not in ('car', 'vehicle') or not o.get('boxes'):
        continue
    L, W, Hh = np.median(np.asarray([b['size'] for b in o['boxes']], float), 0)
    new = 'car'
    if L >= 9 and Hh >= 2.8: new = 'bus'
    elif L >= 5.4 or (L >= 5.0 and Hh >= 1.95): new = 'truck'
    elif L < 2.6 and W < 1.3: new = 'motorcycle'
    if new != c:
        o['category_g21_was'] = o['category']; o['category'] = new
        log['changed'].append([o['id'], c, new, [round(float(x), 2) for x in (L, W, Hh)]])
json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_veh_class_log.json', 'w'), indent=1)
print(json.dumps(dict(changed=len(log['changed']))))
