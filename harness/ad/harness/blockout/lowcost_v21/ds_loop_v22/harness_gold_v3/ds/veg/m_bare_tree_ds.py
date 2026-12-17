

import argparse, json, os
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
S = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True); log = dict(module='m_bare_tree_ds', fixed=[])
for o in S['objects']:
    it = ((o.get('obj_tmpl') or {}).get('items') or [{}])[0]
    if it.get('template') != 'tree.bare':
        continue
    n = 0
    for p in o.get('parts') or []:
        if p.get('role') in ('crown', 'tree_crown') and 'rgb' in p:
            p['rgb_bare_g18'] = p.pop('rgb'); n += 1
    if n:
        o.setdefault('w2_fix', []).append('m_bare_tree_ds: bare-template crown drawn in the default tree colour (no brown ball)')
        log['fixed'].append(o['id'])
json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_bare_tree_log.json', 'w'), indent=1)
print(json.dumps(dict(fixed=len(log['fixed']))))
