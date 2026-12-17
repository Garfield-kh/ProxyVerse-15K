

import argparse, json, os
R_MIN = float(os.environ.get('CROWN_R_MIN', 0.6))
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
S = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True); log = dict(module='m_crown_ratio_ds', r_min=R_MIN, fixed=[])
for o in S['objects']:
    if 'm_tree_height_ds' not in o or 'palm' in str(o.get('category', '')).lower():
        continue
    cr = [p for p in o.get('parts') or [] if p.get('role') != 'tree_trunk' and p.get('shape') in ('ell', 'sphere', 'cone') and 'size' in p]
    if not cr:
        continue
    cp = max(cr, key=lambda p: p['size'][0] * p['size'][1] * p['size'][2]); w = max(cp['size'][0], cp['size'][1]); h = cp['size'][2]
    if h >= R_MIN * w:
        continue
    f = h / (R_MIN * w)
    for p in cr:
        s = list(p['size']); s[0] *= f; s[1] *= f; p['size'] = s
    for b in o.get('boxes') or []:
        if b.get('frame', -1) == -1 and 'size' in b:
            s = list(b['size']); s[0] = min(s[0], max(p['size'][0] for p in o['parts'])); s[1] = min(s[1], max(p['size'][1] for p in o['parts'])); b['size'] = s
    o.setdefault('w2_fix', []).append(f'm_crown_ratio_ds: crown plan x{f:.2f} (h/w {h / w:.2f} -> {R_MIN})')
    log['fixed'].append(dict(id=o['id'], ratio=round(h / w, 2), f=round(f, 2)))
json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_crown_ratio_log.json', 'w'), indent=1)
print(json.dumps(dict(fixed=len(log['fixed']))))
