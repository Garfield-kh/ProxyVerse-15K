

import argparse, json, os, re, sys
import numpy as np
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/pole'))
import m_pole_ds as MP
from shapely.geometry import LineString, MultiPoint
CAT = re.compile(r'traffic light|traffic_light|sign|lamp|street light|pole|housing', re.I)
HANG = re.compile(r'head|sign|housing|lamp|light|board|panel', re.I)
CORR, LOW, CLR, MIN_A, MIN_HANG = 1.2, 2.5, 4.6, 0.1, 0.6
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); ap.add_argument('--key', required=True)
a = ap.parse_args()
S = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True); C = MP.Ctx(S, a.key)
cams = [np.asarray(f['c2w'], float)[:3, 3][:2] for f in S['frames'] if 'c2w' in f]
cor = LineString(cams).buffer(CORR)
log = dict(module='m_overhead_clear_ds', fixed=[])
for o in S['objects']:
    if str(o.get('kind', '')).lower() != 'static' or not CAT.search(str(o.get('category', ''))):
        continue
    parts = o.get('parts') or []; acts = []
    for p in parts:
        try:
            Cn = MP.corners(p)
        except Exception:
            continue
        g = MultiPoint([tuple(x) for x in Cn[:, :2]]).convex_hull
        if g.is_empty or not g.intersects(cor) or g.intersection(cor).area < MIN_A:
            continue
        gz = float(C.ground(np.asarray(g.representative_point().coords[0])[None])[0])
        z0, z1 = float(Cn[:, 2].min()) - gz, float(Cn[:, 2].max()) - gz
        if not (LOW < z0 < CLR):
            continue
        acts.append((p, gz, z0, z1))
    if not acts:
        continue
    lift = 0.0
    for p, gz, z0, z1 in acts:
        if HANG.search(str(p.get('role', '')) + ' ' + str(p.get('name', ''))) and z1 - CLR >= MIN_HANG and abs(np.asarray(p.get('R', np.eye(3)))[2, 2]) > 0.99:
            new = z1 - CLR; c = list(p['center']); s = list(p['size'])
            c[2] = gz + CLR + new / 2; s[2] = new; p['center'], p['size'] = c, s
            log['fixed'].append(dict(id=o['id'], part=p.get('role'), how='trim', bot_was=round(z0, 2), bot=CLR))
        else:
            lift = max(lift, CLR - z0)
    if lift > 0:
        for p in parts:
            Cn = MP.corners(p); gz = float(C.ground(np.asarray(p['center'], float)[None, :2])[0])
            if float(Cn[:, 2].min()) - gz > LOW:
                c = list(p['center']); c[2] += lift; p['center'] = c
            elif str(p.get('role', '')) == 'pole' or p.get('shape') == 'cyl':
                c = list(p['center']); s = list(p['size']); s[2] += lift; c[2] += lift / 2; p['center'], p['size'] = c, s
        log['fixed'].append(dict(id=o['id'], how='lift', lift=round(lift, 2)))
    o.setdefault('w2_fix', []).append('m_overhead_clear_ds: overhead part over the ego path raised to 4.6 m clearance')
json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_overhead_clear_log.json', 'w'), indent=1)
print(json.dumps(dict(fixed=len(log['fixed']))))
