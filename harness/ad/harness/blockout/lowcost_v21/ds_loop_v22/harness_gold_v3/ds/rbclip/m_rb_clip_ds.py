

import argparse, json, os, re, sys
import numpy as np
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/pole'))
import m_pole_ds as MP
from shapely.geometry import Polygon, LineString, MultiPolygon
from shapely.ops import unary_union
from shapely import contains_xy
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp'); ap.add_argument('--key'); ap.add_argument('--out')
ap.add_argument('--minpts', type=int, default=40); ap.add_argument('--mind', type=float, default=2.0); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); S = json.load(open(a.inp))
DRIVE = re.compile(r'road|drivable|lane|crosswalk|ped_crossing|marking|carpark|parking|stop_line', re.I); NOT = re.compile(r'side|walk|curb', re.I)
BLD = re.compile(r'^(building|house)$', re.I)
dr = []
for o in S['objects']:
    c = str(o.get('category', ''))
    if 'poly' in o and DRIVE.search(c) and not NOT.search(c) and len(o['poly']) >= 3:
        try:
            g = Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0)
            if g.area > 0: dr.append(g)
        except Exception: pass
reg = [unary_union(dr).buffer(0.25)] if dr else []
C = np.array([np.array(f['c2w'], float)[:3, 3] for f in S['frames']])[:, :2]
if len(C) >= 2: reg.append(LineString(C).buffer(1.5))
if len(C) >= 6:
    for e0, e1 in ((C[-4], C[-1]), (C[3], C[0])):
        d = e1 - e0
        if np.linalg.norm(d) > 0.5:
            d = d / np.linalg.norm(d); reg.append(LineString([e1, e1 + d * 250.0]).buffer(4.3, cap_style=2))
R = unary_union(reg)
Cx = MP.Ctx(S, a.key); X = Cx.X[np.isin(Cx.sem, Cx.ci(['building', 'wall', 'fence']))]
X = X[(X[:, 2] - Cx.ground(X[:, :2])) > 0.5]
log = dict(key=a.key, clipped=[], dropped=[], lidar_supported=[], split=[]); out = []
for o in S['objects']:
    if not (BLD.match(str(o.get('category', ''))) and 'poly' in o and isinstance(o['poly'], list) and len(o['poly']) >= 3):
        out.append(o); continue
    P = np.asarray(o['poly'], float); z = float(P[:, 2].mean()) if P.shape[1] > 2 else 0.0
    try: g = Polygon(P[:, :2]).buffer(0)
    except Exception: out.append(o); continue
    cut = g.intersection(R)
    if cut.area < 0.5: out.append(o); continue
    n = int(contains_xy(cut, X[:, 0], X[:, 1]).sum()) if len(X) else 0
    if n >= a.minpts and n / max(cut.area, 1e-6) >= a.mind:
        log['lidar_supported'].append(dict(id=o['id'], cut_m2=round(cut.area, 1), lidar=n)); out.append(o); continue
    rest = g.difference(R); parts = [p for p in (rest.geoms if isinstance(rest, MultiPolygon) else [rest]) if p.area >= 4.0]
    parts.sort(key=lambda p: -p.area)
    if not parts:
        log['dropped'].append(dict(id=o['id'], area=round(g.area, 1), cut_m2=round(cut.area, 1), lidar=n)); continue
    for i, p in enumerate(parts):
        if i > 0 and p.area < 6.0: continue
        q = dict(o); p = p.simplify(0.05)
        q['poly'] = [[round(float(x), 4), round(float(y), 4), round(z, 4)] for x, y in list(p.exterior.coords)[:-1]]
        if i > 0: q['id'] = f"{o['id']}~c{i}"; log['split'].append(q['id'])
        q.setdefault('provenance_g22', 'RB_CLIP: footprint clipped out of drivable/ego/ahead corridor (no LiDAR facade support in removed part)')
        out.append(q)
    log['clipped'].append(dict(id=o['id'], area=round(g.area, 1), cut_m2=round(cut.area, 1), lidar=n, kept=[round(p.area, 1) for p in parts]))
S['objects'] = out; log['n_fix'] = len(log['clipped']) + len(log['dropped'])
json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_rb_clip_log.json', 'w'), indent=1)
print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in log.items()}))
