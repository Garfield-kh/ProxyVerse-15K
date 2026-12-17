

import json, sys, os, hashlib
import numpy as np, shapely
from shapely.geometry import Polygon
from shapely import STRtree
sys.path.insert(1, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'))
import m_ground_rebuild_ds as RB
D = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
PAINT = {"crosswalk", "ped_crossing", "marking", "lane_marking"}
BASE = {"road", "parking", "carpark", "drivable_area", "lane", "curb", "sidewalk", "terrain", "ground"}
BUR, FLT = 0.01, 0.15
ROADC = {"road", "parking", "carpark", "drivable_area", "lane"}
def p3(o):
    p = o.get('poly'); return np.asarray(json.loads(p) if isinstance(p, str) else p, float)
def check(sp):
    s = json.load(open(sp)); flat = lambda o: o.get('kind') == 'stuff' and o.get('poly') and not o.get('height')
    base = [o for o in s['objects'] if flat(o) and str(o.get('category', '')).lower() in BASE]
    BP = [p3(o) for o in base]; ok = [P.ndim == 2 and len(P) >= 3 for P in BP]
    BP = [P for P, k in zip(BP, ok) if k]; BC = [str(o.get('category','')).lower() for o, k in zip(base, ok) if k]; ISR = [c in ROADC for c in BC]; BG = [Polygon(P[:, :2]).buffer(0) for P in BP]; tree = STRtree(BG); zf = {}
    nbur = nflt = n = 0; rb = 0
    for o in s['objects']:
        if not (flat(o) and str(o.get('category', '')).lower() in PAINT): continue
        P = p3(o)
        if P.ndim != 2 or len(P) < 3: continue
        g = Polygon(P[:, :2]).buffer(0)
        if g.area < 0.05: continue
        x0, y0, x1, y1 = g.bounds; gx, gy = np.meshgrid(np.arange(x0, x1, 0.5), np.arange(y0, y1, 0.5))
        xy = np.c_[gx.ravel(), gy.ravel()]; xy = xy[shapely.contains_xy(g.buffer(-0.05), xy[:, 0], xy[:, 1])] if len(xy) else xy
        if not len(xy): xy = np.array(g.representative_point().coords)
        zp = RB.zfun_orig(P)(xy); n += 1
        zr = np.full(len(xy), -np.inf); zo = np.full(len(xy), -np.inf)
        for j in tree.query(g):
            m = shapely.contains_xy(BG[j], xy[:, 0], xy[:, 1])
            if m.any():
                if j not in zf: zf[j] = RB.zfun_orig(BP[j])
                if ISR[j]: zr[m] = np.maximum(zr[m], zf[j](xy[m]))
                else: zo[m] = np.maximum(zo[m], zf[j](xy[m]))
        zs = np.where(np.isfinite(zr), zr, zo)
        f = np.isfinite(zs)
        if not f.any(): continue
        d = zp[f] - zs[f]
        if (d < -BUR).mean() > 0.2:
            nbur += 1
            if os.environ.get('DBG'): print('BUR', o.get('id'), round(float(np.median(d)),3), round(g.length/2,1))
        elif (d > FLT).mean() > 0.2: nflt += 1
    return n, nbur, nflt
KEYS = os.environ.get("KEYS", "").split() or open(D + "/g3/fast16_keys.txt").read().split()
res = {}
for arm in sys.argv[1:]:
    res[arm] = {}
    for k in KEYS:
        sp = arm.replace('KEY', k) if '/' in arm else f'{D}/aligned_g3/{arm}/{k}/scene.json'
        if os.path.exists(sp): res[arm][k] = check(sp)
    aff = [k for k, v in res[arm].items() if v[1] + v[2] > 0]
    print(arm, 'paint n/buried/floating total', [sum(v[i] for v in res[arm].values()) for i in range(3)], 'keys_affected', len(aff))
    for k, v in res[arm].items(): print('  ', k[:28], v)
if os.environ.get('JSON'): json.dump(res, open(os.environ['JSON'], 'w'), indent=1)
