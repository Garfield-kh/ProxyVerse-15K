"""bm_chk.py KEY SCENE : class 'buried marking' (GR5).  Every paint cap (crosswalk / marking / lane_marking / ped_crossing) is
sampled (0.25 m grid + edge points, inset INSET m from its outline); paint z = its own rendered surface (renderer ear clip); ground top =
EXACT rendered top of the ground caps there (renderer triangles, max over overlapping caps).  Flag: buried if a sample lies > BELOW m under
the ground top, high if > ABOVE m over it.  buried samples are split by the category of the cap that covers them: road-class (the road is
above the paint) vs non-road (terrain / sidewalk / curb drawn over road paint = 'light ground over paint').  One JSON line."""
import os
import json, sys
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely import STRtree
MOD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, MOD); sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2/GM/GR1'))
import _w1_ground as W
import m_ground_rebuild_w as RB
PAINT = {"crosswalk", "ped_crossing", "marking", "lane_marking"}
BASE = {"road", "sidewalk", "terrain", "curb", "parking", "carpark", "drivable_area", "lane", "ground", "grass", "walkway", "path"}
ROADC = {"road", "parking", "carpark", "drivable_area", "lane"}
BELOW = 0.005; ABOVE = 0.03; STEP = 0.25; INSET = 0.03
key, path = sys.argv[1:3]
S = json.load(open(path))
flat = lambda o: o.get('kind') == 'stuff' and o.get('poly') is not None and not o.get('height')
tris, planes, cats = [], [], []
for o in S['objects']:
    if flat(o) and str(o.get('category', '')).lower() in BASE:
        P = RB.poly3(o)
        if P.ndim != 2 or len(P) < 3:
            continue
        for t in W.earclip(P[:, :2])[0]:
            T = P[list(t)]
            if Polygon(T[:, :2]).area < 1e-8:
                continue
            try:
                c = np.linalg.solve(np.c_[T[:, :2], np.ones(3)], T[:, 2])
            except np.linalg.LinAlgError:
                continue
            tris.append(Polygon(T[:, :2])); planes.append(c); cats.append(str(o.get('category', '')).lower())
tree = STRtree(tris); planes = np.array(planes)
nb = nbr = nbn = nh = n = nb20 = nf20 = 0; ids_b = []; ids_n = []; worst = 0.0
for o in S['objects']:
    if not (flat(o) and str(o.get('category', '')).lower() in PAINT):
        continue
    P = RB.poly3(o)
    if P.ndim != 2 or len(P) < 3:
        continue
    g = Polygon(P[:, :2]).buffer(0); gi = g.buffer(-INSET)
    if gi.is_empty:
        continue
    n += 1
    x0, y0, x1, y1 = gi.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1e-9, STEP), np.arange(y0, y1 + 1e-9, STEP))
    pts = np.c_[gx.ravel(), gy.ravel()]
    pts = pts[shapely.contains_xy(gi, pts[:, 0], pts[:, 1])] if len(pts) else pts
    ring = [np.asarray(q.exterior.coords) for q in RB.polys(gi, 0)]
    pts = np.vstack([pts] + [r[:, :2] for r in ring]) if ring else pts
    if not len(pts):
        continue
    zp = RB.zfun_orig(P)(pts)
    zg = np.full(len(pts), -np.inf); cg = [''] * len(pts)
    pq = shapely.points(pts)
    a, b = tree.query(pq, predicate='intersects')
    for i, j in zip(a, b):
        z = planes[j] @ [pts[i, 0], pts[i, 1], 1.0]
        if z > zg[i]:
            zg[i] = z; cg[i] = cats[j]
    ok = np.isfinite(zg)
    if not ok.any():
        continue
    d = zp - zg
    if (ok & (d < -0.01)).sum() > 0.2 * ok.sum():
        nb20 += 1                                    # DS metric: > 20 % of the paint area more than 1 cm under the street
    if (ok & (d > ABOVE)).sum() > 0.2 * ok.sum():
        nf20 += 1                                    # floating: > 20 % more than 3 cm over it
    bad = ok & (d < -BELOW)
    if bad.any():
        nb += 1; worst = min(worst, float(d[bad].min()))
        if any(cg[i] not in ROADC for i in np.flatnonzero(bad)):
            nbn += 1; ids_n.append(o['id'])
        else:
            nbr += 1; ids_b.append(o['id'])
    elif (ok & (d > ABOVE)).any():
        nh += 1
print(json.dumps(dict(key=key, n_paint=n, buried20=nb20, float20=nf20, n_buried=nb, buried_under_road=nbr, buried_under_nonroad=nbn, n_high=nh, worst_below=round(worst, 3),
                      ids_road=ids_b[:8], ids_nonroad=ids_n[:8])))
