#!/usr/bin/env python
"""paint_chk (GR3, detector only, generic): road paint (crosswalk / marking / lane_marking / ped_crossing caps) vs the rendered
ground top under it.  Every paint cap is sampled at its vertices and on a 0.5 m interior grid; at each sample the paint top (renderer
ear-clip triangulation of the cap) is compared with the highest non-paint ground cap top there (same triangulation).
  BURIED  paint top < ground top - BURY_TOL  (hidden / z-fighting under the road)
  FLOAT   paint top > ground top + FLOAT_TOL (3 cm, hovering paint; also an EDGE_POKE risk)
Also: paint area lost vs a reference scene (union area of paint caps in ref minus in scene, inside the scene's paint-free areas).
  python paint_chk.py SCENE [REF_SCENE]  -> one JSON line
"""
import os
import json, sys
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely import STRtree
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'))
import m_ground_rebuild_ds as RB   # G14-gr13: same zfun_orig helper

PAINT = {"crosswalk", "ped_crossing", "marking", "lane_marking"}
BASE = {"road", "sidewalk", "terrain", "curb", "parking", "carpark", "drivable_area", "lane", "ground", "grass", "walkway", "path"}
BURY_TOL = 0.003; FLOAT_TOL = 0.03; STEP = 0.5


def poly3(o):
    p = o.get('poly')
    return np.asarray(json.loads(p) if isinstance(p, str) else p, float)


def flat(o):
    return o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and len(poly3(o)) >= 3


def paint_union(s):
    return shapely.union_all([Polygon(poly3(o)[:, :2]).buffer(0) for o in s['objects'] if flat(o) and str(o.get('category', '')).lower() in PAINT])


def check(s):
    base = [o for o in s['objects'] if flat(o) and str(o.get('category', '')).lower() in BASE]
    BP = [poly3(o) for o in base]; BG = [Polygon(P[:, :2]).buffer(0) for P in BP]; tree = STRtree(BG); zfs = {}
    out = dict(n_paint=0, buried=[], floating=[])
    for o in s['objects']:
        if not (flat(o) and str(o.get('category', '')).lower() in PAINT):
            continue
        P = poly3(o); g = Polygon(P[:, :2]).buffer(0)
        if g.is_empty:
            continue
        out['n_paint'] += 1
        x0, y0, x1, y1 = g.bounds
        gx, gy = np.meshgrid(np.arange(x0 + STEP / 2, x1, STEP), np.arange(y0 + STEP / 2, y1, STEP))
        pts = np.c_[gx.ravel(), gy.ravel()]
        pts = pts[shapely.contains_xy(g, pts[:, 0], pts[:, 1])] if len(pts) else pts
        cen = np.asarray(g.representative_point().coords)
        pts = np.vstack([pts, cen]) if len(pts) else cen
        zp = RB.zfun_orig(P)(pts)
        zg = np.full(len(pts), -np.inf)
        for j in tree.query(g):
            m = shapely.contains_xy(BG[j], pts[:, 0], pts[:, 1])
            if m.any():
                if j not in zfs:
                    zfs[j] = RB.zfun_orig(BP[j])
                zg[m] = np.maximum(zg[m], zfs[j](pts[m]))
        ok = np.isfinite(zg) & np.isfinite(zp)
        if not ok.any():
            continue
        d = zp[ok] - zg[ok]
        nb, nf = int((d < -BURY_TOL).sum()), int((d > FLOAT_TOL).sum())
        if nb:
            out['buried'].append(dict(id=o.get('id'), n=nb, of=int(ok.sum()), min_dz=round(float(d.min()), 3)))
        if nf:
            out['floating'].append(dict(id=o.get('id'), n=nf, of=int(ok.sum()), max_dz=round(float(d.max()), 3)))
    out['n_buried'] = len(out['buried']); out['n_floating'] = len(out['floating'])
    out['buried_m2'] = round(sum(b['n'] for b in out['buried']) * STEP * STEP, 2)
    return out


if __name__ == '__main__':
    s = json.load(open(sys.argv[1])); r = check(s)
    if len(sys.argv) > 2:
        ref = json.load(open(sys.argv[2])); a, b = paint_union(ref), paint_union(s)
        r['paint_m2_ref'] = round(a.area, 1); r['paint_m2'] = round(b.area, 1); r['paint_lost_m2'] = round(a.difference(b).area, 2)
    r['buried'] = sorted(r['buried'], key=lambda x: -x['n'])[:10]; r['floating'] = sorted(r['floating'], key=lambda x: -x['n'])[:10]
    print(json.dumps(r))
