#!/usr/bin/env python
"""GATENET fpcov.py: building footprint coverage on DS evidence only = public footprints (Waymo Overture g4/bldb/wgeo, nuScenes OSM
via houselib.map_fps -- the same inputs BLD_RB2 / fpzone_gt2 use) that LiDAR saw (>= NMIN building LiDAR points of gate_ds mat_fp inside),
area-covered by the scene's buildings (parts/boxes rectangles or poly, buffered MARGIN).  Never gold scene data as input.
  python fpcov.py KEY SCENE [SCENE ...] -> json {scene: {fpcov, n_fp, area_fp}}  (fpcov None + LOUD when no public footprint is available)"""
import sys, os, json
import numpy as np
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22'); G = f"{D}/g4/gate_ds"
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3')); sys.path.insert(0, f"{D}/g4/house")
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely import prepared
MARGIN, NMIN = 1.0, 20


def L(v):
    if isinstance(v, str):
        try: return json.loads(v.replace("'", '"'))
        except Exception: return None
    return v


def bld_polys(scene):
    out = []
    for o in scene['objects']:
        if o.get('category') != 'building': continue
        ps = None
        for f in ('parts', 'boxes'):
            v = L(o.get(f))
            if v: ps = [p for p in v if p.get('center') and p.get('size')]
            if ps: break
        if ps:
            for p in ps:
                c = np.asarray(p['center'], float); s = np.asarray(p['size'], float); R = np.asarray(p.get('R') or np.eye(3), float)
                cr = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * s[:2] / 2
                out.append(Polygon(c[:2] + cr @ R[:2, :2].T).buffer(0))
        elif o.get('poly'):
            q = L(o['poly'])
            if q and len(q) >= 3: out.append(Polygon(np.asarray(q, float)[:, :2]).buffer(0))
    return out


def public_fps(K, M):
    S = json.load(open(f"{M}/start/scene.json"))
    if K.startswith("waymo"):
        f = f"{D}/g4/bldb/wgeo/{K}.json"
        if not os.path.exists(f): return None, f'no wgeo {f}'
        return [g for g in (Polygon(p).buffer(0) for p in (json.load(open(f)).get("polys") or []) if len(p) >= 3) if g.area > 4], 'wgeo'
    import houselib as B2
    Ld, GR, SC, E = B2.analyse(S, K)
    return list(B2.map_fps(SC, K)), 'osm'


if __name__ == '__main__':
    K = sys.argv[1]; M = f"{G}/mat_fp/{K}/mat"
    fps, src = public_fps(K, M)
    res = {}
    if not fps:
        for sc in sys.argv[2:]: res[sc] = dict(fpcov=None, LOUD=f'no public footprints ({src})')
        print(json.dumps(res)); sys.exit()
    P = np.load(f"{M}/data/bld_pts.npy")[:, :2].astype(float)
    seen = []
    for g in fps:
        lo, hi = np.array(g.bounds[:2]), np.array(g.bounds[2:])
        m = (P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1])
        if m.sum() < NMIN: continue
        pg = prepared.prep(g.buffer(0.5))
        if sum(1 for x in P[m][:2000] if pg.contains(Point(x))) >= NMIN: seen.append(g)
    U = unary_union(seen) if seen else None; A = U.area if U is not None else 0.0
    for sc in sys.argv[2:]:
        if not seen: res[sc] = dict(fpcov=None, LOUD=f'no LiDAR-seen public footprint ({src}, n={len(fps)})'); continue
        B = unary_union([b.buffer(MARGIN) for b in bld_polys(json.load(open(sc)))] or [Polygon()])
        res[sc] = dict(fpcov=round(U.intersection(B).area / A, 4), n_fp=len(seen), area_fp=round(A, 1), src=src)
    print(json.dumps(res))
