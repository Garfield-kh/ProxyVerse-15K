#!/usr/bin/env python
"""det_rb.py (BLD-REBUILD, eval side): building shape detectors, any scene (gold / DS) -> counts.
  SLIVER_FACADE : cluster of >= 3 thin building (or wall > 6 m) slabs (plan depth < 2 m, length >= 3 m, height >= 3 m) within 60 m of the camera path,
                  near-parallel (< 15 deg), normal offset < 6 m, along-axis gap < 6 m (staggered parallel slabs instead of one block).
  JAGGED_ROOF   : group of touching building parts (footprints within 0.3 m) with >= 3 distinct top levels (> 1.5 m apart) (saw-tooth top).
  ROOF_TYPE     : pitched roofs = canopy / roof entities with a sloped 3D poly (z range >= 0.5 m) or sloped parts; counted as planes and hosts.
usage: det_rb.py SCENE [CAM_SCENE]  -> json line"""
import sys, json, math
import numpy as np
from shapely.geometry import Polygon, LineString, MultiPoint
from shapely.ops import unary_union

BLD = ('building', 'house', 'facade', 'wall')


def prims(o):
    out = []
    if o.get('poly') and len(o['poly']) >= 3 and (o.get('height') or 0) > 0:
        P = np.asarray(o['poly'], float)
        try:
            fp = Polygon(P[:, :2]).buffer(0)
            out.append((fp, float(P[:, 2].min()), float(P[:, 2].min() + o['height'])))
        except Exception: pass
    for p in (o.get('parts') or []):
        if 'center' not in p or 'size' not in p or p.get('shape', 'box') not in ('box', None): continue
        c = np.asarray(p['center'], float); s = np.abs(np.asarray(p['size'], float)); R = np.asarray(p.get('R', np.eye(3)), float)
        h = s / 2; cs = np.array([[a, b, 0] for a in (-h[0], h[0]) for b in (-h[1], h[1])]) @ R.T + c
        fp = MultiPoint([tuple(x[:2]) for x in cs]).convex_hull
        if fp.area > 0.01: out.append((fp, float(c[2] - h[2]), float(c[2] + h[2])))
    return out


def obb(fp):
    xy = np.asarray(fp.minimum_rotated_rectangle.exterior.coords)[:4]
    e0, e1 = xy[1] - xy[0], xy[2] - xy[1]
    u = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1; u = u / max(np.linalg.norm(u), 1e-9); n = np.array([-u[1], u[0]])
    pu, pn = xy @ u, xy @ n
    return u, n, (pu.min(), pu.max()), (pn.min(), pn.max())


def run(S, cams):
    path = LineString(cams) if len(cams) >= 2 else None
    bp = []
    for o in S['objects']:
        c = str(o.get('category', '')).lower()
        if c not in BLD or str(o.get('kind', '')).lower() in ('dynamic', 'human'): continue
        for fp, z0, z1 in prims(o):
            bp.append((str(o.get('id')), c, fp, z0, z1))
    # SLIVER_FACADE
    thin = []
    for oid, c, fp, z0, z1 in bp:
        if c == 'wall' and z1 - z0 <= 6.0: continue          # garden / boundary walls are thin by design (gold too); tall walls count
        u, n, ur, nr = obb(fp); L = ur[1] - ur[0]; Dp = nr[1] - nr[0]
        if Dp < 2.0 and L >= 3.0 and z1 - z0 >= 3.0 and (path is None or fp.distance(path) <= 60.0):
            thin.append((oid, u, n, ur, nr, np.asarray(fp.centroid.coords[0])))
    par = list(range(len(thin)))
    def f(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(len(thin)):
        for j in range(i + 1, len(thin)):
            _, ui, ni, uri, nri, ci = thin[i]; _, uj, nj, urj, nrj, cj = thin[j]
            a = math.degrees(math.acos(min(1.0, abs(float(ui @ uj)))))
            if a > 15: continue
            if abs(float((cj - ci) @ ni)) > 6.0: continue
            pj = np.array([urj[0], urj[1]]) * float(uj @ ui) + float((uj * 0) @ ui)
            qa = sorted([cj @ ui - (urj[1] - urj[0]) / 2, cj @ ui + (urj[1] - urj[0]) / 2]); qb = [ci @ ui - (uri[1] - uri[0]) / 2, ci @ ui + (uri[1] - uri[0]) / 2]
            gap = max(qa[0] - qb[1], qb[0] - qa[1])
            if gap > 6.0: continue
            par[f(i)] = f(j)
    cl = {}
    for i in range(len(thin)): cl.setdefault(f(i), []).append(thin[i][0])
    sliver = [v for v in cl.values() if len(v) >= 3]
    # JAGGED_ROOF
    bb = [(fp, z1) for _, c, fp, z0, z1 in bp if c != 'wall' and z1 - z0 >= 3.0]
    par = list(range(len(bb)))
    from shapely.strtree import STRtree
    if bb:
        T = STRtree([b[0].buffer(0.3) for b in bb])
        for i, (fp, _) in enumerate(bb):
            for j in T.query(fp.buffer(0.3)):
                j = int(j)
                if j > i and fp.buffer(0.3).intersects(bb[j][0]): par[f(i)] = f(j)
    gr = {}
    for i in range(len(bb)): gr.setdefault(f(i), []).append(bb[i][1])
    jag = 0
    for tops in gr.values():
        if len(tops) < 3: continue
        t = sorted(tops); lv = 1
        for a, b in zip(t[:-1], t[1:]):
            if b - a > 1.5: lv += 1
        if lv >= 3: jag += 1
    # ROOF_TYPE
    planes = 0; hosts = set()
    for o in S['objects']:
        c = str(o.get('category', '')).lower(); oid = str(o.get('id', ''))
        if c not in ('canopy', 'roof') and 'roof' not in oid: continue
        sl = False
        if o.get('poly') and len(o['poly']) >= 3:
            P = np.asarray(o['poly'], float)
            if P.shape[1] >= 3 and P[:, 2].max() - P[:, 2].min() >= 0.5 and ('roof' in oid or not (o.get('height') or 0)): sl = True
        for p in (o.get('parts') or []):
            R = np.asarray(p.get('R', np.eye(3)), float)
            if 'roof' in (oid + str(p.get('role', ''))) and abs(R[2, 2]) < 0.97: sl = True
        if sl:
            planes += 1; hosts.add(oid.split('_roof')[0])
    return dict(SLIVER_FACADE=len(sliver), sliver_slabs=sum(len(v) for v in sliver), JAGGED_ROOF=jag, ROOF_PLANES=planes, ROOF_HOSTS=len(hosts),
                n_bld_prims=len(bp))


if __name__ == '__main__':
    S = json.load(open(sys.argv[1]))
    C = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else S
    cams = np.array([np.asarray(f['c2w'], float)[:2, 3] for f in C.get('frames', [])]) if C.get('frames') else np.zeros((0, 2))
    print(json.dumps(run(S, cams)))
