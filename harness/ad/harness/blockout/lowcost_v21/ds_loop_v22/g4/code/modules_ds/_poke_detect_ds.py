"""Accepted EDGE_POKE detector; geometry only, all hits retained on request."""
import numpy as np
import _poke_geom_ds as W
STREET = {'road', 'sidewalk', 'curb', 'parking', 'carpark', 'lane', 'drivable_area', 'crosswalk', 'ped_crossing', 'walkway', 'path'}

AMIN = 0.05

DZ = 0.03

NMIN = 1

RES = 0.5

VIS_R = 60.0

def tri_z(P, tris, xy):
    z = np.full(len(xy), np.nan)
    for a, b, c in tris:
        A, B, C = (P[a], P[b], P[c])
        v0 = B[:2] - A[:2]
        v1 = C[:2] - A[:2]
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-12:
            continue
        d = xy - A[:2]
        u = (d[:, 0] * v1[1] - v1[0] * d[:, 1]) / den
        v = (v0[0] * d[:, 1] - d[:, 0] * v0[1]) / den
        m = (u >= -1e-06) & (v >= -1e-06) & (u + v <= 1 + 1e-06) & np.isnan(z)
        z[m] = A[2] + u[m] * (B[2] - A[2]) + v[m] * (C[2] - A[2])
    return z

def detect(S, keep=60):
    from shapely.geometry import Polygon, LineString
    from shapely import STRtree, points, contains_xy
    objs = [o for o in S['objects'] if W.is_ground(o) or (o.get('kind') == 'stuff' and 'poly' in o and (str(o.get('category', '')).lower() in STREET) and (not o.get('height')))]
    P = [W.poly3(o) for o in objs]
    G = []
    for p in P:
        g = Polygon(p[:, :2])
        G.append(g if g.is_valid else g.buffer(0))
    cam = LineString([(f['c2w'][0][3], f['c2w'][1][3]) for f in S['frames']]).buffer(VIS_R)
    tr = STRtree(G)
    street = [str(o.get('category', '')).lower() in STREET for o in objs]
    tris = {}

    def T(i):
        if i not in tris:
            xy = P[i][:, :2]
            t, _ = W.earclip(xy)
            tris[i] = t
        return tris[i]
    hits = []
    area = 0.0
    for b in range(len(objs)):
        if not street[b] or not G[b].intersects(cam):
            continue
        for a in tr.query(G[b], predicate='intersects'):
            if a == b or street[a]:
                continue
            ov = G[a].intersection(G[b])
            if ov.area < AMIN:
                continue
            x0, y0, x1, y1 = ov.bounds
            gx, gy = np.meshgrid(np.arange(x0 + RES / 2, x1, RES), np.arange(y0 + RES / 2, y1, RES))
            xy = np.c_[gx.ravel(), gy.ravel()]
            if not len(xy):
                xy = np.array([[ov.representative_point().x, ov.representative_point().y]])
            xy = xy[contains_xy(ov, xy[:, 0], xy[:, 1])]
            if not len(xy):
                continue
            za = tri_z(P[a], T(a), xy)
            zb = tri_z(P[b], T(b), xy)
            m = np.isfinite(za) & np.isfinite(zb) & (za > zb + DZ)
            if m.sum() >= NMIN:
                hits.append(dict(a=objs[a].get('id'), a_cat=objs[a].get('category'), b=objs[b].get('id'), b_cat=objs[b].get('category'), n=int(m.sum()), dz=round(float((za - zb)[m].max()), 2), at=[round(float(v), 1) for v in xy[m].mean(0)]))
                area += m.sum() * RES * RES
    slabs = sorted(set((h['a'] for h in hits)))
    return dict(EDGE_POKE=len(slabs), EDGE_POKE_PAIRS=len(hits), EDGE_POKE_AREA=round(area, 1), hits=sorted(hits, key=lambda h: -h['n'])[:keep] if keep else hits)
