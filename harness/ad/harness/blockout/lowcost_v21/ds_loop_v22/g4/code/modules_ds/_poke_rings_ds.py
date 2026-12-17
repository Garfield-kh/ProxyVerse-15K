"""Accepted ring coverage helpers, with local DS geometry import."""
import numpy as np
import shapely
import _poke_geom_ds as W
def _polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == 'Polygon':
        return [g]
    return [x for x in getattr(g, 'geoms', []) for x in _polys(x)]

def ring_ok(pl, q, tol=0.01):
    from shapely.geometry import Polygon
    if pl is None:
        return False
    a = Polygon([p[:2] for p in pl]).area
    return abs(a - q.area) <= max(tol * q.area, 0.002)

def cover_rings(q, zf, amin=0.001):
    out = []
    ntri = 0
    for p in _polys(q if q.is_valid else shapely.make_valid(q)):
        if p.area < amin:
            continue
        if not len(p.interiors):
            xy = W.ring_xy(p)
            pl = W.valid_ring(xy, zf(np.asarray(xy, float)))
            if ring_ok(pl, p):
                out.append(pl)
                continue
        for t in _polys(shapely.constrained_delaunay_triangles(p)):
            if t.area < 0.0001:
                continue
            xy = W.ring_xy(t)
            pl = W.valid_ring(xy, zf(np.asarray(xy, float)))
            if ring_ok(pl, t):
                out.append(pl)
                ntri += 1
    return (out, ntri)
