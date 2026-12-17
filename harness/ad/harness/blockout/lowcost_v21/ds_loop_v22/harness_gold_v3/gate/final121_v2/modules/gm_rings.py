"""gm_rings (gold merge line,, D44 regression of D73): rings that cover a cut ground piece EXACTLY.
Cut pieces (difference with the street slabs, lattice clipping) often fail W.valid_ring after 0.1 mm rounding (pinch points, collinear
runs) and were silently DROPPED -> real holes (1003: 48 dropped pieces = 12 holes of 1-3 m2 where the sky shows through).
cover_rings(q, zf): each simple piece that passes W.valid_ring as it is; otherwise (or with islands) its constrained Delaunay triangles
(shapely 2.x), each through W.valid_ring; z of every vertex from zf(xy).  The union of the returned rings = q (minus < 1e-4 m2 slivers)."""
import numpy as np
import shapely
import _w1_ground as W


def _polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [x for x in getattr(g, "geoms", []) for x in _polys(x)]


def ring_ok(pl, q, tol=0.01):
    """W.valid_ring drops near-duplicate / collinear vertices against the ORIGINAL neighbours, which can return a valid but different
    (smaller) polygon (1003 f16a_135_-173: 1.6 m2 piece -> 0.2 m2 strip).  Accept only when the area matches the piece."""
    from shapely.geometry import Polygon
    if pl is None:
        return False
    a = Polygon([p[:2] for p in pl]).area
    return abs(a - q.area) <= max(tol * q.area, 2e-3)


def cover_rings(q, zf, amin=1e-3):
    out = []; ntri = 0
    for p in _polys(q if q.is_valid else shapely.make_valid(q)):
        if p.area < amin:
            continue
        if not len(p.interiors):
            xy = W.ring_xy(p); pl = W.valid_ring(xy, zf(np.asarray(xy, float)))
            if ring_ok(pl, p):
                out.append(pl); continue
        for t in _polys(shapely.constrained_delaunay_triangles(p)):
            if t.area < 1e-4:
                continue
            xy = W.ring_xy(t); pl = W.valid_ring(xy, zf(np.asarray(xy, float)))
            if ring_ok(pl, t):
                out.append(pl); ntri += 1
    return out, ntri
