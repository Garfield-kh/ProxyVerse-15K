"""bldshape_lib_v2 (FREEZE6-3) = bldshape_lib + degenerate footprints (line / point / < 1 m2) -> metrics None (never raises).
bldshape_lib (FREEZE6-3): building footprint shape (OBB long L / short W of the footprint) + LiDAR facade support
   cov = share of 2 m bins along the long axis that hold >= NB camera-agreed structure returns (SemPts.Xb, sem building/wall,
   sem_frac >= 0.6) inside footprint+2 m between base+1 m and top+2 m. Sensor/scene only, never reads gold."""
import math, numpy as np, shapely
from shapely.geometry import Polygon, MultiPoint
BIN, NB = 2.0, 3

def footprint(o):
    """(polygon, zbase, top) from poly prism or box parts"""
    if o.get('poly') and len(o['poly']) >= 3:
        P = np.asarray(o['poly'], float); zb = float(np.min(P[:, 2])) if P.shape[1] > 2 else 0.0
        return Polygon(P[:, :2]).buffer(0), zb, zb + float(o.get('height') or 0)
    pts = []; z0 = []; z1 = []
    for b in (o.get('parts') or o.get('boxes') or []):
        if 'size' not in b or 'center' not in b: continue
        c = np.asarray(b['center'], float); s = np.abs(np.asarray(b['size'], float)); R = np.asarray(b.get('R', np.eye(3)), float)
        for sx in (-.5, .5):
            for sy in (-.5, .5): pts.append(c[:2] + R[:2, :2] @ np.array([sx * s[0], sy * s[1]]))
        z0.append(c[2] - s[2] / 2); z1.append(c[2] + s[2] / 2)
    if not pts: return None, 0.0, 0.0
    return MultiPoint([tuple(p) for p in pts]).convex_hull, min(z0), max(z1)

def obb(poly):
    r = poly.minimum_rotated_rectangle
    if r.geom_type != 'Polygon': return 0.0, 0.0, np.array([1.0, 0.0])
    xy = np.asarray(r.exterior.coords)[:-1]
    if len(xy) < 4: return 0.0, 0.0, np.array([1.0, 0.0])
    e1 = xy[1] - xy[0]; e2 = xy[2] - xy[1]; l1 = float(np.hypot(*e1)); l2 = float(np.hypot(*e2))
    return (l1, l2, e1 / max(l1, 1e-6)) if l1 >= l2 else (l2, l1, e2 / max(l2, 1e-6))

def cams_of(scene):
    F = scene.get('frames') or []
    return np.array([np.asarray(f['c2w'], float)[:2, 3] for f in F if 'c2w' in f]) if F else np.zeros((0, 2))

def metrics(o, SP, cams=None):
    try:
        fp, zb, top = footprint(o)
    except Exception:
        return None
    if fp is None or fp.is_empty or fp.geom_type not in ('Polygon', 'MultiPolygon') or fp.area < 1.0: return None
    L, W, u = obb(fp)
    if L <= 0: return None
    Y = SP.b(fp.buffer(2.0), min(zb, top - 3.0) + 1.0, top + 2.0)
    if len(Y):
        pu = Y[:, :2] @ u; c = np.asarray(fp.centroid.coords[0]) @ u
        nb = max(1, int(math.ceil(L / BIN))); h, _ = np.histogram(pu - c, bins=nb, range=(-L / 2 - 1, L / 2 + 1))
        cov = float((h >= NB).mean())
    else: cov = 0.0
    dp = float(np.min(shapely.distance(fp, shapely.points(cams)))) if cams is not None and len(cams) else -1.0
    return dict(dpath=round(dp, 1), L=round(L, 1), W=round(W, 1), AR=round(L / max(W, 0.1), 2), H=round(top - zb, 1), area=round(fp.area, 1), n=int(len(Y)), cov=round(cov, 3))
