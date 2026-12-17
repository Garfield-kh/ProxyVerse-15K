"""scene_metrics: numbers gate_a9 cannot see.  road_m2, sidewalk_m2, marks, bld_ent, bld_parts, bld_blocks (footprint union pieces), bld_small (blocks < SMALL m2), bld_m2, road polygon (for IoU)."""
import json, numpy as np
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union
from shapely import affinity
SMALL = 25.0
BLD = {"building", "house"}
def _poly(x):
    return Polygon(np.array(x["poly"], float)[:, :2]).buffer(0)
def _prim_fp(p, o):
    """footprint of a part: box with center/size/R or T; returns shapely or None"""
    try:
        if "poly" in p and len(p["poly"]) >= 3: return _poly(p)
        c = p.get("center") or p.get("t") or p.get("position"); s = p.get("size") or p.get("scale") or p.get("extent")
        if c is None or s is None: return None
        R = np.array(p.get("R") or p.get("rot") or p.get("rotation") or np.eye(3), float)
        if R.shape != (3, 3): return None
        h = np.array(s, float) / 2.0
        pts = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append(np.array(c, float)[:2] + (R @ (h * [sx, sy, sz]))[:2])
        from shapely.geometry import MultiPoint
        return MultiPoint(pts).convex_hull
    except Exception:
        return None
def _obj_fp(o):
    out = []
    ps = o.get("parts") or []
    for p in ps:
        g = _prim_fp(p, o)
        if g is not None and g.area > 0: out.append(g)
    if not out:
        if len(o.get("poly") or []) >= 3: out.append(_poly(o))
        else:
            g = _prim_fp(o, o)
            if g is not None and g.area > 0: out.append(g)
    return out
def road_poly(S):
    g = [_poly(x) for x in S["objects"] if x.get("category") == "road" and x.get("kind") == "stuff" and len(x.get("poly") or []) >= 3]
    return unary_union(g) if g else Polygon()
def metrics(S):
    side = [_poly(x) for x in S["objects"] if x.get("category") == "sidewalk" and len(x.get("poly") or []) >= 3]
    marks = sum(1 for x in S["objects"] if x.get("category") == "marking")
    fps = []; parts = 0; ent = 0
    for o in S["objects"]:
        if str(o.get("category")) in BLD:
            ent += 1; f = _obj_fp(o); parts += max(len(o.get("parts") or []), 1); fps += f
    U = unary_union(fps) if fps else Polygon()
    blocks = list(U.geoms) if U.geom_type == "MultiPolygon" else ([U] if not U.is_empty else [])
    r = road_poly(S)
    return dict(road_m2=round(r.area, 1), side_m2=round(unary_union(side).area, 1) if side else 0.0, marks=marks, bld_ent=ent, bld_parts=parts, bld_blocks=len(blocks),
                bld_small=sum(1 for b in blocks if b.area < SMALL), bld_m2=round(U.area, 1)), r
def iou(a, b):
    return round(a.intersection(b).area / max(a.union(b).area, 1.0), 4)
