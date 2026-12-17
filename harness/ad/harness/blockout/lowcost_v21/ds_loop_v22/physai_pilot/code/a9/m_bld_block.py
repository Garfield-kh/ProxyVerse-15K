

import argparse, json, os, sys
import numpy as np
from shapely.geometry import Polygon, LineString, MultiPolygon, box
from shapely.ops import unary_union
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/gate9b"))
import scene_metrics as SM
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--gap", type=float, default=2.5); ap.add_argument("--min_members", type=int, default=2); ap.add_argument("--road_buf", type=float, default=0.5); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
S = json.load(open(a.inp)); O = S["objects"]
def zr(o):
    if "poly" in o and len(o["poly"]) >= 3:
        z = float(np.min(np.array(o["poly"], float)[:, 2])); return z, z + float(o.get("height") or 0)
    lo, hi = [], []
    for p in o.get("parts") or o.get("boxes") or []:
        if "center" not in p or "size" not in p: continue
        c = np.array(p["center"], float); h = np.array(p["size"], float) / 2; R = np.array(p.get("R", np.eye(3)), float)
        zs = [(c + R @ (h * np.array([x, y, zz])))[2] for x in (-1, 1) for y in (-1, 1) for zz in (-1, 1)]; lo.append(min(zs)); hi.append(max(zs))
    return (min(lo), max(hi)) if lo else (None, None)
B = []
for i, o in enumerate(O):
    if str(o.get("category")) in SM.BLD:
        f = SM._obj_fp(o); z0, z1 = zr(o)
        if f and z0 is not None: B.append(dict(i=i, g=unary_union(f), z0=z0, z1=z1))
road = SM.road_poly(S).buffer(a.road_buf)
cams = np.array([np.array(c["c2w"])[:3, 3] for c in (S.get("cameras") or S.get("frames") or []) if "c2w" in c], float); corr = LineString(cams[:, :2]).buffer(2.5)
dyn = []
for o in O:
    c = str(o.get("category") or "")
    if c in SM.BLD or o.get("kind") == "stuff": continue
    if any(x in c for x in ("car", "truck", "bus", "vehicle", "person", "pedestrian", "rider", "van")):
        for b in (o.get("boxes") or [])[:50]:
            if "center" in b and "size" in b: dyn.append(box(b["center"][0] - b["size"][0] / 2, b["center"][1] - b["size"][1] / 2, b["center"][0] + b["size"][0] / 2, b["center"][1] + b["size"][1] / 2))
forb = unary_union([road, corr] + dyn)
U = unary_union([b["g"].buffer(a.gap) for b in B]) if B else Polygon()
blocks = list(U.geoms) if U.geom_type == "MultiPolygon" else [U]
used = set(); new = []; rep = dict(blocks=0, members=0, kept_single=0)
for k, bl in enumerate(blocks):
    mem = [b for b in B if b["g"].buffer(a.gap).intersects(bl) and b["g"].buffer(a.gap).representative_point().within(bl)]
    if len(mem) < a.min_members: rep["kept_single"] += len(mem); continue
    g = Polygon(unary_union([m["g"] for m in mem]).buffer(a.gap).buffer(-a.gap).convex_hull.exterior) if False else unary_union([m["g"] for m in mem]).buffer(a.gap).buffer(-a.gap)
    g = g.difference(forb)
    parts = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
    w = np.array([m["g"].area for m in mem]); tops = np.array([m["z1"] for m in mem]); or_ = np.argsort(tops); z1 = float(tops[or_][np.searchsorted(np.cumsum(w[or_]), w.sum() / 2)]); z0 = float(min(m["z0"] for m in mem))
    if z1 - z0 < 2: continue
    wrote = 0
    for pg in parts:
        if pg.is_empty or pg.area < 25: continue
        ext = Polygon(pg.exterior).simplify(0.5)
        if ext.is_empty or ext.geom_type != "Polygon" or len(ext.exterior.coords) < 4: continue
        new.append(dict(id=f"bld_block_{k:03d}_{wrote}", category="building", kind="stuff", poly=[[float(x), float(y), z0] for x, y in list(ext.exterior.coords)[:-1]], height=z1 - z0, thickness=0.1,
                        provenance={"geometry": "m_bld_block closing of measured members", "members": [str(O[m["i"]].get("id")) for m in mem][:40]})); wrote += 1
    if wrote:
        used |= {m["i"] for m in mem}; rep["blocks"] += wrote; rep["members"] += len(mem)
S["objects"] = [o for i, o in enumerate(O) if i not in used] + new
json.dump(S, open(a.out + "/scene.json", "w")); A, _ = SM.metrics(json.load(open(a.inp))); C, _ = SM.metrics(S); print(dict(module="m_bld_block", **rep, before=A, after=C))
