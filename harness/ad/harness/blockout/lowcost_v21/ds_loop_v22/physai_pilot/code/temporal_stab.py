#!/usr/bin/env python
"""Temporal stability of the dynamic objects of a scene (same method for A / B0 / B1).
  python temporal_stab.py SCENE.json [--out x.json]
- float/sink: per box (frame >= 0) of dynamic car/vehicle/truck/bus/person/cyclist..., bottom z = lowest box corner z; ground z = the
  scene's own ground layer (stuff objects with a poly: road/terrain/curb/ground/sidewalk/...; top surface = IDW of the containing poly's
  vertices, highest containing poly), NOT LiDAR. Frame share with bottom - ground > 0.3 m (float) / < -0.3 m (sink); boxes with no
  ground under them counted separately (no_ground).
- jitter: per track 2nd difference of centre (m) and heading (deg) over consecutive frames; median and p95 over all tracks.
- id_jump: a track ends at frame f and another track of the same class group starts within f+1..f+3 within 2 m of the end point.
- flicker: gaps of 1-3 frames inside one track."""
import json, sys, re, numpy as np
from shapely.geometry import Polygon, Point
from shapely.strtree import STRtree
DYN = re.compile(r"car|vehicle|truck|bus|van|trailer|person|pedestrian|cyclist|bicycl|motor|rider", re.I)
GND = re.compile(r"road|terrain|curb|ground|sidewalk|drivable|parking|carpark|crosswalk|lane|grass", re.I)
def grp(c): return "ped" if re.search(r"person|pedestrian", c, re.I) else ("cyc" if re.search(r"cycl|bicyc|motor|rider", c, re.I) else "veh")
p = sys.argv[1]; out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
S = json.load(open(p)); objs = S.get("objects") or []
polys, pz = [], []
for o in objs:
    if o.get("kind") == "dynamic" or not o.get("poly") or not GND.search(str(o.get("category", ""))): continue
    P = np.asarray(o["poly"], float)
    if len(P) < 3: continue
    pg = Polygon(P[:, :2])
    if not pg.is_valid: pg = pg.buffer(0)
    if pg.is_empty: continue
    polys.append(pg); pz.append(P)
tree = STRtree(polys) if polys else None
def gz(x, y):
    if tree is None: return None
    pt = Point(x, y); best = None
    for i in tree.query(pt):
        i = int(i)
        if not polys[i].contains(pt): continue
        P = pz[i]; d = np.hypot(P[:, 0] - x, P[:, 1] - y) + 1e-3; z = float((P[:, 2] / d).sum() / (1 / d).sum())
        best = z if best is None else max(best, z)
    return best
tracks = []
for o in objs:
    if o.get("kind") != "dynamic" or not DYN.search(str(o.get("category", ""))): continue
    B = sorted([b for b in (o.get("boxes") or []) if isinstance(b.get("frame"), int) and b["frame"] >= 0], key=lambda b: b["frame"])
    if B: tracks.append((str(o.get("id")), grp(str(o.get("category"))), B))
nb = nf = ns = nng = 0; per_track = []
d2c, d2h = [], []; flick = 0
for tid, g, B in tracks:
    tf = ts = tn = 0
    for b in B:
        c = np.asarray(b["center"], float); sz = np.asarray(b["size"], float); R = np.asarray(b.get("R", np.eye(3)), float)
        corners = np.array([[sx, sy, sz_] for sx in (-.5, .5) for sy in (-.5, .5) for sz_ in (-.5, .5)]) * sz
        bot = float((corners @ R.T + c)[:, 2].min()); z = gz(c[0], c[1]); nb += 1
        if z is None: nng += 1; tn += 1; continue
        if bot - z > 0.3: nf += 1; tf += 1
        elif bot - z < -0.3: ns += 1; ts += 1
    per_track.append(dict(id=tid, n=len(B), float=tf, sink=ts, no_ground=tn))
    fr = np.array([b["frame"] for b in B]); C = np.array([b["center"] for b in B], float)
    H = np.degrees(np.unwrap(np.array([np.arctan2(np.asarray(b.get("R", np.eye(3)))[1][0], np.asarray(b.get("R", np.eye(3)))[0][0]) for b in B])))
    gaps = np.diff(fr); flick += int(((gaps >= 2) & (gaps <= 4)).sum())
    for i in range(1, len(B) - 1):
        if fr[i] - fr[i - 1] == 1 and fr[i + 1] - fr[i] == 1:
            d2c.append(float(np.linalg.norm(C[i + 1] - 2 * C[i] + C[i - 1]))); d2h.append(float(abs(H[i + 1] - 2 * H[i] + H[i - 1])))
idj = 0
for tid, g, B in tracks:
    e = B[-1]
    for tid2, g2, B2 in tracks:
        if tid2 == tid or g2 != g: continue
        s = B2[0]
        if 1 <= s["frame"] - e["frame"] <= 3 and np.linalg.norm(np.asarray(s["center"][:2]) - np.asarray(e["center"][:2])) < 2.0: idj += 1
q = lambda a, x: round(float(np.percentile(a, x)), 4) if a else None
nv = max(nb - nng, 1)
res = dict(scene=p, n_tracks=len(tracks), n_boxes=nb, no_ground=nng, float_frac=round(nf / nv, 4), sink_frac=round(ns / nv, 4),
           tracks_with_float=sum(1 for t in per_track if t["float"]), tracks_with_sink=sum(1 for t in per_track if t["sink"]),
           jitter_pos_med=q(d2c, 50), jitter_pos_p95=q(d2c, 95), jitter_yaw_med=q(d2h, 50), jitter_yaw_p95=q(d2h, 95), id_jump=idj, flicker=flick,
           dyn_fingerprint=__import__("hashlib").md5(json.dumps([(t, [(b["frame"], [round(v, 3) for v in b["center"]]) for b in B]) for t, g, B in tracks]).encode()).hexdigest()[:10])
print(json.dumps(res))
if out: json.dump(dict(res, per_track=per_track), open(out, "w"), indent=1)
