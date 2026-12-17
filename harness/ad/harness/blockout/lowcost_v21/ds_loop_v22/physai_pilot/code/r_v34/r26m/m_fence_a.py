#!/usr/bin/env python3
"""m_fence_line.py --key --in --out: add fences on LiDAR line segments classified A/B/C by fence_ask.py (r_v34/r24/fence/K.json) using templates. Only add new objects, do not touch existing objects. Input is only LiDAR and photos.
Type: flash answer C = barrier (solid .35 thick). Answers A/B are set by height: LiDAR top <=1.15 m and answer A, or top <=1.0 -> guardrail (beam + one post every 4 m); otherwise -> fence (one post every 2.5 m + upper and lower rails). Height from LiDAR top, clamped to the type range.
Deduplicate: drop short segments that overlap >60% with already added segments within 1 m. Do not place sections <1.2 m from the trajectory. Each post gets height from the LiDAR ground; the beam follows terrain per section. Write fence_line_log.json."""
import argparse, json, os, sys
import numpy as np
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
sys.path.insert(0, PP + "/code/r_v34/fence"); import fence_lib as FL
from scipy.spatial import cKDTree
a = argparse.ArgumentParser(); a.add_argument("--key", required=True); a.add_argument("--in", dest="i", required=True); a.add_argument("--out", required=True); x = a.parse_args()
S = json.load(open(x.i)); K = x.key; C = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S["frames"]])
f_ = os.environ.get("ASKROOT", PP + "/r_v34/r26/ask") + f"/fence/{K}.json"; J = [r for r in (json.load(open(f_)) if os.path.exists(f_) else []) if r.get("v") in ("A", "B", "C") and r["len"] >= 4]
# v3: first remove the previous version; keep only lines >=8 m long and <=16 m from the trajectory
O0 = len(S["objects"]); S["objects"] = [o for o in S["objects"] if not str(o.get("id")).startswith(("r24_guardrail_", "r24_fence_", "r24_barrier_"))]; REM = O0 - len(S["objects"])
# r26: per-segment whitelist rules (input only LiDAR lines and flash answers). Lines <12 m have one view only, not enough evidence, do not place; segments with >=15 candidates of >=8 m are fragment-heavy, keep only >=15 m; one C and one B vote counts as B, do not lay a solid gray board
_tc = cKDTree(C[:, :2])
for r in J:
    if r["v"] == "C" and sum(q == "C" for q in r["ans"]) * 2 <= len(r["ans"]) and "B" in r["ans"]: r["v"] = "B"
FMIN = float(os.environ.get("FMIN") or (15 if sum(r["len"] >= 8 for r in J) >= 15 else 12))
J = [r for r in J if r["len"] >= FMIN and _tc.query((np.array(r["p0"]) + np.array(r["p1"])) / 2)[0] <= 16]
os.makedirs(x.out, exist_ok=True)
if not J:
    json.dump([], open(x.out + "/fence_line_log.json", "w")); print("FENCE_LINE 0 rem", REM)
    if REM: json.dump(S, open(x.out + "/scene.json", "w"))
    raise SystemExit
X, sem, cls = FL.load(K); gz = FL.ground(X, sem, cls, C); tc = cKDTree(C[:, :2])
from shapely.geometry import Polygon, LineString
from shapely.ops import unary_union
from shapely.prepared import prep
_rp = []
for o in S["objects"]:
    if str(o.get("category")).lower() == "road" and o.get("poly") and len(o["poly"]) >= 3:
        g_ = Polygon([(q[0], q[1]) for q in o["poly"]]); _rp.append(g_ if g_.is_valid else g_.buffer(0))
ROAD = prep(unary_union(_rp).buffer(-.25)) if _rp else None   # do not place segments pressed more than .25 m into the road surface (gate road_intrusion)
def Rot(d):
    d = d / np.linalg.norm(d); y = np.array([-d[1], d[0], 0.]); y /= np.linalg.norm(y) + 1e-9; z = np.cross(d, y); return np.c_[d, y, z].tolist()
def bar(p, q, w, h, rgb):
    v = q - p; return dict(shape="box", center=((p + q) / 2).tolist(), size=[float(np.linalg.norm(v)), w, h], R=Rot(v), rgb=rgb)
def post(p, h, w, rgb):
    return dict(shape="box", center=[float(p[0]), float(p[1]), float(p[2] + h / 2 - .1)], size=[w, w, h + .1], R=np.eye(3).tolist(), rgb=rgb)
GREY = [.6, .62, .64]; DARK = [.42, .44, .47]; CONC = [.55, .55, .53]
add = []; log = []; done = np.zeros((0, 2))
for r in sorted(J, key=lambda r: -r["len"]):
    a0, b0 = np.array(r["p0"]), np.array(r["p1"]); L = r["len"]; v = (b0 - a0) / max(np.linalg.norm(b0 - a0), 1e-6)
    samp = a0 + v * np.arange(0, L + .01, 1.)[:, None]
    if len(done) and (cKDTree(done).query(samp)[0] < 1.8).mean() > .5: log.append(dict(skip="dup", len=L)); continue
    top = r["top"]; vt = r["v"]
    if vt == "C": typ, h, st = "barrier", float(np.clip(top, .6, 1.1)), 3.
    elif top <= 1.0 or (vt == "A" and top <= 1.15): typ, h, st = "guardrail", float(np.clip(top, .6, .95)), 4.
    else: typ, h, st = "fence", float(np.clip(top, 1., 2.4)), 2.5
    n = max(int(round(L / st)), 1); t = np.linspace(0, L, n + 1); xy = a0 + v * t[:, None]; g = gz(xy); parts = []
    pts = np.c_[xy, g]; okp = tc.query(xy)[0] >= 1.2
    for i in range(n):
        if not (okp[i] and okp[i + 1]): continue
        p, q = pts[i], pts[i + 1]
        if abs(q[2] - p[2]) > 1.2: continue
        if ROAD is not None and ROAD.intersects(LineString([p[:2], q[:2]])): continue
        if typ == "barrier": parts.append(bar(p + [0, 0, h / 2], q + [0, 0, h / 2], .35, h, CONC))
        elif typ == "guardrail":
            parts.append(bar(p + [0, 0, h - .15], q + [0, 0, h - .15], .1, .3, GREY)); parts.append(post(p, h - .05, .12, GREY))
        else:
            parts.append(bar(p + [0, 0, h - .05], q + [0, 0, h - .05], .06, .07, DARK)); parts.append(bar(p + [0, 0, h * .45], q + [0, 0, h * .45], .06, .07, DARK)); parts.append(post(p, h, .08, DARK))
    if typ != "barrier" and parts and okp[n]: parts.append(post(pts[n], h - (.05 if typ == "guardrail" else 0), .12 if typ == "guardrail" else .08, GREY if typ == "guardrail" else DARK))
    if not parts: log.append(dict(skip="corridor", len=L)); continue
    c = pts.mean(0) + [0, 0, h / 2]
    add.append(dict(id=f"r24_{typ}_{len(add)}", category=typ, kind="static", parts=parts, boxes=[dict(frame=-1, center=c.tolist(), size=[L, .3, h], R=Rot(pts[-1] - pts[0] + [0, 0, 1e-6]))], provenance=dict(r24_fence_line=1, n=r["n"], v=vt, ans="".join(r["ans"]))))
    done = np.vstack([done, samp]); log.append(dict(typ=typ, len=L, h=round(h, 2), n=r["n"], v=vt, ans="".join(r["ans"]), p0=np.round(a0, 1).tolist(), f=r.get("fr_i", [])[:1]))
json.dump(log, open(x.out + "/fence_line_log.json", "w"), indent=0)
if add or REM:
    S["objects"] += add; json.dump(S, open(x.out + "/scene.json", "w"))
print("FENCE_LINE", len(add), round(sum(l.get("len", 0) for l in log if "typ" in l)))
