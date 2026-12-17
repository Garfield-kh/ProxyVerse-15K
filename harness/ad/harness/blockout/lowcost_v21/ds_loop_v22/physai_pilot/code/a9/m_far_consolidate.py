

import argparse, json, os, sys
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, LineString
from shapely.ops import unary_union
MOD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, MOD); sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/gm_360"))
import w2lib as W
import mat360
FAR, CAM_BUF, RAY_DEG = 10.0, 2.5, 15.0
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--gap", type=float, default=2.0); a = ap.parse_args()
S = json.load(open(a.inp)); d = np.load(mat360.sem_path(a.key, f"{W.STG}/{a.key}/materials/points_static_sem.npz")); kd = cKDTree(d["xyz"][:, :2])
cams = np.array([np.array(f["c2w"])[:3, 3] for f in S["frames"] if "c2w" in f])
road = unary_union([Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in S["objects"] if o.get("category") == "road" and len(o.get("poly") or []) >= 3])
block = unary_union([LineString(cams[:, :2]).buffer(CAM_BUF), road])
def corners(q):
    c = np.array(q["center"], float); s = np.array(q["size"], float); R = np.array(q.get("R", np.eye(3)), float)
    return np.array([c + R @ (s * np.array([x, y, z])) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
items = []; smear = set()
for oi, o in enumerate(S["objects"]):
    if o.get("category") not in ("building", "wall"): continue
    for qi, q in enumerate(o.get("parts") or []):
        if q.get("shape", "box") != "box" or "size" not in q: continue
        P = corners(q); c = P[:, :2].mean(0)
        if kd.query(c)[0] <= FAR: continue
        fp = Polygon(P[:, :2]).convex_hull; s = sorted(q["size"])

        Rq = np.array(q.get("R", np.eye(3)), float); sz = np.array(q["size"], float); hz = [k for k in range(3) if abs(Rq[2, k]) < 0.5]
        if len(hz) == 2:
            kl, ks = (hz[0], hz[1]) if sz[hz[0]] >= sz[hz[1]] else (hz[1], hz[0])
            ax = Rq[:2, kl] / (np.linalg.norm(Rq[:2, kl]) + 1e-9); pc = cams[np.argmin(np.linalg.norm(cams[:, :2] - c, axis=1)), :2]; ray = (c - pc) / (np.linalg.norm(c - pc) + 1e-9)
            if (sz[ks] < 1.0 or sz[kl] >= 4 * sz[ks]) and abs(ax @ ray) > np.cos(np.radians(RAY_DEG)):
                smear.add((oi, qi)); continue
        items.append(dict(oi=oi, qi=qi, fp=fp, z0=P[:, 2].min(), z1=P[:, 2].max(), area=s[1] * s[2]))
log = dict(module="m_far_consolidate", n_far=len(items) + len(smear), n_smear=len(smear), groups=[])
drop = set(smear); new = []
if items:
    U = unary_union([it["fp"].buffer(a.gap / 2) for it in items]); comps = list(getattr(U, "geoms", [U]))
    for gi, cp in enumerate(comps):
        mem = [it for it in items if it["fp"].intersects(cp)]
        if len(mem) < 2: continue
        fp = unary_union([it["fp"] for it in mem]).minimum_rotated_rectangle.difference(block)
        if fp.is_empty: continue
        fp = max(getattr(fp, "geoms", [fp]), key=lambda g: g.area).minimum_rotated_rectangle
        if fp.area < 1.0: continue
        X = np.array(fp.exterior.coords)[:4]; e0 = X[1] - X[0]; e1 = X[2] - X[1]; L0, L1 = np.linalg.norm(e0), np.linalg.norm(e1)
        u = e0 / L0; v = np.array([-u[1], u[0]]); c = X.mean(0)
        w = np.array([it["area"] for it in mem]); tops = np.array([it["z1"] for it in mem]); o_ = np.argsort(tops); cw = np.cumsum(w[o_]); top = float(tops[o_][np.searchsorted(cw, cw[-1] / 2)])
        base = float(np.median([it["z0"] for it in mem]))
        if top - base < 1.0: continue
        R = [[float(u[0]), float(v[0]), 0.0], [float(u[1]), float(v[1]), 0.0], [0.0, 0.0, 1.0]]
        part = dict(shape="box", center=[float(c[0]), float(c[1]), (base + top) / 2], size=[float(L0), float(L1), top - base], R=R)
        new.append(dict(id=f"farc_a9_{gi}", category="building", kind="static", parts=[part], boxes=[dict(frame=-1, center=part["center"], size=part["size"], R=R)],
                        provenance={"m_far_consolidate": f"{len(mem)} building/wall parts > {FAR} m from any LiDAR return merged into one box {L0:.1f} x {L1:.1f} x {top-base:.1f} m"}))
        drop |= {(it["oi"], it["qi"]) for it in mem}; log["groups"].append(dict(n=len(mem), size=[round(L0, 1), round(L1, 1), round(top - base, 1)]))
if drop:
    out = []
    for oi, o in enumerate(S["objects"]):
        if o.get("parts") and any((oi, qi) in drop for qi in range(len(o["parts"]))):
            k = [q for qi, q in enumerate(o["parts"]) if (oi, qi) not in drop]
            if not k: continue
            o["parts"] = k
        out.append(o)
    S["objects"] = out + new
log["n_groups"] = len(log["groups"]); log["n_merged"] = sum(g["n"] for g in log["groups"])
os.makedirs(a.out, exist_ok=True); json.dump(S, open(os.path.join(a.out, "scene.json"), "w")); json.dump(log, open(os.path.join(a.out, "m_far_consolidate_log.json"), "w"), indent=1)
print("FAR_CONSOLIDATE", json.dumps({k: v for k, v in log.items() if k != "groups"}), log["groups"][:8])
