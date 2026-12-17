

import argparse, json, math, os, sys
import numpy as np
MOD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, MOD); sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix"))
from w2lib import G
import f16_post as FP
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", "--scene", dest="inp", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
E_RANGE, NMIN, NP97, TOL, AROUND = 50.0, 15, 30, 0.5, 5.0
S = json.load(open(a.inp)); log = dict(module="m_wall_height_physai", key=a.key, lowered=[], removed=[], kept=0)
XD = np.load(f"{__import__('os').environ['V2B_PROJ']}/blockout/gold_seqrun_v20/v2far/_staging/{a.key}/materials/points.npz")["P"].astype(np.float64)
KD = cKDTree(XD[:, :2])
cam = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S.get("frames", []) if "c2w" in f]); CL = LineString(cam[:, :2])

def inside(p):
    R = np.asarray(p.get("R", np.eye(3)), float); s = np.abs(np.asarray(p["size"], float)); c = np.asarray(p["center"], float)
    idx = KD.query_ball_point(c[:2], float(np.linalg.norm(s[:2]) / 2) + TOL + float(s[2]))
    if not idx: return np.zeros((0, 3)), c, s, R
    X = XD[idx]; q = (X - c) @ R; vz = int(np.argmax(np.abs(R[2, :]))); hz = [k for k in range(3) if k != vz]
    z0 = c[2] - s[vz] / 2; z1 = c[2] + s[vz] / 2
    m = (np.abs(q[:, hz[0]]) <= s[hz[0]] / 2 + TOL) & (np.abs(q[:, hz[1]]) <= s[hz[1]] / 2 + TOL) & (X[:, 2] > z0 + TOL) & (X[:, 2] <= z1)
    return X[m], c, s, R

for o in S["objects"]:
    if "wall" not in str(o.get("category", "")).lower() or "poly" in o or not o.get("parts") or FP.measured_entity(o):
        continue
    pp = [p for p in o["parts"] if "center" in p and "size" in p]
    gp = [G.prims_of(dict(parts=[p]), static_only=False)[0] for p in pp]; n = len(pp); par = list(range(n))
    def f(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    if 1 < n <= 400:
        BB = np.array([np.r_[G.prim_vertices(q, 8).min(0), G.prim_vertices(q, 8).max(0)] for q in gp])
        for i in range(n):
            for j in range(i + 1, n):
                if f(i) != f(j) and np.all((BB[j, :3] <= BB[i, 3:] + 0.05) & (BB[j, 3:] >= BB[i, :3] - 0.05)) and G.contact(gp[i], gp[j], 0.05): par[f(i)] = f(j)
    comps = {}
    for i in range(n): comps.setdefault(f(i), []).append(i)
    drop = set()
    for c_ in comps.values():
        pts = [inside(pp[i]) for i in c_]; ntot = sum(len(x[0]) for x in pts)
        if ntot < NMIN:
            F = unary_union([G.footprint(gp[i]).buffer(0) for i in c_]); d = float(F.distance(CL))
            cx, cy = F.representative_point().coords[0]
            if d <= E_RANGE and KD.query_ball_point([cx, cy], AROUND + math.sqrt(max(F.area, 0.0)) / 2):
                drop |= {id(pp[i]) for i in c_}; log["removed"].append(dict(id=o.get("id"), parts=len(c_), n=ntot, dist=round(d, 1), xy=[round(cx, 1), round(cy, 1)])); continue
        for i, (X, c, s, R) in zip(c_, pts):
            vz = int(np.argmax(np.abs(R[2, :])))
            if len(X) < NP97 or abs(R[2, vz]) < 0.9: log["kept"] += 1; continue
            z0 = c[2] - s[vz] / 2; z1 = c[2] + s[vz] / 2; top = float(np.percentile(X[:, 2], 97))
            if top >= z1 - 0.05: log["kept"] += 1; continue
            p = pp[i]; sg = 1.0 if R[2, vz] >= 0 else -1.0; p["center"] = (c + R[:, vz] * sg * ((z0 + top) / 2 - c[2]) / abs(R[2, vz])).tolist(); p["size"][vz] = float(np.sign(p["size"][vz]) or 1) * (top - z0) / abs(R[2, vz])
            log["lowered"].append(dict(id=o.get("id"), h_before=round(z1 - z0, 2), h_after=round(top - z0, 2), n=len(X)))
    if drop:
        o["parts"] = [p for p in o["parts"] if id(p) not in drop]
emp = [o.get("id") for o in S["objects"] if "wall" in str(o.get("category", "")).lower() and "poly" not in o and "parts" in o and not o["parts"]]
S["objects"] = [o for o in S["objects"] if o.get("id") not in set(emp)]; log["emptied"] = emp
json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/m_wall_height_log.json", "w"), indent=1)
hb = [x["h_before"] for x in log["lowered"]]; ha = [x["h_after"] for x in log["lowered"]]
print(json.dumps(dict(key=a.key, lowered=len(log["lowered"]), h_med_before=round(float(np.median(hb)), 2) if hb else None, h_med_after=round(float(np.median(ha)), 2) if ha else None,
                      removed_comps=len(log["removed"]), emptied=len(emp), kept=log["kept"])))
