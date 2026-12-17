

import argparse, json, math, os, sys
import numpy as np
MOD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, MOD); sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix"))
import w2lib as W
from w2lib import G
import f16_post as FP
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", "--scene", dest="inp", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
E_RANGE, NMIN, TOL, AROUND = 50.0, 15, 0.5, 5.0
S = json.load(open(a.inp)); Ld = W.Lidar(a.key)
log = dict(module="m_wall_lidar_physai", key=a.key, lidar_ok=Ld.ok, removed=[], kept_evidence=0, kept_far=0, kept_unseen=0, emptied=[])
cam = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S.get("frames", []) if "c2w" in f]); CL = LineString(cam[:, :2])

def struct_idx(p):

    if Ld.ka is None: return set()
    c, s, R = p["c"], p["s"], p["R"]; r = float(np.linalg.norm(s[:2]) / 2) + TOL
    idx = Ld.ka.query_ball_point(c[:2], r + float(abs(s[2])))
    if not idx: return set()
    X = Ld.Xa[idx]; q = (X - c) @ R; z0 = G.prim_zrange(p)[0]
    return {idx[j] for j in np.where(np.all(np.abs(q) <= np.abs(s) / 2 + TOL, 1) & (X[:, 2] > z0 + TOL))[0]}

from scipy.spatial import cKDTree
_PF = f"{__import__('os').environ['V2B_PROJ']}/blockout/gold_seqrun_v20/v2far/_staging/{a.key}/materials/points.npz"
try:
    XD = np.load(_PF)["P"].astype(np.float64); KD = cKDTree(XD[:, :2])
except Exception as e:
    XD, KD = None, None; log["dense_err"] = repr(e)[:200]
def struct_idx(p):

    if KD is None: return set()
    c, s, R = p["c"], p["s"], p["R"]; r = float(np.linalg.norm(s[:2]) / 2) + TOL
    idx = KD.query_ball_point(c[:2], r + float(abs(s[2])))
    if not idx: return set()
    X = XD[idx]; q = (X - c) @ R; z0 = G.prim_zrange(p)[0]
    return {idx[j] for j in np.where(np.all(np.abs(q) <= np.abs(s) / 2 + TOL, 1) & (X[:, 2] > z0 + TOL))[0]}
if not Ld.ok or KD is None:
    log["skip"] = "no LiDAR"
else:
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
        for c in comps.values():
            ev = set()
            for i in c: ev |= struct_idx(gp[i])
            if len(ev) >= NMIN: log["kept_evidence"] += 1; continue
            F = unary_union([G.footprint(gp[i]).buffer(0) for i in c]); d = float(F.distance(CL))
            if d > E_RANGE: log["kept_far"] += 1; continue
            cx, cy = F.representative_point().coords[0]
            if Ld.ka is None or not Ld.ka.query_ball_point([cx, cy], AROUND + math.sqrt(max(F.area, 0.0)) / 2): log["kept_unseen"] += 1; continue
            drop |= {id(pp[i]) for i in c}
            log["removed"].append(dict(id=o.get("id"), parts=len(c), struct=len(ev), dist=round(d, 1), xy=[round(cx, 1), round(cy, 1)],
                                       z=[round(min(G.prim_zrange(gp[i])[0] for i in c), 1), round(max(G.prim_zrange(gp[i])[1] for i in c), 1)]))
        if drop:
            o["parts"] = [p for p in o["parts"] if id(p) not in drop]
            o.setdefault("provenance_a5", {})["m_wall_lidar_physai"] = f"{len(drop)} camera-only wall plates removed (no structure LiDAR where LiDAR saw)"
    emp = [o.get("id") for o in S["objects"] if "wall" in str(o.get("category", "")).lower() and "poly" not in o and "parts" in o and not o["parts"]]
    S["objects"] = [o for o in S["objects"] if o.get("id") not in set(emp)]; log["emptied"] = emp
json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/m_wall_lidar_log.json", "w"), indent=1)
print(json.dumps(dict(key=a.key, removed_comps=len(log["removed"]), removed_parts=sum(r["parts"] for r in log["removed"]), emptied=len(log["emptied"]),
                      kept_evidence=log["kept_evidence"], kept_far=log["kept_far"], kept_unseen=log["kept_unseen"])))
