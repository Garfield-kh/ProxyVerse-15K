

import argparse, json, math, os, sys
import numpy as np
MOD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, MOD); sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix"))
from w2lib import G
import f16_post as FP
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import unary_union
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", "--scene", dest="inp", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
WMIN, UB, TILT, DTH = 2.0, 0.5, 5.0, 10.0
S = json.load(open(a.inp)); log = dict(module="m_comb_merge_physai", key=a.key, merged=[], blocked=0)
BT = ("building", "house", "facade", "wall")
drv = []
for o in S["objects"]:
    if G.is_flat_poly(o) and str(o.get("category", "")).lower() in G.DRIVE_CATS and "poly" in o:
        P = np.asarray(o["poly"], float)
        if P.ndim == 2 and len(P) >= 3:
            g = Polygon(P[:, :2]).buffer(0)
            if not g.is_empty: drv.append(g)
cam = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S.get("frames", []) if "c2w" in f])
HARD = unary_union(drv).buffer(0.3).union(LineString(cam[:, :2]).buffer(2.5)) if len(cam) >= 2 else unary_union(drv).buffer(0.3)

def geom(p):
    R = np.asarray(p.get("R", np.eye(3)), float); s = np.abs(np.asarray(p["size"], float)); c = np.asarray(p["center"], float)
    vz = int(np.argmax(np.abs(R[2, :]))); tilt = math.degrees(math.acos(min(1.0, abs(R[2, vz]))))
    hz = [k for k in range(3) if k != vz]; ia = hz[int(np.argmax(s[hz]))]; ib = hz[int(np.argmin(s[hz]))]
    u = R[:2, ia] / max(np.linalg.norm(R[:2, ia]), 1e-9)
    return dict(c=c, L=float(s[ia]), T=float(s[ib]), H=float(s[vz]), u=u, th=math.atan2(u[1], u[0]), tilt=tilt, z0=float(c[2] - s[vz] / 2), z1=float(c[2] + s[vz] / 2))

def fp(c, u, L, T):
    v = np.array([-u[1], u[0]]); h = [c[:2] + u * L / 2 + v * T / 2, c[:2] - u * L / 2 + v * T / 2, c[:2] - u * L / 2 - v * T / 2, c[:2] + u * L / 2 - v * T / 2]
    return Polygon(h).buffer(0)

NEWF = []
SOL = []
for o in S["objects"]:
    if not any(t in str(o.get("category", "")).lower() for t in BT) or "poly" in o: continue
    for i, p in enumerate(o.get("parts") or []):
        if "center" not in p or "size" not in p: continue
        e = geom(p); SOL.append((o, i, fp(e["c"], e["u"], e["L"], e["T"]), e["z0"], e["z1"]))
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/lanes"))
from m_facade_solid_v1 import _vertical_R
CL = LineString(cam[:, :2]) if len(cam) >= 2 else None; log["vertical"] = []
for o in S["objects"]:
    if not any(t in str(o.get("category", "")).lower() for t in BT) or "poly" in o or not o.get("parts") or FP.measured_entity(o):
        continue
    for p in o["parts"]:
        if "center" not in p or "size" not in p or p.get("role", "body") not in (None, "body") or p.get("shape", "box") != "box": continue
        e = geom(p)
        if e["tilt"] <= TILT or max(np.abs(p["size"])) < 2.0: continue
        if CL is not None and Point(e["c"][:2]).distance(CL) > 50.0: continue
        p["R"] = _vertical_R(p.get("R", np.eye(3))).tolist(); log["vertical"].append(dict(id=o.get("id"), tilt=round(e["tilt"], 1)))
for o in S["objects"]:
    if not any(t in str(o.get("category", "")).lower() for t in BT) or "poly" in o or not o.get("parts") or FP.measured_entity(o):
        continue
    if "wall" not in str(o.get("category", "")).lower():
        continue
    idx = [i for i, p in enumerate(o["parts"]) if "center" in p and "size" in p and p.get("role", "body") in (None, "body") and p.get("sub") != "window_panel"]
    E = {i: geom(o["parts"][i]) for i in idx}; cand = [i for i in idx if E[i]["tilt"] <= TILT and E[i]["L"] < WMIN]
    if len(cand) < 2: continue
    par = {i: i for i in cand}
    def f(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for x in range(len(cand)):
        A = E[cand[x]]
        for y in range(x + 1, len(cand)):
            B = E[cand[y]]; dth = abs(((A["th"] - B["th"]) + math.pi / 2) % math.pi - math.pi / 2)
            if dth > math.radians(DTH): continue
            d = B["c"][:2] - A["c"][:2]; along = abs(d @ A["u"]); perp = abs(d[0] * A["u"][1] - d[1] * A["u"][0])
            if perp <= UB and along - (A["L"] + B["L"]) / 2 <= UB and min(A["z1"], B["z1"]) > max(A["z0"], B["z0"]): par[f(cand[x])] = f(cand[y])
    groups = {}
    for i in cand: groups.setdefault(f(i), []).append(i)
    drop, add = set(), []
    for g in groups.values():
        if len(g) < 5: continue
        w = np.array([E[i]["L"] for i in g]); U = np.array([E[i]["u"] if E[i]["u"] @ E[g[0]]["u"] >= 0 else -E[i]["u"] for i in g])
        u = (U * w[:, None]).sum(0); u /= max(np.linalg.norm(u), 1e-9); v = np.array([-u[1], u[0]])
        c0 = E[g[0]]["c"][:2]; s_lo = min(((E[i]["c"][:2] - c0) @ u) - E[i]["L"] / 2 for i in g); s_hi = max(((E[i]["c"][:2] - c0) @ u) + E[i]["L"] / 2 for i in g)
        t_m = float(np.median([(E[i]["c"][:2] - c0) @ v for i in g])); T = max(E[i]["T"] for i in g)
        z0 = min(E[i]["z0"] for i in g); z1 = float(np.median([E[i]["z1"] for i in g]))
        if z1 - z0 <= 0.05: continue
        cxy = c0 + u * (s_lo + s_hi) / 2 + v * t_m; L = s_hi - s_lo
        new_fp = fp(cxy, u, L, T); old_fp = unary_union([fp(E[i]["c"], E[i]["u"], E[i]["L"], E[i]["T"]) for i in g])
        if new_fp.intersection(HARD).area > old_fp.intersection(HARD).area + 0.01: log["blocked"] += 1; continue
        gs = set(g); clash = False
        for (oo, ii, ff, z0b, z1b) in SOL:
            if (oo is o and ii in gs) or z1b <= z0 or z0b >= z1: continue
            fb = ff.buffer(0.05)
            if fb.intersection(new_fp).area > fb.intersection(old_fp).area + 0.01: clash = True; break
        for (ff, z0b, z1b) in NEWF:
            if not (z1b <= z0 or z0b >= z1) and ff.intersection(new_fp).area > 0.01: clash = True; break
        if clash: log["blocked_overlap"] = log.get("blocked_overlap", 0) + 1; continue
        NEWF.append((new_fp, z0, z1))
        th = math.atan2(u[1], u[0]); R = [[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]]
        q = {k: v_ for k, v_ in o["parts"][g[0]].items() if k not in ("center", "size", "R")}
        q.update(center=[float(cxy[0]), float(cxy[1]), (z0 + z1) / 2], size=[float(L), float(T), float(z1 - z0)], R=R, a5_comb_merge=len(g))
        drop |= set(g); add.append(q)
        log["merged"].append(dict(id=o.get("id"), n=len(g), L=round(L, 2), H=round(z1 - z0, 2), xy=[round(float(cxy[0]), 1), round(float(cxy[1]), 1)]))
    if drop:
        o["parts"] = [p for i, p in enumerate(o["parts"]) if i not in drop] + add
        o.setdefault("provenance_a5", {})["m_comb_merge_physai"] = f"{len(drop)} narrow plates merged into {len(add)} runs"
json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/m_comb_merge_log.json", "w"), indent=1)
print(json.dumps(dict(key=a.key, vertical=len(log["vertical"]), runs=len(log["merged"]), plates=sum(m["n"] for m in log["merged"]), blocked=log["blocked"])))
