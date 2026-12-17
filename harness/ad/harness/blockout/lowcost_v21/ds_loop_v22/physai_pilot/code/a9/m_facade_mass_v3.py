

import argparse, json, os, sys
import numpy as np
from shapely.geometry import Polygon, LineString
from shapely.ops import unary_union
MOD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, MOD)
import w2lib as W
import w7lib as L7
import m_slab_thin as MS
D_P50, D_P90, NPTS, CAM_BUF, T_THIN, W_MIN = 6.4, 15.9, 30, 2.5, 1.0, 1.0
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--thr", required=True); a = ap.parse_args()
T = json.load(open(a.thr)); S = json.load(open(a.inp))
cams = np.array([np.array(f["c2w"])[:3, 3] for f in S["frames"] if "c2w" in f])
corr = LineString(cams[:, :2]).buffer(CAM_BUF)
road = unary_union([Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in S["objects"] if o.get("category") == "road" and len(o.get("poly") or []) >= 3])
block = unary_union([corr, road])
Ld = W.Lidar(a.key); X = Ld.Xs if Ld.ok else np.zeros((0, 3))
def fp(c, s, R):
    P = np.array([c + R @ (s * np.array([x, y, 0.0])) for x, y in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]); return Polygon(P[:, :2])
log = dict(module="m_facade_mass", n_cand=0, n_lidar=0, n_prior=0, n_clipped=0, n_skip_block=0, depth=[])
for o in S["objects"]:
    if o.get("category") != "building": continue
    for q in o.get("parts") or []:
        if q.get("shape") != "box" or "size" not in q: continue
        c = np.array(q["center"], float); s = np.array(q["size"], float); R = np.array(q.get("R", np.eye(3)), float)
        if abs(R[2, 2]) < 0.99: continue
        i = int(np.argmin(s[:2])); j = 1 - i
        if not (s[i] < T_THIN and s[2] >= T["fence_zext_p90"] and s[j] >= W_MIN): continue
        log["n_cand"] += 1
        n = R[:, i].copy(); n[2] = 0; n /= np.linalg.norm(n); u = R[:, j].copy(); u[2] = 0; u /= np.linalg.norm(u)
        p = cams[np.argmin(np.linalg.norm(cams[:, :2] - c[:2], axis=1))]
        if (c - p)[:2] @ n[:2] < 0: n = -n
        front = c - n * s[i] / 2
        D = None
        if len(X):
            rel = X - front; dn = rel @ n; du = rel @ u
            m = (np.abs(du) <= s[j] / 2) & (X[:, 2] >= c[2] - s[2] / 2) & (X[:, 2] <= c[2] + s[2] / 2) & (dn > s[i]) & (dn <= D_P90)
            if m.sum() >= NPTS: D = float(np.clip(np.percentile(dn[m], 95), s[i], D_P90)); log["n_lidar"] += 1
        if D is None: D = D_P50; log["n_prior"] += 1
        Cfp = fp(c, s, R).buffer(0); u2, n2 = u[:2] / np.linalg.norm(u[:2]), n[:2] / np.linalg.norm(n[:2])
        XY = np.asarray(Cfp.exterior.coords)[:, :2]; ur = (float((XY @ u2).min()), float((XY @ u2).max())); nr = (float((XY @ n2).min()), float((XY @ n2).max()))
        Dc, why = L7.free_space_depth(Ld, Cfp, u2, n2, ur, nr, +1, D, s[i], MS._ground_density(Ld, Cfp))
        log.setdefault("free_space", {}); log["free_space"][why] = log["free_space"].get(why, 0) + 1
        if Dc < D:
            D = Dc; log["n_fs_cut"] = log.get("n_fs_cut", 0) + 1
        if D <= s[i] + 0.25: log["n_fs_skip"] = log.get("n_fs_skip", 0) + 1; continue
        Rn = np.eye(3); Rn[:, 0] = u; Rn[:, 1] = n; Rn[:, 2] = [0, 0, 1]
        ok = False; D0 = D
        while D > s[i]:
            cn = front + n * D / 2; g = fp(cn, np.array([s[j], D, s[2]]), Rn)
            if g.intersection(block).area <= 0.02 * g.area: ok = True; break
            D *= 0.7
        if not ok: log["n_skip_block"] += 1; continue
        if D < D0: log["n_clipped"] += 1
        q["center"] = (front + n * D / 2).tolist(); q["size"] = [float(s[j]), float(D), float(s[2])]; q["R"] = Rn.tolist()
        q.setdefault("provenance_a9", {})["facade_mass"] = f"thin facade {s[i]:.2f} m -> depth {D:.1f} m ({'lidar' if D0 != D_P50 else 'gold p50'})"
        log["depth"].append(round(D, 1))
log["wall_thick"] = 0
for o in S["objects"]:
    if o.get("category") != "wall": continue
    for q in o.get("parts") or []:
        if q.get("shape") != "box" or "size" not in q: continue
        sz = np.array(q["size"], float); i = int(np.argmin(sz))
        if sz[i] >= T["t_min"]: continue
        zext = float((np.abs(np.array(q.get("R", np.eye(3)), float)) @ sz)[2])
        sz[i] = T["fence_t_p50"] if zext <= T["fence_zext_p90"] else T["bld_t_p10"]
        q["size"] = sz.tolist(); q.setdefault("provenance_a9", {})["thick_gold"] = "wall min edge -> gold"; log["wall_thick"] += 1
os.makedirs(a.out, exist_ok=True)
json.dump(S, open(os.path.join(a.out, "scene.json"), "w"))
d = log.pop("depth"); log["depth_p50"] = float(np.median(d)) if d else None; log["n_changed"] = len(d) + log["wall_thick"]
json.dump(log, open(os.path.join(a.out, "m_facade_mass_log.json"), "w"), indent=1)
print("FACADE_MASS", json.dumps(log))
