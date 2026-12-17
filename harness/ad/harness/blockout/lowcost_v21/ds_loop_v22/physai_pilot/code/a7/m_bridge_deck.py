

import argparse, json, math, os, sys
import numpy as np
MOD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, MOD)
import w2lib as W
import w7lib as L7
from shapely.geometry import LineString, Point, MultiPoint, Polygon
from shapely.ops import unary_union
from scipy.spatial import cKDTree

NPTS_MIN = 30
LINK = 1.0
BLD = ("building", "house", "facade", "wall", "fence")
VEH = ("car", "truck", "bus", "vehicle", "van", "trailer")

def cat(o):
    return str(o.get("category", "")).lower()

def part_fp(p):
    c = np.asarray(p["center"], float); s = np.asarray(p["size"], float); R = np.asarray(p.get("R", np.eye(3)), float)
    pts = [c + R @ (s * np.array([a, b, d])) for a in (-.5, .5) for b in (-.5, .5) for d in (-.5, .5)]
    pts = np.array(pts)
    return Polygon(pts[:, :2]).convex_hull, float(pts[:, 2].min()), float(pts[:, 2].max())

def veh_height(S):
    h = []
    for o in S["objects"]:
        if any(t in cat(o) for t in VEH):
            for b in o.get("boxes") or []:
                if "size" in b:
                    h.append(float(b["size"][2]))
    return max(h) if h else None

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--key", required=True)
a = ap.parse_args()
S = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True)
log = dict(module="m_bridge_deck", key=a.key, inp=a.inp)
Ld = W.Lidar(a.key)
cams = W.cams_xy(S)
path = LineString(cams[:, :2]) if len(cams) >= 2 else Point(cams[0, :2])
corr = path.buffer(L7.CAM_BUF)
hc = veh_height(S)
log["clearance"] = hc
deck = None
if Ld.ok and hc is not None and len(Ld.Xs):
    X = Ld.Xs
    inc = np.array([corr.contains(Point(x[0], x[1])) for x in X])
    near = np.array([corr.buffer(80.0).contains(Point(x[0], x[1])) for x in X]) if False else np.ones(len(X), bool)
    gz = np.full(len(X), np.nan)
    for i in np.where(near)[0]:
        g = Ld.ground_z(X[i, :2])
        if g is not None:
            gz[i] = g
    over = inc & np.isfinite(gz) & (X[:, 2] - gz > hc)
    log["n_over"] = int(over.sum())
    if over.sum() >= NPTS_MIN:

        Xo = X[over]; so = np.array([path.project(Point(x[0], x[1])) for x in Xo]); od = np.argsort(so); so, Xo = so[od], Xo[od]

        eb = np.arange(so[0], so[-1] + 2 * LINK, LINK); hc_, _ = np.histogram(so, eb); thr = 0.05 * np.median(hc_[hc_ > 0])
        lab = np.cumsum(np.r_[0, (hc_[1:] >= thr) & (hc_[:-1] < thr)]) * (hc_ >= thr) - (hc_ < thr)
        bi = np.clip(np.searchsorted(eb, so, side="right") - 1, 0, len(hc_) - 1)
        groups = [np.where(lab[bi] == k)[0] for k in sorted(set(lab.tolist()) - {-1})]
        decks, Fs = [], []
        hgt = X[:, 2] - gz
        for gi, g in enumerate(groups):
            if len(g) < NPTS_MIN:
                continue
            s0, s1 = float(so[g[0]]), float(so[g[-1]]); sm = 0.5 * (s0 + s1)
            p0 = np.array(path.interpolate(max(sm - 1, 0)).coords[0]); p1 = np.array(path.interpolate(sm + 1).coords[0])
            u = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6); v = np.array([-u[1], u[0]]); c0 = np.array(path.interpolate(sm).coords[0])
            z0, z1 = np.percentile(Xo[g, 2], [5, 95])

            rel = X[:, :2] - c0; su = rel @ u; sv = rel @ v
            lay = np.isfinite(hgt) & (hgt > hc) & (X[:, 2] >= z0) & (X[:, 2] <= z1) & (su >= s0 - sm - LINK) & (su <= s1 - sm + LINK)
            if lay.sum() < NPTS_MIN:
                continue
            v0, v1 = np.percentile(sv[lay], [2, 98]); wid = s1 - s0 + 2 * LINK; L = float(v1 - v0)

            if not (v0 < -L7.CAM_BUF and v1 > L7.CAM_BUF and L > s1 - s0):
                log.setdefault("rejected", []).append(dict(s=[round(s0, 1), round(s1, 1)], across=[round(v0, 1), round(v1, 1)], along=round(wid, 1)))
                continue
            cc = c0 + u * 0.0 + v * (0.5 * (v0 + v1)); ang = math.atan2(u[1], u[0])
            part = dict(shape="box", center=[float(cc[0]), float(cc[1]), float(0.5 * (z0 + z1))], size=[float(wid), L, float(max(z1 - z0, 0.3))],
                        R=[[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]], role="deck")
            d = dict(id=f"bridge_deck_a7_{gi}", category="building", kind="static", role="bridge_deck", parts=[part],
                     boxes=[dict(frame=-1, center=part["center"], size=part["size"], R=part["R"])],
                     provenance={"m_bridge_deck": f"{len(g)} structure returns above the ego corridor higher than the scene's tallest vehicle "
                                                  f"({hc:.2f} m), path s {s0:.1f}..{s1:.1f}, deck z {z0:.2f}..{z1:.2f}, spans {v0:.1f}..{v1:.1f} m across"})
            decks.append(d)
            corners = [cc + u * a_ * wid / 2 + v * b_ * L / 2 for a_ in (-1, 1) for b_ in (-1, 1)]
            Fs.append(MultiPoint([tuple(q) for q in corners]).convex_hull)
        log["decks"] = [dict(id=d["id"], size=[round(x, 1) for x in d["parts"][0]["size"]], z=round(d["parts"][0]["center"][2], 2)) for d in decks]
        if decks:
            Fd = unary_union(Fs)
            removed, dropped, out = [], [], []
            for o in S["objects"]:
                if any(t in cat(o) for t in BLD) and o.get("parts") and "poly" not in o:
                    kept = []
                    for p in o["parts"]:
                        if "center" not in p or "size" not in p:
                            kept.append(p); continue
                        fp, pz0, pz1 = part_fp(p)
                        g_ = Ld.ground_z(np.asarray(p["center"][:2]))
                        if Fd.contains(Point(p["center"][0], p["center"][1])) and g_ is not None and pz0 - g_ > hc:
                            removed.append(str(o.get("id")))
                        else:
                            kept.append(p)
                    if not kept:
                        dropped.append(str(o.get("id"))); continue
                    o["parts"] = kept
                out.append(o)
            S["objects"] = out + decks
            log.update(n_parts_replaced=len(removed), objs_touched=sorted(set(removed)), objs_dropped=dropped)
json.dump(S, open(os.path.join(a.out, "scene.json"), "w"))
json.dump(log, open(os.path.join(a.out, "m_bridge_deck_log.json"), "w"), indent=1)
print("BRIDGE", json.dumps({k: log.get(k) for k in ("clearance", "n_over", "decks", "rejected", "n_parts_replaced", "objs_dropped")}))
