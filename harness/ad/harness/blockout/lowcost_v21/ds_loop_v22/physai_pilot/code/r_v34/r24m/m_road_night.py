

import argparse, json, os
import numpy as np
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import unary_union
from scipy.ndimage import median_filter
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot"); IT = 5.
a = argparse.ArgumentParser(); a.add_argument("--key", required=True); a.add_argument("--in", dest="i", required=True); a.add_argument("--out", default=""); a.add_argument("--scan", action="store_true"); x = a.parse_args()
S = json.load(open(x.i)); K = x.key; C = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S["frames"]])
P = []
for o in S["objects"]:
    if str(o.get("category")).lower() == "road" and o.get("poly") and len(o["poly"]) >= 3:
        g = Polygon([(q[0], q[1]) for q in o["poly"]]); P.append(g if g.is_valid else g.buffer(0))
U = unary_union(P) if P else None
d = np.load(f"{PP}/a6/pts/{K}.npz"); X = d["X"].astype(float); I = d["I"].astype(float)
arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, :2], axis=0), axis=1))]; S2 = np.arange(1., arc[-1], 2.); rows = []; aw = []
m0 = (X[:, 2] < C[:, 2].max() + 1) & (X[:, 2] > C[:, 2].min() - 5)
Xs = X[m0]; Is = I[m0]
for s in S2:
    f = int(np.argmin(np.abs(arc - s))); t = C[min(f + 3, len(C) - 1), :2] - C[max(f - 3, 0), :2]; t = t / (np.linalg.norm(t) + 1e-6); n = np.array([-t[1], t[0]]); c = C[f, :2]
    dx = Xs[:, :2] - c; al = dx @ t; la = dx @ n; m = (np.abs(al) < 1.5) & (np.abs(la) < 16) & (Xs[:, 2] < C[f, 2] - .5) & (Xs[:, 2] > C[f, 2] - 3.5)
    b = np.floor(la[m] + 16).astype(int); z = Xs[m, 2]; ii = Is[m]; zb = np.full(32, np.nan); ib = np.full(32, np.nan)
    for v in np.unique(b):
        q = b == v
        if q.sum() >= 4: zb[v] = np.median(np.sort(z[q])[:max(q.sum() // 2, 2)]); ib[v] = np.median(ii[q])
    def walk(v0, st):
        v = v0; last = v0; gap = 0; zp = zb[v0] if not np.isnan(zb[v0]) else np.nanmedian(zb[14:18])
        while 0 <= v + st < 32:
            v += st
            if np.isnan(zb[v]):
                gap += 1
                if gap >= 2: break
                continue
            if abs(zb[v] - zp) > .15 * (gap + 1) or ib[v] > IT: break
            zp = zb[v]; last = v; gap = 0
        return abs(last - v0) + .5, float(zb[last]) if not np.isnan(zb[last]) else float(zp)
    (wl, zl), (wr, zr) = walk(15, -1), walk(16, 1); rows.append([s, f, c[0], c[1], n[0], n[1], wl, wr, float(np.nanmedian(zb[14:18])), zl, zr])
    if U is not None:
        ln = LineString([c - n * 40, c + n * 40]).intersection(U); gs = getattr(ln, "geoms", [ln]); aw.append(sum(g.length for g in gs if g.distance(Point(c)) < 1.5))
R = np.array(rows); wl = median_filter(R[:, 6], 11, mode="nearest"); wr = median_filter(R[:, 7], 11, mode="nearest")
wl = np.clip(wl, 1.4, min(float(np.median(wl)) + 1, 14)); wr = np.clip(wr, 1.4, min(float(np.median(wr)) + 1, 14))
from scipy.ndimage import uniform_filter1d as UF
wl = UF(wl, 9, mode="nearest"); wr = UF(wr, 9, mode="nearest")
_W = wl + wr; _k = np.minimum(1., float(np.median(R[:, 6] + R[:, 7])) / np.maximum(_W, .1)); wl = wl * _k; wr = wr * _k
zl_ = median_filter(R[:, 9], 7, mode="nearest"); zr_ = median_filter(R[:, 10], 7, mode="nearest"); W = wl + wr; a0 = float(np.median(aw)) if aw else 0.
print("ROAD_NIGHT", K[7:13], "auto", round(a0, 1), "lidar", round(float(np.median(W)), 1), "pct", np.round(np.percentile(W, [10, 50, 90]), 1).tolist())
go = a0 < 4.5 and np.median(W) >= 7
if x.scan: raise SystemExit
os.makedirs(x.out, exist_ok=True); json.dump(dict(auto=a0, lidar=float(np.median(R[:, 6] + R[:, 7])), go=bool(go)), open(x.out + "/road_night_log.json", "w"))
if not go: raise SystemExit

from shapely.prepared import prep
BP = []
for o in S["objects"]:
    if str(o.get("category")).lower() in ("building", "wall", "bridge"):
        for p in o.get("parts") or []:
            sz = p.get("size"); c = p.get("center")
            if not sz or c is None: continue
            Rm = np.asarray(p.get("R") or np.eye(3), float); h = np.asarray(sz, float) / 2
            if c[2] - h[2] > C[:, 2].max() + 1: continue
            q = [np.asarray(c, float)[:2] + Rm[:2, 0] * u * h[0] + Rm[:2, 1] * v * h[1] for u, v in ((1, 1), (1, -1), (-1, -1), (-1, 1))]; BP.append(Polygon(q).buffer(.4))
BU = prep(unary_union(BP)) if BP else None
if BU is not None:
    for i, r in enumerate(R):
        for w_, sg in ((wl, 1), (wr, -1)):
            for t_ in np.arange(1., w_[i] + .01, .5):
                if BU.contains(Point(r[2] + sg * r[4] * t_, r[3] + sg * r[5] * t_)): w_[i] = t_ - .5; break
    wl = median_filter(wl, 5, mode="nearest"); wr = median_filter(wr, 5, mode="nearest")
add = []
for i in range(0, len(R) - 2, 2):
    j = i + 2; A = R[i]; B = R[j]; IN = 1.3
    pl = lambda r, w, z: [r[2] + r[4] * w, r[3] + r[5] * w, float(z) + .03]
    for sg, w_, z_ in ((1, wl, zr_), (-1, wr, zl_)):
        if w_[i] <= IN + .3 or w_[j] <= IN + .3: continue
        q = [pl(A, sg * IN, A[8]), pl(B, sg * IN, B[8]), pl(B, sg * w_[j], z_[j]), pl(A, sg * w_[i], z_[i])]
        add.append(dict(id=f"r24_nroad_{len(add)}", category="road", kind="stuff", poly=q, thickness=.15, provenance=dict(module="m_road_night", note="LiDAR flat low-intensity section")))
S["objects"] += add; json.dump(S, open(x.out + "/scene.json", "w")); print("ROAD_NIGHT_ADD", len(add))
