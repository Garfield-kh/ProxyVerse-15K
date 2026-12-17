

import argparse, json, os, sys, time, math
F1 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{F1}/_pylib")
P = (__import__('os').environ['V2B_PROJ'])
GB = f"{P}/blockout/gold_seqrun_v20/gold_v2_bld"; GSD = f"{P}/blockout/gold_seqrun_v20"
sys.path.insert(0, f"{P}/code/blockout_gold/gold_v2_bld/v3"); sys.path.insert(0, f"{P}/code/blockout_gold/gold_v2_bld")
os.environ.setdefault("E_SWREACH", "1"); os.environ.setdefault("E_SIDEW", "1")
import numpy as np, cv2
from scipy.spatial import cKDTree
import gv2_shape as GS
import e_zone_e2 as EZ
sys.path.insert(0, f"{P}/code/blockout_gold/gold_v2_bld/v3/gm_360")
import mat360 as M360

UB = 0.5; DS = 0.25; RES = 0.5
FREE_BANDS = np.array([1.0, 2.5, 6.0, 12.0, 25.0, 60.0]); FREE_NRAY = int(os.environ.get("FP2_FREE_NRAY", 5))
SHRINK_FLAG = 0.4
FREE_FLOOR = float(os.environ.get("FP1_FLOOR", 5.0))
FP1_PRIOR = os.environ.get("FP1_PRIOR", "rule")
CITY_STATS = f"{P}/data_ref/city3d/stats.json"
FP1_SWB = int(os.environ.get("FP1_SWB", 0))
FP2_CLEAR = int(os.environ.get("FP2_CLEAR", 1))
FP2_OSM = int(os.environ.get("FP2_OSM", 1))
FP2_PIERCAN = int(os.environ.get("FP2_PIERCAN", 0))
FP2_CROWN_NOTCH = int(os.environ.get("FP2_CROWN_NOTCH", 0))
FP2_G2FLOOR = int(os.environ.get("FP2_G2FLOOR", 1))
FP2_CROWNCLR = int(os.environ.get("FP2_CROWNCLR", 0))
FP2_PEDSTOP = int(os.environ.get("FP2_PEDSTOP", 1))
VOTEF = os.environ.get("FP1_VOTES", f"{GB}/v3/_e7/votes_e7.json")
ATTACHED = ("window", "balcony", "awning", "canopy", "marquee", "portico", "arcade", "column", "pier", "sign", "roof")
WALLW = ("noise", "barrier", "boundary wall", "boundary_", "fence", "billboard", "retaining", "sound wall", "hoarding", "screen wall")
CARS = ("car", "truck", "bus", "vehicle", "van", "trailer")

def jl(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d

def angd(a, b, period=180.0):
    d = abs((a - b) % period); return min(d, period - d)

class Lidar:
    def __init__(self, key, sc):
        st = f"{GSD}/v2far/_staging/{key}/materials"; ar = f"{GSD}/v2far/_adref/{key}"
        G = np.load(f"{ar}/ground.npz")["G"].astype(np.float64)
        z = np.load(f"{st}/points.npz"); Pp = z["P"].astype(np.float64); seg = z["lidar_seg"] if "lidar_seg" in z.files else np.full(len(Pp), -1)
        self.cam = np.array([np.array(f["c2w"])[:3, 3] for f in sc["frames"]])
        lo = np.minimum(G[:, :2].min(0), Pp[:, :2].min(0)) - 5; hi = np.maximum(G[:, :2].max(0), Pp[:, :2].max(0)) + 5
        self.lo = lo; self.n = np.ceil((hi - lo) / RES).astype(int) + 1

        ij = np.floor((G[:, :2] - lo) / RES).astype(int); lin = ij[:, 0] * self.n[1] + ij[:, 1]
        cnt = np.bincount(lin, minlength=int(np.prod(self.n))); sm = np.bincount(lin, G[:, 2], minlength=len(cnt))
        dtm = np.full(len(cnt), np.nan); ok = cnt > 0; dtm[ok] = sm[ok] / cnt[ok]
        vi = np.nonzero(ok)[0]; vxy = np.c_[vi // self.n[1], vi % self.n[1]]
        allij = np.c_[np.arange(len(cnt)) // self.n[1], np.arange(len(cnt)) % self.n[1]]
        _, nn = cKDTree(vxy).query(allij, k=1, workers=4); dtm = dtm[vi][nn]
        self.dtm = dtm.reshape(self.n)

        vox = np.floor(Pp / 0.15).astype(np.int64); _, ui = np.unique(vox, axis=0, return_index=True)
        X = Pp[ui]; sg = seg[ui]; hag = X[:, 2] - self.ground(X[:, :2])
        keep = (hag > 0.5) & ~np.isin(sg, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16])
        X = X[keep]; hag = hag[keep]
        try:
            z2 = np.load(M360.sem_path(key, f"{st}/points_static_sem.npz"), allow_pickle=True); cls = [str(c) for c in z2["seg_classes"]]
            bad = [i for i, c in enumerate(cls) if c in ("vegetation", "car", "truck", "bus", "pole", "traffic light", "traffic sign", "person", "rider", "motorcycle", "bicycle", "train", "terrain")]
            d_, j_ = cKDTree(z2["xyz"].astype(np.float64)).query(X, k=1, distance_upper_bound=0.3, workers=4)
            okj = np.isfinite(d_); semX = np.full(len(X), 255); semX[okj] = z2["sem"][j_[okj]]
            k2 = ~np.isin(semX, bad); X = X[k2]; hag = hag[k2]
        except Exception as e:
            print("static sem skipped", e)
        T = cKDTree(X); _, nb = T.query(X, k=12, workers=4)
        Q = X[nb] - X[nb].mean(1, keepdims=True); Cv = np.einsum("nki,nkj->nij", Q, Q) / 12.0
        w, V = np.linalg.eigh(Cv); nrm = V[:, :, 0]
        plan = (w[:, 1] - w[:, 0]) / np.maximum(w[:, 2], 1e-9)
        vert = (np.abs(nrm[:, 2]) < 0.3) & (plan > 0.25)
        self.V = X[vert]; self.Vh = hag[vert]; self.vt = cKDTree(self.V[:, :2])
        self.n_vert = int(vert.sum())

        rz = np.load(M360.rays_path(key, f"{ar}/lidar_rays.npz")); O = rz["O"].astype(np.float64)[rz["fi"]]; Xr = rz["X"].astype(np.float64)
        d = Xr - O; L = np.linalg.norm(d, axis=1); u = d / np.maximum(L, 1e-6)[:, None]

        nc = int(np.prod(self.n)); NBD = len(FREE_BANDS) - 1
        thrB = np.zeros(NBD * nc, np.int64); hitB = np.zeros(NBD * nc, np.int64)
        def keyof(Y):
            h = Y[:, 2] - self.ground(Y[:, :2]); ij = np.floor((Y[:, :2] - lo) / RES).astype(int)
            ok = (h >= FREE_BANDS[0]) & (h < FREE_BANDS[-1]) & (ij >= 0).all(1) & (ij[:, 0] < self.n[0]) & (ij[:, 1] < self.n[1])
            b = np.clip(np.searchsorted(FREE_BANDS, h, side="right") - 1, 0, NBD - 1)
            return np.where(ok, b * nc + ij[:, 0] * self.n[1] + ij[:, 1], -1)
        kh = keyof(Xr); hitB += np.bincount(kh[kh >= 0], minlength=NBD * nc)
        prev = np.full(len(Xr), -1, np.int64)
        for s in np.arange(1.0, float(L.max()), 0.4):
            k = np.nonzero(s < L - 0.6)[0]
            if not len(k):
                break
            kk_ = keyof(O[k] + u[k] * s); new = (kk_ >= 0) & (kk_ != prev[k]); prev[k] = kk_
            thrB += np.bincount(kk_[new], minlength=NBD * nc)
        self.thrB = thrB.reshape(NBD, *self.n); self.hitB = hitB.reshape(NBD, *self.n)
        thr = self.thrB.sum(0); hit = self.hitB.sum(0); self.thr = thr; self.hit = hit
        self.free = (thr >= 8) & (hit <= 0.2 * thr)

    def cells(self, xy):
        ij = np.floor((np.atleast_2d(xy) - self.lo) / RES).astype(int); ij[:, 0] = np.clip(ij[:, 0], 0, self.n[0] - 1); ij[:, 1] = np.clip(ij[:, 1], 0, self.n[1] - 1)
        return ij

    def ground(self, xy):
        ij = self.cells(xy); return self.dtm[ij[:, 0], ij[:, 1]]

    def is_free(self, xy, H=None):
        ij = self.cells(xy)
        if H is None:
            return self.free[ij[:, 0], ij[:, 1]]
        bs = [b for b in range(len(FREE_BANDS) - 1) if FREE_BANDS[b + 1] > 2.5 and FREE_BANDS[b] < max(H, 3.0)]
        t_ = self.thrB[bs][:, ij[:, 0], ij[:, 1]].sum(0); h_ = self.hitB[bs][:, ij[:, 0], ij[:, 1]].sum(0)
        return (t_ >= FREE_NRAY) & (h_ <= 0.2 * t_)

class Facade:

    def __init__(self, o, idx, cam):
        self.o = o; self.idx = idx; self.id = str(o["id"]); self.ids = [self.id]
        Q = np.asarray(o["poly"], float); xy = Q[:, :2]; self.xy = xy
        self.zb = float(Q[:, 2].min()); self.h = float(o.get("height") or 0); self.top = self.zb + self.h
        L, W, u, v, c = GS.obb(xy); self.Lo, self.W = L, W
        near = cam[np.argsort(np.linalg.norm(cam[:, :2] - c, axis=1))[:10], :2].mean(0)
        if W >= 3.0:
            best = None
            for uu, vv, ll, ww in ((u, v, L, W), (v, -u, W, L)):
                s = float((near - c) @ vv); n_in = -vv if s > 0 else vv; sc_ = abs(s) / max(1e-6, np.linalg.norm(near - c))
                if best is None or sc_ > best[0]:
                    best = (sc_, uu, n_in, ll, ww)
            _, u, n_in, L, W = best
        else:
            n_in = -v if float((near - c) @ v) > 0 else v
        self.u = u / np.linalg.norm(u); self.n = n_in / np.linalg.norm(n_in); self.c = c
        a = (xy - c) @ self.u; b = (xy - c) @ self.n
        self.a0, self.a1 = float(a.min()), float(a.max())
        self.front = float(b.min()); self.t = float(np.ptp(b))
        self.vol = W >= 3.0
        self.L = self.a1 - self.a0
        self.support = 0.0; self.z95 = None; self.npts = 0; self.snapped = 0.0; self.role = "facade"

    def theta(self):
        return math.degrees(math.atan2(self.u[1], self.u[0])) % 180.0

    def ends(self):
        p = self.c + self.n * self.front; return p + self.u * self.a0, p + self.u * self.a1

    def rotate_to(self, th):

        uu = np.array([math.cos(math.radians(th)), math.sin(math.radians(th))])
        if uu @ self.u < 0:
            uu = -uu
        nn = np.array([-uu[1], uu[0]])
        if nn @ self.n < 0:
            nn = -nn
        a = (self.xy - self.c) @ uu; b = (self.xy - self.c) @ nn
        self.snapped = angd(self.theta(), th); self.u, self.n = uu, nn
        self.a0, self.a1 = float(a.min()), float(a.max()); self.front = float(b.min()); self.t = float(np.ptp(b)); self.L = self.a1 - self.a0
        if not self.vol:

            self.front = float(np.median(b)) - self.W / 2.0; self.t = float(self.W)

def orient_by_zone(f, Z):

    p0, p1 = f.ends(); sc_ = []
    for sgn in (-1.0, 1.0):
        n = 0
        for t in np.linspace(0.1, 0.9, 9):
            base = p0 + (p1 - p0) * t + f.n * (f.t / 2)
            for d in (1.0, 2.5, 4.0, 6.0, 8.0):
                q = base + sgn * f.n * (f.t / 2 + d)
                n += int(Z.at(Z.road, q) or Z.at(Z.corr, q) or Z.at(Z.sw, q))
        sc_.append(n)
    if sc_[1] > sc_[0] + 4:
        f.n = -f.n; a = (f.xy - f.c) @ f.u; b = (f.xy - f.c) @ f.n
        f.front = float(b.min()); f.t = float(np.ptp(b)); f.flipped = sc_

def city_type(K, FAC):

    A = jl(f"{GSD}/v2far/_adref/{K}/adref.json", {}) or {}; ms = str(A.get("map_source", "")).lower()
    hs = [f.h for f in FAC if f.L >= 4.0]; hmed = float(np.median(hs)) if hs else 0.0
    if "singapore" in ms:
        return "singapore", hmed, ms[:60]
    return ("downtown" if hmed >= 12.0 else "suburban"), hmed, ms[:60]

KNN_CSV = f"{P}/data_ref/city3d/features_all.csv"
FB_RULE = dict(suburban=(14.0, 1.0, 20.0), downtown=(18.0, 0.6, 30.0), singapore=(18.0, 0.8, 40.0))

class KNNDepth:

    def __init__(self, k=25):
        import csv
        self.k = k; self.D = {}
        for r in csv.DictReader(open(KNN_CSV)):
            try:
                h = float(r["height_m"]); d = float(r["depth_m"]); fr = float(r["frontage_m"]); dr = float(r["dist_to_road_m"] or 0)
            except Exception:
                continue
            if r.get("street_facing") != "1" or h <= 0 or d <= 0 or fr <= 0:
                continue
            self.D.setdefault(r["city_type"], []).append((math.log(h), math.log(fr), min(dr, 30.0), d))
        self.T = {}
        for ct, rows in self.D.items():
            A = np.array(rows); self.D[ct] = A
            self.T[ct] = cKDTree(np.c_[A[:, 0] / 0.35, A[:, 1] / 0.5, A[:, 2] / 5.0])

    def query(self, ct, H, frontage, droad):
        a, b, cap = FB_RULE.get(ct, FB_RULE["suburban"]); rule = min(cap, max(a, b * H))
        if ct not in self.T or H <= 0:
            return rule, dict(src="rule", rule=round(rule, 1))
        _, ii = self.T[ct].query([math.log(max(H, 1.0)) / 0.35, math.log(max(frontage, 1.0)) / 0.5, min(max(droad, 0.0), 30.0) / 5.0], k=self.k)
        dd = self.D[ct][ii, 3]; q = np.percentile(dd, [10, 25, 50, 75])
        return float(min(cap, q[2])), dict(src="knn", k=self.k, p10=round(q[0], 1), p25=round(q[1], 1), p50=round(q[2], 1), p75=round(q[3], 1), cap=cap, rule=round(rule, 1))

def prior_depth(ct, H, ST):

    bands = (ST.get(ct) or ST["all"]).get("depth_by_H", {}); d = None
    for b, x in bands.items():
        lo_, hi_ = [float(t) for t in b.split("-")]
        if lo_ <= H < hi_ and x.get("n", 0) >= 30:
            d = x["p25_50_75"][1]
    if d is None:
        d = (ST.get(ct) or ST["all"])["depth_pct"][2]
    return float(np.clip(d, 8.0, 30.0))

def lidar_support(f, LD):
    p0, p1 = f.ends(); c = (p0 + p1) / 2; r = f.L / 2 + 2.0
    idx = LD.vt.query_ball_point(c, r=r)
    if not idx:
        return
    X = LD.V[idx]; q = X[:, :2] - (f.c + f.n * f.front); a = q @ f.u; b = q @ f.n
    m = (a >= f.a0 - 0.5) & (a <= f.a1 + 0.5) & (np.abs(b - f.t / 2) <= 1.5 + f.t / 2) & (X[:, 2] >= f.zb - 0.5) & (X[:, 2] <= f.top + 3)
    f.npts = int(m.sum())
    if f.npts < 10:
        return
    nb = max(1, int(math.ceil(f.L / 0.5))); hb = np.bincount(np.clip(((a[m] - f.a0) / 0.5).astype(int), 0, nb - 1), minlength=nb)
    f.support = float((hb >= 3).mean()); f.z95 = float(np.percentile(X[m, 2], 95))
    if not f.vol and f.npts >= 30:
        d = float(np.percentile(b[m], 10))
        if abs(d) <= 1.0:
            f.front += d; f.refined = round(d, 2)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--out", required=True); ap.add_argument("--src", default="")
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); K = a.key
    src = a.src or GS.gold_of(K); sc = jl(src); VOTES = (jl(VOTEF, {}) or {}).get(K, {})
    LD = Lidar(K, sc); t_lidar = time.time() - t0
    G360, G360_REP = M360.seeds360(K, sc, LD)
    if G360:
        sc["objects"] = list(sc["objects"]) + G360
    objs = sc["objects"]

    bp = []
    for o in objs:
        if o.get("category") == "building":
            bp += [EZ.part_rect(p)[0] for p in EZ.parts_of(o)]
    Z = EZ.Zone(K, bld_polys=bp)
    def zfill(R, poly, val=1):
        cv2.fillPoly(R, [Z.pix(np.asarray(poly, float)[:, :2])], int(val), shift=3)
    def rect_of(bx):
        return EZ.part_rect(bx)[0]
    BIG = np.zeros(Z.n, np.int32); SMALL = np.zeros(Z.n, np.int32); ONAME = [""]; CANOPY = []
    obst_src = list(objs)
    inp = jl(f"{GSD}/gold_new/rounds/pre121_b/{K}/inputs.json", {}) or {}
    for lay in ("vt", "ot"):
        S2 = jl(inp.get(lay) or "", None)
        if S2:
            obst_src += [o for o in S2.get("objects", []) if o.get("category") != "building"]
    for o in obst_src:
        c = str(o.get("category", "")).lower()
        if FP2_PEDSTOP and (o.get("kind") == "human" or c in ("person", "pedestrian")) and o.get("boxes"):

            ONAME.append(f"person:{o.get('id')}")
            for bx in o["boxes"]:
                try:
                    zfill(BIG, rect_of(bx), len(ONAME) - 1)
                except Exception:
                    pass
            continue
        if any(g_ in c for g_ in GS.GROUNDC) or c in ("marking",) or o.get("kind") in ("dynamic", "human") or c in ("person", "pedestrian", "rider"):
            continue
        if "tree" in c or "palm" in c:
            cyl = [p for p in (o.get("parts") or []) if p.get("shape") == "cyl" and max(p["size"][0], p["size"][1]) <= 1.2]
            pts = [np.asarray(p["center"], float) for p in cyl] or [np.asarray(bx["center"], float) for bx in (o.get("boxes") or [])[:1]]
            ONAME.append(f"tree:{o.get('id')}")
            for cc in pts:
                r_ = 0.5; zfill(SMALL, [[cc[0] - r_, cc[1] - r_], [cc[0] + r_, cc[1] - r_], [cc[0] + r_, cc[1] + r_], [cc[0] - r_, cc[1] + r_]], len(ONAME) - 1)

            cr = [p for p in (o.get("parts") or []) if p.get("shape") != "cyl" and "center" in p] or (o.get("boxes") or [])[:1]
            for p in cr:
                if FP2_CROWN_NOTCH:
                    q = rect_of(p); c0 = q.mean(0); zfill(SMALL, c0 + 0.6 * (q - c0), len(ONAME) - 1)

            continue
        if c == "building":
            continue
        if any(w in c for w in ("canopy", "awning", "portico", "marquee", "balcony")):

            for p in (o.get("parts") or o.get("boxes") or ([dict(poly=np.asarray(o["poly"], float)[:, :2].tolist(), z0=float(np.asarray(o["poly"])[:, 2].min()),
                                                                 z1=float(np.asarray(o["poly"])[:, 2].min()) + float(o.get("height") or 0))] if "poly" in o else [])):
                try:
                    q, z0_, z1_ = EZ.part_rect(p); CANOPY.append((np.asarray(q, float), float(z0_), float(z1_), str(o.get("id"))))
                except Exception:
                    pass
            continue
        rects = []
        if o.get("parts"):
            rects = [rect_of(p) for p in o["parts"] if "center" in p or "poly" in p]
        elif o.get("boxes"):
            rects = [rect_of(b) for b in o["boxes"]]
        elif "poly" in o and float(o.get("height") or 0) > 0.5:
            rects = [np.asarray(o["poly"], float)[:, :2]]
        ONAME.append(f"{c}:{o.get('id')}")
        for q in rects:
            ar_ = float(np.ptp(q[:, 0]) * np.ptp(q[:, 1]))
            zfill(SMALL if (ar_ <= 4.0 and c not in CARS) else BIG, q, len(ONAME) - 1)

    k3 = np.ones((3, 3), np.uint8)
    BIG = np.maximum(BIG, cv2.dilate(BIG.astype(np.float32), k3).astype(np.int32)); SMALL = np.maximum(SMALL, cv2.dilate(SMALL.astype(np.float32), k3).astype(np.int32))

    out_objs = []; FAC = []; WALLS = []; KEPT = []; PIERS = []; cam = LD.cam
    for i, o in enumerate(objs):
        if o.get("category") != "building":
            out_objs.append(o); continue
        lab0 = " ".join(str(o.get(k_, "")) for k_ in ("id", "label", "name", "src_label", "source_label")).lower()
        vote = VOTES.get(str(o["id"]))
        if "poly" not in o or float(o.get("height") or 0) <= 0.5 or vote == "other" or any(w in lab0 for w in ATTACHED):
            KEPT.append(dict(id=str(o["id"]), why="parts entity / attached part / vote other / no height")); out_objs.append(o)
            if any(w in lab0 for w in ("arcade", "column", "pier", "portico", "colonnade")) and (o.get("parts") or "poly" in o):
                PIERS.append((o, 3.0))
            elif vote != "other" and "poly" in o and float(o.get("height") or 0) > 3.0 and GS.obb(np.asarray(o["poly"], float)[:, :2])[1] < 1.0:
                PIERS.append((o, 1.0))
            elif vote != "other" and "poly" in o and 0.0 < float(o.get("height") or 0) <= 0.5:
                PIERS.append((o, 1.0))
                continue
            for p in EZ.parts_of(o):
                zfill(BIG, EZ.part_rect(p)[0], 10**6)
            continue
        f = Facade(o, i, cam)
        orient_by_zone(f, Z)
        wall_why = None
        if vote == "wall":
            wall_why = "photo vote: wall"
        elif any(w in lab0 for w in WALLW):
            wall_why = "wall words in the label"
        elif vote is None and f.h <= 3.0 and f.W < 1.5:
            wall_why = "no photo vote, thin and <= 3 m tall"
        elif vote is None and f.Lo > 30 and f.h < 8 and f.W < 1.5:
            ds_ = [Z.nearest_edge(f.c + f.u * t)[0] for t in np.linspace(-0.45 * f.Lo, 0.45 * f.Lo, 9)]
            if float(np.median(ds_)) <= 3.0:
                wall_why = "noise-wall suspect: no vote, long, low, thin, at the road edge"
        if wall_why:
            w = json.loads(json.dumps(o)); w["category"] = "wall"; pv = w.get("provenance"); w["provenance"] = dict(src=pv, fp1_recat=wall_why)
            out_objs.append(w); WALLS.append(dict(id=f.id, why=wall_why)); zfill(BIG, f.xy, 10**6); continue
        FAC.append(f)

    lines = [(0.5 * (p + q), np.linalg.norm(q - p), math.degrees(math.atan2((q - p)[1], (q - p)[0])) % 180.0) for p, q in Z.segs]
    lines += [(f.c, f.L, f.theta()) for f in FAC]
    LC = np.array([l[0] for l in lines]) if lines else np.zeros((0, 2)); LW = np.array([l[1] for l in lines]); LT = np.radians([l[2] for l in lines])
    for f in FAC:
        if not len(LC):
            break
        m = np.linalg.norm(LC - f.c, axis=1) <= 40.0
        if m.sum() < 2:
            continue
        th = math.degrees(math.atan2((LW[m] * np.sin(4 * LT[m])).sum(), (LW[m] * np.cos(4 * LT[m])).sum()) / 4.0)
        cand = [(th + k * 90.0) % 180.0 for k in range(2)]
        best = min(cand, key=lambda t: angd(t, f.theta()))
        dth = angd(best, f.theta())

        if dth <= 15.0 and 0.5 * max(f.L, f.t if f.vol else 0.0) * math.sin(math.radians(dth)) <= 0.6:
            f.rotate_to(best)
    for f in FAC:
        lidar_support(f, LD)
    CT = city_type(K, FAC); ST = jl(CITY_STATS, {}) if FP1_PRIOR == "city" else None
    KN = KNNDepth() if FP1_PRIOR == "knn" else None
    OSMB = None; OSMT = None; rep_osm = None
    if FP2_OSM and K.startswith("nuscenes"):
        try:
            import nusc_xf
            from shapely.geometry import Polygon
            from shapely.strtree import STRtree
            B_, _ = nusc_xf.load_osm(K, pad=120, refined=True)
            OSMB = [Polygon(b).buffer(0) for b in B_ if len(b) >= 3]; OSMT = STRtree(OSMB)
            rx = nusc_xf.refine(K); rep_osm = dict(n=len(OSMB), accepted=rx.get("accepted"), mode=rx.get("mode"), after=rx.get("stats_after"))
        except Exception as ex:
            print("OSM skipped", ex); OSMB = None

    nF = len(FAC); par = list(range(nF))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    def onroad_between(p, q):
        for t in np.linspace(0.2, 0.8, 4):
            if Z.at(Z.road, p + (q - p) * t):
                return True
        return False
    links = []
    for i in range(nF):
        A = FAC[i]; pa0, pa1 = A.ends()
        for j in range(i + 1, nF):
            B = FAC[j]; pb0, pb1 = B.ends()
            if np.linalg.norm(A.c - B.c) > (A.L + B.L) / 2 + 45:
                continue
            an = angd(A.theta(), B.theta()); dh = abs(A.top - B.top); hlim = max(3.0, 0.15 * max(A.h, B.h))
            kind = None
            if an <= 3.0:
                ob = (B.c + B.n * B.front - (A.c + A.n * A.front)) @ A.n
                ra = sorted([((pb0 - A.c) @ A.u), ((pb1 - A.c) @ A.u)]); gap = max(ra[0] - A.a1, A.a0 - ra[1])
                same_side = A.n @ B.n > 0
                if same_side and abs(ob) < 0.8 and gap < 3.0 and dh <= 3.0:
                    kind = "collinear"
                elif same_side and abs(ob) <= 3.0 and gap <= 1.0 and dh <= hlim:
                    kind = "stepped"
                elif same_side and 0.8 <= abs(ob) <= 8.0 and gap < -0.5 * min(A.L, B.L) and ((B.top - A.top) if ob > 0 else (A.top - B.top)) <= 3.0:
                    kind = "recess"
                elif (not same_side) and 3.0 <= abs(ob) <= 40.0 and ob * 1 > 0 and gap < -0.5 * min(A.L, B.L) and dh <= max(4.0, 0.3 * max(A.h, B.h)):
                    kind = "backwall"
            elif an >= 87.0:
                dmin = min(np.linalg.norm(p - q) for p in (pa0, pa1) for q in (pb0, pb1))
                if dmin < 2.0 + (A.t + B.t) / 2 and dh <= hlim and min(A.L, B.L) <= 40.0:
                    kind = "corner"
            if kind:
                pa = A.ends(); pb = B.ends(); dd_, p_, q_ = min(((np.linalg.norm(x - y), x, y) for x in pa for y in pb), key=lambda t: t[0])
                if kind in ("collinear", "stepped", "corner") and dd_ > 0.5 and onroad_between(p_, q_):
                    kind = None
                elif kind in ("recess", "backwall") and onroad_between(A.c + A.n * (A.front + A.t / 2), B.c + B.n * (B.front + B.t / 2)):
                    kind = None
            if kind:
                links.append((i, j, kind)); par[find(j)] = find(i)

    for i in range(nF):
        A = FAC[i]
        if A.L >= 4.0 or any(i in (x, y) for x, y, _ in links):
            continue
        best = None
        for j in range(nF):
            if j == i:
                continue
            B = FAC[j]; an = angd(A.theta(), B.theta())
            if not (an <= 3.0 or an >= 87.0):
                continue
            dd_ = min(np.linalg.norm(x - y) for x in A.ends() for y in B.ends())
            q = (A.c + A.n * A.front) - (B.c + B.n * B.front); along = q @ B.u; perp = q @ B.n
            if B.a0 - 1.0 <= along <= B.a1 + 1.0:
                dd_ = min(dd_, abs(perp))
            if dd_ <= 3.0 and (best is None or dd_ < best[0]):
                best = (dd_, j)
        if best:
            j = best[1]; links.append((i, j, "narrow")); par[find(i)] = find(j)
    groups = {}
    for i in range(nF):
        groups.setdefault(find(i), []).append(i)

    for r_, mem in list(groups.items()):
        fs_ = [FAC[i] for i in mem]
        if len(fs_) < 2 or any(f.vol or f.W >= 1.5 or VOTES.get(f.id) == "building" for f in fs_) or max(f.h for f in fs_) >= 8.0:
            continue
        ext = np.concatenate([np.array(f.ends()) for f in fs_]); Lg = float(max(np.ptp(ext[:, 0]), np.ptp(ext[:, 1])))
        if Lg < 30.0:
            continue
        ds_ = [Z.nearest_edge((lambda e: (e[0] + e[1]) / 2)(f.ends()))[0] for f in fs_]
        o_ = np.argsort(ds_); cw = np.cumsum(np.array([fs_[i].L for i in o_])); dmed = float(np.asarray(ds_)[o_][np.searchsorted(cw, 0.5 * cw[-1])])
        if dmed > 3.0:
            continue
        for f in fs_:
            w = json.loads(json.dumps(f.o)); w["category"] = "wall"
            w["provenance"] = dict(src=f.o.get("provenance"), fp1_recat="noise-wall chain: %d linked slabs, no vote, %.0f m long, < 8 m tall, all thin, at the road edge" % (len(fs_), Lg))
            out_objs.append(w); WALLS.append(dict(id=f.id, why="noise-wall chain (%d slabs, %.0f m)" % (len(fs_), Lg))); zfill(BIG, f.xy, 10**6)
        del groups[r_]

    CLAIM = -np.ones(Z.n, np.int32); ORIG = -np.ones(Z.n, np.int32)
    gl = list(groups.values())
    gid_of = {}
    for g, mem in enumerate(gl):
        for i in mem:
            gid_of[i] = g; zfill(ORIG, FAC[i].xy, g)
    def gscore(mem):
        return sum(FAC[i].L * (0.3 + FAC[i].support) for i in mem)
    order = sorted(range(len(gl)), key=lambda g: -gscore(gl[g]))
    rep = dict(key=K, src=src, prior=FP1_PRIOR, osm=rep_osm, city_type=CT[0], city_hmed=round(CT[1], 1), city_map=CT[2], secs_lidar=round(t_lidar, 1), n_vert_pts=LD.n_vert, n_facades=nF, walls=WALLS, kept=KEPT, links=[(FAC[i].id, FAC[j].id, k) for i, j, k in links], buildings=[])
    BUILT = []; PEND = []; ENT_OF = {}

    G2L = np.zeros(Z.n, np.int32); G2SRC = ""
    if FP2_G2FLOOR:
        try:
            pk_ = (jl(f"{GB}/v3/_pick/PICK.json", {}) or {}).get(K, {})
            G2SRC = pk_["bld"] if pk_.get("src") not in (None, "blocked") and pk_.get("bld") else (jl(f"{P}/blockout/lowcost_v21/ds_loop_v22/gold121.json", {}) or {}).get(K, {}).get("gold", "")
            for gi_, o in enumerate((jl(G2SRC, {}) or {}).get("objects", [])):
                if str(o.get("category", "")).lower() in ("building", "house"):
                    for p in EZ.parts_of(o):
                        try:
                            zfill(G2L, EZ.part_rect(p)[0], gi_ + 1)
                        except Exception:
                            pass
        except Exception as ex_:
            G2SRC = ("err " + repr(ex_))[:100]
    rep["g2floor_src"] = G2SRC
    for g in order:
        mem = gl[g]; fs = [FAC[i] for i in mem]
        main_f = max(fs, key=lambda f: f.L * (1.0 if not f.vol else 1.2))
        u = main_f.u.copy(); n_in = main_f.n.copy(); o0 = main_f.c.copy()
        def uv(xy):
            q = np.atleast_2d(xy) - o0; return np.c_[q @ u, q @ n_in]
        def xy_(uu, vv):
            return o0 + np.outer(np.atleast_1d(uu), u) + np.outer(np.atleast_1d(vv), n_in)
        par_f = [f for f in fs if angd(f.theta(), main_f.theta()) <= 3.0 and f.n @ n_in > 0]
        back_f = [f for f in fs if angd(f.theta(), main_f.theta()) <= 3.0 and f.n @ n_in <= 0]
        perp_f = [f for f in fs if angd(f.theta(), main_f.theta()) > 3.0]
        recs = []
        for f in par_f:
            e0, e1 = f.ends(); q = uv(np.r_[[e0], [e1]]); u0, u1 = sorted(q[:, 0]); recs.append((u0, u1, float(q[:, 1].mean()), f))
        if not recs:
            continue
        umin = min(r[0] for r in recs); umax = max(r[1] for r in recs)
        side_obs = 0.0; side_why = []
        for f in perp_f:
            e0, e1 = f.ends(); q = uv(np.r_[[e0], [e1]]); us = float(q[:, 0].mean())
            vf = min(r[2] for r in recs)
            if umin - 3.0 <= us <= umax + 3.0:
                umin = min(umin, us - f.t); umax = max(umax, us + f.t)
                side_obs = max(side_obs, float(q[:, 1].max()) - vf); side_why.append(f.id)
        for f in back_f:
            e0, e1 = f.ends(); q = uv(np.r_[[e0], [e1]]); vf = min(r[2] for r in recs)
            side_obs = max(side_obs, float(q[:, 1].mean()) - vf); side_why.append(f.id + ":back")
        nb = max(1, int(math.ceil((umax - umin) / UB))); uc = umin + (np.arange(nb) + 0.5) * UB
        front = np.full(nb, np.nan); tobs = np.zeros(nb); obsd = np.zeros(nb); top = np.full(nb, np.nan); obs = np.zeros(nb, bool); own = [None] * nb
        for u0, u1, vf, f in sorted(recs, key=lambda r: r[2], reverse=True):
            m = (uc >= u0 - 0.05) & (uc <= u1 + 0.05)
            front[m] = vf; tobs[m] = 0.3 if f.vol else max(0.3, min(f.t, 1.0)); obsd[m] = max(0.3, f.t); top[m] = f.top; obs[m] = True
            for k in np.nonzero(m)[0]:
                own[k] = f
        if np.isnan(front).all():
            continue
        okb = ~np.isnan(front); kk = np.arange(nb)
        for arr in (front, top):
            arr[~okb] = np.interp(kk[~okb], kk[okb], arr[okb])
        tobs[~okb] = 0.3; obsd[~okb] = 0.3

        vf0 = float(np.nanmin(front)); H = float(np.nanmax(top) - min(LD.ground(xy_(uc, front + 0.5))))
        idx = LD.vt.query_ball_point(xy_([(umin + umax) / 2], [vf0 + 15])[0], r=(umax - umin) / 2 + 25)
        lid_side = 0.0
        if idx:
            q = uv(LD.V[idx, :2]); zz = LD.V[idx, 2]; okz = (zz > np.nanmin(top) - H) & (zz < np.nanmax(top) + 1)
            for ue in (umin, umax):
                m = okz & (np.abs(q[:, 0] - ue) <= 1.2) & (q[:, 1] > vf0 + 0.5) & (q[:, 1] < vf0 + 40)
                if m.sum() >= 10:
                    vs = np.sort(q[m, 1]) - vf0; run = 0.0
                    for v_ in vs:
                        if v_ - run > 2.0:
                            break
                        run = v_
                    lid_side = max(lid_side, run)
            m = okz & (q[:, 0] > umin + 1) & (q[:, 0] < umax - 1) & (q[:, 1] > vf0 + 3.0) & (q[:, 1] < vf0 + 40)
            if m.sum() >= 20 and umax - umin > 4:
                hv = np.floor((q[m, 1] - vf0) / 0.5).astype(int)
                for bv in np.argsort(-np.bincount(hv))[:3]:
                    sel = hv == bv; cov = len(np.unique(np.floor(q[m][sel, 0] / 0.5))) * 0.5 / (umax - umin)
                    if cov >= 0.3:
                        lid_side = max(lid_side, (bv + 0.5) * 0.5); side_why.append(f"lidar_backwall cov {cov:.2f}"); break
        vol_t = max([f.t for f in par_f if f.vol] or [0.0])
        D_obs = max(side_obs, min(lid_side, 25.0) if lid_side >= 3.0 else 0.0, vol_t)
        if KN is not None:
            droad = float(Z.nearest_edge(xy_([(umin + umax) / 2], [vf0])[0])[0] or 0.0)
            D_def, kinfo = KN.query(CT[0], H, umax - umin, droad)
            if side_obs < 3.0 and vol_t < 3.0 and 3.0 <= lid_side < min(6.0, kinfo.get("p10", 0.0)):

                side_why.append(f"lidar {lid_side:.1f} m < kNN p10 {kinfo['p10']} m: recess, lower bound only"); D_obs = 0.0
                D_def = max(D_def, lid_side)
        else:
            kinfo = None
            D_def = prior_depth(CT[0], H, ST) if ST else float(np.clip(0.6 * H, 8.0, 20.0))

        d_osm = np.zeros(nb); osm_ids = set()
        if OSMB is not None:
            from shapely.geometry import LineString
            for k in range(nb):
                a_ = xy_([uc[k]], [front[k] + tobs[k]])[0]; b_ = xy_([uc[k]], [front[k] + 60.0])[0]; ln = LineString([a_, b_])
                best = None
                for j in OSMT.query(ln):
                    seg = OSMB[int(j)].intersection(ln)
                    for gg in (getattr(seg, "geoms", None) or [seg]):
                        if gg.is_empty or gg.length < 0.5:
                            continue
                        cs = np.asarray(gg.coords); t_ = (cs - a_) @ n_in
                        if t_.min() <= 2.5 and (best is None or t_.max() > best[0]):
                            best = (float(t_.max()), int(j))
                if best and best[0] >= 3.0:
                    d_osm[k] = tobs[k] + best[0]; osm_ids.add(best[1])
            if (d_osm > 0).mean() < 0.3:
                d_osm[:] = 0.0; osm_ids = set()
            elif (d_osm > 0).any():

                d_osm[d_osm > 0] = float(np.median(d_osm[d_osm > 0]))

        g2d = np.zeros(nb); g2raw = np.zeros(nb); g2n = [0, 0]; g2free = 0.0
        if FP2_G2FLOOR and G2L.any():
            for k in range(nb):
                vv = np.arange(tobs[k], 60.0, 0.25); lab = Z.sample(G2L, xy_(np.full(len(vv), uc[k]), front[k] + vv))
                st_ = lab[(vv <= tobs[k] + 1.5) & (lab > 0)]
                if not len(st_):
                    continue
                L0 = st_[0]; gap = 0; last = None; lastf = None; frun = 0
                frv = LD.is_free(xy_(np.full(len(vv), uc[k]), front[k] + vv), H)
                for v_, l_, f_ in zip(vv, lab, frv):
                    if l_ == L0:
                        last = v_; gap = 0
                        frun = frun + 1 if f_ else 0
                        if frun == 8 and lastf is None:
                            lastf = v_ - 2.0
                    elif last is not None:
                        gap += 1
                        if gap > 4:
                            break
                if last is not None:
                    g2raw[k] = float(last) + 0.25; g2d[k] = g2raw[k] if lastf is None else max(float(lastf), float(tobs[k]))
                    inr = (vv <= last) & (lab == L0); g2n[0] += int(inr.sum()); g2n[1] += int((inr & frv).sum())

            g2free = g2n[1] / max(g2n[0], 1)
            if g2free < 0.25:
                g2d[:] = g2raw
        D = np.zeros(nb); basis = []; fcap = np.zeros(nb, bool)
        caps = dict(free=0, road=0)
        for k in range(nb):
            d = max(D_obs, d_osm[k]) if d_osm[k] >= 3.0 else (D_obs if D_obs >= 3.0 else D_def); vs = np.arange(tobs[k] + 0.5, max(40.0, d + 1.0), 0.5); P_ = xy_(np.full(len(vs), uc[k]), front[k] + vs)
            fr = LD.is_free(P_, H); run = 0
            for t_, f_ in zip(vs, fr):
                run = run + 1 if f_ else 0
                if run >= 2:
                    if t_ - 0.5 < d:
                        d = max(FREE_FLOOR, t_ - 0.5); caps["free"] += 1; fcap[k] = True
                    break
            rd = Z.sample(Z.road, xy_(np.full(len(vs), uc[k]), front[k] + vs)) > 0
            if D_obs < 3.0 and d_osm[k] < 3.0 and g2d[k] < 3.0 and rd.any() and not rd[0]:
                dr = float(vs[np.argmax(rd)])
                if 0.5 * dr < d:
                    d = max(FREE_FLOOR, 0.5 * dr); caps["road"] += 1
            D[k] = max(d, g2d[k], tobs[k])
        caps["g2_free_share"] = round(g2free, 3); caps["g2_bins"] = int((g2d > 0).sum()); caps["g2_cut"] = int((g2d > D + 0.5).sum()); caps["g2d_med"] = round(float(np.median(g2d[g2d > 0])), 1) if (g2d > 0).any() else 0.0

        dep = np.zeros(nb); stop = [""] * nb; OBJHIT = {}
        for k in range(nb):
            vs = np.arange(tobs[k], D[k] + 1e-6, DS)
            if len(vs) == 0:
                dep[k] = tobs[k]; continue
            col_road = Z.at(Z.road, xy_([uc[k]], [front[k] + 0.2])[0])
            reach = tobs[k]; why = ""
            for v_ in vs[1:]:
                hitk = None
                for du in (-0.2, 0.0, 0.2):
                    p = xy_([uc[k] + du], [front[k] + v_])[0]; ij = Z.ij(p)
                    if not (0 <= ij[0] < Z.n[0] and 0 <= ij[1] < Z.n[1]):
                        continue
                    if Z.corr[ij[0], ij[1]]:
                        hitk = "corridor"; break
                    if Z.road[ij[0], ij[1]]:
                        hitk = "road"; break
                    if FP1_SWB and Z.sw[ij[0], ij[1]] and v_ > tobs[k] + 1.0:
                        hitk = "sidewalk"; break
                    if BIG[ij[0], ij[1]] and not (BIG[ij[0], ij[1]] < len(ONAME) and ONAME[BIG[ij[0], ij[1]]].startswith("person:")):

                        hitk = "object"; OBJHIT[ONAME[BIG[ij[0], ij[1]]] if BIG[ij[0], ij[1]] < len(ONAME) else "wall/kept"] = OBJHIT.get(ONAME[BIG[ij[0], ij[1]]] if BIG[ij[0], ij[1]] < len(ONAME) else "wall/kept", 0) + 1; break
                    if SMALL[ij[0], ij[1]] and not (G2L[ij[0], ij[1]] and SMALL[ij[0], ij[1]] < len(ONAME) and ONAME[SMALL[ij[0], ij[1]]].startswith("tree:")):
                        hitk = "small"; break
                    if CLAIM[ij[0], ij[1]] >= 0 and CLAIM[ij[0], ij[1]] != g:
                        hitk = "building"; break
                    if ORIG[ij[0], ij[1]] >= 0 and ORIG[ij[0], ij[1]] != g:
                        hitk = "building_obs"; break
                if hitk:
                    why = hitk; break
                reach = v_
            dep[k] = reach; stop[k] = why

        notch = np.array([s == "small" for s in stop])
        base = dep.copy()
        if notch.any() and (~notch).any():
            base[notch] = np.interp(kk[notch], kk[~notch], dep[~notch])
            base[notch] = np.maximum(base[notch], dep[notch])
        segs = []; s0 = 0
        for k in range(1, nb + 1):
            tol = max(1.0, 0.15 * float(np.median(base[s0:k]))) if k > s0 else 1.0
            if k == nb or abs(base[k] - base[s0:k].min()) > tol or abs(base[k] - base[s0:k].max()) > tol:
                segs.append([s0, k]); s0 = k
        depth = np.zeros(nb)
        for b0, b1 in segs:
            depth[b0:b1] = max(base[b0:b1].min(), 0.0)

        for _ in range(4):
            runs = []; k = 0
            while k < nb:
                k1 = k
                while k1 < nb and abs(depth[k1] - depth[k]) < 1e-6:
                    k1 += 1
                runs.append((k, k1)); k = k1
            ch = False
            for ri, (r0, r1) in enumerate(runs):
                if (r1 - r0) * UB < 3.0 and len(runs) > 1:
                    nbv = ([depth[runs[ri - 1][0]]] if ri > 0 else []) + ([depth[runs[ri + 1][0]]] if ri + 1 < len(runs) else [])
                    if depth[r0] > max(nbv) + 1e-6:
                        depth[r0:r1] = max(nbv); ch = True
            if not ch:
                break

        if notch.any():
            k = 0
            while k < nb:
                if notch[k]:
                    k1 = k
                    while k1 < nb and notch[k1]:
                        k1 += 1
                    depth[k:k1] = np.minimum(depth[k:k1], dep[k:k1]); k = k1
                else:
                    k += 1

            for _ in range(3):
                k = 0; runs = []
                while k < nb:
                    k1 = k
                    while k1 < nb and abs(depth[k1] - depth[k]) < 1e-6:
                        k1 += 1
                    runs.append((k, k1)); k = k1
                for ri, (r0, r1) in enumerate(runs):
                    if (r1 - r0) * UB < 3.0:
                        nbv = [depth[runs[ri - 1][0]]] if ri > 0 else []
                        nbv += [depth[runs[ri + 1][0]]] if ri + 1 < len(runs) else []
                        if nbv and depth[r0] > max(nbv):
                            depth[r0:r1] = max(nbv)
        thin_run = depth < 3.0
        depth[thin_run] = tobs[thin_run]
        if (g2raw > 0).any():
            g2a = float(g2raw.sum()); cutf = float((g2raw - g2d).sum())
            if g2a * UB >= 20.0 and cutf / g2a > SHRINK_FLAG:
                rep.setdefault("shrunk_by_free", []).append(dict(id=main_f.id, ratio=round(cutf / g2a, 2), g2_area_m2=round(g2a * UB, 1), cut_m2=round(cutf * UB, 1)))

        cells = [xy_(np.full(5, uc[k]), front[k] + np.linspace(0, depth[k], 5)) for k in range(nb)]
        gz = LD.ground(np.concatenate(cells)); zb = float(gz.min()) - 0.2
        gmax = float(gz.max())

        maxd = float(depth.max())
        bid = main_f.id; ids = [f.id for f in fs]
        brec = dict(id=bid, members=ids, n_facades=len(fs), L=round(umax - umin, 1), H=round(H, 1), D_obs=round(D_obs, 1), D_def=round(D_def, 1),
                    side_evidence=side_why, caps=caps, knn=kinfo, osm_bins=int((d_osm > 0).sum()), osm_poly=sorted(osm_ids), support=round(float(np.mean([f.support for f in fs])), 2), max_depth=round(maxd, 1),
                    thin_runs_m=round(float(thin_run.sum() * UB), 1), stops={s: stop.count(s) for s in set(stop) if s}, obj_hits=OBJHIT, snapped_deg=[round(f.snapped, 1) for f in fs])
        nb_bld = sum(1 for s_ in stop if s_ in ("building", "building_obs"))
        if umax - umin < 3.0 and nb_bld < 0.5 * nb:

            for f in fs:
                w = json.loads(json.dumps(f.o)); w["category"] = "wall"; w["provenance"] = dict(src=f.o.get("provenance"), fp1_recat="stand-alone facade narrower than 3 m -> wall")
                out_objs.append(w); zfill(CLAIM, f.xy, g)
            brec["result"] = "wall (narrow < 3 m)"; rep["buildings"].append(brec); continue
        if maxd < 4.0 and nb_bld >= 0.5 * nb:

            tgt = {}
            for k in range(nb):
                for dv in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                    p = xy_([uc[k]], [front[k] + tobs[k] + dv])[0]; ij = Z.ij(p)
                    if 0 <= ij[0] < Z.n[0] and 0 <= ij[1] < Z.n[1]:
                        t_ = CLAIM[ij[0], ij[1]] if CLAIM[ij[0], ij[1]] >= 0 else ORIG[ij[0], ij[1]]
                        if t_ >= 0 and t_ != g:
                            tgt[t_] = tgt.get(t_, 0) + 1; break
            if tgt:
                PEND.append((g, max(tgt, key=tgt.get), fs)); brec["result"] = "absorbed (facade in front of another building)"; rep["buildings"].append(brec)
                for f in fs:
                    zfill(CLAIM, f.xy, g)
                continue
        if maxd < 3.0:
            if H <= 6.0:
                for f in fs:
                    w = json.loads(json.dumps(f.o)); w["category"] = "wall"; w["provenance"] = dict(src=f.o.get("provenance"), fp1_recat="footprint never reaches 3 m (blocked) and <= 6 m tall -> wall")
                    out_objs.append(w)
                brec["result"] = "wall (blocked < 3 m, h <= 6 m)"
            else:
                for f in fs:
                    out_objs.append(f.o)
                brec["result"] = "kept gold (blocked < 3 m)"
            rep["buildings"].append(brec)
            for f in fs:
                zfill(CLAIM, f.xy, g)
            continue

        R = np.array([[u[0], n_in[0], 0.0], [u[1], n_in[1], 0.0], [0.0, 0.0, 1.0]])
        if np.linalg.det(R) < 0:
            R[:, 1] *= -1
        def box(u0, u1, v0, v1, z0, z1, name, prov, ev):
            c = xy_([(u0 + u1) / 2], [(v0 + v1) / 2])[0]
            return dict(center=[float(c[0]), float(c[1]), float((z0 + z1) / 2)], size=[float(u1 - u0), float(v1 - v0), float(z1 - z0)], R=R.tolist(),
                        shape="box", role="body", name=name, provenance=prov, evidence=ev)
        parts = []; k = 0; ni = 0
        while k < nb:
            k1 = k + 1
            key_ = (round(front[k], 2), round(tobs[k], 2), round(obsd[k], 2), round(depth[k], 2), round(top[k], 2), bool(obs[k]))
            while k1 < nb and (round(front[k1], 2), round(tobs[k1], 2), round(obsd[k1], 2), round(depth[k1], 2), round(top[k1], 2), bool(obs[k1])) == key_:
                k1 += 1
            u0 = umin + k * UB; u1 = umin + k1 * UB; z1 = float(top[k])
            if z1 - zb < 1.0:
                k = k1; continue
            fo = own[k]
            vob = max(tobs[k], min(depth[k], obsd[k]))
            if obs[k]:
                parts.append(box(u0, u1, front[k], front[k] + vob, zb, z1, f"{bid}_obs{ni}", "observed",
                                 dict(src="gold facade / volume seed, snapped %.1f deg, LiDAR support %.2f" % (fo.snapped, fo.support) if fo else "gold facade")))
            else:
                parts.append(box(u0, u1, front[k], front[k] + tobs[k], zb, z1, f"{bid}_gap{ni}", "inferred",
                                 dict(kind="fp1_front_gap", basis="gap <= 3 m between collinear facades of one building, closed")))
            if depth[k] > vob + 0.05:
                bas = ("observed depth %.1f m (%s)" % (D_obs, ", ".join(side_why[:4]) or "gold volume")) if D_obs >= 3.0 else\
                      ("registered OSM/Overture footprint (nusc_xf refine) depth %.1f m, LiDAR free-space capped" % d_osm[k]) if d_osm[k] >= 3.0 else\
                      ("no side evidence: min(%s=%.1f, LiDAR free-space cap, 0.5 x next carriageway) floor %.0f m" % (("kNN type depth %s %s" % (CT[0], json.dumps(kinfo))) if kinfo else ("city prior " + CT[0] if ST else "clip(0.6H,8,20)"), D_def, FREE_FLOOR))
                parts.append(box(u0, u1, front[k] + vob, front[k] + depth[k], zb, z1, f"{bid}_inf{ni}", "inferred",
                                 dict(kind="fp1_footprint", basis=bas, depth_m=round(float(depth[k]), 2), stop=stop[k] or "target")))
            ni += 1; k = k1

        carved = []
        for cq, cz0, cz1, cid in CANOPY:
            cuv = uv(cq); cu0, cu1 = cuv[:, 0].min(), cuv[:, 0].max(); cv0, cv1 = cuv[:, 1].min(), cuv[:, 1].max()
            new = []
            for p in parts:
                pc = uv(np.asarray(p["center"][:2])[None])[0]; su, sv, sz = p["size"]
                u0, u1, v0, v1 = pc[0] - su / 2, pc[0] + su / 2, pc[1] - sv / 2, pc[1] + sv / 2; z0, z1 = p["center"][2] - sz / 2, p["center"][2] + sz / 2
                iu0, iu1, iv0, iv1 = max(u0, cu0 - 0.05), min(u1, cu1 + 0.05), max(v0, cv0 - 0.05), min(v1, cv1 + 0.05); iz0, iz1 = max(z0, cz0 - 0.05), min(z1, cz1 + 0.05)
                if iu1 - iu0 <= 0.01 or iv1 - iv0 <= 0.01 or iz1 - iz0 <= 0.01:
                    new.append(p); continue
                pieces = [(u0, iu0, v0, v1, z0, z1), (iu1, u1, v0, v1, z0, z1), (iu0, iu1, v0, iv0, z0, z1), (iu0, iu1, iv1, v1, z0, z1),
                          (iu0, iu1, iv0, iv1, z0, iz0), (iu0, iu1, iv0, iv1, iz1, z1)]
                for n_, (a0, a1, b0, b1, c0, c1) in enumerate(pieces):
                    if a1 - a0 > 0.05 and b1 - b0 > 0.05 and c1 - c0 > 0.05:
                        q2 = box(a0, a1, b0, b1, c0, c1, f"{p['name']}_c{n_}", p["provenance"], dict(p["evidence"], carved_around=cid)); new.append(q2)
                carved.append(cid)
            parts = new
        if carved:
            brec["carved_canopies"] = sorted(set(carved))
        if not parts:
            for f in fs:
                out_objs.append(f.o)
            brec["result"] = "kept gold (no parts)"; rep["buildings"].append(brec); continue
        env = GS_env(parts)
        ent = dict(id=bid, category="building", kind="static", parts=parts, boxes=[env],
                   provenance=dict(fp1=dict(tool="fp2_build.py (footprint -> LoD1, FP2)", members=ids, member_records=[f.o for f in fs], **{k_: v_ for k_, v_ in brec.items() if k_ not in ("id", "members")}),
                                   facade=fs[0].o.get("provenance")))
        if any(x["id"] == bid for x in rep.get("shrunk_by_free", [])):
            ent["flags"] = sorted(set(ent.get("flags", [])) | {"shrunk_by_free"})
        out_objs.append(ent); BUILT.append(ent); ENT_OF[g] = ent
        brec["result"] = "footprint"; brec["n_parts"] = len(parts); brec["zb"] = round(zb, 2); brec["ground_max"] = round(gmax, 2)
        rep["buildings"].append(brec)
        for k in range(nb):
            zfill(CLAIM, xy_([uc[k] - UB / 2, uc[k] + UB / 2, uc[k] + UB / 2, uc[k] - UB / 2], [front[k], front[k], front[k] + depth[k], front[k] + depth[k]]), g)
    def obb_part(xy, z0, z1, R_host, name, ev):

        L_, W_, uo, vo, co = GS.obb(xy); uh, vh = R_host[:2, 0], R_host[:2, 1]
        th = angd(math.degrees(math.atan2(uo[1], uo[0])), math.degrees(math.atan2(uh[1], uh[0])), 90.0)
        if th <= 3.0:
            R_ = R_host; aa = xy @ uh; bb = xy @ vh; L_, W_ = float(np.ptp(aa)), float(np.ptp(bb)); cc = uh * (aa.max() + aa.min()) / 2 + vh * (bb.max() + bb.min()) / 2
        else:
            R_ = np.array([[uo[0], -uo[1], 0.0], [uo[1], uo[0], 0.0], [0.0, 0.0, 1.0]]); cc = np.asarray(co, float)
        if W_ < 0.3:
            W_ = 0.3
        return dict(center=[float(cc[0]), float(cc[1]), (z0 + z1) / 2], size=[float(L_), float(W_), float(z1 - z0)], R=np.asarray(R_).tolist(), shape="box",
                    role="body", name=name, provenance="observed", evidence=ev)
    ABS = {g: t_ for g, t_, _ in PEND}
    def host_of(t_):
        seen = set()
        while t_ not in ENT_OF and t_ in ABS and t_ not in seen:
            seen.add(t_); t_ = ABS[t_]
        return ENT_OF.get(t_)
    def nearest_built(xy, dmax):
        best = None
        for e in BUILT:
            d_ = ent_dist(e, xy)
            if d_ <= dmax and (best is None or d_ < best[0]):
                best = (d_, e)
        return best[1] if best else None
    for g, t_, fs in PEND:
        e = host_of(t_)
        if e is None:
            e = nearest_built(np.concatenate([f.xy for f in fs]), 1.0)
        if e is None:
            for f in fs:
                out_objs.append(f.o)
            continue
        for f in fs:
            zb_ = min(f.zb, float(LD.ground(f.xy).min()) - 0.2)
            e["parts"].append(obb_part(f.xy, zb_, f.top, np.asarray(e["parts"][0]["R"], float), f"{e['id']}_abs_{f.id}",
                                       dict(src="gold facade absorbed by FP1: stands in front of this building's footprint")))
            e["provenance"]["fp1"].setdefault("absorbed", []).append(f.id)
        e["boxes"] = [GS_env(e["parts"])]

    from shapely.geometry import Polygon as _Pg, MultiPoint as _MP
    _CAN = [_Pg(cq).buffer(0) for cq, _z0, _z1, _cid in CANOPY if len(cq) >= 3]
    for o, dmax in PIERS:
        Q = np.concatenate([EZ.part_rect(p)[0] for p in EZ.parts_of(o)]); best = None
        _qh = _MP([tuple(map(float, x)) for x in Q]).convex_hull
        if FP2_PIERCAN and any(c_.distance(_qh) <= 0.5 for c_ in _CAN):
            continue
        for e in BUILT:
            d_ = ent_dist(e, Q)
            if d_ <= dmax and (best is None or d_ < best[0]):
                best = (d_, e)
        if best:
            e = best[1]
            if o.get("parts"):
                for p in o["parts"]:
                    p2 = dict(p); p2["name"] = f"{e['id']}_pier_{p.get('name', '')}"; p2.setdefault("provenance", "observed"); p2.setdefault("role", "body"); e["parts"].append(p2)
            else:
                Qp = np.asarray(o["poly"], float); z0_ = float(Qp[:, 2].min())
                e["parts"].append(obb_part(Qp[:, :2], z0_, z0_ + float(o["height"]), np.asarray(e["parts"][0]["R"], float), f"{e['id']}_pier_{o['id']}",
                                           dict(src="gold pier / thin slab absorbed by FP2 (stands against this building)")))
            e["provenance"]["fp1"].setdefault("absorbed", []).append(str(o["id"])); e["boxes"] = [GS_env(e["parts"])]
            out_objs = [x for x in out_objs if x is not o]

    if FP2_CLEAR:
        mine = set()
        for e in BUILT:
            pv = e["provenance"]["fp1"]; mine |= set(pv.get("members") or []) | set(pv.get("absorbed") or []) | {e["id"]}
        mine |= {w["id"] for w in WALLS}
        OBS = {}
        lays = [("base", objs)] + [(lay, (jl(inp.get(lay) or "", {}) or {}).get("objects", [])) for lay in ("vt", "ot")]
        for lay, L_ in lays:
            for o in L_:
                oid = str(o.get("id")); c = str(o.get("category", "")).lower()
                if oid in mine or any(g_ in c for g_ in GS.GROUNDC) or c in ("marking",) or o.get("kind") in ("dynamic", "human") or c in ("person", "pedestrian", "rider"):
                    continue
                if lay != "base" and c == "building":
                    continue
                rs = []
                if "tree" in c or "palm" in c:
                    crowns = []
                    for p in (o.get("parts") or []):
                        if p.get("shape") == "cyl" and max(p["size"][0], p["size"][1]) <= 1.2:
                            rs.append(EZ.part_rect(p))
                        elif "center" in p:
                            crowns.append(EZ.part_rect(p))
                    if crowns:

                        vt_ = 0.0; ov_ = 0.0
                        for qc, cz0, cz1 in crowns:
                            PC = _Pg(qc).buffer(0); vt_ += PC.area * (cz1 - cz0)
                            for e in BUILT:
                                for p in e["parts"]:
                                    if "center" in p:
                                        qp, pz0, pz1 = EZ.part_rect(p); dz_ = min(pz1, cz1) - max(pz0, cz0)
                                        if dz_ > 0:
                                            ov_ += _Pg(qp).buffer(0).intersection(PC).area * dz_
                        if FP2_CROWNCLR and vt_ > 0 and ov_ / vt_ > 0.45:
                            for qc, cz0, cz1 in crowns:
                                qc = np.asarray(qc, float); c0 = qc.mean(0); rs.append((c0 + 0.6 * (qc - c0), cz0, cz1))
                    if not (o.get("parts") or []) and o.get("boxes"):

                        b = o["boxes"][0]; cb = np.asarray(b["center"], float); szb = np.abs(np.asarray(b["size"], float)); r_ = 0.2
                        z0b = cb[2] - szb[2] / 2
                        rs.append((np.array([[cb[0] - r_, cb[1] - r_], [cb[0] + r_, cb[1] - r_], [cb[0] + r_, cb[1] + r_], [cb[0] - r_, cb[1] + r_]]), z0b, z0b + 0.4 * szb[2]))

                        qb, bz0, bz1 = EZ.part_rect(b); PB = _Pg(qb).buffer(0); vb = max(PB.area * (bz1 - bz0), 1e-6); ov_ = 0.0
                        for e in BUILT:
                            for p in e["parts"]:
                                if "center" in p:
                                    qp, pz0, pz1 = EZ.part_rect(p); dz_ = min(pz1, bz1) - max(pz0, bz0)
                                    if dz_ > 0:
                                        ov_ += _Pg(qp).buffer(0).intersection(PB).area * dz_
                        if FP2_CROWNCLR and ov_ / vb > 0.5:
                            rs.append((np.asarray(qb, float), bz0, bz1))
                else:
                    for p in EZ.parts_of(o):
                        try:
                            rs.append(EZ.part_rect(p))
                        except Exception:
                            pass
                if rs:
                    OBS.setdefault(oid, []).extend([(np.asarray(q, float), float(z0), float(z1)) for q, z0, z1 in rs])
        if FP2_PEDSTOP and BUILT:

            from shapely.ops import unary_union as _uu
            UB_ = _uu([_Pg(EZ.part_rect(p)[0]).buffer(0) for e in BUILT for p in e["parts"] if "center" in p]).buffer(0.3)
            for o in objs:
                if not (o.get("kind") == "human" or str(o.get("category", "")).lower() in ("person", "pedestrian")) or not o.get("boxes"):
                    continue
                runs_ = [[]]
                for bx in o["boxes"]:
                    try:
                        q_, z0_, z1_ = EZ.part_rect(bx)
                    except Exception:
                        continue
                    if UB_.intersects(_Pg(q_).buffer(0)):
                        runs_[-1].append((q_, z0_, z1_))
                    elif runs_[-1]:
                        runs_.append([])
                for rn in runs_:
                    if rn:
                        OBS.setdefault(str(o.get("id")), []).append((np.concatenate([x[0] for x in rn]), float(min(x[1] for x in rn)) - 1.0, float(max(x[2] for x in rn))))
        rep["clear"] = {}
        for e in BUILT:
            new, hit = carve_parts(e["parts"], [(q, z0, z1, oid) for oid, L_ in OBS.items() for q, z0, z1 in L_])
            if hit:
                e["parts"] = new; e["boxes"] = [GS_env(new)]; rep["clear"][e["id"]] = sorted(hit)
                e["provenance"]["fp1"]["carved_obstacles"] = sorted(hit)

    if FP2_TREEYIELD:
        TRS = {}
        for lay, L_ in [("base", objs)] + [(lay, (jl(inp.get(lay) or "", {}) or {}).get("objects", [])) for lay in ("vt", "ot")]:
            for o in L_:
                if str(o.get("category", "")).lower() in ("tree", "palm tree", "palm"):
                    TRS[str(o.get("id"))] = o
        rep["tree_yield"] = bld_tree_yield(out_objs, list(TRS.values()), K)

    chk = dict(n_buildings=len(BUILT), floating=0, thin_body=0, non_right=0)
    for e in BUILT:
        R0 = np.asarray(e["parts"][0]["R"])
        for p in e["parts"]:
            if np.abs(np.asarray(p["R"]) - R0).max() > 1e-6:
                chk["non_right"] += 1
        inf = [p for p in e["parts"] if p["provenance"] == "inferred" and p["evidence"].get("kind") == "fp1_footprint"]
        chk["thin_body"] += sum(1 for p in inf if min(p["size"][0], p["size"][1]) < 1.0)
    for b in rep["buildings"]:
        if b.get("zb") is not None and b["zb"] > b.get("ground_max", 1e9):
            chk["floating"] += 1
    rep["selfcheck"] = chk; rep["secs"] = round(time.time() - t0, 1)
    if M360.on():
        rep["gm360"] = dict(cams="all", code=M360.CODE_VERSION, seeds=G360_REP, rays=M360.rays_path(K, ""), sem=M360.sem_path(K, ""))
    sc["objects"] = out_objs
    json.dump(sc, open(f"{a.out}/scene.json", "w"))
    json.dump(rep, open(f"{a.out}/build_report.json", "w"), indent=1, default=float)

    try:
        img = Z.render()
        for e in BUILT:
            for p in e["parts"]:
                Z.draw_part(img, p, (40, 40, 220) if p["provenance"] == "inferred" else (60, 60, 60), inferred=p["provenance"] == "inferred")
        for w in WALLS:
            pass
        allp = np.concatenate([EZ.part_rect(p)[0] for e in BUILT for p in e["parts"]]) if BUILT else None
        if allp is not None:
            ij = Z.ij(allp); i0, j0 = np.maximum(ij.min(0) - 40, 0); i1, j1 = np.minimum(ij.max(0) + 40, Z.n - 1)
            img = img[i0:i1, j0:j1]
        cv2.imwrite(f"{a.out}/top.png", img[::-1, :] if False else img)
    except Exception as ex:
        print("top view failed", ex)
    print(K, "facades", nF, "buildings", len(BUILT), "walls", len(WALLS), "kept", len(KEPT), "selfcheck", chk, "secs", rep["secs"], flush=True)

FP2_TREEYIELD = int(os.environ.get("FP2_TREEYIELD", 1))

def bld_tree_yield(out_objs, trees, K):

    import zlib as _z
    sys.path.insert(0, f"{P}/code/blockout_gold/gold_seqrun_v20/object_tmpl")
    import merge_gold3 as M
    from shapely.geometry import Polygon as _Pg2, box as _sbox
    log = []
    def seed(s):
        M.RNG = np.random.default_rng(_z.crc32(s.encode()))
    TG = []
    for t in trees:
        try:
            S = M.solids(t)
            if S:
                TG.append((t, M.geom(t), M.trunk_solids(t)))
        except Exception:
            pass
    if not TG:
        return log
    def conflict(gT, tr, E, key):
        try:
            gE = M.geom(E)
        except Exception:
            return None
        if not (np.all(gT[5][0] <= gE[5][1]) and np.all(gE[5][0] <= gT[5][1])):
            return (0.0, 0.0, 0.0)
        seed(key); ov = M.pair_ov(gT, gE); sh = M.share_inside(tr, gE) if tr else 0.0
        return (sh, ov / max(gT[1], 1e-6), ov)
    def bad(c):
        return c is not None and c[0] > 0.05
    def lim(ext):
        return min(4.0, 0.4 * ext, ext - 3.0)
    for E in out_objs:
        if str(E.get("category", "")).lower() not in ("building", "house"):
            continue
        is_poly = M.prism(E); has_parts = bool(E.get("parts")) and not is_poly
        if not (is_poly or has_parts):
            continue
        try:
            gE0 = M.geom(E)
        except Exception:
            continue
        lo, hi = gE0[5]
        near = [x for x in TG if np.all(x[1][5][0] <= hi + 0.1) and np.all(lo - 0.1 <= x[1][5][1])]
        for t, gT, tr in near:
            tid = str(t.get("id")); key = f"{K}|{E['id']}|{tid}"
            c0 = conflict(gT, tr, E, key)
            if not bad(c0):
                continue
            tlo, thi = gT[5]; best = None
            if is_poly:
                V = np.asarray(E["poly"], float); z0 = float(V[:, 2].min()) if V.shape[1] > 2 else 0.0; PG = _Pg2(V[:, :2]).buffer(0)
                ring = np.asarray(PG.exterior.coords)[:-1] if PG.geom_type == "Polygon" else None
                if ring is None:
                    continue
                cen = np.asarray(PG.centroid.coords[0])
                for i in range(len(ring)):
                    a_, b_ = ring[i], ring[(i + 1) % len(ring)]; e_ = b_ - a_; L_ = float(np.linalg.norm(e_))
                    if L_ < 1.0:
                        continue
                    n_ = np.array([-e_[1], e_[0]]) / L_
                    if (cen - a_) @ n_ < 0:
                        n_ = -n_
                    ext = float(((ring - a_) @ n_).max())
                    for d in np.arange(0.25, lim(ext) + 1e-6, 0.25):
                        far = 1e3; tq = e_ / L_
                        H_ = _Pg2([a_ + n_ * d - tq * far, a_ + n_ * d + tq * far, a_ + n_ * far + tq * far, a_ + n_ * far - tq * far])
                        Q = PG.intersection(H_)
                        if Q.geom_type != "Polygon" or Q.area < 1.0:
                            break
                        E2 = dict(E); E2["poly"] = [[float(x), float(y), z0] for x, y in np.asarray(Q.exterior.coords)[:-1]]
                        if not bad(conflict(gT, tr, E2, key)):
                            cost = (PG.area - Q.area) * float(E.get("height") or 1.0)
                            if best is None or cost < best[0]:
                                best = (cost, dict(poly=E2["poly"]), dict(edge=i, d=round(float(d), 2)))
                            break
            else:
                parts = E["parts"]
                for pi, p in enumerate(parts):
                    if p.get("shape", "box") != "box" or "center" not in p:
                        continue
                    q, pz0, pz1 = EZ.part_rect(p)
                    if q[:, 0].max() < tlo[0] or q[:, 0].min() > thi[0] or q[:, 1].max() < tlo[1] or q[:, 1].min() > thi[1] or pz1 < tlo[2] or pz0 > thi[2]:
                        continue
                    R = np.asarray(p["R"], float); su, sv, sz = [abs(x) for x in p["size"]]
                    for ax, sg in ((0, 1), (0, -1), (1, 1), (1, -1)):
                        ext = su if ax == 0 else sv
                        for d in np.arange(0.25, lim(ext) + 1e-6, 0.25):
                            p2 = dict(p); s2 = [su, sv, sz]; s2[ax] = ext - d; c2 = np.asarray(p["center"], float) - sg * R[:, ax] * d / 2
                            p2["center"] = c2.tolist(); p2["size"] = s2
                            E2 = dict(E); E2["parts"] = parts[:pi] + [p2] + parts[pi + 1:]
                            if not bad(conflict(gT, tr, E2, key)):
                                cost = d * (sv if ax == 0 else su) * sz * (2.0 if p.get("provenance") == "observed" else 1.0)
                                if best is None or cost < best[0]:
                                    best = (cost, dict(pi=pi, part=p2), dict(part=p.get("name"), axis=ax, side=sg, d=round(float(d), 2)))
                                break
            rec = dict(building=str(E["id"]), tree=tid, before=[round(x, 3) for x in c0])
            if best is None:
                rec["result"] = "unresolved (left to tree_yield_post)"; log.append(rec); continue
            if is_poly:
                E["poly"] = best[1]["poly"]
            else:
                p2 = best[1]["part"]; p2["evidence"] = dict(p2.get("evidence") or {}, tree_yield=dict(tree=tid, inferred=True, **best[2]))
                E["parts"] = E["parts"][:best[1]["pi"]] + [p2] + E["parts"][best[1]["pi"] + 1:]
                if E.get("boxes"):
                    E["boxes"] = [GS_env([x for x in E["parts"] if "center" in x and x.get("shape", "box") == "box"] or E["parts"])]
            pv = E.setdefault("provenance", {})
            if not isinstance(pv, dict):
                E["provenance"] = pv = dict(src=pv)
            pv.setdefault("fp2_tree_yield", []).append(dict(tree=tid, inferred=True, **best[2]))
            rec.update(result="face retreat", **best[2]); rec["after"] = [round(x, 3) for x in conflict(gT, tr, E, key)]; log.append(rec)
    return log

def ent_dist(e, xy):

    from shapely.geometry import Polygon, MultiPoint
    from shapely.ops import unary_union
    U = unary_union([Polygon(EZ.part_rect(p)[0]) for p in e["parts"] if "center" in p or "poly" in p])
    G = MultiPoint([tuple(map(float, x)) for x in np.asarray(xy)[:, :2]]).convex_hull
    return float(U.distance(G))

def carve_parts(parts, rects, min_ov=0.02, sliver=0.25):

    hit = set()
    for q, cz0, cz1, cid in rects:
        qc = q.mean(0); rq = float(np.linalg.norm(q - qc, axis=1).max())
        new = []
        for p in parts:
            if p.get("shape", "box") != "box" or "center" not in p:
                new.append(p); continue
            R = np.asarray(p["R"], float); ux, uy = R[:2, 0], R[:2, 1]; c = np.asarray(p["center"], float); su, sv, sz = [abs(x) for x in p["size"]]
            if np.linalg.norm(qc - c[:2]) > rq + 0.5 * math.hypot(su, sv) + 0.05:
                new.append(p); continue
            a = (q - c[:2]) @ ux; b = (q - c[:2]) @ uy
            u0, u1, v0, v1, z0, z1 = -su / 2, su / 2, -sv / 2, sv / 2, c[2] - sz / 2, c[2] + sz / 2
            iu0, iu1, iv0, iv1 = max(u0, a.min()), min(u1, a.max()), max(v0, b.min()), min(v1, b.max()); iz0, iz1 = max(z0, cz0), min(z1, cz1)
            if iu1 - iu0 <= 0.01 or iv1 - iv0 <= 0.01 or iz1 - iz0 <= 0.01 or (iu1 - iu0) * (iv1 - iv0) * (iz1 - iz0) < min_ov:
                new.append(p); continue

            sh = []
            if iu0 <= u0 + 0.01 and iu1 - u0 <= 0.6: sh.append(((iu1 - u0) * sv, (iu1, u1, v0, v1)))
            if iu1 >= u1 - 0.01 and u1 - iu0 <= 0.6: sh.append(((u1 - iu0) * sv, (u0, iu0, v0, v1)))
            if iv0 <= v0 + 0.01 and iv1 - v0 <= 0.6: sh.append(((iv1 - v0) * su, (u0, u1, iv1, v1)))
            if iv1 >= v1 - 0.01 and v1 - iv0 <= 0.6: sh.append(((v1 - iv0) * su, (u0, u1, v0, iv0)))
            if sh:
                a0_, a1_, b0_, b1_ = min(sh, key=lambda t: t[0])[1]; pieces = [(a0_, a1_, b0_, b1_, z0, z1)]
            else:
                pieces = [(u0, iu0, v0, v1, z0, z1), (iu1, u1, v0, v1, z0, z1), (iu0, iu1, v0, iv0, z0, z1), (iu0, iu1, iv1, v1, z0, z1),
                          (iu0, iu1, iv0, iv1, z0, iz0), (iu0, iu1, iv0, iv1, iz1, z1)]
            for n_, (a0, a1, b0, b1, c0, c1) in enumerate(pieces):
                if a1 - a0 >= sliver and b1 - b0 >= sliver and c1 - c0 >= sliver:
                    cc = c[:2] + ux * (a0 + a1) / 2 + uy * (b0 + b1) / 2
                    p2 = dict(p); p2["center"] = [float(cc[0]), float(cc[1]), float((c0 + c1) / 2)]; p2["size"] = [float(a1 - a0), float(b1 - b0), float(c1 - c0)]
                    p2["name"] = f"{p.get('name', 'p')}_k{n_}"; p2["evidence"] = dict(p.get("evidence") or {}, cleared_around=cid); new.append(p2)
            hit.add(cid)
        parts = new
    return parts, hit

def GS_env(parts):
    R = np.asarray(parts[0]["R"], float); pts = []
    for p in parts:
        c = np.asarray(p["center"]); s = np.asarray(p["size"]); Rp = np.asarray(p["R"], float)
        for i in (-1, 1):
            for j in (-1, 1):
                for k in (-1, 1):
                    pts.append(c + Rp @ (s * np.array([i, j, k]) / 2))
    loc = np.array(pts) @ R; lo, hi = loc.min(0), loc.max(0)
    if hi[0] - lo[0] > hi[1] - lo[1]:

        R = np.c_[R[:, 1], -R[:, 0], R[:, 2]]; lo, hi = np.array([lo[1], -hi[0], lo[2]]), np.array([hi[1], -lo[0], hi[2]])
    return dict(frame=-1, center=(R @ ((lo + hi) / 2)).tolist(), size=(hi - lo).tolist(), R=R.tolist())

if __name__ == "__main__":
    main()
