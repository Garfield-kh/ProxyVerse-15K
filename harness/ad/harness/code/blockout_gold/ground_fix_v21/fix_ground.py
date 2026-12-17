#!/usr/bin/env python
"""ground_fix_v21 (plan b, deterministic post-process, no teacher): rebuild the GROUND layer of a delivered AD blockout.
  road     : region = official map drivable area (nuScenes) / teacher road snapped to the map road_edge (Waymo); height = one smooth
             surface fitted to the LiDAR road ground (IRLS + 2nd-difference regulariser on a 2 m grid), beyond 30 m capped against the
             extrapolated near-road plane (|dev| <= max(1 m, 3 % of the extrapolation distance)); ground points > 1 m above that plane
             (overpass deck, vehicle roofs) are filtered first (ground_filtered.npz, original kept).
  curb     : fixed-width strip along the road edge line (parallel offset of the smoothed edge), top = sidewalk top, side face = the
             measured step; omitted where the measured step < 3 cm (flush).
  sidewalk : runs along the edge; outline = parallel offsets of the edge line (curb outer edge -> + width), width = robust median of the
             measured width (nuScenes: map walkway polygons; Waymo: lidar_seg sidewalk points), piecewise constant, changes only where the
             measured width really changes; height = road edge height + measured step + measured cross-fall (IRLS on LiDAR, planters /
             grass edges rejected).
  terrain  : the rest of the delivered ground footprint, coarse 6 m tiles, height = smooth fit to the LiDAR ground (coarser regulariser),
             snapped to the neighbouring sidewalk / road where within 15 cm.
  markings / crosswalks re-laid on the new surface (same offset), small static objects (poles, trees, signs ...) re-grounded;
  people / vehicles / buildings untouched.
  python fix_ground.py --key KEY [--out DIR]"""
import argparse, json, math, os, sys, time
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, MultiPolygon, box, Point
from shapely.ops import unary_union, split, linemerge
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gf_common as C

PAR = dict(curb_w=0.25,            # curb strip width (typical ~0.15-0.30 m); not measurable at nuScenes LiDAR density
           edge_sigma=1.0,         # Gaussian smoothing of the map edge line (m), removes vertex jogs, keeps the road geometry
           near=30.0,              # m from the camera path = "near" (reliable LiDAR)
           over=1.0,               # ground points this far above the extrapolated near plane are not ground (overpass / roof)
           flush=0.03,             # measured step below this = flush, no curb face
           road_h=2.0, road_lam=1.0, ter_h=2.0, ter_lam=0.1, step_knot=5.0, step_lam=0.5, sw2_h=3.0, sw2_lam=20.0,
           max_gap=8.0,            # sidewalk may be set back from the curb by a verge up to this (m); verge = terrain
           min_width=0.6,
           w_tol=0.4, g_tol=0.6,   # a width / set-back change is kept only if the measurement moves by more than this for >= 10 m          # measured sidewalk narrower than this is not a walkable sidewalk -> verge / terrain
           road_tile=12.0, ter_tile=2.0, run_chunk=15.0, snap=0.15,
           skirt=0.30,             # slab thickness of sidewalk / terrain: side faces close the small height seams between neighbours
           sw2_away=1.5,           # kept only >= this far from the parallel runs: no wavy reference outline glued onto a straight run
           sw2_open=0.75, sw2_min_area=10.0)   # reference sidewalk away from any mapped edge (> zone m) is kept, cleaned


# ------------------------------------------------------------------ geometry helpers
def resample(q, step):
    q = np.asarray(q, float)[:, :2]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    if d[-1] < step:
        return q[[0, -1]] if len(q) > 1 else q
    s = np.linspace(0, d[-1], int(round(d[-1] / step)) + 1)
    return np.c_[np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])]


def smooth(q, sig, closed=False):
    if sig <= 0 or len(q) < 5:
        return q
    mode = "wrap" if closed else "nearest"
    r = ndimage.gaussian_filter1d(q, sig, axis=0, mode=mode)
    if not closed:
        r[0], r[-1] = q[0], q[-1]
    return r


def normals(q):
    t = np.gradient(q, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.c_[-t[:, 1], t[:, 0]]          # left normal


def polys_of(g):
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    if hasattr(g, "geoms"):
        return [p for x in g.geoms for p in polys_of(x)]
    return []


def no_holes(p, depth=0):
    """split a polygon until no interiors (scene poly format has no holes)"""
    if not p.interiors or depth > 30:
        return [p]
    cx = p.interiors[0].centroid.x; x0, y0, x1, y1 = p.bounds
    a = p.intersection(box(x0 - 1, y0 - 1, cx, y1 + 1)); b = p.intersection(box(cx, y0 - 1, x1 + 1, y1 + 1))
    return [r for q in polys_of(a) + polys_of(b) for r in no_holes(q, depth + 1)]


def tiles(g, size, min_area=0.02):
    out = []
    for p in polys_of(g):
        for q in no_holes(p):
            x0, y0, x1, y1 = q.bounds
            if x1 - x0 <= size * 1.2 and y1 - y0 <= size * 1.2:
                out.append(q); continue
            for gx in np.arange(math.floor(x0 / size) * size, x1, size):
                for gy in np.arange(math.floor(y0 / size) * size, y1, size):
                    c = q.intersection(box(gx, gy, gx + size, gy + size))
                    out += [r for r in polys_of(c)]
    res = []
    for p in out:
        for q in no_holes(p):
            q = shapely.make_valid(q.simplify(0.0))
            for r in polys_of(q):
                if r.area >= min_area:
                    res.append(r)
    return res


def U(geoms):
    """unary_union with a precision-grid fallback (GEOS topology exceptions on raster-made input)"""
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    try:
        return unary_union(geoms)
    except Exception:
        return unary_union([shapely.set_precision(shapely.make_valid(g), 1e-3) for g in geoms])


def POLY(g):
    """polygonal part only, valid"""
    return unary_union(polys_of(shapely.make_valid(g))) if g is not None and not g.is_empty else Polygon()


def DIFF(a, b):
    try:
        return a.difference(b)
    except Exception:
        try:
            return POLY(a).buffer(0).difference(POLY(b).buffer(0))
        except Exception:
            return shapely.set_precision(POLY(a), 1e-2).difference(shapely.set_precision(POLY(b), 1e-2))


def ring_xy(p):
    c = np.asarray(p.exterior.coords)[:-1, :2]
    # drop duplicate / collinear vertices
    keep = np.ones(len(c), bool)
    for i in range(len(c)):
        a, b, d = c[i - 1], c[i], c[(i + 1) % len(c)]
        if np.linalg.norm(b - a) < 1e-4:
            keep[i] = False
    return c[keep]


# ------------------------------------------------------------------ smooth height field on a grid
class Field:
    def __init__(self, lo, hi, h):
        self.lo = np.asarray(lo, float); self.h = h
        self.nx = int(math.ceil((hi[0] - lo[0]) / h)) + 2; self.ny = int(math.ceil((hi[1] - lo[1]) / h)) + 2
        self.z = None

    def wts(self, xy):
        u = (xy - self.lo) / self.h; i = np.clip(np.floor(u[:, 0]).astype(int), 0, self.nx - 2); j = np.clip(np.floor(u[:, 1]).astype(int), 0, self.ny - 2)
        fx = np.clip(u[:, 0] - i, 0, 1); fy = np.clip(u[:, 1] - j, 0, 1)
        idx = np.stack([j * self.nx + i, j * self.nx + i + 1, (j + 1) * self.nx + i, (j + 1) * self.nx + i + 1], 1)
        w = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], 1)
        return idx, w

    def fit(self, xyz, lam, delta, iters=5, w0=None):
        n = self.nx * self.ny; idx, w = self.wts(xyz[:, :2]); m = len(xyz)
        A = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(m), 4), idx.ravel())), shape=(m, n))
        rows, cols, vals = [], [], []; r = 0
        I = np.arange(n).reshape(self.ny, self.nx)
        for a, b, c in ((I[:, :-2], I[:, 1:-1], I[:, 2:]), (I[:-2], I[1:-1], I[2:])):
            k = a.size; rr = np.arange(r, r + k); r += k
            rows += [rr, rr, rr]; cols += [a.ravel(), b.ravel(), c.ravel()]; vals += [np.ones(k), -2 * np.ones(k), np.ones(k)]
        a, b, c, d = I[:-1, :-1], I[:-1, 1:], I[1:, :-1], I[1:, 1:]; k = a.size; rr = np.arange(r, r + k); r += k
        rows += [rr] * 4; cols += [a.ravel(), b.ravel(), c.ravel(), d.ravel()]; vals += [np.ones(k), -np.ones(k), -np.ones(k), np.ones(k)]
        Lr = sparse.csr_matrix((np.concatenate(vals) * math.sqrt(2) ** 0, (np.concatenate(rows), np.concatenate(cols))), shape=(r, n))
        LtL = (Lr.T @ Lr) * lam + sparse.identity(n) * 1e-6
        wt = np.ones(m) if w0 is None else w0.copy(); z = xyz[:, 2]
        for it in range(iters):
            W = sparse.diags(wt); x = spsolve((A.T @ W @ A + LtL).tocsc(), A.T @ (wt * z))
            res = z - A @ x; wt = (np.ones(m) if w0 is None else w0) * np.minimum(1.0, delta / np.maximum(np.abs(res), 1e-6))
        self.z = x; self.res = res
        return self

    def __call__(self, xy):
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]; idx, w = self.wts(xy)
        return (self.z[idx] * w).sum(1)


def cell_medians(P, cell):
    k = np.floor(P[:, :2] / cell).astype(np.int64); lin = k[:, 0] * 1000003 + k[:, 1]
    o = np.argsort(lin, kind="stable"); lin = lin[o]; Q = P[o]; u, st, cnt = np.unique(lin, return_index=True, return_counts=True)
    med = np.array([np.median(Q[s:s + c, 2]) for s, c in zip(st, cnt)])
    xy = np.array([Q[s:s + c, :2].mean(0) for s, c in zip(st, cnt)])
    return np.c_[xy, med], cnt


def near_plane_fn(Gnear, h=4.0, K=600):
    """E(xy): robust local plane of the NEAR (<= 30 m) road ground closest to xy (as ground_quality.py), on a 4 m lattice"""
    NP, _ = cell_medians(Gnear, 1.0); kn = cKDTree(NP[:, :2]); K = min(K, len(NP))
    cache = {}

    def E(xy):
        xy = np.atleast_2d(xy)[:, :2]; key = np.round(xy / h).astype(np.int64); out = np.zeros(len(xy)); dist = np.zeros(len(xy))
        uk, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
        todo = [i for i, k in enumerate(map(tuple, uk)) if k not in cache]
        if todo:
            ctr = uk[todo] * h; dd, ii = kn.query(ctr, k=K)
            for t, c, d_, i_ in zip(todo, ctr, dd, ii):
                q = NP[i_]; Aq = np.c_[q[:, 0] - c[0], q[:, 1] - c[1], np.ones(len(q))]; b = np.linalg.lstsq(Aq, q[:, 2], rcond=None)[0]
                for _ in range(4):
                    e = q[:, 2] - Aq @ b; w = np.minimum(1, 0.1 / np.maximum(np.abs(e), 1e-3)); b = np.linalg.lstsq(Aq * w[:, None], q[:, 2] * w, rcond=None)[0]
                cache[tuple(uk[t])] = (c, b, d_[0])
        for t, k in enumerate(map(tuple, uk)):
            c, b, d0 = cache[k]; m = inv == t
            out[m] = b[2] + b[0] * (xy[m, 0] - c[0]) + b[1] * (xy[m, 1] - c[1]); dist[m] = d0
        return out, dist
    return E


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--out"); ap.add_argument("--src", help="input scene instead of the delivered one (fix_all_v21: 0103 moved into the v2far frame)"); a = ap.parse_args()
    key = a.key; ds = key.split("_")[0]; t0 = time.time(); out = a.out or f"{C.OUT}/{key}"; os.makedirs(out, exist_ok=True)
    PAR.update(json.loads(os.environ.get("GF_PAR", "{}")))      # parameter sweeps only (written to fix_log / scene)
    src = a.src or C.delivered(key); sc = C.jl(src); cam = C.cam_path(sc); M = C.map_layers(key)
    G = np.load(f"{C.adref_dir(key)}/ground.npz")["G"].astype(np.float64)
    log = dict(key=key, src=src, par=PAR, ds=ds)
    kcam = cKDTree(cam[:, :2]); dcam = lambda xy: kcam.query(np.atleast_2d(xy)[:, :2])[0]
    # ---- old ground footprint (ROI) and old road
    gcat = set(C.GROUND_CATS) - {"marking", "crosswalk"}
    old = [o for o in sc["objects"] if "poly" in o and str(o.get("category", "")).lower() in gcat and len(o["poly"]) >= 3]
    opoly = []
    for o in old:
        p = Polygon(np.asarray(o["poly"], float)[:, :2])
        if not p.is_valid:
            p = shapely.make_valid(p)
        opoly.append((str(o["category"]).lower(), p))
    ROI = U([p for c, p in opoly]).buffer(1.0).buffer(-1.0).simplify(0.3)      # closes slits, removes the raster staircase of the outer extent
    cwx = [Polygon(np.asarray(o["poly"], float)[:, :2]).buffer(0) for o in sc["objects"] if "poly" in o and o.get("category") == "crosswalk" and len(o["poly"]) >= 3]
    R0 = U([p for c, p in opoly if c in ("road", "drivable_area", "lane", "parking", "carpark")] + cwx).buffer(0.75).buffer(-1.5).buffer(0.75).simplify(0.25)
    OLDSW = U([p for c, p in opoly if c in ("sidewalk", "walkway", "path", "curb")])
    shapely.prepare(OLDSW)
    log["old"] = dict(roi_m2=round(ROI.area), road_m2=round(R0.area), sidewalk_m2=round(OLDSW.area), n_ground_polys=len(old))
    # ---- edge lines (smoothed), outward normals, road base region
    edges = []
    if ds == "nuscenes":
        D = unary_union([Polygon(e, holes=h).buffer(0) for e, h in M["road"]])
        shapely.prepare(D)
        bnd = D.boundary.intersection(ROI.buffer(25))
        lines = [g for g in (bnd.geoms if hasattr(bnd, "geoms") else [bnd]) if isinstance(g, LineString) and not g.is_empty and g.length > 0]
        if lines:
            lines = linemerge(lines); lines = list(lines.geoms) if hasattr(lines, "geoms") else [lines]
        for L in lines:
            if L.length < 6:
                continue
            q = np.asarray(L.coords)[:, :2]; closed = np.linalg.norm(q[0] - q[-1]) < 1e-6
            q = smooth(resample(q, 0.5), PAR["edge_sigma"] / 0.5, closed)
            n = normals(q); test = q + 0.6 * n
            inside = shapely.contains_xy(D, test[:, 0], test[:, 1])
            sgn = -1.0 if inside.mean() > 0.5 else 1.0          # outward = away from the drivable area
            edges.append(dict(xy=q, n=n * sgn, sgn=sgn, kind="drivable_area boundary"))
        Rbase = D.intersection(ROI).union(R0.difference(D.buffer(10)))
        W = unary_union([Polygon(e, holes=h).buffer(0) for e, h in M["walkway"]]) if M["walkway"] else Polygon()
        shapely.prepare(W)
    else:
        lanes = np.concatenate([q[:, :2] for q in M["lanes"]]); kl = cKDTree(lanes)
        for q0, typ in zip(M["road_edge"], M["road_edge_type"]):
            q = resample(q0[:, :2], 0.5)
            if len(q) < 8:
                continue
            q = smooth(q, PAR["edge_sigma"] / 0.5); n = normals(q)
            da = kl.query(q + 3 * n)[0]; db = kl.query(q - 3 * n)[0]
            sgn = -1.0 if np.median(da) < np.median(db) else 1.0   # lanes on the left -> outward = right
            if min(da.min(), db.min()) > 25:
                continue
            edges.append(dict(xy=q, n=n * sgn, sgn=sgn, kind=f"waymo road_edge {typ}"))
        pk = np.load(f"{C.staging(key)}/materials/points.npz"); PP = pk["P"].astype(np.float64); LS = pk["lidar_seg"].astype(int)
        D = None; W = None
    # keep edges near the delivered ground
    shapely.prepare(ROI)
    edges = [e for e in edges if shapely.contains_xy(ROI.buffer(8), e["xy"][:, 0], e["xy"][:, 1]).mean() > 0.2]
    for e in edges:
        e["line"] = LineString(e["xy"]); e["s"] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e["xy"], axis=0), axis=1))]
    log["n_edges"] = len(edges)
    # ---- curb offset (Waymo: lidar_seg curb points relative to the map edge line)
    tc = 0.0
    if ds == "waymo" and edges:
        allxy = np.concatenate([e["xy"] for e in edges]); alln = np.concatenate([e["n"] for e in edges]); ke = cKDTree(allxy)
        cp = PP[LS == 17]; dd, ii = ke.query(cp[:, :2]); m = dd < 1.5
        if m.sum() > 50:
            tt = ((cp[m, :2] - allxy[ii[m]]) * alln[ii[m]]).sum(1); tc = float(np.median(tt))
        log["curb_t_median_lidarseg"] = round(tc, 3); log["n_curb_pts"] = int(m.sum())
    # curb face position relative to the edge line, measured: step-function fit of LiDAR ground height across all edges near the camera
    # path (height relative to the local road level 0.6-2 m inside the edge, per 5 m of edge)
    t_face, face_info = None, {}
    if edges:
        dx = np.concatenate([e["xy"] for e in edges]); dn = np.concatenate([e["n"] for e in edges])
        did = np.concatenate([np.full(len(e["xy"]), k) * 100000 + np.arange(len(e["xy"])) // 10 for k, e in enumerate(edges)])
        nearc = dcam(dx) <= 40; kd = cKDTree(dx[nearc]); dd, ii = kd.query(G[:, :2]); m = dd < 2.5
        gg = G[m]; jj = np.nonzero(nearc)[0][ii[m]]; tt = ((gg[:, :2] - dx[jj]) * dn[jj]).sum(1); bins = did[jj]
        o = np.argsort(bins); bins, tt, zz = bins[o], tt[o], gg[o, 2]; ub, st_ = np.unique(bins, return_index=True); en_ = np.r_[st_[1:], len(bins)]
        T_, R_ = [], []
        for a_, b_ in zip(st_, en_):
            t_ = tt[a_:b_]; z_ = zz[a_:b_]; rl = (t_ > -2.0) & (t_ < -0.6)
            if rl.sum() >= 5:
                k_ = np.abs(t_) < 1.5; T_.append(t_[k_]); R_.append(z_[k_] - np.median(z_[rl]))
        if T_:
            T_ = np.concatenate(T_); R_ = np.concatenate(R_)
            tb = np.arange(-1.0, 1.0, 0.05); pm = np.array([np.median(R_[(T_ >= x) & (T_ < x + 0.05)]) if ((T_ >= x) & (T_ < x + 0.05)).sum() >= 20 else np.nan for x in tb])
            lo_l = np.nanmedian(pm[(tb >= -1.0) & (tb < -0.5)]); hi_l = np.nanmedian(pm[(tb >= 0.5) & (tb < 1.0)])
            if np.isfinite(lo_l) and np.isfinite(hi_l) and hi_l - lo_l >= 0.05:
                half = (lo_l + hi_l) / 2; cr = np.nonzero((pm[:-1] < half) & (pm[1:] >= half))[0]
                if len(cr):
                    c_ = cr[np.argmin(np.abs(tb[cr]))]; x0, x1, y0, y1 = tb[c_] + 0.025, tb[c_ + 1] + 0.025, pm[c_], pm[c_ + 1]
                    t_face = float(x0 + (half - y0) / max(y1 - y0, 1e-6) * (x1 - x0))
                    face_info = dict(t_face=round(t_face, 3), rule="half-height crossing of the median height profile across the edge (0.05 m bins)",
                                     lo=round(float(lo_l), 3), hi=round(float(hi_l), 3), n=int(len(T_)))
    if t_face is None:
        t_face = (tc - 0.0) if ds == "waymo" else 0.0; face_info["fallback"] = "waymo lidar_seg curb median" if ds == "waymo" else "map edge line"
    log["curb_face_fit"] = face_info
    t_c0 = t_face
    t_c1 = t_c0 + PAR["curb_w"]
    log["curb_band_t"] = [round(t_c0, 3), round(t_c1, 3)]
    # ---- sidewalk presence / width per station
    if ds == "waymo":
        swp = PP[LS == 22]; anyg = PP[np.isin(LS, [17, 18, 19, 20, 21, 22])]
        ksw = cKDTree(swp[:, :2]) if len(swp) else None; kany = cKDTree(anyg[:, :2])
    for e in edges:
        st = e["xy"][::2]; sn = e["n"][::2]; ns = len(st); e["st"] = st; e["sn"] = sn; e["ss"] = e["s"][::2]
        pres = np.zeros(ns, bool); wid = np.full(ns, np.nan); known = np.zeros(ns, bool); gap = np.full(ns, np.nan)
        if ds == "nuscenes":
            ts = np.arange(0, 12.01, 0.25)
            for i in range(ns):
                pts = st[i] + np.outer(ts + t_c1, sn[i]); ins = shapely.contains_xy(W, pts[:, 0], pts[:, 1])
                k0 = np.argmax(ins) if ins.any() else -1
                if k0 >= 0 and ts[k0] <= PAR["max_gap"]:
                    k1 = k0
                    while k1 + 1 < len(ins) and ins[k1 + 1]:
                        k1 += 1
                    g0 = ts[k0] - 0.125 if k0 > 0 else 0.0
                    pres[i] = True; gap[i] = g0 if g0 > 0.5 else 0.0; wid[i] = ts[k1] + 0.125 - gap[i]; known[i] = True
                else:
                    known[i] = True
        else:
            for i in range(ns):
                if not kany.query_ball_point(st[i] + sn[i] * (t_c1 + 1.0), 2.0, return_length=True):
                    known[i] = False
                    pres[i] = OLDSW.contains(Point(*(st[i] + sn[i] * (t_c1 + 0.5))))
                    continue
                known[i] = True
                if ksw is None:
                    continue
                ids = ksw.query_ball_point(st[i] + sn[i] * (t_c1 + 4.0), 6.0)
                if not ids:
                    continue
                q = swp[ids, :2] - st[i]; t = q @ sn[i]; along = q @ np.array([sn[i][1], -sn[i][0]])
                t = t[(np.abs(along) < 1.0) & (t > t_c1 - 0.25) & (t < t_c1 + 12)] - t_c1
                hb = np.bincount(np.clip((t / 0.25).astype(int), 0, 47), minlength=48)
                if hb.max() < 4:
                    continue
                thr = max(2, 0.15 * hb.max()); okb = hb >= thr
                k0 = int(np.argmax(okb))
                if k0 * 0.25 > PAR["max_gap"]:
                    continue
                k1 = k0
                while k1 + 1 < 48 and (okb[k1 + 1] or (k1 + 2 < 48 and okb[k1 + 2])):
                    k1 += 1
                g0 = k0 * 0.25
                pres[i] = True; gap[i] = g0 if g0 > 0.5 else 0.0; wid[i] = (k1 + 1) * 0.25 - gap[i]
        # clean presence: close gaps <= 8 m (driveway crossings, LiDAR shadows), drop runs < 6 m
        pr = ndimage.binary_closing(np.r_[np.zeros(8, bool), pres, np.zeros(8, bool)], np.ones(9))[8:-8]
        lab, nl = ndimage.label(pr)
        for r in range(1, nl + 1):
            if (lab == r).sum() < 6:
                pr[lab == r] = False
        e["pres"] = pr; e["wid"] = wid; e["known"] = known; e["gap"] = gap
    # ---- runs: piecewise-constant measured width / set-back, changed only where the measurement really changes for >= 10 m,
    #      transitions tapered over ~4 m (no steps, no saw teeth); outline = offset curves of the smoothed edge line
    runs = []; dropped_runs = []
    def segments(v, tol_abs, tol_rel, win=10):
        rm = ndimage.median_filter(v, win, mode="nearest"); segs = []; s0 = 0; cur = np.median(rm[:win]); k = 0
        while k < len(v):
            tol = max(tol_abs, tol_rel * abs(cur))
            if k + win <= len(v) and np.all(np.abs(rm[k:k + win] - cur) > tol) and k - s0 >= win:
                segs.append((s0, k)); s0 = k; cur = np.median(rm[k:k + win])
            k += 1
        segs.append((s0, len(v))); out = np.zeros(len(v))
        for a_, b_ in segs:
            out[a_:b_] = np.median(v[a_:b_])
        return out, len(segs)
    for ei, e in enumerate(edges):
        lab, nl = ndimage.label(e["pres"])
        for r in range(1, nl + 1):
            ix = np.nonzero(lab == r)[0]; w = e["wid"][ix]; gp = e["gap"][ix]
            if np.isfinite(w).sum() < 3:
                continue
            wf = np.where(np.isfinite(w), w, np.nanmedian(w)); gf = np.where(np.isfinite(gp), gp, np.nanmedian(gp))
            wp, nsw = segments(wf, PAR["w_tol"], 0.15); gpw, nsg = segments(gf, PAR["g_tol"], 0.0)
            ok = wp >= PAR["min_width"]
            if (~ok).any():
                dropped_runs.append(dict(edge=ei, len_m=int((~ok).sum()), width=round(float(np.median(wp[~ok])), 2), why="narrower than min_width"))
            l2, n2 = ndimage.label(ok)
            for q in range(1, n2 + 1):
                jx = np.nonzero(l2 == q)[0]
                if len(jx) < 6:
                    continue
                k_ = 5; pad = lambda v: np.r_[np.full(k_, v[0]), v, np.full(k_, v[-1])]
                ws = np.convolve(pad(wp[jx]), np.ones(k_) / k_, "same")[k_:-k_]; gs = np.convolve(pad(gpw[jx]), np.ones(k_) / k_, "same")[k_:-k_]
                gs = np.where(gs < 0.25, 0.0, gs)
                i0, i1 = int(ix[jx[0]]), int(ix[jx[-1]])
                runs.append(dict(edge=ei, i0=i0, i1=i1, ws=ws, gs=gs, width=round(float(np.median(ws)), 2), gap=round(float(np.median(gs)), 2),
                                 n_segments=[nsw, nsg], n_meas=int(np.isfinite(w[jx]).sum()),
                                 width_iqr=[round(float(np.nanpercentile(w[jx], 25)), 2), round(float(np.nanpercentile(w[jx], 75)), 2)] if np.isfinite(w[jx]).any() else None))
    # ---- band geometry
    def band(e, i0, i1, ta, tb):
        """region between offsets ta < tb (outward) along stations i0..i1 (dense samples)"""
        j0, j1 = 2 * i0, min(len(e["xy"]) - 1, 2 * i1 + 1)
        if j1 - j0 < 1:
            return Polygon()
        L = LineString(e["xy"][j0:j1 + 1]); s = e["sgn"]
        def ss(d):
            if abs(d) < 1e-3:
                return Polygon()
            return L.buffer(d * s, single_sided=True, cap_style="flat", join_style="round", quad_segs=8)
        if ta >= 0:
            g = ss(tb).difference(ss(ta).buffer(1e-4)) if ta > 0 else ss(tb)
        elif tb <= 0:
            g = ss(ta).difference(ss(tb).buffer(1e-4)) if tb < 0 else ss(ta)
        else:
            g = ss(tb).union(ss(ta))
        return g.buffer(0)

    def dense(e, r, v):
        j0, j1 = 2 * r["i0"], min(len(e["xy"]) - 1, 2 * r["i1"] + 1); js = np.arange(j0, j1 + 1)
        return np.interp(js / 2.0, np.arange(r["i0"], r["i1"] + 1), v)

    def vband(e, r):
        """variable offsets: inner = t_c1 + gap(s), outer = inner + width(s)"""
        j0, j1 = 2 * r["i0"], min(len(e["xy"]) - 1, 2 * r["i1"] + 1); xy = e["xy"][j0:j1 + 1]; n = e["n"][j0:j1 + 1]
        a_ = t_c1 + r["gd"]; b_ = a_ + r["wd"]
        P = Polygon(np.r_[xy + n * a_[:, None], (xy + n * b_[:, None])[::-1]])
        return shapely.make_valid(P).buffer(0)

    for r in runs:
        e = edges[r["edge"]]; r["gd"] = dense(e, r, r["gs"]); r["wd"] = dense(e, r, r["ws"])
        r["poly"] = vband(e, r).intersection(ROI.buffer(3.0))
        adj = r["gs"] == 0; la, na = ndimage.label(adj); cb = []
        for q in range(1, na + 1):
            jx = np.nonzero(la == q)[0]
            if len(jx) >= 3:
                cb.append(band(e, r["i0"] + jx[0], r["i0"] + jx[-1], t_c0, t_c1))
        r["curb"] = unary_union(cb).intersection(ROI.buffer(3.0)) if cb else Polygon()
    # curb-only runs (edge stretches without sidewalk): decided after the step measurement below
    # ---- filtered ground: drop > 1 m above the extrapolated near road plane (beyond 30 m, on road / curb / sidewalk)
    d_all = dcam(G)
    SWall = unary_union([r["poly"] for r in runs] + [r["curb"] for r in runs])
    if ds == "nuscenes":
        Rpre = Rbase
    else:
        fill = unary_union([band(e, 0, len(e["st"]) - 1, -2.5, 0.0) for e in edges]).intersection(R0.buffer(3.0)) if edges else Polygon()
        outs = unary_union([band(e, 0, len(e["st"]) - 1, t_c0, t_c1 + 1.0) for e in edges]) if edges else Polygon()
        Rpre = R0.union(fill).difference(outs)
    if ds == "nuscenes" and edges and abs(t_c0) > 0.02:      # road runs up to the measured curb face, not to the map line
        bb_ = unary_union([band(e, 0, len(e["st"]) - 1, min(0.0, t_c0), max(0.0, t_c0)) for e in edges])
        Rpre = Rpre.union(bb_.intersection(ROI.buffer(1.0))) if t_c0 > 0 else Rpre.difference(bb_)
    shapely.prepare(Rpre)
    inR = shapely.contains_xy(Rpre, G[:, 0], G[:, 1])
    Gnear = G[inR & (d_all <= PAR["near"])]
    E = near_plane_fn(Gnear)
    hard = unary_union([Rpre, SWall]).buffer(1.0); shapely.prepare(hard)
    cand = (d_all > PAR["near"]) & shapely.contains_xy(hard, G[:, 0], G[:, 1])
    Ez, Ed = E(G[cand]); bad = np.zeros(len(G), bool); bad[np.nonzero(cand)[0][G[cand, 2] - Ez > PAR["over"]]] = True
    Gf = G[~bad]
    np.savez_compressed(f"{out}/ground_filtered.npz", G=Gf.astype(np.float32), dropped=G[bad].astype(np.float32))
    log["ground_filter"] = dict(n=int(len(G)), dropped=int(bad.sum()), rule=f"beyond {PAR['near']} m, on road/curb/sidewalk (+1 m): z - E > {PAR['over']} m")
    # ---- road surface
    all_g = unary_union([Rpre, SWall, ROI]); lo = np.array(all_g.bounds[:2]) - 6; hi = np.array(all_g.bounds[2:]) + 6
    inner = Rpre.buffer(-0.3); shapely.prepare(inner)
    gr = Gf[shapely.contains_xy(inner, Gf[:, 0], Gf[:, 1])]
    if len(gr) < 200:            # no LiDAR on the road region (degenerate scene): fall back to all filtered ground in the footprint
        gr = Gf[shapely.contains_xy(ROI, Gf[:, 0], Gf[:, 1])]; log["road_fit_fallback"] = "no road LiDAR, all ground in footprint"
    S, cnt = cell_medians(gr, 0.5)
    FR = Field(lo, hi, PAR["road_h"]).fit(S, PAR["road_lam"], 0.05)
    # far cap vs the extrapolated near plane
    I = np.arange(FR.nx * FR.ny); nxy = np.c_[FR.lo[0] + (I % FR.nx) * FR.h, FR.lo[1] + (I // FR.nx) * FR.h]
    dn = dcam(nxy); far = dn > PAR["near"]
    if far.any():
        ez, ed = E(nxy[far]); cap = np.maximum(1.0, 0.03 * ed); dev = FR.z[far] - ez
        FR.z[far] = ez + np.clip(dev, -cap, cap); log["road_far_capped_nodes"] = int((np.abs(dev) > cap).sum())
    rres = gr[:, 2] - FR(gr)
    log["road_fit"] = dict(n_cells=int(len(S)), res_p50_cm=round(float(np.median(np.abs(rres))) * 100, 1), res_p90_cm=round(float(np.percentile(np.abs(rres), 90)) * 100, 1))
    # ---- sidewalk heights per run: z = road(edge) + step + crossfall * (t - t_c1)
    steps = []
    for r in runs:
        e = edges[r["edge"]]; P_ = r["poly"].buffer(-0.1)
        r.update(step=None, cf=0.0, n_pts=0)
        if P_.is_empty:
            continue
        shapely.prepare(P_); bb = P_.bounds
        gm = (Gf[:, 0] > bb[0]) & (Gf[:, 0] < bb[2]) & (Gf[:, 1] > bb[1]) & (Gf[:, 1] < bb[3])
        g = Gf[gm]; g = g[shapely.contains_xy(P_, g[:, 0], g[:, 1])]
        if len(g) < 20:
            continue
        j0, j1 = 2 * r["i0"], min(len(e["xy"]) - 1, 2 * r["i1"] + 1); seg = e["xy"][j0:j1 + 1]; sn = e["n"][j0:j1 + 1]
        kk = cKDTree(seg); _, ii = kk.query(g[:, :2]); t = ((g[:, :2] - seg[ii]) * sn[ii]).sum(1) - t_c1 - r["gd"][ii]
        zr = FR(seg[ii]); y = g[:, 2] - zr
        # step(s): piecewise linear along the run (knots every step_knot m, 2nd-difference regularised) + one cross-fall
        sloc = e["s"][j0:j1 + 1]; sp = sloc[ii]; kn = np.linspace(sloc[0], sloc[-1], max(2, int(round((sloc[-1] - sloc[0]) / PAR["step_knot"])) + 1))
        u = np.clip(np.interp(sp, kn, np.arange(len(kn))), 0, len(kn) - 1 - 1e-9); i_ = np.floor(u).astype(int); f_ = u - i_
        B = np.zeros((len(y), len(kn))); B[np.arange(len(y)), i_] = 1 - f_; B[np.arange(len(y)), np.minimum(i_ + 1, len(kn) - 1)] += f_
        Am = np.c_[B, t]; nk = len(kn)
        Lr = np.zeros((max(0, nk - 2), nk + 1))
        for q_ in range(nk - 2):
            Lr[q_, q_:q_ + 3] = [1, -2, 1]
        b = np.r_[np.full(nk, np.median(y)), 0.0]; w = np.ones(len(y))
        for _ in range(6):
            res = y - Am @ b; w = np.where(np.abs(res) > 0.10, 0.0, np.minimum(1, 0.03 / np.maximum(np.abs(res), 1e-3)))
            if w.sum() < 10:
                break
            lam = PAR["step_lam"] * max(1.0, w.sum() / nk)
            Aa = np.vstack([Am * w[:, None], math.sqrt(lam) * Lr]); ya = np.r_[y * w, np.zeros(len(Lr))]
            b = np.linalg.lstsq(Aa, ya, rcond=None)[0]
        r["step_raw"] = float(np.median(b[:nk])); r["knots"] = kn; r["kv"] = np.clip(b[:nk], 0.0, 0.35); r["step"] = float(np.median(r["kv"]))
        r["cf"] = float(np.clip(b[-1], -0.05, 0.05)); r["n_pts"] = int(len(g)); r["inlier"] = round(float((w > 0).mean()), 3)
        r["res_p90_cm"] = round(float(np.percentile(np.abs(y - Am @ b)[w > 0], 90)) * 100, 1) if (w > 0).any() else None
        steps.append(r["step"])
    if steps:
        med_step = float(np.median(steps)); step_src = f"median of {len(steps)} measured runs"
    else:
        # nothing measurable: delivered sidewalk height relative to the new road (scene evidence, not a default)
        vv = []
        for c_, p in opoly:
            if c_ == "sidewalk":
                for o in old:
                    pass
        zs = [(np.asarray(o["poly"], float)) for o in old if str(o.get("category")).lower() == "sidewalk"]
        vv = [float(np.median(z[:, 2] - FR(z[:, :2]))) for z in zs[:500]]
        med_step = float(np.median(vv)) if vv else 0.0; step_src = "delivered sidewalk height - new road (no LiDAR on any run)"
    for r in runs:
        if r["step"] is None:
            r["step"] = med_step; r["step_src"] = "scene median (no LiDAR on this run)"
        else:
            r["step_src"] = "measured"
    log["step"] = dict(median=round(med_step, 3), src=step_src)
    # ---- curb-only runs: edge stretches without sidewalk where the far side (terrain) measures a step
    curb_only = []
    for ei, e in enumerate(edges):
        adj = np.zeros(len(e["st"]), bool)
        for r_ in runs:
            if r_["edge"] == ei:
                adj[r_["i0"]:r_["i1"] + 1] |= r_["gs"] == 0
        lab, nl = ndimage.label(~adj)
        for r in range(1, nl + 1):
            ix = np.nonzero(lab == r)[0]
            if len(ix) < 6:
                continue
            ring = band(e, ix[0], ix[-1], t_c1 + 0.2, t_c1 + 1.5).intersection(ROI)
            if ring.is_empty:
                continue
            shapely.prepare(ring); bb = ring.bounds
            gm = (Gf[:, 0] > bb[0]) & (Gf[:, 0] < bb[2]) & (Gf[:, 1] > bb[1]) & (Gf[:, 1] < bb[3]); g = Gf[gm]
            g = g[shapely.contains_xy(ring, g[:, 0], g[:, 1])]
            if len(g) < 20:
                continue
            j0, j1 = 2 * ix[0], min(len(e["xy"]) - 1, 2 * ix[-1] + 1); seg = e["xy"][j0:j1 + 1]
            _, ii = cKDTree(seg).query(g[:, :2]); stp = float(np.median(g[:, 2] - FR(seg[ii])))
            if ds == "waymo":
                cpn = cKDTree(PP[LS == 17][:, :2]).query_ball_point(seg[::4], 1.0, return_length=True) if (LS == 17).any() else np.zeros(1)
                has_curb = (np.asarray(cpn) > 0).mean() > 0.3
            else:
                has_curb = True
            if PAR["flush"] <= stp <= 0.35 and has_curb:
                curb_only.append(dict(edge=ei, i0=int(ix[0]), i1=int(ix[-1]), step=stp, n_pts=int(len(g)),
                                      curb=band(e, ix[0], ix[-1], t_c0, t_c1).intersection(ROI.buffer(1.0))))
    log["n_curb_only_runs"] = len(curb_only)
    # ---- region algebra: curb > sidewalk > road > terrain
    CURB = unary_union([r["curb"] for r in runs if r["step"] >= PAR["flush"]] + [c["curb"] for c in curb_only])
    SW = unary_union([r["poly"] for r in runs]).difference(CURB.buffer(1e-3))
    if D is not None:
        SW = SW.difference(D.buffer(-0.05)) if True else SW
    R = Rpre.difference(CURB.buffer(1e-3)).difference(SW.buffer(1e-3))
    R = R.buffer(-0.3, join_style="mitre").buffer(0.3, join_style="mitre").intersection(Rpre).simplify(0.05)
    R = R.difference(CURB).difference(SW)
    if ds == "nuscenes" and edges and t_c0 > 0.02:      # the strip between the map line and the measured curb face is road (survives the opening)
        R = R.union(bb_.intersection(Rpre).difference(CURB.buffer(1e-3)).difference(SW.buffer(1e-3)))
    # sidewalk the parallel runs do not cover (squares, bus bays, set-back paths, unmapped streets): reference polygons (nuScenes map
    # walkway / Waymo structure-layer sidewalk) minus road / curb, at least sw2_away from the runs; slivers narrower than 2 x sw2_open dropped
    if ds == "nuscenes":
        REF = W
    else:
        REF = unary_union([Polygon(np.asarray(sf["poly"])[:, :2]).buffer(0) for sf in C.jl(f"{C.adref_dir(key)}/adref.json")["surfaces"] if sf["cls"] == "sidewalk" and len(sf["poly"]) >= 3])
        REF = REF.buffer(0.5).buffer(-0.5)
    SW2 = DIFF(DIFF(shapely.make_valid(REF).intersection(ROI.buffer(1.0)), U([R, CURB]).buffer(0.02)), U([SW, CURB]).buffer(PAR["sw2_away"]))
    SW2 = POLY(DIFF(POLY(POLY(SW2).buffer(-PAR["sw2_open"]).buffer(PAR["sw2_open"]).simplify(0.2)), U([R, CURB, SW])))     # slivers < 1.5 m wide dropped
    SW2 = unary_union([p for p in polys_of(SW2) if p.area >= PAR["sw2_min_area"]])
    R = R.difference(SW2)
    TER = shapely.make_valid(DIFF(ROI, U([R, CURB, SW, SW2]).buffer(1e-3)).simplify(0.05))
    thin = TER.difference(TER.buffer(-0.4).buffer(0.4))                 # terrain slivers < 0.8 m wide next to the road are road
    th_r = unary_union([p for p in polys_of(thin) if p.distance(R) < 0.05])
    if not th_r.is_empty:
        R = R.union(th_r).difference(CURB).difference(SW).difference(SW2); TER = TER.difference(th_r.buffer(1e-3))
    log["slivers_to_road_m2"] = round(th_r.area, 1) if not th_r.is_empty else 0.0
    log["new_m2"] = dict(road=round(R.area), curb=round(CURB.area, 1), sidewalk=round(SW.area), sidewalk_off_edge=round(SW2.area), terrain=round(TER.area))
    # ---- terrain field
    tm = shapely.contains_xy(TER.buffer(1.0), Gf[:, 0], Gf[:, 1]); St, _ = cell_medians(Gf[tm], 1.0) if tm.sum() > 50 else (np.zeros((0, 3)), None)
    if len(St) < 30:     # no terrain LiDAR: sit on the road field
        St = np.c_[S[:, :2], FR(S[:, :2])]
    FT = Field(lo, hi, PAR["ter_h"]).fit(St, PAR["ter_lam"], 0.05)
    FS = None
    if not SW2.is_empty:
        inn = SW2.buffer(-0.2); m2 = shapely.contains_xy(inn, Gf[:, 0], Gf[:, 1]) if not inn.is_empty else np.zeros(len(Gf), bool)
        if m2.sum() >= 30:
            S2, _ = cell_medians(Gf[m2], 0.5); FS = Field(lo, hi, PAR["sw2_h"]).fit(S2, PAR["sw2_lam"], 0.03)
    # ---- z functions per category piece
    run_lookup = []   # (geometry, zfun)
    def mk_zrun(e, i0, i1, step, cf, gap=0.0, knots=None, kv=None):
        """gap: scalar or dense array over the run's samples"""
        j0, j1 = 2 * i0, min(len(e["xy"]) - 1, 2 * i1 + 1); seg = e["xy"][j0:j1 + 1]; sn = e["n"][j0:j1 + 1]; kk = cKDTree(seg)
        def z(xy, top_only=False):
            _, ii = kk.query(xy[:, :2]); t = ((xy[:, :2] - seg[ii]) * sn[ii]).sum(1) - t_c1 - (gap[ii] if np.ndim(gap) else gap)
            stp = step if knots is None else np.interp(e["s"][j0:j1 + 1][ii], knots, kv)
            return FR(seg[ii]) + stp + (0 if top_only else cf * np.maximum(t, 0))
        return z
    objs = []
    taken_sw = Polygon(); taken_cb = Polygon()

    def add(cat, p, zf, prov, thick=0.1, extra=None):
        c = ring_xy(p)
        if len(c) >= 3 and not Polygon(c).is_valid:          # self-touching ring after vertex clean-up: add its valid parts
            for q in polys_of(shapely.make_valid(Polygon(c))):
                for q2 in no_holes(q):
                    if q2.area >= 0.02 and Polygon(ring_xy(q2)).is_valid:
                        add(cat, q2, zf, prov, thick, extra)
            return
        if len(c) < 3:
            return
        z = zf(c); o = dict(id=f"gf_{cat}_{len(objs):05d}", category=cat, kind="stuff", poly=np.round(np.c_[c, z], 4).tolist(), thickness=round(float(thick), 3),
                            provenance=prov)
        if extra:
            o.update(extra)
        objs.append(o)
    # road
    for p in tiles(R, PAR["road_tile"]):
        add("road", p, lambda xy: FR(xy), dict(extent="official map drivable area" if ds == "nuscenes" else "delivered road snapped to the official road_edge (curb/sidewalk bands cut out)",
                                                height="smooth fit to LiDAR road ground (filtered), far part capped vs extrapolated near plane"))
    # sidewalks / curbs per run, chopped every ~15 m with perpendicular cuts
    def chop(g, e, i0, i1):
        if g.is_empty:
            return []
        n = max(1, int(round((i1 - i0) / PAR["run_chunk"])))
        cuts = np.linspace(i0, i1, n + 1).round().astype(int)[1:-1]
        parts = [g]
        for c_ in cuts:
            p0 = e["st"][c_] - e["sn"][c_] * 3.0; p1 = e["st"][c_] + e["sn"][c_] * 15.0; L = LineString([p0, p1]); nxt = []
            for q in parts:
                try:
                    nxt += polys_of(split(q, L)) if q.intersects(L) else [q]
                except Exception:
                    nxt.append(q)
            parts = nxt
        return [r for q in parts for r in tiles(q, 1e9)]
    for k, r in enumerate(runs):
        e = edges[r["edge"]]; zf = mk_zrun(e, r["i0"], r["i1"], r["step"], r["cf"], r["gd"], r.get("knots"), r.get("kv"))
        g = DIFF(r["poly"].intersection(SW), taken_sw); taken_sw = U([taken_sw, g])      # each sidewalk area belongs to ONE run (no overlaps)
        for p in chop(g, e, r["i0"], r["i1"]):
            add("sidewalk", p, zf, dict(extent=f"parallel offset of the {e['kind']} line, width {r['width']:.2f} m (median), set back {r['gap']:.2f} m, {r['n_segments'][0]} width segment(s) (measured, n={r['n_meas']})",
                                        height=f"road edge + step {r['step']:.3f} m ({r['step_src']}) + crossfall {r['cf']:.3f}"), thick=max(PAR["skirt"], r["step"] + 0.15), extra=dict(surface_group=f"gf_sw_run{k}"))
        if r["step"] >= PAR["flush"] and not r["curb"].is_empty:
            zc = mk_zrun(e, r["i0"], r["i1"], r["step"], 0.0, 0.0, r.get("knots"), r.get("kv"))
            gc = DIFF(r["curb"].intersection(CURB), taken_cb); taken_cb = U([taken_cb, gc])
            for p in chop(gc, e, r["i0"], r["i1"]):
                add("curb", p, zc, dict(extent=f"{PAR['curb_w']} m strip along the {e['kind']} line", height=f"top = sidewalk top, step {r['step']:.3f} m"),
                    thick=r["step"] + 0.06, extra=dict(surface_group=f"gf_sw_run{k}"))
    for k, c in enumerate(curb_only):
        e = edges[c["edge"]]; zc = mk_zrun(e, c["i0"], c["i1"], c["step"], 0.0)
        gc = DIFF(c["curb"].intersection(CURB), taken_cb); taken_cb = U([taken_cb, gc])
        for p in chop(gc, e, c["i0"], c["i1"]):
            add("curb", p, zc, dict(extent=f"{PAR['curb_w']} m strip along the {e['kind']} line (no sidewalk)", height=f"step {c['step']:.3f} m measured on the verge"),
                thick=c["step"] + 0.06)
    for p in tiles(SW2, PAR["run_chunk"]):
        add("sidewalk", p, (lambda xy: FS(xy)) if FS is not None else (lambda xy: FT(xy)),
            dict(extent=("official map walkway" if ds == "nuscenes" else "structure-layer sidewalk (LiDAR seg)") + " away from mapped road edges, cleaned",
                 height="smooth flat fit to LiDAR sidewalk ground"), thick=PAR["skirt"])
    # terrain, snapped to neighbours
    nb = [o for o in objs]
    nbv = np.concatenate([np.asarray(o["poly"]) for o in nb]) if nb else np.zeros((0, 3)); knb = cKDTree(nbv[:, :2]) if len(nbv) else None
    def zter(xy):
        z = FT(xy)
        if knb is not None:
            d, i = knb.query(xy[:, :2])
            m = (d < 0.05) & (np.abs(nbv[i, 2] - z) < PAR["snap"])
            z[m] = nbv[i[m], 2]
        return z
    for p in tiles(TER, PAR["ter_tile"]):
        add("terrain", p, zter, dict(extent="delivered ground footprint minus road / curb / sidewalk", height="coarse smooth fit to LiDAR ground (filtered)"), thick=PAR["skirt"])
    # ---- new surface lookup (for markings / re-grounding)
    newg = [(Polygon(np.asarray(o["poly"])[:, :2]), np.asarray(o["poly"])) for o in objs]
    def plane_z(P3, xy):
        A_ = np.c_[P3[:, :2], np.ones(len(P3))]; b = np.linalg.lstsq(A_, P3[:, 2], rcond=None)[0]; return float(b[0] * xy[0] + b[1] * xy[1] + b[2])
    tree_new = shapely.STRtree([g for g, _ in newg]); tree_old = shapely.STRtree([p for c, p in opoly])
    def z_at(xy, which):
        pt = Point(*xy)
        if which == "new":
            ii = tree_new.query(pt, predicate="intersects"); zz = [plane_z(newg[i][1], xy) for i in ii]
        else:
            ii = tree_old.query(pt, predicate="intersects"); zz = [plane_z(np.asarray(old[i]["poly"], float), xy) for i in ii]
        return max(zz) if zz else None
    keep = []; moved = []; untouched_vehicles = []
    for o in sc["objects"]:
        cat = str(o.get("category", "")).lower()
        if "poly" in o and cat in gcat:
            continue
        o = json.loads(json.dumps(o))
        if "poly" in o and cat in ("marking", "crosswalk"):
            P3 = np.asarray(o["poly"], float); zn = []
            for v in P3:
                zo = z_at(v[:2], "old"); znn = z_at(v[:2], "new")
                if znn is None:
                    znn = float(FR(v[None, :2])[0])
                off = 0.008 if zo is None else float(np.clip(v[2] - zo, 0.002, 0.03))
                zn.append(znn + off)
            o["poly"] = np.round(np.c_[P3[:, :2], zn], 4).tolist()
        elif "boxes" in o and cat in C.REGROUND_CATS and o.get("kind") != "dynamic":
            c0 = np.asarray(o["boxes"][0]["center"], float); zo = z_at(c0[:2], "old"); znn = z_at(c0[:2], "new")
            if zo is not None and znn is not None and abs(znn - zo) < 3.0 and abs(znn - zo) > 0.005:
                for b_ in o["boxes"]:
                    b_["center"][2] = float(b_["center"][2] + znn - zo)
                for kk_ in ("lparts",):
                    pass
                moved.append((o["id"], round(znn - zo, 3)))
        elif "boxes" in o and o.get("kind") in ("dynamic",) or cat in ("car", "bus", "truck", "person", "pedestrian"):
            if "boxes" in o:
                c0 = np.asarray(o["boxes"][0]["center"], float); zo = z_at(c0[:2], "old"); znn = z_at(c0[:2], "new")
                if zo is not None and znn is not None and abs(znn - zo) > 0.10:
                    untouched_vehicles.append((o.get("id"), cat, round(znn - zo, 2)))
        keep.append(o)
    log["regrounded"] = dict(n=len(moved), max_abs=max([abs(m[1]) for m in moved], default=0), sample=moved[:20])
    log["untouched_ground_shift_gt10cm"] = untouched_vehicles[:50]
    sc2 = dict(sc); sc2["objects"] = objs + keep
    sc2["ground_fix_v21"] = dict(src=src, script="code/blockout_gold/ground_fix_v21/fix_ground.py", par=PAR, now_local=(time.strftime("%m-%d %H:%M") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None))
    json.dump(sc2, open(f"{out}/scene.json", "w"))
    from collections import Counter
    log["new_counts"] = dict(Counter(o["category"] for o in objs))
    log["dropped_runs"] = dropped_runs
    log["runs"] = [dict(edge=r["edge"], i0=r["i0"], i1=r["i1"], len_m=round((r["i1"] - r["i0"] + 1) * 1.0, 1), width=r["width"], gap=r["gap"], n_segments=r["n_segments"], width_iqr=r["width_iqr"], step_raw=r.get("step_raw"),
                        step=round(r["step"], 3), step_src=r["step_src"], cf=round(r["cf"], 3), n_pts=r["n_pts"], res_p90_cm=r.get("res_p90_cm")) for r in runs]
    log["curb_only"] = [dict(edge=c["edge"], len_m=c["i1"] - c["i0"] + 1, step=round(c["step"], 3), n_pts=c["n_pts"]) for c in curb_only]
    log["edges"] = [dict(kind=e["kind"], len_m=round(e["s"][-1], 1), pres_frac=round(float(e["pres"].mean()), 3)) for e in edges]
    log["secs"] = round(time.time() - t0, 1)
    json.dump(log, open(f"{out}/fix_log.json", "w"), indent=1, default=float)
    # edge lines for the checks / top view overlay
    json.dump(dict(edges=[np.round(e["xy"], 3).tolist() for e in edges], outward=[np.round(e["n"], 4).tolist() for e in edges], t_curb=[t_c0, t_c1]),
              open(f"{out}/edges.json", "w"))
    print(key, "done", log["new_counts"], log["step"], log["ground_filter"]["dropped"], "dropped", log["secs"], "s", flush=True)


if __name__ == "__main__":
    main()
