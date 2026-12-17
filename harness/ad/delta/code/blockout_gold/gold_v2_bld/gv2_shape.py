

import argparse, json, os, sys, time
import numpy as np, cv2
from scipy.spatial import cKDTree

P = (__import__('os').environ['V2B_PROJ'])
GS = f"{P}/blockout/gold_seqrun_v20"
LOOP = f"{P}/blockout/lowcost_v21/ds_loop_v22"
RES = 0.5
UB = 1.0
VSTEP = 0.5
VMAX = 60.0
GROUNDC = ("road", "sidewalk", "ground", "terrain", "curb", "crosswalk", "parking", "grass", "driveway", "plaza", "median")
THIN = 1.5
MIN_D = 2.0
EXT_W = 10.0
MIN_THIN = 1.0

def jl(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d

def gold_of(key):
    return jl(f"{LOOP}/gold121.json")[key]["gold"]

def area(xy):
    x, y = xy[:, 0], xy[:, 1]; return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

def pip(poly, pts):
    x, y = pts[:, 0], pts[:, 1]; ins = np.zeros(len(pts), bool); n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]; x1, y1 = poly[(i + 1) % n]; c = ((y0 > y) != (y1 > y))
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        ins ^= c & (x < xi)
    return ins

def obb(xy):

    best = None; c = xy.mean(0)
    for i in range(len(xy)):
        e = xy[(i + 1) % len(xy)] - xy[i]; n = np.linalg.norm(e)
        if n < 1e-6:
            continue
        u = e / n; v = np.array([-u[1], u[0]]); a = (xy - c) @ u; b = (xy - c) @ v
        L, W = np.ptp(a), np.ptp(b)
        if best is None or L * W < best[0] * best[1] - 1e-9:
            cc = c + u * (a.max() + a.min()) / 2 + v * (b.max() + b.min()) / 2
            best = (L, W, u, v, cc) if L >= W else (W, L, v, -u, cc)
    return best

class Scene:
    def __init__(self, key, src):
        self.key = key; self.ds = key.split("_")[0]; self.S = jl(src); st = f"{GS}/v2far/_staging/{key}"; ar = f"{GS}/v2far/_adref/{key}"
        self.cam = np.array([np.array(f["c2w"])[:3, 3] for f in self.S["frames"]])
        z = np.load(f"{st}/materials/points.npz"); Pp = z["P"].astype(np.float64); seg = z["lidar_seg"] if "lidar_seg" in z.files else None
        z2 = np.load(f"{st}/materials/points_static_sem.npz", allow_pickle=True)
        sb = z2["xyz"][np.isin(z2["sem"], (2, 3))].astype(np.float64)
        B = [sb]
        if seg is not None and (seg == 14).sum() > 1000:
            B.append(Pp[seg == 14])
        self.B = np.concatenate(B); self.bt = cKDTree(self.B[:, :2])
        self.G = np.load(f"{ar}/ground.npz")["G"].astype(np.float64); self.gt = cKDTree(self.G[:, :2])
        R = jl(f"{ar}/adref.json"); self.roads = [np.array(s["poly"], float)[:, :2] for s in R["surfaces"] if s.get("cls") in ("road",)]
        self.roads += [np.array(c.get("poly") if isinstance(c, dict) else c, float)[:, :2] for c in R.get("map_crosswalks", []) if (c.get("poly") if isinstance(c, dict) else len(c) >= 3)]
        rz = np.load(f"{ar}/lidar_rays.npz"); self.O = rz["O"].astype(np.float64); self.X = rz["X"].astype(np.float64); self.fi = rz["fi"]; self.xt = cKDTree(self.X[:, :2])
        self.src = src
        sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17"); import vol_check as VC
        self.vc = VC.VolCheck(ar)

    def build_free(self, lo, hi, zlo, zhi):
        self.lo = np.array([lo[0], lo[1], zlo]); n = np.ceil((np.array([hi[0], hi[1], zhi]) - self.lo) / RES).astype(int) + 1
        self.n = n; T = np.zeros(int(np.prod(n)), np.int32); H = np.zeros(int(np.prod(n)), np.int32)
        o = self.O[self.fi]; d = self.X - o; L = np.linalg.norm(d, axis=1); u = d / np.maximum(L, 1e-6)[:, None]
        def lin(Q):
            ij = np.floor((Q - self.lo) / RES).astype(np.int64); ok = ((ij >= 0) & (ij < n)).all(1)
            return ij[ok, 0] * n[1] * n[2] + ij[ok, 1] * n[2] + ij[ok, 2]
        H += np.bincount(lin(self.X), minlength=len(H)).astype(np.int32)
        for s in np.arange(1.0, float(L.max()), 0.4):
            k = s < L - 0.6
            if not k.any():
                break
            T += np.bincount(lin(o[k] + u[k] * s), minlength=len(T)).astype(np.int32)
        self.T = T.reshape(n); self.H = H.reshape(n)

        self.claim = -np.ones(n[:2], np.int32); self.orig = -np.ones(n[:2], np.int32); self.road = np.zeros(n[:2], np.uint8)
        for r in self.roads:
            cv2.fillPoly(self.road, [self.pix(r)], 1)

    def pix(self, xy):
        q = (np.asarray(xy)[:, :2] - self.lo[:2]) / RES - 0.5
        return np.round(q[:, ::-1] * 8).astype(np.int32)

    def paint(self, R, poly, val):
        m = np.zeros(R.shape, np.uint8); p = self.pix(poly)
        cv2.fillPoly(m, [p], 1, shift=3); cv2.polylines(m, [p], True, 1, 1, shift=3)
        R[m > 0] = val

    def ij2(self, xy):
        return np.floor((np.asarray(xy) - self.lo[:2]) / RES).astype(int)

    def column(self, xy, z0, z1):

        i, j = self.ij2(xy)
        if not (0 <= i < self.n[0] and 0 <= j < self.n[1]):
            return 0, 0
        k0 = max(0, int((z0 - self.lo[2]) / RES)); k1 = min(self.n[2], int((z1 - self.lo[2]) / RES) + 1)
        return int(self.T[i, j, k0:k1].sum()), int(self.H[i, j, k0:k1].sum())

    def ground_z(self, poly_xy, q=10):
        c = poly_xy.mean(0); r = float(np.max(np.linalg.norm(poly_xy - c, axis=1))) + 0.5
        idx = self.gt.query_ball_point(c, r=r)
        if idx:
            Q = self.G[idx]; m = pip(poly_xy, Q[:, :2])
            if m.sum() >= 5:
                return float(np.percentile(Q[m, 2], q))

        if not hasattr(self, "_gs"):
            V = []
            for o in self.S["objects"]:
                if "poly" in o and float(o.get("height") or 0) <= 0.5 and str(o.get("category", "")).lower() in GROUNDC:
                    Pp = np.asarray(o["poly"], float)
                    V.append(Pp)
                    for i in range(len(Pp)):
                        a_, b_ = Pp[i], Pp[(i + 1) % len(Pp)]; nn = int(np.linalg.norm(b_[:2] - a_[:2]) / 2.0)
                        if nn > 0:
                            t_ = np.linspace(0, 1, nn + 2)[1:-1, None]; V.append(a_ + (b_ - a_) * t_)
            V = np.concatenate(V) if V else np.zeros((0, 3)); self._gs = (V, cKDTree(V[:, :2]) if len(V) else None)
        V, T = self._gs
        if T is None:
            return None
        lo, hi = poly_xy.min(0), poly_xy.max(0); gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 9), np.linspace(lo[1], hi[1], 9))
        X = np.c_[gx.ravel(), gy.ravel()]; X = X[pip(poly_xy, X)] if pip(poly_xy, X).any() else X
        d, j = T.query(X, k=3)
        ok = d[:, 0] < 12.0
        return float(np.percentile(V[j[ok], 2].min(1), q)) if ok.sum() >= 3 else None

def on_road(S, xy):
    for r in S.roads:
        lo, hi = r.min(0), r.max(0)
        if lo[0] <= xy[0] <= hi[0] and lo[1] <= xy[1] <= hi[1] and pip(r, xy[None])[0]:
            return True
    return False

def facade_of(S, o):

    Q = np.array(o["poly"], float); xy = Q[:, :2]; L, W, u, v, c = obb(xy)
    z0 = float(Q[:, 2].min()); top = float(Q[:, 2].max() + float(o.get("height") or 0))

    dc = np.linalg.norm(S.cam[:, :2] - c, axis=1); near = S.cam[np.argsort(dc)[:10], :2].mean(0)
    sgn = None; face = "cameras"
    idx = S.xt.query_ball_point(c, r=L / 2 + 0.6)
    if idx:
        idx = np.array(idx); Xe = S.X[idx]; rel = Xe[:, :2] - c
        k = (np.abs(rel @ u) <= L / 2 + 0.3) & (np.abs(rel @ v) <= W / 2 + 0.6) & (Xe[:, 2] >= z0 + 0.3) & (Xe[:, 2] <= top)
        if k.sum() >= 20:
            dd = (S.O[S.fi[idx[k]], :2] - Xe[k, :2]) @ v; fr = float(np.mean(dd > 0))
            if fr >= 0.75 or fr <= 0.25:
                sgn = 1 if fr >= 0.75 else -1; face = f"lidar rays ({int(k.sum())}, {max(fr, 1 - fr):.0%} one side)"
    if sgn is None:
        idb = S.bt.query_ball_point(c, r=L / 2 + 8.5)
        if idb:
            Qb = S.B[idb]; rel = Qb[:, :2] - c; a_ = rel @ u; b_ = rel @ v
            k = (np.abs(a_) <= L / 2) & (Qb[:, 2] > z0 + 1.0) & (Qb[:, 2] < top + 2.0)
            npos = int((k & (b_ > W / 2 + 0.6) & (b_ < 8.0)).sum()); nneg = int((k & (b_ < -W / 2 - 0.6) & (b_ > -8.0)).sum())
            if max(npos, nneg) >= 30 and min(npos, nneg) <= 0.4 * max(npos, nneg):
                sgn = -1 if npos > nneg else 1; face = f"building returns behind ({max(npos, nneg)} vs {min(npos, nneg)})"
    if sgn is None and getattr(S, "road", None) is not None:
        cnt = []
        for sg in (1, -1):
            n_ = 0
            for t in np.linspace(-L / 2, L / 2, max(2, int(L / 2) + 1)):
                for dv in np.arange(1.0, 15.01, 1.0):
                    i_, j_ = S.ij2(c + u * t + v * sg * dv)
                    n_ += int(0 <= i_ < S.n[0] and 0 <= j_ < S.n[1] and S.road[i_, j_] > 0)
            cnt.append(n_)
        if max(cnt) >= 5 and min(cnt) <= 0.3 * max(cnt):
            sgn = 1 if cnt[0] > cnt[1] else -1; face = f"street side (carriageway cells {max(cnt)} vs {min(cnt)})"
    if sgn is None:
        sgn = 1 if (near - c) @ v > 0 else -1
    n_in = -v if sgn > 0 else v
    front = c - n_in * W / 2
    a = front - u * L / 2
    return dict(a=a, u=u, n_in=n_in, L=float(L), W=float(W), z0=z0, top=top, c=c, dcam=float(dc.min()), face=face)

def depth_profile(S, f, oid_idx, others_polys=None):

    nb = max(1, int(round(f["L"] / UB))); ub = f["L"] / nb; vs = np.arange(VSTEP, VMAX + 1e-6, VSTEP)

    h_ = f["top"] - f["z0"]
    z0 = f["z0"] + (max(0.8, min(4.5, 0.35 * h_)) if h_ > 6.0 else 0.8); z1 = min(f["top"] - 0.3, f["z0"] + 20.0)
    if z1 <= z0 + 0.5:
        z1 = z0 + 0.6
    Dobs = np.full(nb, np.nan); Dfree = np.full(nb, VMAX); why = [""] * nb; nobs = np.zeros(nb, int)
    rr = np.hypot(ub, VSTEP) / 2 + 0.05
    for b in range(nb):
        uc = (b + 0.5) * ub; run = 0; last_ev = 0.0; gap = 0.0
        for v in vs:
            p = f["a"] + f["u"] * uc + f["n_in"] * v

            stop = None
            if v > 1.0:
                ci, cj = S.ij2(p)
                inb = 0 <= ci < S.n[0] and 0 <= cj < S.n[1]
                if not inb:
                    stop = "free"
                elif (S.claim[ci, cj] >= 0 and S.claim[ci, cj] != oid_idx) or (S.orig[ci, cj] >= 0 and S.orig[ci, cj] != oid_idx):
                    stop = "neighbour"
                elif S.road[ci, cj]:
                    stop = "road"
                else:
                    if True:
                        th, hi = S.column(p, z0, z1)
                        if th >= 4 and hi <= 0.2 * th:
                            run += 1
                            if run >= 3:
                                stop = "free"
                        else:
                            run = 0
            if stop:
                Dfree[b] = max(0.0, v - (VSTEP * 3 if stop == "free" else VSTEP)); why[b] = stop; break

            idx = S.bt.query_ball_point(p[:2], r=rr)
            if idx:
                zz = S.B[idx, 2]; k = ((zz > f["z0"] + 1.0) & (zz < f["top"] + 3.0)).sum()
                if k >= 2:
                    nobs[b] += k
                    if v - last_ev <= 3.0:
                        last_ev = v
        if last_ev > 0:
            Dobs[b] = min(last_ev, Dfree[b])
    return dict(nb=nb, ub=ub, Dobs=Dobs, Dfree=Dfree, why=why, nobs=nobs)

def segments(D, ub, minlen=3.0, tol=2.5):

    nb = len(D); mb = max(1, int(round(minlen / ub)))
    Ds = D.copy()
    if nb >= 3:
        Ds = np.array([np.median(D[max(0, i - 1):i + 2]) for i in range(nb)])
    segs = []; s = 0
    for i in range(1, nb + 1):
        if i == nb or (abs(Ds[i] - np.median(Ds[s:i])) > tol and i - s >= mb and nb - i >= mb):
            segs.append([s, i, float(np.percentile(D[s:i], 20))]); s = i

    out = [segs[0]]
    for g in segs[1:]:
        if abs(g[2] - out[-1][2]) <= tol:
            out[-1] = [out[-1][0], g[1], min(out[-1][2], g[2])]
        else:
            out.append(g)
    return out

def rect_poly(f, segs, ub):

    a, u, n = f["a"], f["u"], f["n_in"]; pts = []
    pts.append(a + u * segs[0][0] * ub)
    for b0, b1, d in segs:
        pts.append(a + u * b0 * ub + n * d); pts.append(a + u * b1 * ub + n * d)
    pts.append(a + u * segs[-1][1] * ub)
    P_ = np.array(pts); keep = [0]
    for i in range(1, len(P_)):
        if np.linalg.norm(P_[i] - P_[keep[-1]]) > 1e-3:
            keep.append(i)
    P_ = P_[keep]
    if np.cross(P_[1] - P_[0], P_[2] - P_[1]) < 0:
        P_ = P_[::-1]
    return P_

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--src", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--maxdist", type=float, default=1e9)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    src = a.src or gold_of(a.key); S = Scene(a.key, src); sc = S.S
    bl = [(i, o) for i, o in enumerate(sc["objects"]) if o.get("category") == "building" and "poly" in o and float(o.get("height") or 0) > 0.5]
    allxy = np.concatenate([np.array(o["poly"])[:, :2] for _, o in bl]); lo = allxy.min(0) - VMAX; hi = allxy.max(0) + VMAX
    zlo = min(float(np.array(o["poly"])[:, 2].min()) for _, o in bl) - 1; zhi = zlo + 20
    S.build_free(lo, hi, zlo, zhi); t_free = time.time() - t0
    F = {i: facade_of(S, o) for i, o in bl}
    others = {i: (np.array(o["poly"])[:, :2].min(0), np.array(o["poly"])[:, :2].max(0), np.array(o["poly"])[:, :2]) for i, o in bl}

    thin = [i for i, o in bl if F[i]["W"] < THIN or (F[i]["W"] < EXT_W and F[i]["dcam"] < 80)]
    closed = [i for i in F if i not in thin]
    for i in bl:
        S.paint(S.orig, others[i[0]][2], i[0])
    for i in closed:
        S.paint(S.claim, others[i][2], i)
    prof = {}
    for i in thin:
        prof[i] = depth_profile(S, F[i], i)
    obs_rows = []
    for i in thin:
        pr = prof[i]; ok = ~np.isnan(pr["Dobs"])
        if ok.sum() >= max(2, 0.2 * pr["nb"]) and pr["nobs"].sum() >= 30:
            d = float(np.percentile(pr["Dobs"][ok], 90))

            rr_ = [(w == "free" and df - do <= 2.0) for w, df, do in zip(np.array(pr["why"])[ok], pr["Dfree"][ok], pr["Dobs"][ok])]
            rear = bool(np.mean(rr_) >= 0.5)
            obs_rows.append((i, d, rear))
    good = [d for i, d, rear in obs_rows if d >= MIN_D and (rear or d >= 6)]
    D_scene = float(np.median(good)) if len(good) >= 3 else None

    order = sorted(thin, key=lambda i: -int(prof[i]["nobs"].sum()))
    rep = dict(key=a.key, src=src, n_buildings=len(bl), n_thin=len(thin), n_closed_kept=len(closed), D_scene=D_scene, n_scene_basis=len(good),
               buildings=[], secs_free=round(t_free, 1))
    obsd = {i: (d, rear) for i, d, rear in obs_rows}
    newobj = {}
    for i in order:
        o = sc["objects"][i]; f = F[i]
        if f["dcam"] > a.maxdist:
            continue
        pr = depth_profile(S, f, i)
        d_obs, rear = obsd.get(i, (None, False))
        if d_obs is not None and (rear or d_obs >= 6):
            target = d_obs; basis = f"observed: building LiDAR returns (side walls / roof) reach {d_obs:.1f} m behind the facade" + ("; free space right behind = rear wall" if rear else "")
            kind = "observed"
        else:
            kind = "inferred"; hh = f["top"] - f["z0"]
            sq = float(np.clip(f["L"], 12, 30)) if hh > 20 else float(np.clip(f["L"], 8, 25))
            if D_scene is not None and len(good) >= 6:
                target = max(D_scene, d_obs or 0)
                basis = f"inferred: median observed depth of {len(good)} well-observed buildings of this scene = {D_scene:.1f} m"
            elif D_scene is not None:
                target = max(D_scene, sq, d_obs or 0)
                basis = (f"inferred: max(median observed depth of only {len(good)} well-observed neighbours = {D_scene:.1f} m, footprint about as deep as wide "
                         f"= clip(L {f['L']:.1f}, {'12, 30' if hh > 20 else '8, 25'}) m)")
            else:
                target = max(sq, d_obs or 0)
                basis = f"inferred: no well-observed neighbour depth in this scene; footprint about as deep as wide = clip(L {f['L']:.1f}, {'12, 30' if hh > 20 else '8, 25'}) m"
            basis += (f" (own returns reach {d_obs:.1f} m)" if d_obs else "") + "; capped by LiDAR free space / roads / neighbours"
        W0 = f["W"] if f["W"] >= THIN else 0.0
        if W0 and target <= W0 + 1.0:
            rep["buildings"].append(dict(id=o["id"], status="kept", reason=f"existing depth {W0:.1f} m >= evidence/inferred target {target:.1f} m", W_old=round(W0, 2)))
            S.paint(S.claim, others[i][2], i); continue
        D = np.maximum(np.minimum(target, pr["Dfree"]), W0)
        caps = sorted({w for w, dd, df in zip(pr["why"], D, pr["Dfree"]) if w and df < target})
        row = dict(id=o["id"], face=f["face"], L=round(f["L"], 1), W_old=round(f["W"], 2), h=round(f["top"] - f["z0"], 1), dcam=round(f["dcam"], 1), kind=kind, target=round(target, 1),
                   d_obs=None if d_obs is None else round(d_obs, 1), n_returns=int(pr["nobs"].sum()), caps=caps)
        mind = MIN_THIN
        D = np.where(D < MIN_THIN, 0.0, D)
        nb_ = len(D); minw = min(2.0, 0.8 * f["L"])
        segs = segments(D, pr["ub"], minlen=min(3.0, 0.8 * f["L"]))
        for tol_ in (4.0, 6.0, 9.0, 14.0, 1e9):
            if len(segs) <= 3:
                break
            segs = segments(D, pr["ub"], minlen=min(3.0, 0.8 * f["L"]), tol=tol_)

        seg2 = []
        for b0, b1, _ in segs:
            dd = D[b0:b1]; ok_ = dd >= MIN_THIN
            if ok_.mean() >= 0.5 and (b1 - b0) * pr["ub"] >= minw:
                seg2.append([b0, b1, float(np.percentile(dd[ok_], 20))])
        if not seg2:
            row.update(status="not_closed", reason=f"no stretch >= {minw:.1f} m wide with >= {MIN_THIN} m depth (free space / road / neighbour right behind)"); rep["buildings"].append(row); continue
        if max(g[2] for g in seg2) < MIN_D:
            mind = MIN_THIN; kind = "observed_shallow"; row["kind"] = kind
            basis = f"observed shallow: free space / road / neighbour {max(g[2] for g in seg2):.1f} m behind the facade (wall-like / canopy / arcade front; review)"
        else:
            mind = MIN_THIN

        full = []
        if seg2[0][0] > 0:
            full.append([0, seg2[0][0], MIN_THIN])
        for g in seg2:
            if full and g[0] > full[-1][1]:
                full.append([full[-1][1], g[0], MIN_THIN])
            full.append(g)
        if full[-1][1] < nb_:
            full.append([full[-1][1], nb_, MIN_THIN])

        fm = [full[0]]
        for g in full[1:]:
            if abs(g[2] - fm[-1][2]) < 0.3:
                fm[-1] = [fm[-1][0], g[1], min(fm[-1][2], g[2])]
            else:
                fm.append(g)
        full = fm
        poly = rect_poly(f, full, pr["ub"])

        st_hist = []; st_lim = 0.40
        if W0:
            g0 = ("prism", np.array(o["poly"], float)[:, :2], f["z0"], f["top"]); h0_, t0_, _, _ = S.vc.evidence(g0)
            if h0_ + t0_ >= 50:
                st_lim = min(0.5, max(0.40, t0_ / (h0_ + t0_) + 0.02)); row["see_through_existing"] = round(t0_ / (h0_ + t0_), 2)
        for it in range(6):
            zg_ = S.ground_z(poly); zb_ = f["z0"] if zg_ is None else min(f["z0"], zg_ - 0.03)
            g = ("prism", poly, zb_, f["top"]); hit, thr, nfr, occ = S.vc.evidence(g); n_ = hit + thr; st_ = thr / n_ if n_ else 0.0
            st_hist.append(round(st_, 2))
            if n_ < 50 or st_ <= st_lim:
                break
            full = [[b0, b1, max(mind, W0, d * 0.7)] for b0, b1, d in full]
            if it == 5 or all(d <= max(mind, W0) + 1e-6 for _, _, d in full):
                full = None; break
            poly = rect_poly(f, full, pr["ub"])
        if full is None and W0:
            rep["buildings"].append(dict(id=o["id"], status="kept", reason=f"deeper versions fail the LiDAR see-through check ({st_hist}); existing depth {W0:.1f} m kept", W_old=round(W0, 2)))
            S.paint(S.claim, others[i][2], i); continue
        if full is None:
            row.update(status="not_closed", reason=f"LiDAR sees through even the minimal volume (see-through {st_hist})"); rep["buildings"].append(row); continue
        row["see_through"] = st_hist
        shape = "rect" if len(full) == 1 else ("L" if len(full) == 2 else ("U" if len(full) == 3 and full[1][2] < min(full[0][2], full[2][2]) else "stepped"))
        zg = S.ground_z(poly); zb = f["z0"] if zg is None else min(f["z0"], zg - 0.03); top = f["top"]

        idx = S.bt.query_ball_point(poly.mean(0), r=float(np.max(np.linalg.norm(poly - poly.mean(0), axis=1))))
        if idx:
            Qb = S.B[idx]; m = pip(poly, Qb[:, :2]) & (Qb[:, 2] > top + 2.0)
            if m.sum() >= 40:
                top_new = float(np.percentile(Qb[m, 2], 90)); row["raised_top"] = [round(top, 2), round(top_new, 2)]; top = top_new
        no = json.loads(json.dumps(o)); no["poly"] = [[round(float(x), 4), round(float(y), 4), round(zb, 4)] for x, y in poly]
        no["height"] = round(top - zb, 4)
        prov = o.get("provenance"); prov = dict(prov) if isinstance(prov, dict) else ({"facade": prov} if prov else {})
        prov["shape_gv2"] = dict(kind=kind, front_side=f["face"], lidar_see_through=st_hist[-1], footprint=shape, depth_m=[round(g[2], 1) for g in full], basis=basis,
                                 capped_by=caps, facade="kept (visible facade line and top unchanged)", bottom=("ground p10 under the footprint (LiDAR ground, else the blockout ground surfaces)" if zg is not None else "unchanged"),
                                 tool="gold_v2_bld gv2_shape.py")
        no["provenance"] = prov; newobj[i] = no
        S.paint(S.claim, poly, i); others[i] = (poly.min(0), poly.max(0), poly)
        row.update(status="closed", footprint=shape, depths=[round(g[2], 1) for g in full], area=round(area(poly), 1), zb=round(zb, 2), top=round(top, 2))
        rep["buildings"].append(row)
    out = json.loads(json.dumps(sc))
    for i, no in newobj.items():
        out["objects"][i] = no
    json.dump(out, open(f"{a.out}/scene.json", "w"))
    rep["n_closed"] = len(newobj); rep["n_not_closed"] = sum(r["status"] == "not_closed" for r in rep["buildings"])
    rep["n_inferred"] = sum(r.get("status") == "closed" and r["kind"] == "inferred" for r in rep["buildings"])
    rep["n_shallow"] = sum(r.get("status") == "closed" and r["kind"] == "observed_shallow" for r in rep["buildings"])
    rep["secs"] = round(time.time() - t0, 1)
    json.dump(rep, open(f"{a.out}/shape_report.json", "w"), indent=1)
    print(a.key, "buildings", len(bl), "thin", len(thin), "closed", rep["n_closed"], "inferred", rep["n_inferred"], "shallow", rep["n_shallow"], "not_closed", rep["n_not_closed"],
          "D_scene", D_scene, "basis", len(good), "secs", rep["secs"], flush=True)

if __name__ == "__main__":
    main()
