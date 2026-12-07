


































import json, os
import numpy as np


def _pip(poly, pts):

    x, y = pts[:, 0], pts[:, 1]; ins = np.zeros(len(pts), bool); n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]; x1, y1 = poly[(i + 1) % n]
        c = ((y0 > y) != (y1 > y))
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        ins ^= c & (x < xi)
    return ins


def _edist(poly, pts):
    d = np.full(len(pts), np.inf); n = len(poly)
    for i in range(n):
        a = poly[i]; b = poly[(i + 1) % n]; ab = b - a; L = float(ab @ ab)
        t = np.clip(((pts - a) @ ab) / L, 0, 1) if L > 0 else np.zeros(len(pts))
        d = np.minimum(d, np.linalg.norm(pts - (a + t[:, None] * ab), axis=1))
    return d


class MP:

    def __init__(self, poly):
        self.p = np.asarray(poly, float)[:, :2]

    def contains_points(self, pts, radius=0.0):
        pts = np.asarray(pts, float)[:, :2]
        if not len(pts):
            return np.zeros(0, bool)
        ins = _pip(self.p, pts)
        if radius == 0:
            return ins
        d = _edist(self.p, pts)
        return (ins | (d <= radius)) if radius > 0 else (ins & (d >= -radius))

V_MIN = 10.0; FF_MAX = 0.5; ENLARGE = 1.25; TOL_GAP = 0.30; ST_MAX = 0.55; N_MIN = 50; M_HIT = 0.5; SHRINK = 0.3; STEP = 0.2; OCC_EXT = 40.0
NONSOLID = ("tree", "vegetation", "bicycle", "motorcycle", "cyclist", "rider", "bus", "truck", "trailer", "construction", "emergency",
            "caravan", "car", "vehicle", "van", "trafficlight", "traffic_light", "sign", "pole", "lamp", "cone", "person", "pedestrian")
GROUNDK = ("road", "sidewalk", "ground", "terrain", "crosswalk", "drivable", "lane", "walkway", "path", "carpark", "parking", "marking",
           "curb", "grass", "driveway", "plaza", "median", "island", "pavement", "footpath", "lawn", "soil", "gravel")


def solid(o):

    if o.get("kind") in ("dynamic", "human"):
        return None
    c = str(o.get("category", "")).lower().replace(" ", "")
    if o.get("prim") and o["prim"] not in ("box", "building"):
        return None
    if o.get("kind") != "stuff" and not o.get("prim") and any(k in c for k in NONSOLID):
        return None
    if "poly" in o:
        h = float(o.get("height", 0) or 0)
        if h <= 0.5 or len(o["poly"]) < 3:
            return None
        p = np.array(o["poly"], float)
        return ("prism", p[:, :2], float(p[:, 2].min()), float(p[:, 2].max() + h))
    if o.get("boxes"):
        if any(k in c for k in GROUNDK) and "building" not in c:
            return None
        b = o["boxes"][0]
        return ("box", np.array(b["center"], float), np.array(b["size"], float), np.array(b["R"], float))
    return None


def volume(g):
    if g[0] == "box":
        return float(np.prod(g[2]))
    xy = g[1]; a = 0.5 * abs(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
    return float(a * (g[3] - g[2]))


def inside(g, X, shrink=0.0):
    if g[0] == "box":
        L = (X - g[1]) @ g[3]; return (np.abs(L) <= g[2] / 2 - shrink).all(1)
    lo = g[1].min(0) - 1e-6; hi = g[1].max(0) + 1e-6; zk = (X[:, 2] >= g[2] + shrink) & (X[:, 2] <= g[3] - shrink)
    k = zk & (X[:, 0] >= lo[0]) & (X[:, 0] <= hi[0]) & (X[:, 1] >= lo[1]) & (X[:, 1] <= hi[1]); m = np.zeros(len(X), bool)
    if k.any():
        m[k] = MP(g[1]).contains_points(X[k, :2], radius=-shrink if shrink else 0.0)
    return m


def aabb(g):
    if g[0] == "box":
        e = np.abs(g[3]) @ (g[2] / 2); return g[1] - e, g[1] + e
    return np.r_[g[1].min(0), g[2]], np.r_[g[1].max(0), g[3]]


def footprint(g):

    if g[0] == "box":
        L = g[2] / 2; cs = np.array([g[1] + g[3] @ (L * [a, b, -1]) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        ez = float(np.abs(g[3][2]) @ L); return cs[:, :2], float(g[1][2] - ez), float(g[1][2] + ez)
    return g[1], g[2], g[3]


def centre(g):
    lo, hi = aabb(g); return (lo + hi) / 2


class VolCheck:
    def __init__(self, ref_dir, adc=None):
        from scipy.spatial import cKDTree
        self.G = np.load(f"{ref_dir}/ground.npz")["G"].astype(np.float64); self.gt = cKDTree(self.G[:, :2])
        z = np.load(f"{ref_dir}/lidar_rays.npz"); self.O = z["O"].astype(np.float64); self.X = z["X"].astype(np.float32); self.fi = z["fi"]
        self.st = np.r_[0, np.cumsum(np.bincount(self.fi, minlength=len(self.O)))]
        self.P = z["P"].astype(np.float64) if "P" in z.files else None                                                       
        R = json.load(open(f"{ref_dir}/adref.json")); self.cam = np.array(R["camera_path_xy"], float); self.ct = cKDTree(self.cam)
        self.adc = adc; self.init = {}; self._cache = {}

    def set_init(self, sc0):
        self.init = {}
        for o in sc0["objects"]:
            g = solid(o)
            if g is not None:
                self.init[o["id"]] = g

                                                                                   
    def gap(self, g, others, zsurf=None):
        fp, zb, zt = footprint(g); mp = MP(fp); c = fp.mean(0); rad = float(np.max(np.linalg.norm(fp - c, axis=1))) + 0.5
        idx = self.gt.query_ball_point(c, r=rad); P = self.G[idx] if idx else np.zeros((0, 3))
        inn = (mp.contains_points(P[:, :2]) if len(P) else np.zeros(0, bool))
        src = "lidar_ground"; ff = None
        if inn.sum() >= 5:
            Q = P[inn]; zg = float(np.median(Q[:, 2]))
                                                                                                                             
            cell = np.floor(Q[:, :2]).astype(np.int64); kk = cell[:, 0] * 100003 + cell[:, 1]; o = np.lexsort((Q[:, 2], kk))
            ks, zs = kk[o], Q[o, 2]; st = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]; cnt = np.diff(np.r_[st, len(ks)])
            med = np.array([zs[a + (n - 1) // 2] if n % 2 else 0.5 * (zs[a + n // 2 - 1] + zs[a + n // 2]) for a, n in zip(st, cnt)])
            ok = cnt >= 3; ff = float(((zb - med[ok]) > TOL_GAP).mean()) if ok.any() else None
        elif zsurf is not None:
            zg = zsurf(fp); src = "blockout_ground"
            if zg is None:
                return None, "no ground", None, None
        else:
            return None, "no ground", None, None
        gap = zb - zg; sup = None
        if gap > TOL_GAP:                                        
            gx, gy = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 7))
            lo, hi = fp.min(0), fp.max(0); S = np.c_[lo[0] + gx.ravel() * (hi[0] - lo[0]), lo[1] + gy.ravel() * (hi[1] - lo[1])]
            S = S[mp.contains_points(S)] if mp.contains_points(S).any() else S
            for oid, h in others:
                if h is g:
                    continue
                fp2, zb2, zt2 = footprint(h)
                if abs(zt2 - zb) <= TOL_GAP and MP(fp2).contains_points(S).mean() >= 0.3:
                    sup = oid; break
        return gap, src, sup, ff

    def evidence(self, g):
        key = (g[0],) + tuple(np.round(np.concatenate([np.ravel(x) for x in g[1:]]).astype(float), 4))
        c = self._cache.get(key)
        if c is None:
            c = self._cache[key] = self._evidence(g)
        return c

    def _evidence(self, g):
        lo, hi = aabb(g); hit = thr = nfr = occ = 0
        for f in range(len(self.O)):
            X = self.X[self.st[f]:self.st[f + 1]].astype(np.float64); o = self.O[f]
            if not len(X):
                continue
            k = ((np.maximum(X, o) >= lo - M_HIT) & (np.minimum(X, o) <= hi + M_HIT)).all(1)
            if not k.any():
                continue
            Xk = X[k]; d = Xk - o; Lr = np.linalg.norm(d, axis=1); u = d / Lr[:, None]
            hm = inside(g, Xk) | inside(g, Xk - u * M_HIT) | inside(g, Xk + u * M_HIT)
                                                                         
            th = np.zeros(len(Xk), bool)
            for s in np.arange(0.5, float(Lr.max()), STEP):
                ok = (s < Lr - M_HIT) & ~th & ~hm
                if not ok.any():
                    continue
                Pp = o + u[ok] * s; inb = ((Pp >= lo) & (Pp <= hi)).all(1)
                if not inb.any():
                    continue
                ii = np.nonzero(ok)[0][inb]; th[ii[inside(g, Pp[inb], SHRINK)]] = True
                                                                                                                                 
            oc = np.zeros(len(Xk), bool); cand = ~hm & ~th
            for s in np.arange(M_HIT, OCC_EXT, 2 * STEP):
                if not cand.any():
                    break
                Pp = Xk[cand] + u[cand] * s; inb = ((Pp >= lo) & (Pp <= hi)).all(1)
                if inb.any():
                    ii = np.nonzero(cand)[0][inb]; jj = ii[inside(g, Pp[inb])]; oc[jj] = True; cand[jj] = False
            if hm.any() or th.any():
                nfr += 1
            hit += int(hm.sum()); thr += int(th.sum()); occ += int(oc.sum())
        return hit, thr, nfr, occ

                                                                                
    def candidates(self, sc):
        out = []
        for o in sc["objects"]:
            g = solid(o)
            if g is None:
                continue
            V = volume(g)
            if V < V_MIN:
                continue
            g0 = self.init.get(o["id"])
            if g0 is None:
                why = "new"
            else:
                V0 = volume(g0); b0 = footprint(g0)[1]; b1 = footprint(g)[1]
                if V > ENLARGE * V0:
                    why = f"enlarged x{V / max(V0, 1e-6):.2f}"
                elif b1 - b0 > TOL_GAP:
                    why = f"raised {b1 - b0:+.2f} m"
                elif np.linalg.norm(centre(g) - centre(g0)) > 1.0:
                    why = f"moved {np.linalg.norm(centre(g) - centre(g0)):.1f} m"
                else:
                    continue
            out.append((o, g, V, why))
        return out

    def check(self, sc, zsurf=None):
        allsol = [(o["id"], solid(o)) for o in sc["objects"]]; allsol = [(i, g) for i, g in allsol if g is not None]
        rows = []
        for o, g, V, why in self.candidates(sc):
            gap, src, sup, ff = self.gap(g, allsol, zsurf)
            hit, thr, nfr, occ = self.evidence(g); n = hit + thr; st = thr / n if n else None
            dcam = float(self.ct.query(centre(g)[:2])[0])
            fails = []
            if gap is not None and gap > TOL_GAP and (ff is None or ff > FF_MAX) and sup is None:
                fails.append(f"floating {gap:.2f} m above the ground")
            if n >= N_MIN and st > ST_MAX:
                fails.append(f"LiDAR sees through it ({100 * st:.0f} % of {n} rays)")
            npts = int(inside(g, self.P).sum()) if (self.P is not None and n < N_MIN and occ < N_MIN) else None
            vis = self.visible(g, sc) if (n < N_MIN and occ < N_MIN) else None
            if n < N_MIN and occ < N_MIN and dcam <= 40 and vis and (npts is None or npts < N_MIN):
                fails.append(f"no LiDAR evidence ({n} rays end on / pass through it, {occ} hidden behind something)")
            fp, zb, zt = footprint(g)
            rows.append(dict(id=o["id"], category=o.get("category"), why=why, volume=round(V, 1), size=[round(float(v), 2) for v in (g[2] if g[0] == "box" else (np.ptp(fp[:, 0]), np.ptp(fp[:, 1]), zt - zb))],
                             centre=[round(float(v), 2) for v in centre(g)], bottom=round(zb, 2), gap=None if gap is None else round(gap, 2), float_share=None if ff is None else round(ff, 2), gap_src=src, supported_by=sup,
                             hit=hit, through=thr, occluded=occ, frames=nfr, lidar_pts_inside=npts, cam_visible_frames=vis, see_through=None if st is None else round(st, 3), dist_cam=round(dcam, 1), fails=fails))
        bad = [r for r in rows if r["fails"]]
        return dict(vol_n=len(rows), vol_bad=len(bad), vol_pass=not bad, vol_rows=rows)

    @staticmethod
    def visible(g, sc):

        c = centre(g); n = 0
        for F in sc["frames"]:
            w = np.linalg.inv(np.array(F["c2w"], float)); X = w[:3, :3] @ c + w[:3, 3]
            if 1.0 < X[2] < 60.0:
                u = np.array(F["K"], float) @ X; u = u[:2] / u[2]
                n += int(0 <= u[0] < sc["width"] and 0 <= u[1] < sc["height"])
        return n

    @staticmethod
    def text(r):
        s = (f"AD (e) volumes   new/enlarged solid volumes >= {V_MIN:.0f} m^3: {r['vol_n']}, failing {r['vol_bad']}  "
             f"(bottom must not float: median LiDAR ground under the footprint within {TOL_GAP} m and <= {FF_MAX:.0%} of the footprint floating, unless it sits on another body; and LiDAR see-through <= {ST_MAX:.0%} with >= {N_MIN} rays)  -> "
             + ("PASS" if r["vol_pass"] else "FAIL"))
        for x in r["vol_rows"]:
            if x["fails"]:
                s += (f"\n       {x['id']} ({x['category']}, {x['why']}, {x['size'][0]:.1f}x{x['size'][1]:.1f}x{x['size'][2]:.1f} m at xy {x['centre'][:2]}): "
                      + "; ".join(x["fails"]))
        return s


def make_rays(pkg_dir, T_pkg_to_scene, ds, max_per_frame=6000, seed=0):



    import cv2
    cams = json.load(open(f"{pkg_dir}/cameras.json")); T = np.array(T_pkg_to_scene, float); rng = np.random.default_rng(seed)
    LO = np.array([0.0, -0.33, -0.76]) if ds == "nuscenes" else np.zeros(3)
    O, X, FI = [], [], []
    for f in cams["frames"]:
        p = f"{pkg_dir}/sensor_depth/{f['frame']:05d}.png"
        if not os.path.exists(p):
            continue
        d = cv2.imread(p, -1).astype(np.float32) * 0.001; s = d.shape[1] / cams["width"]
        v, u = np.nonzero(d > 0)
        if len(v) > max_per_frame:
            k = rng.choice(len(v), max_per_frame, replace=False); v, u = v[k], u[k]
        z = d[v, u]; K = np.array(f["K"], float) * s
        Xc = np.c_[(u + 0.5 - K[0, 2] * 1) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z]
        M = T @ np.array(f["c2w"], float)
        X.append((Xc @ M[:3, :3].T + M[:3, 3]).astype(np.float32)); O.append(M[:3, :3] @ LO + M[:3, 3]); FI.append(np.full(len(z), len(O) - 1, np.int32))
    return np.array(O), np.concatenate(X), np.concatenate(FI)
