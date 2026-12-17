

import argparse, json, math, os, sys, time
import numpy as np, cv2

P = (__import__('os').environ['V2B_PROJ'])
GS = f"{P}/blockout/gold_seqrun_v20"
sys.path.insert(0, f"{P}/code/blockout_gold/gold_v2_bld")
FEATS_FORBIDDEN = ("id", "name", "category", "provenance_text", "label", "src_cls")
TYPE_RANK = ["T11", "T10", "T12", "T13", "T4", "T3", "T2", "T5", "T1", "T6", "T8", "T7"]
VLM_MAP = {"house": "T1", "row_street_front": "T2", "apartment_slab": "T3", "tower": "T4", "low_shop": "T5", "warehouse": "T6",
           "canopy_shelter": "T7", "church_hall": "T8", "arch_roof_shed": "T10", "silo_tank": "T11", "dome_building": "T12",
           "curved_facade": "T13", "irregular_special": "T0", "unclear": None}
RES = 0.25

COMPAT = {"T3": ("T4", "T2"), "T4": ("T3",), "T5": ("T2", "T6"), "T2": ("T5", "T3"), "T1": ("T2", "T5"), "T6": ("T5",)}

def jl(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d

def jd(o, p):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True); tmp = p + ".tmp"
    json.dump(o, open(tmp, "w"), indent=1, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)); os.replace(tmp, p)

def is_bld(o):
    return str(o.get("category", "")).lower() == "building"

def is_win(p):
    return p.get("sub") in ("window_panel", "shopfront") or p.get("kind") in ("panel", "shopfront") or p.get("role") == "opening"

def body_parts(o):
    return [p for p in o.get("parts") or [] if p.get("role", "body") in ("body", None) and not is_win(p)]

def part_foot(p):
    c = np.asarray(p["center"], float); R = np.asarray(p["R"], float); s = np.abs(np.asarray(p["size"], float))
    hx = R[:2, 0] * s[0] / 2; hy = R[:2, 1] * s[1] / 2
    return np.array([c[:2] - hx - hy, c[:2] + hx - hy, c[:2] + hx + hy, c[:2] - hx + hy])

def part_z(p):
    c = np.asarray(p["center"], float); R = np.asarray(p["R"], float); s = np.abs(np.asarray(p["size"], float))
    ext = np.abs(R[2]) @ s / 2
    return float(c[2] - ext), float(c[2] + ext)

def geom_of(o):

    out = []
    if o.get("parts"):
        for p in body_parts(o):
            if p.get("shape", "box") not in ("box", "cyl"):
                continue
            z0, z1 = part_z(p); out.append((part_foot(p), z0, z1))
    elif "poly" in o:
        Q = np.asarray(o["poly"], float); z0 = float(Q[:, 2].min()); out.append((Q[:, :2], z0, z0 + float(o.get("height") or 0)))
    return out or None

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

class Foot:

    def __init__(self, solids):
        allxy = np.concatenate([f for f, _, _ in solids]); hull = cv2.convexHull(allxy.astype(np.float32)).reshape(-1, 2).astype(float)
        self.L, self.W, self.u, self.v, self.c = obb(hull)
        loc = lambda X: np.c_[(X - self.c) @ self.u, (X - self.c) @ self.v]
        self.lo = np.array([-self.L / 2 - 0.5, -self.W / 2 - 0.5]); nx = int(math.ceil((self.L + 1) / RES)) + 1; ny = int(math.ceil((self.W + 1) / RES)) + 1
        self.M = np.zeros((ny, nx), np.uint8); self.top = np.full((ny, nx), -1e9); self.bot = np.full((ny, nx), 1e9)
        for f, z0, z1 in solids:
            m = np.zeros_like(self.M); q = np.round((loc(f) - self.lo) / RES * 8).astype(np.int32)
            cv2.fillPoly(m, [q], 1, shift=3); k = m > 0
            self.M |= m; self.top[k] = np.maximum(self.top[k], z1); self.bot[k] = np.minimum(self.bot[k], z0)
        self.area = float(self.M.sum()) * RES * RES
        self.rect = min(1.0, self.area / max(1e-6, self.L * self.W))
        self.loc = loc

    def cell_xy(self):
        j, i = np.nonzero(self.M); uv = self.lo + (np.c_[i, j] + 0.5) * RES
        return self.c + uv[:, :1] * self.u + uv[:, 1:] * self.v, np.c_[j, i]

    def contains(self, X, erode=0.0):
        q = np.floor((self.loc(np.asarray(X)[:, :2]) - self.lo) / RES).astype(int)
        M = self.M if erode <= 0 else cv2.erode(self.M, np.ones((2 * int(round(erode / RES)) + 1,) * 2, np.uint8))
        ok = (q[:, 0] >= 0) & (q[:, 0] < M.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < M.shape[0])
        out = np.zeros(len(q), bool); out[ok] = M[q[ok, 1], q[ok, 0]] > 0
        return out

    def wings(self, max_n=4):

        M = self.M.copy().astype(bool); tot = M.sum(); out = []
        for _ in range(max_n):
            best = None; h = np.zeros(M.shape[1], int)
            for j in range(M.shape[0]):
                h = np.where(M[j], h + 1, 0); st = []
                for i in range(len(h) + 1):
                    cur = h[i] if i < len(h) else 0; s = i
                    while st and st[-1][1] >= cur:
                        s, hh = st.pop(); a = hh * (i - s)
                        if best is None or a > best[0]:
                            best = (a, j - hh + 1, j + 1, s, i)
                    st.append((s, cur))
            if best is None or best[0] < 0.15 * tot:
                break
            a, j0, j1, i0, i1 = best
            if min(j1 - j0, i1 - i0) * RES < 4.0:
                break
            M[j0:j1, i0:i1] = False; out.append((self.lo[0] + i0 * RES, self.lo[0] + i1 * RES, self.lo[1] + j0 * RES, self.lo[1] + j1 * RES))
        return out

def cams_of(S):
    out = []
    for i, f in enumerate(S["frames"]):
        c2w = f["c2w"]; c2w = np.array(json.loads(c2w) if isinstance(c2w, str) else c2w, float)
        out.append(dict(f=int(f.get("frame", i)), K=np.array(f["K"], float), c2w=c2w, w2c=np.linalg.inv(c2w), img=f.get("image")))
    return out

def project(cam, X):
    Xc = (cam["w2c"][:3, :3] @ X.T + cam["w2c"][:3, 3:4]).T; z = Xc[:, 2]
    uv = (cam["K"] @ Xc.T).T; uv = uv[:, :2] / np.maximum(z[:, None], 1e-6)
    return uv, z

class Photo:

    def __init__(self, key, S):
        self.key = key; self.W, self.H = int(S["width"]), int(S["height"])
        self.sam = f"{GS}/gold_v2_bld/{key}/sam"
        if not os.path.exists(f"{self.sam}/meta.json"):
            self.sam = f"{GS}/gold_v2_bld/v3_all121/{key}/detail/sam"
        self.meta = jl(f"{self.sam}/meta.json") or {}
        self.rows = set(self.meta.get("rows") or []); self.M = f"{GS}/v2far/_staging/{key}/materials"; self.cache = {}
        self.shop = f"{GS}/gold_v2_bld/typed/{key}/sam_shop"

    def instances(self, f, prompt):

        fn = f"{self.sam}/{f:05d}.npz"
        if f not in self.rows or not os.path.exists(fn):
            return None
        z = np.load(fn); ds = int(self.meta.get("ds", 2)); h2, w2 = self.H // ds, self.W // ds; a = z[prompt + "__m"]
        return np.unpackbits(a, axis=1)[:, :h2 * w2].reshape(len(a), h2, w2).astype(bool) if len(a) else np.zeros((0, h2, w2), bool)

    def shop_masks(self, f, prompts):
        k = ("shop", f, prompts)
        if k in self.cache:
            return self.cache[k]
        fn = f"{self.shop}/{f:05d}.npz"
        if not os.path.exists(fn):
            self.cache[k] = None; return None
        z = np.load(fn); h2, w2 = self.H // 2, self.W // 2; m = np.zeros((h2, w2), bool)
        for p in prompts:
            a = z[p + "__m"]
            if len(a):
                m |= np.unpackbits(a, axis=1)[:, :h2 * w2].reshape(len(a), h2, w2).any(0)
        self.cache[k] = m; return m

    def masks(self, f, prompts):
        k = (f, prompts)
        if k in self.cache:
            return self.cache[k]
        fn = f"{self.sam}/{f:05d}.npz"
        if f not in self.rows or not os.path.exists(fn):
            self.cache[k] = None; return None
        z = np.load(fn); ds = int(self.meta.get("ds", 2)); h2, w2 = self.H // ds, self.W // ds; m = np.zeros((h2, w2), bool)
        for p in prompts:
            a = z[p + "__m"]
            if len(a):
                m |= np.unpackbits(a, axis=1)[:, :h2 * w2].reshape(len(a), h2, w2).any(0)
        self.cache[k] = m; return m

    def depth(self, f):
        k = ("d", f)
        if k in self.cache:
            return self.cache[k]
        fn = f"{self.M}/labels/depth/{f:05d}.png"; fc = f"{self.M}/labels/depth_conf/{f:05d}.png"
        if not os.path.exists(fn):
            self.cache[k] = None; return None
        d = cv2.imread(fn, -1).astype(np.float32) * 0.004; c = cv2.imread(fc, -1) if os.path.exists(fc) else np.full(d.shape, 4, np.uint8)
        d[(c < 2) | (d <= 0) | (d >= 0.004 * 65000)] = np.nan
        self.cache[k] = d; return d

def fit_roof(P3, F, top):

    n = len(P3)
    cells = F.M.sum()
    if n < 30:
        return dict(type="none", n=int(n), coverage=0.0, why="< 30 returns above the eave")
    uv = F.loc(P3[:, :2]); z = P3[:, 2]; u, v = uv[:, 0], uv[:, 1]
    q = np.floor((uv - F.lo) / 1.0).astype(int); cov = len(set(map(tuple, q))) / max(1.0, cells * RES * RES)
    res = {}; par = {}
    res["flat"] = float(np.std(z)); par["flat"] = dict(z=float(np.median(z)))
    for nm, a, half in (("gable_long", v, F.W / 2), ("gable_short", u, F.L / 2)):
        best = None
        for a0 in np.linspace(-0.3 * half, 0.3 * half, 13):
            A = np.c_[np.ones(n), -np.abs(a - a0)]; sol, *_ = np.linalg.lstsq(A, z, rcond=None); r = float(np.std(z - A @ sol))
            if sol[1] > 0.05 and (best is None or r < best[0]):
                best = (r, float(sol[0]), float(sol[1]), float(a0))
        if best:
            res[nm] = best[0]; par[nm] = dict(ridge=best[1], slope=best[2], off=best[3], axis="long" if nm == "gable_long" else "short")
    g = np.maximum(np.abs(v), np.abs(u) - (F.L - F.W) / 2)
    A = np.c_[np.ones(n), -g]; sol, *_ = np.linalg.lstsq(A, z, rcond=None)
    if sol[1] > 0.05:
        res["hip"] = float(np.std(z - A @ sol)); par["hip"] = dict(ridge=float(sol[0]), slope=float(sol[1]))
    A = np.c_[u, v, np.ones(n)]; sol, *_ = np.linalg.lstsq(A, z, rcond=None)
    if math.hypot(sol[0], sol[1]) >= 0.087:
        res["shed"] = float(np.std(z - A @ sol)); par["shed"] = dict(gu=float(sol[0]), gv=float(sol[1]), z0=float(sol[2]))

    A = np.c_[2 * v, 2 * z, np.ones(n)]; b = v ** 2 + z ** 2
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None); vc, zc = sol[0], sol[1]; R = math.sqrt(max(1e-6, sol[2] + vc ** 2 + zc ** 2))
        rise = float(z.max() - top)
        if 0.3 * F.W < R < 3 * F.W and zc < z.max() and rise >= 1.0:
            res["arch"] = float(np.std(np.hypot(v - vc, z - zc) - R)); par["arch"] = dict(vc=float(vc), zc=float(zc), R=float(R), rise=rise)
    except Exception:
        pass

    if F.L <= 1.3 * F.W:
        r = np.hypot(u, v); A = np.c_[2 * z, np.ones(n)]; b = r ** 2 + z ** 2
        try:
            sol, *_ = np.linalg.lstsq(A, b, rcond=None); zc = sol[0]; R = math.sqrt(max(1e-6, sol[1] + zc ** 2)); rise = float(z.max() - top)
            if rise >= 1.0 and 0.3 * F.W < R < 2 * F.L:
                res["dome"] = float(np.std(np.sqrt(np.maximum(0, R * R - r * r)) + zc - z)); par["dome"] = dict(zc=float(zc), R=float(R), rise=rise)
        except Exception:
            pass
    best = min(res, key=res.get); t = best
    if best != "flat" and not (res[best] < 0.7 * res["flat"] and float(np.percentile(z, 95) - np.percentile(z, 5)) >= 0.5):
        t = "flat"
    if best == "arch" and "gable_long" in res and res["arch"] >= 0.7 * res["gable_long"]:
        t = "gable_long" if res["gable_long"] < 0.7 * res["flat"] else "flat"
    if cov < 0.15:
        return dict(type="none", n=int(n), coverage=round(cov, 3), resid={k: round(x, 3) for k, x in res.items()}, why="coverage < 15 %")
    return dict(type=t, n=int(n), coverage=round(cov, 3), resid={k: round(x, 3) for k, x in res.items()}, params=par.get(t, {}))

def fit_circle(xy):
    A = np.c_[2 * xy, np.ones(len(xy))]; b = (xy ** 2).sum(1); sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]; R = math.sqrt(max(1e-9, sol[2] + c @ c)); r = np.linalg.norm(xy - c, axis=1)
    return c, R, float(np.std(r - R))

def front_frame(o, F, cams_xy):
    sv = ((o.get("provenance") or {}) if isinstance(o.get("provenance"), dict) else {}).get("shape_v3") or {}
    fr = sv.get("frame")
    if fr:
        return dict(o=np.array(fr["o"], float), u=np.array(fr["u"], float), n_in=np.array(fr["n_in"], float), L=float(fr["L"]), src="v3 shape frame")
    d = np.linalg.norm(cams_xy - F.c, axis=1); near = cams_xy[np.argsort(d)[:10]].mean(0)
    sgn = 1 if (near - F.c) @ F.v > 0 else -1; n_in = -F.v * sgn
    a = F.c - n_in * F.W / 2 - F.u * F.L / 2
    return dict(o=a, u=F.u, n_in=n_in, L=F.L, src="obb, side facing the nearest cameras")

def window_stats(o):
    pan = [p for p in o.get("parts") or [] if p.get("sub") == "window_panel"]
    wg = (((o.get("provenance") or {}) if isinstance(o.get("provenance"), dict) else {}).get("window_grid_v3") or {})
    faces = wg.get("faces") or []; rows = max([f.get("rows", 0) for f in faces] or [0]); hs = [f.get("h_storey") for f in faces if f.get("h_storey")]
    return dict(n_panels=len(pan), max_rows=int(rows), h_storey=float(np.median(hs)) if hs else None, faces=len(faces))

def photo_band(PH, cams, fr, zb, top):

    L = fr["L"]; o, u, n_in = fr["o"], fr["u"], fr["n_in"]
    ub = np.arange(0.25, L, 0.5)
    if len(ub) == 0:
        return None
    zs = np.arange(zb + 0.5, min(top, zb + 3.0) + 1e-6, 0.3); za = np.arange(zb + 2.0, min(top, zb + 5.0) + 1e-6, 0.3); zh = np.arange(zb + 0.5, min(top, zb + 5.5) + 1e-6, 0.25)
    vis = np.zeros(len(ub), int); gl = np.zeros(len(ub), int); aw = np.zeros(len(ub), int); hg = [[] for _ in ub]
    for cam in cams:
        if cam["f"] not in PH.rows:
            continue
        C = cam["c2w"][:3, 3]; mid = o + u * L / 2
        dirv = mid - C[:2]; dist = np.linalg.norm(dirv)
        if dist > 60 or (dirv @ n_in) <= 0:
            continue
        D = PH.depth(cam["f"])
        if D is None:
            continue
        mg = PH.masks(cam["f"], ("window", "door")); ma = PH.masks(cam["f"], ("awning",))
        if mg is None:
            continue
        sg = PH.shop_masks(cam["f"], ("storefront", "shop_window", "glass_door")); sa = PH.shop_masks(cam["f"], ("awning",))
        if sg is not None and sg.shape == mg.shape:
            mg = mg | sg
        if sa is not None and ma is not None and sa.shape == ma.shape:
            ma = ma | sa
        h2, w2 = mg.shape; sc = w2 / PH.W
        for zset, kind in ((zs, "g"), (za, "a"), (zh, "h")):
            U, Z = np.meshgrid(ub, zset, indexing="ij"); X = np.c_[(o[0] + u[0] * U - n_in[0] * 0.05).ravel(), (o[1] + u[1] * U - n_in[1] * 0.05).ravel(), Z.ravel()]
            uv, zc = project(cam, X); q = np.floor(uv * sc).astype(int)
            ok = (zc > 0.5) & (q[:, 0] >= 0) & (q[:, 0] < w2) & (q[:, 1] >= 0) & (q[:, 1] < h2)
            dd = np.full(len(X), np.nan); dd[ok] = D[np.clip(q[ok, 1], 0, D.shape[0] - 1), np.clip(q[ok, 0], 0, D.shape[1] - 1)]
            seen = ok & np.isfinite(dd) & (np.abs(dd - zc) <= np.maximum(1.0, 0.1 * zc))
            hit = np.zeros(len(X), bool)
            M = mg if kind in ("g", "h") else ma
            if M is not None:
                hit[seen] = M[q[seen, 1], q[seen, 0]]
            seen = seen.reshape(len(ub), -1); hit = hit.reshape(len(ub), -1)
            ns = seen.sum(1)
            if kind == "g":
                good = ns >= max(2, 0.5 * seen.shape[1]); vis += good; gl += good & (hit.sum(1) >= 0.4 * np.maximum(ns, 1))
            elif kind == "a":
                aw += (ns >= 2) & (hit.sum(1) >= 2)
            else:
                for i in range(len(ub)):
                    if ns[i] >= 3 and hit[i, :4].any():
                        zz = zset[hit[i]]; run = zz[0]
                        for z_ in zz[1:]:
                            if z_ - run <= 0.5:
                                run = z_
                            else:
                                break
                        hg[i].append(float(run))
    glazed = (gl >= 2) & (gl >= 0.5 * np.maximum(vis, 1))
    vb = vis >= 2
    ratio = float(glazed.sum() / max(1, vb.sum())) if vb.sum() else None
    hgs = [np.median(h) for h, g in zip(hg, glazed) if g and h]
    return dict(ub=ub.round(2).tolist(), vis=vis.tolist(), glaze=gl.tolist(), awning=aw.tolist(), glazed=glazed.astype(int).tolist(),
                ground_glaze_ratio=None if ratio is None else round(ratio, 3), n_vis_bins=int(vb.sum()),
                h_ground_rel=None if not hgs else round(float(np.median(hgs) - zb), 2), awning_bins=int((aw >= 2).sum()))

def features(key, S, Sc, PH, cams, bl):

    cams_xy = np.array([c["c2w"][:2, 3] for c in cams]); out = {}
    solids = {}
    for o in bl:
        g = geom_of(o)
        if g:
            solids[str(o["id"])] = g
    feet = {k: Foot(v) for k, v in solids.items()}
    fronts = {}
    for o in bl:
        k = str(o["id"])
        if k not in feet:
            continue
        F = feet[k]; g = solids[k]; zb = min(z0 for _, z0, _ in g); top = max(z1 for _, _, z1 in g)
        fronts[k] = front_frame(o, F, cams_xy)
        out[k] = dict(L=round(F.L, 2), W=round(F.W, 2), area=round(F.area, 1), rect=round(F.rect, 3), zb=round(zb, 2), top=round(top, 2), H=round(top - zb, 2),
                      dcam=round(float(np.min(np.linalg.norm(cams_xy - F.c, axis=1))), 1), n_parts=len(o.get("parts") or []),
                      observed_parts=sum(1 for p in o.get("parts") or [] if p.get("provenance") == "observed"))
        tops = sorted(set(np.round(F.top[F.M > 0], 1).tolist()))
        out[k]["top_levels"] = tops[-6:]; out[k]["top_spread"] = round(float(np.ptp(F.top[F.M > 0])), 2)
        out[k]["wings"] = [[round(x, 2) for x in w] for w in F.wings()]
        out[k].update(window_stats(o))
        out[k]["src"] = dict(geometry="union of body parts (v3)", front=fronts[k]["src"])

    ids = list(out)
    for k in ids:
        F = feet[k]; fr = fronts[k]; nb = []
        for j in ids:
            if j == k:
                continue
            G = feet[j]
            if np.linalg.norm(F.c - G.c) > (F.L + G.L) / 2 + 3:
                continue
            ang = math.degrees(math.acos(min(1.0, abs(float(F.u @ G.u)))))
            if ang > 12:
                continue

            A, _ = F.cell_xy(); Bc, _ = G.cell_xy()
            from scipy.spatial import cKDTree
            d, _ = cKDTree(Bc).query(A[:: max(1, len(A) // 2000)], k=1)
            gap = float(d.min()) - RES
            if gap > 1.0:
                continue
            gf = fronts[j]; off = abs(float((gf["o"] - fr["o"]) @ fr["n_in"]))
            if off <= 1.5:
                nb.append(dict(id_ref=j, gap=round(max(0.0, gap), 2), front_off=round(off, 2), dH=round(out[j]["H"] - out[k]["H"], 2)))
        out[k]["row_neighbours"] = nb

    if Sc is not None:
        from scipy.spatial import cKDTree
        for k in ids:
            F = feet[k]; f = out[k]; zb, top = f["zb"], f["top"]
            idx = Sc.bt.query_ball_point(F.c, r=math.hypot(F.L, F.W) / 2 + 2.0)
            Q = Sc.B[idx] if idx else np.zeros((0, 3))

            if len(Q):
                m = (Q[:, 2] >= top - 0.3) & (Q[:, 2] <= top + 0.6 * F.W + 1.0) & F.contains(Q, erode=0.3)
                f["roof_fit"] = fit_roof(Q[m], F, top)
            else:
                f["roof_fit"] = dict(type="none", n=0, coverage=0.0, why="no building returns near")

            m = (Q[:, 2] > zb + 1.0) & (Q[:, 2] < top - 0.3) if len(Q) else np.zeros(0, bool)
            Wp = Q[m] if len(Q) else Q
            if len(Wp) >= 80:
                Wp = Wp[np.abs(F.loc(Wp[:, :2])).max(1) <= max(F.L, F.W) / 2 + 1.5]
            f["circle"] = None
            if len(Wp) >= 80:
                sub = Wp[:: max(1, len(Wp) // 6000), :2]; c, R, rs = fit_circle(sub)
                ang = np.degrees(np.arctan2(sub[:, 1] - c[1], sub[:, 0] - c[0])); hist = np.histogram(ang, bins=36, range=(-180, 180))[0]
                cov = float((hist >= 3).sum() * 10)

                lv = F.loc(sub); dr = np.minimum(np.abs(np.abs(lv[:, 0]) - F.L / 2), np.abs(np.abs(lv[:, 1]) - F.W / 2)); rr = float(np.std(dr))
                f["circle"] = dict(c=c.round(2).tolist(), R=round(R, 2), resid=round(rs, 3), cover_deg=cov, rect_resid=round(rr, 3), n=int(len(sub)))

            fr = fronts[k]; f["arc"] = None
            if len(Q) and fr["L"] >= 10:
                rel = Q[:, :2] - fr["o"]; uu = rel @ fr["u"]; vv = rel @ fr["n_in"]
                m = (uu >= 0) & (uu <= fr["L"]) & (vv >= -1.0) & (vv <= 1.5) & (Q[:, 2] > zb + 1.0) & (Q[:, 2] < top)
                if m.sum() >= 100:
                    U, V = uu[m], vv[m]; A = np.c_[U, np.ones(len(U))]; sol, *_ = np.linalg.lstsq(A, V, rcond=None); lr = float(np.std(V - A @ sol))
                    c, R, rs = fit_circle(np.c_[U, V]); sag = R - math.sqrt(max(0.0, R * R - (fr["L"] / 2) ** 2)) if R > fr["L"] / 2 else R
                    f["arc"] = dict(line_resid=round(lr, 3), circle_resid=round(rs, 3), R=round(R, 2), sagitta=round(sag, 2), c_uv=c.round(2).tolist(), n=int(m.sum()))

            f["underside_free"] = None
            if hasattr(Sc, "T"):
                X, _ = F.cell_xy(); X = X[:: max(1, len(X) // 400)]; fr_ = []
                for x in X:
                    th, hi = Sc.column(x, zb + 0.5, min(top - 1.0, zb + 2.0))
                    if th >= 4:
                        fr_.append(hi <= 0.2 * th)
                f["underside_free"] = round(float(np.mean(fr_)), 3) if len(fr_) >= 5 else None
            f["src"]["lidar"] = "building returns (points.npz lidar_seg 14 / points_static_sem 2,3), rays (_adref lidar_rays.npz)"

    if PH is not None:
        for k in ids:
            f = out[k]
            try:
                f["photo"] = photo_band(PH, cams, fronts[k], f["zb"], f["top"])
            except Exception as e:
                f["photo"] = dict(error=str(e)[:200])
            f["src"]["photo"] = "SAM3 window/door/awning masks on the front face ground band, merged depth (conf >= 2) visibility"
    for k in ids:
        out[k]["front"] = dict(o=fronts[k]["o"].round(3).tolist(), u=fronts[k]["u"].round(5).tolist(), n_in=fronts[k]["n_in"].round(5).tolist(), L=round(fronts[k]["L"], 3))
        for bad in FEATS_FORBIDDEN:
            assert bad not in out[k], f"forbidden feature {bad}"
    return out, feet, fronts

def candidates(f):

    c = []; H = f["H"]; L, W, A = f["L"], f["W"], f["area"]; nb = f.get("row_neighbours") or []
    rf = (f.get("roof_fit") or {}).get("type", "none"); ph = f.get("photo") or {}; gr = ph.get("ground_glaze_ratio")
    ci = f.get("circle"); ar = f.get("arc")
    if ci and 1.5 <= ci["R"] <= 20 and ci["resid"] < 0.1 * ci["R"] and ci["cover_deg"] >= 120 and ci["resid"] < 0.5 * ci["rect_resid"] and ci["n"] >= 300\
            and H >= 4 and L <= 1.3 * W and abs(2 * ci["R"] - L) <= 0.3 * L and abs(2 * ci["R"] - W) <= 0.3 * W:
        c.append(("T11", f"plan circle R {ci['R']} m resid {ci['resid']} cover {ci['cover_deg']:.0f} deg"))
    rff = f.get("roof_fit") or {}; strong = rff.get("n", 0) >= 100 and rff.get("coverage", 0) >= 0.3
    if rf in ("dome", "arch") and not strong:
        rf = "none"
    if rf == "arch" and (rff.get("params") or {}).get("R", 0) < 0.4 * W:
        rf = "none"
    if rf == "dome":
        c.append(("T12", f"roof profile dome (resid {(f['roof_fit'].get('resid') or {}).get('dome')})"))
    if rf == "arch":
        c.append(("T10", f"roof profile arch (resid {(f['roof_fit'].get('resid') or {}).get('arch')})"))
    if ar and ar["sagitta"] >= 1.0 and ar["circle_resid"] < 0.5 * ar["line_resid"]:
        c.append(("T13", f"facade arc sagitta {ar['sagitta']} m (circle {ar['circle_resid']} vs line {ar['line_resid']})"))
    if W < 2.0 or A < 20:
        return [], f"thin slab / tiny volume (W {W} m, area {A} m2): no volume to template"
    if (f.get("underside_free") or 0) >= 0.6 and f["zb"] + 2.2 <= f["top"] and H <= 8:
        c.append(("T7", f"underside free {f['underside_free']}"))
    if H >= 30 or f.get("max_rows", 0) >= 9:
        c.append(("T4", f"H {H} m / rows {f.get('max_rows', 0)}"))
    if 9 <= H < 30 and (f.get("max_rows", 0) >= 3 or H >= 12):
        c.append(("T3", f"H {H} m, rows {f.get('max_rows', 0)}"))
    adj = [n for n in nb if n["gap"] <= 1.0]
    steps = f.get("top_spread", 0) >= 0.5 and L >= 15
    if 4 <= H <= 30 and (adj or steps):
        c.append(("T2", f"row neighbours {len(adj)}" + (f", roofline steps {f.get('top_spread')} m" if steps else "")))
    if H < 9 and rf in ("flat", "none") and ((L >= 8 and L / max(W, 1e-3) >= 1.2) or (gr is not None and gr >= 0.4)):
        c.append(("T5", f"H {H} m flat, L {L} x {W}" + (f", ground glazing {gr}" if gr is not None else "")))
    if H <= 12 and A <= 400 and not adj:
        c.append(("T1", f"H {H} m, area {A} m2, detached" + (f", roof {rf}" if rf not in ("none",) else "")))
    fac = max(1.0, L * H); dens = f.get("n_panels", 0) / fac * 100
    if H <= 15 and (A >= 600 or L >= 30) and dens < 3:
        c.append(("T6", f"area {A} m2 / L {L} m, windows {dens:.1f} per 100 m2"))
    rp = (f.get("roof_fit") or {}).get("params") or {}
    if rf.startswith("gable") and rp.get("ridge") and (rp["ridge"] - f["zb"]) >= 1.4 * H:
        c.append(("T8", f"ridge / eave {(rp['ridge'] - f['zb']) / max(H, 1e-3):.2f}"))
    return c, None

def fuse(f, cands, votes):

    cs = [t for t, _ in cands]; by = [f"geom:{t}({r})" for t, r in cands]
    vt = {}; remap = []
    for v in votes or []:
        t = VLM_MAP.get(v)
        if t and t not in cs:
            for c_ in COMPAT.get(t, ()):
                if c_ in cs:
                    remap.append(f"{t}->{c_}"); t = c_; break
        if t:
            vt[t] = vt.get(t, 0) + 1
    if remap:
        by.append("vlm remapped to a compatible candidate: " + ",".join(sorted(set(remap))))
    nv = sum(vt.values()); top = max(vt.items(), key=lambda x: x[1]) if vt else (None, 0)
    if votes:
        by.append("vlm:" + ",".join(f"{k}x{v}" for k, v in sorted(vt.items(), key=lambda x: -x[1])) + (f" of {len(votes)}" if votes else ""))
    specials = [t for t in cs if t in ("T10", "T11", "T12", "T13")]
    if specials:
        t = specials[0]; return t, ("high" if top[0] == t else "mid"), by
    far = f["dcam"] > 80 and f.get("observed_parts", 0) == 0
    if far:
        by = by + ["far silhouette (> 80 m, no observed part): conf capped at low"]
    if top[0] and top[1] >= 2 and top[1] >= 0.6 * nv and top[0] in cs:
        return top[0], ("low" if far else "high"), by
    against = sum(v for t, v in vt.items() if t not in cs)
    if len(cs) == 1 and against < 2:
        return cs[0], ("low" if far else "mid"), by
    if len(cs) >= 2 and not (top[0] and top[1] >= 2 and top[0] not in cs):

        if top[0] in cs and top[1] >= 1 and against == 0:
            return top[0], "mid", by + ["vlm single vote breaks the tie"]
        for t in TYPE_RANK:
            if t in cs:
                return t, "low", by + ["priority order among geometric candidates"]
    return "T0", "low", by + (["no geometric candidate"] if not cs else ["vlm majority outside the geometric candidates"])

def crops(key, S, cams, bl, outdir, n_views=3, gap=8, PH=None):
    os.makedirs(outdir, exist_ok=True); idx = {}; W, H = int(S["width"]), int(S["height"])
    for o in bl:
        b = (o.get("boxes") or [None])[0]
        if b is None and "poly" in o:
            Q = np.asarray(o["poly"], float); z0 = Q[:, 2].min(); z1 = z0 + float(o.get("height") or 0)
            corners = np.r_[np.c_[Q[:, :2], np.full(len(Q), z0)], np.c_[Q[:, :2], np.full(len(Q), z1)]]
        elif b is not None:
            c = np.asarray(b["center"], float); R = np.asarray(b["R"], float); s = np.abs(np.asarray(b["size"], float))
            corners = np.array([c + R @ (s * np.array([i, j, k]) / 2) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        else:
            continue
        cand = []
        for cam in cams:
            uv, z = project(cam, corners)
            if (z < 1.0).any():
                continue
            x0, y0 = uv.min(0); x1, y1 = uv.max(0); area = (x1 - x0) * (y1 - y0)
            if area <= 0:
                continue
            ix0, iy0, ix1, iy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            inside = max(0, ix1 - ix0) * max(0, iy1 - iy0) / area
            ia = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            if not ((inside >= 0.75 and ia >= 6000) or (inside >= 0.2 and ia >= 0.15 * W * H)):
                continue
            cand.append((ia, cam["f"], cam["img"], (ix0, iy0, ix1, iy1)))
        cand.sort(key=lambda x: -x[0]); pick = []
        for cnd in cand:
            if all(abs(cnd[1] - p[1]) >= gap for p in pick):
                pick.append(cnd)
            if len(pick) >= n_views:
                break
        views = []
        for ia, f, img, (x0, y0, x1, y1) in pick:
            im = cv2.imread(img)
            if im is None:
                continue
            mx, my = (x1 - x0) * 0.1, (y1 - y0) * 0.1
            X0, Y0, X1, Y1 = int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(W, x1 + mx)), int(min(H, y1 + my))
            cr = im[Y0:Y1, X0:X1]; s = 768 / max(cr.shape[:2])
            if s < 1:
                cr = cv2.resize(cr, (int(cr.shape[1] * s), int(cr.shape[0] * s)), interpolation=cv2.INTER_AREA)
            eid = str(o["id"]); safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in eid)
            fn = f"{outdir}/{safe}_{f}.jpg"; cv2.imwrite(fn, cr, [cv2.IMWRITE_JPEG_QUALITY, 92]); views.append(dict(file=fn, frame=f, crop=[X0, Y0, X1, Y1]))
        idx[str(o["id"])] = dict(views=views)
        if not views and PH is not None:
            try:
                idx[str(o["id"])] = dict(views=sam_crops(o, corners, cams, PH, outdir, W, H, n_views, gap), src="sam_building")
            except Exception as e:
                idx[str(o["id"])] = dict(views=[], sam_error=str(e)[:200])
    jd(idx, f"{outdir}/index.json")
    return idx

def sam_crops(o, corners, cams, PH, outdir, W, H, n_views=3, gap=8):

    ds = int(PH.meta.get("ds", 2)); cand = []
    for cam in cams:
        if cam["f"] not in PH.rows:
            continue
        uv, z = project(cam, corners)
        if (z < 1.0).any():
            continue
        x0, y0 = uv.min(0); x1, y1 = uv.max(0)
        ix0, iy0, ix1, iy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if ix1 - ix0 < 8 or iy1 - iy0 < 8:
            continue
        I = PH.instances(cam["f"], "building")
        if I is None or not len(I):
            continue
        bx0, by0, bx1, by1 = int(ix0 / ds), int(iy0 / ds), int(math.ceil(ix1 / ds)), int(math.ceil(iy1 / ds))
        D = PH.depth(cam["f"]); zlo, zhi = float(z.min()) - 3.0, float(z.max()) + 5.0; best = None
        for m in I:
            n = int(m.sum())
            if n < 200:
                continue
            ins = int(m[by0:by1, bx0:bx1].sum())
            if ins < 0.5 * n:
                continue
            if D is not None and D.shape == m.shape:
                d = D[m]; d = d[np.isfinite(d)]
                if len(d) >= 20 and not (zlo <= float(np.median(d)) <= zhi):
                    continue
            if best is None or ins > best[0]:
                ys, xs = np.nonzero(m); best = (ins, (xs.min() * ds, ys.min() * ds, (xs.max() + 1) * ds, (ys.max() + 1) * ds))
        if best:
            cand.append((best[0], cam["f"], cam["img"], best[1]))
    cand.sort(key=lambda x: -x[0]); pick = []
    for cnd in cand:
        if all(abs(cnd[1] - p[1]) >= gap for p in pick):
            pick.append(cnd)
        if len(pick) >= n_views:
            break
    views = []
    for ia, f, img, (x0, y0, x1, y1) in pick:
        im = cv2.imread(img)
        if im is None:
            continue
        mx, my = (x1 - x0) * 0.1, (y1 - y0) * 0.1
        X0, Y0, X1, Y1 = int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(W, x1 + mx)), int(min(H, y1 + my))
        cr = im[Y0:Y1, X0:X1]; s = 768 / max(cr.shape[:2])
        if s < 1:
            cr = cv2.resize(cr, (int(cr.shape[1] * s), int(cr.shape[0] * s)), interpolation=cv2.INTER_AREA)
        eid = str(o["id"]); safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in eid)
        fn = f"{outdir}/{safe}_{f}_sam.jpg"; cv2.imwrite(fn, cr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        views.append(dict(file=fn, frame=f, crop=[X0, Y0, X1, Y1], src="sam_building instance", inst_px_in_box=int(ia)))
    return views

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--crops", action="store_true"); ap.add_argument("--vlm", default=""); ap.add_argument("--no_lidar", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="reuse features from an existing type_report.json (fusion only)")
    a = ap.parse_args(); t0 = time.time(); key = a.key
    S = jl(a.scene); bl = [o for o in S["objects"] if is_bld(o)]; cams = cams_of(S)
    rep_p = f"{a.out}/type_report.json"; old = jl(rep_p) if a.reuse else None
    if old:
        feats = {k: v["features"] for k, v in old["buildings"].items()}
    else:
        Sc = None
        if not a.no_lidar and any(geom_of(o) for o in bl):
            import gv2_shape as GV
            Sc = GV.Scene(key, a.scene)
            allxy = np.concatenate([np.concatenate([f for f, _, _ in geom_of(o)]) for o in bl if geom_of(o)])
            zs = [z for o in bl if geom_of(o) for _, z0, z1 in geom_of(o) for z in (z0, z1)]
            Sc.build_free(allxy.min(0) - 5, allxy.max(0) + 5, min(zs) - 1.0, max(zs) + 2.0)
        PH = Photo(key, S)
        feats, _, _ = features(key, S, Sc, PH, cams, bl)
        print("features", len(feats), round(time.time() - t0, 1), "s", flush=True)
    if a.crops:
        cidx = crops(key, S, cams, bl, f"{a.out}/crops", PH=Photo(key, S))
        print("crops: box views", sum(1 for v in cidx.values() if v["views"] and v.get("src") != "sam_building"), "sam views",
              sum(1 for v in cidx.values() if v["views"] and v.get("src") == "sam_building"), "none", sum(1 for v in cidx.values() if not v["views"]), flush=True); print("crops done", round(time.time() - t0, 1), "s", flush=True)
    V = jl(a.vlm) if a.vlm else None
    out = dict(key=key, scene=a.scene, spec="docs/spec/BUILDING_TEMPLATES_v02.md", tool="ba_type.py", forbidden_features=list(FEATS_FORBIDDEN),
               vlm=bool(V), buildings={})
    for k, f in feats.items():
        cs, special = candidates(f); votes = [x["label"] for x in (V or {}).get(k, [])] if V else None
        t, conf, by = fuse(f, cs, votes) if special is None else ("T0", "low", [special])
        comp = "T9" if len(f.get("wings") or []) >= 2 else None
        out["buildings"][k] = dict(type=t, conf=conf, composite=comp, t0_reason=special if t == "T0" else None, cands=[c for c, _ in cs], by=by, vlm_votes=votes, features=f)
    from collections import Counter
    out["distribution"] = dict(Counter(v["type"] for v in out["buildings"].values()))
    out["conf"] = dict(Counter(v["conf"] for v in out["buildings"].values()))
    out["secs"] = round(time.time() - t0, 1)
    jd(out, rep_p)
    print("typed", key, out["distribution"], out["conf"], out["secs"], "s", flush=True)

if __name__ == "__main__":
    main()
