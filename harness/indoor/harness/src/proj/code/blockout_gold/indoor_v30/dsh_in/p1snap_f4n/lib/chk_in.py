#!/usr/bin/env python
"""chk_in.py -- v2b indoor gold rev30: automatic checks + generic fixes for a teacher gold std scene (W200-W206).

  python chk_in.py --scene S --start START --pkg PKGDIR --decisions D.jsonl --out DIR [--fix] [--no_cov]

Every detector has a fix: detect -> local fix -> re-detect (<= --iters rounds); a fix stage is kept only if the blk depth metric
(rendered depth vs referee GT depth, approximate err_c / hole) does not get worse; items that cannot be fixed become English
feedback items (fb_items) for the next teacher round.  Detectors (order = indoor priority):
  W200 room closure      floor-polygon edges with no wall / door / window / glass / tall solid within 0.30 m; isolated single walls
                         fix: inferred wall on the open edge stretch, GT depth decides (see-through = opening -> never a wall)
  W201 ceiling missing   floor cells where GT depth sees a ceiling (>= 2 m above the floor) not covered by any ceiling entity
                         fix: inferred ceiling slab at the GT ceiling height (small pieces merged into the neighbouring ceiling)
  W202 person continuity gaps inside a track, jumps (> 2.5 m/s), identity swaps; fix: interpolate boxes + poses (GT people: report only)
  W203 deletion w/o evidence  start object missing in the result, no decisions.jsonl entry naming it with >= 2 frame numbers -> restore
  W204 person deleted    start person missing in the result -> always restore (people are only rescaled, never deleted)
  W205 floating          static object bottom > 5 cm above floor / supporting top faces, not touching a wall / side / ceiling -> drop
                         (local_p1 h round: gold mounted classes near a wall / ceiling exempt, p1_hang.py)
  W206 fragment          R03 rule (regression_check_og2.r03_fragments): envelope min side < 5 cm or volume < 1 L -> merge into the
                         supporting parent (generic classes) or thicken to 5 cm / 1 L.  Must end at 0.
  COV  coverage          copy of gold_v2b_trial/post/coverage_check.py (report / feedback only)
"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import argparse, json, os, re, sys, time, copy, math, glob, subprocess, fnmatch
import numpy as np, cv2
from scipy import ndimage

P = (V2B_PROJ)
HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE = f"{P}/data/indoor_v30/gold/harness/baseline_gold_v28.json"
PY = sys.executable

# ---------------------------------------------------------------- categories
BARRIER_TOK = ("wall", "door", "window", "glass", "partition", "column", "pillar", "pier", "railing", "balustrade", "fence",
               "curtain", "elevator", "header", "sill", "jamb")
FLOOR_TOK = ("floor", "ramp", "ground")
CEIL_TOK = ("ceiling", "soffit", "roof")
LIGHT_TOK = ("light", "lamp", "pendant", "chandelier", "fan")
GENERIC_TOK = ("other_object", "clutter", "misc", "unknown", "object", "fragment", "debris", "stuff", "item")


def cat(o):
    return str(o.get("category", "")).lower()


def has(c, toks):
    return any(t in c for t in toks)


def is_person(o):
    return o.get("kind") == "human" or cat(o) in ("person", "pedestrian", "human")


def is_gt_person(o):
    s = str(o.get("src", "")) + " " + str(o.get("pose_src", ""))
    return bool(re.search(r"ground[- ]?truth|\bGT\b", s, re.I)) or str(o.get("id", "")).startswith("gt_")


def is_static(o):
    return o.get("kind") not in ("human", "dynamic") and not is_person(o) and "poly" not in o and o.get("boxes") \
        and len(o["boxes"]) == 1 and int(o["boxes"][0].get("frame", -1)) == -1


# ---------------------------------------------------------------- geometry
SG = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def corners(b):
    c = np.asarray(b["center"], float); R = np.asarray(b.get("R", np.eye(3)), float).reshape(3, 3); h = np.asarray(b["size"], float) / 2
    return c + (SG * h) @ R.T


def solids(o):
    """list of 8x3 corner arrays (static geometry). poly objects -> prism corners."""
    if "poly" in o:
        q = np.asarray(o["poly"], float)
        z0 = float(q[:, 2].mean()); up = float(o.get("height", 0.0) or 0.0)
        dn = float(o.get("thickness", 0.02 if not up else 0.0) or 0.0)
        lo, hi = z0 - dn, z0 + up
        return [np.vstack([np.c_[q[:, :2], np.full(len(q), lo)], np.c_[q[:, :2], np.full(len(q), hi)]])]
    if o.get("parts"):
        return [corners(p) for p in o["parts"]]
    if o.get("boxes"):
        return [corners(o["boxes"][0])]
    return []


def envelope(o):
    S = solids(o)
    if not S:
        return None
    a = np.vstack(S); return a.min(0), a.max(0)


def hull2(pts):
    return cv2.convexHull(np.ascontiguousarray(np.asarray(pts, np.float32)[:, :2])).reshape(-1, 2).astype(np.float64)


def hull_inter(h1, h2):
    try:
        a, _ = cv2.intersectConvexConvex(h1.astype(np.float32), h2.astype(np.float32))
        return float(a)
    except cv2.error:
        return 0.0


def hull_area(h):
    return float(abs(cv2.contourArea(h.astype(np.float32)))) if len(h) >= 3 else 0.0


def dilate_hull(h, r):
    c = h.mean(0); d = h - c; n = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    return c + d + d / n * r


def r03_env(o):
    """exact R03 envelope (regression_check_og2.r03_fragments); None = not checked."""
    if o.get("kind") in ("dynamic", "human") or ("poly" in o and float(o.get("height", 0) or 0) < 0.05):
        return None
    if o.get("parts"):
        pts = np.concatenate([corners(p) for p in o["parts"]]); return np.sort(pts.max(0) - pts.min(0))
    if o.get("boxes"):
        return np.sort(o["boxes"][0]["size"])
    if "poly" in o:
        q = np.asarray(o["poly"], float); return np.sort([np.ptp(q[:, 0]), np.ptp(q[:, 1]), float(o["height"])])
    return None


class Grid:
    def __init__(self, lo, hi, res=0.05, pad=1.0):
        self.res = res; self.x0, self.y0 = lo[0] - pad, lo[1] - pad
        self.W = int(math.ceil((hi[0] - lo[0] + 2 * pad) / res)); self.H = int(math.ceil((hi[1] - lo[1] + 2 * pad) / res))

    def px(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2); return np.c_[(xy[:, 0] - self.x0) / self.res, (xy[:, 1] - self.y0) / self.res]

    def xy(self, ij):  # ij = (col, row) array
        ij = np.asarray(ij, float).reshape(-1, 2); return np.c_[self.x0 + (ij[:, 0] + 0.5) * self.res, self.y0 + (ij[:, 1] + 0.5) * self.res]

    def fill(self, m, poly, val=1):
        p = np.round(self.px(poly) * 4).astype(np.int32)
        cv2.fillPoly(m, [p], val, lineType=cv2.LINE_8, shift=2)
        cv2.polylines(m, [p], True, val, 1, lineType=cv2.LINE_8, shift=2)

    def inside(self, xy):
        p = self.px(xy).astype(int); return (p[:, 0] >= 0) & (p[:, 0] < self.W) & (p[:, 1] >= 0) & (p[:, 1] < self.H)

    def at(self, m, xy, default=0):
        p = self.px(xy).astype(int); ok = self.inside(xy); out = np.full(len(p), default, dtype=m.dtype)
        out[ok] = m[p[ok, 1], p[ok, 0]]; return out


# ---------------------------------------------------------------- package (cameras, GT depth)
class Pkg:
    def __init__(self, pkg):
        self.dir = pkg
        T = np.eye(4)
        b = f"{pkg}/bridge/LABELS_TO_SCENE.json"
        if os.path.exists(b):
            T = np.asarray(json.load(open(b)).get("T_pkg_to_scene", np.eye(4)), float)
        self.T = T
        cams = json.load(open(f"{pkg}/materials/cameras.json"))
        self.W, self.H = cams["width"], cams["height"]
        self.cam = {int(f["frame"]): (np.asarray(f["K"], float), T @ np.asarray(f["c2w"], float)) for f in cams["frames"]}
        rf = json.load(open(f"{pkg}/referee/frames.json")) if os.path.exists(f"{pkg}/referee/frames.json") else {"frames": []}
        for f in rf["frames"]:
            self.cam.setdefault(int(f["frame"]), (np.asarray(f["K"], float), T @ np.asarray(f["c2w"], float)))
        self.vis = sorted(int(os.path.basename(x)[:-4]) for x in glob.glob(f"{pkg}/materials/sensor_depth/*.png"))
        self.ref = sorted(int(os.path.basename(x)[:-4]) for x in glob.glob(f"{pkg}/referee/sensor_depth/*.png"))
        self._d = {}
        mf = f"{pkg}/MANIFEST.json"
        self.unit = 0.001
        try:
            si = json.load(open(f"{pkg}/materials/SCENE_INFO.json"))
            self.unit = float(si.get("sensor_depth", {}).get("unit_per_step", 0.001)) if isinstance(si.get("sensor_depth"), dict) else 0.001
        except Exception:
            pass

    def depth(self, f, referee=False):
        k = (f, referee)
        if k not in self._d:
            p = f"{self.dir}/{'referee' if referee else 'materials'}/sensor_depth/{f:05d}.png"
            d = cv2.imread(p, -1)
            self._d[k] = None if d is None else d.astype(np.float32) * self.unit
        return self._d[k]

    def project(self, f, X):
        """world pts -> (u, v, zc) in the depth image of frame f"""
        K, c2w = self.cam[f]; w2c = np.linalg.inv(c2w); Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
        d = self.depth(f); sx = d.shape[1] / self.W; sy = d.shape[0] / self.H
        z = Xc[:, 2]; zs = np.where(z > 1e-6, z, 1e-6)
        u = (K[0, 0] * Xc[:, 0] / zs + K[0, 2]) * sx; v = (K[1, 1] * Xc[:, 1] / zs + K[1, 2]) * sy
        return u, v, z

    def probe(self, X, frames=None, tol_abs=0.15, tol_rel=0.05):
        """per point x frame: 1 = GT surface there (support), 2 = GT sees THROUGH (surface farther), 3 = occluded, 0 = not in view"""
        frames = self.vis if frames is None else frames
        out = np.zeros((len(X), len(frames)), np.int8)
        for j, f in enumerate(frames):
            d = self.depth(f)
            if d is None:
                continue
            u, v, z = self.project(f, X); H, W = d.shape
            ok = (z > 0.15) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
            if not ok.any():
                continue
            g = np.zeros(len(X), np.float32); g[ok] = d[v[ok].astype(int), u[ok].astype(int)]
            ok &= g > 0.05
            tol = np.maximum(tol_abs, tol_rel * z)
            out[ok & (np.abs(g - z) <= tol), j] = 1
            out[ok & (g > z + tol), j] = 2
            out[ok & (g < z - tol), j] = 3
        return out

    def backproject(self, f, stride=4):
        d = self.depth(f)
        if d is None:
            return np.zeros((0, 3))
        K, c2w = self.cam[f]; H, W = d.shape; sx = W / self.W; sy = H / self.H
        vv, uu = np.mgrid[0:H:stride, 0:W:stride]; z = d[vv, uu]; m = (z > 0.1) & (z < 30)
        x = ((uu[m] + 0.5) / sx - K[0, 2]) / K[0, 0] * z[m]; y = ((vv[m] + 0.5) / sy - K[1, 2]) / K[1, 1] * z[m]
        Xc = np.c_[x, y, z[m]]; return Xc @ c2w[:3, :3].T + c2w[:3, 3]


def frame_ids(fr_list):
    return [int(o) for o in re.findall(r"\d+", " ".join(fr_list))]


# ---------------------------------------------------------------- blk depth metric (approx err_c / hole on referee GT depth)
class Metric:
    def __init__(self, pkg, scale=0.5, dev="cuda"):
        for p in (f"{P}/code/common/scripts", f"{P}/code/blockout_gold/blk_v17", f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd"):
            if p not in sys.path:
                sys.path.insert(0, p)
        import gpu_render as GR, people_patch, hd_patch
        people_patch.install(GR); hd_patch.install(GR)
        self.GR = GR; self.raster = GR.Raster(dev); self.pkg = pkg; self.scale = scale; self.n = 0

    def __call__(self, sc, scene_dir):
        import torch
        S2 = json.loads(json.dumps(sc)); fr = S2["frames"]
        byid = {int(f["frame"]): f for f in fr}
        n = max(max(byid), max(self.pkg.ref or [0])) + 1
        lst = []
        for i in range(n):
            f = dict(byid.get(i) or byid[min(byid, key=lambda k: abs(k - i))]); f["frame"] = i
            if i in self.pkg.cam:
                K, c2w = self.pkg.cam[i]; f["K"] = K.tolist(); f["c2w"] = c2w.tolist()
            lst.append(f)
        S2["frames"] = lst
        # g: the wearer hands (p1_hands.py, category hand) are never in the GT / scan depth (ADT twin render, scan meshes) -> not scored
        S2["objects"] = [o for o in S2["objects"] if o.get("category") not in ("hand", "wearer_body")]   # + Nymeria XSens wearer legs / torso
        res = self.GR.passes(S2, self.pkg.ref, self.scale, raster=self.raster, scene_dir=scene_dir)
        errs, holes, meds = [], [], []
        for f in self.pkg.ref:
            d, idx = res[f]
            d = d.cpu().numpy() if torch.is_tensor(d) else np.asarray(d); idx = idx.cpu().numpy() if torch.is_tensor(idx) else np.asarray(idx)
            g = self.pkg.depth(f, referee=True)
            if g is None:
                continue
            g = cv2.resize(g, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST)
            v = (g > 0.1) & (g < 30); hit = idx > 0
            rel = np.ones_like(g); hv = v & hit
            rel[hv] = np.minimum(np.abs(d[hv] - g[hv]) / g[hv], 1.0)
            if v.sum() < 50:
                continue
            errs.append(float(rel[v].mean())); holes.append(float((v & ~hit).sum() / v.sum()))
            meds.append(float(np.median(rel[hv])) if hv.any() else 1.0)
        self.n += 1
        return dict(err_c_approx=round(float(np.mean(errs)), 5), hole=round(float(np.mean(holes)), 5),
                    med_rel=round(float(np.mean(meds)), 5), n_frames=len(errs))


def worse(a, b, tol=5e-4):
    """b worse than a?"""
    return b["err_c_approx"] > a["err_c_approx"] + tol or b["hole"] > a["hole"] + tol


# ---------------------------------------------------------------- scene context
class Ctx:
    def __init__(self, sc, pkg):
        self.sc = sc; self.pkg = pkg
        objs = sc["objects"]
        allp = [np.vstack(solids(o)) for o in objs if solids(o) and not is_person(o)]
        A = np.vstack(allp) if allp else np.zeros((1, 3))
        cams = np.array([c[1][:3, 3] for c in pkg.cam.values()]) if pkg.cam else A[:1]
        lo = np.minimum(np.percentile(A, 0.5, 0), cams.min(0)); hi = np.maximum(np.percentile(A, 99.5, 0), cams.max(0))
        self.G = Grid(lo, hi, 0.05, 1.5)
        G = self.G
        self.floors = [o for o in objs if "poly" in o and has(cat(o), FLOOR_TOK)]
        self.ceils = [o for o in objs if has(cat(o), CEIL_TOK) and not is_person(o)]
        self.F = np.zeros((G.H, G.W), np.uint8); self.Fz = np.full((G.H, G.W), np.nan, np.float32)
        for o in self.floors:
            m = np.zeros_like(self.F); G.fill(m, np.asarray(o["poly"])[:, :2]); self.F |= m
            self.Fz[m > 0] = float(np.mean(np.asarray(o["poly"])[:, 2]))
        self.fz_med = float(np.nanmedian(self.Fz)) if np.isfinite(self.Fz).any() else float(lo[2])
        # ceiling mask + ceiling z
        self.C = np.zeros_like(self.F); self.Cz = np.full((G.H, G.W), np.nan, np.float32)
        for o in self.ceils:
            m = np.zeros_like(self.F)
            if "poly" in o:
                G.fill(m, np.asarray(o["poly"])[:, :2]); z = float(np.mean(np.asarray(o["poly"])[:, 2]))
            else:
                S = np.vstack(solids(o)); G.fill(m, hull2(S)); z = float(S[:, 2].min())
            self.C |= m; self.Cz[m > 0] = np.fmax(self.Cz[m > 0], z) if np.isfinite(self.Cz[m > 0]).any() else z
        # barrier per object (index into objs)
        self.bar_ids = [i for i, o in enumerate(objs) if not is_person(o) and solids(o) and self._is_barrier(o)]
        self.B = np.zeros((G.H, G.W), np.int32); self.Bmask = {}
        for i in self.bar_ids:
            o = objs[i]; m = np.zeros((G.H, G.W), np.uint8)
            for S in solids(o):
                G.fill(m, hull2(S))
            if "poly" in o:
                p = np.round(G.px(np.asarray(o["poly"])[:, :2]) * 4).astype(np.int32); cv2.polylines(m, [p], True, 1, 2, shift=2)
            self.Bmask[i] = m; self.B += m.astype(np.int32)
        wt = [float(np.vstack(solids(objs[i]))[:, 2].max()) for i in self.bar_ids if "wall" in cat(objs[i])]
        self.wall_top = float(np.median(wt)) if wt else self.fz_med + 2.7
        # static parts for support tests
        self.parts = []   # (obj index, hull2, zlo, zhi)
        for i, o in enumerate(objs):
            if is_person(o) or o.get("kind") == "dynamic" or not solids(o):
                continue
            if "poly" in o and has(cat(o), FLOOR_TOK + CEIL_TOK):
                continue
            for S in solids(o):
                self.parts.append((i, hull2(S), float(S[:, 2].min()), float(S[:, 2].max())))

    def _is_barrier(self, o):
        c = cat(o)
        if has(c, FLOOR_TOK + CEIL_TOK):
            return False
        if has(c, BARRIER_TOK) or c in ("stairs", "staircase"):
            return True
        if o.get("kind") == "dynamic":
            return False
        S = np.vstack(solids(o)); return (S[:, 2].max() - S[:, 2].min()) >= 1.8   # tall solid (wardrobe, tall shelf) closes a wall run

    def floor_z(self, xy):
        z = self.G.at(self.Fz, xy, np.nan)
        return np.where(np.isfinite(z), z, self.fz_med)

    def ceil_z(self, xy):
        z = self.G.at(self.Cz, xy, np.nan)
        return np.where(np.isfinite(z), z, self.wall_top)

    def best_frame(self, X):
        """frame (visible-depth frames first) where the most of X is in view and not occluded"""
        X = np.asarray(X, float).reshape(-1, 3)
        pr = self.pkg.probe(X)
        if pr.size == 0:
            return None
        sc = ((pr == 1) | (pr == 2)).sum(0)
        return int(self.pkg.vis[int(sc.argmax())]) if sc.max() > 0 else None


def poly_edges(poly):
    q = np.asarray(poly, float)[:, :2]
    if len(q) > 2 and np.allclose(q[0], q[-1]):
        q = q[:-1]
    area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
    for k in range(len(q)):
        a, b = q[k], q[(k + 1) % len(q)]; d = b - a; L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        t = d / L; n = np.array([t[1], -t[0]]) if area > 0 else np.array([-t[1], t[0]])   # outward normal
        yield a, b, t, n, L


# ================================================================ W200 room closure
def _dp_split(pts, eps):
    """split an ordered point chain into straight pieces (Douglas-Peucker break points)"""
    if len(pts) < 3:
        return [pts]
    a, b = pts[0], pts[-1]; d = b - a; L = np.linalg.norm(d)
    dist = np.abs(np.cross(d, pts - a)) / L if L > 1e-9 else np.linalg.norm(pts - a, axis=1)
    k = int(np.argmax(dist))
    if dist[k] <= eps:
        return [pts]
    return _dp_split(pts[:k + 1], eps) + _dp_split(pts[k:], eps)


def det_w200(ctx, rad=0.30, step=0.10):
    G = ctx.G; objs = ctx.sc["objects"]
    Bd = cv2.dilate((ctx.B > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(rad / G.res) + 1,) * 2))
    tot = 0; runs = []
    for o in ctx.floors:
        z0 = float(np.mean(np.asarray(o["poly"])[:, 2])); ccw = None
        PTS, BAD = [], []
        for a, b, t, n, L in poly_edges(o["poly"]):
            s = np.arange(step / 2, L, step); P2 = a + s[:, None] * t
            inner = G.at(ctx.F, P2 - n * 0.15) > 0; outer = G.at(ctx.F, P2 + n * 0.15) > 0
            edge = ~(inner & outer)                       # shared edge between two floor pieces: not a room boundary
            cov = G.at(Bd, P2) > 0
            tot += int(edge.sum()); PTS.append(P2); BAD.append(edge & ~cov)
            if ccw is None:
                ccw = bool(np.cross(np.r_[t, 0], np.r_[n, 0])[2] < 0)   # outward normal on the right of travel = ccw polygon
        if not PTS:
            continue
        PTS = np.vstack(PTS); BAD = np.concatenate(BAD); N = len(BAD)
        if not BAD.any():
            continue
        # circular contiguous bad stretches (they may turn corners of a jagged outline), then straight pieces (Douglas-Peucker 0.15 m)
        st = int(np.argmin(BAD)) if not BAD.all() else 0
        order = np.r_[np.arange(st, N), np.arange(0, st)]
        k = 0
        while k < N:
            if not BAD[order[k]]:
                k += 1; continue
            j = k
            while j + 1 < N and BAD[order[j + 1]]:
                j += 1
            ch = PTS[order[k:j + 1]]
            for piece in _dp_split(ch, 0.15):
                if len(piece) < 2:
                    continue
                c = piece.mean(0); u, sv, vt = np.linalg.svd(piece - c, full_matrices=False); ax = vt[0]
                if ax @ (piece[-1] - piece[0]) < 0:
                    ax = -ax
                pr = (piece - c) @ ax; p0 = c + ax * (pr.min() - step / 2); p1 = c + ax * (pr.max() + step / 2)
                nrm = np.array([ax[1], -ax[0]]) if ccw else np.array([-ax[1], ax[0]])
                if G.at(ctx.F, (c + nrm * 0.2)[None])[0] > 0 and G.at(ctx.F, (c - nrm * 0.2)[None])[0] == 0:
                    nrm = -nrm
                runs.append(dict(floor=o["id"], p0=p0.tolist(), p1=p1.tolist(), n=nrm.tolist(), t=ax.tolist(), len=float(np.linalg.norm(p1 - p0)), z0=z0,
                                 n_samples=len(piece)))
            k = j + 1
    open_len = sum(r["len"] for r in runs); nbad = sum(r["n_samples"] for r in runs)
    # isolated walls
    iso = []
    for i in ctx.bar_ids:
        o = objs[i]
        if "wall" not in cat(o):
            continue
        S = np.vstack(solids(o)); xy = S[:, :2]; c = xy.mean(0)
        u, sv, vt = np.linalg.svd(xy - c, full_matrices=False); ax = vt[0]; pr = (xy - c) @ ax
        if pr.max() - pr.min() < 0.3:
            continue
        other = (ctx.B - ctx.Bmask[i]) > 0
        r = int(round(0.30 / G.res)); ends = []
        for e in (c + ax * pr.min(), c + ax * pr.max()):
            p = G.px(e)[0].astype(int)
            w = other[max(p[1] - r, 0):p[1] + r + 1, max(p[0] - r, 0):p[0] + r + 1]
            ends.append(bool(w.any()))
        if not any(ends):
            iso.append(dict(id=o["id"], ends=[(c + ax * pr.min()).tolist(), (c + ax * pr.max()).tolist()], len=float(pr.max() - pr.min())))
    ratio = nbad / max(tot, 1)
    runs = [r for r in runs if r["len"] >= 0.2]
    return dict(open_ratio=round(ratio, 4), open_len_m=round(open_len, 2), n_runs_ge0p5=sum(1 for r in runs if r["len"] >= 0.5),
                boundary_m=round(tot * step, 1), isolated_walls=len(iso), runs=runs, isolated=iso)


def wall_probe(ctx, p0, p1, z0, h):
    """GT depth test of a wall plane on segment p0-p1: per 0.1 m column -> 'wall' (surface there) / 'open' (seen through) / 'unobs'"""
    p0 = np.asarray(p0); p1 = np.asarray(p1); L = np.linalg.norm(p1 - p0); t = (p1 - p0) / max(L, 1e-9)
    s = np.arange(0.05, L, 0.10); zs = np.arange(z0 + 0.3, z0 + min(h, 2.3), 0.2)
    if not len(s) or not len(zs):
        return [], {}
    X = np.array([[*(p0 + si * t), z] for si in s for z in zs])
    pr = ctx.pkg.probe(X).reshape(len(s), len(zs), -1)
    col = []
    frames_sup, frames_see = {}, {}
    for k in range(len(s)):
        q = pr[k]; sup = (q == 1).sum(); see = (q == 2).sum()
        if sup + see < 3:
            col.append("unobs"); continue
        col.append("open" if see > 0.5 * (sup + see) else "wall")
        for j in np.nonzero((q == 1).any(0))[0]:
            frames_sup[ctx.pkg.vis[j]] = frames_sup.get(ctx.pkg.vis[j], 0) + 1
        for j in np.nonzero((q == 2).any(0))[0]:
            frames_see[ctx.pkg.vis[j]] = frames_see.get(ctx.pkg.vis[j], 0) + 1
    return col, dict(sup=frames_sup, see=frames_see, s=s.tolist())


def fix_w200(sc, ctx, det, add_unobs=True, min_len=0.5):
    """inferred walls on open floor-edge stretches; GT see-through columns are openings (never walled)."""
    objs = sc["objects"]; items, fb, nid = [], [], 0
    for r in det["runs"]:
        if r["len"] < min_len:
            continue
        p0 = np.asarray(r["p0"]); p1 = np.asarray(r["p1"]); n = np.asarray(r["n"]); t = np.asarray(r["t"])
        mid = (p0 + p1) / 2; h = float(ctx.ceil_z(mid[None])[0] - r["z0"])
        if not (1.8 <= h <= 8.0):
            h = float(ctx.wall_top - r["z0"])
        col, ev = wall_probe(ctx, p0, p1, r["z0"], h)
        if not col:
            continue
        s = np.asarray(ev["s"])
        # contiguous pieces of same class
        k = 0
        while k < len(col):
            j = k
            while j + 1 < len(col) and (col[j + 1] == "open") == (col[k] == "open"):
                j += 1
            a = p0 + max(s[k] - 0.05, 0) * t; b = p0 + min(s[j] + 0.05, r["len"]) * t; L = float(np.linalg.norm(b - a))
            seg = col[k:j + 1]
            if col[k] == "open":
                if L >= 0.4:
                    fr = sorted(ev["see"], key=lambda f: -ev["see"][f])[:3]
                    fb.append(dict(det="W200", kind="opening", p0=a.tolist(), p1=b.tolist(), z=r["z0"], frames=fr,
                                   text=f"ROOM CLOSURE (W200): the floor edge from ({a[0]:.2f}, {a[1]:.2f}) to ({b[0]:.2f}, {b[1]:.2f}) at z={r['z0']:.2f} ({L:.1f} m) "
                                        f"has no wall, door or window, and the GT depth sees THROUGH it (frames {', '.join('f%d' % f for f in fr)}): it is an opening. "
                                        f"Check those frames: model it as a doorway / door / glass / railing if the photo shows one, otherwise leave it open; do not build a solid wall there."))
            elif L >= min_len:
                nsup = sum(1 for c in seg if c == "wall"); nun = sum(1 for c in seg if c == "unobs")
                if nsup == 0 and not add_unobs:
                    fb.append(dict(det="W200", kind="unobserved", p0=a.tolist(), p1=b.tolist(), z=r["z0"], frames=[],
                                   text=f"ROOM CLOSURE (W200): floor edge ({a[0]:.2f}, {a[1]:.2f})-({b[0]:.2f}, {b[1]:.2f}) ({L:.1f} m) has no wall and no frame sees it: close the room there if the layout implies a wall."))
                else:
                    fr = sorted(ev["sup"], key=lambda f: -ev["sup"][f])[:5]
                    items.append(dict(p0=a, p1=b, n=n, z0=r["z0"], h=h, L=L, floor=r["floor"],
                                      evidence=dict(rule="W200 open floor edge", gt_depth_support_cols=nsup, unobserved_cols=nun,
                                                    total_cols=len(seg), support_frames=fr, see_through_cols=0)))
            k = j + 1
    applied = []
    for it in items:
        ext = _extend_collinear(objs, it)
        if ext:
            applied.append(dict(kind="extend", id=ext, L=round(it["L"], 2), evidence=it["evidence"])); continue
        a, b, n = it["p0"], it["p1"], it["n"]; z = it["z0"]; th = 0.12
        poly = [[*a, z], [*b, z], [*(b + n * th), z], [*(a + n * th), z]]
        nid += 1; oid = f"w200_wall_{nid}"
        while any(o["id"] == oid for o in objs):
            nid += 1; oid = f"w200_wall_{nid}"
        objs.append(dict(id=oid, category="wall", kind="stuff", poly=[[round(v, 4) for v in p] for p in poly], height=round(it["h"], 3),
                         thickness=0.0, inferred=True, evidence=it["evidence"], src="chk_in W200 (inferred, GT-depth checked)"))
        applied.append(dict(kind="new", id=oid, L=round(it["L"], 2), evidence=it["evidence"]))
    return applied, fb


def _extend_collinear(objs, it):
    """extend an existing 4-vertex poly wall that is collinear with the new stretch and touches its end (no new piece)."""
    a, b = it["p0"], it["p1"]; t = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    for o in objs:
        if "poly" not in o or "wall" not in cat(o) or len(o["poly"]) != 4:
            continue
        q = np.asarray(o["poly"], float)
        if abs(float(q[:, 2].mean()) - it["z0"]) > 0.15:
            continue
        xy = q[:, :2]; c = xy.mean(0); u, sv, vt = np.linalg.svd(xy - c); ax = vt[0]
        if abs(float(ax @ t)) < math.cos(math.radians(8)):
            continue
        nrm = np.array([-ax[1], ax[0]])
        if abs(float((a - c) @ nrm)) > 0.2 or abs(float((b - c) @ nrm)) > 0.2:
            continue
        pr = (xy - c) @ ax; lo, hi = pr.min(), pr.max(); pa, pb = sorted([float((a - c) @ ax), float((b - c) @ ax)])
        if pa > hi + 0.4 or pb < lo - 0.4:
            continue
        nlo, nhi = min(lo, pa), max(hi, pb)
        if nlo >= lo - 1e-6 and nhi <= hi + 1e-6:
            return o["id"]
        new = []
        for k in range(4):
            v = xy[k]; p = (v - c) @ ax; off = v - c - p * ax
            p2 = nlo if abs(p - lo) < abs(p - hi) else nhi
            new.append([*(c + p2 * ax + off), q[k, 2]])
        o["poly"] = [[round(float(x), 4) for x in p] for p in new]
        o.setdefault("extended_by", []).append(dict(det="W200", from_len=round(float(hi - lo), 3), to_len=round(float(nhi - nlo), 3), evidence=it["evidence"]))
        return o["id"]
    return None


# ================================================================ W201 ceiling
def ceil_obs(ctx, stride=4, fstep=2):
    G = ctx.G; mx = np.full((G.H, G.W), -np.inf, np.float32); cnt = np.zeros((G.H, G.W), np.int32)
    pts = [ctx.pkg.backproject(f, stride) for f in ctx.pkg.vis[::fstep]]
    X = np.vstack(pts) if pts else np.zeros((0, 3))
    X = X[G.inside(X[:, :2])]
    if not len(X):
        return mx, cnt
    p = G.px(X[:, :2]).astype(int); fz = ctx.floor_z(X[:, :2]); h = X[:, 2] - fz
    k = (G.at(ctx.F, X[:, :2]) > 0) & (h >= 2.0)
    np.maximum.at(mx, (p[k, 1], p[k, 0]), X[k, 2]); tot = np.zeros_like(cnt); np.add.at(tot, (p[k, 1], p[k, 0]), 1)
    top = k & (X[:, 2] >= mx[p[:, 1], p[:, 0]] - 0.10)
    np.add.at(cnt, (p[top, 1], p[top, 0]), 1)
    # a ceiling cell is horizontal: most of its high points sit within 10 cm of the cell top (a wall cell spreads over its height);
    # cells under a wall / barrier footprint are not ceiling evidence
    bad = (cnt < 0.5 * np.maximum(tot, 1)) | (ctx.B > 0)
    cnt[bad] = 0
    return mx, cnt


def det_w201(ctx, obs=None):
    G = ctx.G
    mx, cnt = obs if obs is not None else ceil_obs(ctx)
    O = (cnt >= 3)
    nO = int(O.sum()); cov = int((O & (ctx.C > 0)).sum())
    U = O & ~(ctx.C > 0)
    lab, nl = ndimage.label(ndimage.binary_closing(U, iterations=3) & O | U)
    comps = []
    for k in range(1, nl + 1):
        m = lab == k; a = m.sum() * G.res ** 2
        if a < 0.25:
            continue
        jj, ii = np.nonzero(m); xy = G.xy(np.c_[ii, jj])
        comps.append(dict(area_m2=round(float(a), 2), z=round(float(np.median(mx[m][np.isfinite(mx[m])])), 3), centre=xy.mean(0).round(2).tolist(), label=k))
    return dict(obs_m2=round(nO * G.res ** 2, 2), uncovered_m2=round((nO - cov) * G.res ** 2, 2), uncov_ratio=round((nO - cov) / max(nO, 1), 4),
                floor_cov=round(float((ctx.F & ctx.C).sum() / max(ctx.F.sum(), 1)), 4), n_holes=len(comps), holes=comps), lab


def fix_w201(sc, ctx, det, lab, obs, min_new=1.0):
    G = ctx.G; objs = sc["objects"]; applied, fb = [], []; mx = obs[0]; nid = 0
    for hcomp in det["holes"]:
        m = (lab == hcomp["label"]).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) & ctx.F
        z = hcomp["z"]; area = hcomp["area_m2"]
        # neighbouring ceiling at the same height -> merge (extend) instead of a new piece
        tgt = None
        for o in ctx.ceils:
            if "poly" not in o:
                continue
            q = np.asarray(o["poly"], float)
            if abs(float(q[:, 2].mean()) - z) > 0.15:
                continue
            mo = np.zeros_like(m); G.fill(mo, q[:, :2])
            if (cv2.dilate(mo, np.ones((9, 9), np.uint8)) & m).any():
                tgt = (o, mo); break
        if area < min_new and tgt is None:
            fb.append(dict(det="W201", centre=hcomp["centre"], z=z, area=area, text=f"CEILING (W201): GT depth sees ceiling at ({hcomp['centre'][0]:.2f}, {hcomp['centre'][1]:.2f}) z={z:.2f} ({area:.1f} m2) with no ceiling entity above it: extend the ceiling there."))
            continue
        if tgt is not None and area < 4 * min_new:
            o, mo = tgt; u = (mo | m).astype(np.uint8)
            cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(cs) == 1:
                c = cv2.approxPolyDP(cs[0], 1.5, True).reshape(-1, 2); xy = G.xy(c)
                zq = float(np.mean(np.asarray(o["poly"])[:, 2]))
                o["poly"] = [[round(float(x), 4), round(float(y), 4), zq] for x, y in xy]
                o.setdefault("extended_by", []).append(dict(det="W201", added_m2=area, evidence=dict(rule="GT depth ceiling points", z_gt=z)))
                applied.append(dict(kind="extend", id=o["id"], area=area)); continue
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            a = cv2.contourArea(c) * G.res ** 2
            if a < min_new:
                continue
            c = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
            if len(c) < 3:
                continue
            xy = G.xy(c); nid += 1; oid = f"w201_ceiling_{nid}"
            while any(o["id"] == oid for o in objs):
                nid += 1; oid = f"w201_ceiling_{nid}"
            objs.append(dict(id=oid, category="ceiling", kind="stuff", poly=[[round(float(x), 4), round(float(y), 4), z] for x, y in xy], thickness=0.12,
                             inferred=True, evidence=dict(rule="W201 GT depth sees ceiling >= 2 m above the floor, no ceiling entity", area_m2=round(a, 2), z_gt=z),
                             src="chk_in W201 (inferred from GT depth)"))
            applied.append(dict(kind="new", id=oid, area=round(a, 2)))
    return applied, fb


# ================================================================ W202 person continuity
def tracks(o):
    return {int(b["frame"]): b for b in o.get("boxes", []) if int(b.get("frame", -1)) >= 0}


def det_w202(sc, vmax=2.5):
    ft = {int(f["frame"]): float(f.get("t", f["frame"] / 5.0)) for f in sc["frames"]}
    ppl = [o for o in sc["objects"] if is_person(o)]
    out = []
    for o in ppl:
        tr = tracks(o); fs = sorted(tr)
        if len(fs) < 2:
            continue
        gaps = [(a, b) for a, b in zip(fs, fs[1:]) if b - a > 1]
        jumps = []
        for a, b in zip(fs, fs[1:]):
            d = float(np.linalg.norm(np.subtract(tr[b]["center"][:2], tr[a]["center"][:2])))
            dt = max(ft.get(b, b / 5) - ft.get(a, a / 5), 1e-3)
            if d > vmax * dt and d > 0.5:
                jumps.append(dict(f0=a, f1=b, d=round(d, 2)))
        out.append(dict(id=o["id"], gt=is_gt_person(o), n=len(fs), gaps=[[a, b] for a, b in gaps], n_gap_frames=sum(b - a - 1 for a, b in gaps), jumps=jumps))
    # identity swaps: two people whose jump frames coincide and whose crossed assignment is much closer
    swaps = []
    byid = {o["id"]: tracks(o) for o in ppl}
    J = [(r["id"], j["f0"], j["f1"]) for r in out for j in r["jumps"]]
    for i in range(len(J)):
        for k in range(i + 1, len(J)):
            a, f0, f1 = J[i]; b, g0, g1 = J[k]
            if a == b or (f0, f1) != (g0, g1):
                continue
            A, B = byid[a], byid[b]
            dd = np.linalg.norm(np.subtract(A[f1]["center"], A[f0]["center"])) + np.linalg.norm(np.subtract(B[f1]["center"], B[f0]["center"]))
            dx = np.linalg.norm(np.subtract(B[f1]["center"], A[f0]["center"])) + np.linalg.norm(np.subtract(A[f1]["center"], B[f0]["center"]))
            if dx < 0.5 * dd:
                swaps.append(dict(a=a, b=b, f=f1))
    n_gap = sum(r["n_gap_frames"] for r in out); n_jump = sum(len(r["jumps"]) for r in out)
    return dict(n_people=len(ppl), n_gap_frames=n_gap, n_jumps=n_jump, n_swaps=len(swaps), count=n_gap + n_jump + len(swaps), people=out, swaps=swaps)


def _yaw(R):
    R = np.asarray(R, float); return math.atan2(R[1][0], R[0][0])


def _Rz(y):
    c, s = math.cos(y), math.sin(y); return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def _interp(o, f0, f1, frames):
    tr = tracks(o); A, B = tr[f0], tr[f1]; ya, yb = _yaw(A.get("R", np.eye(3))), _yaw(B.get("R", np.eye(3)))
    dy = (yb - ya + math.pi) % (2 * math.pi) - math.pi
    P = o.get("poses") or {}
    new = []
    for f in frames:
        w = (f - f0) / (f1 - f0)
        b = dict(frame=f, center=(np.asarray(A["center"]) * (1 - w) + np.asarray(B["center"]) * w).round(5).tolist(),
                 size=(np.asarray(A["size"]) * (1 - w) + np.asarray(B["size"]) * w).round(5).tolist(), R=_Rz(ya + w * dy), interp="W202")
        new.append(b)
        if str(f0) in P and str(f1) in P and np.shape(P[str(f0)]) == np.shape(P[str(f1)]):
            P[str(f)] = (np.asarray(P[str(f0)]) * (1 - w) + np.asarray(P[str(f1)]) * w).round(5).tolist()
    o["boxes"] = sorted([b for b in o["boxes"] if int(b.get("frame", -1)) not in set(frames)] + new, key=lambda b: int(b.get("frame", -1)))


def fix_w202(sc, det, max_gap=10):
    objs = {o["id"]: o for o in sc["objects"]}; applied, fb = [], []
    for s in det["swaps"]:
        a, b = objs[s["a"]], objs[s["b"]]
        if is_gt_person(a) or is_gt_person(b):
            fb.append(dict(det="W202", text=f"PEOPLE (W202): GT people {a['id']} / {b['id']} look swapped at f{s['f']} (report only).")); continue
        ta = [x for x in a["boxes"] if int(x["frame"]) >= s["f"]]; tb = [x for x in b["boxes"] if int(x["frame"]) >= s["f"]]
        a["boxes"] = [x for x in a["boxes"] if int(x["frame"]) < s["f"]] + tb; b["boxes"] = [x for x in b["boxes"] if int(x["frame"]) < s["f"]] + ta
        pa, pb = a.get("poses") or {}, b.get("poses") or {}
        for k in [k for k in list(pa) + list(pb) if int(k) >= s["f"]]:
            va, vb = pa.pop(k, None), pb.pop(k, None)
            if vb is not None: pa[k] = vb
            if va is not None: pb[k] = va
        applied.append(dict(kind="swap", a=a["id"], b=b["id"], f=s["f"]))
    for r in det["people"]:
        o = objs[r["id"]]
        if r["gt"]:
            if r["gaps"] or r["jumps"]:
                fb.append(dict(det="W202", id=o["id"], text=f"PEOPLE (W202): GT person {o['id']} has {r['n_gap_frames']} missing frames / {len(r['jumps'])} jumps (GT layer, report only)."))
            continue
        for f0, f1 in r["gaps"]:
            if f1 - f0 - 1 <= max_gap:
                _interp(o, f0, f1, list(range(f0 + 1, f1))); applied.append(dict(kind="gap", id=o["id"], f0=f0, f1=f1))
            else:
                fb.append(dict(det="W202", id=o["id"], frames=[f0, f1], text=f"PEOPLE (W202): person {o['id']} disappears from f{f0} to f{f1} ({f1 - f0 - 1} frames): if the photo shows the person, fill the track."))
        tr = tracks(o); fs = sorted(tr)
        for j in r["jumps"]:   # single-frame spike: neighbours agree -> replace by interpolation
            f = j["f1"]; k = fs.index(f) if f in fs else -1
            if 0 < k < len(fs) - 1:
                a, c = fs[k - 1], fs[k + 1]
                if np.linalg.norm(np.subtract(tr[c]["center"][:2], tr[a]["center"][:2])) < 0.5 * j["d"]:
                    _interp(o, a, c, [f]); applied.append(dict(kind="spike", id=o["id"], f=f)); continue
            fb.append(dict(det="W202", id=o["id"], frames=[j["f0"], j["f1"]], text=f"PEOPLE (W202): person {o['id']} jumps {j['d']} m between f{j['f0']} and f{j['f1']}: check identity / position in those frames."))
    return applied, fb


# ================================================================ W203 / W204 deletions
def dec_evidence(decisions):
    """object id -> max number of distinct frame numbers cited in one decision that names it"""
    ev = {}
    for d in decisions:
        txt = json.dumps({k: v for k, v in d.items() if k not in ("objects", "metrics_before", "metrics_after")}, ensure_ascii=False)
        fr = set()
        for m in re.finditer(r"(?:\bf|frame[s]?\s*|帧号?\s*)(\d{1,4})", txt, re.I):
            fr.add(int(m.group(1)))
        for m in re.finditer(r"((?:\d{1,4}\s*[、/,，和与及]\s*)*\d{1,4})\s*帧", txt):
            fr |= {int(x) for x in re.findall(r"\d{1,4}", m.group(1))}
        if isinstance(d.get("frames"), list):
            fr |= {int(x) for x in d["frames"] if str(x).isdigit()}
        kept = d.get("kept", True)
        for oid in d.get("objects", []) or []:
            if kept is not False:
                ev[str(oid)] = max(ev.get(str(oid), 0), len(fr))
    return ev


def ev_of(ev, oid):
    """evidence for an object id; decision object lists may use glob patterns (wall_*, v_*)"""
    best = ev.get(oid, 0)
    for k, v in ev.items():
        if ("*" in k or "?" in k or "[" in k) and fnmatch.fnmatchcase(oid, k):
            best = max(best, v)
    return best


def _overlap3(o1, o2):
    e1, e2 = envelope(o1), envelope(o2)
    if e1 is None or e2 is None:
        return 0.0
    lo = np.maximum(e1[0], e2[0]); hi = np.minimum(e1[1], e2[1]); d = np.clip(hi - lo, 0, None)
    if "poly" in o1 or "poly" in o2:
        inter = d[0] * d[1]; v1 = np.prod((e1[1] - e1[0])[:2]) + 1e-9
    else:
        inter = np.prod(d); v1 = np.prod(np.maximum(e1[1] - e1[0], 0.02)) + 1e-9
    return float(inter / v1)


def _struct_replaced(ctx, o):
    """share of a start wall's centre line covered by result barriers (+-0.30 m), or of a start floor / ceiling area covered by the
    result floor / ceiling; None = not structure"""
    c = cat(o); G = ctx.G
    if not solids(o):
        return None
    if has(c, FLOOR_TOK + CEIL_TOK) and "poly" in o:
        m = np.zeros_like(ctx.F); G.fill(m, np.asarray(o["poly"])[:, :2]); ref = ctx.F if has(c, FLOOR_TOK) else ctx.C
        return float((m & ref).sum() / max(m.sum(), 1))
    if has(c, BARRIER_TOK):
        S = np.vstack(solids(o)); xy = S[:, :2]; cc = xy.mean(0); u, sv, vt = np.linalg.svd(xy - cc, full_matrices=False); ax = vt[0]
        pr = (xy - cc) @ ax; s_ = np.linspace(pr.min(), pr.max(), max(3, int((pr.max() - pr.min()) / 0.1)))
        Bd = cv2.dilate((ctx.B > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        return float((G.at(Bd, cc + s_[:, None] * ax) > 0).mean())
    return None


def det_w203_204(sc, start, decisions, ctx=None):
    rid = {o["id"] for o in sc["objects"]}; ev = dec_evidence(decisions)
    w203, w204 = [], []
    res = sc["objects"]
    for o in start["objects"]:
        if o["id"] in rid:
            continue
        if is_person(o):
            tr = tracks(o)
            repl = None
            for r in res:
                if not is_person(r):
                    continue
                tr2 = tracks(r); sh = set(tr) & set(tr2)
                if len(sh) >= 0.5 * max(len(tr), 1):
                    d = np.median([np.linalg.norm(np.subtract(tr[f]["center"][:2], tr2[f]["center"][:2])) for f in sh])
                    if d < 0.5:
                        repl = r["id"]; break
            w204.append(dict(id=o["id"], replaced_by=repl, n_frames=len(tr)))
            continue
        # structure replaced by re-drawn structure (walls moved / re-split, floor / ceiling re-outlined) -> not a deletion
        st = _struct_replaced(ctx, o) if ctx is not None else None
        if st is not None:
            w203.append(dict(id=o["id"], category=o.get("category"), evidence_frames=ev_of(ev, o["id"]), replaced_by=("structure" if st >= 0.6 else None),
                             overlap=round(st, 2), unjustified=(ev_of(ev, o["id"]) < 2 and st < 0.6)))
            continue
        # replaced by an overlapping result object of the same kind (renamed) -> not a deletion
        repl = None; best = 0
        for r in res:
            if is_person(r) or ("poly" in r) != ("poly" in o):
                continue
            ov = _overlap3(o, r)
            if ov > best:
                best, repl = ov, r["id"]
        same_cat = repl is not None and cat(next(r for r in res if r["id"] == repl)) == cat(o)
        replaced = best >= 0.5 or (same_cat and best >= 0.2)
        e = r03_env(o); frag = e is not None and (e[0] < 0.05 or np.prod(e) < 0.001)   # deleting an R03 fragment is always allowed
        w203.append(dict(id=o["id"], category=o.get("category"), evidence_frames=ev_of(ev, o["id"]), replaced_by=repl if replaced else None,
                         overlap=round(best, 2), fragment=bool(frag), unjustified=(ev_of(ev, o["id"]) < 2 and not replaced and not frag)))
    if ctx is not None:   # a deletion the GT depth confirms (sees through / no surface) is justified even without a logged frame list
        sid = {o["id"]: o for o in start["objects"]}
        for x in w203:
            if not x["unjustified"]:
                continue
            o = sid[x["id"]]; nt, ns, no = gt_presence(ctx, o); x["gt_presence"] = [nt, ns, no]
            ovl = max([_overlap3(o, r) for r in res if not is_person(r) and ("poly" in r) == ("poly" in o)] or [0]); x["overlap_result"] = round(ovl, 2)
            if no >= 3 and (ns > nt or nt < 2):
                x["unjustified"] = False; x["justified_by"] = "GT depth: not there"
            elif ovl >= 0.2:
                x["unjustified"] = False; x["justified_by"] = "re-modelled (overlaps a result object)"
    return dict(count=sum(1 for x in w203 if x["unjustified"]), deleted=len(w203), items=w203), \
        dict(count=sum(1 for x in w204 if not x["replaced_by"]), deleted=len(w204), items=w204)


def gt_presence(ctx, o):
    """GT visible depth at the object's face centres: (n_there, n_seen_through, n_observed)"""
    pts = []
    for S in solids(o):
        c = S.mean(0); ext = S.max(0) - S.min(0)
        for k in range(3):
            for sg in (-1, 1):
                d = np.zeros(3); d[k] = ext[k] / 2 * sg; pts.append(c + d)
    pts = np.asarray(pts[:240])
    pr = ctx.pkg.probe(pts, tol_abs=0.08, tol_rel=0.03)
    there = (pr == 1).any(1); see = (pr == 2).sum(1) > (pr == 1).sum(1); obs = (pr > 0).any(1)
    return int(there.sum()), int((see & obs).sum()), int(obs.sum())


def fix_w203_204(sc, start, d203, d204, ctx=None):
    sid = {o["id"]: o for o in start["objects"]}; applied, fb = [], []
    for x in d203["items"]:
        if x["unjustified"]:
            o = copy.deepcopy(sid[x["id"]])
            if ctx is not None:
                nt, ns, no = gt_presence(ctx, o)
                # GT depth sees through the deleted object -> the deletion was right (just not logged); overlapping a result object -> would duplicate
                ovl = max([_overlap3(o, r) for r in sc["objects"] if not is_person(r) and ("poly" in r) == ("poly" in o)] or [0])
                x["gt_presence"] = [nt, ns, no]; x["overlap_result"] = round(ovl, 2)
                if no >= 3 and ns > nt:
                    x["skip"] = "GT depth sees through it (deletion confirmed by GT)"; continue
                if ovl >= 0.2:
                    x["skip"] = "overlaps a result object (re-modelled)"; continue
                if no >= 3 and nt < 2:
                    x["skip"] = "GT depth does not confirm it"; continue
            o["restored_by"] = "W203 (deleted without >= 2 frame evidence in decisions.jsonl; GT depth confirms or does not see it)"
            sc["objects"].append(o); applied.append(dict(kind="restore", id=x["id"], det="W203", gt=x.get("gt_presence")))
    for x in d204["items"]:
        if not x["replaced_by"]:
            o = copy.deepcopy(sid[x["id"]]); o["restored_by"] = "W204 (people are only rescaled, never deleted)"
            sc["objects"].append(o); applied.append(dict(kind="restore", id=x["id"], det="W204"))
    return applied, fb


# ================================================================ W205 floating
def support_of(ctx, i, o, tol=0.05):
    """(gap, support_desc, parent index or None)"""
    S = np.vstack(solids(o)); bot = float(S[:, 2].min()); top = float(S[:, 2].max()); h = hull2(S)
    if hull_area(h) < 1e-6:
        h = dilate_hull(h, 0.01)
    c = S[:, :2].mean(0); a0 = max(hull_area(h), 1e-6)
    fz = float(ctx.floor_z(c[None])[0]); best = (bot - fz, "floor", None)
    hd = dilate_hull(h, 0.03); hw = dilate_hull(h, 0.10)
    for (j, ph, zlo, zhi) in ctx.parts:
        if j == i:
            continue
        ov = hull_inter(h, ph)
        if ov > 0.05 * a0 or (ov > 0 and hull_area(ph) > 0 and ov > 0.5 * hull_area(ph)):
            if zhi <= bot + tol:
                g = bot - zhi
                if g < best[0]:
                    best = (g, f"top of {ctx.sc['objects'][j]['id']}", j)
            elif zlo < bot + tol:          # o's bottom inside the part's height span: resting in / on it
                return 0.0, f"inside {ctx.sc['objects'][j]['id']}", j
        # side contact: touching (3 cm) a solid that overlaps o's height span; walls / barriers within 10 cm
        zov = min(top, zhi) - max(bot, zlo)
        if zov > 0.02:
            if hull_inter(hd, ph) > 0:
                return 0.0, f"side contact {ctx.sc['objects'][j]['id']}", j
            if j in ctx.Bmask and hull_inter(hw, ph) > 0:
                return 0.0, f"wall {ctx.sc['objects'][j]['id']}", j
    cz = float(ctx.ceil_z(c[None])[0])
    if cz - top <= 0.15 or (has(cat(o), LIGHT_TOK) and cz - top <= 1.5):
        return 0.0, "ceiling", None
    return best


def det_w205(sc, ctx, tol=0.05):
    # (local_p1): gold mounted classes (ceiling / wall lamps, pictures, clocks, hooks, wall cabinets ... learned from the 20
    # dev golds, p1_hang.py -> _goldfp/hang_cal.json) hanging within the gold mount tolerance of a wall / ceiling are not floating (W243 layer rule)
    try:
        import p1_hang as HG; hb = HG._barriers(sc); hc = HG.cal()
    except Exception:
        HG = None
    out = []; ctx.w205_exempt = []; ctx.w247_kept = []
    # W247 (local_p1 j round, visual check of lamar_1501 t~30: "a row of small white boxes on the corridor floor"): W205 had dropped scan-fitted
    # ceiling ducts / hanging lamps / monitors 0.7-2.8 m onto the floor.  Layer rule: (a) structure-group objects (other_structure: ceiling duct,
    # wall cladding, column part) are part of the building, never settled by gravity; (b) on the mesh-route datasets (LaMAR, EgoBody) a P1 object
    # is fitted to the scan where it was scanned: a gap > 0.3 m means hanging or an unscanned support, not a fitting offset -> kept in place
    # (gaps <= 0.3 m still settle).  Nymeria / ADT unchanged.
    try:
        _meshroute = os.path.basename(os.path.normpath(ctx.pkg.dir)).split("_")[0] in ("lamar", "ego")
    except Exception:
        _meshroute = False
    for i, o in enumerate(sc["objects"]):
        if not is_static(o) or has(cat(o), BARRIER_TOK + FLOOR_TOK + CEIL_TOK) or cat(o) in ("stairs", "staircase"):
            continue
        if "structure" in cat(o):
            ctx.w247_kept.append(o["id"]); continue
        if HG is not None and (HG.toks(o) & set(hc["classes"])) and HG.mount_dist(o, *hb) <= hc["tol"]:
            ctx.w205_exempt.append(o["id"]); continue
        g, desc, par = support_of(ctx, i, o, tol)
        if g > 0.3 and _meshroute and str(o["id"]).startswith("p1_"):
            ctx.w247_kept.append(o["id"]); continue
        if g > tol:
            S = np.vstack(solids(o))
            out.append(dict(id=o["id"], category=o.get("category"), gap=round(float(g), 3), support=desc, centre=S.mean(0).round(2).tolist()))
    return dict(count=len(out), items=out)


def shift_obj(o, dz):
    for b in o.get("boxes", []):
        b["center"] = [b["center"][0], b["center"][1], round(b["center"][2] + dz, 5)]
    for p in o.get("parts", []):
        p["center"] = [p["center"][0], p["center"][1], round(p["center"][2] + dz, 5)]


def gt_confirm(ctx, o):
    """share of the object's face centres the GT depth sees at their place (1 = really there)"""
    pts = []
    for p in (o.get("parts") or [o["boxes"][0]]):
        c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); h = np.asarray(p["size"], float) / 2
        for k in range(3):
            for sg in (-1, 1):
                pts.append(c + R[:, k] * h[k] * sg)
    pr = ctx.pkg.probe(np.asarray(pts), tol_abs=0.06, tol_rel=0.03)
    sup = (pr == 1).any(1); obs = (pr > 0).any(1)
    return int(sup.sum()), int(obs.sum())


def fix_w205(sc, ctx, det):
    byid = {o["id"]: o for o in sc["objects"]}; applied, fb = [], []
    for x in det["items"]:
        o = byid[x["id"]]; ns, no = gt_confirm(ctx, o)
        if ns >= 2 and ns >= 0.3 * no:
            # the GT depth sees the object where it is: the missing thing is its support (wall / shelf / bracket), do not drop it
            x["gt_confirmed"] = [ns, no]
            X = np.vstack(solids(o)); f = ctx.best_frame(X); c = X.mean(0)
            fb.append(dict(det="W205", id=o["id"], frame=f, text=f"MISSING SUPPORT (W205): {o['id']} ({o.get('category')}) at ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) is confirmed by the GT depth"
                           f" but hangs {x['gap']*100:.0f} cm above anything{(' (see f%d)' % f) if f is not None else ''}: add the wall / shelf / bracket it is mounted on (keep the object)."))
            continue
        shift_obj(o, -x["gap"]); o.setdefault("fixed_by", []).append(dict(det="W205", dz=-x["gap"], onto=x["support"], gt_confirm=[ns, no]))
        applied.append(dict(kind="drop", id=x["id"], dz=-x["gap"], onto=x["support"]))
    return applied, fb


# ================================================================ W206 fragments (R03)
def det_w206(sc):
    out = []
    for o in sc["objects"]:
        e = r03_env(o)
        if e is None:
            continue
        if e[0] < 0.05 or np.prod(e) < 0.001:
            out.append(dict(id=o["id"], category=o.get("category"), env_m=[round(float(v), 3) for v in e]))
    return dict(count=len(out), items=out)


def _thicken(o, ctx):
    if "poly" in o:
        q = np.asarray(o["poly"], float); xy = q[:, :2]; c = xy.mean(0); u, sv, vt = np.linalg.svd(xy - c); nrm = vt[1]
        w = np.ptp((xy - c) @ nrm)
        if w < 0.05:
            xy = xy + np.sign((xy - c) @ nrm + 1e-9)[:, None] * nrm * (0.05 - w) / 2 + 0 * c
        # axis-aligned ptp must reach 0.05 (R03 uses ptp of x / y)
        for ax in (0, 1):
            if np.ptp(xy[:, ax]) < 0.05:
                m = xy[:, ax].mean(); xy[:, ax] = m + np.sign(xy[:, ax] - m + 1e-9) * 0.026
        o["poly"] = [[round(float(x), 4), round(float(y), 4), float(z)] for (x, y), z in zip(xy, q[:, 2])]
        if float(o.get("height", 0)) < 0.05:
            o["height"] = 0.05
        return
    L = o["parts"] if o.get("parts") else [o["boxes"][0]]
    c0 = np.vstack([corners(p) for p in L]).mean(0)
    for p in L:
        s = np.asarray(p["size"], float); R = np.asarray(p.get("R", np.eye(3)), float)
        for k in range(3):
            if s[k] < 0.05:
                d = 0.05 - s[k]; ax = R[:, k]
                # grow away from a nearby wall / support: shift along the axis toward the object's side away from the nearest barrier
                sgn = 1.0 if ax[2] > 0.7 else (np.sign(float((np.asarray(p["center"]) - c0) @ ax)) or 1.0)
                if abs(ax[2]) < 0.7:
                    sgn = _away_from_wall(ctx, np.asarray(p["center"]), ax)
                p["center"] = (np.asarray(p["center"]) + ax * sgn * d / 2).round(5).tolist(); s[k] = 0.05
        p["size"] = s.round(5).tolist()
    e = np.sort(np.ptp(np.vstack([corners(p) for p in L]), 0))
    if np.prod(e) < 0.001:
        k = (0.00105 / np.prod(e)) ** (1 / 3); cc = np.vstack([corners(p) for p in L]); c = (cc.min(0) + cc.max(0)) / 2
        bot = cc[:, 2].min()
        for p in L:
            p["size"] = (np.asarray(p["size"]) * k).round(5).tolist()
            pc = c + (np.asarray(p["center"]) - c) * k; p["center"] = pc.round(5).tolist()
        cc2 = np.vstack([corners(p) for p in L]); dz = bot - cc2[:, 2].min()   # keep the bottom where it was (still resting)
        for p in L:
            p["center"][2] = round(p["center"][2] + dz, 5)
    if o.get("parts") and o.get("boxes"):
        cc = np.vstack([corners(p) for p in o["parts"]]); b = o["boxes"][0]
        b["center"] = ((cc.min(0) + cc.max(0)) / 2).round(5).tolist(); b["size"] = (cc.max(0) - cc.min(0)).round(5).tolist(); b["R"] = np.eye(3).tolist()


def _away_from_wall(ctx, c, ax):
    best, sgn = 1e9, 1.0
    for i in ctx.bar_ids:
        S = np.vstack(solids(ctx.sc["objects"][i])); d = np.linalg.norm(S[:, :2].mean(0) - c[:2])
        q = S.mean(0)
        if d < best:
            best = d; sgn = -float(np.sign((q - c) @ ax) or 1.0)
    return sgn


def fix_w206(sc, ctx, det):
    byid = {o["id"]: o for o in sc["objects"]}; applied = []; drop = set()
    idx = {o["id"]: i for i, o in enumerate(sc["objects"])}
    for x in det["items"]:
        o = byid[x["id"]]
        par = None
        if has(cat(o), GENERIC_TOK) and "poly" not in o:
            g, desc, j = support_of(ctx, idx[o["id"]], o)
            if j is not None and g < 0.10 and "poly" not in sc["objects"][j] and not is_person(sc["objects"][j]):
                par = sc["objects"][j]
        if par is not None:
            if not par.get("parts"):
                par["parts"] = [dict(shape="box", center=par["boxes"][0]["center"], size=par["boxes"][0]["size"], R=par["boxes"][0].get("R", np.eye(3).tolist()))]
            par["parts"] += copy.deepcopy(o.get("parts") or [dict(shape="box", **{k: o["boxes"][0][k] for k in ("center", "size", "R") if k in o["boxes"][0]})])
            cc = np.vstack([corners(p) for p in par["parts"]]); b = par["boxes"][0]
            b["center"] = ((cc.min(0) + cc.max(0)) / 2).round(5).tolist(); b["size"] = (cc.max(0) - cc.min(0)).round(5).tolist(); b["R"] = np.eye(3).tolist()
            par.setdefault("merged", []).append(dict(det="W206", id=o["id"], category=o.get("category")))
            drop.add(o["id"]); applied.append(dict(kind="merge", id=o["id"], into=par["id"]))
        else:
            _thicken(o, ctx); o.setdefault("fixed_by", []).append(dict(det="W206", rule="thicken to R03 (5 cm / 1 L)", env_before=x["env_m"]))
            applied.append(dict(kind="thicken", id=o["id"], env_before=x["env_m"]))
    sc["objects"] = [o for o in sc["objects"] if o["id"] not in drop]
    return applied, []


# ================================================================ driver
def detect_all(sc, start, decisions, pkg, want, obs_cache):
    ctx = Ctx(sc, pkg); D = {}
    if "W200" in want: D["W200"] = det_w200(ctx)
    if "W201" in want:
        if obs_cache.get("obs") is None:
            obs_cache["obs"] = ceil_obs(ctx); obs_cache["G"] = (ctx.G.x0, ctx.G.y0, ctx.G.W, ctx.G.H)
        if obs_cache["G"] != (ctx.G.x0, ctx.G.y0, ctx.G.W, ctx.G.H):
            obs_cache["obs"] = ceil_obs(ctx); obs_cache["G"] = (ctx.G.x0, ctx.G.y0, ctx.G.W, ctx.G.H)
        D["W201"], ctx.w201_lab = det_w201(ctx, obs_cache["obs"])
    if "W202" in want: D["W202"] = det_w202(sc)
    if "W203" in want or "W204" in want:
        a_, b_ = det_w203_204(sc, start, decisions, ctx)
        if "W203" in want: D["W203"] = a_
        if "W204" in want: D["W204"] = b_
    if "W205" in want: D["W205"] = det_w205(sc, ctx)
    if "W206" in want: D["W206"] = det_w206(sc)
    return ctx, D


COUNT = {"W200": lambda d: d["open_ratio"], "W200iso": lambda d: d["isolated_walls"], "W201": lambda d: d["uncov_ratio"],
         "W202": lambda d: d["count"], "W203": lambda d: d["count"], "W204": lambda d: d["count"], "W205": lambda d: d["count"], "W206": lambda d: d["count"]}


def counts(D):
    out = {}
    for k, d in D.items():
        out[k] = COUNT[k](d)
        if k == "W200":
            out["W200iso"] = COUNT["W200iso"](d); out["W200_open_m"] = d["open_len_m"]
        if k == "W201":
            out["W201_m2"] = d["uncovered_m2"]
    return out


def slim(d):
    """detector output without bulky internals"""
    d = copy.deepcopy(d)
    for k in ("runs",):
        if k in d:
            d[k] = [dict(p0=[round(v, 2) for v in r["p0"]], p1=[round(v, 2) for v in r["p1"]], len=round(r["len"], 2), floor=r["floor"]) for r in d[k]]
    if "holes" in d:
        for h in d["holes"]:
            h.pop("label", None)
    return d


def obj_fb(ctx, det, items, text_fn):
    out = []
    byid = {o["id"]: o for o in ctx.sc["objects"]}
    for x in items:
        o = byid.get(x["id"])
        X = np.vstack(solids(o)) if o is not None and solids(o) else None
        f = ctx.best_frame(X) if X is not None else None
        c = X.mean(0) if X is not None else np.zeros(3)
        out.append(dict(det=det, id=x["id"], frame=f, pos=c.round(2).tolist(), text=text_fn(x, f, c)))
    return out


def run_cov(args, scene_paths, out):
    cov = f"{HERE}/coverage_check_in.py"
    cmd = [PY, cov, "--key", args.key or "seq", "--out", out, "--n", str(args.cov_n)]
    if args.cov_cache: cmd += ["--cache", args.cov_cache]
    for n, p in scene_paths:
        cmd += ["--scene", f"{n}={p}"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        if r.returncode != 0:
            return dict(error=r.stderr[-600:])
        return json.load(open(f"{out}/coverage.json"))["summary"] | {"text": json.load(open(f"{out}/coverage.json"))["text"]}
    except Exception as e:
        return dict(error=str(e)[:300])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True); ap.add_argument("--start", required=True); ap.add_argument("--pkg", required=True)
    ap.add_argument("--decisions", default=None); ap.add_argument("--out", required=True); ap.add_argument("--fix", action="store_true")
    ap.add_argument("--key", default=None); ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--only", default="W203,W204,W206,W205,W200,W201,W202")
    ap.add_argument("--no_cov", action="store_true"); ap.add_argument("--cov_n", type=int, default=24); ap.add_argument("--cov_fb", type=float, default=0.85); ap.add_argument("--cov_cache", default=f"{P}/data/indoor_v30/gold/harness/_cov_cache")
    ap.add_argument("--no_metric", action="store_true"); ap.add_argument("--tol", type=float, default=5e-4)
    ap.add_argument("--w200_unobserved", default="add", choices=["add", "skip"])
    ap.add_argument("--baseline", default=BASELINE)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    sc = json.load(open(a.scene)); start = json.load(open(a.start)); pkg = Pkg(a.pkg)
    decisions = []
    if a.decisions and os.path.exists(a.decisions):
        for l in open(a.decisions):
            l = l.strip()
            if l:
                try: decisions.append(json.loads(l))
                except Exception: pass
    a.key = a.key or sc.get("seq") or os.path.basename(os.path.dirname(a.scene))
    want = a.only.split(","); oc = {}
    ctx0, D0 = detect_all(sc, start, decisions, pkg, want, oc)
    c0 = counts(D0)
    metric = None if a.no_metric else Metric(pkg)
    sdir = os.path.dirname(os.path.abspath(a.scene))
    m0 = metric(sc, sdir) if metric else None
    res = dict(key=a.key, scene=a.scene, start=a.start, pkg=a.pkg, decisions=a.decisions, fix=a.fix, time=(time.strftime("%Y-%m-%d %H:%M:%S") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None),
               counts_before=c0, metric_before=m0, detectors_before={k: slim(v) for k, v in D0.items()}, stages=[])
    fb = []
    cur = json.loads(json.dumps(sc))
    if a.fix:
        order = [w for w in ["W204", "W203", "W206", "W205", "W200", "W201", "W202"] if w in want]
        done = set()
        for w in order:
            if w in done:
                continue
            grp = [w]; done |= set(grp)
            base = json.loads(json.dumps(cur)); mb = metric(base, sdir) if metric else None
            trial = json.loads(json.dumps(cur)); log = []; sfb = []
            for it in range(a.iters):
                ctx, D = detect_all(trial, start, decisions, pkg, grp, oc)
                n_before = sum(COUNT[g](D[g]) for g in grp if g in D)
                if w == "W200":
                    n_before = D["W200"]["n_runs_ge0p5"]
                if n_before == 0:
                    break
                if w == "W203": ap_, f_ = fix_w203_204(trial, start, D["W203"], dict(items=[]), ctx)
                elif w == "W204": ap_, f_ = fix_w203_204(trial, start, dict(items=[]), D["W204"])
                elif w == "W206": ap_, f_ = fix_w206(trial, ctx, D["W206"])
                elif w == "W205": ap_, f_ = fix_w205(trial, ctx, D["W205"])
                elif w == "W200": ap_, f_ = fix_w200(trial, ctx, D["W200"], add_unobs=a.w200_unobserved == "add")
                elif w == "W201": ap_, f_ = fix_w201(trial, ctx, D["W201"], ctx.w201_lab, oc["obs"])
                elif w == "W202": ap_, f_ = fix_w202(trial, D["W202"])
                log.append(dict(iter=it, n=n_before, applied=ap_)); sfb = f_
                if not ap_:
                    break
            ctx2, D2 = detect_all(trial, start, decisions, pkg, grp + (["W206"] if w != "W206" else []), oc)
            ma = metric(trial, sdir) if metric else None
            st = dict(det=w, iters=log, metric_before=mb, metric_after=ma, counts_after=counts(D2))
            n_applied = sum(len(l["applied"]) for l in log)
            bad = metric is not None and n_applied and worse(mb, ma, a.tol)
            newfrag = w != "W206" and D2.get("W206", {}).get("count", 0) > 0
            if n_applied and (bad or newfrag) and w not in ("W204", "W206"):
                st["adopted"] = False; st["why"] = ("blk depth metric worse" if bad else "") + (" new fragments" if newfrag else "")
                # per-item retry for additive stages: keep only items that do not worsen the metric
                if w in ("W200", "W201", "W205", "W203"):
                    keep = _per_item(cur, trial, metric, sdir, mb, a.tol, w)
                    if keep is not None:
                        cur = keep[0]; st["adopted"] = "partial"; st["kept_items"] = keep[1]; st["metric_after"] = metric(cur, sdir)
                sfb += [dict(det=w, text=f"{w} automatic fix not adopted ({st['why'].strip()}); see detector items")]
            else:
                st["adopted"] = bool(n_applied); cur = trial if n_applied else cur
                if w == "W206" and bad:
                    st["note"] = "fragments must be 0: adopted although the depth metric moved"
            res["stages"].append(st); fb += sfb
    ctxF, DF = detect_all(cur, start, decisions, pkg, want, oc)
    cF = counts(DF); mF = metric(cur, sdir) if metric else None
    # remaining violations -> feedback items
    if not a.fix and "W200" in DF:
        for r in DF["W200"]["runs"]:
            if r["len"] >= 0.5:
                p0, p1 = r["p0"], r["p1"]; f = ctxF.best_frame(np.array([[*p0, r["z0"] + 1.2], [*p1, r["z0"] + 1.2]]))
                fb.append(dict(det="W200", kind="open", frame=f, text=f"ROOM CLOSURE (W200): floor edge ({p0[0]:.2f}, {p0[1]:.2f})-({p1[0]:.2f}, {p1[1]:.2f}) ({r['len']:.1f} m) has no wall / door / window"
                               + (f" (see f{f})" if f is not None else "") + ": close it with the wall or opening the photo shows."))
    if not a.fix and "W201" in DF:
        for h in DF["W201"]["holes"]:
            fb.append(dict(det="W201", text=f"CEILING (W201): GT depth sees ceiling at ({h['centre'][0]:.2f}, {h['centre'][1]:.2f}) z={h['z']:.2f} ({h['area_m2']:.1f} m2) with no ceiling entity: extend the ceiling there."))
    seen = {(x["det"], x.get("id")) for x in fb if x.get("id")}
    if "W205" in DF:
        DF["W205"]["items_fb"] = [x for x in DF["W205"]["items"] if ("W205", x["id"]) not in seen]
        fb += obj_fb(ctxF, "W205", DF["W205"]["items_fb"], lambda x, f, c: f"FLOATING (W205): {x['id']} ({x['category']}) at ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) hangs {x['gap']*100:.0f} cm above its support ({x['support']})"
                     + (f", see f{f}" if f is not None else "") + ": put it on the floor / the surface under it, or attach it to the wall if the photo shows it mounted.")
    if "W206" in DF:
        fb += obj_fb(ctxF, "W206", DF["W206"]["items"], lambda x, f, c: f"FRAGMENT (W206): {x['id']} ({x['category']}) envelope {x['env_m']} m is under 5 cm / 1 L: merge it into the object it belongs to or model it at a real size.")
    if "W203" in DF:
        sid = {o["id"]: o for o in start["objects"]}
        for x in DF["W203"]["items"]:
            if x["unjustified"]:
                X = np.vstack(solids(sid[x["id"]])) if solids(sid[x["id"]]) else None; f = ctxF.best_frame(X) if X is not None else None
                fb.append(dict(det="W203", id=x["id"], frame=f, text=f"DELETED WITHOUT EVIDENCE (W203): start object {x['id']} ({x['category']}) is gone and decisions.jsonl gives < 2 frame numbers for it"
                               + (f" (visible in f{f})" if f is not None else "") + ": keep it, or delete it with >= 2 frame numbers showing it is not there."))
    if "W204" in DF:
        for x in DF["W204"]["items"]:
            if not x["replaced_by"]:
                fb.append(dict(det="W204", id=x["id"], text=f"PERSON DELETED (W204): person {x['id']} from the start is missing: people are never deleted, only rescaled; restore it."))
    if "W200" in DF:
        for r in DF["W200"]["isolated"]:
            e = np.asarray(r["ends"]); f = ctxF.best_frame(np.c_[e, np.full(len(e), ctxF.fz_med + 1.2)])
            fb.append(dict(det="W200", id=r["id"], frame=f, text=f"ISOLATED WALL (W200): wall {r['id']} ({r['len']:.1f} m, ends ({e[0][0]:.2f}, {e[0][1]:.2f}) / ({e[1][0]:.2f}, {e[1][1]:.2f})) touches no other wall, door or window at either end"
                           + (f" (see f{f})" if f is not None else "") + ": connect it to the neighbouring walls / openings so the room closes."))
    # gates
    gates = {}
    try:
        BL = json.load(open(a.baseline))["gates"]
    except Exception:
        BL = {}
    for k, v in cF.items():
        g = 0 if k == "W206" else BL.get(k)
        gates[k] = dict(value=v, gate=g, pass_=(None if g is None else bool(v <= g + 1e-9)))
    res.update(counts_after=cF, metric_after=mF, detectors_after={k: slim(v) for k, v in DF.items()}, gates=gates,
               fb_items=[x["text"] for x in fb], fb_detail=fb)
    if a.fix:
        json.dump(cur, open(f"{a.out}/scene_fix.json", "w"), ensure_ascii=False)
    if not a.no_cov:
        sp = [("blk", a.scene)] + ([("fix", f"{a.out}/scene_fix.json")] if a.fix else [])
        res["coverage"] = run_cov(a, sp, f"{a.out}/cov")
        # W207: coverage is report-only, but low same-class coverage becomes a feedback item (frames to look at)
        try:
            nm = "fix" if a.fix else "blk"; e = res["coverage"]["scenes"][nm]["classes"]
            EN = {"wall": "wall", "ceiling": "ceiling", "ground": "floor", "building": "building", "tree": "plant"}
            for gname, v in e.items():
                if v["photo_share"] >= 0.02 and v["cov_same"] < a.cov_fb:
                    fr = [w["frame"] for w in v["worst"]][:3]
                    t = (f"COVERAGE (W207): only {v['cov_same']*100:.0f}% of the photo {EN.get(gname, gname)} pixels are covered by a {EN.get(gname, gname)} entity"
                         + (f"; worst frames {', '.join('f%d' % f for f in fr)}" if fr else "") + f": add or extend the missing {EN.get(gname, gname)} there (never delete visible structure).")
                    fb.append(dict(det="W207", cls=gname, frames=fr, text=t))
            res["fb_items"] = [x["text"] for x in fb]; res["fb_detail"] = fb
        except Exception as ex:
            res.setdefault("coverage", {})["fb_error"] = str(ex)[:200]
    res["sec"] = round(time.time() - t0, 1)
    json.dump(res, open(f"{a.out}/chk_in.json", "w"), ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    print(a.key, "before", json.dumps(c0), "\n after", json.dumps(cF), "\n metric", m0, "->", mF, "| fb", len(fb), "| sec", res["sec"])


def _per_item(cur, trial, metric, sdir, mb, tol, w):
    """additive stage rejected as a whole: try its changed / new objects one at a time on top of cur."""
    old = {o["id"]: o for o in cur["objects"]}; new = {o["id"]: o for o in trial["objects"]}
    ch = [i for i in new if i not in old or json.dumps(new[i], sort_keys=True) != json.dumps(old[i], sort_keys=True)]
    if not ch or len(ch) > 120:
        return None
    base = json.loads(json.dumps(cur)); kept = []
    for i in ch:
        t = json.loads(json.dumps(base))
        if i in old:
            t["objects"] = [new[i] if o["id"] == i else o for o in t["objects"]]
        else:
            t["objects"].append(new[i])
        if det_w206(t)["count"] > det_w206(base)["count"]:
            continue
        m = metric(t, sdir)
        if not worse(mb, m, tol):
            base = t; kept.append(i); mb = m
    return (base, kept) if kept else None


if __name__ == "__main__":
    main()
