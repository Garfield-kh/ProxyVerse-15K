                     

import argparse, glob, json, math, os, re, sys, time
from collections import defaultdict
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import cv2

VERSION = "regression_check v1.6.3"
P = (__import__("os").environ['V2B_PROJ'])
HD = f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd"
sys.path.insert(0, HD)
try:
    import tree_check as TC                                                 
except Exception:                                      
    TC = None

GROUND_CATS = ("road", "drivable_area", "lane", "sidewalk", "walkway", "curb", "terrain", "grass", "ground", "parking", "carpark",
               "path", "crosswalk", "ped_crossing", "driveway", "floor", "water", "rail_track", "railway", "sand", "dirt", "gravel",
               "pavement", "plaza", "field", "snow", "soil", "stairs", "stair", "steps", "staircase", "landing")
MARK_CATS = ("marking", "road_marking", "lane_marking", "crosswalk", "ped_crossing", "stop_line")
ROAD_G = ("road", "drivable_area", "lane", "parking", "carpark", "driveway", "floor")
SIDE_G = ("sidewalk", "walkway", "path", "pavement", "plaza")
FLAT_G = ROAD_G + SIDE_G + ("crosswalk",)
TREE_CATS = ("tree", "palm", "palmtree", "palm tree", "shrub", "bush", "hedge", "vegetation", "plant")
SHRUB_WORDS = ("bush", "shrub", "hedge", "plant", "flower", "potted")
FACADE_CATS = ("building", "house", "wall", "facade", "skyscraper")
OVERHEAD_CATS = ("ceiling", "roof", "canopy", "awning", "overhang")
ROUND_CATS = ("pole", "tree", "shrub", "bush", "person", "pedestrian", "lamp", "cone", "plant", "vegetation", "hedge", "palm")
TH = dict(                                   
    person_float=0.15, person_sink=0.10, person_step_up=0.30, person_pen_frac=0.30,
    frag_min_side=0.05, frag_min_vol=0.001,
    far_r=30.0, far_dev_abs=1.0, far_dev_rel=0.03, far_area_m2=100.0,
    elev_step=0.30, elev_area_m2=2.0,
    road_win=5.0, side_win=2.0, bump=0.03, bump_frac=0.05,
    rag_turn_deg=35.0, rag_corner_per10m=1.5, rag_min_run_m=3.0,
    par_deg=15.0, par_frac=0.25, par_r=20.0,
    tree_float=0.5, tree_float_low=1.5, tree_wall_aspect=2.5, tree_wall_area=150.0, tree_touch=0.05,
    mark_margin=0.005, elev_piece_m2=500.0, anon_plate=0.5, rag_zigzag=0.20, tree_shrub_top=3.0, tree_wall_minL=6.0,
    pose_dt=0.3, pose_dr=15.0, pose_k=5.0, pose_win=15, pose_dt_sev=1.0, pose_dr_sev=90.0,
    axis_share=0.5, axis_min_n=5,
    fac_thin=0.35, fac_narrow=3.0, fac_narrow_n=5, fac_narrow_share=0.25, fac_float=1.0, fac_float_n=2, fac_float_share=0.10,
    oh_min_z=2.0, oh_attach=0.5, oh_area=2.0,
    bld_area=100.0, bld_fill=0.6, bld_cell=2.0,
    smpl_layer_share=0.9, smpl_posed_share=0.30,                                                                  
)

                                                                                                                      
def _fix_path(p):
    return p


def jl(p, d=None):
    try:
        return json.load(open(_fix_path(p)))
    except Exception:
        return d

def ds_group(ds):
    ds = (ds or "").lower()
    if ds in ("waymo", "nuscenes", "argoverse", "av2", "kitti", "kitti360"):
        return "ad"
    if ds.startswith("dronescapes"):
        return "aerial"
    return "ground"

def words(c):

    c = str(c).lower().strip(); t = set(w for w in re.split(r"[\s_\-/,]+", c) if w)
    return t | {c, c.replace(" ", "_"), c.replace(" ", "")}

TREE_WORDS = {"tree", "trees", "palm", "palmtree", "palm_tree", "shrub", "shrubs", "bush", "bushes", "hedge", "hedges", "vegetation",
              "plant", "plants", "conifer", "forest", "canopy_tree"}

def is_tree_cat(c):
    return bool(words(c) & TREE_WORDS)

def has_word(c, ws):
    return bool(words(c) & set(ws))

def cat_of(o):
    return str(o.get("category", "")).lower().strip()

def is_ground_cat(c):
    c = c.lower()
    if c in MARK_CATS:
        return False
    return any(c == g or c.startswith(g) for g in GROUND_CATS)

                                                                                                                                    
                                                                                                                                      
                                                                                                                                     
                                                                                                                          
RAISED_CATS = ("stairs", "stair", "steps", "staircase", "platform", "planter", "retaining_wall", "plinth", "podium", "pedestal")

def _og2_raised_solid(o, c):
    return c.lower() in RAISED_CATS and float(o.get("height", 0) or 0) >= 0.05

def _og2b_raised_tops(sc):

    out = []
    for o in sc.objects:
        c = cat_of(o)
        if c.lower() not in RAISED_CATS:
            continue
        if "poly" in o and len(o["poly"]) >= 3:
            P_ = np.asarray(o["poly"], float).copy(); h = float(o.get("height", 0) or 0)
            if h >= 0.05:
                P_[:, 2] += h
            out.append(dict(category="ground", poly=P_.tolist(), src_id=o.get("id")))
        elif o.get("boxes") and len(o["boxes"]) == 1:
            b = o["boxes"][0]; cc = np.asarray(b["center"], float); R = np.asarray(b["R"], float); s = np.asarray(b["size"], float)
            top = float(cc[2] + 0.5 * np.abs(R[2]) @ s)
            V = [cc + R @ np.array([sx * s[0] / 2, sy * s[1] / 2, 0.0]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            out.append(dict(category="ground", poly=[[float(v[0]), float(v[1]), top] for v in V], src_id=o.get("id")))
    return out

def earclip(xy):

    n = len(xy)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]
    P_ = np.asarray(xy, float)
    area = 0.5 * np.sum(P_[:, 0] * np.roll(P_[:, 1], -1) - np.roll(P_[:, 0], -1) * P_[:, 1])
    idx = list(range(n)) if area >= 0 else list(range(n))[::-1]
    out = []; guard = 0
    while len(idx) > 3 and guard < 5 * n:
        guard += 1; found = False
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            A, B, C = P_[a], P_[b], P_[c]
            if (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0]) <= 1e-12:
                continue
            ok = True
            for m in idx:
                if m in (a, b, c):
                    continue
                Q = P_[m]
                d1 = (B[0] - A[0]) * (Q[1] - A[1]) - (B[1] - A[1]) * (Q[0] - A[0])
                d2 = (C[0] - B[0]) * (Q[1] - B[1]) - (C[1] - B[1]) * (Q[0] - B[0])
                d3 = (A[0] - C[0]) * (Q[1] - C[1]) - (A[1] - C[1]) * (Q[0] - C[0])
                if d1 >= 0 and d2 >= 0 and d3 >= 0:
                    ok = False; break
            if ok:
                out.append((a, b, c)); idx.pop(k); found = True; break
        if not found:
            break
    if len(idx) == 3:
        out.append(tuple(idx))
    elif len(idx) > 3:                                                 
        out += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]
    return out

BARY_TOL = 1e-6                                                                             
                                                                                                                                 
                                                                                                                    
                                                                                                                                
                                                                                                                          
DEGEN_REL = math.sqrt(np.finfo(float).eps / BARY_TOL)

def tri_rel_height(T):

    T = np.asarray(T, float)
    if not len(T):
        return np.zeros(0)
    e1 = T[:, 1, :2] - T[:, 0, :2]; e2 = T[:, 2, :2] - T[:, 0, :2]; e3 = T[:, 2, :2] - T[:, 1, :2]
    cr = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    L2 = np.maximum.reduce([(e1 * e1).sum(1), (e2 * e2).sum(1), (e3 * e3).sum(1)])
    return np.where(L2 > 0, cr / np.where(L2 > 0, L2, 1.0), 0.0)

class Scene:

    def __init__(self, path, dataset=None):
        self.path = path; d = jl(path)
        if d is None:
            raise SystemExit(f"cannot read {path}")
        self.raw = d
        sr = d.get("scale_ref") or {}
        self.mpu = float(sr.get("metres_per_unit") or 1.0) if isinstance(sr, dict) else 1.0
        m = self.mpu
        self.dataset = (dataset or d.get("dataset") or os.path.basename(os.path.dirname(os.path.dirname(path))).split("_")[0]).lower()
        self.group = ds_group(self.dataset)
        self.outdoor = bool(d.get("outdoor", True)) if not isinstance(d.get("outdoor"), str) else d.get("outdoor") == "True"
        self.objects = []
        for o in d.get("objects", []):
            q = dict(o)
            if "poly" in o:
                q["poly"] = (np.asarray(o["poly"], float) * m)
                if "height" in o:
                    q["height"] = float(o.get("height") or 0) * m
            if "boxes" in o:
                q["boxes"] = [dict(b, center=np.asarray(b["center"], float) * m, size=np.abs(np.asarray(b["size"], float)) * m,
                                   R=np.asarray(b.get("R", np.eye(3)), float)) for b in o["boxes"]]
            if o.get("parts"):
                q["parts"] = [dict(p, center=(np.asarray(p["center"], float) * m).tolist(), size=(np.abs(np.asarray(p["size"], float)) * m).tolist())
                              for p in o["parts"]]
            if o.get("poses"):
                q["poses"] = {int(k): np.asarray(v, float) * m for k, v in o["poses"].items()}
            self.objects.append(q)
        self.frames = []
        for i, f in enumerate(d.get("frames", [])):
            T = np.asarray(f["c2w"], float).copy(); T[:3, 3] *= m
            self.frames.append(dict(f, c2w=T, _i=i))
        self.cam = np.array([f["c2w"][:3, 3] for f in self.frames]) if self.frames else np.zeros((0, 3))
                          
        T, C, I = [], [], []
        self.mark_tris = []
        for k, o in enumerate(self.objects):
            if "poly" not in o or len(o["poly"]) < 3:
                continue
            c = cat_of(o)
            if float(o.get("height", 0) or 0) >= 0.05 and (not is_ground_cat(c) or _og2_raised_solid(o, c)):
                continue
            Pp = o["poly"]
            tri = [Pp[list(t)] for t in earclip(Pp[:, :2])]
            if c in MARK_CATS:
                self.mark_tris.append((k, tri)); continue
            if is_ground_cat(c):
                for t in tri:
                    T.append(t); C.append(c); I.append(k)
        self.gT = np.array(T) if T else np.zeros((0, 3, 3)); self.gC = np.array(C); self.gI = np.array(I, int)
                                                                                                                                     
                                                                                                                           
        keep = tri_rel_height(self.gT) >= DEGEN_REL if len(self.gT) else np.zeros(0, bool)
        self.gT_deg = self.gT[~keep]; self.n_deg_tris = int((~keep).sum())
        self.gT = self.gT[keep]; self.gC = self.gC[keep] if len(self.gC) else self.gC; self.gI = self.gI[keep] if len(self.gI) else self.gI
        self.gidx = TriIndex(self.gT)

    def static_solids(self):

        out = []
        for k, o in enumerate(self.objects):
            c = cat_of(o)
            if has_word(c, ("tree", "trees", "vegetation", "palm", "palmtree", "palm_tree", "shrub", "shrubs", "bush", "bushes", "conifer")):
                continue                                                                                                   
            if "poly" in o and float(o.get("height", 0) or 0) >= 0.05 and (not is_ground_cat(c) or _og2_raised_solid(o, c)):
                out.append((k, "poly", o["poly"], float(o["height"])))
            elif o.get("kind") == "static" and o.get("boxes") and len(o["boxes"]) == 1:
                b = o["boxes"][0]; out.append((k, "box", (b["center"], b["R"], b["size"]), None))
        return out

class TriIndex:

    def __init__(self, T, cell=None):
        self.T = T
        if not len(T):
            self.cell = 1.0; self.b = {}; return
        lo = T[:, :, :2].min(1); hi = T[:, :, :2].max(1)
        ext = np.median(np.max(hi - lo, 1)) if len(T) else 1.0
        self.cell = cell or max(1.0, float(ext) * 2)
        self.b = defaultdict(list)
        i0 = np.floor(lo / self.cell).astype(int); i1 = np.floor(hi / self.cell).astype(int)
        for t in range(len(T)):
            for a in range(i0[t, 0], i1[t, 0] + 1):
                for c in range(i0[t, 1], i1[t, 1] + 1):
                    self.b[(a, c)].append(t)
                                
        A = T[:, 0, :2]; B = T[:, 1, :2]; C = T[:, 2, :2]
        self.A = A; self.v0 = C - A; self.v1 = B - A
        self.d00 = (self.v0 * self.v0).sum(1); self.d01 = (self.v0 * self.v1).sum(1); self.d11 = (self.v1 * self.v1).sum(1)
        self.den = self.d00 * self.d11 - self.d01 ** 2
        self.good = tri_rel_height(T) >= DEGEN_REL                                                                                 

    def zs(self, x, y):

        if not len(self.T):
            return np.zeros(0), np.zeros(0, int)
        cand = self.b.get((int(math.floor(x / self.cell)), int(math.floor(y / self.cell))))
        if not cand:
            return np.zeros(0), np.zeros(0, int)
        c = np.asarray(cand); c = c[self.good[c]]
        if not len(c):
            return np.zeros(0), np.zeros(0, int)
        v2 = np.array([x, y]) - self.A[c]
        d02 = (self.v0[c] * v2).sum(1); d12 = (self.v1[c] * v2).sum(1); den = self.den[c]
        u = (self.d11[c] * d02 - self.d01[c] * d12) / den; v = (self.d00[c] * d12 - self.d01[c] * d02) / den
        ok = (u >= -BARY_TOL) & (v >= -BARY_TOL) & (u + v <= 1 + BARY_TOL)
        if not ok.any():
            return np.zeros(0), np.zeros(0, int)
        c = c[ok]; u = u[ok]; v = v[ok]; T = self.T[c]
        z = T[:, 0, 2] + u * (T[:, 2, 2] - T[:, 0, 2]) + v * (T[:, 1, 2] - T[:, 0, 2])
        return z, c

    def top(self, x, y):
        z, _ = self.zs(x, y)
        return float(z.max()) if len(z) else None

def raster_tris(T, x0, y0, nx, ny, res):

    Zx = np.full((ny, nx), -np.inf); Zn = np.full((ny, nx), np.inf); Ix = np.full((ny, nx), -1, int); In = np.full((ny, nx), -1, int)
    good = tri_rel_height(T) >= DEGEN_REL                                                                                      
    for t in range(len(T)):
        if not good[t]:
            continue
        tr = T[t]; lo = tr[:, :2].min(0); hi = tr[:, :2].max(0)
        i0 = max(int(math.floor((lo[0] - x0) / res - 0.5)), 0); i1 = min(int(math.ceil((hi[0] - x0) / res - 0.5)), nx - 1)
        j0 = max(int(math.floor((lo[1] - y0) / res - 0.5)), 0); j1 = min(int(math.ceil((hi[1] - y0) / res - 0.5)), ny - 1)
        if i1 < i0 or j1 < j0:
            continue
        xs = x0 + (np.arange(i0, i1 + 1) + 0.5) * res; ys = y0 + (np.arange(j0, j1 + 1) + 0.5) * res
        X, Y = np.meshgrid(xs, ys)
        a, b, c = tr[0], tr[1], tr[2]
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if den == 0:
            continue
        l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / den
        l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / den
        l3 = 1 - l1 - l2
        m = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        if not m.any():
            continue
        z = l1 * a[2] + l2 * b[2] + l3 * c[2]
        sl = (slice(j0, j1 + 1), slice(i0, i1 + 1))
        zx = Zx[sl]; zn = Zn[sl]; ix = Ix[sl]
        up = m & (z > zx); zx[up] = z[up]; ix[up] = t
        dn = m & (z < zn); zn[dn] = z[dn]; In[sl][dn] = t
    Zx[np.isinf(Zx)] = np.nan; Zn[np.isinf(Zn)] = np.nan
    raster_tris.last_bottom = In
    return Zx, Zn, Ix

class Grid:
    def __init__(self, sc, res=None, max_n=2500):
        T = sc.gT
        if len(T):
            lo = T[:, :, :2].reshape(-1, 2).min(0); hi = T[:, :, :2].reshape(-1, 2).max(0)
        else:
            lo = hi = np.zeros(2)
        ext = float(max(hi - lo)) if len(T) else 1.0
        self.res = res or max(0.25, ext / max_n)
        self.x0, self.y0 = lo - self.res; self.nx = int((hi[0] - lo[0]) / self.res) + 3; self.ny = int((hi[1] - lo[1]) / self.res) + 3
        self.Zt, self.Zb, self.It = raster_tris(T, self.x0, self.y0, self.nx, self.ny, self.res) if len(T) else (np.full((self.ny, self.nx), np.nan),) * 2 + (np.full((self.ny, self.nx), -1),)
        self.Ib = raster_tris.last_bottom if len(T) else self.It.copy()
        self.sc = sc

    def z_near(self, x, y, maxd=3.0):

        if not hasattr(self, "_nn"):
            M = np.isfinite(self.Zt)
            self._nn = ndimage.distance_transform_edt(~M, return_indices=True) if M.any() else None
        i = int((x - self.x0) / self.res); j = int((y - self.y0) / self.res)
        if self._nn is None or not (0 <= i < self.nx and 0 <= j < self.ny):
            return None
        d, (jj, ii) = self._nn
        if d[j, i] * self.res > maxd:
            return None
        return float(self.Zt[jj[j, i], ii[j, i]])

    def sub(self, cats):
        m = np.isin(self.sc.gC, cats) if len(self.sc.gC) else np.zeros(0, bool)
        if not m.any():
            return None
        Z, _, _ = raster_tris(self.sc.gT[m], self.x0, self.y0, self.nx, self.ny, self.res)
        return Z

    def xy(self, j, i):
        return self.x0 + (i + 0.5) * self.res, self.y0 + (j + 0.5) * self.res

                                                                                                                           
def R_(status, value=None, thr=None, viol=None, n_viol=None, note=None, **kw):
    viol = viol or []
    d = dict(status=status, value=value, threshold=thr, n_viol=(len(viol) if n_viol is None else n_viol), violators=viol[:30])
    if note:
        d["note"] = note
    d.update(kw); return d

def box_corners(c, R, s):
    sg = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    return c + (sg * s) @ R.T

def box_ring_xy(c, R, s):

    sg = np.array([[-.5, -.5, 0], [.5, -.5, 0], [.5, .5, 0], [-.5, .5, 0]])
    return (c + (sg * s) @ R.T)[:, :2]

def part_inside(Q, p):

    c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); h = 0.5 * np.maximum(np.abs(np.asarray(p["size"], float)), 1e-9)
    L = (Q - c) @ R; sh = p.get("shape", "box")
    if sh == "ell":
        return ((L / h) ** 2).sum(1) <= 1.0
    if sh == "cyl":
        ax = p.get("axis"); ax = 2 if ax is None else int(ax); o2 = [i for i in range(3) if i != ax]
        return (np.abs(L[:, ax]) <= h[ax]) & (((L[:, o2] / h[o2]) ** 2).sum(1) <= 1.0)
    return np.all(np.abs(L) <= h, 1)

def box_bottom(b):
    return float(b["center"][2] - 0.5 * np.abs(b["R"][2]) @ b["size"])

def box_top(b):
    return float(b["center"][2] + 0.5 * np.abs(b["R"][2]) @ b["size"])

def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])

def plane_resid(Z, win_cells, nmin=6):

    M = np.isfinite(Z); z = np.where(M, Z, 0.0); ny, nx = Z.shape
    Y, X = np.mgrid[0:ny, 0:nx].astype(float)
    f = lambda a: ndimage.uniform_filter(a, size=win_cells, mode="constant") * win_cells ** 2
    w = M.astype(float)
                                                                                
    S1 = f(w); Sx = f(w * X); Sy = f(w * Y); Sz = f(w * z)
    Sxx = f(w * X * X); Syy = f(w * Y * Y); Sxy = f(w * X * Y); Sxz = f(w * X * z); Syz = f(w * Y * z)
                                     
    xc, yc = X, Y
    a11 = Sxx - 2 * xc * Sx + xc * xc * S1; a22 = Syy - 2 * yc * Sy + yc * yc * S1
    a12 = Sxy - xc * Sy - yc * Sx + xc * yc * S1; a13 = Sx - xc * S1; a23 = Sy - yc * S1; a33 = S1
    b1 = Sxz - xc * Sz; b2 = Syz - yc * Sz; b3 = Sz
    A = np.stack([np.stack([a11, a12, a13], -1), np.stack([a12, a22, a23], -1), np.stack([a13, a23, a33], -1)], -2)
    B = np.stack([b1, b2, b3], -1)
    ok = M & (S1 >= nmin)
    out = np.full(Z.shape, np.nan)
    if not ok.any():
        return out
    Ao = A[ok] + np.eye(3) * 1e-9; Bo = B[ok]
    try:
        sol = np.linalg.solve(Ao, Bo[..., None])[..., 0]
    except np.linalg.LinAlgError:
        sol = np.array([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(Ao, Bo)])
    out[ok] = np.abs(z[ok] - sol[:, 2])
    return out

                                                                                                                          
def r01_person_ground(sc, ctx):

    solids = ctx["solids"]; sk = ctx["solid_tree"]
    nf = nfl = nsk = nno = 0; per = {}
    for o in sc.objects:
        c = cat_of(o)
        if not (("person" in c or "pedestrian" in c) and o.get("boxes")):
            continue
        poses = o.get("poses") or {}
        for b in o["boxes"]:
            f = int(b.get("frame", -1))
            if f in poses:
                J = poses[f]; jj = J[np.argmin(J[:, 2])]; zlow = float(J[:, 2].min()) - 0.05; xy = jj[:2]
            else:
                zlow = box_bottom(b); xy = b["center"][:2]
            nf += 1
            zs, _ = sc.gidx.zs(float(xy[0]), float(xy[1]))
            if not len(zs):
                nno += 1; per.setdefault(o["id"], dict(float=[], sink=[], no_ground=[]))["no_ground"].append(f); continue
            lv = [zs.max()]
            for v in np.sort(zs)[::-1]:
                if lv[-1] - v > 0.6:
                    lv.append(v)
            g = float(np.array(lv)[np.argmin(np.abs(np.array(lv) - zlow))])
            st = solid_top(solids, sk, xy, g + 0.05, zlow + TH["person_step_up"])
            sup = st if st is not None else g
            gap = zlow - sup
            if gap > TH["person_float"]:
                nfl += 1; per.setdefault(o["id"], dict(float=[], sink=[], no_ground=[]))["float"].append((f, round(gap, 2)))
            elif gap < -TH["person_sink"]:
                nsk += 1; per.setdefault(o["id"], dict(float=[], sink=[], no_ground=[]))["sink"].append((f, round(gap, 2)))
    if nf == 0:
        return R_("na", note="场景里没有 person")
    viol = [dict(id=k, n_float=len(v["float"]), n_sink=len(v["sink"]), n_no_ground=len(v["no_ground"]),
                 worst=(sorted(v["float"] + v["sink"], key=lambda t: -abs(t[1]))[:3])) for k, v in per.items() if v["float"] or v["sink"]]
    viol.sort(key=lambda d: -(d["n_float"] + d["n_sink"]))
    return R_("fail" if (nfl + nsk) else "pass", value=dict(person_frames=nf, float_frames=nfl, sink_frames=nsk, no_ground_frames=nno),
              thr=f"float > {TH['person_float']} m / sink > {TH['person_sink']} m 的人-帧数 = 0", viol=viol, n_viol=nfl + nsk,
              no_ground_ids=[k for k, v in per.items() if v["no_ground"]][:30])

def solid_top(solids, sk, xy, lo, hi):
    if sk is None:
        return None
    best = None
    bb = sk[2]
    cand = np.nonzero((bb[:, 0] <= xy[0]) & (bb[:, 3] >= xy[0]) & (bb[:, 1] <= xy[1]) & (bb[:, 4] >= xy[1]) & (bb[:, 5] > lo) & (bb[:, 5] - 1e-6 <= hi + 1e3))[0]
    for n in cand:
        k, kind, g, h = solids[n]
        if kind == "box":
            c, R, s = g; top = c[2] + 0.5 * np.abs(R[2]) @ s
            if not (lo < top <= hi):
                continue
            l = R.T @ (np.array([xy[0], xy[1], c[2]]) - c)
            if abs(l[0]) <= s[0] / 2 and abs(l[1]) <= s[1] / 2:
                best = top if best is None else max(best, top)
        else:
            top = float(g[:, 2].max() + h)
            if lo < top <= hi and pip(xy[0], xy[1], g[:, :2]):
                best = top if best is None else max(best, top)
    return best

def pip_many(Q, V):
    x = Q[:, 0][:, None]; y = Q[:, 1][:, None]
    xi, yi = V[:, 0][None], V[:, 1][None]; xj, yj = np.roll(V[:, 0], 1)[None], np.roll(V[:, 1], 1)[None]
    c = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / np.where(yj - yi == 0, 1e-12, yj - yi) + xi)
    return (c.sum(1) % 2).astype(bool)

def pip(x, y, V):
    xi, yi = V[:, 0], V[:, 1]; xj, yj = np.roll(xi, 1), np.roll(yi, 1)
    c = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / np.where(yj - yi == 0, 1e-12, yj - yi) + xi)
    return bool(c.sum() % 2)

def r02_person_penetration(sc, ctx):

    solids = ctx["solids"]; sk = ctx["solid_tree"]
    if sk is None:
        return R_("na", note="没有静态实体")
    g = np.array([[x, y, z] for x in (-.35, 0, .35) for y in (-.35, 0, .35) for z in (-.4, -.2, 0, .2, .4)])
                                                                      
    solids = list(solids); bb_all = np.array(sk[2], float)
    pbb = []
    for n, (k, kind, gg, h) in enumerate(solids):
        o_ = sc.objects[k]
        if kind == "box" and o_.get("parts"):
            for p in o_["parts"]:
                cn = box_corners(np.asarray(p["center"], float), np.asarray(p.get("R", np.eye(3)), float), np.asarray(p["size"], float))
                solids.append((k, "part", p, None)); pbb.append([*cn.min(0), *cn.max(0)])
            bb_all[n] = np.inf                                            
    if pbb:
        bb_all = np.concatenate([bb_all, np.array(pbb)])
    nf = nv = 0; per = defaultdict(list)
    for o in sc.objects:
        c = cat_of(o)
        if not (("person" in c or "pedestrian" in c) and o.get("boxes")):
            continue
        for b in o["boxes"]:
            nf += 1; Q = b["center"] + (g * b["size"]) @ b["R"].T
            inside = np.zeros(len(Q), bool); hit = set()
            lo_ = Q.min(0); hi_ = Q.max(0); bb = bb_all
            cand = np.nonzero((bb[:, 0] <= hi_[0]) & (bb[:, 3] >= lo_[0]) & (bb[:, 1] <= hi_[1]) & (bb[:, 4] >= lo_[1]) & (bb[:, 2] <= hi_[2]) & (bb[:, 5] >= lo_[2]))[0]
            for n in cand:
                k, kind, gg, h = solids[n]
                if kind == "box":
                    cc, R, s = gg; L = (Q - cc) @ R; m = np.all(np.abs(L) <= s / 2, 1)
                elif kind == "part":
                    m = part_inside(Q, gg)
                else:
                    z0 = gg[:, 2].min(); m = (Q[:, 2] >= z0) & (Q[:, 2] <= z0 + h)
                    if m.any():
                        m &= pip_many(Q, gg[:, :2])
                if m.any():
                    hit.add(sc.objects[k].get("id")); inside |= m
            fr = inside.mean()
            if fr > TH["person_pen_frac"]:
                nv += 1; per[o["id"]].append((int(b.get("frame", -1)), round(float(fr), 2), sorted(map(str, hit))[:3]))
    if nf == 0:
        return R_("na", note="场景里没有 person")
    viol = [dict(id=k, n_frames=len(v), examples=v[:3]) for k, v in sorted(per.items(), key=lambda t: -len(t[1]))]
    return R_("fail" if nv else "pass", value=dict(person_frames=nf, pen_frames=nv), thr=f"盒内 > {TH['person_pen_frac']:.0%} 体积在实体里的人-帧 = 0",
              viol=viol, n_viol=nv)

def r03_fragments(sc, ctx):

    viol = []; n = 0
    for o in sc.objects:
        if o.get("kind") in ("dynamic", "human") or "poly" in o and float(o.get("height", 0) or 0) < 0.05:
            continue
        if o.get("parts"):
            pts = np.concatenate([box_corners(np.asarray(p["center"]), np.asarray(p.get("R", np.eye(3)), float), np.asarray(p["size"])) for p in o["parts"]])
            e = np.sort(pts.max(0) - pts.min(0))
        elif o.get("boxes"):
            e = np.sort(o["boxes"][0]["size"])
        elif "poly" in o:
            q = o["poly"]; e = np.sort([np.ptp(q[:, 0]), np.ptp(q[:, 1]), float(o["height"])])
        else:
            continue
        n += 1
        if e[0] < TH["frag_min_side"] or np.prod(e) < TH["frag_min_vol"]:
            viol.append(dict(id=o.get("id"), cat=cat_of(o), env_m=[round(float(x), 3) for x in e]))
                                                                    
    G = ctx["grid"]; M = np.isfinite(G.Zt); lab, nl = ndimage.label(M)
    specks = 0
    if nl:
        area = np.bincount(lab.ravel())[1:] * G.res ** 2; specks = int((area < 0.5).sum())
    return R_("fail" if viol else "pass", value=dict(objects=n, fragments=len(viol), ground_specks_lt_0p5m2=specks),
              thr="外包最短边 < 0.05 m 或体积 < 0.001 m³ 的物体数 = 0（地面散片只报告）", viol=viol)

def r04_far_lift(sc, ctx):

    if sc.group == "aerial":
        return R_("na", note="航拍：相机在几十~几百米高空，'近处平面外推'不成立；真实山坡多（REVIEW：petrova/gradistei/da0d 是真坡）")
    G = ctx["grid"]; Z = ctx["grid"].sub(list(ROAD_G)) if sc.group == "ad" else ctx.get("Zflat")
    if Z is None or not len(sc.cam):
        return R_("na", note="没有平地类地面或没有相机")
    jj, ii = np.nonzero(np.isfinite(Z))
    if not len(jj):
        return R_("na", note="没有平地类地面")
    X = G.x0 + (ii + 0.5) * G.res; Y = G.y0 + (jj + 0.5) * G.res; Zv = Z[jj, ii]
    d = cKDTree(sc.cam[:, :2]).query(np.c_[X, Y])[0]
    near = d <= TH["far_r"]; far = ~near
    if near.sum() < 20 or far.sum() == 0:
        return R_("pass", value=dict(far_cells=int(far.sum()), bad_m2=0.0), thr=f"> {TH['far_area_m2']} m²", note="远处没有平地类地面")
                                          
    st = max(1, int(round(2.0 / G.res)))
    sel = far & (ii % st == 0) & (jj % st == 0)
    Lg = ctx.get("lidar_ground")
    if Lg is not None and len(Lg):                                                                                              
        dl = cKDTree(sc.cam[:, :2]).query(Lg[:, :2])[0]; mm = dl <= TH["far_r"]
        Xn = Lg[mm, :2]; Zn = Lg[mm, 2]; ref = "LiDAR 地面（≤30 m）"
    else:                                                                                                                     
        mm = d <= 0.5 * TH["far_r"]
        Xn = np.c_[X[mm], Y[mm]]; Zn = Zv[mm]; ref = "场景平地类地面（≤15 m）"
    if len(Xn) < 20:
        return R_("na", note="近处参照地面不足")
    if len(Xn) > 60000:
        r = np.random.default_rng(0).choice(len(Xn), 60000, replace=False); Xn = Xn[r]; Zn = Zn[r]
    kt = cKDTree(Xn)
    q = np.c_[X[sel], Y[sel]]; K = min(500, len(Xn))
    _, nb = kt.query(q, k=K)
    A = np.concatenate([Xn[nb] - q[:, None, :], np.ones((len(q), K, 1))], -1); b = Zn[nb]
    w = np.ones(b.shape)
    for _it in range(2):                                                             
        Aw = A * w[..., None]
        AtA = np.einsum("nki,nkj->nij", Aw, A) + np.eye(3) * 1e-6; Atb = np.einsum("nki,nk->ni", Aw, b)
        coef = np.linalg.solve(AtA, Atb[..., None])[..., 0]
        res_ = np.abs(np.einsum("nki,ni->nk", A, coef) - b); w = (res_ < 0.3).astype(float) + 1e-3
    E = coef[:, 2]; dev = Zv[sel] - E; dd = d[sel]
    lim = np.maximum(TH["far_dev_abs"], TH["far_dev_rel"] * dd)
    bad = np.abs(dev) > lim; cell_a = (st * G.res) ** 2
    sup_note = f"参照 = {ref}；无 LiDAR 语义豁免"
    Lg = ctx.get("lidar_ground")
    if Lg is not None and sc.dataset == "waymo":                                                                                    
        lk = cKDTree(Lg[:, :2]); dl, il = lk.query(q, distance_upper_bound=1.5)
        okl = np.isfinite(dl); sup = np.zeros(len(q), bool); sup[okl] = np.abs(Lg[il[okl], 2] - Zv[sel][okl]) < 0.3
        bad &= ~sup; sup_note = f"参照 = {ref}；Waymo LiDAR 语义地面 1.5 m 内且高差 < 0.3 m 的格不计（{int(sup.sum())} 格）"
    elif Lg is not None:
        sup_note = f"参照 = {ref}；nuScenes 几何地面代理可能被天桥 / 车顶污染：不按 LiDAR 豁免（同 ad_ground g1）"
    m2 = float(bad.sum() * cell_a); up = float((bad & (dev > 0)).sum() * cell_a)
    viol = []
    if bad.any():
        ids = sc.gI[G.It[jj[sel][bad], ii[sel][bad]]] if len(sc.gI) else []
        cnt = defaultdict(int)
        for k in ids:
            cnt[sc.objects[k].get("id")] += 1
        viol = [dict(id=k, cells=v) for k, v in sorted(cnt.items(), key=lambda t: -t[1])]
    return R_("fail" if m2 > TH["far_area_m2"] else "pass", note=sup_note, value=dict(bad_m2=round(m2, 1), up_m2=round(up, 1), far_m2=round(float(sel.sum() * cell_a), 1),
              max_dev_m=round(float(np.abs(dev).max()), 2) if len(dev) else 0.0), thr=f"偏离 > max(1 m, 3%·距离) 的面积 ≤ {TH['far_area_m2']} m²", viol=viol)

def r05_elevated_ground(sc, ctx):

    G = ctx["grid"]; Zt, Zb = G.Zt, G.Zb; res = G.res
    step = TH["elev_step"] if sc.group != "aerial" else 1.0
    M = np.isfinite(Zt)
    if M.sum() < 10:
        return R_("na", note="地面太少")
    comp = ground_components(sc)                                                                                          
    It, Ib = G.It, G.Ib
    ct = np.where(It >= 0, comp[np.maximum(It, 0)], -1); cb = np.where(Ib >= 0, comp[np.maximum(Ib, 0)], -1)
                                                                                                                            
    gy, gx = np.gradient(np.where(M, Zt, np.nan)); grad = np.nan_to_num(np.hypot(gx, gy), nan=0.0)                      
    stacked = M & (Zt - Zb >= step + 2 * grad) & (ct != cb)
                                                                                                                                 
                                                                                                                           
                                                                                                  
    lab = ct; ny, nx = lab.shape
    cnt = np.bincount(lab[M], minlength=int(comp.max()) + 1 if len(comp) else 1); tot = cnt.sum(); main = int(np.argmax(cnt))
    dsum = defaultdict(list)
                                                                                                                         
                                                                                                            
    Zp = np.pad(Zt, 2, constant_values=np.nan); Lp = np.pad(lab, 2, constant_values=-2)
    for dj, di in ((0, 1), (1, 0)):
        A0 = (slice(2, 2 + ny), slice(2, 2 + nx))
        sh = lambda k: (slice(2 + k * dj, 2 + ny + k * dj), slice(2 + k * di, 2 + nx + k * di))
        z0, z1, zm1, z2 = Zp[A0], Zp[sh(1)], Zp[sh(-1)], Zp[sh(2)]
        l0, l1_, lm1, l2_ = Lp[A0], Lp[sh(1)], Lp[sh(-1)], Lp[sh(2)]
        m = np.isfinite(z0) & np.isfinite(z1) & (l0 != l1_) & (l0 >= 0) & (l1_ >= 0)
        gA = np.where((lm1 == l0) & np.isfinite(zm1), z0 - zm1, np.nan); gB = np.where((l2_ == l1_) & np.isfinite(z2), z2 - z1, np.nan)
        with np.errstate(all="ignore"):
            pred = np.nanmean(np.stack([gA, gB]), 0)
        pred = np.where(np.isfinite(pred), pred, 0.0)
        jump = (z0 - z1) + pred                                                                                    
        for x1, x2, d in zip(l0[m], l1_[m], jump[m]):
            dsum[x1].append(d); dsum[x2].append(-d)
    raised = set(); seams = []
    piece_max = TH["elev_piece_m2"] / (res * res)            
    for k, v in dsum.items():
        if k == main or cnt[k] > 0.5 * tot:
            continue
        v = np.asarray(v)
        if float(np.median(v)) < step:
            continue
        terrace = float((v <= -step).mean()) >= 0.2                                                                                     
        if cnt[k] <= piece_max and not terrace:
            raised.add(k)
        else:                                                                                                                          
            seams.append(dict(component=int(k), area_m2=round(float(cnt[k] * res * res), 0), median_jump_m=round(float(np.median(v)), 2), terrace=terrace))
    iso = [k for k in np.nonzero(cnt)[0] if k not in dsum and k != main]
    if iso:
        mm = lab == main
        dist, (ji, ii_) = ndimage.distance_transform_edt(~mm, return_indices=True)
        for k in iso:
            cells = lab == k; zk = float(np.median(Zt[cells])); zm = float(np.median(Zt[ji[cells], ii_[cells]])); dd = float(np.median(dist[cells])) * res
            if zk - zm >= step + 0.1 * dd and dd <= 50 and cnt[k] <= piece_max:
                raised.add(k)
                                                                                                                                 
    small = np.zeros(len(cnt) + 1, bool); small[:len(cnt)] = cnt <= piece_max
    stacked &= small[np.where(ct >= 0, ct, len(cnt))]
    rm = (np.isin(lab, list(raised)) & M) | stacked
    area = float(rm.sum() * res * res)
    viol = []
    if rm.any():
        jj, ii = np.nonzero(rm); ids = sc.gI[It[jj, ii]]; cc = defaultdict(int)
        for k in ids:
            cc[(sc.objects[k].get("id"), sc.objects[k].get("src", ""))] += 1
        viol = [dict(id=k[0], src=k[1], cells=v) for k, v in sorted(cc.items(), key=lambda t: -t[1])]
    thr = max(TH["elev_area_m2"], 0.005 * float(M.sum() * res * res))
    return R_("fail" if area > thr else "pass", value=dict(elevated_m2=round(area, 1), stacked_m2=round(float(stacked.sum() * res * res), 1),
              raised_islands=len(raised), components=int((cnt > 0).sum()), step_seam_regions=len(seams), ground_m2=round(float(M.sum() * res * res), 1)),
              step_seams=sorted(seams, key=lambda d: -d["area_m2"])[:20],
              thr=f"高出周围地面 ≥ {step} m 的分离地面片面积 ≤ max({TH['elev_area_m2']} m², 0.5% 地面)", viol=viol)

def ground_components(sc, tol=0.02):

    T = sc.gT
    if not len(T):
        return np.zeros(0, int)
    n = len(T)
    Dg = getattr(sc, "gT_deg", np.zeros((0, 3, 3)))
    if len(Dg):                                                                                                                 
        T = np.concatenate([T, Dg], 0)
    key = np.round(T.reshape(-1, 3) / tol).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True); vid = vid.ravel()
    tri = np.repeat(np.arange(len(T)), 3)
    N = len(T); g = coo_matrix((np.ones(len(vid)), (tri, N + vid)), shape=(N + vid.max() + 1, N + vid.max() + 1))
    _, lab = connected_components(g, directed=False)
    return lab[:n]

def _flat(sc, ctx, cats, win, name):
    G = ctx["grid"]; Z = G.sub(list(cats))
    if Z is None or np.isfinite(Z).sum() < 20:
        return R_("na", note=f"没有{name}")
    res = G.res; w = max(3, int(round(win / res)) | 1)
    r = plane_resid(Z, w)
    v = r[np.isfinite(r)]
    if not len(v):
        return R_("na", note=f"{name}太碎，窗口内点不足")
    frac = float((v > TH["bump"]).mean()); p95 = float(np.percentile(v, 95)) * 100
    viol = []
    if frac > TH["bump_frac"]:
        jj, ii = np.nonzero(np.nan_to_num(r) > TH["bump"]); cc = defaultdict(int)
        Zi = raster_idx_for(G, sc, cats, jj, ii)
        for k in Zi:
            cc[sc.objects[k].get("id")] += 1
        viol = [dict(id=k, cells=n) for k, n in sorted(cc.items(), key=lambda t: -t[1])]
    return R_("fail" if frac > TH["bump_frac"] else "pass", value=dict(bump_frac=round(frac, 4), bump_p95_cm=round(p95, 2), cells=int(len(v)), res_m=round(res, 3)),
              thr=f"{win:g} m 窗口局部平面残差 > 3 cm 的面积 ≤ 5%", viol=viol)

def raster_idx_for(G, sc, cats, jj, ii):
    out = []
    for j, i in zip(jj[:5000], ii[:5000]):
        k = G.It[j, i]
        if k >= 0 and sc.gC[k] in cats:
            out.append(sc.gI[k])
    return out

def r06_road_flat(sc, ctx):

    return _flat(sc, ctx, ROAD_G, TH["road_win"], "车行道/地板")

def r07_side_flat(sc, ctx):

    return _flat(sc, ctx, SIDE_G, TH["side_win"], "人行道")

def _boundary_runs(sc, ctx):

    if "runs" in ctx:
        return ctx["runs"]
    T = sc.gT; runs = []
    if not len(T):
        ctx["runs"] = runs; return runs
    lo = T[:, :, :2].reshape(-1, 2).min(0); hi = T[:, :, :2].reshape(-1, 2).max(0); ext = float(max(hi - lo))
    res = float(np.clip(ext / 3000, 0.1, 2.0)); x0, y0 = lo - res; nx = int((hi[0] - lo[0]) / res) + 3; ny = int((hi[1] - lo[1]) / res) + 3
    _, _, It = raster_tris(T, x0, y0, nx, ny, res)
    cats = sorted(set(sc.gC.tolist())); cid = {c: n + 1 for n, c in enumerate(cats)}
    L = np.zeros((ny, nx), np.int32); m = It >= 0
    L[m] = np.array([cid[c] for c in sc.gC])[It[m]]
    tol = 1.5 * res
    for c in cats:
        if c not in FLAT_G + ("terrain", "grass", "curb", "water", "ground"):
            continue
        mk = (L == cid[c]).astype(np.uint8)
        if mk.sum() < 20:
            continue
        other = (L != cid[c]) & (L > 0)
        od = ndimage.binary_dilation(other, iterations=2)
        cs, _ = cv2.findContours(mk, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for ct in cs:
            p = ct[:, 0, :]
            if len(p) < 10:
                continue
            on = od[p[:, 1], p[:, 0]]
            if not on.any():
                continue
                                                    
            brk = np.nonzero(np.diff(on.astype(int)))[0] + 1
            for seg in np.split(np.arange(len(p)), brk):
                if not on[seg[0]] or len(seg) * res < TH["rag_min_run_m"]:
                    continue
                q = p[seg].astype(np.float32).reshape(-1, 1, 2)
                s = cv2.approxPolyDP(q, 1.5, False)[:, 0, :].astype(float)
                xy = np.c_[x0 + (s[:, 0] + 0.5) * res, y0 + (s[:, 1] + 0.5) * res]
                                                                                  
                ring = np.zeros_like(mk); ring[p[seg, 1], p[seg, 0]] = 1
                ring = ndimage.binary_dilation(ring, iterations=3) & other
                vals = L[ring]
                nbc = cats[np.bincount(vals).argmax() - 1] if len(vals) else ""
                runs.append((c, xy, len(seg) * res, nbc))
    ctx["runs"] = runs; ctx["rag_res"] = res
    return runs

def r08_ragged(sc, ctx):

    runs = _boundary_runs(sc, ctx)
    if not runs:
        return R_("na", note="没有不同类别地面之间的边界")
    per = defaultdict(lambda: [0, 0.0, 0.0])                                        
    for c, xy, L, _nb in runs:
        if len(xy) < 3:
            per[c][1] += L; continue
        d = np.diff(xy, axis=0); sl = np.hypot(d[:, 0], d[:, 1]); a = np.arctan2(d[:, 1], d[:, 0])
        t = (np.diff(a) + np.pi) % (2 * np.pi) - np.pi; big = np.abs(np.degrees(t)) > TH["rag_turn_deg"]
        per[c][0] += int(big.sum()); per[c][1] += float(sl.sum())
                                                                                                                  
        if len(t) >= 2:
            z = big[:-1] & big[1:] & (np.sign(t[:-1]) != np.sign(t[1:]))
            per[c][2] += float(sl[1:-1][z].sum())
    tot_c = sum(v[0] for v in per.values()); tot_l = sum(v[1] for v in per.values()); tot_z = sum(v[2] for v in per.values())
    dens = tot_c / max(tot_l / 10, 1e-9); zf = tot_z / max(tot_l, 1e-9)
    viol = [dict(category=c, corners=v[0], length_m=round(v[1], 1), per10m=round(v[0] / max(v[1] / 10, 1e-9), 2), zigzag_frac=round(v[2] / max(v[1], 1e-9), 3))
            for c, v in sorted(per.items(), key=lambda t: -t[1][2]) if v[2] / max(v[1], 1e-9) > TH["rag_zigzag"]]
    return R_("fail" if zf > TH["rag_zigzag"] else "pass", value=dict(zigzag_frac=round(zf, 3), corners_per10m=round(dens, 2), boundary_m=round(tot_l, 1),
              raster_res_m=round(ctx.get("rag_res", 0), 3)),
              thr=f"类别边界上'两端都是 > {TH['rag_turn_deg']}° 且方向相反的拐点'的锯齿段长度占比 ≤ {TH['rag_zigzag']:.0%}（拐点密度只报告）", viol=viol)

def r09_side_parallel(sc, ctx):

    lines = []; ref_src = "scene markings"
    ad = ctx.get("adref") or {}
    for L_ in list(ad.get("map_lines") or []) + list(ad.get("curbs") or []):
        pts = np.asarray(L_.get("pts") if isinstance(L_, dict) else L_, float)
        if pts.ndim != 2 or len(pts) < 2:
            continue
        for a, b in zip(pts[:-1, :2], pts[1:, :2]):
            v = b - a; n = float(np.hypot(*v))
            if n > 0.2:
                lines.append(((a + b) / 2, v / n))
    if lines:
        ref_src = "adref map_lines + curbs (official map)"
    else:
        for k, tri in sc.mark_tris:
            o = sc.objects[k]; q = o["poly"][:, :2]
            if len(q) < 3 or cat_of(o) in ("crosswalk", "ped_crossing", "stop_line"):
                continue
            cq = q - q.mean(0); w, V = np.linalg.eigh(cq.T @ cq)
            ln = float(np.ptp(cq @ V[:, 1]))
            if ln >= 0.5 and (w[0] <= 0 or math.sqrt(w[1] / max(w[0], 1e-12)) > 3):
                lines.append((q.mean(0), V[:, 1]))
    runs = [r for r in _boundary_runs(sc, ctx) if r[0] in SIDE_G + ("curb",) and r[3] in ROAD_G + ("curb",) and r[3] != r[0]]
    if not lines or not runs:
        return R_("na", note="没有细长标线或没有人行道边界（无车道线参照）")
    C = np.array([l[0] for l in lines]); D = np.array([l[1] for l in lines]); kt = cKDTree(C)
    bad = tot = 0.0; ex = []
    for c, xy, L, _nb in runs:
        for a, b in zip(xy[:-1], xy[1:]):
            s = b - a; ln = float(np.hypot(*s))
            if ln < 0.5:
                continue
            d, j = kt.query((a + b) / 2, k=min(10, len(C)), distance_upper_bound=TH["par_r"])
            j = np.atleast_1d(j)[np.isfinite(np.atleast_1d(d))]
            if not len(j):
                continue
            ang = float(np.degrees(np.arccos(np.clip(np.abs(D[j] @ s) / ln, 0, 1))).min())                                                                            
            tot += ln
            if ang > TH["par_deg"]:
                bad += ln
                if len(ex) < 20:
                    ex.append(dict(category=c, at=[round(float(v), 1) for v in (a + b) / 2], len_m=round(ln, 1), angle_deg=round(ang, 1)))
    if tot == 0:
        return R_("na", note="人行道边界 20 m 内没有标线")
    fr = bad / tot
    return R_("fail" if fr > TH["par_frac"] else "pass", note=f"参照 = {ref_src}", value=dict(misaligned_frac=round(fr, 3), measured_m=round(tot, 1)),
              thr=f"夹角 > {TH['par_deg']}° 的边界长度占比 ≤ {TH['par_frac']:.0%}", viol=ex if fr > TH["par_frac"] else [], n_viol=len(ex))

def _og_is_elevated_shell(sc, ctx, o, c):

    if "canopy" not in str(c).lower():
        return False
    P_ = np.asarray(o["poly"], float)
    if P_.ndim != 2 or P_.shape[1] < 3 or len(P_) < 3:
        return False
    zb = float(P_[:, 2].min()) - float(o.get("thickness") or 0.0) * float(getattr(sc, "mpu", 1.0) or 1.0)                                                             
    cx, cy = P_[:, :2].mean(0)
    g = sc.gidx.top(float(cx), float(cy))
    if g is None:
        try:
            g = ctx["grid"].z_near(float(cx), float(cy))
        except Exception:
            g = None
    if g is None:
        return False
    if (zb - g) >= 1.0:                                                  
        return True
                                                                                                                                   
                                                                                                                               
                                                                                           
    return float(o.get("thickness") or 0.0) * float(getattr(sc, "mpu", 1.0) or 1.0) >= 2.0 and (zb - g) >= -2.0

def r10_trees(sc, ctx):

    cnt = dict(float=0, wall=0, tile_touch=0, stacked=0, shrub_as_tree=0, canopy_shell_polys=0); ex = defaultdict(list)
    cnt_shell_ok = []
    lab_cls = ctx.get("label_cls") or {}

    def hit(k, i):
        cnt[k] += 1
        if len(ex[k]) < 10:
            ex[k].append(i)
    TB = []
    for o in sc.objects:
        c = cat_of(o)
        if "poly" in o and is_tree_cat(c):
            if _og_is_elevated_shell(sc, ctx, o, c):                                                                                               
                cnt_shell_ok.append(o.get("id")); continue
            hit("canopy_shell_polys", o.get("id")); continue
        if "poly" in o or not o.get("boxes") or not is_tree_cat(c) or o.get("parts"):
            continue
        b = o["boxes"][0]; H = float(np.abs(b["R"][2]) @ b["size"]); s = b["size"]; zb = box_bottom(b)
        g = sc.gidx.top(*b["center"][:2])
        g = g if g is not None else ctx["grid"].z_near(*b["center"][:2])
        if g is not None:
            lim = TH["tree_float"] if (H >= 4 or not o.get("crown_only", True)) else TH["tree_float_low"]
            if zb - g > lim:
                hit("float", o.get("id"))
        L, W = max(s[0], s[1]), min(s[0], s[1])
        if (L / max(W, 1e-6) > TH["tree_wall_aspect"] and L >= TH["tree_wall_minL"]) or L * W > TH["tree_wall_area"]:
            hit("wall", o.get("id"))
        lc = str(lab_cls.get(o.get("label_id"), "")).lower()
        low = g is not None and (zb + H) - g <= TH["tree_shrub_top"]
        if has_word(c, ("tree", "trees", "palm", "palmtree", "palm_tree")) and (low or any(w in lc for w in SHRUB_WORDS) or any(w in str(o.get("src_cls", "")).lower() for w in SHRUB_WORDS)):
            hit("shrub_as_tree", o.get("id"))
        TB.append((o.get("id"), b, zb, zb + H))
                                                                        
    if len(TB) > 1:
        env = []
        for i, b, z0, z1 in TB:
            cn = box_corners(b["center"], b["R"], b["size"]); env.append((cn[:, 0].min(), cn[:, 1].min(), cn[:, 0].max(), cn[:, 1].max()))
        env = np.array(env); C = (env[:, :2] + env[:, 2:]) / 2; r = np.max(env[:, 2:] - env[:, :2], 1)
        kt = cKDTree(C)
        for a, bb in kt.query_pairs(float(r.max()) + 0.1):
            ea, eb = env[a], env[bb]
            ox = min(ea[2], eb[2]) - max(ea[0], eb[0]); oy = min(ea[3], eb[3]) - max(ea[1], eb[1])
            if ox < -TH["tree_touch"] or oy < -TH["tree_touch"]:
                continue
            Ra, Rb = TB[a][1]["R"], TB[bb][1]["R"]
            par = abs(math.cos(yaw_of(Ra) - yaw_of(Rb)) ** 2 - 0.5) > 0.49
            if par and (abs(ox) <= TH["tree_touch"] or abs(oy) <= TH["tree_touch"]) and min(ox, oy) > -TH["tree_touch"]:
                hit("tile_touch", f"{TB[a][0]}|{TB[bb][0]}")
            if ox > 0 and oy > 0:
                ov = ox * oy / max(1e-9, min(np.prod(ea[2:] - ea[:2]), np.prod(eb[2:] - eb[:2])))
                if ov > 0.5 and (TB[a][2] >= TB[bb][3] - 0.3 or TB[bb][2] >= TB[a][3] - 0.3):
                    hit("stacked", f"{TB[a][0]}|{TB[bb][0]}")
    tc = None
    if TC is not None and any(o.get("parts") and is_tree_cat(cat_of(o)) for o in sc.objects):
        objs = [dict(id=o.get("id"), category=o.get("category"), parts=o.get("parts")) for o in sc.objects if o.get("parts")]
        gpolys = [dict(category=o.get("category"), poly=o["poly"].tolist()) for o in sc.objects if "poly" in o and is_ground_cat(cat_of(o)) and not _og2_raised_solid(o, cat_of(o))]
        gpolys += _og2b_raised_tops(sc)                                                                                                             
        tc = TC.check(dict(objects=objs + gpolys))
        for k, v in tc["counts"].items():
            cnt["parts_" + k] = v; ex["parts_" + k] = tc["examples"].get(k, [])
    n_trees = len(TB) + (tc["n_trees"] if tc else 0)
    if n_trees == 0 and cnt["canopy_shell_polys"] == 0 and not cnt_shell_ok:
        return R_("na", note="没有树")
    nv = sum(cnt.values())
    return R_("fail" if nv else "pass", value=dict(n_tree_boxes=len(TB), n_tree_parts=(tc["n_trees"] if tc else 0), canopy_shells_ok=len(cnt_shell_ok), **cnt),
              thr="各项计数全为 0（tree_check 8 项 + 树盒 6 项）", viol=[dict(kind=k, ids=v) for k, v in ex.items() if v], n_viol=nv)

def r11_anon_fill(sc, ctx):

    solid = []; plates = 0; as_polys = 0
    for o in sc.objects:
        src = str(o.get("src", "")); c = cat_of(o)
        anon = bool(o.get("anonymous")) or (("label_id" not in o) and any(src.endswith(s) for s in (":AC", ":AS", ":R")))
        if "poly" in o:
            if anon:
                as_polys += 1
            continue
        if not o.get("boxes") or o.get("kind") != "static":
            continue
        if not (anon or (c == "terrain" and "label_id" not in o)):
            continue
        s = np.sort(o["boxes"][0]["size"])
        if s[0] <= TH["anon_plate"]:
            plates += 1; continue
        if np.prod(s) >= 1.0:
            solid.append(dict(id=o.get("id"), cat=c, src=src, size_m=[round(float(x), 2) for x in s]))
    return R_("fail" if solid else "pass", value=dict(anon_solids=len(solid), anon_plates=plates, anon_polys=as_polys,
              anon_solid_m3=round(sum(float(np.prod(d["size_m"])) for d in solid), 1)), thr="匿名 / 无标签实心盒（≥1 m³）= 0", viol=solid)

def r12_marks(sc, ctx):

    if not sc.mark_tris:
        return R_("na", note="没有标线")
    bad = []; plane = {}
    def pz(k, x, y):                                                                                      
        if k not in plane:
            q = sc.objects[k]["poly"]; plane[k] = np.linalg.lstsq(np.c_[q[:, :2], np.ones(len(q))], q[:, 2], rcond=None)[0]
        return float(plane[k] @ [x, y, 1.0])
    for k, tri in sc.mark_tris:
        o = sc.objects[k]; q = o["poly"]
        bm = np.linalg.lstsq(np.c_[q[:, :2], np.ones(len(q))], q[:, 2], rcond=None)[0]
        cen = q.mean(0); S = [t.mean(0) for t in tri] + [v + (cen - v) * min(1.0, 0.05 / max(float(np.linalg.norm((cen - v)[:2])), 1e-6)) for v in q]
        worst = None
        for s in S:
            zs, ti = sc.gidx.zs(float(s[0]), float(s[1]))
            if not len(zs):
                continue
            m = float(bm @ [s[0], s[1], 1.0] - max(pz(int(sc.gI[t]), s[0], s[1]) for t in ti))
            worst = m if worst is None else min(worst, m)
        if worst is not None and worst < TH["mark_margin"]:
            bad.append(dict(id=o.get("id"), margin_m=round(worst, 3)))
    bad.sort(key=lambda d: d["margin_m"])
    return R_("fail" if bad else "pass", value=dict(n_marks=len(sc.mark_tris), below=len(bad)), thr="标线顶面低于其下地面 + 5 mm 的条数 = 0", viol=bad)

def _rot_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))

def r13_pose(sc, ctx):

    fr = sc.frames
    if len(fr) < 3:
        return R_("na", note="帧太少")
    cams = ctx.get("frame_cam") or [str(f.get("camera_id", f.get("cam", "c"))) for f in fr]
    spikes = []; sev = 0; breaks = []
    for cid in sorted(set(cams)):
        ix = [i for i in range(len(fr)) if cams[i] == cid]
        if len(ix) < 3:
            continue
        Tm = [fr[i]["c2w"] for i in ix]
        dt = np.array([np.linalg.norm(Tm[n + 1][:3, 3] - Tm[n][:3, 3]) for n in range(len(Tm) - 1)])
        dr = np.array([_rot_deg(Tm[n][:3, :3], Tm[n + 1][:3, :3]) for n in range(len(Tm) - 1)])
        tt = np.array([float(fr[i].get("t", np.nan) or np.nan) for i in ix]); dtt = np.diff(tt)
        tbrk = np.isfinite(dtt) & (dtt > 5 * np.nanmedian(dtt)) if np.isfinite(dtt).sum() > 2 else np.zeros(len(dt), bool)
        w = TH["pose_win"]
        for n in range(len(dt)):
            lo, hi = max(0, n - w), min(len(dt), n + w + 1)
            mt = np.median(np.r_[dt[lo:n], dt[n + 1:hi]]) if hi - lo > 1 else 0; mr = np.median(np.r_[dr[lo:n], dr[n + 1:hi]]) if hi - lo > 1 else 0
            if (dt[n] > TH["pose_dt"] and dt[n] > TH["pose_k"] * mt) or (dr[n] > TH["pose_dr"] and dr[n] > TH["pose_k"] * mr):
                if tbrk[n]:                                                                                
                    breaks.append(dict(cam=cid, frame=ix[n + 1], dt_m=round(float(dt[n]), 3), gap_s=round(float(dtt[n]), 2))); continue
                s = dt[n] > TH["pose_dt_sev"] or dr[n] > TH["pose_dr_sev"]; sev += int(s)
                spikes.append(dict(cam=cid, frame=ix[n + 1], dt_m=round(float(dt[n]), 3), dr_deg=round(float(dr[n]), 1), severe=bool(s)))
    flagged = set(ctx.get("pose_bad") or [])
    bad = flagged | {s["frame"] for s in spikes}
    if not bad:
        return R_("pass", value=dict(spikes=0, flagged=0, segment_breaks=len(breaks)), thr="无坏帧", note="没有尖峰、打包里也没有 pose 标记", segment_breaks=breaks[:30])
    keys = ("pose_bad", "pose_flag", "bad_pose", "pose_skip", "skip", "exclude", "pose_tls_mismatch")
    unmarked = [i for i in sorted(bad) if i < len(fr) and not any(fr[i].get(k) for k in keys)]
    dyn = defaultdict(int)
    fset = {int(fr[i].get("frame", i)) for i in bad if i < len(fr)}
    for o in sc.objects:
        if o.get("kind") in ("dynamic", "human") and o.get("boxes"):
            for b in o["boxes"]:
                if int(b.get("frame", -1)) in fset:
                    dyn[o.get("id")] += 1
    bj = jl(os.path.join(os.path.dirname(sc.path), "build.json")) or {}
    ps = None
    for k in ("log", "rep", "report"):
        if isinstance(bj.get(k), dict) and "pose_skip" in bj[k]:
            ps = bj[k]["pose_skip"]
    if ps is None and "pose_skip" in bj:
        ps = bj["pose_skip"]
    build_ok = None
    if flagged:
        build_ok = bool(ps) and int((ps or {}).get("dropped", 0) or 0) >= 1
    viol = []
    if unmarked:
        viol.append(dict(kind="输出 frames 里坏帧没有标记", n=len(unmarked), frames=unmarked[:30]))
    if dyn:
        viol.append(dict(kind="坏帧上仍有动态物体 / 人的框", n=int(sum(dyn.values())), ids=sorted(dyn, key=lambda k: -dyn[k])[:20]))
    if build_ok is False:
        viol.append(dict(kind="build.json 没有 pose_skip（生成器没跳过坏帧）", pose_skip=ps))
    return R_("fail" if viol else "pass", value=dict(spikes=len(spikes), severe=sev, flagged=len(flagged), bad_frames=len(bad), unmarked=len(unmarked),
              dyn_boxes_on_bad=int(sum(dyn.values())), build_pose_skip=ps), thr="坏帧全部标记、不进标注、生成器跳过",
              viol=viol, n_viol=len(viol), spikes_list=spikes[:30], segment_breaks=breaks[:30])

def orient_Rs(o):

    if o.get("parts"):
        out = []
        for p in o["parts"]:
            R = np.asarray(p.get("R", np.eye(3)), float); sz = np.abs(np.asarray(p.get("size", [1, 1, 1]), float)); sh = p.get("shape", "box")
            if sh in ("cyl", "ell", "sph", "cone") and abs(R[2, 2]) > 0.99 and abs(sz[0] - sz[1]) <= 0.02 * max(sz[0], sz[1], 1e-6):
                continue
            out.append(R)
        return out
    return [o["boxes"][0]["R"]] if o.get("boxes") else []

def r14_default_orient(sc, ctx):

    n = ax = 0; ex = []
    for o in sc.objects:
        c = cat_of(o)
        if o.get("kind") != "static" or not o.get("boxes") or o.get("anonymous") or has_word(c, ROUND_CATS) or c in FACADE_CATS:
            continue
        if "label_id" not in o and sc.group != "ad":
            continue
        Rs = orient_Rs(o)
        if not Rs:
            continue                                                                                                                         
        n += 1
        ys = [math.degrees(yaw_of(R)) % 90 for R in Rs]
        if all(min(y, 90 - y) < 0.01 for y in ys):
            ax += 1
            if len(ex) < 30:
                ex.append(dict(id=o.get("id"), cat=c))
    if n < TH["axis_min_n"]:
        return R_("na", value=dict(n=n), note=f"有标签的非圆形静态物体 < {TH['axis_min_n']} 个")
    sh = ax / n
    return R_("fail" if sh >= TH["axis_share"] else "pass", value=dict(n=n, axis_aligned=ax, share=round(sh, 3)),
              thr=f"世界轴朝向占比 < {TH['axis_share']:.0%}", viol=ex if sh >= TH["axis_share"] else [], n_viol=ax if sh >= TH["axis_share"] else 0)

def r15_facade(sc, ctx):

    pl = []; exempt = []
    for o in sc.objects:
        c = cat_of(o)
        if c not in FACADE_CATS or not o.get("boxes") or o.get("kind") != "static":
            continue
        b = o["boxes"][0]; s = b["size"]
        if min(s[0], s[1]) > TH["fac_thin"]:
            continue
        ex = _r15_exempt(sc, ctx, o, b)                                                          
        if ex:
            exempt.append(ex); continue
        pl.append((o.get("id"), b))
    if not pl:
        return R_("na", note="没有立面薄板（立面用挤出多边形或没有立面）" + (f"；放行归属楼的立面件 {len(exempt)} 个" if exempt else ""),
                  value=(dict(exempt_facade_parts=len(exempt)) if exempt else None), exempt_facade_parts=exempt[:30])
    narrow = [i for i, b in pl if max(b["size"][0], b["size"][1]) <= TH["fac_narrow"]]
    tops = [(b["center"], b["R"], b["size"], box_top(b)) for _, b in pl]
    C = np.array([t[0][:2] for t in tops]); kt = cKDTree(C); rr = max(float(np.linalg.norm(t[2][:2])) for t in tops)
    flo = []
    for n, (i, b) in enumerate(pl):
        zb = box_bottom(b); g = sc.gidx.top(*b["center"][:2])
        g = g if g is not None else ctx["grid"].z_near(*b["center"][:2])
        if g is None or zb - g <= TH["fac_float"]:
            continue
        sup = False
        for m in kt.query_ball_point(b["center"][:2], rr):
            if m == n:
                continue
            c2, R2, s2, t2 = tops[m]
            if zb - 0.5 <= t2 <= zb + 0.5:
                l = R2.T @ (np.r_[b["center"][:2], c2[2]] - c2)
                if abs(l[0]) <= s2[0] / 2 + 0.5 and abs(l[1]) <= s2[1] / 2 + 0.5:
                    sup = True; break
        if not sup:
            flo.append(i)
    sn = len(narrow) / len(pl); sf = len(flo) / len(pl)
    f1 = len(narrow) >= TH["fac_narrow_n"] and sn >= TH["fac_narrow_share"]
    f2 = len(flo) >= TH["fac_float_n"] and sf >= TH["fac_float_share"]
    viol = ([dict(kind="窄板", n=len(narrow), ids=narrow[:20])] if f1 else []) + ([dict(kind="悬空板", n=len(flo), ids=flo[:20])] if f2 else [])
    _v = dict(plates=len(pl), narrow=len(narrow), narrow_share=round(sn, 3), floating=len(flo), floating_share=round(sf, 3))
    if exempt:
        _v["exempt_facade_parts"] = len(exempt)
    return R_("fail" if (f1 or f2) else "pass", value=_v, **({"exempt_facade_parts": exempt[:30]} if exempt else {}),
              thr=f"窄板 ≥ {TH['fac_narrow_n']} 且 ≥ {TH['fac_narrow_share']:.0%}，或悬空板 ≥ {TH['fac_float_n']} 且 ≥ {TH['fac_float_share']:.0%} 即 FAIL",
              viol=viol, n_viol=(len(narrow) if f1 else 0) + (len(flo) if f2 else 0))

def _og_is_canopy_shell(o, c):

    return str(c).lower() in ("canopy_shell", "vegetation/canopy_shell") or str(o.get("template", "")).lower() == "vegetation/canopy_shell"

def r16_overhead(sc, ctx):

    pcs = []
    for o in sc.objects:
        c = cat_of(o)
        if "poly" in o and _og_is_canopy_shell(o, c):                                                                                                            
            continue
        if "poly" in o and float(o.get("height", 0) or 0) < 0.05 and has_word(c, OVERHEAD_CATS):
            q = o["poly"]; pcs.append((o.get("id"), q))
        elif o.get("boxes") and o.get("kind") == "static" and has_word(c, OVERHEAD_CATS):
            b = o["boxes"][0]; cn = box_corners(b["center"], b["R"], b["size"]); top = cn[cn[:, 2] >= np.median(cn[:, 2])]
            pcs.append((o.get("id"), top))
    if not pcs:
        return R_("na", note="没有顶面类构件")
                         
    V = []
    for o in sc.objects:
        c = cat_of(o)
        if c in FACADE_CATS or has_word(c, ("pole", "column", "pillar", "post", "fence", "light", "lamp")):
            if o.get("boxes") and o.get("kind") == "static":
                if o.get("parts"):                                           
                    for p in o["parts"]:
                        pb = dict(center=np.asarray(p["center"], float), R=np.asarray(p.get("R", np.eye(3)), float), size=np.asarray(p["size"], float))
                        V.append((box_ring_xy(pb["center"], pb["R"], pb["size"]), box_top(pb)))
                else:
                    b = o["boxes"][0]; V.append((box_ring_xy(b["center"], b["R"], b["size"]), box_top(b)))
            elif "poly" in o and float(o.get("height", 0) or 0) >= 0.05:
                V.append((o["poly"][:, :2], float(o["poly"][:, 2].max() + o["height"])))
    if V:
        VP = np.concatenate([v[0] for v in V]); VT = np.concatenate([[v[1]] * len(v[0]) for v in V])
                           
        dens = []
        for v, t in V:
            for a, b in zip(v, np.roll(v, -1, 0)):
                n = max(2, int(np.hypot(*(b - a)) / 0.25))
                for s in np.linspace(0, 1, n):
                    dens.append((*(a + s * (b - a)), t))
        VD = np.array(dens); vk = cKDTree(VD[:, :2])
                                      
    key = {}; parent = list(range(len(pcs)))

    def fnd(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for n, (_, q) in enumerate(pcs):
        for v in q:
            kk = tuple(np.round(v / 0.01).astype(int))
            if kk in key:
                parent[fnd(n)] = fnd(key[kk])
            else:
                key[kk] = n
    sheets = defaultdict(list)
    for n in range(len(pcs)):
        sheets[fnd(n)].append(n)
    bad = []; bad_a = 0.0
    for s, mem in sheets.items():
        pts = np.concatenate([pcs[n][1] for n in mem]); zc = float(np.median(pts[:, 2]))
        g = sc.gidx.top(*pts[:, :2].mean(0))
        g = g if g is not None else ctx["grid"].z_near(*pts[:, :2].mean(0))
        if g is None or zc - g < TH["oh_min_z"]:
            continue
        att = False
        if V:
            for nb in vk.query_ball_point(pts[:, :2], TH["oh_attach"]):
                if nb and (VD[nb, 2] >= zc - 0.5).any():
                    att = True; break
        if not att:
            a = 0.0
            for n in mem:
                q = pcs[n][1][:, :2]
                if len(q) >= 3:
                    a += 0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
            bad_a += a; bad.append(dict(ids=[pcs[n][0] for n in mem][:5], n_pieces=len(mem), area_m2=round(a, 1), z_above_ground=None if g is None else round(zc - g, 1)))
    bad.sort(key=lambda d: -d["area_m2"])
    return R_("fail" if bad_a > TH["oh_area"] else "pass", value=dict(pieces=len(pcs), sheets=len(sheets), unattached_sheets=len(bad), unattached_m2=round(bad_a, 1)),
              thr=f"不附着顶片面积 ≤ {TH['oh_area']} m²", viol=bad)

def r17_building_fill(sc, ctx):

    Pts = ctx.get("points")
    if Pts is None:
        return R_("na", note="没有打包点云（--pack 下 materials/points*.npz）")
    B = []
    for o in sc.objects:
        c = cat_of(o)
        if c not in ("building", "house", "skyscraper"):
            continue
        if "poly" in o and float(o.get("height", 0) or 0) >= 0.5:
            q = o["poly"]; B.append((o.get("id"), q[:, :2], float(q[:, 2].min()), float(q[:, 2].min() + o["height"])))
        elif o.get("boxes") and o.get("kind") == "static":
            b = o["boxes"][0]; s = b["size"]
            if min(s[0], s[1]) <= TH["fac_thin"]:
                continue
            cn = box_corners(b["center"], b["R"], b["size"]); hull = cn[[0, 2, 6, 4], :2] if True else None
            hull = cv2.convexHull(cn[:, :2].astype(np.float32))[:, 0, :].astype(float)
            B.append((o.get("id"), hull, box_bottom(b), box_top(b)))
    if not B:
        return R_("na", note="没有楼体（占地型）")
    kt = cKDTree(Pts[:, :2]); cell = TH["bld_cell"] * (2 if sc.group == "aerial" else 1); viol = []; n_big = 0; fills = []
    for i, poly, z0, z1 in B:
        a = 0.5 * abs(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))
        if a < TH["bld_area"]:
            continue
        n_big += 1
        lo = poly.min(0); hi = poly.max(0)
        xs = np.arange(lo[0] + cell / 2, hi[0], cell); ys = np.arange(lo[1] + cell / 2, hi[1], cell)
        X, Y = np.meshgrid(xs, ys); Q = np.c_[X.ravel(), Y.ravel()]
        inside = cv2.pointPolygonTest
        pc = poly.astype(np.float32).reshape(-1, 1, 2)
        ins = np.array([inside(pc, (float(x), float(y)), False) >= 0 for x, y in Q])
        Q = Q[ins]
        if not len(Q):
            continue
        idx = kt.query_ball_point(Q, cell * 0.7071)
        occ = np.array([any(z0 + 2.0 <= Pts[j, 2] <= z1 + 1.0 for j in l[:200]) if l else False for l in idx])
        f = float(occ.mean()); fills.append(f)
        if f < TH["bld_fill"]:
            viol.append(dict(id=i, area_m2=round(a, 0), fill=round(f, 2)))
    if n_big == 0:
        return R_("na", note=f"没有占地 > {TH['bld_area']} m² 的楼")
    viol.sort(key=lambda d: d["fill"])
    return R_("warn" if viol else "pass", value=dict(big_buildings=n_big, overfilled=len(viol), fill_median=round(float(np.median(fills)), 2) if fills else None),
              thr=f"占地 > {TH['bld_area']} m² 的楼，2 m 格有点占比 ≥ {TH['bld_fill']}", viol=viol)

                                                                                                                                      
                                                                                                      
                                                                               
                                                                                                                          
FACADE_ROLES8 = ("body", "opening", "pier", "cornice", "arcade", "balcony", "canopy", "roof")                    
FACADE_PART_ROLES = ("opening", "pier", "cornice", "arcade", "balcony", "canopy")                               
FACADE_SUB_OK = ("post", "column", "rail", "railing", "beam", "lintel", "arch", "jamb", "support", "parapet")                           
FACADE_DS = ("spatialvid", "dl3dv", "oxspires")                                                             
BLD_WORDS = ("building", "house", "facade", "skyscraper")
TH.update(fac_sup_ground=0.3, fac_host_gap=0.10,                                             
          fd_min=0.3, fd_rel=0.02, fd_tls=0.15,                                                     
          r19_band=3.0, r19_cell=0.5, r19_cell_pts=3, r19_wall_pts=200, r19_min_cells=3, r19_wall_m2=2.0, r19_cov=0.60,
          r19_flat=0.10, r19_flat_share=0.5, r19_edge_min=2.0, r19_dp=0.75, r19_built=0.5,           
          fac_parts_review=12, fac_wall_inst=40, r19_foot=0.5)                                                                                      

def is_bld_entity(o):

    c = cat_of(o)
    if not o.get("parts"):
        return False
    if c in BLD_WORDS or has_word(c, BLD_WORDS):
        return True
    return c == "wall" and o.get("kind") == "static"

def _role(p):
    r = p.get("role")
    return str(r).lower().strip() if r is not None else None

def _sub(p):
    return str(p.get("sub", "")).lower().strip() in FACADE_SUB_OK

def fac_depth_thr(sc, r=None):
    if sc.dataset.startswith("oxspires"):
        return TH["fd_tls"]
    return TH["fd_min"] if r is None else max(TH["fd_min"], TH["fd_rel"] * float(r))

def _prims_of(o, mpu):

    out = []
    if "poly" in o:
        h = float(o.get("height", 0) or 0)
        if h >= 0.05 and (not is_ground_cat(cat_of(o)) or _og2_raised_solid(o, cat_of(o))):
            P = o["poly"]; th = float(o.get("thickness", 0) or 0) * mpu
            out.append(("poly", (P[:, :2], float(P[:, 2].min()) - th, float(P[:, 2].max()) + h)))
        return out
    if o.get("parts"):
        for p in o["parts"]:
            out.append(("box", (np.asarray(p["center"], float), np.asarray(p.get("R", np.eye(3)), float), 0.5 * np.asarray(p["size"], float))))
    elif o.get("boxes") and len(o["boxes"]) == 1 and o.get("kind") in ("static", "stuff"):
        b = o["boxes"][0]; out.append(("box", (np.asarray(b["center"], float), np.asarray(b["R"], float), 0.5 * np.asarray(b["size"], float))))
    return out

def _d_box(X, c, R, h):
    q = np.abs((X - c) @ R) - h
    out = np.linalg.norm(np.maximum(q, 0), axis=1); ins = q.max(1)
    return np.where(out > 0, out, -ins)

def _d_poly(X, V, z0, z1):
    res = np.empty(len(X)); A = V; B = np.roll(V, -1, 0); AB = B - A; L2 = (AB ** 2).sum(1); L2 = np.where(L2 > 0, L2, 1e-12)
    for s in range(0, len(X), 20000):
        Y = X[s:s + 20000]; xy = Y[:, :2]
        t = np.clip(((xy[:, None, :] - A[None]) * AB[None]).sum(2) / L2[None], 0, 1)
        dxy = np.sqrt(((xy[:, None, :] - (A[None] + t[..., None] * AB[None])) ** 2).sum(2)).min(1)
        ins = pip_many(xy, V); z = Y[:, 2]
        dzo = np.maximum(np.maximum(z0 - z, z - z1), 0)
        din = np.minimum(dxy, np.minimum(z - z0, z1 - z))
        dout = np.sqrt(np.where(ins, 0, dxy) ** 2 + dzo ** 2)
        res[s:s + 20000] = np.where(ins & (dzo == 0), din, dout)
    return res

def _d_prims(X, prims):
    d = np.full(len(X), np.inf)
    for kind, g in prims:
        d = np.minimum(d, _d_box(X, *g) if kind == "box" else _d_poly(X, *g))
    return d

def _prim_bb(kind, g):
    if kind == "box":
        c, R, h = g; cn = box_corners(c, R, 2 * h); return cn.min(0), cn.max(0)
    V, z0, z1 = g; return np.r_[V.min(0), z0], np.r_[V.max(0), z1]

def _has_evidence(x):
    ev = x.get("evidence")
    if isinstance(ev, dict) and ev:
        return True
    return "depth" in json.dumps(x.get("provenance", ""), default=str).lower()

def r03b_facade_parts(sc, ctx):

    dthr = fac_depth_thr(sc); viol = []; n_ent = n_parts = 0
    need = {"opening": (0, 0.8, 1.0), "pier": (dthr, 0.3, 2.0), "cornice": (0, dthr, 3.0), "balcony": (0, 0.6, 1.0), "canopy": (0, 0.5, 1.0)}
    for o in sc.objects:
        if not is_bld_entity(o):
            continue
        n_ent += 1
        for k, p in enumerate(o["parts"]):
            n_parts += 1; e = np.sort(np.abs(np.asarray(p["size"], float))); why = None
            if e[0] < TH["frag_min_side"] or np.prod(e) < TH["frag_min_vol"]:
                why = "碎块（最短边 < 5 cm 或体积 < 1 L）"
            elif _role(p) in need and not _sub(p):
                m = need[_role(p)]
                if e[0] < m[0] - 1e-6 or e[1] < m[1] - 1e-6 or e[2] < m[2] - 1e-6:
                    why = f"{_role(p)} 小于最小尺寸 {m}"
            if why:
                viol.append(dict(id=o.get("id"), part=k, role=_role(p), size_m=[round(float(x), 3) for x in e], why=why))
    if not n_ent:
        return R_("na", note="没有带部件的楼 / 墙实体")
    hard = sc.dataset in FACADE_DS
    st = ("fail" if hard else "warn") if viol else "pass"
    return R_(st, value=dict(entities=n_ent, parts=n_parts, bad_parts=len(viol), depth_thr_m=dthr),
              thr="楼 / 墙实体部件：R03 口径 + 立面部件最小尺寸（草案 3.2），违规数 = 0" + ("" if hard else "（本数据集只报告）"), viol=viol,
              **({} if hard or not viol else dict(would_fail=True, report_only=True)))

def r11b_anon_parts(sc, ctx):

    viol = []; review = []; n_ent = 0; sep = []
    bld_ids = {str(o.get("id")) for o in sc.objects if cat_of(o) in FACADE_CATS or has_word(cat_of(o), BLD_WORDS)}
    for o in sc.objects:
        if (o.get("parent_id") is not None or o.get("mounted_on") is not None) and str(o.get("role", "")).lower() in FACADE_PART_ROLES\
                and str(o.get("parent_id", o.get("mounted_on"))) in bld_ids:
            sep.append(o.get("id"))
        if not is_bld_entity(o):
            continue
        n_ent += 1
        bad = [k for k, p in enumerate(o["parts"]) if _role(p) not in FACADE_ROLES8]
        if bad:
            viol.append(dict(id=o.get("id"), cat=cat_of(o), n_parts=len(o["parts"]), anon_parts=len(bad), part_idx=bad[:20],
                             roles_seen=sorted({str(o["parts"][k].get("role")) for k in bad})[:8]))
        if len(o["parts"]) > TH["fac_parts_review"]:
            review.append(dict(id=o.get("id"), n_parts=len(o["parts"])))
    if not n_ent:
        return R_("na", note="没有带部件的楼 / 墙实体", value=dict(separate_facade_parts=len(sep)))
    hard = sc.dataset in FACADE_DS
    st = ("fail" if hard else "warn") if viol else "pass"
    return R_(st, value=dict(entities=n_ent, entities_with_anon_parts=len(viol), anon_parts=sum(v["anon_parts"] for v in viol),
                             review_gt12=len(review), separate_facade_parts=len(sep)),
              thr="楼 / 墙实体里无角色 / 角色不在 8 种的部件 = 0" + ("" if hard else "（本数据集只报告）"), viol=viol,
              review_gt12=review[:30], separate_facade_part_ids=sep[:30], **({} if hard or not viol else dict(would_fail=True, report_only=True)))

def _r15_exempt(sc, ctx, o, b):

    host = o.get("parent_id", o.get("mounted_on"))
    if host is None or str(o.get("role", "")).lower() not in FACADE_PART_ROLES or not _has_evidence(o):
        return None
    H = ctx.setdefault("_r15_hosts", {str(x.get("id")): x for x in sc.objects if cat_of(x) in FACADE_CATS or has_word(cat_of(x), BLD_WORDS)})
    h = H.get(str(host))
    if h is None or h is o:
        return None
    zb = box_bottom(b); g = sc.gidx.top(*b["center"][:2]); g = g if g is not None else ctx["grid"].z_near(*b["center"][:2])
    if g is not None and zb - g <= TH["fac_sup_ground"]:
        return dict(id=o.get("id"), host=str(host), support="ground")
    sg = np.array([[x, y, z] for x in (-.5, 0, .5) for y in (-.5, 0, .5) for z in (-.5, 0, .5)])
    S = b["center"] + (sg * b["size"]) @ b["R"].T
    d = _d_prims(S, _prims_of(h, sc.mpu))
    if len(d) and float(d.min()) <= TH["fac_host_gap"]:
        return dict(id=o.get("id"), host=str(host), support="host_wall", gap_m=round(float(d.min()), 3))
    return None

def _outline_edges(prims, res=0.25):

    lo = np.min([_prim_bb(k, g)[0][:2] for k, g in prims], 0) - 1.0; hi = np.max([_prim_bb(k, g)[1][:2] for k, g in prims], 0) + 1.0
    nx, ny = (np.ceil((hi - lo) / res).astype(int) + 1)
    if nx * ny > 16_000_000:
        res = float(np.sqrt((hi - lo).prod() / 16_000_000)) + 1e-3; nx, ny = (np.ceil((hi - lo) / res).astype(int) + 1)
    M = np.zeros((ny, nx), np.uint8)
    for k, g in prims:
        if k == "box":
            c, R, h = g; Q = box_corners(c, R, 2 * h)[:, :2]; Q = cv2.convexHull(((Q - lo) / res).astype(np.float32)).reshape(-1, 2)
        else:
            Q = (g[0] - lo) / res
        cv2.fillPoly(M, [np.round(Q).astype(np.int32)], 1)
    cs, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    E = []
    for c in cs:
        if cv2.contourArea(c) * res * res < 4.0:
            continue
        a = cv2.approxPolyDP(c, TH["r19_dp"] / res, True).reshape(-1, 2).astype(float)
        W = lo + (a + 0.5) * res
        if 0.5 * np.sum(W[:, 0] * np.roll(W[:, 1], -1) - np.roll(W[:, 0], -1) * W[:, 1]) < 0:
            W = W[::-1]
        for i in range(len(W)):
            p, q = W[i], W[(i + 1) % len(W)]
            if np.linalg.norm(q - p) >= TH["r19_edge_min"]:
                E.append((p, q))
    return E

def _r19_part_relief(role, u0, u1, z0, z1, pu, pz, pd, ox):

    if role in ("opening", "arcade"):
        su, sz = max(0.08, 0.15 * (u1 - u0)), max(0.08, 0.15 * (z1 - z0))
        m = (pu > u0 + su) & (pu < u1 - su) & (pz > z0 + sz) & (pz < z1 - sz)
        outer = (pu > u0 - 0.45) & (pu < u1 + 0.45) & (pz > z0 - 0.45) & (pz < z1 + 0.45)
        inner_ex = (pu > u0 - 0.1) & (pu < u1 + 0.1) & (pz > z0 - 0.1) & (pz < z1 + 0.1)
        rg = outer & ~inner_ex & (np.abs(pd) < 0.6)
        if m.sum() < 10 or rg.sum() < 10:
            return None
        ref = float(np.median(pd[rg])); q = float(np.quantile(pd[m], 0.10 if ox else 0.3))
        return ("凹进", ref - q, int(m.sum()))
    zr, ub = 0.1, 0.5; zlo, zhi = z0 - 0.1, z1 + 0.1
    m = (pu >= u0) & (pu <= u1) & (pz >= zlo) & (pz <= zhi)
    if m.sum() < 18:
        return None
    nzr = max(1, int(np.ceil((zhi - zlo) / zr))); nub = max(1, int(np.ceil((u1 - u0) / ub)))
    izr = np.clip(((pz[m] - zlo) / zr).astype(int), 0, nzr - 1); iub = np.clip(((pu[m] - u0) / ub).astype(int), 0, nub - 1)
    kk = izr * nub + iub; dd = pd[m]; Q = np.full(nzr * nub, np.nan); o2 = np.argsort(kk, kind="stable"); ks, st_ = np.unique(kk[o2], return_index=True)
    for k2, g in zip(ks, np.split(o2, st_[1:])):
        if len(g) >= 6:
            Q[k2] = np.quantile(dd[g], 0.9 if ox else 0.8)
    Q = Q.reshape(nzr, nub)
    if np.isfinite(Q).sum() < 3:
        return None
    rows = np.where(np.isfinite(Q).any(1))[0]; rm = np.array([np.nanmedian(Q[r_]) for r_ in rows])
    keep = rows[rm >= 0.6 * rm.max()] if rm.max() > 0 else rows
    return ("凸出", float(np.nanmedian(Q[keep])), int(m.sum()))

def r19_facade_relief(sc, ctx):

    if sc.group == "aerial":
        return R_("na", note="航拍不适用（俯视看不到立面）")
    X = ctx.get("points")
    if X is None or not len(X):
        return R_("na", note="没有打包点云")
    if "_ptree" not in ctx:
        ctx["_ptree"] = cKDTree(X[:, :2])
    T = ctx["_ptree"]; cams = sc.cam if len(sc.cam) else None; ckt = cKDTree(cams) if cams is not None else None
    ents = [o for o in sc.objects if (cat_of(o) in BLD_WORDS or has_word(cat_of(o), BLD_WORDS) or (cat_of(o) == "wall" and o.get("kind") == "static"))
            and o.get("kind") not in ("dynamic", "human")]
    ents = [(o, _prims_of(o, sc.mpu)) for o in ents]; ents = [(o, p) for o, p in ents if p]
    if not ents:
        return R_("na", note="没有楼 / 墙实体")
    allp = []                              
    for o in sc.objects:
        if o.get("kind") in ("dynamic", "human"):
            continue
        for kg in _prims_of(o, sc.mpu):
            allp.append(kg)
    abb = np.array([np.r_[_prim_bb(*kg)[0], _prim_bb(*kg)[1]] for kg in allp])
    others = []                                           
    for o in sc.objects:
        c = cat_of(o)
        if o.get("kind") in ("dynamic", "human") or "poly" in o or cat_of(o) in FACADE_CATS or has_word(c, BLD_WORDS) or not o.get("boxes"):
            continue
        b = o["boxes"][0]; others.append((b["center"], b["R"], 0.5 * b["size"] + 0.1))
    obb = np.array([np.r_[box_corners(c, R, 2 * h).min(0), box_corners(c, R, 2 * h).max(0)] for c, R, h in others]) if others else np.zeros((0, 6))
    cell = TH["r19_cell"]; band = TH["r19_band"]; mpu = sc.mpu
    walls = []; tot_rel = tot_built = 0.0; unsup = []; n_seen = 0; n_parts_chk = 0; n_nodata = 0; n_foot = 0
    for o, prims in ents:
        roles = [_role(p) for p in (o.get("parts") or [])]
        body = [kg for kg, r in zip(prims, roles) if r in (None, "body")] if o.get("parts") else prims
        body = body or prims
        try:
            E = _outline_edges(body)
        except Exception:
            continue
        zb = min(_prim_bb(*kg)[0][2] for kg in prims); zt = max(_prim_bb(*kg)[1][2] for kg in prims)
        fparts = [(k, p) for k, p in enumerate(o.get("parts") or []) if _role(p) in FACADE_PART_ROLES and not _sub(p)]                                
        part_best = {}                                               
        for ei, (a, b) in enumerate(E):
            L = float(np.linalg.norm(b - a)); t = (b - a) / L; n = np.array([t[1], -t[0]])                        
            idx = T.query_ball_point((a + b) / 2, L / 2 + band)
            if len(idx) < TH["r19_wall_pts"]:
                continue
            P = X[idx]; u = (P[:, :2] - a) @ t; s = (P[:, :2] - a) @ n
            m = (u >= 0) & (u <= L) & (np.abs(s) <= band) & (P[:, 2] >= zb - 0.2) & (P[:, 2] <= zt + 0.5)
            if m.sum() < TH["r19_wall_pts"]:
                continue
            P, u, s = P[m], u[m], s[m]
                                     
            dmin = np.abs(s)
            for ej, (a2, b2) in enumerate(E):
                if ej == ei:
                    continue
                AB = b2 - a2; tt = np.clip(((P[:, :2] - a2) @ AB) / max(1e-9, AB @ AB), 0, 1)
                d2 = np.linalg.norm(P[:, :2] - (a2 + tt[:, None] * AB), axis=1)
                P, u, s, dmin = P[d2 > dmin], u[d2 > dmin], s[d2 > dmin], dmin[d2 > dmin]
            if len(others) and len(P):
                lo_, hi_ = P.min(0), P.max(0)
                cand = np.where((obb[:, :3] <= hi_).all(1) & (obb[:, 3:] >= lo_).all(1))[0]
                keep = np.ones(len(P), bool)
                for j in cand:
                    c, R, h = others[j]; keep &= ~(np.abs((P - c) @ R) <= h).all(1)
                P, u, s = P[keep], u[keep], s[keep]
            if len(P) < TH["r19_wall_pts"]:
                continue
            n_seen += 1
                                                      
            rng = np.random.default_rng(ei + 17); best = None
            for _ in range(150):
                i, j = rng.choice(len(P), 2, replace=False)
                if abs(u[j] - u[i]) < 0.5:
                    continue
                c1 = (s[j] - s[i]) / (u[j] - u[i]); c0 = s[i] - c1 * u[i]
                if abs(c1) > 0.35:
                    continue
                k_ = (np.abs(s - c0 - c1 * u) < 0.10).sum()
                if best is None or k_ > best[0]:
                    best = (k_, c0, c1)
            if best is None or best[0] < 0.3 * len(P):
                continue
            c0, c1 = best[1], best[2]
            for _ in range(2):
                inl = np.abs(s - c0 - c1 * u) < 0.15
                if inl.sum() < 10:
                    break
                c1, c0 = np.polyfit(u[inl], s[inl], 1)
            d = s - c0 - c1 * u
            iu = np.clip(np.floor(u / cell).astype(int), 0, None); iz = np.clip(np.floor((P[:, 2] - zb) / cell).astype(int), 0, None)
            nu, nz = int(iu.max()) + 1, int(iz.max()) + 1
            key = iz * nu + iu; order = np.argsort(key, kind="stable"); ks, st_ = np.unique(key[order], return_index=True)
            groups = np.split(order, st_[1:])
            Dm = np.full((nz, nu), np.nan); thr = np.full((nz, nu), np.nan); members = {}
            gfoot = {}
            for kk, g in zip(ks, groups):
                if len(g) < TH["r19_cell_pts"]:
                    continue
                zz, uu = divmod(int(kk), nu)
                cc = a + (uu + 0.5) * cell * t + (c0 + c1 * (uu + 0.5) * cell) * n; cz = zb + (zz + 0.5) * cell
                if uu not in gfoot:                                                           
                    gz = ctx["grid"].z_near(float(cc[0]), float(cc[1]), maxd=3.0); gfoot[uu] = gz if gz is not None else zb
                if cz < gfoot[uu] + TH["r19_foot"]:
                    n_foot += 1; continue
                Dm[zz, uu] = float(np.median(d[g])); members[(zz, uu)] = g
                r = float(ckt.query(np.r_[cc, cz])[0]) if ckt is not None else None
                thr[zz, uu] = fac_depth_thr(sc, r)
            rel = np.zeros((nz, nu), bool)
            for sgn in (1, -1):
                Mk = np.nan_to_num(sgn * Dm, nan=-1) >= np.nan_to_num(thr, nan=1e9)
                lab, nl = ndimage.label(Mk)
                if nl:
                    cnt = np.bincount(lab.ravel()); okl = np.where(cnt >= TH["r19_min_cells"])[0]; okl = okl[okl > 0]
                    rel |= np.isin(lab, okl)
            built = np.zeros_like(rel)
            if rel.any():
                cells_ = list(zip(*np.where(rel))); Q = np.concatenate([P[members[c_]] for c_ in cells_]); lens = [len(members[c_]) for c_ in cells_]
                lo_, hi_ = Q.min(0) - 0.5, Q.max(0) + 0.5
                near = [allp[j] for j in np.where((abb[:, :3] <= hi_).all(1) & (abb[:, 3:] >= lo_).all(1))[0]]
                dq = _d_prims(Q, near) if near else np.full(len(Q), np.inf); off = 0
                for c_, ln in zip(cells_, lens):
                    built[c_] = float(np.median(dq[off:off + ln])) <= TH["r19_built"] * abs(Dm[c_]); off += ln
            rm2 = float(rel.sum()) * cell * cell; bm2 = float((rel & built).sum()) * cell * cell
            judged = rm2 >= TH["r19_wall_m2"]
            if judged:
                tot_rel += rm2; tot_built += bm2
            top = []
            if judged and (rel & ~built).any():
                lab, nl = ndimage.label(rel & ~built)
                for li in range(1, nl + 1):
                    zz, uu = np.where(lab == li)
                    ctr_u = (uu.min() + uu.max() + 1) / 2 * cell; ctr_z = zb + (zz.min() + zz.max() + 1) / 2 * cell
                    dmed = float(np.nanmedian(Dm[zz, uu]))
                    w = a + ctr_u * t + (c0 + c1 * ctr_u + dmed / 2) * n
                    top.append(dict(area_m2=round(len(zz) * cell * cell, 2), kind="凸出" if dmed > 0 else "凹进", depth_m=round(dmed, 2),
                                    u_m=[round(uu.min() * cell, 1), round((uu.max() + 1) * cell, 1)], z_m=[round(zb + zz.min() * cell, 1), round(zb + (zz.max() + 1) * cell, 1)],
                                    center_scene=[round(float(w[0]) / mpu, 3), round(float(w[1]) / mpu, 3), round(ctr_z / mpu, 3)]))
                top.sort(key=lambda q: -q["area_m2"])
            walls.append(dict(id=o.get("id"), edge=ei, a_scene=[round(float(a[0]) / mpu, 3), round(float(a[1]) / mpu, 3)], b_scene=[round(float(b[0]) / mpu, 3), round(float(b[1]) / mpu, 3)],
                              length_m=round(L, 1), n_pts=int(len(P)), main_plane_offset_m=round(float(c0), 2), relief_m2=round(rm2, 2), built_m2=round(bm2, 2),
                              coverage=(round(bm2 / rm2, 3) if rm2 > 0 else None), judged=bool(judged), unbuilt=top[:4]))
                                                    
            for k, p in fparts:
                c = np.asarray(p["center"], float); uc = float((c[:2] - a) @ t); sc_ = float((c[:2] - a) @ n)
                if not (0 <= uc <= L and abs(sc_) <= band):
                    continue
                cn = box_corners(c, np.asarray(p.get("R", np.eye(3)), float), np.asarray(p["size"], float))
                uu = (cn[:, :2] - a) @ t; zz = cn[:, 2]
                ms = _r19_part_relief(_role(p), float(uu.min()), float(uu.max()), float(zz.min()), float(zz.max()), u, P[:, 2], d, sc.dataset.startswith("oxspires"))
                if ms is not None and (k not in part_best or ms[1] > part_best[k][1]):
                    part_best[k] = ms
        for k, p in fparts:
            n_parts_chk += 1
            if k not in part_best:
                n_nodata += 1; continue
            kind_, rv, npt = part_best[k]
            if rv < TH["r19_flat"]:
                unsup.append(dict(id=o.get("id"), part=k, role=_role(p), check=kind_, relief_m=round(rv, 3), n_pts=npt))
    jw = [w for w in walls if w["judged"]]
    if not walls:
        return R_("na", note="没有看得到的楼墙（墙面 ±3 m 带内点不足 200）", value=dict(walls_seen=0))
    cov = (tot_built / tot_rel) if tot_rel > 0 else None
    bad = (cov is not None and cov < TH["r19_cov"]) or bool(unsup)
    viol = sorted([w for w in jw if w["coverage"] is not None and w["coverage"] < TH["r19_cov"]], key=lambda w: -(w["relief_m2"] - w["built_m2"]))
    walls.sort(key=lambda w: -(w["relief_m2"] - w["built_m2"]))
    return R_("warn" if bad else "pass", value=dict(walls_seen=n_seen, walls_judged=len(jw), relief_m2=round(tot_rel, 1), built_m2=round(tot_built, 1),
                                                    coverage=(round(cov, 3) if cov is not None else None), facade_parts=n_parts_chk, parts_no_data=n_nodata,
                                                    unsupported_parts=len(unsup), foot_cells_dropped=n_foot, reverse_check="part_region_v1.6.2", depth_thr=("0.15 m (Oxford TLS)" if sc.dataset.startswith("oxspires") else "max(0.3 m, 0.02 x r)")),
              thr=f"覆盖率 >= {TH['r19_cov']:.0%}（起伏 >= {TH['r19_wall_m2']} m² 的墙）且无证据起伏件 = 0（暂定；v0.4 只报告）",
              viol=viol + [dict(kind="无证据起伏", **u) for u in unsup], n_viol=len(viol) + len(unsup), walls=walls[:60], unsupported=unsup[:200],
              **(dict(would_fail=True, report_only=True) if bad else {}))

                                                                                                      
                                                                                                           
                                                                                                  
                                                                                          
REPORT_ONLY = ("R18", "R19", "R20")                                                                              
SMPL_DS = ("spatialvid", "dl3dv", "oxspires", "dronescapes")
SMPL_SRC = ("humans_tc_v17b", "s_smpl")

def r20_raised_thin(sc, ctx):

    rows = []; viol = []
    decl = {}                                                                                                                           
    try:
        nt = open(os.path.join(os.path.dirname(os.path.abspath(sc.path)), "NOTES.md"), encoding="utf-8").read()
        sec = nt.split("RAISED STRUCTURES", 1)[1].split("\n## ", 1)[0] if "RAISED STRUCTURES" in nt else ""
        for ln in sec.splitlines():
            cs = [x.strip().strip("`") for x in ln.strip().strip("|").split("|")]
            if len(cs) >= 4:
                rest = " ".join(cs[3:])
                mm = re.search(r"(?<![\d.])(\d*\.\d+|\d+)\s*m(?![a-z²³2])", rest)                                                 
                mm = mm or re.search(r"-?\d+(?:\.\d+)?", cs[3])
                if mm:
                    decl[cs[0]] = float(mm.group(1) if mm.lastindex else mm.group(0))
    except Exception:
        pass
    for o in sc.objects:
        c = cat_of(o)
        if c.lower() not in RAISED_CATS:
            continue
        if "poly" in o and len(o["poly"]) >= 3:
            P_ = np.asarray(o["poly"], float); h = float(o.get("height", 0) or 0)
            top = float(P_[:, 2].max() + (h if h >= 0.05 else 0.0)); ctr = P_.mean(0); ctr[2] = top
            lo, hi = P_[:, :2].min(0), P_[:, :2].max(0)
        elif o.get("boxes") and len(o["boxes"]) == 1:
            b = o["boxes"][0]; cn = box_corners(np.asarray(b["center"], float), np.asarray(b["R"], float), np.asarray(b["size"], float))
            top = float(cn[:, 2].max()); ctr = np.asarray(b["center"], float).copy(); lo, hi = cn[:, :2].min(0), cn[:, :2].max(0)
        else:
            continue
        m = (lo + hi) / 2; e = (hi - lo) / 2 + 0.3
        pts = [(m[0] + sx * e[0], m[1] + sy * e[1]) for sx in (-1, 0, 1) for sy in (-1, 0, 1) if sx or sy]
        gz = []
        for x, y in pts:
            g = sc.gidx.top(x, y)
            if g is None:
                g = ctx["grid"].z_near(x, y)
            if g is not None and g < top + 0.05:
                gz.append(g)
        if not gz:
            rows.append(dict(id=o.get("id"), cat=c, note="no ground around")); continue
        step = top - float(np.median(gz))
        r = float(np.min(np.linalg.norm(sc.cam - ctr, axis=1))) if len(sc.cam) else 0.0
        thr = max(0.3, 0.02 * r)
        dm = decl.get(str(o.get("id")))
        row = dict(id=o.get("id"), cat=c, step_m=round(step, 3), r_m=round(r, 1), thr_m=round(thr, 3), notes_measured_m=dm)
        why = (["built step < thr"] if step < thr else []) + (["NOTES measured < thr"] if dm is not None and dm < thr else [])
        if dm is not None and abs(step - dm) > max(0.15, 0.5 * dm):
            row["built_vs_measured"] = round(step - dm, 3)
        rows.append(row)
        if why:
            viol.append(dict(row, why=why))
    if not rows:
        return R_("na", note="没有 RAISED 实体")
    return R_("warn" if viol else "pass", value=dict(n_raised=len(rows), n_thin=len(viol), all=rows[:60]),
              thr="高差 >= max(0.3 m, 0.02 x r)（OG2 卡 RAISED STRUCTURES）", viol=viol, n_viol=len(viol), would_fail=bool(viol))

def r18_temporal_smpl(sc, ctx):

    ds = (sc.dataset or "").lower()
    if sc.group == "ad":
        return r18_ad(sc, ctx)
    if not any(ds.startswith(d) for d in SMPL_DS):
        return R_("na", note="只对 SpatialVID / DL3DV / Oxford / 航拍 / 自驾生效")
    nf = nl = npz = 0; per = []
    for o in sc.objects:
        c = cat_of(o)
        if not (("person" in c or "pedestrian" in c) and o.get("boxes")):
            continue
        fr = {int(b.get("frame", -1)) for b in o["boxes"]}
        ps = {int(k) for k in (o.get("poses") or {})}
        lay = any(t in str(o.get("src", "")) for t in SMPL_SRC)
        nf += len(fr); nl += len(fr) if lay else 0; npz += len(fr & ps)
        if not lay:
            per.append(dict(id=o.get("id"), src=str(o.get("src", ""))[:60], n_frames=len(fr), posed=len(fr & ps)))
    if nf == 0:
        return R_("na", note="场景里没有 person")
    ls, pz = nl / nf, npz / nf
    aerial = ds.startswith("dronescapes")
    bad = ls < TH["smpl_layer_share"] or (not aerial and pz < TH["smpl_posed_share"])
    thr = f"时序层人·帧占比 >= {TH['smpl_layer_share']:.0%}" + ("" if aerial else f"，带骨架人·帧占比 >= {TH['smpl_posed_share']:.0%}") + "（只出报告）"
    return R_("warn" if bad else "pass", value=dict(person_frames=nf, layer_share=round(ls, 3), posed_share=round(pz, 3)), thr=thr,
              viol=per, n_viol=len(per), would_fail=bool(bad), report_only=True)

def r18_ad(sc, ctx):

    W = float(sc.raw.get("width") or 0); H = float(sc.raw.get("height") or 0)
    nf = npz = nv = nvp = 0; per = []
    for o in sc.objects:
        c = cat_of(o)
        if not (("person" in c or "pedestrian" in c) and o.get("boxes")):
            continue
        ps = {int(k) for k in (o.get("poses") or {})}
        fr = {int(b.get("frame", -1)): b for b in o["boxes"]}
        nf += len(fr); npz += len(set(fr) & ps)
        for f, b in fr.items():
            if 0 <= f < len(sc.frames) and W > 0 and "K" in sc.frames[f]:
                T = sc.frames[f]["c2w"]; K = np.asarray(sc.frames[f]["K"], float)
                Xc = T[:3, :3].T @ (np.asarray(b["center"], float) - T[:3, 3])
                if Xc[2] > 0.1:
                    u, v = (K @ Xc)[:2] / Xc[2]
                    if 0 <= u < W and 0 <= v < H:
                        nv += 1; nvp += int(f in ps)
        per.append(dict(id=o.get("id"), n_frames=len(fr), posed=len(set(fr) & ps)))
    if nf == 0:
        return R_("na", note="场景里没有 person")
    pz = npz / nf; bad = pz < TH["smpl_posed_share"]
    per.sort(key=lambda d: d["posed"] / max(1, d["n_frames"]))
    return R_("warn" if bad else "pass", value=dict(person_frames=nf, posed_share=round(pz, 3), person_frames_in_view=nv,
              posed_share_in_view=round(nvp / nv, 3) if nv else None),
              thr=f"带骨架人·帧占比 >= {TH['smpl_posed_share']:.0%}（自驾版只判这一项；只出报告）", viol=per[:30] if bad else [],
              n_viol=len(per) if bad else 0, would_fail=bool(bad), report_only=True)

CHECKS = [("R01", "人飘空/陷地（逐帧）", r01_person_ground), ("R02", "人穿进物体", r02_person_penetration), ("R03", "碎块", r03_fragments),
          ("R04", "远处地面上翘", r04_far_lift), ("R05", "地面贴上层结构/高处地面片", r05_elevated_ground), ("R06", "车行道/地板平整", r06_road_flat),
          ("R07", "人行道平整", r07_side_flat), ("R08", "地面网格锯齿", r08_ragged), ("R09", "人行道与车道线平行", r09_side_parallel),
          ("R10", "树形（圆柱/方块/叠放/悬空/灌木当树/冠层壳）", r10_trees), ("R11", "空地被匿名块填实", r11_anon_fill), ("R12", "标线被地面盖住", r12_marks),
          ("R13", "相机跳变帧/pose_skip 覆盖", r13_pose), ("R14", "自创默认朝向（场景侧）", r14_default_orient), ("R15", "立面碎板/悬空板", r15_facade),
          ("R16", "托盘片/不附着顶片", r16_overhead), ("R17", "楼外包填院子", r17_building_fill),
          ("R18", "时序多人 SMPL 层（只报告）", r18_temporal_smpl),
          ("R03b", "楼 / 墙实体部件碎块 + 立面部件最小尺寸（v1.6）", r03b_facade_parts), ("R11b", "楼 / 墙实体匿名部件（v1.6）", r11b_anon_parts),
          ("R19", "立面起伏覆盖（v1.6，只报告）", r19_facade_relief), ("R20", "RAISED 实体高差低于门槛（OG2-B，只报告）", r20_raised_thin)]

                                                                                                                        
def load_pack(pack, sc):
    ctx = {}
    if not pack or pack == "-" or not os.path.isdir(pack):
        return ctx
    F = jl(f"{pack}/referee/frames.json")
    if F:
        fr = F.get("frames", [])
        if len(fr) == len(sc.frames):
            ctx["frame_cam"] = [str(f.get("camera_id", "c")) for f in fr]
        sr = _fix_path(F.get("seqrun", ""))
        pf = jl(f"{sr}/pose_flags_v21.json") if sr else None
        if pf and len(fr):
            m = pf["per_frame"]["pose_tls_mismatch"]
            ctx["pose_bad"] = sorted(i for i, f in enumerate(fr) if "seq_frame" in f and f["seq_frame"] < len(m) and m[f["seq_frame"]] is True)
                   
    cls = {}
    for p in glob.glob(f"{pack}/materials/labels/objects_merged.json") + glob.glob(f"{pack}/materials/labels/*/objects.json"):
        J = jl(p); J = J.get("objects", []) if isinstance(J, dict) else (J or [])
        for o in J:
            try:
                cls.setdefault(int(o["id"]), o.get("cls_v02") or o.get("cls") or "")
            except Exception:
                pass
    ctx["label_cls"] = cls
    key = os.path.basename(os.path.normpath(pack))
    aj = f"{os.path.dirname(os.path.normpath(pack))}/../_adref/{key}/adref.json"
    if os.path.exists(aj):
        ctx["adref"] = jl(aj)
    for ad in (f"{os.path.dirname(os.path.normpath(pack))}/../_adref/{key}/ground.npz", f"{pack}/adref/ground.npz"):
        if os.path.exists(ad):
            try:
                ctx["lidar_ground"] = np.asarray(np.load(ad)["G"], float)[:, :3]
            except Exception:
                pass
            break
    for n in ("points.npz", "points_pseudo.npz", "points_static_sem.npz"):
        p = f"{pack}/materials/{n}"
        if os.path.exists(p):
            try:
                z = np.load(p); k = "P" if "P" in z else ("xyz" if "xyz" in z else list(z.keys())[0])
                X = np.asarray(z[k], float)[:, :3] * sc.mpu
                if len(X) > 2000000:
                    X = X[np.random.default_rng(0).choice(len(X), 2000000, replace=False)]
                ctx["points"] = X; ctx["points_src"] = n
            except Exception:
                pass
            break
    return ctx

def run_one(scene, pack=None, dataset=None, out=None, only=None):
    t0 = time.time()
    sc = Scene(scene, dataset)
    ctx = load_pack(pack, sc)
    ctx["grid"] = Grid(sc)
    Zf = ctx["grid"].sub(list(FLAT_G)); ctx["Zflat"] = Zf
    sol = sc.static_solids(); ctx["solids"] = sol
    if sol:
        C = []; rmax = 0.0
        for k, kind, g, h in sol:
            if kind == "box":
                c, R, s = g; C.append(c[:2]); rmax = max(rmax, float(np.linalg.norm(s[:2])) / 2)
            else:
                C.append(g[:, :2].mean(0)); rmax = max(rmax, float(np.max(np.linalg.norm(g[:, :2] - g[:, :2].mean(0), axis=1))))
        BB = []
        for k, kind, g, h in sol:
            if kind == "box":
                cn = box_corners(*g); BB.append([*cn.min(0), *cn.max(0)])
            else:
                BB.append([*g[:, :2].min(0), g[:, 2].min(), *g[:, :2].max(0), g[:, 2].max() + h])
        ctx["solid_tree"] = (cKDTree(np.array(C)), rmax + 0.05, np.array(BB))
    else:
        ctx["solid_tree"] = None
    res = dict(version=VERSION, scene=os.path.abspath(scene), pack=pack, dataset=sc.dataset, group=sc.group, metres_per_unit=sc.mpu,
               n_objects=len(sc.objects), n_ground_tris=int(len(sc.gT)), n_degenerate_ground_tris_dropped=sc.n_deg_tris, grid_res_m=round(ctx["grid"].res, 3), checks={})
    for cid, name, fn in CHECKS:
        if only and cid not in only:
            continue
                                                                                              
        t1 = time.time()
        try:
            r = fn(sc, ctx)
        except Exception as e:                                                           
            import traceback
            r = R_("error", note=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-800:])
        r["name"] = name; r["secs"] = round(time.time() - t1, 2); res["checks"][cid] = r
    res["secs"] = round(time.time() - t0, 1)
    fails = [k for k, v in res["checks"].items() if v["status"] == "fail" and k not in REPORT_ONLY]
    res["summary"] = dict(fail=fails, n_fail=len(fails), n_pass=sum(v["status"] == "pass" for v in res["checks"].values()),
                          n_na=sum(v["status"] == "na" for v in res["checks"].values()), n_error=sum(v["status"] == "error" for v in res["checks"].values()))
    key = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(scene)))) if os.path.basename(os.path.dirname(scene)) in ("final", "v2final", "v18", "r1rules", "std", "fb") else os.path.basename(os.path.dirname(os.path.abspath(scene)))
    line = f"[regression] {key} {sc.dataset}: FAIL {len(fails)} [{','.join(fails)}] PASS {res['summary']['n_pass']} NA {res['summary']['n_na']}" +\
           (f" ERR {res['summary']['n_error']}" if res["summary"]["n_error"] else "") + f" ({res['secs']} s)"
    res["line"] = line
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        json.dump(res, open(out, "w"), indent=1, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    print(line, flush=True)
    return res

                                                                                                                        
LINT = [
    ("取前N", r"(sorted\(|argsort\(|\.most_common\().*\)\s*\[\s*:\s*\d+\s*\]|\[\s*:\s*(cfg\[[\"'](max_\w+|top\w*)[\"']\]|max_planes|top_?k|n_?max)\s*\]", "排序后截前 N / 每实例最多 N 个（规则 no-invented-priors：数量由图像定）"),
    ("取前N", r"max_planes|max_n\b|topk|top_k|\bnmax\b", "数量上限参数（确认是物理 / 计算上限而不是'取前 N'）"),
    ("默认朝向", r"\byaw\s*=\s*0(\.0*)?\b|\bheading\s*=\s*0|np\.eye\(3\)\.tolist\(\)|[\"']R[\"']\s*:\s*np\.eye\(3\)|R\s*=\s*np\.eye\(3\)", "硬编码零朝向 / 单位旋转当朝向"),
    ("默认朝向", r"view\s*=\s*None|,\s*None\s*,\s*0\.0\s*\)|facing_deg|along.?the.?road|along_road|default_?yaw|default_?orient", "朝向约束被关掉 / 默认沿路朝向"),
    ("默认对齐", r"align\w*_to_wall|snap\w*wall|wall_snap|align_wall|axis_align|align_axis|to_wall\b", "默认贴墙 / 对齐墙面（物理贴地可留，朝向对齐不行）"),
    ("默认尺寸", r"=\s*1\.7[05]?\b|=\s*1\.8\b|default_?(h|height|size|w|width)\b|DEFAULT_\w+", "默认人高 / 默认尺寸常量"),
    ("默认类别", r"default_?(cls|class|cat)|else\s+[\"'](tree|building|terrain|other_structure)[\"']", "猜不出类别时塞默认类别（6h：不确定写 vegetation，不许默认）"),
    ("取前N", r"\btr\[0\]|\bcands?\[0\]|\bboxes\[0\]\s*#\s*first", "直接用第一个标签框 / 第一个候选（静态物体要按全轨迹 / 部件拟合）"),
]

def lint(files, out=None):
    hits = []
    for f in files:
        try:
            L = open(f, encoding="utf-8", errors="replace").read().splitlines()
        except Exception as e:
            hits.append(dict(file=f, error=str(e))); continue
        for n, s in enumerate(L, 1):
            t = s.strip()
            if t.startswith("#") or not t:
                continue
            for kind, pat, why in LINT:
                if re.search(pat, s):
                    hits.append(dict(file=f, line=n, kind=kind, why=why, text=t[:200]))
    by = defaultdict(int)
    for h in hits:
        by[h.get("kind", "err")] += 1
    res = dict(version=VERSION, check="R14-lint", files=files, n_hits=len(hits), by_kind=dict(by), hits=hits,
               note="静态扫描只给候选，需人工逐条判（物理约束可以留；朝向 / 数量 / 对齐 / 类别 / 尺寸的默认值不行）")
    if out:
        json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"[lint] {len(files)} files, {len(hits)} hits: " + ", ".join(f"{k} {v}" for k, v in by.items()), flush=True)
    for h in hits[:60]:
        print(f"  {h.get('file')}:{h.get('line')} [{h.get('kind')}] {h.get('text')}")
    return res

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "lint":
        ap = argparse.ArgumentParser(prog="regression_check.py lint"); ap.add_argument("files", nargs="+"); ap.add_argument("--out")
        a = ap.parse_args(sys.argv[2:]); lint(a.files, a.out); return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene"); ap.add_argument("--pack"); ap.add_argument("--dataset"); ap.add_argument("--out")
    ap.add_argument("--list", help="TSV: scene pack dataset out (pack / dataset may be '-')"); ap.add_argument("--only", help="comma list, e.g. R01,R10")
    a = ap.parse_args(); only = set(a.only.split(",")) if a.only else None
    if a.list:
        for ln in open(a.list):
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            p = ln.split("\t") + ["-"] * 4
            try:
                run_one(p[0], None if p[1] == "-" else p[1], None if p[2] == "-" else p[2], None if p[3] == "-" else p[3], only)
            except SystemExit as e:
                print("[regression] skip", p[0], e, flush=True)
        return
    if not a.scene:
        ap.error("--scene or --list required")
    run_one(a.scene, a.pack, a.dataset, a.out, only)

if __name__ == "__main__":
    main()
