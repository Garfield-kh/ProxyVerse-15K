#!/usr/bin/env python
"""registry_eval3 shared geometry library (defect_registry detectors + eval v3 raw terms).
Geometry = the evaluation renderer's own primitives (eval_v2.0 ev2_raw.prims_of on cmp3d.Scene = gpu_render GR._prep/_collect):
templates (tree / pole / car), parts, lparts, poly extrusions, ground slabs -> what the checker sees on screen.
All imports of the frozen eval_v2.0 / v2.0.1 code are read-only (nothing there is modified or written).
CPU only."""
import json, math, os, re, sys, hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, f"{D}/code/eval_v2"); sys.path.insert(0, f"{D}/code/eval_v201"); sys.path.insert(0, f"{D}/code")
import ev2_raw as E2            # frozen eval_v2.0 helpers (main() guarded)
import ev201_veg as V201        # frozen eval_v2.0.1 vegetation detector
C3, GR, torch, cv2, OC = E2.C3, E2.GR, E2.torch, E2.cv2, E2.OC
from scipy import ndimage
from scipy.spatial import cKDTree
torch.set_num_threads(int(os.environ.get("RE3_THREADS", "4")))
BEV = E2.BEV
GROUND, BLD, VEG, POLE_C, VEH, OTHER = (1, 2, 3), 4, 5, 6, 7, 8
KEY_RE = re.compile(r"(nuscenes_scene-\d{4}|waymo_\d+_\d+_\d+_\d+_\d+)")
VEH_RE = re.compile(r"^(car|truck|bus|van|trailer|vehicle|construction.?vehicle|emergency.?vehicle|pickup|suv|loader|compactor|forklift)$", re.I)
WALL_RE = re.compile(r"wall|fence|barrier|noise|screen", re.I)
NOT_BLD_MASS = re.compile(r"canopy|shelter|awning|bridge|overpass|skyway|kiosk_roof", re.I)
TREE_RE = re.compile(r"(?<!s)tree|vegetation|palm|shrub|bush|hedge", re.I)
GT_DEFAULT = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_new/G2_v23')


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def key_of(path):
    m = KEY_RE.search(path)
    return m.group(1) if m else None


def gold_path(key):
    """G2 gold of a key = the reference the DS RSI is scored against (ds_loop_v22/gold121_g2.json)."""
    try:
        return json.load(open(f"{D}/gold121_g2.json"))[key]["gold"]
    except Exception:
        p = f"{GT_DEFAULT}/{key}/scene.json"
        return p if os.path.exists(p) else None


_RASTER = None


def raster():
    global _RASTER
    if _RASTER is None:
        _RASTER = GR.Raster("cpu")
    return _RASTER


class Ctx:
    """one scene loaded with the eval renderer. frames: camera frames to use (default: its own); grid built from them."""

    def __init__(self, path, frames=None, key=None, grid=None, Z=None, lidar=True, sc=None):
        self.path = path; self.key = key or key_of(path)
        self.sc = sc if sc is not None else json.load(open(path))
        fr = frames if frames is not None else self.sc["frames"]
        self.frames = fr
        self.S = C3.Scene(self.sc, fr, raster())
        self.grid = grid or C3.Grid(fr)
        self.objs = self.S.sc["objects"]
        self.cls = self.S.cls
        self.P = E2.prims_of(self.S, self.grid)
        self.comp = E2.components(self.P)
        self._bev = None; self._Z = Z; self._lidar = None; self._lidar_try = lidar; self._geo = None

    # -- BEV maps (ground slabs top / all top / solids from below), cmp3d ortho trick
    def bev(self):
        if self._bev is None:
            S = self.S; tri, oid, _ = S.st
            flat = torch.tensor(np.array([C3.is_flat(o) for o in S.sc["objects"]], bool)); isg = torch.tensor(np.isin(S.cls, GROUND))
            gsel = (flat & isg)[oid]; ssel = ~flat[oid]
            gh, gz, go = E2.ortho(raster(), tri[gsel], oid[gsel], self.grid)
            th, tz, to = E2.ortho(raster(), tri, oid, self.grid)
            bh, bz, _ = E2.ortho(raster(), tri[ssel], oid[ssel], self.grid, from_below=True)
            tc = np.where(to >= 0, np.r_[S.cls, 0][np.where(to >= 0, to, len(S.cls))], 0)
            gcl = np.where(go >= 0, np.r_[S.cls, 0][np.where(go >= 0, go, len(S.cls))], 0)
            self._bev = dict(gnd=gh, gz=gz, gcls=gcl, top=th, tz=tz, tcls=tc, sol_lo_hit=bh, sol_lo=bz)
        return self._bev

    @property
    def Z(self):
        if self._Z is None:
            b = self.bev(); self._Z, self.zsrc = E2.ground_map(self.key or "", self.grid, b["gnd"], b["gz"])
        return self._Z

    def lidar(self):
        if self._lidar is None and self._lidar_try and self.key:
            fl = f"{E2.V2}/_adref/{self.key}/lidar_rays.npz"
            if os.path.exists(fl):
                lP = np.asarray(np.load(fl)["P"], float)
                if len(lP) > 1500000:
                    lP = lP[np.random.default_rng(0).choice(len(lP), 1500000, replace=False)]
                self._lidar = (cKDTree(lP[:, :2]), lP)
            else:
                self._lidar = (None, None)
        return self._lidar or (None, None)

    def geo(self):
        """frozen eval_v2.0 geometry defects (lampconn / float / veg / bldstrip / poles) on this scene."""
        if self._geo is None:
            kd, lP = self.lidar()
            self._geo = E2.geom_defects(self.S, self.P, self.comp, self.Z, self.grid, kd, lP)
        return self._geo

    def cams(self):
        return np.array([np.array(f["c2w"], float)[:3, 3] for f in self.frames])


# ------------------------------------------------------------------ small helpers
def corners(p):
    s = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float) * p["e"]
    return s @ p["R"].T + p["c"]


def half_ext(p):
    return np.abs(p["R"]) @ p["e"]


def raster_fp(ctx, ks, mask=None):
    """BEV footprint (0.25 m) of primitives ks (OBB footprints, convex hull of the 8 corners per prim)."""
    g = ctx.grid; m = np.zeros((g.H, g.W), np.uint8) if mask is None else mask
    for k in ks:
        q = corners(ctx.P[k])[:, :2]; uv = ((q - g.lo) / BEV).astype(np.float32)
        h = cv2.convexHull(uv).astype(np.int32)
        cv2.fillConvexPoly(m, h, 1)
    return m


def poly_mask(ctx, pred, own=None):
    """BEV mask of flat ground polygons whose (object) satisfies pred(o, cls)."""
    g = ctx.grid; m = np.zeros((g.H, g.W), np.uint8)
    for i, o in enumerate(ctx.objs):
        if "poly" not in o or len(o["poly"]) < 3 or not pred(o, int(ctx.cls[i])):
            continue
        p = np.array(o["poly"], float)[:, :2]
        if not np.isfinite(p).all():
            continue
        uv = np.round((p - g.lo) / BEV - 0.5).astype(np.int32)
        cv2.fillPoly(m, [uv.reshape(-1, 1, 2)], 1)
    return m.astype(bool)


def to_xy(ctx, ij):
    return ctx.grid.lo + (np.asarray(ij, float)[..., ::-1] + 0.5) * BEV


def visible_in(frame, xyz, W=1024, H=576, maxd=200.0, box=None):
    """is world point xyz inside image frame (opencv camera, c2w)?  box = [u0,v0,u1,v1] normalised sub-window (the checker's circle)."""
    M = np.array(frame["c2w"], float); K = np.array(frame["K"], float)
    pc = np.linalg.inv(M) @ np.r_[np.asarray(xyz, float), 1.0]
    if pc[2] <= 0.5 or pc[2] > maxd:
        return False
    u = K[0, 0] * pc[0] / pc[2] + K[0, 2]; v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
    if box is not None:
        return bool(box[0] * W <= u <= box[2] * W and box[1] * H <= v <= box[3] * H)
    return bool(0 <= u < W and 0 <= v < H)


def tilt_deg(R):
    R = np.asarray(R, float); vz = int(np.argmax(np.abs(R[2, :])))
    return float(math.degrees(math.acos(min(1.0, abs(R[2, vz]) / max(np.linalg.norm(R[:, vz]), 1e-9)))))


def is_bld_mass(o, k):
    cat = str(o.get("category", ""))
    return k == BLD and not NOT_BLD_MASS.search(cat)


# ------------------------------------------------------------------ building masses (connected building primitives across objects)
def bld_masses(ctx, rmax=100.0):
    """connected components over building-class primitives (OBB gap <= 0.15 m); walls/fences enter only when > 6 m tall (#5)."""
    if getattr(ctx, "_masses", None) is not None:
        return ctx._masses
    ks = []
    for k, p in enumerate(ctx.P):
        o = ctx.objs[p["oid"]]
        if not is_bld_mass(o, p["cls"]):
            continue
        cat = str(o.get("category", ""))
        h = 2 * half_ext(p)[2]
        if WALL_RE.search(cat) and h <= 6.0:
            continue
        ks.append(k)
    sub = [ctx.P[k] for k in ks]
    comp = E2.components(sub) if sub else np.zeros(0, int)
    M = []
    for r in np.unique(comp):
        mem = [ks[j] for j in np.nonzero(comp == r)[0]]
        C = np.array([ctx.P[k]["c"] for k in mem]); Hh = np.array([half_ext(ctx.P[k]) for k in mem])
        if float(ctx.grid.d(C[:, :2]).min()) > rmax:
            continue
        fp = raster_fp(ctx, mem)
        ys, xs = np.nonzero(fp)
        if len(xs) < 2:
            continue
        pts = np.c_[xs, ys].astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
        L = max(w, h) * BEV + BEV; area = len(xs) * BEV * BEV
        z0 = float((C[:, 2] - Hh[:, 2]).min()); z1 = float((C[:, 2] + Hh[:, 2]).max())
        ctr = to_xy(ctx, np.array([cy, cx]))
        g = float(E2.gh_at(ctx.Z, ctx.grid, ctr[None])[0])
        M.append(dict(prims=mem, oids=sorted({ctx.P[k]["oid"] for k in mem}), area=area, L=L, depth=area / max(L, 1e-3),
                      rect_short=min(w, h) * BEV + BEV, z0=z0, z1=z1, h=z1 - max(g, z0), lift=z0 - g, xy=ctr, fp=(ys, xs)))
    ctx._masses = M
    return M


def oid_ids(ctx, oids, n=4):
    return [str(ctx.objs[i].get("id")) for i in oids[:n]]


# ------------------------------------------------------------------ ROI (region the checker pointed at): drive frame frustum / page orbit frame / disc
def orbit_frame(sc, i, n=120, elev=50.0):
    """page orbit camera i of n (same maths as gold_new render_gn / page_rsi_g2_orbit: 50 deg, rad = half diag + 25 m, x1.25)."""
    cams = np.array([np.asarray(f["c2w"])[:3, 3] for f in sc["frames"]]); gz = float(np.median(cams[:, 2])) - 1.5
    W, H = 768, 432; fx = 0.5 * W / math.tan(math.radians(30)); K = [[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]]
    lo, hi = cams.min(0), cams.max(0); ctr = (lo + hi) / 2; ctr[2] = gz
    rad = 0.5 * np.linalg.norm(hi[:2] - lo[:2]) + 25.0; dist = rad / math.tan(math.radians(30)) * 1.25; el = math.radians(elev)
    az = 2 * math.pi * i / n
    C = ctr + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    return dict(K=K, c2w=E2.look_at(C, ctr).tolist()), W, H


def in_roi(at, sc, roi):
    if roi is None:
        return True
    if at is None:
        return False
    at = list(at)
    if len(at) == 2:
        at = at + [None]
    if "xy" in roi:
        return float(np.linalg.norm(np.array(at[:2], float) - np.array(roi["xy"], float))) <= roi.get("r", 20.0)
    if at[2] is None:
        at[2] = float(np.median([np.asarray(f["c2w"])[2, 3] for f in sc["frames"]])) - 1.0
    if "frame" in roi:
        f = min(int(roi["frame"]), len(sc["frames"]) - 1)
        return visible_in(sc["frames"][f], at, int(sc.get("width", 1024)), int(sc.get("height", 576)), roi.get("maxd", 250.0), roi.get("box"))
    if "v3orbit" in roi:          # FP2 comparison-page orbit camera (v3_orbit.py: centre / dist / elev / n from its orbit.json), view i
        o = roi["v3orbit"]; W, H = 960, 540; fx = 0.5 * W / math.tan(math.radians(30)); el = math.radians(o["elev"]); az = 2 * math.pi * o["i"] / o["n"]
        ctr = np.array(o["centre"], float); C = ctr + o["dist"] * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        return visible_in(dict(K=[[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], c2w=E2.look_at(C, ctr).tolist()), at, W, H, 3000.0, roi.get("box"))
    if "orbit" in roi:
        fr, W, H = orbit_frame(sc, int(roi["orbit"]))
        return visible_in(fr, at, W, H, 2000.0)
    return True


def roi_count(det, sc, roi):
    """count of a detector result inside the ROI; for frame-type detectors (sky) the ROI frame +-5 decides."""
    if det.get("n") is None:
        return None
    if roi is None:
        return int(det["n"])
    if "per_frame" in det and "frame" in roi:
        f = int(roi["frame"]); pf = {int(k): v for k, v in det["per_frame"].items()}
        near = [v for k, v in pf.items() if abs(k - f) <= 8]
        return int(sum(1 for v in near if v > 0.02))
    its = det.get("items") or []
    return int(sum(1 for it in its if in_roi(it.get("at"), sc, roi)))
