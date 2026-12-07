#!/usr/bin/env python3
"""Temporal-consistency fixes tc_v17, CPU only, deterministic.  Never touches existing label files: writes NEW layers
next to them in each clip dir:
   objects_tc_v17.json   full object list after the fixes (same schema as objects.json + per-object `tc_v17` provenance)
   inst_tc_v17/          instance maps with merged ids (only when an id changed; else tc_v17_meta.inst_layer = "inst")
   tc_v17_meta.json      clip-level provenance: version, input layers, id_map old->new, per-fix counts
Fixes (applied in this order inside a clip; numbering = the task list):
   4 dynamic-flag cleanup : "other dynamic" tracks (not person / vehicle) with an immovable class -> static (one refit box), unless the
                            SAM family is movable, the box size fits that family and independent evidence (segprop8 'little-objects' or
                            measured motion > noise) says it is a mover -> class restored to the SAM family (cls_unclear kept true).
                            Ambiguous classes: static iff measured 3D-centre motion <= noise.
   2 static fragment merge: audit_temporal fragment rule (B born <= 30 frames after A died, warp of A's last mask lands >= 50 % on B,
                            same class family or strong evidence warp >= 0.6 + centre close), static non-GT objects only, one-to-one,
                            union-find; one box refit from the union of all frames' mask points; class = cls_conf-weighted frame vote.
   1 per-track fixed size : fitted dynamic tracks (fit_per_frame / depth / dronescapes dyn fit).  Size = median (h, long, short) over
                            reliable frames (mask not touching the border, projected box inside the image, mask h >= 0.7 x projected h,
                            not occluded by a closer instance, then outliers > 25 % from the median dropped).  Each frame keeps its own
                            ground contact (box bottom z) and xy; only centre outliers (> 3 x tol from the 5-frame median path,
                            tol = max(0.3 m, 1 % dist, 0.25 diag), boxcheck_dyn rule) are replaced; long-axis outliers (> 45 deg from the
                            5-frame axial median) replaced for non-vehicles.  No whole-track smoothing.
   5 vehicle smoothing    : fitted vehicle tracks only (GT untouched): constant-velocity RTS smoother on xy (variable dt) and on the
                            unwrapped doubled long-axis angle; frames whose residual > max(3 sigma_MAD, 2 tol) (xy) or > 30 deg (axis)
                            are replaced by the smoothed value.  Everything else stays as measured.
   v1.1: chair / potted plant / stool / plant / flowerpot are static by default; kept dynamic only if trend_of() finds
                            continuous motion (TREND: >= 8 clean frames, net >= 2 x noise, mono >= 0.7, straight >= 0.6, max step <= 0.35 net,
                            radial < 0.9).
   v1.2: same-clip common drift: >= 2 such movers with overlapping windows, same direction (<= 30 deg) and size (<= 2x) -> static,
                            clip flagged pose_drift_suspect in tc_v17_meta.
usage: python tc_v17_cpu.py run --ds waymo,nuscenes --workers 100 [--shard i/n] [--clips file] [--input auto|orig]
       python tc_v17_cpu.py one <clip_dir>
"""
import os, sys, json, glob, math, time, argparse, traceback, re
from collections import Counter, defaultdict

P = (__import__("os").environ['V2B_PROJ'])
LB = f"{P}/labels"
sys.path.insert(0, f"{P}/code/labelpack/audit_temporal")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_temporal as AT

VERSION = "tc_v17 v1.2 (chair/plant static by default + same-clip common-drift check)"
DATASETS = AT.DATASETS
PROC_W = 512
MIN_AREA = 150
FIT_DYN = {"fit_per_frame", "depth", "fit"}

IMMOVABLE = {"road", "sidewalk", "terrain", "ground", "grass", "sand", "water", "sea", "river", "lake", "snow", "dirt", "field",
             "building", "house", "wall", "window", "door", "gate", "statue", "sculpture", "monument", "fence", "railing", "rail",
             "pole", "sign", "signboard", "billboard", "banner", "light", "streetlight", "lamp", "tree", "vegetation", "bush", "hedge",
             "palm", "bench", "rock", "stone", "mountain", "hill", "stairs", "stair", "steps", "bridge", "roof", "column", "pillar", "tower",
             "curb", "crosswalk", "parking", "rack", "hydrant", "fountain", "tent", "floor", "ceiling", "sky", "platform", "barrier",
             "bollard", "mailbox", "booth", "chimney", "arch", "facade", "skyscraper", "path", "pavement", "lane", "manhole", "pier",
             "dock", "awning", "shelter", "counter", "cabinet", "shelf", "struct", "stuff", "trash", "bin", "scaffolding", "kiosk",
             # large furniture / appliances: not movers within a clip (DL3DV / SpatialVID warp-flagged them because of thin parts / depth errors)
             "couch", "sofa", "bed", "table", "desk", "refrigerator", "fridge", "tv", "television", "oven", "sink", "toilet", "piano",
             "bookshelf", "wardrobe", "dresser", "fireplace", "bathtub", "microwave", "radiator"}
# v1.1: chair / potted plant and close synonyms are STATIC BY DEFAULT. They stay dynamic only when
# the track shows clearly continuous motion (trend_of below).  "measured motion > noise" alone was mostly fake motion from partial
# visibility / depth error / id hops between look-alike chairs (DL3DV: 261 chairs + 39 potted plants were kept dynamic by v1).
STATIC_DEFAULT = {"chair", "stool", "plant", "flowerpot", "planter", "houseplant"}
TREND = dict(N=8,            # >= 8 clean frames (mask not touching the border, outer-ring occlusion <= 25 %) in one window
             K=2.0,          # net displacement of the 5-frame median path >= 2 x noise thr (thr = same as motion_of)
             mono=0.7,       # >= 70 % of path steps point along the net displacement
             straight=0.6,   # net / path length >= 0.6
             jump=0.35,      # largest raw frame-to-frame centre step <= 35 % of net (continuous motion, not an id hop)
             radial=0.9)     # |net . mean viewing ray| / |net| < 0.9 (pure line-of-sight shift = depth error signature)
# v1.2: same-clip common drift.  >= 2 static-default objects that passed TREND and move together (time windows overlap >= 50 % of the
# shorter one, net directions within 30 deg, net magnitudes within 2x) = pose / scale drift of the clip, not motion -> all of them
# static, clip flagged pose_drift_suspect in tc_v17_meta.
DRIFT = dict(min_objs=2, overlap=0.5, max_angle_deg=30.0, mag_ratio=2.0)
GENERIC = {"other", "unknown", "unclear", "small object", "object", "none", ""}
MOVABLE_FAM = {"person", "car", "bicycle", "truck", "bus", "motorcycle", "animal"}
SIZE_OK = {"person": dict(h=(0.6, 2.4), l=(0.0, 1.6)), "bicycle": dict(h=(0.5, 2.4), l=(0.5, 2.8)),
           "car": dict(h=(0.4, 4.5), l=(1.0, 12.0)), "truck": dict(h=(1.0, 5.0), l=(2.0, 20.0)), "bus": dict(h=(1.5, 5.0), l=(4.0, 20.0)),
           "motorcycle": dict(h=(0.5, 2.4), l=(0.8, 3.0)), "animal": dict(h=(0.1, 2.5), l=(0.1, 3.0))}


def toks(c):
    return set(t for t in re.split(r"[^a-z]+", str(c or "").lower()) if t)


def is_immovable(cls):
    t = toks(cls)
    if t & (AT.PERSON_W | AT.VEHICLE_W): return False
    return bool(t & IMMOVABLE) or "traffic light" in str(cls).lower()


def jload(p):
    with open(p) as f: return json.load(f)


def jdump(o, p):
    tmp = p + ".tmp"
    with open(tmp, "w") as f: json.dump(o, f)
    os.replace(tmp, p)


def Rz(y):
    c, s = math.cos(y), math.sin(y)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def wrap(d, period):
    return (d + period / 2) % period - period / 2


# ------------------------------------------------------------------ box fitting (dataset-specific, copied from the original fitters)
def fit_pca(pts, zlo=1, zhi=99, xylo=2, xyhi=98, minsize=0.1):
    import numpy as np
    if len(pts) < 30: return None
    xy = pts[:, :2] - np.median(pts[:, :2], 0)
    w, V = np.linalg.eigh(np.cov(xy.T))
    ax = V[:, 1]; yaw = math.atan2(ax[1], ax[0])
    R = np.array(Rz(yaw)); loc = pts @ R
    lo = np.array([np.percentile(loc[:, 0], xylo), np.percentile(loc[:, 1], xylo), np.percentile(loc[:, 2], zlo)])
    hi = np.array([np.percentile(loc[:, 0], xyhi), np.percentile(loc[:, 1], xyhi), np.percentile(loc[:, 2], zhi)])
    size = np.maximum(hi - lo, minsize); cl = (hi + lo) / 2
    return dict(center=(R @ cl).tolist(), size=size.tolist(), R=R.tolist())


def largest_cluster(p, r):
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if len(p) < 5: return np.ones(len(p), bool)
    vk = np.floor(p / r).astype(np.int64); u, inv = np.unique(vk, axis=0, return_inverse=True); inv = inv.ravel()
    pr = cKDTree(u.astype(np.float32)).query_pairs(1.75, output_type="ndarray")
    A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(u), len(u))) if len(pr) else coo_matrix((len(u), len(u)))
    nc, lab = connected_components(A, directed=False)
    cnt = np.bincount(lab[inv], minlength=nc); tot = 0; keep = set()
    for c in np.argsort(-cnt):
        keep.add(c); tot += cnt[c]
        if tot >= 0.7 * len(p) or cnt[c] < 0.05 * len(p): break
    return np.isin(lab[inv], list(keep))


def fit_mar(p):
    import numpy as np, cv2
    lo = np.percentile(p, 1, 0); hi = np.percentile(p, 99, 0)
    q = p[((p >= lo) & (p <= hi)).all(1)]
    if len(q) < 10: q = p
    (cx, cy), (w, h), ang = cv2.minAreaRect(q[:, :2].astype(np.float32))
    z0, z1 = np.percentile(q[:, 2], [1, 99])
    return dict(center=[float(cx), float(cy), float((z0 + z1) / 2)], size=[float(max(w, 0.05)), float(max(h, 0.05)), float(max(z1 - z0, 0.05))],
                R=Rz(math.radians(ang)))


def fit_static(ds, pts, unit):
    """one static box from world points (clip units), same recipe as the dataset's original static fitter."""
    import numpy as np
    if len(pts) < 30: return None, "too_few_points"
    if ds in ("waymo", "nuscenes"):
        return fit_pca(pts, 1, 99, 2, 98, 0.1), "pca_2_98 (inst_ad.fit_box) on fused-depth mask points"
    if ds in ("dl3dv", "spatialvid"):
        return fit_pca(pts, 2, 98, 2, 98, 1e-3), "pca_2_98 (inst_weak.fit_box) on fused-depth mask points"
    if ds == "dronescapes":
        vk = np.floor(pts / 0.3).astype(np.int64); _, fi = np.unique(vk, axis=0, return_index=True); pts = pts[fi]
        if len(pts) < 30: return None, "too_few_points"
        pts = pts[largest_cluster(pts, 1.0)]
        return fit_mar(pts), "minAreaRect (stageC_drone) on fused-depth mask points, voxel 0.3 m, largest cluster r=1 m"
    pts = pts[largest_cluster(pts, 0.3)]
    return fit_mar(pts), "minAreaRect (oxbulk stageC) on fused-depth mask points (depth = TLS render where available), largest cluster r=0.3 m"


# ------------------------------------------------------------------ clip loading (same grid / gates as audit_temporal)
class Clip:
    def __init__(self, d, ds, input_mode="auto"):
        import numpy as np
        from PIL import Image
        self.d = d; self.ds = ds
        self.meta = jload(f"{d}/meta.json"); self.cams = jload(f"{d}/cameras.json")
        src_obj, src_inst = "objects.json", "inst"
        if input_mode == "auto" and os.path.exists(f"{d}/objects_sam3v_tc_v17.json") and os.path.isdir(f"{d}/inst_sam3v_tc_v17"):
            src_obj, src_inst = "objects_sam3v_tc_v17.json", "inst_sam3v_tc_v17"
        self.src_obj, self.src_inst = src_obj, src_inst
        objs = jload(f"{d}/{src_obj}")
        if isinstance(objs, dict): objs = objs.get("objects", [])
        self.objs = objs
        self.nF = len(self.cams)
        m = self.meta
        self.W0, self.H0 = m.get("W"), m.get("H"); self.fps = m.get("fps")
        self.unit = float(m.get("scale_to_metric_est") or 1.0) if m.get("metric") is False else 1.0
        dscale = m.get("depth_scale") or (0.05 if ds == "dronescapes" else 0.001)
        self.inst_files = sorted(os.listdir(f"{d}/{src_inst}")) if os.path.isdir(f"{d}/{src_inst}") else []
        self.nI = min(len(self.inst_files), self.nF)
        if self.nI == 0: self.ok = False; return
        self.ok = True
        ia = np.array(Image.open(f"{d}/{src_inst}/{self.inst_files[0]}"))
        dfiles = sorted(os.listdir(f"{d}/depth")) if os.path.isdir(f"{d}/depth") else []
        da0 = np.array(Image.open(f"{d}/depth/{dfiles[0]}")) if dfiles else ia
        Hd, Wd = da0.shape[:2]
        s = min(1.0, PROC_W / Wd); Hp, Wp = int(round(Hd * s)), int(round(Wd * s)); self.Hp, self.Wp = Hp, Wp

        def rs_idx(H, W):
            return (np.minimum((np.arange(Hp) + 0.5) * H / Hp, H - 1).astype(int)[:, None],
                    np.minimum((np.arange(Wp) + 0.5) * W / Wp, W - 1).astype(int)[None, :])
        ri = rs_idx(*ia.shape[:2]); rd = rs_idx(Hd, Wd)
        nI = self.nI
        self.INST = np.zeros((nI, Hp, Wp), np.uint16); self.DEP = np.zeros((nI, Hp, Wp), np.float32); self.CONF = np.zeros((nI, Hp, Wp), np.uint8)
        for i in range(nI):
            self.INST[i] = np.array(Image.open(f"{d}/{src_inst}/{self.inst_files[i]}"))[ri]
            if dfiles:
                self.DEP[i] = np.array(Image.open(f"{d}/depth/{dfiles[i]}"))[rd].astype(np.float32) * dscale
                self.CONF[i] = np.array(Image.open(f"{d}/depth_conf/{dfiles[i]}"))[rd]
        sx = Wp / self.W0; sy = Hp / self.H0; self.sy = sy
        self.Ks, self.c2w, self.w2c = [], [], []
        for c in self.cams[:nI]:
            K = np.array(c["K"], float).copy(); K[0] *= sx; K[1] *= sy; self.Ks.append(K)
            T = np.array(c["c2w"], float); self.c2w.append(T); self.w2c.append(np.linalg.inv(T))
        uu, vv = np.meshgrid(np.arange(Wp) + 0.5, np.arange(Hp) + 0.5)
        self.WP = []
        for i in range(nI):
            K = self.Ks[i]; z = self.DEP[i]
            x = (uu - K[0, 2]) / K[0, 0] * z; y = (vv - K[1, 2]) / K[1, 1] * z
            Pw = np.stack([x, y, z], -1) @ self.c2w[i][:3, :3].T + self.c2w[i][:3, 3]
            self.WP.append(Pw.astype(np.float32))
        self.O = {o["id"]: o for o in objs}
        self.stats()

    def stats(self):
        """per (id, f): area, bbox at proc res, border flag, 3D centre (units), median depth (units)."""
        import numpy as np
        per = defaultdict(dict); Wp, Hp = self.Wp, self.Hp
        for i in range(self.nI):
            ins = self.INST[i].ravel(); cf = self.CONF[i].ravel(); P3 = self.WP[i].reshape(-1, 3); dz = self.DEP[i].ravel()
            order = np.argsort(ins, kind="stable"); si = ins[order]
            u, st, cnt = np.unique(si, return_index=True, return_counts=True)
            for oid, a0, n in zip(u, st, cnt):
                oid = int(oid)
                if oid == 0 or oid not in self.O: continue
                idx = order[a0:a0 + n]
                good = idx[cf[idx] >= 2]
                if len(good) < 10: good = idx[(cf[idx] >= 1) & (dz[idx] > 0)]
                c3 = dmed = None
                if len(good) >= 10 and n >= MIN_AREA:
                    m0 = np.median(dz[good]); good = good[np.abs(dz[good] - m0) <= 0.25 * m0]
                    if len(good) >= 10:
                        c3 = np.median(P3[good], axis=0); dmed = float(np.median(dz[good]))
                rows = idx // Wp; cols = idx % Wp
                r0, r1, c0, c1 = int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())
                per[oid][i] = dict(n=int(n), c3=c3, dmed=dmed, bb=(r0, r1, c0, c1),
                                   border=bool(r0 <= 0 or c0 <= 0 or r1 >= Hp - 1 or c1 >= Wp - 1))
        self.per = per

    def points(self, oid, frames=None, cap=400):
        """world points (units) of the id's mask: conf>=2, depth within +-25 % of the mask median (inst_ad / inst_weak gate)."""
        import numpy as np
        out = []
        for i in (frames if frames is not None else sorted(self.per.get(oid, {}))):
            if i >= self.nI: continue
            m = (self.INST[i] == oid) & (self.DEP[i] > 0) & (self.CONF[i] >= 2)
            if m.sum() < 10: continue
            z = self.DEP[i][m]; md = np.median(z); k = np.abs(z - md) <= 0.25 * md
            p = self.WP[i][m][k]
            if len(p) > cap: p = p[np.random.default_rng(i).choice(len(p), cap, replace=False)]
            out.append(p)
        return np.concatenate(out).astype(np.float64) if out else np.zeros((0, 3))

    def warp_prec(self, a, b, oid_a, oid_b):
        import numpy as np
        m = (self.INST[a] == oid_a) & (self.DEP[a] > 0)
        if m.sum() < 10: return None
        X = self.WP[a][m]; Xc = X @ self.w2c[b][:3, :3].T + self.w2c[b][:3, 3]
        z = Xc[:, 2]; ok = z > 0.05
        if ok.sum() < 10: return None
        K = self.Ks[b]; u = (K[0, 0] * Xc[ok, 0] / z[ok] + K[0, 2]).astype(int); v = (K[1, 1] * Xc[ok, 1] / z[ok] + K[1, 2]).astype(int)
        inb = (u >= 0) & (u < self.Wp) & (v >= 0) & (v < self.Hp)
        if inb.sum() < 10: return None
        u, v, zz = u[inb], v[inb], z[ok][inb]
        dd = self.DEP[b][v, u]; vis = (dd > 0) & (np.abs(dd - zz) < 0.15 * zz)
        if vis.sum() < 10: return None
        return float((self.INST[b][v[vis], u[vis]] == oid_b).mean())

    def proj_bbox(self, box, f):
        import numpy as np
        c = np.asarray(box["center"], float); s = np.asarray(box["size"], float); R = np.asarray(box["R"], float)
        cr = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * s
        X = cr @ R.T + c; Xc = X @ self.w2c[f][:3, :3].T + self.w2c[f][:3, 3]
        if (Xc[:, 2] <= 0.05).any(): return None, True
        uv = Xc @ self.Ks[f].T; uv = uv[:, :2] / uv[:, 2:3]
        x0, y0 = uv.min(0); x1, y1 = uv.max(0)
        trunc = bool(x0 < 0 or y0 < 0 or x1 > self.Wp or y1 > self.Hp)
        return (float(x0), float(y0), float(x1), float(y1)), trunc

    def fit_q(self, box, oid, frames):
        q = []
        for f in frames[::max(1, len(frames) // 20)]:
            st = self.per.get(oid, {}).get(f)
            if st is None: continue
            pb, _ = self.proj_bbox(box, f)
            if pb is None: q.append(0.0); continue
            x0, y0 = max(pb[0], 0), max(pb[1], 0); x1, y1 = min(pb[2], self.Wp), min(pb[3], self.Hp)
            r0, r1, c0, c1 = st["bb"]; mb = (c0, r0, c1 + 1, r1 + 1)
            if x1 <= x0 or y1 <= y0: q.append(0.0); continue
            iw = max(0, min(x1, mb[2]) - max(x0, mb[0])); ih = max(0, min(y1, mb[3]) - max(y0, mb[1]))
            i_ = iw * ih; u_ = (x1 - x0) * (y1 - y0) + (mb[2] - mb[0]) * (mb[3] - mb[1]) - i_
            q.append(i_ / max(u_, 1e-9))
        import numpy as np
        return round(float(np.median(q)), 3) if q else None

    def occluded(self, oid, f, ring=3):
        """fraction of the mask's outer ring that belongs to another (non-region) instance closer to the camera."""
        import numpy as np, cv2
        st = self.per[oid][f]; r0, r1, c0, c1 = st["bb"]
        R0, R1, C0, C1 = max(0, r0 - ring), min(self.Hp, r1 + ring + 1), max(0, c0 - ring), min(self.Wp, c1 + ring + 1)
        I = self.INST[f][R0:R1, C0:C1]; D = self.DEP[f][R0:R1, C0:C1]
        m = (I == oid).astype(np.uint8)
        rg = (cv2.dilate(m, np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)) > 0) & (m == 0)
        if rg.sum() == 0: return 0.0
        dm = st["dmed"] or (np.median(D[m > 0][D[m > 0] > 0]) if (D[m > 0] > 0).any() else 0)
        other = rg & (I != 0) & (I != oid) & (I < 60000)
        if dm: other &= (D > 0) & (D < 0.9 * dm)
        return float(other.sum() / rg.sum())


# ------------------------------------------------------------------ helpers
def group(o):
    return AT.group_of(o)


def src(o, ds):
    return AT.src_of(o, ds)


def dyn_track(o):
    return [t for t in (o.get("track") or []) if t.get("f", -1) >= 0]


def axial_median(a):
    """median of axes (mod pi) via doubled-angle mean direction of the window."""
    import numpy as np
    return 0.5 * math.atan2(float(np.median(np.sin(2 * a))), float(np.median(np.cos(2 * a))))


def motion_of(C, per, oid, unit, extent_m=0.0):
    """3D-centre motion vs its own noise level = max(3 sigma_MAD of the centre around its 5-frame median path, 5 % of the
    distance, 0.3 m, half the object extent (a partially visible object's mask centre shifts by up to ~half its size))."""
    import numpy as np
    fs = sorted(f for f, s in per.get(oid, {}).items() if s["c3"] is not None)
    if len(fs) < 3: return None
    Cs = np.array([per[oid][f]["c3"] for f in fs], float) * unit
    path = AT.medfilt(Cs, 5)
    res = np.linalg.norm(Cs - path, axis=1); sig = 1.4826 * float(np.median(res))
    mo = float(np.linalg.norm(path - np.median(path, 0), axis=1).max())
    dm = float(np.median([per[oid][f]["dmed"] for f in fs])) * unit
    thr = max(3 * sig, 0.05 * dm, 0.3, 0.5 * extent_m)
    return dict(motion_m=round(mo, 3), thr_m=round(thr, 3), n=len(fs), sigma_m=round(sig, 3), dist_m=round(dm, 2), half_extent_m=round(0.5 * extent_m, 3))


def trend_of(C, oid, unit, extent_m=0.0):
    """continuous-motion test for STATIC_DEFAULT classes (TREND thresholds).  Returns the best window's numbers + pass flag."""
    import numpy as np
    per = C.per.get(oid, {})
    fs = sorted(f for f, s in per.items() if s["c3"] is not None and f < C.nI)
    clean = [f for f in fs if not per[f]["border"] and C.occluded(oid, f) <= 0.25]
    out = dict(n_c3=len(fs), n_clean=len(clean), passed=False, thresholds=TREND)
    if len(clean) < TREND["N"]:
        out["why"] = f"< {TREND['N']} clean frames"; return out
    Cs = np.array([per[f]["c3"] for f in clean], float) * unit
    path = AT.medfilt(Cs, 5)
    sig = 1.4826 * float(np.median(np.linalg.norm(Cs - path, axis=1)))
    dm = float(np.median([per[f]["dmed"] for f in clean])) * unit
    thr = max(3 * sig, 0.05 * dm, 0.3, 0.5 * extent_m)
    cam = np.array([C.c2w[f][:3, 3] for f in clean], float) * unit
    n = len(clean); best = None
    for i in range(n):
        for j in range(i + TREND["N"] - 1, n):
            v = path[j] - path[i]; net = float(np.linalg.norm(v))
            if net < TREND["K"] * thr: continue
            st = np.diff(path[i:j + 1], axis=0); L = np.linalg.norm(st, axis=1); mv = L > 1e-9
            mono = float(((st @ v / net)[mv] > 0).mean()) if mv.any() else 0.0
            straight = net / max(float(L.sum()), 1e-9)
            jump = float(np.linalg.norm(np.diff(Cs[i:j + 1], axis=0), axis=1).max()) / net
            ray = Cs[i:j + 1] - cam[i:j + 1]; ray = (ray / np.linalg.norm(ray, axis=1, keepdims=True)).mean(0); ray /= np.linalg.norm(ray)
            radial = abs(float(v @ ray)) / net
            ok = mono >= TREND["mono"] and straight >= TREND["straight"] and jump <= TREND["jump"] and radial < TREND["radial"]
            rec = dict(f0=int(clean[i]), f1=int(clean[j]), n=j - i + 1, net_m=round(net, 3), dir=[round(float(x), 4) for x in v / net], ratio=round(net / thr, 2), mono=round(mono, 2),
                       straight=round(straight, 2), jump=round(jump, 2), radial=round(radial, 2))
            key = (ok, rec["ratio"])
            if best is None or key > best[0]: best = (key, rec)
    out.update(thr_m=round(thr, 3), sigma_m=round(sig, 3), dist_m=round(dm, 2))
    if best is None:
        out["why"] = f"no window of >= {TREND['N']} clean frames with net displacement >= {TREND['K']} x noise"; return out
    out["best_window"] = best[1]; out["passed"] = bool(best[0][0])
    if not out["passed"]:
        b = best[1]; fails = [k for k, bad in (("mono", b["mono"] < TREND["mono"]), ("straight", b["straight"] < TREND["straight"]),
                                               ("jump", b["jump"] > TREND["jump"]), ("radial", b["radial"] >= TREND["radial"])) if bad]
        out["why"] = "displacement >= K x noise but not continuous: fails " + ",".join(fails)
    else:
        out["why"] = "continuous motion"
    return out


def sam_family(o):
    for k in ("cls_alt_sam", "sam_prompt"):
        v = o.get(k)
        if v:
            t = toks(v)
            for fam in MOVABLE_FAM:
                if fam in t: return fam
            if t & {"pedestrian", "people", "human"}: return "person"
            if t & AT.VEHICLE_W: return "car"
    fv = o.get("family_votes") or {}
    if fv:
        top = max(fv, key=fv.get)
        if top in MOVABLE_FAM: return top
    return None


def size_med(o, unit):
    import numpy as np
    tr = dyn_track(o) or (o.get("track") or [])
    if not tr: return None
    dims = np.array([AT.box_dims(t["size"], t["R"])[:3] for t in tr], float) * unit
    return dict(h=float(np.median(dims[:, 0])), l=float(np.median(dims[:, 1])), w=float(np.median(dims[:, 2])))


# ------------------------------------------------------------------ fix 4
def fix4(C, prov, counts):
    ds = C.ds; u = C.unit; changed = []; sdef_moving = []; C.drift = None
    for o in C.objs:
        if group(o) != "other_dyn" or src(o, ds) == "gt": continue
        cls = o.get("cls"); imm = is_immovable(cls)
        sm0 = size_med(o, u)
        mo = motion_of(C, C.per, o["id"], u, math.sqrt(sm0["h"] ** 2 + sm0["l"] ** 2 + sm0["w"] ** 2) if sm0 else 0.0)
        moving = bool(mo and mo["motion_m"] > mo["thr_m"])
        rec = dict(cls_before=cls, kind_before=o.get("kind"), static_before=o.get("static"), immovable_class=imm, motion=mo)
        fam = sam_family(o); sm = size_med(o, u); sp = (o.get("segprop8") or {}).get("major") if isinstance(o.get("segprop8"), dict) else None
        size_ok = None
        if fam and sm and fam in SIZE_OK:
            r = SIZE_OK[fam]; size_ok = r["h"][0] <= sm["h"] <= r["h"][1] and r["l"][0] <= sm["l"] <= r["l"][1]
        rec.update(sam_family=fam, size_med_m=sm and {k: round(v, 2) for k, v in sm.items()}, segprop8_major=sp, size_fits_family=size_ok)
        action = None
        sdef = bool(toks(cls) & STATIC_DEFAULT) and not imm
        if sdef:
            tr = trend_of(C, o["id"], u, math.sqrt(sm0["h"] ** 2 + sm0["l"] ** 2 + sm0["w"] ** 2) if sm0 else 0.0)
            rec["static_default_class"] = True; rec["trend"] = tr
            if tr["passed"]:
                rec["action"] = "kept_dynamic"; rec["why"] = "static-default class, but clearly continuous motion (TREND test passed)"
                sdef_moving.append(o)
                prov[o["id"]]["fix4"] = rec; counts["fix4_kept_dynamic"] += 1; counts["fix4_sdef_kept_dynamic"] += 1; continue
            action = "to_static"; counts["fix4_sdef_to_static"] += 1
        elif imm:
            vlm = o.get("cls_src") == "vlm"
            mover_ev = (sp == "little-objects" and not vlm) or moving
            if fam and size_ok and mover_ev:
                action = "cls_restored_movable"
            else:
                action = "to_static"
        elif str(cls or "").lower() in GENERIC and (mo is None or not moving):
            # generic class (VLM 'other' / 'unknown') with no motion evidence: restore the SAM family when the box fits it, else static
            action = "cls_restored_movable" if (fam and size_ok) else "to_static"
        else:
            if mo is not None and not moving: action = "to_static"
        if action is None:
            rec["action"] = "kept_dynamic"; rec["why"] = "measured motion > noise" if mo is not None else "< 3 frames with a 3D centre (no motion evidence)"
            prov[o["id"]]["fix4"] = rec
            counts["fix4_kept_dynamic"] += 1; continue
        rec["action"] = action
        if action == "cls_restored_movable":
            o["cls_before_tc_v17"] = cls; o["cls"] = fam; o["cls_unclear"] = True; o["cls_src"] = "sam_family_tc_v17"
            rec["why"] = ("generic class, no motion evidence" if str(cls or "").lower() in GENERIC else
                          "segprop8 'little-objects' (semi-GT, independent of Mapillary)" if sp == "little-objects" else "measured motion > noise") + \
                         f" + box size fits {fam}"
            counts["fix4_cls_restored"] += 1
        else:
            o["static"] = True
            k0 = o.get("kind")
            if k0 in ("dyn", "dynamic", "human"):
                o["kind_before_tc_v17"] = k0
                o["kind"] = "thing" if ds in ("oxspires", "dronescapes") else "static_inst"
            rec["why"] = ("static-default class (chair / plant): " + rec["trend"]["why"]) if sdef else \
                         ("immovable class" + (" (measured motion > noise: kept as note)" if moving else "")) if imm else \
                         ("generic class, no motion evidence, size does not fit a movable family" if str(cls or "").lower() in GENERIC and (mo is None or not moving) and not (fam and size_ok)
                          else "3D-centre motion <= noise")
            counts["fix4_to_static"] += 1
            changed.append(o["id"])
        prov[o["id"]]["fix4"] = rec
    drift_check(C, sdef_moving, prov, counts, changed)
    return changed


def drift_check(C, objs, prov, counts, changed):
    """v1.2 same-clip common drift (DRIFT): co-moving static-default 'movers' -> static, clip flagged pose_drift_suspect."""
    import numpy as np
    if len(objs) < DRIFT["min_objs"]: return
    W = {o["id"]: prov[o["id"]]["fix4"]["trend"]["best_window"] for o in objs}
    ids = [o["id"] for o in objs]; par = {i: i for i in ids}
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    pairs = []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            A, B = W[ids[a]], W[ids[b]]
            ov = min(A["f1"], B["f1"]) - max(A["f0"], B["f0"]) + 1
            if ov < DRIFT["overlap"] * min(A["f1"] - A["f0"] + 1, B["f1"] - B["f0"] + 1): continue
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(A["dir"], B["dir"]))))))
            mr = max(A["net_m"], B["net_m"]) / max(min(A["net_m"], B["net_m"]), 1e-9)
            if ang <= DRIFT["max_angle_deg"] and mr <= DRIFT["mag_ratio"]:
                par[find(ids[a])] = find(ids[b]); pairs.append(dict(a=ids[a], b=ids[b], angle_deg=round(ang, 1), mag_ratio=round(mr, 2), overlap_frames=ov))
    grp = defaultdict(list)
    for i in ids: grp[find(i)].append(i)
    groups = [sorted(g) for g in grp.values() if len(g) >= DRIFT["min_objs"]]
    if not groups: return
    C.drift = dict(groups=groups, pairs=pairs, thresholds=DRIFT)
    for g in groups:
        for oid in g:
            o = C.O[oid]; rec = prov[oid]["fix4"]
            o["static"] = True
            k0 = o.get("kind")
            if k0 in ("dyn", "dynamic", "human"):
                o["kind_before_tc_v17"] = k0
                o["kind"] = "thing" if C.ds in ("oxspires", "dronescapes") else "static_inst"
            rec["action"] = "to_static"
            rec["why"] = f"static-default class: passed TREND but moves together with {[x for x in g if x != oid]} (same window / direction / size) = pose_drift_suspect"
            rec["pose_drift_group"] = g
            counts["fix4_kept_dynamic"] -= 1; counts["fix4_sdef_kept_dynamic"] -= 1
            counts["fix4_to_static"] += 1; counts["fix4_sdef_to_static"] += 1; counts["fix4_drift_to_static"] += 1
            changed.append(oid)


# ------------------------------------------------------------------ fix 2
def find_fragments(C):
    """audit_temporal fragment rule, restricted to static non-GT objects, warp-verified, one-to-one."""
    import numpy as np
    ds = C.ds; per = C.per; fps = C.fps; u = C.unit
    recs = {}
    for oid, fm in per.items():
        o = C.O[oid]
        if o.get("kind") in ("stuff", "region") or o.get("region") or oid >= 60000: continue
        if group(o) != "static_obj" or src(o, ds) == "gt": continue
        fs = sorted(fm); recs[oid] = (fs[0], fs[-1])
    links = []; usedA = set()
    order = sorted(recs, key=lambda k: recs[k][0])
    for b_id in order:
        b = recs[b_id][0]
        if b == 0: continue
        best = None
        for a_id, (fa, la) in recs.items():
            if a_id == b_id or la >= b or b - la > 30 or a_id in usedA: continue
            same = AT.family(C.O[a_id]) == AT.family(C.O[b_id])
            ca = per[a_id][la]["c3"]; cb = per[b_id][b]["c3"]
            dist = float(np.linalg.norm((np.asarray(ca) - np.asarray(cb)) * u)) if ca is not None and cb is not None else None
            dpt = (per[b_id][b]["dmed"] or 1.0) * u
            tol = max(0.5, 0.05 * dpt)
            close = dist is not None and dist <= tol
            if not close and dist is not None and dist > 3 * tol: continue
            wpv = C.warp_prec(la, b, a_id, b_id)
            strong = bool((wpv or 0) >= 0.6 and close)
            hit = (wpv is not None and wpv >= 0.5) or (wpv is None and close and same)
            if not hit or not (same or strong): continue
            if best is None or (wpv or 0) > (best["warp"] or 0):
                best = dict(a=a_id, b=b_id, gap=b - la, dist=dist, warp=wpv, same_cls=same, strong=strong)
        if best:
            usedA.add(best["a"]); links.append(best)
    return links


def merge_objects(C, links, prov, counts):
    import numpy as np
    par = {}

    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for L in links:
        ra, rb = find(L["a"]), find(L["b"])
        if ra != rb: par[max(ra, rb)] = min(ra, rb)
    groups = defaultdict(list)
    for x in list(par): groups[find(x)].append(x)
    id_map = {}
    drop = set()
    for root, mem in groups.items():
        if len(mem) < 2: continue
        mem = sorted(mem)
        objs = [C.O[m] for m in mem]
        # class vote: frames x cls_conf
        votes = Counter()
        for m, o in zip(mem, objs):
            nf = len(C.per.get(m, {})) or o.get("n_frames") or 1
            cc = o.get("cls_conf"); cc = 1.0 if cc is None else max(float(cc), 0.05)
            votes[o.get("cls")] += nf * cc
        tot = sum(votes.values()); win, wv = votes.most_common(1)[0]
        R = C.O[root]
        before = dict(cls=R.get("cls"), box_src=R.get("box_src"), track=R.get("track"), n_frames=R.get("n_frames"))
        if win != R.get("cls"): R["cls_before_tc_v17"] = R.get("cls")
        R["cls"] = win
        if len({o.get("cls") for o in objs}) > 1:
            R["cls_vote_tc_v17"] = {k: round(v / tot, 3) for k, v in votes.items()}
            if wv / tot < 0.6: R["cls_unclear"] = True
        frames = sorted(set(f for m in mem for f in C.per.get(m, {})))
        # concat per-frame lists
        ic = []
        for o in objs: ic += list(o.get("inst_conf") or [])
        if ic and isinstance(ic[0], (list, tuple)): ic.sort(key=lambda r: r[0])
        if ic: R["inst_conf"] = ic
        if isinstance(R.get("frames"), list) and len(R.get("frames") or []) > 2 or C.ds in ("oxspires", "dronescapes"):
            R["frames"] = frames
        elif R.get("frames") is not None:
            R["frames"] = [frames[0], frames[-1]] if frames else R["frames"]
        R["n_frames"] = len(frames)
        fv = Counter()
        for o in objs: fv.update(o.get("family_votes") or {})
        if fv: R["family_votes"] = dict(fv)
        ccs = [(o.get("cls_conf"), len(C.per.get(m, {})) or 1) for m, o in zip(mem, objs) if o.get("cls_conf") is not None]
        if ccs: R["cls_conf"] = round(sum(a * b for a, b in ccs) / sum(b for _, b in ccs), 3)
        for m in mem:
            if m != root: id_map[m] = root; drop.add(m)
        R["merged_from_tc_v17"] = mem
        prov[root]["fix2"] = dict(members=mem, links=[L for L in links if find(L["a"]) == root], cls_votes={k: round(v / tot, 3) for k, v in votes.items()},
                                  before=dict(cls=before["cls"], box_src=before["box_src"], n_frames=before["n_frames"]))
        counts["fix2_groups"] += 1; counts["fix2_ids_merged"] += len(mem) - 1
    return id_map, drop


def refit_static(C, oid, member_ids, prov, tag):
    """refit one static box from the union of the members' mask points over all frames."""
    import numpy as np
    o = C.O[oid]
    pts = []
    frames = set()
    for m in member_ids:
        fs = sorted(C.per.get(m, {}))
        frames |= set(fs)
        cap = 400 if C.ds in ("waymo", "nuscenes") else 600
        pts.append(C.points(m, fs, cap=cap))
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    box, how = fit_static(C.ds, pts, C.unit)
    old = dict(box_src=o.get("box_src"), track_len=len(o.get("track") or []), fit_q=o.get("fit_q"))
    if box is None:
        o["box_src"] = "none" if C.ds in ("waymo", "nuscenes", "dl3dv", "spatialvid") else None
        o["track"] = []; o.pop("fit_q", None)
        prov[oid][tag + "_refit"] = dict(ok=False, n_pts=int(len(pts)), why=how, before=old)
        return False
    box["f"] = -1
    o["track"] = [box]; o["box_src"] = "fit"
    # fit_q against the merged masks (remapped later; members still carry their own ids in INST)
    q = []
    for m in member_ids:
        v = C.fit_q(box, m, sorted(C.per.get(m, {})))
        if v is not None: q.append((v, len(C.per.get(m, {}))))
    fq = round(sum(a * b for a, b in q) / max(1, sum(b for _, b in q)), 3) if q else None
    o["fit_q"] = fq; o["n_fit_pts"] = int(len(pts))
    if isinstance(o.get("fit"), dict):
        o["fit"] = dict(o["fit"]); o["fit"]["n_pts"] = int(len(pts)); o["fit"]["src_tc_v17"] = how
    prov[oid][tag + "_refit"] = dict(ok=True, n_pts=int(len(pts)), method=how, fit_q=fq, n_frames=len(frames), before=old)
    return True


# ------------------------------------------------------------------ fix 1 + 5
def frame_dims(t):
    h, l, w, yaw, ax = AT.box_dims(t["size"], t["R"])
    return h, l, w, ax


def fix1(C, o, prov, counts):
    import numpy as np
    u = C.unit; oid = o["id"]
    tr = sorted(dyn_track(o), key=lambda t: t["f"])
    if len(tr) < 2: return
    f = np.array([t["f"] for t in tr]); Cn = np.array([t["center"] for t in tr], float)
    D = np.array([frame_dims(t) for t in tr], float)          # h, l, w, axis (clip units)
    h, l, w, ax = D[:, 0], D[:, 1], D[:, 2], D[:, 3]
    bz = Cn[:, 2] - h / 2
    why = defaultdict(list); rel = []
    for j, t in enumerate(tr):
        fi = int(t["f"]); st = C.per.get(oid, {}).get(fi)
        bad = []
        if st is None: bad.append("no_mask")
        else:
            if st["border"]: bad.append("border")
            if fi < C.nI:
                pb, trunc = C.proj_bbox(t, fi)
                if pb is None or trunc: bad.append("truncated")
                elif (st["bb"][1] - st["bb"][0] + 1) < 0.7 * (pb[3] - pb[1]): bad.append("occluded_short")
                if not bad and C.occluded(oid, fi) > 0.25: bad.append("occluded")
        for b in bad: why[b].append(fi)
        rel.append(not bad)
    rel = np.array(rel)
    idx = np.where(rel)[0]
    size_src = "reliable_frames"
    if len(idx) < 2:
        idx = np.arange(len(tr)); size_src = "all_frames_fallback(<2 reliable)"
    for _ in range(2):
        mh, ml, mw = np.median(h[idx]), np.median(l[idx]), np.median(w[idx])
        keep = idx[(np.abs(h[idx] / mh - 1) <= 0.25) & (np.abs(l[idx] / ml - 1) <= 0.25) & (np.abs(w[idx] / mw - 1) <= 0.25)]
        if len(keep) >= max(1, 0.3 * len(idx)): idx = keep
    out_f = sorted(set(int(x) for x in f[rel]) - set(int(x) for x in f[idx])) if size_src == "reliable_frames" else []
    H, L, Wd = float(np.median(h[idx])), float(np.median(l[idx])), float(np.median(w[idx]))
    L, Wd = max(L, Wd), min(L, Wd)
    # centre outliers (boxcheck_dyn rule)
    cam = np.array([C.c2w[min(int(x), C.nI - 1)][:3, 3] for x in f]) if C.nI else Cn
    dist = np.linalg.norm(Cn - cam, axis=1) * u
    diag = math.sqrt(L ** 2 + Wd ** 2 + H ** 2) * u
    B = np.c_[Cn[:, :2], bz]
    rep_c = []
    if len(tr) >= 3:
        path = AT.medfilt(B, 5)
        jit = np.linalg.norm(B - path, axis=1) * u
        tol = np.maximum(np.maximum(0.3, 0.01 * dist), 0.25 * diag)
        outl = jit > 3 * tol
        if outl.any() and (~outl).sum() >= 2:
            good = np.where(~outl)[0]
            for k in range(3):
                B[outl, k] = np.interp(f[outl], f[good], B[good, k])
            rep_c = [int(x) for x in f[outl]]
    # axis outliers for non-vehicles (vehicles: fix 5)
    rep_a = []; axn = ax.copy()
    if group(o) != "vehicle" and len(tr) >= 3:
        for j in range(len(tr)):
            win = ax[max(0, j - 2):j + 3]; am = axial_median(win)
            if abs(math.degrees(wrap(ax[j] - am, math.pi))) > 45:
                axn[j] = am; rep_a.append(int(f[j]))
    for j, t in enumerate(tr):
        t["center"] = [float(B[j, 0]), float(B[j, 1]), float(B[j, 2] + H / 2)]
        t["size"] = [L, Wd, H]; t["R"] = Rz(float(axn[j]))
    o["track"] = tr + [t for t in (o.get("track") or []) if t.get("f", -1) < 0]
    o["size_fixed_tc_v17"] = [round(L * u, 4), round(Wd * u, 4), round(H * u, 4)]
    prov[oid]["fix1"] = dict(size_lwh=[round(L, 4), round(Wd, 4), round(H, 4)], size_lwh_m=o["size_fixed_tc_v17"], size_src=size_src,
                             n_frames=len(tr), n_size_frames=int(len(idx)),
                             dropped={k: v for k, v in why.items()}, dropped_outlier=out_f,
                             h_cv_before=round(float(h.std() / max(h.mean(), 1e-9)), 3) if len(h) >= 3 else None,
                             centres_replaced=rep_c, axis_replaced=rep_a,
                             note="per-frame xy and ground contact kept; only outlier centres / axes replaced")
    counts["fix1_tracks"] += 1; counts["fix1_centres_replaced"] += len(rep_c); counts["fix1_axis_replaced"] += len(rep_a)


def rts_cv(t, z, Rk, q):
    """constant-velocity Kalman + RTS smoother. t (n,), z (n,d), Rk (n,) measurement variance, q accel spectral density."""
    import numpy as np
    n, d = z.shape; I = np.eye(d); Z = np.zeros((d, d))
    x = np.zeros((n, 2 * d)); Pm = np.zeros((n, 2 * d, 2 * d)); xp_ = np.zeros_like(x); Pp_ = np.zeros_like(Pm); Fs = []
    Hm = np.hstack([I, Z])
    xk = np.r_[z[0], np.zeros(d)]; Pk = np.diag([Rk[0]] * d + [1e4] * d)
    for k in range(n):
        if k == 0:
            xp, Pp, F = xk, Pk, np.eye(2 * d)
        else:
            dt = max(t[k] - t[k - 1], 1e-3)
            F = np.block([[I, dt * I], [Z, I]])
            Q = q * np.block([[dt ** 3 / 3 * I, dt ** 2 / 2 * I], [dt ** 2 / 2 * I, dt * I]])
            xp = F @ x[k - 1]; Pp = F @ Pm[k - 1] @ F.T + Q
        S = Hm @ Pp @ Hm.T + Rk[k] * I; K = Pp @ Hm.T @ np.linalg.inv(S)
        x[k] = xp + K @ (z[k] - Hm @ xp); Pm[k] = (np.eye(2 * d) - K @ Hm) @ Pp
        xp_[k] = xp; Pp_[k] = Pp; Fs.append(F)
    xs = x.copy(); Ps = Pm.copy()
    for k in range(n - 2, -1, -1):
        F = Fs[k + 1]; A = Pm[k] @ F.T @ np.linalg.pinv(Pp_[k + 1])
        xs[k] = x[k] + A @ (xs[k + 1] - xp_[k + 1]); Ps[k] = Pm[k] + A @ (Ps[k + 1] - Pp_[k + 1]) @ A.T
    return xs[:, :d]


def fix5(C, o, prov, counts, person=False):
    import numpy as np
    u = C.unit; tr = sorted(dyn_track(o), key=lambda t: t["f"])
    if len(tr) < 4: return
    f = np.array([t["f"] for t in tr], float)
    dt = 1.0 / C.fps if C.fps else 1.0
    tt = f * dt
    Cn = np.array([t["center"] for t in tr], float) * u
    L, W_, H = [float(x) * u for x in tr[0]["size"]]
    cam = np.array([C.c2w[min(int(x), C.nI - 1)][:3, 3] for x in f]) * u
    dist = np.linalg.norm(Cn - cam, axis=1)
    tol = np.maximum(np.maximum(0.3, 0.01 * dist), 0.1 * max(L, W_))
    sa = (1.5 if person else 3.0) if C.fps else 0.3   # accel sigma (m/s^2); no fps -> per-frame units
    Rk = tol ** 2
    xs = rts_cv(tt, Cn[:, :2], Rk, sa ** 2)
    r = np.linalg.norm(Cn[:, :2] - xs, axis=1); sig = 1.4826 * float(np.median(r))
    outl = r > np.maximum(3 * sig, 2 * tol)
    if outl.any() and (~outl).sum() >= 3:
        R2 = Rk.copy(); R2[outl] = 1e8
        xs = rts_cv(tt, Cn[:, :2], R2, sa ** 2)
    oa = np.zeros(len(tr), bool); ys = None
    if not person:
        # axis (mod pi): doubled angle, unwrap, 1-D CV smoother (person axes are handled in fix 1)
        ax = np.array([frame_dims(t)[3] for t in tr]); a2 = np.unwrap(2 * ax)
        loc = np.array([axial_median(ax[max(0, j - 2):j + 3]) for j in range(len(ax))])
        e = np.abs(wrap(2 * ax - 2 * loc, 2 * math.pi))                    # doubled-angle residual vs local axial median
        sg = max(1.4826 * float(np.median(e)), 2 * math.radians(10))      # per-track axis noise (doubled angle)
        qa = (2 * math.radians(20 if C.fps else 5)) ** 2
        ys = rts_cv(tt, a2[:, None], np.full(len(tr), sg ** 2), qa)[:, 0]
        thr_a = max(math.radians(30), 1.5 * sg)                           # 3 sigma in single-angle units
        oa = (np.abs(wrap(a2 - ys, 2 * math.pi)) / 2 > thr_a) & (np.abs(wrap(ax - loc, math.pi)) > math.radians(30))
        if oa.any() and (~oa).sum() >= 3:
            ys = rts_cv(tt, a2[:, None], np.where(oa, 1e8, sg ** 2), qa)[:, 0]
        else:
            oa[:] = False
    rep_c, rep_a = [], []
    for j, t in enumerate(tr):
        if outl[j]:
            t["center"] = [float(xs[j, 0] / u), float(xs[j, 1] / u), t["center"][2]]; rep_c.append(int(f[j]))
        if oa[j]:
            t["R"] = Rz(float(ys[j] / 2)); rep_a.append(int(f[j]))
    o["track"] = tr + [t for t in (o.get("track") or []) if t.get("f", -1) < 0]
    prov[o["id"]]["fix5"] = dict(method=("CV-RTS on xy (accel sigma %.1f%s)" + ("" if person else " + CV-RTS on unwrapped 2*axis") + "; outliers only") % (sa, " m/s^2" if C.fps else " m/frame^2"),
                                 sigma_mad_m=round(sig, 3), centres_replaced=rep_c, axis_replaced=rep_a)
    counts["fix5_tracks"] += 1; counts["fix5_centres_replaced"] += len(rep_c); counts["fix5_axis_replaced"] += len(rep_a)


# ------------------------------------------------------------------ per clip
def passthrough(d, ds, why):
    objs = jload(f"{d}/objects.json")
    jdump(objs, f"{d}/objects_tc_v17.json")
    meta = dict(version=VERSION, created=(time.strftime("%Y-%m-%d %H:%M") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), input_objects="objects.json", input_inst="inst",
                inst_layer="inst", id_map={}, counts={}, unchanged=True, why=why)
    jdump(meta, f"{d}/tc_v17_meta.json")
    return dict(clip=os.path.basename(d), ds=ds, unchanged=True)


def do_clip(d, ds, input_mode="auto", write=True):
    import numpy as np, copy
    t0 = time.time()
    if ds in ("ca1m", "scannetpp"):
        return passthrough(d, ds, "all boxes / instances are GT: nothing fitted to fix")
    objs0 = jload(f"{d}/objects.json")
    if isinstance(objs0, dict): objs0 = objs0.get("objects", [])
    needs = any(src(o, ds) != "gt" for o in objs0)
    if not needs and not os.path.exists(f"{d}/objects_sam3v_tc_v17.json"):
        return passthrough(d, ds, "no non-GT objects")
    C = Clip(d, ds, input_mode)
    if not C.ok:
        return passthrough(d, ds, "no inst maps")
    prov = defaultdict(dict); counts = Counter()
    # fix 4
    to_static = fix4(C, prov, counts)
    # fix 2
    links = find_fragments(C)
    counts["fix2_links"] = len(links)
    id_map, drop = merge_objects(C, links, prov, counts)
    groups = defaultdict(list)
    for m, r in id_map.items(): groups[r].append(m)
    for r in list(groups): groups[r] = sorted([r] + groups[r])
    for oid in to_static:
        if oid in drop: continue
        if oid not in groups: refit_static(C, oid, [oid], prov, "fix4")
    for r, mem in groups.items():
        refit_static(C, r, mem, prov, "fix2")
    # fix 1 / 5
    for o in C.objs:
        if o["id"] in drop: continue
        g = group(o)
        if g == "static_obj" or src(o, ds) == "gt" or o.get("static") is True and len(dyn_track(o)) < 2: continue
        if o.get("box_src") not in FIT_DYN or len(dyn_track(o)) < 2: continue
        fix1(C, o, prov, counts)
        if g == "vehicle": fix5(C, o, prov, counts)
        elif g == "person": fix5(C, o, prov, counts, person=True)   # same outlier-only RTS on xy (accel sigma 1.5 m/s^2), no axis part
    out = []
    for o in C.objs:
        if o["id"] in drop: continue
        if o["id"] in prov:
            old = o.get("tc_v17") or {}          # keep fix-3 provenance from the sam3v layer
            merged = {**{k: v for k, v in old.items() if k != "fixes"}, **prov[o["id"]]}
            o["tc_v17"] = dict(fixes=sorted(set(old.get("fixes", [])) | set(prov[o["id"]].keys())), **merged)
        out.append(o)
    inst_layer = C.src_inst
    if write:
        if id_map:
            import cv2
            from PIL import Image
            od = f"{d}/inst_tc_v17"; os.makedirs(od, exist_ok=True)
            lut = np.arange(65536, dtype=np.uint16)
            for a, b in id_map.items(): lut[a] = b
            for fn in C.inst_files:
                a = np.array(Image.open(f"{d}/{C.src_inst}/{fn}"))
                cv2.imwrite(f"{od}/{fn}", lut[a])
            inst_layer = "inst_tc_v17"
        jdump(out, f"{d}/objects_tc_v17.json")
        meta = dict(version=VERSION, created=(time.strftime("%Y-%m-%d %H:%M") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), input_objects=C.src_obj, input_inst=C.src_inst,
                    inst_layer=inst_layer, id_map={str(k): v for k, v in sorted(id_map.items())}, counts=dict(counts),
                    fix_order="4 (dyn flags) -> 2 (static fragments + refit) -> 1 (fixed size) -> 5 (vehicle RTS)",
                    code="code/labelpack/tc_v17/tc_v17_cpu.py", sec=round(time.time() - t0, 1),
                    pose_drift_suspect=bool(getattr(C, "drift", None)), **({"pose_drift": C.drift} if getattr(C, "drift", None) else {}))
        jdump(meta, f"{d}/tc_v17_meta.json")
    return dict(clip=os.path.basename(d), ds=ds, counts=dict(counts), n_id_map=len(id_map), sec=round(time.time() - t0, 1))


def all_clips(ds):
    D = f"{LB}/{ds}"
    cs = sorted(c for c in glob.glob(f"{D}/*") if not os.path.basename(c).startswith("_") and os.path.exists(f"{c}/objects.json")
                and os.path.exists(f"{c}/cameras.json") and os.path.exists(f"{c}/meta.json"))
    if ds == "ca1m":
        cs += sorted(c for c in glob.glob(f"{D}/_gold/*") if os.path.exists(f"{c}/objects.json") and os.path.exists(f"{c}/cameras.json"))
    return cs


def _job(j):
    d, ds, mode = j
    try:
        return do_clip(d, ds, mode)
    except Exception as e:
        return dict(clip=os.path.basename(d), ds=ds, err=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])


def cmd_run(a):
    from multiprocessing import Pool
    jobs = []
    if a.clips:
        for line in open(a.clips):
            x = line.split()
            if len(x) >= 2: jobs.append((x[1], x[0], a.input))
    else:
        for ds in a.ds.split(","):
            jobs += [(c, ds, a.input) for c in all_clips(ds)]
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        jobs = [j for k, j in enumerate(jobs) if k % n == i]
    # heavy clips first
    w = {"oxspires": 5, "waymo": 3, "nuscenes": 3, "dronescapes": 4, "spatialvid": 1, "dl3dv": 1, "ca1m": 0, "scannetpp": 0}
    jobs.sort(key=lambda j: -w.get(j[1], 1))
    print(len(jobs), "clips", time.strftime("%H:%M:%S"), flush=True)
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    res = []; t0 = time.time()
    with Pool(a.workers, maxtasksperchild=50) as pool, open(a.log, "a") as lf:
        for k, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1)):
            res.append(r); lf.write(json.dumps(r) + "\n"); lf.flush()
            if k % 200 == 0 or "err" in r:
                print(f"{k + 1}/{len(jobs)} {r.get('ds')} {r.get('clip')} {r.get('sec')} {r.get('err', '')} {time.time() - t0:.0f}s", flush=True)
    print("done", len(res), "errors", sum("err" in r for r in res), time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "one"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--ds", default=",".join(DATASETS))
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--shard", default="")
    ap.add_argument("--clips", default="")
    ap.add_argument("--input", default="auto")
    ap.add_argument("--log", default=f"{LB}/_tc_v17/logs/run_cpu.jsonl")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.cmd == "one":
        d = a.path.rstrip("/"); ds = d.split("/labels/")[1].split("/")[0]
        r = do_clip(d, ds, a.input, write=not a.dry)
        print(json.dumps(r, indent=1))
    else:
        cmd_run(a)
