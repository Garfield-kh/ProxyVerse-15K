#!/usr/bin/env python
"""obj_alarm.py (ds_loop v4): TREE / POLE alarms for scene.json, judged against the sensor evidence and the photo seg.
  python obj_alarm.py [scene.json] [--brief]
Output: one line per alarm
  ALARM <CODE> <object id | scene> | <reason> | <value>      (+ "[ack: <why>]" when alarm_ack.json in cwd acknowledges it)
and the last line is always
  ALARMS total N acknowledged A UNRESOLVED U
Acknowledge an alarm you checked against the photos and decided to keep: add {"CODE:id": "reason"} to ./alarm_ack.json.
Codes (tree instances are counted exactly like the referee obj_cmp: tree-like boxes clustered by centre <= 1.5 m, top >= 3 m,
within 50 m of the camera path):
  TREE_COUNT   too many tree instances for the vegetation the LiDAR/photo shows (canopy-height-model tree tops)
  TREE_SPLIT   one canopy split into several tree instances (crowns overlap / centres too close, no dip in the canopy between)
  TREE_FLOAT   lowest point of a tree (with its trunk / parent / children) > 1 m above the ground under it
  TREE_PANCAKE crown much wider than tall;  TREE_COLUMN crown much taller than wide (palms / conifers exempt)
  TREE_ROAD    tree centre inside the carriageway (ad_ref road surfaces), > 0.5 m from the edge
  TREE_HUGE    one crown wider than 15 m
  POLE_DUP     two shafts < 1 m apart
  POLE_ARM     lamp arm / head / mast arm the photo does not show (pole/light/sign pixels at its projection are rare)
It is a locator: look at the frames before changing geometry; acknowledge the alarms that the photos contradict."""
import json, os, re, sys, glob, time
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage

T0 = time.time()
# ---------------- regexes (same as the referee obj_cmp) ----------------
POLE_RE = re.compile(r"pole|lamp|luminaire|light|signal|fixture|beam|arm|column|post|housing|sign", re.I)
TREE_RE = re.compile(r"(?<!s)tree|palm|vegetation|crown|trunk|branch|foliage|canopy_tree", re.I)
NOT_TREE = re.compile(r"shrub|hedge|bush|grass", re.I)
SKIP_RE = re.compile(r"person|human|pedestrian|car|vehicle|truck|bus|bicycle|motorcycle|trailer|rider|cone|barrier", re.I)
NARROW_OK = re.compile(r"palm|conifer|pine|cypress|fir|spruce|poplar|column", re.I)
ARM_RE = re.compile(r"beam|arm|fixture|lamp ?head|luminaire|signal ?head|mast|boom|bracket|outrigger|head", re.I)
TRUNK_RE = re.compile(r"trunk", re.I)
R_NEAR = 50.0

# ---------------- thresholds (calibrated on the opt split, see r4/obj_alarm_calib.md) ----------------
P = dict(
    count_ratio=2.0, count_add=6,          # TREE_COUNT: n > max(ratio * est, est + add)
    split_overlap=0.9, split_cdist=0.6, split_dip=1.5,
    float_dz=1.0,
    pancake_ratio=0.2, pancake_w=6.0, column_ratio=0.4, column_h=10.0, huge_w=18.0,
    road_in=0.5,
    dup_d=1.0,
    arm_maxd=40.0, arm_lo=0.15, arm_minpx=12, arm_nlow=2, arm_near_m=1.5, arm_near_lo=0.3,
    obj_range=60.0,                         # per-object alarms only within this distance of the camera path
)
SEV = ["TREE_COUNT", "TREE_SPLIT", "TREE_FLOAT", "TREE_ROAD", "POLE_ARM", "POLE_DUP", "TREE_PANCAKE", "TREE_COLUMN", "TREE_HUGE"]


def box_corners(b, n=2):
    c = np.array(b["center"], float); s = np.array(b["size"], float) / 2; R = np.array(b.get("R") or np.eye(3), float)
    g = np.linspace(-1, 1, n)
    X = np.array([[x, y, z] for x in g for y in g for z in g], float) * s
    return X @ R.T + c


def obj_pts(o):
    """referee obj_cmp geometry: static boxes (+ poly prism)"""
    out = []
    for b in o.get("boxes") or []:
        if b.get("frame", -1) not in (-1, None):
            continue
        out.append(box_corners(b))
    if o.get("poly") is not None and o.get("height") is not None:
        p = np.array(o["poly"], float)
        if p.ndim == 2 and p.shape[1] >= 3 and len(p):
            out.append(np.concatenate([p[:, :3], p[:, :3] + [0, 0, float(o["height"])]]))
    return np.concatenate(out) if out else None


def rend_boxes(o):
    """what the renderer draws: the parts if present, else the static boxes"""
    if o.get("parts"):
        return [p for p in o["parts"] if "center" in p and "size" in p]
    return [b for b in (o.get("boxes") or []) if b.get("frame", -1) in (-1, None)]


def crown_dims(o):
    """(crown width, crown height, crown bottom z, top z) as rendered: parts -> largest non-thin part;
    single tree box -> template crown = upper 60 % of the box"""
    bs = rend_boxes(o)
    if not bs:
        return None
    if o.get("parts"):
        cand = [b for b in bs if max(b["size"][:2]) > 0.8 or str(b.get("shape", "")) in ("ell", "sphere", "cone")]
        if not cand:
            return None
        b = max(cand, key=lambda b: float(np.prod(b["size"])))
        X = box_corners(b); w = float(max(X[:, :2].max(0) - X[:, :2].min(0))); h = float(np.ptp(X[:, 2]))
        return w, h, float(X[:, 2].min()), float(X[:, 2].max())
    X = np.concatenate([box_corners(b) for b in bs]); w = float(max(X[:, :2].max(0) - X[:, :2].min(0))); H = float(np.ptp(X[:, 2]))
    if TRUNK_RE.search(str(o.get("role", ""))):
        return None
    ch = 0.6 * H if H > 2.0 else H
    return w, ch, float(X[:, 2].max() - ch), float(X[:, 2].max())


def load_scene(fn):
    S = json.load(open(fn)); O = [o for o in S["objects"] if isinstance(o, dict)]
    cams = [np.array(f["c2w"], float)[:3, 3] for f in S.get("frames", []) if f.get("c2w")]
    if not cams and os.path.exists("cameras.json"):
        cams = [np.array(f["c2w"], float)[:3, 3] for f in json.load(open("cameras.json"))["frames"]]
    cams = np.array(cams) if cams else np.zeros((1, 3))
    items = []
    for o in O:
        cat = str(o.get("category", ""))
        if o.get("kind") == "dynamic" or SKIP_RE.search(cat):
            continue
        p = obj_pts(o)
        if p is None:
            continue
        items.append(dict(id=str(o.get("id")), cat=cat, kind=o.get("kind"), role=str(o.get("role") or ""),
                          parent=o.get("parent_id") or o.get("parent"), pts=p, lo=p.min(0), hi=p.max(0), o=o))
    return S, O, cams, items


def dist_path(xy, cams):
    xy = np.atleast_2d(xy)
    if len(xy) == 0:
        return np.zeros(0)
    return cKDTree(cams[::3, :2]).query(xy)[0]


def tree_instances(items):
    """referee obj_cmp.trees(): union-find on part centres <= 1.5 m, instance top >= 3 m"""
    parts = [it for it in items if TREE_RE.search(it["cat"]) and not NOT_TREE.search(it["cat"])
             and max(it["hi"][:2] - it["lo"][:2]) <= 15.0 and it["hi"][2] >= 1.0]
    n = len(parts); par = list(range(n))
    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    if n:
        C = np.array([(p["lo"][:2] + p["hi"][:2]) / 2 for p in parts]); tr = cKDTree(C)
        for i, j in tr.query_pairs(1.5 + 1e-9):
            par[f(i)] = f(j)
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(parts[i])
    inst = []
    for g in groups.values():
        lo = np.min([p["lo"] for p in g], 0); hi = np.max([p["hi"] for p in g], 0)
        if hi[2] < 3.0:
            continue
        low = min(g, key=lambda p: p["lo"][2])
        inst.append(dict(xy=(low["lo"][:2] + low["hi"][:2]) / 2, z0=float(lo[2]), top=float(hi[2]), lo=lo, hi=hi,
                         crown=float(max(hi[:2] - lo[:2])), ids=[p["id"] for p in g], cats=sorted({p["cat"] for p in g})))
    return inst


# ---------------- evidence: ground, vegetation canopy height model ----------------
class Ground:
    def __init__(self):
        self.ok = False
        try:
            G = np.load("ad_ref/ground.npz")["G"].astype(np.float64)
        except Exception:
            return
        if len(G) < 10:
            return
        self.cell = 2.0
        k = np.floor(G[:, :2] / self.cell).astype(np.int64)
        u, inv = np.unique(k, axis=0, return_inverse=True); inv = inv.ravel()
        o = np.argsort(inv, kind="stable"); zs = G[o, 2]; cuts = np.r_[0, np.cumsum(np.bincount(inv))]
        z = np.array([np.median(zs[cuts[i]:cuts[i + 1]]) for i in range(len(u))])
        self.cxy = (u + 0.5) * self.cell; self.cz = z; self.tr = cKDTree(self.cxy); self.ok = True

    def z(self, xy, maxd=12.0):
        """ground height under xy (nan when no ground within maxd)"""
        xy = np.atleast_2d(np.asarray(xy, float))
        if not self.ok:
            return np.full(len(xy), np.nan)
        d, i = self.tr.query(xy, k=4)
        w = 1.0 / (d + 0.5); z = (self.cz[i] * w).sum(1) / w.sum(1)
        z[d[:, 0] > maxd] = np.nan
        return z


class Canopy:
    """1 m canopy height model of the vegetation points (photo-seg-labelled static points + Waymo LiDAR seg 15)."""
    cell = 1.0

    def __init__(self, ground, cams):
        self.ok = False; V = []
        try:
            z = np.load("newlabels/points_static_sem.npz"); V.append(z["xyz"][z["sem"] == 8])
        except Exception:
            pass
        try:
            z = np.load("newlabels/points.npz")
            if "lidar_seg" in z.files:
                m = z["lidar_seg"] == 15
                if m.any():
                    V.append(z["P"][m])
        except Exception:
            pass
        V = np.concatenate(V).astype(np.float64) if V else np.zeros((0, 3))
        if len(V) and ground.ok:
            V = V[dist_path(V[:, :2], cams) <= R_NEAR + 15]
            h = V[:, 2] - ground.z(V[:, :2], maxd=15.0)
            m = np.isfinite(h) & (h > 2.0) & (h < 40.0); V = V[m]; h = h[m]
        else:
            V = np.zeros((0, 3)); h = np.zeros(0)
        self.V, self.h = V, h
        if len(V) < 30:
            return
        self.org = V[:, :2].min(0) - 5; k = np.floor((V[:, :2] - self.org) / self.cell).astype(int)
        shp = k.max(0) + 6; self.chm = np.zeros(shp); self.cnt = np.zeros(shp)
        np.maximum.at(self.chm, (k[:, 0], k[:, 1]), h); np.add.at(self.cnt, (k[:, 0], k[:, 1]), 1)
        # close 1-cell holes of the sparse scan, light smoothing
        cl = ndimage.grey_closing(self.chm, size=3)
        self.chm_s = ndimage.gaussian_filter(cl, 0.7)
        self.ok = True

    def at(self, xy):
        xy = np.atleast_2d(xy)
        if not self.ok:
            return np.full(len(xy), np.nan)
        k = np.floor((xy - self.org) / self.cell).astype(int)
        ok = (k[:, 0] >= 0) & (k[:, 1] >= 0) & (k[:, 0] < self.chm.shape[0]) & (k[:, 1] < self.chm.shape[1])
        out = np.zeros(len(xy)); out[ok] = self.chm_s[k[ok, 0], k[ok, 1]]
        return out

    def tops(self, cams, hmin=3.0, minpts=8):
        """tree tops: local maxima of the smoothed CHM, non-max suppression with a height-adaptive radius,
        tops of the same crown (no dip in between) merged"""
        if not self.ok:
            return []
        C = self.chm_s; mx = ndimage.maximum_filter(C, size=3)
        ii, jj = np.nonzero((C >= mx - 1e-9) & (C >= hmin))
        if not len(ii):
            return []
        sup = ndimage.uniform_filter(self.cnt, size=5) * 25
        keep = sup[ii, jj] >= minpts; ii, jj = ii[keep], jj[keep]
        hs = C[ii, jj]; o = np.argsort(-hs); xy = (np.c_[ii, jj] + 0.5) * self.cell + self.org
        acc = []
        for t in o:
            r = float(np.clip(1.5 + 0.12 * hs[t], 2.0, 4.5))
            if any(np.hypot(*(xy[t] - xy[a])) < r for a in acc):
                continue
            acc.append(t)
        tops = [(xy[t], float(hs[t])) for t in acc]
        tops = [t for t, d in zip(tops, dist_path(np.array([t[0] for t in tops]), cams)) if d <= R_NEAR] if tops else []
        # merge tops of one crown: canopy along the segment never drops more than dip
        n = len(tops); par = list(range(n))
        def f(i):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i
        if n > 1 and EST_DIP is not None:
            X = np.array([t[0] for t in tops]); tr = cKDTree(X)
            for i, j in tr.query_pairs(7.0):
                if self.same_crown(tops[i], tops[j], dip=EST_DIP):
                    par[f(i)] = f(j)
        return [tops[i] for i in range(n) if f(i) == i] if n else []

    def same_crown(self, a, b, dip):
        s = np.linspace(0, 1, 15)[:, None]; seg = a[0][None] * (1 - s) + b[0][None] * s
        prof = self.at(seg); lo = min(a[1], b[1])
        return bool(prof.min() >= lo - dip)


EST_DIP = 0.5    # opt calibration: tops 7 m apart whose canopy never drops > 0.5 m between are one crown (gold/est median 0.88, r 0.83)


# ---------------- photo seg (POLE_ARM) ----------------
class Photo:
    def __init__(self):
        self.ok = os.path.exists("cameras.json")
        if not self.ok:
            return
        import cv2
        self.cv2 = cv2
        C = json.load(open("cameras.json")); self.W, self.H = C["width"], C["height"]
        self.FR = {c["frame"]: c for c in C["frames"]}
        segf = {int(os.path.basename(p)[:-4]) for p in glob.glob("newlabels/labels/seg/*.png")}
        keyf = sorted(int(re.findall(r"(\d+)", os.path.basename(p))[-1]) for p in glob.glob("frames/*.jpg"))
        fr = sorted(f for f in self.FR if f in segf)
        self.frames = sorted(set(fr[::3]) | {f for f in keyf if f in segf})
        self._s, self._d = {}, {}
        self.Minv = {f: np.linalg.inv(np.array(self.FR[f]["c2w"], float)) for f in self.frames}
        self.dark = False
        try:
            import cv2 as _c
            ims = [_c.imread(p, _c.IMREAD_GRAYSCALE) for p in sorted(glob.glob("frames/*.jpg"))[::4]]
            ims = [im for im in ims if im is not None]
            self.dark = bool(ims) and float(np.mean([im.mean() for im in ims])) < 60
        except Exception:
            pass
        self.pos = np.array([np.array(self.FR[f]["c2w"], float)[:3, 3] for f in self.frames]) if self.frames else np.zeros((0, 3))

    def seg(self, f):
        if f not in self._s:
            s = self.cv2.imread(f"newlabels/labels/seg/{f:05d}.png", self.cv2.IMREAD_UNCHANGED)
            if s is not None:
                raw = np.isin(s, (5, 6, 7)).astype(np.uint8)
                pm = self.cv2.dilate(raw, np.ones((5, 5), np.uint8))   # 2 px tolerance for thin arms / pose error
                dt = self.cv2.distanceTransform((1 - raw).astype(np.uint8), self.cv2.DIST_L2, 3)   # px to the nearest pole/light/sign pixel
                self._s[f] = (s, pm, dt)
            else:
                self._s[f] = None
        return self._s[f]

    def depth(self, f):
        if f not in self._d:
            fn = f"newlabels/labels/depth/{f:05d}.png"
            d = self.cv2.imread(fn, self.cv2.IMREAD_UNCHANGED) if os.path.exists(fn) else None
            self._d[f] = None if d is None else d.astype(np.float32) * 0.004
        return self._d[f]

    def support(self, X, maxd):
        """per frame: fraction of the object's projected pixels (not occluded by nearer stuff) labelled pole/light/sign"""
        out = []
        c = X.mean(0)
        for f, pos in zip(self.frames, self.pos):
            dc = np.linalg.norm(pos - c)
            if dc > maxd or dc < 2.0:
                continue
            M = self.Minv[f]; Xc = X @ M[:3, :3].T + M[:3, 3]
            if (Xc[:, 2] < 1.0).mean() > 0.2:
                continue
            Xc = Xc[Xc[:, 2] >= 1.0]
            sd = self.seg(f)
            if sd is None:
                continue
            s, pm, dt = sd; h, w = s.shape
            K = np.array(self.FR[f]["K"], float) * [[w / self.W], [h / self.H], [1]]
            uv = Xc @ K.T; u = uv[:, 0] / uv[:, 2]; v = uv[:, 1] / uv[:, 2]
            ins = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            if ins.mean() < 0.5:
                continue
            ui, vi, zc = u[ins].astype(int), v[ins].astype(int), Xc[ins, 2]
            D = self.depth(f)
            if D is not None:
                dh, dw = D.shape; dd = D[(vi * dh // h).clip(0, dh - 1), (ui * dw // w).clip(0, dw - 1)]
                vis = (dd <= 0) | (dd > zc * 0.85) | (s[vi, ui] == 10)
                ui, vi = ui[vis], vi[vis]
            pix = np.unique(vi * w + ui)
            if len(pix) < P["arm_minpx"]:
                continue
            sup = float(pm.ravel()[pix].mean()); sky = float((s.ravel()[pix] == 10).mean())
            rad = float(np.clip(P["arm_near_m"] * K[0, 0] / max(float(np.median(zc)), 1.0), 4, 40))   # neighbourhood ~arm_near_m metres
            near = float((dt.ravel()[pix] <= rad).mean())
            out.append((f, sup, sky, len(pix), round(float(dc), 1), near))
        return out


def sample_box(b, step=0.15):
    c = np.array(b["center"], float); s = np.array(b["size"], float); R = np.array(b.get("R") or np.eye(3), float)
    ax = [np.linspace(-0.5, 0.5, max(2, int(np.ceil(si / step)) + 1)) * si for si in s]
    X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    return X @ R.T + c


def in_poly(q, poly):
    x, y = q[:, 0], q[:, 1]; ins = np.zeros(len(q), bool); n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        c = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-12) + x1)
        ins ^= c
    return ins


# ---------------- checks ----------------
def run(fn):
    S, O, cams, items = load_scene(fn)
    byid = {str(o.get("id")): o for o in O}
    kids = {}
    for o in O:
        p = o.get("parent_id") or o.get("parent")
        if p is not None:
            kids.setdefault(str(p), []).append(o)
    G = Ground(); A = []   # (code, id, reason, value, sortkey, hint)
    info = {}

    # ---- tree instances & count ----
    inst = tree_instances(items)
    if inst:
        d = dist_path(np.array([q["xy"] for q in inst]), cams)
        for q, dd in zip(inst, d):
            q["dpath"] = float(dd)
    near = [q for q in inst if q["dpath"] <= R_NEAR]
    CH = Canopy(G, cams); tops = CH.tops(cams)
    est = len(tops); n = len(near)
    info.update(n_trees=n, est_trees=est, n_veg_pts=len(CH.V))
    lim = max(P["count_ratio"] * est, est + P["count_add"])
    if n > lim:
        A.append(("TREE_COUNT", "scene", f"{n} tree instances within 50 m of the path but the LiDAR/photo canopy shows about {est} tree tops "
                  f"(limit {lim:.0f}); merge split crowns and delete trees without vegetation points", f"n={n} est={est} ratio={n / max(est, 1):.1f}",
                  n / max(est, 1), "merge the TREE_SPLIT groups first; one tree per canopy top / trunk"))

    # ---- TREE_SPLIT ----
    nn = len(near)
    if nn > 1:
        X = np.array([q["xy"] for q in near]); tr = cKDTree(X); par = list(range(nn))
        def f(i):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i
        why = {}
        for i, j in tr.query_pairs(12.0):
            a, b = near[i], near[j]
            lo = np.maximum(a["lo"][:2], b["lo"][:2]); hi = np.minimum(a["hi"][:2], b["hi"][:2])
            inter = float(np.prod(np.clip(hi - lo, 0, None)))
            ar = lambda q: max(float(np.prod(q["hi"][:2] - q["lo"][:2])), 0.25)
            ov = inter / min(ar(a), ar(b)); dc = float(np.hypot(*(a["xy"] - b["xy"]))); rr = max(a["crown"], b["crown"], 0.6) / 2
            if not (ov >= P["split_overlap"] or dc < P["split_cdist"] * rr):
                continue
            # canopy evidence between the two: dip below the lower crown top?
            ta = (a["xy"], a["top"] - float(G.z(a["xy"])[0])); tb = (b["xy"], b["top"] - float(G.z(b["xy"])[0]))
            if CH.ok and np.isfinite(ta[1]) and np.isfinite(tb[1]):
                s = np.linspace(0, 1, 11)[:, None]; prof = CH.at(a["xy"][None] * (1 - s) + b["xy"][None] * s)
                if prof.max() < 2.0:
                    if ov < 0.9:
                        continue          # no canopy points there: only flag near-duplicates
                    dip = 0.0
                else:
                    dip = float(max(0.0, min(prof[0], prof[-1]) - prof[1:-1].min()))
                    if dip > P["split_dip"]:
                        continue
            else:
                if ov < 0.9:
                    continue
                dip = float("nan")
            par[f(i)] = f(j); why[(i, j)] = (ov, dc, dip)
        grp = {}
        for i in range(nn):
            grp.setdefault(f(i), []).append(i)
        for g in grp.values():
            if len(g) < 2:
                continue
            ws = [v for (i, j), v in why.items() if i in g or j in g]
            ids = [near[i]["ids"][0] for i in g]
            mo = max(w[0] for w in ws); md = min(w[1] for w in ws)
            A.append(("TREE_SPLIT", "+".join(ids[:8]) + ("+..." if len(ids) > 8 else ""),
                      f"{len(g)} tree instances share one canopy (crowns overlap {mo:.0%}, centres {md:.1f} m apart, no canopy dip between): "
                      f"merge into one tree", f"n={len(g)} overlap={mo:.2f} dmin={md:.1f}m", len(g) + mo,
                      "keep the instance on the trunk / highest LiDAR crown top, delete the others or merge their crown extent"))

    # ---- per tree object group: FLOAT / PANCAKE / COLUMN / ROAD / HUGE ----
    def is_tree(o):
        c = str(o.get("category", ""))
        return bool(TREE_RE.search(c)) and not NOT_TREE.search(c) and o.get("kind") != "dynamic"
    def is_trunk(o):
        return bool(TRUNK_RE.search(str(o.get("role", "")) + " " + str(o.get("category", "")))) or \
            (POLE_RE.search(str(o.get("category", ""))) is not None)
    roots = {}
    for o in O:
        if not is_tree(o) and not TRUNK_RE.search(str(o.get("role", ""))):
            continue
        r = o
        seen = set()
        while (r.get("parent_id") or r.get("parent")) and str(r.get("parent_id") or r.get("parent")) in byid and id(r) not in seen:
            seen.add(id(r)); r = byid[str(r.get("parent_id") or r.get("parent"))]
        roots.setdefault(str(r.get("id")), set()).add(str(o.get("id")))
    for rid, mem in roots.items():
        mem = set(mem) | {rid} | {str(k.get("id")) for k in kids.get(rid, [])}
        objs = [byid[m] for m in mem if m in byid]
        trees = [o for o in objs if is_tree(o)]
        if not trees:
            continue
        geo = [np.concatenate([box_corners(b) for b in rend_boxes(o)]) for o in objs if rend_boxes(o)]
        if not geo:
            continue
        Xg = np.concatenate(geo); lo, hi = Xg.min(0), Xg.max(0)
        tgeo = np.concatenate([np.concatenate([box_corners(b) for b in rend_boxes(o)]) for o in trees if rend_boxes(o)] or [Xg])
        xy = (tgeo[:, :2].min(0) + tgeo[:, :2].max(0)) / 2
        if dist_path(xy, cams)[0] > P["obj_range"]:
            continue
        gz = float(G.z(xy)[0]); tid = str(trees[0].get("id")) if rid not in {str(t.get("id")) for t in trees} else rid
        cats = " ".join(sorted({str(o.get("category")) for o in trees} | {str(o.get("role")) for o in trees if o.get("role")}))
        if np.isfinite(gz) and hi[2] - gz >= 3.0 and lo[2] - gz > P["float_dz"]:
            A.append(("TREE_FLOAT", tid, f"lowest point of the tree (incl. trunk/children) is {lo[2] - gz:.1f} m above the ground below "
                      f"({cats}); extend the trunk to the ground or lower the tree", f"gap={lo[2] - gz:.1f}m", lo[2] - gz,
                      "add a role tree_trunk child from the ground to the crown bottom"))
        cd = [c for c in (crown_dims(o) for o in trees) if c is not None]
        if cd:
            cw, chh, cb, ct = max(cd, key=lambda c: c[0] * c[1])
            treeh = hi[2] - (gz if np.isfinite(gz) else lo[2])
            if treeh >= 3.0 and cw > P["pancake_w"] and chh < P["pancake_ratio"] * cw:
                A.append(("TREE_PANCAKE", tid, f"flat crown {cw:.1f} m wide x {chh:.1f} m tall as rendered ({cats}); "
                          f"real crowns are rarely < half as tall as wide - check the photo crown outline", f"w={cw:.1f} h={chh:.1f} ratio={chh / cw:.2f}",
                          cw / max(chh, 0.1), "raise the crown bottom/top to the photo outline or split a hedge-like row into a hedge"))
            if chh > P["column_h"] and cw < P["column_ratio"] * chh and not NARROW_OK.search(cats + " " + " ".join(str(o.get("id")) for o in trees)):
                A.append(("TREE_COLUMN", tid, f"column crown {cw:.1f} m wide x {chh:.1f} m tall, tree {treeh:.1f} m ({cats}); "
                          f"narrow crowns only for palms/conifers seen in the photo", f"w={cw:.1f} h={chh:.1f} ratio={cw / max(chh, .1):.2f}",
                          chh / max(cw, 0.1), "widen the crown to the LiDAR/photo extent or name it a conifer/palm if the photo shows one"))
            if cw > P["huge_w"]:
                A.append(("TREE_HUGE", tid, f"one crown {cw:.1f} m wide ({cats}): one tree per trunk", f"w={cw:.1f}", cw, "split per trunk"))

    # ---- TREE_ROAD (per referee instance, trunk xy) ----
    roads = []
    try:
        AD = json.load(open("ad_ref/adref.json"))
        for s in AD.get("surfaces", []):
            if str(s.get("cls", "")).startswith("road") and s.get("poly") and len(s["poly"]) >= 3:
                roads.append(np.array(s["poly"], float)[:, :2])
    except Exception:
        pass
    if roads and inst:
        Q = np.array([q["xy"] for q in inst]); r0 = P["road_in"]
        offs = np.array([[0, 0]] + [[r0 * np.cos(t), r0 * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)])
        insd = np.zeros((len(Q), len(offs)), bool)
        for poly in roads:
            for k, of in enumerate(offs):
                insd[:, k] |= in_poly(Q + of, poly)
        for q, row in zip(inst, insd):
            if row.all() and q["dpath"] <= P["obj_range"]:
                A.append(("TREE_ROAD", q["ids"][0], f"tree centre ({q['xy'][0]:.1f}, {q['xy'][1]:.1f}) is inside the carriageway, > {r0} m from its edge; "
                          f"move it to the verge / median it stands on or delete it", f"top={q['top']:.1f}m", 1.0, "check the photo: trees stand on sidewalks / medians"))

    # ---- poles ----
    pol = [it for it in items if it["kind"] != "stuff" and POLE_RE.search(it["cat"]) and not TREE_RE.search(it["cat"])
           and not TRUNK_RE.search(it["role"])]
    shafts = [it for it in pol if max(it["hi"][:2] - it["lo"][:2]) <= 1.0 and it["hi"][2] - it["lo"][2] >= 2.5
              and not ARM_RE.search(it["cat"] + " " + it["role"])]
    sh_xy = np.array([(it["lo"][:2] + it["hi"][:2]) / 2 for it in shafts]) if shafts else np.zeros((0, 2))
    if len(shafts) > 1:
        tr = cKDTree(sh_xy)
        for i, j in sorted(tr.query_pairs(P["dup_d"])):
            a, b = shafts[i], shafts[j]
            if str(a["parent"]) == b["id"] or str(b["parent"]) == a["id"]:
                continue
            if dist_path((sh_xy[i] + sh_xy[j]) / 2, cams)[0] > P["obj_range"]:
                continue
            dd = float(np.linalg.norm(sh_xy[i] - sh_xy[j]))
            A.append(("POLE_DUP", f"{a['id']}+{b['id']}", f"two shafts {dd:.2f} m apart ({a['cat']} h {a['hi'][2] - a['lo'][2]:.1f} m / {b['cat']} h "
                      f"{b['hi'][2] - b['lo'][2]:.1f} m): one real pole -> keep one, hang signs/lamps on it as children", f"d={dd:.2f}m", 1.0 - dd,
                      "delete the duplicate or merge it as a child"))

    # ---- POLE_ARM ----
    PH = Photo(); sid = {it["id"]: k for k, it in enumerate(shafts)}
    arms = []
    for it in pol:
        if it["id"] in sid and not ARM_RE.search(it["cat"] + " " + it["role"]):
            continue
        par_id = str(it["parent"]) if it["parent"] is not None else None
        is_arm = bool(ARM_RE.search(it["cat"] + " " + it["role"]))
        hang = par_id in sid and it["lo"][2] > 2.5
        if not (is_arm or hang) or it["lo"][2] < 2.0:
            continue
        if par_id in sid:
            k = sid[par_id]
        elif len(shafts):
            c = (it["lo"][:2] + it["hi"][:2]) / 2; dd = np.linalg.norm(sh_xy - c, axis=1); k = int(np.argmin(dd))
            if dd[k] > 4.0:
                k = None
        else:
            k = None
        if dist_path((it["lo"][:2] + it["hi"][:2]) / 2, cams)[0] > P["obj_range"]:
            continue
        arms.append((it, k))
    if PH.ok and PH.frames:
        for it, k in arms:
            X = np.concatenate([sample_box(b) for b in rend_boxes(it["o"])] or [it["pts"]])
            if k is not None:
                X = X[np.hypot(*(X[:, :2] - sh_xy[k]).T) > 0.35]       # drop the part overlapping the shaft
            if len(X) < 4:
                continue
            if len(X) > 400:
                X = X[np.random.default_rng(0).choice(len(X), 400, replace=False)]
            sup = PH.support(X, P["arm_maxd"])
            if not sup:
                continue
            low = [s for s in sup if s[1] < P["arm_lo"] and s[5] < P["arm_near_lo"]]
            med = float(np.median([s[1] for s in sup])); mnear = float(np.median([s[5] for s in sup]))
            if len(low) >= P["arm_nlow"] and len(low) >= 0.5 * len(sup) and med < P["arm_lo"] and mnear < P["arm_near_lo"]:
                pid = shafts[k]["id"] if k is not None else "?"
                fr = ",".join(str(s[0]) for s in sorted(low, key=lambda s: s[1])[:4])
                A.append(("POLE_ARM", it["id"], f"{it['cat']}{'/' + it['role'] if it['role'] else ''} on pole {pid}: photo shows pole/light/sign on only "
                          f"{med:.0%} of its projection in {len(low)}/{len(sup)} frames (<{P['arm_maxd']:.0f} m), sky {np.median([s[2] for s in sup]):.0%} "
                          f"and no pole/light/sign within ~{P['arm_near_m']:.1f} m of it ({mnear:.0%}) (e.g. frames {fr}); delete it, or move/reshape it onto the arm/head the photo shows"
                          + ("; NIGHT clip: seg unreliable, decide on the photos" if PH.dark else ""),
                          f"pole={pid} frames_low={len(low)}/{len(sup)} support={med:.2f} near={mnear:.2f}", 1.0 - med,
                          "look at the listed frames: a plain pole has no arm; a real arm is often higher / longer / on the other side than modelled"))
    info["n_shafts"] = len(shafts); info["n_arms_checked"] = len(arms)
    return A, info


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    brief = "--brief" in sys.argv
    fn = args[0] if args else "scene.json"
    A, info = run(fn)
    try:
        ack = json.load(open("alarm_ack.json")) if os.path.exists("alarm_ack.json") else {}
        if not isinstance(ack, dict):
            ack = {}
    except Exception:
        ack = {}
    A.sort(key=lambda a: (SEV.index(a[0]), -a[4]))
    lines = []; na = 0
    for code, oid, why, val, _, hint in A:
        k = f"{code}:{oid}"; s = f"ALARM {code} {oid} | {why} | {val}"
        if k in ack:
            s += f" [ack: {ack[k]}]"; na += 1
        lines.append((s, hint, k in ack))
    if not brief:
        from collections import Counter
        c = Counter(a[0] for a in A)
        print(f"obj_alarm {fn}: trees within 50 m {info['n_trees']} (canopy estimate {info['est_trees']}, {info['n_veg_pts']} vegetation pts), "
              f"shafts {info['n_shafts']}, arms checked {info['n_arms_checked']}, {time.time() - T0:.1f}s")
        print("counts: " + (", ".join(f"{k} {c[k]}" for k in SEV if c[k]) or "none"))
        for s, hint, _ in lines:
            print(s); print(f"    fix: {hint}")
    else:
        un = [l for l in lines if not l[2]] + [l for l in lines if l[2]]
        for s, _, _ in un[:40]:
            print(s)
    print(f"ALARMS total {len(A)} acknowledged {na} UNRESOLVED {len(A) - na}")


if __name__ == "__main__":
    main()
