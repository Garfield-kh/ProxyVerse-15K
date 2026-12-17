#!/usr/bin/env python
"""eave_check.py (ds_loop v4): NEAR-BUILDING HEIGHT from the PHOTO EAVE LINE (building/sky boundary) - what the laser cannot see.
The laser only reaches ~7-8 m up, so err_c / hole never see a roof that is too high or too low. This tool reads the photo
segmentation (newlabels/labels/seg: 2 building, 3 wall, 10 sky) + pseudo depth + cameras.json, and for every NEAR building / wall
(footprint <= 40 m from the camera path) compares the model roof line with the eave line the photos show.

  python eave_check.py audit [scene.json] [--brief] [--thr 1.5]   near buildings whose top differs from the photo eave line
  python eave_check.py ray F U V [--obj ID | --dist D]             world point + height above ground of pixel (U, V) of frame F
                                                                  on the facade of object ID (or at horizontal distance D)
  python eave_check.py show F ID [--scene S]                      per-column measurement of building ID in frame F

Method (audit): frames = key frames + every 2nd frame that has a depth label. For each near building / wall (>= 3 m tall) and
each footprint edge facing the camera (each column <= 65 deg off the facade normal, 3-90 m away), columns are sampled along the
edge (ends skipped). Each column = the image of the vertical line through that facade point, walked UP from 2.5 m above the base
twice, with the same depth band (facade depth -35 % .. +35 % + 6 m, so set-back upper parts count):
  PHOTO: enter the first building/wall pixel whose pseudo depth is in the band, follow the run up (gaps <= 3 px, <= 6 px without
         depth, then <= 6 boundary px of any depth) and look right above it:
           sky -> valid eave pixel | tree / pole / sign / building at another depth -> column invalid (occluded / something behind)
           run reaches the image top (or the eave is < 8 px from it) -> 'clipped' = lower bound only (BLD_LOW possible, never BLD_HIGH)
  MODEL: the same walk on a z-buffered render of all building / wall prisms (bridges / canopies / columns rendered as occluders)
         -> the object whose roof forms the model roof line in that column (stacked floors, piers, set-back parts handled) and
         its distance h. The column is credited to THAT object.
  diff = (tan elevation of the model roof - tan elevation of the photo eave) x h  = metres at that object's facade.
Per object: median of per-frame medians. An alarm needs >= 2 frames, >= 10 valid columns and column IQR <= 2 m (else INFO).
  BLD_HIGH  diff >  thr   (model roof above the photo eave line)        BLD_LOW  diff < -thr (photo eave above the model roof)
Calibration (30 opt clips, teacher gold vs DS R1B, thr 1.5): gold median diff +0.2 m; on R1B, alarms agree in sign with
(R1B roof - gold roof) in ~70 % of cases. Typically only 10-30 % of near buildings are measurable (trees, clipped tall buildings).
Acknowledge a checked alarm in ./alarm_ack.json: {"BLD_HIGH:<id>": "reason"}.
It is a LOCATOR (seg / depth are pseudo labels): look at the photo (./blk view, `show`) on 2 frames before changing a height.
Known limits: night clips (seg unreliable - the tool says so), facades hidden by trees, very oblique facades, roofs set back
> 6 m behind the facade (the photo eave is the front parapet), tall buildings leaving the image top (only BLD_LOW possible)."""
import json, os, sys, glob, re
import numpy as np, cv2

CAM = json.load(open("cameras.json")); W0, H0 = CAM["width"], CAM["height"]
FR = {c["frame"]: c for c in CAM["frames"]}
KEYF = sorted(int(re.findall(r"(\d+)", os.path.basename(p))[-1]) for p in glob.glob("frames/*.jpg")) or sorted(FR)[::12]
BLD_RE = re.compile(r"building|wall|facade|house|tower", re.I)
NOT_BLD = re.compile(r"fence|curb|barrier|guard|rail", re.I)
STRUCT_RE = re.compile(r"column|beam|canopy|billboard|shelter|bridge|overpass|viaduct|deck|awning", re.I)   # rendered as occluders only
BLDC = (2, 3); SKY = 10; OCC = {4: "fence", 5: "pole", 6: "light", 7: "sign", 8: "vegetation"}
NEAR = 40.0; START_Z = 2.5; DTOL = 0.35; GAP = 3; EXT = 6; MAXANG = 65.0; DMIN, DMAX = 3.0, 90.0
SB_BACK = 6.0; COSMAX = float(np.cos(np.radians(MAXANG)))
MIN_FR, MIN_COL = 2, 10; MAX_IQR = 2.0; MIN_H = 3.0; NODEP = 6; TOPM = 8; RS = 0.5; DARK = 75.0
_SEG, _DEP = {}, {}


def has_depth(f):
    return os.path.exists(f"newlabels/labels/depth/{f:05d}.png")


SAMPLE = sorted(set(f for f in sorted(FR)[::2] if has_depth(f)) | set(f for f in KEYF if f in FR and has_depth(f)))


def seg(f):
    if f not in _SEG:
        fn = f"newlabels/labels/seg/{f:05d}.png"
        s = cv2.imread(fn, cv2.IMREAD_UNCHANGED) if os.path.exists(fn) else None
        _SEG[f] = None if s is None else cv2.resize(s, (W0, H0), interpolation=cv2.INTER_NEAREST)
    return _SEG[f]


def depth(f):
    if f not in _DEP:
        fn = f"newlabels/labels/depth/{f:05d}.png"
        d = cv2.imread(fn, cv2.IMREAD_UNCHANGED) if os.path.exists(fn) else None
        _DEP[f] = None if d is None else cv2.resize(d, (W0, H0), interpolation=cv2.INTER_NEAREST).astype(np.float32) * 0.004
    return _DEP[f]


_CAMC = {}


def cam(f):
    if f not in _CAMC:
        c = FR[f]; M = np.array(c["c2w"], float); K = np.array(c["K"], float); _CAMC[f] = (M, np.linalg.inv(M), K)
    return _CAMC[f]


def proj(f, X):
    M, Mi, K = cam(f); X = np.atleast_2d(np.asarray(X, float))
    Xc = X @ Mi[:3, :3].T + Mi[:3, 3]; uv = Xc @ K.T
    return uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6), Xc[:, 2]


def rays(f, u, v):
    M, _, K = cam(f); u = np.atleast_1d(np.asarray(u, float)); v = np.atleast_1d(np.asarray(v, float))
    d = np.linalg.solve(K, np.stack([u, v, np.ones_like(u)])); d = (M[:3, :3] @ d).T
    return M[:3, 3], d / np.linalg.norm(d, axis=1, keepdims=True)


# ---------------------------------------------------------------- ground
_G = {}


def ground_z(xy, fallback, r=8.0):
    if "t" not in _G:
        try:
            from scipy.spatial import cKDTree
            G = np.load("ad_ref/ground.npz")["G"].astype(float); _G["G"] = G; _G["t"] = cKDTree(G[:, :2])
        except Exception:
            _G["t"] = None
    if _G["t"] is None:
        return fallback
    z = []
    for q in np.atleast_2d(xy):
        ii = _G["t"].query_ball_point(q, r)
        if ii:
            z.append(np.median(_G["G"][ii, 2]))
    return float(np.median(z)) if z else fallback


# ---------------------------------------------------------------- scene -> building prisms
def footprints(o):
    """[(poly2d Nx2, zbase, ztop)] of a building-like object: poly(+z)+height prism, or upright boxes / parts"""
    out = []
    if o.get("poly") is not None and o.get("height") is not None:
        p = np.array(o["poly"], float)
        if p.ndim == 2 and len(p) >= 2:
            zb = float(p[:, 2].min()) if p.shape[1] >= 3 else 0.0
            zt = (float(p[:, 2].max()) if p.shape[1] >= 3 else 0.0) + float(o["height"])
            out.append((p[:, :2], zb, zt))
        return out
    for b in (o.get("parts") or []) + (o.get("boxes") or [])[:1]:
        if b.get("frame", -1) not in (-1, None):
            continue
        try:
            c = np.array(b["center"], float); s = np.array(b["size"], float) / 2; R = np.array(b.get("R") or np.eye(3), float)
        except Exception:
            continue
        if abs(R[2, 2]) < 0.97:
            continue
        g = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]], float) * s
        P = g @ R.T + c; out.append((P[:, :2], c[2] - s[2], c[2] + s[2]))
    return out


def clean_poly(p2):
    p2 = np.asarray(p2, float)
    if len(p2) > 2 and np.linalg.norm(p2[0] - p2[-1]) < 1e-6:
        p2 = p2[:-1]
    return p2


def segs_of(p2):
    n = len(p2)
    if n < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    if n == 2:
        return p2[:1], p2[1:]
    return p2, np.roll(p2, -1, 0)


def edges_of(p2):
    """facade edges >= 1.5 m with outward normal (2-point walls: both sides)"""
    n = len(p2); E = []
    if n < 2:
        return E
    area = 0.5 * float(np.sum(p2[:, 0] * np.roll(p2[:, 1], -1) - np.roll(p2[:, 0], -1) * p2[:, 1])) if n >= 3 else 0.0
    A, B = segs_of(p2)
    for a, b in zip(A, B):
        L = float(np.linalg.norm(b - a))
        if L < 1.5:
            continue
        t = (b - a) / L; nrm = np.array([t[1], -t[0]]) if area >= 0 else np.array([-t[1], t[0]])
        E.append((a, b, L, nrm, n < 3))
    return E


class Scene:
    def __init__(self, path):
        S = json.load(open(path)); self.campos = np.array([cam(f)[0][:3, 3] for f in sorted(FR)])
        P = []; SA = []; SBp = []; SO = []
        cp = self.campos[::2, :2]
        for o in S["objects"]:
            cat = str(o.get("category", ""))
            if o.get("kind") in ("dynamic", "human") or NOT_BLD.search(cat):
                continue
            isb = bool(BLD_RE.search(cat))
            if not isb and not STRUCT_RE.search(cat):
                continue
            fps = footprints(o)
            for k, (p2, zb, zt) in enumerate(fps):
                p2 = clean_poly(p2)
                if zt - zb < 0.1 or len(p2) < 2:
                    continue
                A, B = segs_of(p2)
                q = np.concatenate([a[None] + np.linspace(0, 1, max(2, int(np.linalg.norm(b - a)) + 1))[:, None] * (b - a)[None] for a, b in zip(A, B)])
                dpath = float(np.min(np.linalg.norm(q[:, None] - cp[None], axis=2)))
                if dpath > 150:
                    continue
                oid = str(o.get("id")) if len(fps) == 1 or k == 0 else f"{o.get('id')}#{k}"
                gz = ground_z(q[::max(1, len(q) // 12)], zb) if isb and dpath <= NEAR + 20 else zb
                P.append(dict(id=oid, cat=cat, p2=p2, zb=zb, zt=zt, dpath=dpath, q=q, edges=edges_of(p2), gz=gz,
                              bld=isb and zt - max(zb, gz) >= MIN_H))     # low walls (< 3 m above ground) are not measured
                SA.append(A); SBp.append(B); SO.append(np.full(len(A), len(P) - 1))
        self.P = P
        self.SA = np.concatenate(SA) if SA else np.zeros((0, 2)); self.SB = np.concatenate(SBp) if SBp else np.zeros((0, 2))
        self.SO = np.concatenate(SO) if SO else np.zeros(0, int); self.ZT = np.array([p["zt"] for p in P])
        self.idx = {p["id"]: i for i, p in enumerate(P)}; self.BLD = np.array([p["bld"] for p in P], bool)

    def gz(self, i):
        p = self.P[i]
        if "gz" not in p:
            p["gz"] = ground_z(p["q"][::max(1, len(p["q"]) // 12)], p["zb"])
        return p["gz"]

# ---------------------------------------------------------------- per-column measurement
def clip_near(P, zn=0.3):
    out = []; n = len(P)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]; ia, ib = a[2] >= zn, b[2] >= zn
        if ia:
            out.append(a)
        if ia != ib:
            out.append(a + (zn - a[2]) / (b[2] - a[2]) * (b - a))
    return np.array(out)


def render(SC, f):
    """z-buffered render of every building / wall prism at RS x resolution: (object index image, camera z-depth image)"""
    if not hasattr(SC, "_ren"):
        SC._ren = {}
    if f in SC._ren:
        return SC._ren[f]
    M, Mi, K = cam(f); C = M[:3, 3]; Wr, Hr = int(W0 * RS), int(H0 * RS)
    Kr = K.copy(); Kr[:2] *= RS; Ki = np.linalg.inv(Kr)
    inv = np.zeros((Hr, Wr), np.float32); ids = np.full((Hr, Wr), -1, np.int32)
    for k, P in enumerate(SC.P):
        if np.min(np.hypot(*(P["q"] - C[:2]).T)) > 250:
            continue
        A, B = segs_of(P["p2"]); zb, zt = P["zb"], P["zt"]
        faces = [np.array([[a[0], a[1], zb], [b[0], b[1], zb], [b[0], b[1], zt], [a[0], a[1], zt]]) for a, b in zip(A, B)]
        if C[2] > zt and len(P["p2"]) >= 3:
            faces.append(np.c_[P["p2"], np.full(len(P["p2"]), zt)])
        if C[2] < zb and len(P["p2"]) >= 3:                  # underside of overhangs / upper floors seen from below
            faces.append(np.c_[P["p2"], np.full(len(P["p2"]), zb)])
        for F in faces:
            Xc = clip_near(F @ Mi[:3, :3].T + Mi[:3, 3])
            if len(Xc) < 3:
                continue
            nr = np.sum(np.cross(Xc, np.roll(Xc, -1, 0)), 0); d0 = float(nr @ Xc[0])     # Newell plane normal
            if abs(d0) < 1e-6 * max(1.0, np.linalg.norm(nr)):
                continue
            uv = Xc @ Kr.T; uv = uv[:, :2] / uv[:, 2:3]
            x0, y0 = np.floor(np.clip(uv.min(0), 0, None)).astype(int); x1, y1 = np.ceil(np.minimum(uv.max(0), [Wr - 1, Hr - 1])).astype(int)
            if x1 < x0 or y1 < y0:
                continue
            m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
            pts = np.clip((uv - [x0 + 0.5, y0 + 0.5]) * 16, -2e8, 2e8).astype(np.int64).astype(np.int32)
            cv2.fillPoly(m, [pts], 1, lineType=cv2.LINE_8, shift=4)
            yy, xx = np.nonzero(m)
            if not len(yy):
                continue
            X_ = xx + x0; Y_ = yy + y0
            iz = (nr @ (Ki @ np.stack([X_ + 0.5, Y_ + 0.5, np.ones(len(X_))]))) / d0
            up = iz > inv[Y_, X_]
            inv[Y_[up], X_[up]] = iz[up]; ids[Y_[up], X_[up]] = k
    dep = np.where(inv > 0, 1.0 / np.maximum(inv, 1e-9), 0.0).astype(np.float32)
    SC._ren[f] = (ids, dep)
    return SC._ren[f]


def walk(isb, good, nod_ok):
    """index of the top of the run of `isb & good` pixels entered at the first such pixel (gaps <= GAP; up to NODEP pixels
    where only nod_ok holds). returns (entry, top) or None"""
    ent = np.nonzero(isb & good)[0]
    if not len(ent):
        return None
    i = int(ent[0]); top = i; miss = 0; nod = 0; j = i
    while j + 1 < len(isb):
        j += 1
        if isb[j] and good[j]:
            top = j; miss = 0; nod = 0
        elif isb[j] and nod_ok[j] and nod < NODEP:
            top = j; miss = 0; nod += 1
        else:
            miss += 1
            if miss > GAP:
                break
    return i, top


def column(SC, f, s, D, a, nrm, p, zb, zt):
    """walk up the projected vertical through facade point p (2d) of the facade plane (a, nrm), in the PHOTO (seg + depth)
    and in the rendered MODEL, with the same depth band. returns dict(status, u, v (photo eave), vm (model roof), owner, diff)"""
    M, Mi, K = cam(f); C = M[:3, 3]; fwd = M[:3, 2]
    z0 = zb + min(START_Z, 0.5 * (zt - zb))
    (u0, v0), (u1, v1) = proj(f, [[p[0], p[1], z0], [p[0], p[1], z0 + 1.0]])[0]
    if not (v1 < v0 - 1e-3):
        return dict(status="geom")
    dudv = (u1 - u0) / (v1 - v0)
    vs = int(min(H0 - 1, np.floor(v0)))
    if vs < 2:
        return dict(status="geom")
    vv = np.arange(vs, -1, -1); uu = np.round(u0 + (vv - v0) * dudv).astype(int)
    inside = (uu >= 0) & (uu < W0)
    if not inside[0]:
        return dict(status="side")
    side_cut = not inside.all()
    if side_cut:
        k = int(np.argmin(inside)); vv, uu = vv[:k], uu[:k]
    o, d = rays(f, uu + 0.5, vv + 0.5)
    den = d[:, :2] @ nrm; t = ((a - o[:2]) @ nrm) / np.where(np.abs(den) < 1e-6, 1e-6, den)
    zc = ((t[:, None] * d) @ Mi[:3, :3].T)[:, 2]                 # camera z-depth of the facade plane along the column
    band = lambda z: (z > 0) & (z >= (1 - DTOL) * zc) & (z <= (1 + DTOL) * zc + SB_BACK)
    tan_at = lambda k: float(d[k, 2] / max(1e-9, np.hypot(d[k, 0], d[k, 1])))
    # ---- model
    ids, dep = render(SC, f); vr = np.minimum((vv * RS).astype(int), ids.shape[0] - 1); ur = np.minimum((uu * RS).astype(int), ids.shape[1] - 1)
    mid = ids[vr, ur]; mdp = dep[vr, ur]
    wm = walk(mid >= 0, band(mdp), np.zeros(len(vv), bool))
    if wm is None:
        return dict(status="mnoentry")
    mt = wm[1]; mclip = mt >= len(vv) - 1 and not side_cut
    if mt >= len(vv) - 1 and side_cut:
        return dict(status="side")
    ow = int(mid[mt])
    if not SC.BLD[ow]:
        return dict(status="mnotbld", owner=ow)                # model roof line is a bridge / canopy / low wall: skip
    tr = mdp[mt] / max(1e-6, float(d[mt] @ fwd)); h = float(tr * np.hypot(d[mt, 0], d[mt, 1]))
    tan_m = (SC.ZT[ow] - C[2]) / h if not mclip else tan_at(len(vv) - 1)
    # ---- photo
    cl = s[vv, uu]; dd = D[vv, uu]; isb = np.isin(cl, BLDC)
    wp = walk(isb, band(dd), dd <= 0)
    base = dict(owner=ow, h=h, tan_m=tan_m, vm=int(vv[mt]), um=int(uu[mt]), mclip=bool(mclip))
    if wp is None:
        return dict(status="noentry", **base)
    top = wp[1]; j = top + 1                                       # boundary pixels: building class of any depth, up to EXT px
    while j < len(vv) and isb[j] and j - top <= EXT:
        j += 1
    if j >= len(vv):
        if side_cut:
            return dict(status="side")
        if mclip:
            return dict(status="bothclip", **base)
        tp = tan_at(len(vv) - 1)
        return dict(status="clipped", u=int(uu[-1]), v=int(vv[-1]), tan=tp, diff=(tan_m - tp) * h, **base)
    nxt = cl[j:j + 4]
    if cl[j] == SKY or (nxt == SKY).mean() >= 0.6:
        tp = tan_at(j - 1)
        if vv[j - 1] < TOPM:                                 # eave touching the image top: only a lower bound
            return dict(status="bothclip" if mclip else "clipped", u=int(uu[j - 1]), v=int(vv[j - 1]), tan=tp, diff=(tan_m - tp) * h, **base)
        return dict(status="mclip" if mclip else "ok", u=int(uu[j - 1]), v=int(vv[j - 1]), tan=tp, diff=(tan_m - tp) * h, **base)
    if isb[j]:
        return dict(status="behind", u=int(uu[top]), v=int(vv[top]), **base)
    return dict(status="occ:" + OCC.get(int(cl[j]), str(int(cl[j]))), u=int(uu[top]), v=int(vv[top]), **base)


def facing(C, a, b, nrm, both):
    m = (a + b) / 2; v = C[:2] - m; dist = np.linalg.norm(v)
    if dist < DMIN or dist > DMAX:
        return None
    c = float(v @ nrm) / dist
    if both and c < 0:
        c, nrm = -c, -nrm
    if c < np.cos(np.radians(80.0)):          # whole edge hopeless; per-column angle check in measure()
        return None
    return nrm


def measure(SC, frames):
    cols = []
    for f in frames:
        s = seg(f); D = depth(f)
        if s is None or D is None:
            continue
        M = cam(f)[0]; fwd = M[:3, 2]; C = M[:3, 3]; seen = set()
        for xi, X in enumerate(SC.P):
            if X["dpath"] > NEAR or not X["bld"]:
                continue
            for a, b, L, nrm, both in X["edges"]:
                n2 = facing(C, a, b, nrm, both)
                if n2 is None:
                    continue
                m = (a + b) / 2
                Q = np.array([[*a, X["zt"]], [*b, X["zt"]], [*m, X["zt"]], [*a, X["zb"] + 2], [*b, X["zb"] + 2], [*m, X["zb"] + 2]])
                uv, zz = proj(f, Q)
                if (zz <= 0.5).all() or (uv[:, 0].max() < 0) or (uv[:, 0].min() >= W0):
                    continue
                nc = int(np.clip(L / 1.0, 3, 14))
                for tt in np.linspace(0.12, 0.88, nc):
                    p = a + tt * (b - a); dist = float(np.hypot(*(p - C[:2])))
                    if (np.array([p[0], p[1], X["zb"] + 2.0]) - C) @ fwd < DMIN or dist > DMAX or dist < DMIN:
                        continue
                    if float((C[:2] - p) @ n2) / dist < COSMAX:           # this column sees the facade too obliquely
                        continue
                    r = column(SC, f, s, D, a, n2, p, X["zb"], X["zt"])
                    if r["status"] in ("side", "geom", "mnoentry", "mnotbld"):
                        continue
                    key = (f, r.get("um", -999) // 2, r["owner"])
                    if key in seen:
                        continue
                    seen.add(key)
                    r.update(f=f, x=xi, cz=float(C[2]), p=p, dist=dist, a=a, n2=n2)
                    cols.append(r)
    return cols


def summarize(cols):
    out = {}
    for c in cols:
        out.setdefault(c["owner"], []).append(c)
    res = {}
    for ow, cs in out.items():
        ok = [c for c in cs if c["status"] in ("ok", "mclip")]; cl = [c for c in cs if c["status"] == "clipped"]
        st = {}
        for c in cs:
            st[c["status"]] = st.get(c["status"], 0) + 1
        byf = {}
        for c in ok:
            byf.setdefault(c["f"], []).append(c["diff"])
        r = dict(n_cols=len(ok), n_frames=len(byf), frames=sorted(byf), n_clip=len(cl), n_try=len(cs), diff=None, lb=None, stat=st)
        if len(byf) >= MIN_FR and len(ok) >= MIN_COL:
            fm = np.array([np.median(v) for v in byf.values()]); r["diff"] = float(np.median(fm))
            r["agree"] = float(np.mean(np.sign(fm) == np.sign(r["diff"])))
            dz = [c["diff"] for c in ok]; r["iqr"] = float(np.percentile(dz, 75) - np.percentile(dz, 25))
        byc = {}
        for c in cl:
            byc.setdefault(c["f"], []).append(c["diff"])
        if len(byc) >= MIN_FR and len(cl) >= MIN_COL:
            r["lb"] = float(np.median([np.median(v) for v in byc.values()])); r["lb_frames"] = sorted(byc)
        res[ow] = r
    return res


def night():
    dk = []
    for f in KEYF:
        im = cv2.imread(f"frames/frame_{f:04d}.jpg", cv2.IMREAD_GRAYSCALE)
        if im is not None:
            dk.append(float(im.mean()) < DARK)
    return bool(dk) and sum(dk) > len(dk) / 2


def load_ack():
    try:
        a = json.load(open("alarm_ack.json"))
        return a if isinstance(a, dict) else {}
    except Exception:
        return {}


def audit_rows(path):
    SC = Scene(path); res = summarize(measure(SC, SAMPLE)); rows = []
    for i, X in enumerate(SC.P):
        if X["dpath"] > NEAR or not X["bld"]:
            continue
        r = res.get(i, dict(n_cols=0, n_frames=0, frames=[], n_clip=0, n_try=0, diff=None, lb=None, stat={}))
        r.update(id=X["id"], cat=X["cat"], zb=X["zb"], zt=X["zt"], gz=SC.gz(i), dpath=X["dpath"])
        rows.append(r)
    return rows


def audit(path, thr=1.5, brief=False):
    rows = audit_rows(path); ack = load_ack(); al = []; info = []
    for r in rows:
        g = r["gz"]; top = r["zt"] - g
        if r["diff"] is not None:
            d = r["diff"]
            txt = (f"model top +{top:.1f} m vs photo eave +{top - d:.1f} m above ground, diff {d:+.1f} m, "
                   f"n_frames {r['n_frames']}, n_cols {r['n_cols']}, frames {r['frames'][:8]}")
            if abs(d) > thr and r.get("iqr", 0) > MAX_IQR:
                info.append(f"INFO EAVE_NOISY {r['id']} | {txt}, column spread (IQR) {r['iqr']:.1f} m > {MAX_IQR} m - not trusted")
            elif d > thr:
                al.append((abs(d), "BLD_HIGH", r["id"], "model roof is above the photo eave line", txt))
            elif d < -thr:
                al.append((abs(d), "BLD_LOW", r["id"], "photo eave line is above the model roof", txt))
            else:
                info.append(f"INFO EAVE_OK {r['id']} | {txt}")
        elif r["lb"] is not None and r["lb"] < -thr:
            d = r["lb"]
            txt = (f"model top +{top:.1f} m vs photo building still at >= +{top - d:.1f} m at the image top (clipped, lower bound), "
                   f"diff <= {d:+.1f} m, n_frames {len(r['lb_frames'])}, n_cols {r['n_clip']}, frames {r['lb_frames'][:8]}")
            al.append((abs(d), "BLD_LOW", r["id"], "photo building continues above the model roof (clipped)", txt))
        elif r["n_try"]:
            st = ", ".join(f"{k} {v}" for k, v in sorted(r["stat"].items(), key=lambda t: -t[1])[:4])
            info.append(f"INFO EAVE_UNMEASURED {r['id']} | model top +{top:.1f} m, valid {r['n_cols']} cols / {r['n_frames']} frames ({st})")
    al.sort(key=lambda t: -t[0])
    if night():
        print("NOTE NIGHT / DARK CLIP: the photo segmentation is unreliable (dark sky is often labelled building) - no alarms are raised; "
              "judge building heights on the photos (eave_check.py ray) instead.")
        info = [f"INFO NIGHT_SUPPRESSED {code} {oid} | {txt}" for _, code, oid, _, txt in al] + info; al = []
    for _, code, oid, msg, txt in (al[:30] if brief else al):
        k = f"{code}:{oid}"; tail = f" [ack: {ack[k]}]" if k in ack else ""
        print(f"ALARM {code} {oid} | {msg} | {txt}{tail}")
    na = sum(1 for _, code, oid, _, _ in al if f"{code}:{oid}" in ack)
    if not brief:
        print(f"INFO near buildings {len(rows)}, measured {sum(r['diff'] is not None for r in rows)}, thr {thr} m, alarm needs >= {MIN_FR} frames, >= {MIN_COL} columns, IQR <= {MAX_IQR} m "
              f"(diff = model top - photo eave, metres at that object's facade)")
        for x in info:
            print(x)
    print(f"ALARMS total {len(al)} acknowledged {na} UNRESOLVED {len(al) - na}")


def cmd_ray(a):
    f, u, v = int(a[0]), float(a[1]), float(a[2])
    if f not in FR:
        print(f"frame {f} not in cameras.json"); return
    o, d = rays(f, u, v); d = d[0]; hd = np.hypot(d[0], d[1])
    if "--obj" in a:
        oid = a[a.index("--obj") + 1]; SC = Scene(a[a.index("--scene") + 1] if "--scene" in a else "scene.json")
        if oid not in SC.idx:
            print(f"object {oid} not found (needs a building/wall poly+height or upright box)"); return
        i = SC.idx[oid]; X = SC.P[i]; A, B = segs_of(X["p2"]); best = None
        for ea, eb in zip(A, B):
            L = np.linalg.norm(eb - ea)
            if L < 1e-6:
                continue
            tt = (eb - ea) / L; nrm = np.array([tt[1], -tt[0]]); den = d[:2] @ nrm
            if abs(den) < 1e-6:
                continue
            t = ((ea - o[:2]) @ nrm) / den
            if t <= 0:
                continue
            P = o + t * d; s_ = ((P[:2] - ea) @ (eb - ea)) / L ** 2; inn = -0.05 <= s_ <= 1.05
            if best is None or (not inn, t) < best[0]:
                best = ((not inn, t), P, s_)
        if best is None:
            print("ray does not hit any facade plane of", oid); return
        P = best[1]; g = SC.gz(i)
        print(f"frame {f} pixel ({u:.0f},{v:.0f}) -> facade of {oid}: world ({P[0]:.2f}, {P[1]:.2f}, {P[2]:.2f}), "
              f"{P[2] - g:+.2f} m above ground (ground z {g:.2f}), horiz dist {np.hypot(*(P[:2] - o[:2])):.1f} m, "
              f"{'OUTSIDE' if best[0][0] else 'on'} the facade segment (s={best[2]:.2f})")
        print(f"  model {oid}: base {X['zb'] - g:+.2f} top {X['zt'] - g:+.2f} m above ground -> model top - this point = {X['zt'] - P[2]:+.2f} m")
    else:
        Dd = float(a[a.index("--dist") + 1]) if "--dist" in a else 20.0
        if hd < 1e-6:
            print("vertical ray"); return
        P = o + (Dd / hd) * d; g = ground_z(P[:2], float("nan"))
        print(f"frame {f} pixel ({u:.0f},{v:.0f}) at horiz dist {Dd:.1f} m: world ({P[0]:.2f}, {P[1]:.2f}, {P[2]:.2f}), "
              f"{P[2] - g:+.2f} m above laser ground (ground z {g:.2f})")


def cmd_show(a):
    f, oid = int(a[0]), a[1]; SC = Scene(a[a.index("--scene") + 1] if "--scene" in a else "scene.json")
    if oid not in SC.idx:
        print(f"object {oid} not found"); return
    i = SC.idx[oid]; X = SC.P[i]; g = SC.gz(i)
    if depth(f) is None:
        print(f"frame {f} has no depth label - pick another frame (frames with depth: {SAMPLE[:12]} ...)"); return
    cols = [c for c in measure(SC, [f]) if c["owner"] == i or c["x"] == i]
    print(f"{oid}: model base {X['zb'] - g:+.2f} top {X['zt'] - g:+.2f} m above ground (ground z {g:.2f}); frame {f}: {len(cols)} columns")
    print(f"{'u':>5} {'v':>5} {'photo_eave':>10} {'model_roof':>10} {'diff':>6}  status  (roof-line object if not {oid})")
    for c in cols:
        if "tan" in c:
            pe = f"{c['cz'] + c['tan'] * c['h'] - g:+.2f}"; mr = f"{c['cz'] + c['tan_m'] * c['h'] - g:+.2f}"; df = f"{c['diff']:+.2f}"
        else:
            pe = mr = df = "-"
        ow = "" if c["owner"] == i else SC.P[c["owner"]]["id"]
        print(f"{c.get('u', -1):>5} {c.get('v', -1):>5} {pe:>10} {mr:>10} {df:>6}  {c['status']}  {ow}")
    ok = [c["diff"] for c in cols if c["status"] == "ok" and c["owner"] == i]
    if ok:
        print(f"median diff (model roof - photo eave) {np.median(ok):+.2f} m over {len(ok)} valid columns")


if __name__ == "__main__":
    cv2.setNumThreads(4)
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help", "help"):
        print(__doc__)
    elif a[0] == "audit":
        pos = [x for i, x in enumerate(a[1:]) if not x.startswith("--") and a[i] != "--thr"]
        thr = float(a[a.index("--thr") + 1]) if "--thr" in a else 1.5
        audit(pos[0] if pos else "scene.json", thr=thr, brief="--brief" in a)
    elif a[0] == "ray" and len(a) >= 4:
        cmd_ray(a[1:])
    elif a[0] == "show" and len(a) >= 3:
        cmd_show(a[1:])
    else:
        print(__doc__)
