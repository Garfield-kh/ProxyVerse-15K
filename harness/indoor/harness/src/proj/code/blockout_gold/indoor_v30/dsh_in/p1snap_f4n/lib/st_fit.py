"""st_fit.py <key> : rebuild the whole-house structural shell (walls / floor / ceiling) of one Nymeria segment from MPS semidense GROUND-TRUTH points.

Input : WK/struct/<Loc>/merged.npz  (semidense points of every recording at this location, all in the segment's MPS world; trajectories of all of them)
Output: WK/struct/<key>/structure_fix.json (published to OUT/starts/<key>/ after review)  {"objects":[...], "note":...}   +  WK/struct/<key>/ (fit.json, topview.png, rasters)

Method (all orientations / offsets / heights come from the points, no default axis):
 1 storeys = peaks of the head-height histogram of all trajectories; segment storeys = the ones its cameras are on.
 2 floor = point-z mode 1.2-1.9 m under the head height; ceiling = median over 0.5 m cells near the trajectories of the highest 4 cm slab (>= 4 pts) 2-4 m above the floor (storey); a room keeps its own upper mode when >= 0.25 m off (>= 200 pts).
 3 wall score per 5 cm cell = share of 10 cm height bins (floor+0.15 .. ceiling-0.15) holding a point  (walls span the full height, furniture does not).
 4 wall directions = length-weighted Hough angle histogram of wall cells (strongest + every peak >= 25 % of it, >= 12 deg apart).
 5 per direction: offsets = peaks of the score projected on the normal; along each line supported runs (gap <= 0.5 m merged, >= 0.6 m kept);
   parallel runs <= 0.3 m apart that overlap are one wall (two faces of one wall) -> centre line, thickness from the gap.
 6 raster the runs, extend free ends along their own direction up to 4 m until they hit another wall (closes doorways for room partition);
   faces = 4-connected free components; a face is a room when >= 2 trajectory samples (any recording, this storey) are in it, or >= 60 % of it is
   seen from the trajectories (2D ray casting against the runs) and it does not touch the map border; slivers < 0.5 m2 join their neighbour.
 7 walls = every line stretch with a room on one side (exterior: other side not a room; interior: another room); one object per contiguous
   stretch of one line (no splitting at room changes). Openings inside a stretch: hole = >= 0.5 m without floor-junction points and < 35 % mid-height coverage; door if a trajectory crosses
   it, or an interior hole lies on an extension (gap between collinear wall pieces), or an exterior hole has points seen through it (>= 30 pts / m
   0.3-4 m behind). Opening top = lowest wall-plane points above floor+1.7 (lintel) else ceiling; sill = top of wall-plane points under
   floor+1.2 for see-through openings that nobody walked through. Wall parts = solid pieces + lintels + sills.
   inferred = true when < 30 % of the solid length has MPS points (evidence string says why the wall is there).
"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys, os, json, math, time, numpy as np, cv2
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
P = (V2B_PROJ); WK = os.environ.get("DSH_OUT", f"{P}/data/indoor_v30/dsh_in/ws") + "/_st"; OUT = f"{P}/data/indoor_v30/gold"
key = sys.argv[1]
seg = json.load(open(f"{WK}/segs/{key}/seg.json")); L = seg["location"]
OD = f"{WK}/struct/{key}"; os.makedirs(OD, exist_ok=True)
M = np.load(f"{WK}/struct/{L}/merged.npz"); DMAX = float(os.environ.get("ST_DMAX", "0.02")); PT = M["P"][M["D"] < DMAX].astype(np.float64); PSRC = M["SRC"][M["D"] < DMAX]; NREC = int(PSRC.max()) + 1  # MPS dist_std <= 2 cm
TR = M["traj"].astype(np.float64); TS = M["traj_src"]
cams = json.load(open(f"{WK}/segs/{key}/cameras.json"))["frames"]; CW = np.array([np.array(f["c2w"])[:3, 3] for f in cams])
RES = 0.05; LOG = {}; EXT_MAX = float(os.environ.get("ST_EXT", "4.0"))

# ---------------------------------------------------------------- 1-2 storeys, floor, ceiling
h, e = np.histogram(TR[:, 2], bins=np.arange(TR[:, 2].min() - .5, TR[:, 2].max() + .5, .05))
hs = gaussian_filter1d(h.astype(float), 2)
pk = [i for i in range(1, len(hs) - 1) if hs[i] >= hs[i - 1] and hs[i] > hs[i + 1] and hs[i] > 0.03 * hs.max()]
levels = []
for i in sorted(pk, key=lambda i: -hs[i]):
    zc = e[i] + .025
    if all(abs(zc - l) > 1.5 for l in levels):
        levels.append(zc)
levels.sort()
cam_lv = [int(np.argmin([abs(c - l) for l in levels])) for c in CW[:, 2]]
use = sorted(set(cam_lv)); LOG["levels_head_z"] = [round(l, 3) for l in levels]; LOG["segment_levels"] = use
LOG["cam_frames_per_level"] = {int(u): int(sum(1 for c in cam_lv if c == u)) for u in use}
zb = np.arange(-15, 15, .02)


def zmode(z, lo, hi, upper=False, min_n=30):
    m = (z > lo) & (z < hi)
    if m.sum() < min_n:
        return None, int(m.sum())
    hh, ee = np.histogram(z[m], bins=np.arange(lo, hi + .02, .02)); hh = gaussian_filter1d(hh.astype(float), 1.5)
    if not upper:
        return float(ee[np.argmax(hh)] + .01), int(m.sum())
    cand = [i for i in range(1, len(hh) - 1) if hh[i] >= hh[i - 1] and hh[i] > hh[i + 1] and hh[i] >= 0.35 * hh.max()]
    i = max(cand) if cand else int(np.argmax(hh))
    return float(ee[i] + .01), int(m.sum())


objs = []; topinfo = []; ALL = dict(rooms=[], walls=[])
used_ids = set(o["id"] for o in json.load(open(f"{OUT}/starts/{key}/init_scene.json"))["objects"])


def nid(s):
    # DEV10 / test start scenes already carry the gold chain sfx_* structure (merge_layers) -> suffix instead of failing
    while s in used_ids: s = s + "_p1"
    used_ids.add(s); return s


for lv in use:
    hz = levels[lv]
    zf, _ = zmode(PT[:, 2], hz - 1.9, hz - 1.2)
    if os.environ.get('ST_FLOOR_Z') and len(use) == 1:   # local_p1: floor from the GT-mesh plane fit (structure_mesh), one storey
        zf = float(os.environ['ST_FLOOR_Z'])
    # storey ceiling: per 0.5 m cell within 1.5 m of this storey's head trajectories (inside the house), the highest 4 cm slab with >= 4 points
    # 2.0-4.0 m above the floor (= that cell's ceiling; nothing is above a ceiling); storey value = median over cells
    from scipy.spatial import cKDTree as _KD
    trs = TR[np.abs(TR[:, 2] - hz) < 0.6]
    mz = (PT[:, 2] > zf + 2.0) & (PT[:, 2] < zf + 4.0); Zp = PT[mz]; nzc = int(mz.sum())
    dn_, _ = _KD(trs[::5, :2]).query(Zp[:, :2]); Zp = Zp[dn_ < 1.5]
    cel = np.floor(Zp[:, :2] / 0.5).astype(np.int64); cid = cel[:, 0] * 100003 + cel[:, 1]; zb4 = ((Zp[:, 2] - zf - 2.0) / 0.04).astype(int)
    key_ = cid * 64 + zb4; uk, cn = np.unique(key_, return_counts=True); okk = cn >= 4
    tops = {}
    for k_ in uk[okk]:
        c_, b_ = k_ // 64, k_ % 64; tops[c_] = max(tops.get(c_, -1), b_)
    zc = float(zf + 2.0 + (np.median(list(tops.values())) + 0.5) * 0.04) if tops else zf + 2.5
    LOG.setdefault("ceiling_cells", {})[int(lv)] = len(tops)
    if zc is None:
        zc = zf + 2.5
    trm = np.abs(TR[:, 2] - hz) < 0.6
    T2 = TR[trm]; S2 = TS[trm]
    mq = (PT[:, 2] > zf - 0.1) & (PT[:, 2] < zc + 0.3); Q = PT[mq]; QS = PSRC[mq]
    lo = np.percentile(Q[:, :2], 0.5, 0) - 2.0; hi = np.percentile(Q[:, :2], 99.5, 0) + 2.0
    lo = np.minimum(lo, T2[:, :2].min(0) - 2); hi = np.maximum(hi, T2[:, :2].max(0) + 2)
    W = int((hi[0] - lo[0]) / RES) + 1; H = int((hi[1] - lo[1]) / RES) + 1
    px = lambda X: np.floor((np.asarray(X)[..., :2] - lo) / RES).astype(int)
    inb = lambda ij: (ij[..., 0] >= 0) & (ij[..., 0] < W) & (ij[..., 1] >= 0) & (ij[..., 1] < H)
    # ------------------------------------------------------------ 3 wall score
    # local ceiling map: 97th pct of point z (floor+1.9 .. floor+4.2) per 0.3 m cell (>= 15 pts), holes filled from the nearest cell (<= 3 m), median 3x3
    CR = 6; Hc, Wc = H // CR + 1, W // CR + 1
    mt = (PT[:, 2] > zf + 1.9) & (PT[:, 2] < zf + 4.2); ijt = px(PT[mt]); okt = inb(ijt); zt_ = PT[mt][okt, 2]; ct = ijt[okt] // CR
    lin = ct[:, 1] * Wc + ct[:, 0]; order = np.lexsort((zt_, lin)); lin_s = lin[order]; z_s = zt_[order]
    starts = np.r_[0, np.nonzero(np.diff(lin_s))[0] + 1]; ends = np.r_[starts[1:], len(lin_s)]
    zcl_c = np.full(Hc * Wc, np.nan)
    for st_, en_ in zip(starts, ends):
        if en_ - st_ >= 15:
            zcl_c[lin_s[st_]] = z_s[st_ + int(0.97 * (en_ - st_ - 1))]
    zcl_c = zcl_c.reshape(Hc, Wc); bad = np.isnan(zcl_c)
    if (~bad).any():
        dd, (iy_, ix_) = distance_transform_edt(bad, return_indices=True); zcl_c = zcl_c[iy_, ix_]; zcl_c[dd * CR * RES > 3.0] = zc
    else:
        zcl_c[:] = zc
    from scipy.ndimage import median_filter
    zcl_c = median_filter(zcl_c, 3); ZCL = np.repeat(np.repeat(zcl_c, CR, 0), CR, 1)[:H, :W]
    za, zb_ = zf + 0.15, float(np.nanmax(ZCL)) - 0.15; nb = max(int(np.ceil((zb_ - za) / 0.1)), 4); zb_ = za + nb * 0.1
    m = (Q[:, 2] > za) & (Q[:, 2] < zb_); ij = px(Q[m]); bz = ((Q[m, 2] - za) / 0.1).astype(int).clip(0, nb - 1); qs = QS[m]
    # a (cell, height bin) is occupied when >= KREC recordings put points there (3x3 pooled): people move between recordings, walls do not
    KREC = 1 if NREC == 1 else max(2, int(math.ceil(float(os.environ.get("ST_KFRAC", "0.5")) * NREC)))
    cnt = np.zeros((H, W, nb), np.uint8); ok = inb(ij)
    for r_ in range(NREC):
        mr = ok & (qs == r_)
        if not mr.any():
            continue
        occ = np.zeros((H, W, nb), bool); occ[ij[mr, 1], ij[mr, 0], bz[mr]] = True
        occp = occ.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                occp |= np.roll(np.roll(occ, dy, 0), dx, 1)
        cnt += occp
    OCC = cnt >= KREC
    zcen = za + (np.arange(nb) + .5) * 0.1
    valid = zcen[None, None, :] < (ZCL[:, :, None] - 0.15)                       # bins under the local ceiling
    score = ((OCC & valid).sum(2) / np.maximum(valid.sum(2), 1)).astype(np.float32)
    # upper band (floor+1.9 .. local ceiling-0.15; at least the top 0.5 m under the ceiling): above furniture and heads -> walls / tall cabinets / curtains
    ubm = valid & ((zcen[None, None, :] > zf + 1.9) | (zcen[None, None, :] > ZCL[:, :, None] - 0.65))
    s_up = ((OCC & ubm).sum(2) / np.maximum(ubm.sum(2), 1)).astype(np.float32)
    # baseboard band + plane points (for openings / see-through)
    wallc = ((s_up >= 0.5) & (score >= 0.45)).astype(np.uint8)   # display only
    # ------------------------------------------------------------ 4 directions (structure tensor of the log point-density map)
    mb = (Q[:, 2] > za) & (Q[:, 2] < zb_); ijd = px(Q[mb]); okd = inb(ijd)
    DEN = np.zeros((H, W), np.float32); np.add.at(DEN, (ijd[okd, 1], ijd[okd, 0]), 1)
    Dl = cv2.GaussianBlur(np.log1p(DEN), (0, 0), 1.0)
    gx = cv2.Sobel(Dl, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(Dl, cv2.CV_32F, 0, 1, ksize=3)
    mag = gx * gx + gy * gy; th = (np.degrees(np.arctan2(gy, gx)) + 90) % 180          # wall direction = gradient + 90
    ang = np.bincount(th.astype(int).ravel() % 180, weights=mag.ravel(), minlength=180)
    angs = gaussian_filter1d(ang, 1.5, mode="wrap")
    # strongest direction from the points; its perpendicular when the data has a peak there (+-6 deg, >= 15 % of the strongest);
    # any further direction only if >= 50 % of the strongest (non-Manhattan walls), >= 12 deg from the others
    i0 = int(np.argmax(angs)); ii = np.arange(i0 - 2, i0 + 3); w = angs[ii % 180]; d0 = float((ii * w).sum() / w.sum()) % 180
    dirs = [d0]
    jj = np.arange(int(round(d0 + 90)) - 6, int(round(d0 + 90)) + 7); j1 = jj[np.argmax(angs[jj % 180])]
    if angs[j1 % 180] >= 0.15 * angs[i0]:
        ii = np.arange(j1 - 2, j1 + 3); w = angs[ii % 180]; dirs.append(float((ii * w).sum() / w.sum()) % 180)
    for i in np.argsort(-angs):
        if angs[i] < 0.5 * angs[i0]:
            break
        if angs[i] < angs[(i - 1) % 180] or angs[i] < angs[(i + 1) % 180]:
            continue
        ii = np.arange(i - 2, i + 3); w = angs[ii % 180] + 1e-6; a_ = float((ii * w).sum() / w.sum()) % 180
        if all(min(abs(a_ - d), 180 - abs(a_ - d)) > 12 for d in dirs):
            dirs.append(a_)
    LOG[f"lv{lv}"] = dict(n_rec=NREC, k_rec=KREC, zf=round(zf, 3), zc=round(zc, 3), nzc=nzc, dirs_deg=[round(d, 2) for d in dirs], grid=[W, H])
    # ------------------------------------------------------------ 5 lines + runs
    QB = Q[mb]; QBS = QS[mb]; QBz = ((QB[:, 2] - za) / 0.1).astype(int).clip(0, nb - 1)
    zcl_at = lambda X: ZCL[np.clip(px(X)[..., 1], 0, H - 1), np.clip(px(X)[..., 0], 0, W - 1)]

    mfj = (Q[:, 2] > zf + 0.08) & (Q[:, 2] < zf + 0.40)                          # floor-junction band (baseboards: crisp wall lines; above floor noise)
    QF = Q[mfj]; QFS = QS[mfj]
    zq = zcl_at(Q); mt_ = (Q[:, 2] > zq - 0.6) & (Q[:, 2] < zq - 0.05); QT = Q[mt_]; QTS = QS[mt_]   # ceiling-junction band

    traj_segs = []
    for sidx in np.unique(S2):
        X = T2[S2 == sidx][:, :2]
        if len(X) > 1:
            dd = np.linalg.norm(np.diff(X, axis=0), axis=1); g = dd < 1.5
            traj_segs.append(np.c_[X[:-1][g], X[1:][g]])
    traj_segs = np.vstack(traj_segs) if traj_segs else np.zeros((0, 4))

    from scipy.spatial import cKDTree
    TKD = cKDTree(T2[:, :2])

    def free_bins(t, n, o, s_lo, nbin, rad=0.25, near=0.15):
        """along-bins within rad of a trajectory crossing of the line, or within `near` of any head position (someone walked there -> no wall)"""
        A_ = traj_segs[:, :2]; B_ = traj_segs[:, 2:]
        da = (A_ @ n) - o; db = (B_ @ n) - o; m_ = da * db < 0
        fr = np.zeros(nbin, bool)
        if m_.any():
            u = da[m_] / (da[m_] - db[m_]); X = A_[m_] + (B_[m_] - A_[m_]) * u[:, None]; sx = X @ t
            cen = s_lo + (np.arange(nbin) + .5) * RES
            for c in sx[(sx > s_lo - rad) & (sx < s_lo + nbin * RES + rad)]:
                fr |= np.abs(cen - c) < rad
        cen = s_lo + (np.arange(nbin) + .5) * RES
        dn, _ = TKD.query(t[None] * cen[:, None] + n[None] * o)
        return fr | (dn < near)

    def _occ1(X, XS, t, n, o, s_lo, nbin, half, k):
        off_ = X[:, :2] @ n; al_ = X[:, :2] @ t
        sel = (np.abs(off_ - o) < half) & (al_ >= s_lo) & (al_ < s_lo + nbin * RES)
        ab = ((al_[sel] - s_lo) / RES).astype(int).clip(0, nbin - 1); c = np.zeros(nbin, np.uint8)
        for r_ in np.unique(XS[sel]):
            o_ = np.zeros(nbin, bool); o_[ab[XS[sel] == r_]] = True; c += o_
        ok_ = c >= k
        return ok_ | np.r_[False, ok_[:-1]] | np.r_[ok_[1:], False]           # 1-bin tolerance along the line

    def line_support(t, n, o, s_lo, s_hi, half=0.06, parts=False):
        """per 5 cm along-bin: f = points at the floor junction, tp = points at the ceiling junction (each from >= min(2, NREC) recordings),
        mid = share of 10 cm height bins in between held by >= 2 recordings; bins within 0.25 m of a trajectory crossing are never support.  wall support = (f & (tp | mid >= 0.3)) | (tp & mid >= 0.5)  (ceiling beams: tp only; floor seams: f only)"""
        nbin = int(np.ceil((s_hi - s_lo) / RES)); k2 = min(2, NREC)
        f = _occ1(QF, QFS, t, n, o, s_lo, nbin, half, k2); tp = _occ1(QT, QTS, t, n, o, s_lo, nbin, half, k2)
        off_ = QB[:, :2] @ n; al_ = QB[:, :2] @ t
        sel = (np.abs(off_ - o) < half) & (al_ >= s_lo) & (al_ < s_lo + nbin * RES)
        ab = ((al_[sel] - s_lo) / RES).astype(int).clip(0, nbin - 1)
        occ = np.zeros((nbin, nb), np.uint8)
        for r_ in np.unique(QBS[sel]):
            o_ = np.zeros((nbin, nb), bool); mm = QBS[sel] == r_; o_[ab[mm], QBz[sel][mm]] = True
            occ += o_
        cen = s_lo + (np.arange(nbin) + .5) * RES
        zcl_l = zcl_at(t[None] * cen[:, None] + n[None] * o)
        valid = (zcen[None, :] < (zcl_l[:, None] - 0.15)) & (zcen[None, :] > zf + 0.5)
        mid = ((occ >= k2) & valid).sum(1) / np.maximum(valid.sum(1), 1)
        sup = (((f & (tp | (mid >= 0.3))) | (tp & (mid >= 0.5))) & ~free_bins(t, n, o, s_lo, nbin)).astype(float)
        if parts:
            return cen, sup, f, tp, mid
        return cen, sup

    runs = []; cands = []
    for d in dirs:
        a = math.radians(d); t = np.array([math.cos(a), math.sin(a)]); n = np.array([-t[1], t[0]])
        XX = np.vstack([QF[:, :2], QT[:, :2]]); off = XX @ n; b0 = off.min(); hb = np.bincount(((off - b0) / 0.025).astype(int)).astype(float)
        hb = gaussian_filter1d(hb, 0.8); base = gaussian_filter1d(hb, 16); pr = hb - base
        mad = np.median(np.abs(pr)) + 1e-6
        cand = [i for i in range(1, len(hb) - 1) if hb[i] >= hb[i - 1] and hb[i] > hb[i + 1] and pr[i] > 4 * mad]
        cand.sort(key=lambda i: -pr[i]); taken = []
        for i in cand:
            o = b0 + (i + .5) * 0.025
            if any(abs(o - q) < 0.075 for q in taken):
                continue
            taken.append(o)
            al = XX[np.abs(off - o) < 0.06] @ t
            if len(al) < 50:
                continue
            cen, sp, f_, tp_, mid_ = line_support(t, n, o, al.min(), al.max() + RES, parts=True)
            fr_ = free_bins(t, n, o, al.min(), len(cen))
            cands.append(dict(d=d, o=o, a0=float(al.min()), a1=float(al.max()), f=f_, tp=tp_, mid=mid_, fr=fr_))
            bins = sp > 0.5
            k = 0; nbins = len(bins)
            while k < nbins:
                if not bins[k]:
                    k += 1; continue
                j = k; last = k
                while j + 1 < nbins and (bins[j + 1] or (j + 1 - last) * RES <= 0.5):
                    j += 1
                    if bins[j]:
                        last = j
                j = last; ln = (j - k + 1) * RES; dens = bins[k:j + 1].mean()
                if ln >= 0.6 and dens >= 0.5:
                    runs.append(dict(dir=d, t=t, n=n, off=o, a0=cen[k] - RES / 2, a1=cen[j] + RES / 2, w=float(pr[i]), thick=0.10))
                k = j + 1
    # merge two faces of one wall: same dir, |doff| <= 0.3, overlap >= 50 % of the shorter
    runs.sort(key=lambda r: -(r["a1"] - r["a0"]))
    keep = []
    for r in runs:
        mg = False
        for q in keep:
            if q["dir"] != r["dir"] or abs(q["off"] - r["off"]) > 0.30:
                continue
            ov = min(q["a1"], r["a1"]) - max(q["a0"], r["a0"])
            if ov >= 0.5 * min(q["a1"] - q["a0"], r["a1"] - r["a0"]):
                lq, lr = q["a1"] - q["a0"], r["a1"] - r["a0"]; gap = abs(q["off"] - r["off"])
                q["off"] = (q["off"] * lq + r["off"] * lr) / (lq + lr); q["a0"] = min(q["a0"], r["a0"]); q["a1"] = max(q["a1"], r["a1"])
                q["thick"] = float(np.clip(max(q["thick"], gap + 0.03), 0.08, 0.30)); q["faces"] = 2; mg = True; break
        if not mg:
            keep.append(dict(r, faces=1))
    runs = keep
    # collinear pieces (same direction, normal offset <= 0.10 m, gap <= EXT_MAX) -> ONE line with several supported intervals, so a wall
    # plane is never split into several objects (doorways between the pieces are judged as openings later)
    runs.sort(key=lambda r: (r["dir"], r["off"], r["a0"]))
    lines_ = []
    for r in runs:
        r = dict(r, ivals=[(r["a0"], r["a1"])])
        for q in lines_:
            if q["dir"] == r["dir"] and abs(q["off"] - r["off"]) <= 0.10 and r["a0"] - q["a1"] <= EXT_MAX and q["a0"] - r["a1"] <= EXT_MAX:
                lq, lr = q["a1"] - q["a0"], r["a1"] - r["a0"]
                q["off"] = (q["off"] * lq + r["off"] * lr) / (lq + lr); q["a0"] = min(q["a0"], r["a0"]); q["a1"] = max(q["a1"], r["a1"])
                q["ivals"] += r["ivals"]; q["thick"] = max(q["thick"], r["thick"]); q["faces"] = max(q["faces"], r["faces"]); break
        else:
            lines_.append(r)
    runs = lines_
    # ------------------------------------------------------------ 6 raster + extension + faces
    def p2w(r, s):
        return r["t"] * s + r["n"] * r["off"]
    seg_r = np.zeros((H, W), np.uint8)
    for k, r in enumerate(runs):
        for (i0_, i1_) in r["ivals"]:
            p0 = px(p2w(r, i0_)); p1 = px(p2w(r, i1_))
            cv2.line(seg_r, tuple(int(v) for v in p0), tuple(int(v) for v in p1), 1, 1, cv2.LINE_8)
    wall_r = seg_r.copy()
    for k, r in enumerate(runs):          # gaps between collinear pieces close the room partition (doorways), not the visibility
        cv2.line(wall_r, tuple(int(v) for v in px(p2w(r, r["a0"]))), tuple(int(v) for v in px(p2w(r, r["a1"]))), 1, 1, cv2.LINE_8)
    for k, r in enumerate(runs):
        own = np.zeros_like(seg_r); cv2.line(own, tuple(int(v) for v in px(p2w(r, r["a0"]))), tuple(int(v) for v in px(p2w(r, r["a1"]))), 1, 3, cv2.LINE_8)
        r["ext"] = [0.0, 0.0]
        for side, sgn in ((0, -1), (1, 1)):
            s_end = r["a0"] if side == 0 else r["a1"]
            for st in np.arange(RES, EXT_MAX + 1e-6, RES / 2):
                q = px(p2w(r, s_end + sgn * st))
                if not (0 <= q[0] < W and 0 <= q[1] < H):
                    st = None; break
                if wall_r[q[1], q[0]] and not own[q[1], q[0]]:
                    break
            else:
                st = None
            if st is not None:
                r["ext"][side] = float(st)
                cv2.line(wall_r, tuple(int(v) for v in px(p2w(r, s_end))), tuple(int(v) for v in px(p2w(r, s_end + sgn * st))), 1, 1, cv2.LINE_8)
    nlab, lab = cv2.connectedComponents((1 - wall_r).astype(np.uint8), connectivity=4)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]).tolist())
    area = np.bincount(lab.ravel(), minlength=nlab) * RES * RES
    tij = px(T2); ok = inb(tij); tl = lab[tij[ok, 1], tij[ok, 0]]; tcount = np.bincount(tl, minlength=nlab)
    # visibility from trajectories (every 4th 2 Hz sample) against detected runs only
    vis = np.zeros((H, W), bool); occ_r = cv2.dilate(seg_r, np.ones((2, 2), np.uint8)) > 0
    angv = np.deg2rad(np.arange(0, 360, 1.0)); dv = np.c_[np.cos(angv), np.sin(angv)]; rs = np.arange(0, 10, RES)
    for p in T2[::4, :2]:
        R_ = p[None, None, :] + rs[None, :, None] * dv[:, None, :]
        q = np.floor((R_ - lo) / RES).astype(int); okq = inb(q)
        hit = np.zeros(q.shape[:2], bool); hit[okq] = occ_r[q[okq][:, 1], q[okq][:, 0]]
        hit |= ~okq
        first = np.where(hit.any(1), hit.argmax(1), len(rs))
        msk = np.arange(len(rs))[None, :] < first[:, None]
        qq = q[msk]; vis[qq[:, 1], qq[:, 0]] = True
    visf = np.bincount(lab.ravel(), weights=vis.ravel(), minlength=nlab) * RES * RES / np.maximum(area, 1e-9)
    inside = np.zeros(nlab, bool); why = {}
    for f in range(1, nlab):
        if f in border or area[f] < 0.5:
            continue
        if tcount[f] >= 2:
            inside[f] = True; why[f] = f"walked ({int(tcount[f])} trajectory samples)"
        elif visf[f] >= 0.6 and area[f] >= 1.0:
            inside[f] = True; why[f] = f"seen from trajectories ({visf[f]:.0%} of area)"
    # slivers (< 0.5 m2) adopt the state of the neighbour sharing the longest boundary
    lab2 = lab.copy()
    for f in range(1, nlab):
        if 0 < area[f] < 0.5 and f not in border:
            mk = (lab == f).astype(np.uint8); ring = cv2.dilate(mk, np.ones((5, 5), np.uint8)) - mk
            nb_ = lab[ring > 0]; nb_ = nb_[(nb_ > 0) & (nb_ != f)]
            if len(nb_):
                g = np.bincount(nb_).argmax(); inside[f] = inside[g]; lab2[lab == f] = g
    # rooms: inside faces; fill the 1-px wall lines by nearest room so neighbouring rooms share the wall centre line
    room_ids = [f for f in range(1, nlab) if inside[f] and (lab2 == f).any()]
    rmap = np.where(np.isin(lab2, room_ids), lab2, 0)
    dist, (iy, ix) = distance_transform_edt(rmap == 0, return_indices=True)
    rfill = np.where(dist <= 1.5, rmap[iy, ix], 0)
    rooms = []
    for f in room_ids:
        mk = (rfill == f).astype(np.uint8)
        cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea); ap = cv2.approxPolyDP(c, 1.2, True)[:, 0].astype(float)
        poly = lo + (ap + 0.5) * RES
        A = abs(0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))
        if A < 0.5:
            continue
        # room ceiling from its own points
        inr = mk[np.clip(px(PT)[:, 1], 0, H - 1), np.clip(px(PT)[:, 0], 0, W - 1)] > 0
        inr &= inb(px(PT))
        zr, nr = zmode(PT[inr, 2], zf + 2.0, zf + 4.0, upper=True)
        # room ceiling: its own upper point mode only when clearly different from the storey ceiling (>= 0.25 m, >= 200 pts), else storey value
        zuse = zr if (zr is not None and nr >= 200 and abs(zr - zc) >= 0.25) else zc
        rooms.append(dict(face=int(f), poly=poly, area=float(A), zc=zuse, zc_inferred=zr is None, n_ceiling_pts=nr, why=why.get(f, "")))
    rz = {r["face"]: r["zc"] for r in rooms}
    # ------------------------------------------------------------ 7 walls along each line
    plane_pts = Q[(Q[:, 2] > zf + 0.02)]

    def crossings(r, a0, a1):
        """trajectory crossings of the line stretch [a0, a1] -> list of along-line positions"""
        A_ = traj_segs[:, :2]; B_ = traj_segs[:, 2:]
        da = (A_ @ r["n"]) - r["off"]; db = (B_ @ r["n"]) - r["off"]
        m_ = (da * db < 0)
        if not m_.any():
            return np.zeros(0)
        u = da[m_] / (da[m_] - db[m_]); X = A_[m_] + (B_[m_] - A_[m_]) * u[:, None]; s = X @ r["t"]
        return s[(s >= a0) & (s <= a1)]
    wall_objs = []; wlog = []
    room_set = set(rz.keys())
    for k, r in enumerate(runs):
        a0 = r["a0"] - r["ext"][0]; a1 = r["a1"] + r["ext"][1]
        ss = np.arange(a0 + RES / 2, a1, RES)
        if len(ss) < 2:
            continue
        P2 = r["t"][None] * ss[:, None] + r["n"][None] * r["off"]
        sidesL = px(P2 + r["n"] * (r["thick"] / 2 + 0.08)); sidesR = px(P2 - r["n"] * (r["thick"] / 2 + 0.08))
        gl = lambda q: np.where(inb(q), lab2[np.clip(q[:, 1], 0, H - 1), np.clip(q[:, 0], 0, W - 1)], 0)
        fl, fr = gl(sidesL), gl(sidesR)
        il = np.isin(fl, list(room_set)); ir = np.isin(fr, list(room_set))
        _, sup, fj, tj, midj = line_support(r["t"], r["n"], r["off"], ss[0] - RES / 2, ss[0] - RES / 2 + len(ss) * RES, half=r["thick"] / 2 + 0.03, parts=True)
        sup = sup[:len(ss)]; fj = fj[:len(ss)]; tj = tj[:len(ss)]; midj = midj[:len(ss)]
        frj = free_bins(r["t"], r["n"], r["off"], ss[0] - RES / 2, len(ss))
        holev = ((~fj) & (midj < 0.35)) | frj                                   # no baseboard and nothing standing in the plane, or walked through
        onseg = np.zeros(len(ss), bool)
        for (i0_, i1_) in r["ivals"]:
            onseg |= (ss >= i0_) & (ss <= i1_)
        # exterior (room | no room): always wall (closure, inferred if unsupported); interior (room A | room B): only on the detected
        # wall piece itself - an extension line between two rooms is an open-plan split, not a wall
        interior = il & ir & (fl != fr) & onseg
        # an interior piece must be a clear wall: both junctions seen on >= 50 % and support on >= 60 % of the piece, else it is open plan
        k3 = 0
        while k3 < len(ss):
            if not interior[k3]:
                k3 += 1; continue
            j3 = k3
            while j3 + 1 < len(ss) and interior[j3 + 1]:
                j3 += 1
            sl = slice(k3, j3 + 1)
            if not (fj[sl].mean() >= 0.5 and tj[sl].mean() >= 0.5 and sup[sl].mean() >= 0.6):
                interior[sl] = False
            k3 = j3 + 1
        wall = (il ^ ir) | interior
        dangling = (il & ir & (fl == fr))
        # supported free-standing partitions inside one room (>= 0.8 m, score >= 0.5 along 70 %) stay as walls
        if dangling.any():
            k2 = 0
            while k2 < len(ss):
                if not dangling[k2]:
                    k2 += 1; continue
                j = k2
                while j + 1 < len(ss) and dangling[j + 1]:
                    j += 1
                if (j - k2 + 1) * RES >= 0.8 and (sup[k2:j + 1] >= 0.5).mean() >= 0.7 and onseg[k2:j + 1].all():
                    wall[k2:j + 1] = True
                k2 = j + 1
        ext_ = ~(il & ir)
        # contiguous wall stretches
        k2 = 0
        while k2 < len(ss):
            if not wall[k2]:
                k2 += 1; continue
            j = k2
            while j + 1 < len(ss) and wall[j + 1]:
                j += 1
            s0, s1 = ss[k2] - RES / 2, ss[j] + RES / 2
            if s1 - s0 < 0.3:
                k2 = j + 1; continue
            idx = np.arange(k2, j + 1)
            rooms_adj = sorted(set(int(v) for v in np.r_[fl[idx][il[idx]], fr[idx][ir[idx]]]))
            ztop = max([rz[f] for f in rooms_adj] or [zc])
            # holes
            hole = holev[idx]; ops = []
            cr = crossings(r, s0, s1)
            h0 = 0
            while h0 < len(idx):
                if not hole[h0]:
                    h0 += 1; continue
                h1 = h0
                while h1 + 1 < len(idx) and hole[h1 + 1]:
                    h1 += 1
                o0, o1 = ss[idx[h0]] - RES / 2, ss[idx[h1]] + RES / 2
                if o1 - o0 >= 0.5:
                    crossed = bool(((cr >= o0 - 0.2) & (cr <= o1 + 0.2)).any())
                    mid = idx[(h0 + h1) // 2]; exterior = bool(ext_[idx[h0:h1 + 1]].mean() > 0.5)
                    on_ext = not onseg[idx[h0:h1 + 1]].any()
                    # see-through: points 0.3-4 m behind the stretch (outer side), mid heights
                    outer_n = r["n"] if not il[mid] else -r["n"]
                    rel = plane_pts[:, :2] - (r["t"] * (o0 + o1) / 2 + r["n"] * r["off"])
                    alg = rel @ r["t"]; dep = rel @ outer_n
                    st_n = int(((np.abs(alg) < (o1 - o0) / 2) & (dep > 0.3) & (dep < 4.0) & (plane_pts[:, 2] > zf + 0.5) & (plane_pts[:, 2] < zf + 2.0)).sum())
                    see = st_n >= 30 * (o1 - o0)
                    is_op = crossed or (not exterior and on_ext) or (exterior and see)
                    if is_op:
                        # vertical extent from the wall-plane points
                        relp = plane_pts[:, :2] - r["n"] * r["off"]
                        inpl = (np.abs(relp @ r["n"]) < r["thick"] / 2 + 0.06) & ((plane_pts[:, :2] @ r["t"]) > o0) & ((plane_pts[:, :2] @ r["t"]) < o1)
                        zz = plane_pts[inpl, 2]
                        up = zz[zz > zf + 1.7]; top = float(np.percentile(up, 5)) if len(up) >= 5 else ztop
                        if top > ztop - 0.10:
                            top = ztop
                        sill = zf
                        if not crossed:
                            lw = zz[(zz < zf + 1.2)]
                            if len(lw) >= 5 * (o1 - o0) / 0.5:
                                sill = float(np.percentile(lw, 95))
                        if sill < zf + 0.10:
                            sill = zf
                        ops.append(dict(a0=float(o0), a1=float(o1), top=float(top), sill=float(sill), crossed=crossed, exterior=exterior,
                                        see_through_pts=st_n, kind=("door" if crossed or sill == zf else "window")))
                h0 = h1 + 1
            # build parts (extend ends by half thickness so corners close)
            e0, e1 = s0 - r["thick"] / 2, s1 + r["thick"] / 2
            cuts = [(e0, None)] + [(o["a0"], o) for o in ops] + [(e1, None)]
            pieces = []; cur = e0
            for o in ops:
                if o["a0"] - cur >= 0.05:
                    pieces.append((cur, o["a0"], zf, ztop))
                if o["top"] < ztop - 0.05:
                    pieces.append((o["a0"], o["a1"], o["top"], ztop))
                if o["sill"] > zf + 0.05:
                    pieces.append((o["a0"], o["a1"], zf, o["sill"]))
                cur = o["a1"]
            if e1 - cur >= 0.05:
                pieces.append((cur, e1, zf, ztop))
            if not pieces:
                k2 = j + 1; continue
            parts = []
            Rm = np.array([[r["t"][0], 0, r["n"][0]], [r["t"][1], 0, r["n"][1]], [0, 1.0, 0]])
            for b0, b1, z0, z1 in pieces:
                c2 = r["t"] * (b0 + b1) / 2 + r["n"] * r["off"]
                parts.append(dict(shape="box", center=[float(c2[0]), float(c2[1]), float((z0 + z1) / 2)], size=[float(b1 - b0), float(z1 - z0), float(r["thick"])],
                                  R=Rm.tolist()))
            solid = np.ones(len(idx), bool)
            for o in ops:
                solid &= ~((ss[idx] > o["a0"]) & (ss[idx] < o["a1"]))
            supp = float((sup[idx][solid] > 0.5).mean()) if solid.any() else 0.0
            exts = float(ext_[idx].mean())
            C = np.array([pp["center"] for pp in parts]); allc = []
            for pp in parts:
                hl = np.array(pp["size"]) / 2; Rr = np.array(pp["R"])
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz in (-1, 1):
                            allc.append(np.array(pp["center"]) + Rr @ (hl * [sx, sy, sz]))
            allc = np.array(allc); bmin, bmax = allc.min(0), allc.max(0)
            o_ = dict(id=None, category="wall", kind="stuff",
                      boxes=[dict(frame=-1, center=((bmin + bmax) / 2).tolist(), size=(bmax - bmin).tolist(), R=np.eye(3).tolist())],
                      parts=parts, src="sfx_mps_semidense_shell")
            inf = supp < 0.30
            ev = (f"{'exterior' if exts > 0.5 else 'interior'} wall of room(s) {['r%d' % rooms_adj.index(f) if False else f for f in rooms_adj]}; "
                  f"line from {r['faces']}-sided MPS wall points (dir {r['dir']:.1f} deg); MPS points on {supp:.0%} of its solid length; "
                  f"{len(ops)} opening(s): " + ", ".join(f"{o['kind']} {o['a1'] - o['a0']:.2f} m ({'walked through' if o['crossed'] else ('seen through' if o['exterior'] else 'gap between wall pieces')})" for o in ops))
            if inf:
                o_["inferred"] = True
                o_["evidence"] = ("no / few MPS points on this stretch; it is the boundary of a room the trajectories walked or saw, so the room is closed here. " + ev)
            else:
                o_["evidence"] = ev
            wall_objs.append(dict(obj=o_, rooms=rooms_adj, len=float(s1 - s0), supp=supp, inferred=inf, ops=ops, run=k, exterior=exts > 0.5))
            k2 = j + 1
    # ids + floors + ceilings
    fid = {r["face"]: i for i, r in enumerate(rooms)}
    for i, r in enumerate(rooms):
        poly = r["poly"]
        objs.append(dict(id=nid(f"sfx_floor_l{lv}_r{i}"), category="floor", kind="stuff", poly=[[float(x), float(y), float(zf)] for x, y in poly], thickness=0.05,
                         src="sfx_mps_semidense_shell", evidence=f"room r{i} ({r['area']:.1f} m2, {r['why']}); floor height = MPS point mode"))
        c = dict(id=nid(f"sfx_ceiling_l{lv}_r{i}"), category="ceiling", kind="stuff", poly=[[float(x), float(y), float(r["zc"])] for x, y in poly], thickness=0.05,
                 src="sfx_mps_semidense_shell")
        if r["zc_inferred"]:
            c["inferred"] = True; c["evidence"] = f"room r{i}: < 30 MPS points 2-4 m above the floor; storey ceiling height used"
        else:
            c["evidence"] = f"room r{i}: ceiling height = upper MPS point mode ({r['n_ceiling_pts']} pts)"
        objs.append(c)
    for wi, w in enumerate(wall_objs):
        w["obj"]["id"] = nid(f"sfx_wall_l{lv}_{wi}")
        w["obj"]["evidence"] = w["obj"]["evidence"].replace("room(s) " + str(w["rooms"]), "room(s) " + ",".join(f"r{fid[f]}" for f in w["rooms"] if f in fid))
        objs.append(w["obj"])
    ALL["rooms"] += [dict(level=lv, id=f"r{i}", area=round(r["area"], 2), zc=round(r["zc"], 3), why=r["why"]) for i, r in enumerate(rooms)]
    ALL["walls"] += [dict(level=lv, id=w["obj"]["id"], len=round(w["len"], 2), supp=round(w["supp"], 2), inferred=w["inferred"], exterior=w["exterior"],
                          openings=[dict((k_, (round(v, 2) if isinstance(v, float) else v)) for k_, v in o.items()) for o in w["ops"]]) for w in wall_objs]
    FJ = np.zeros((H, W), np.float32); ijf = px(QF); okf = inb(ijf); np.add.at(FJ, (ijf[okf, 1], ijf[okf, 0]), 1)
    topinfo.append(dict(FJ=FJ, cands=cands, lv=lv, lo=lo, W=W, H=H, score=score, s_up=s_up, wallc=wallc, ZCL=ZCL, rooms=rooms, walls=wall_objs, runs=runs, T2=T2, zf=zf, zc=zc, lab=lab2, inside=inside))

# ---------------------------------------------------------------- write
nw = sum(1 for o in objs if o["category"] == "wall"); ninf = sum(1 for o in objs if o["category"] == "wall" and o.get("inferred"))
wl = sum(w["len"] for w in ALL["walls"]); wl_inf = sum(w["len"] for w in ALL["walls"] if w["inferred"])
nop = sum(len(w["openings"]) for w in ALL["walls"])
note = (f"Shell rebuilt from MPS semidense ground-truth points of all {len(M['traj_names']) if 'traj_names' in M.files else 1} recordings at {L} (shared MPS world): wall directions, lines, "
        f"floor and ceiling heights all fitted on the points; {len(ALL['rooms'])} closed rooms on storey(s) {use}, {nw} walls "
        f"({ninf} inferred = {wl_inf / max(wl, 1e-9):.0%} of wall length, closing rooms where the points are sparse), {nop} door/window openings "
        f"(holes in the wall points that a trajectory walks through or that are seen through).")
res = dict(objects=objs, note=note)
json.dump(res, open(f"{OD}/structure_fix.json", "w"), indent=1)   # published to OUT/starts/<key>/ after the visual check
LOG.update(dict(key=key, n_rooms=len(ALL["rooms"]), n_walls=nw, n_inferred=ninf, wall_len=round(wl, 2), inferred_len_frac=round(wl_inf / max(wl, 1e-9), 3),
                n_openings=nop, rooms=ALL["rooms"], walls=ALL["walls"], time=(time.strftime("%Y-%m-%d %H:%M:%S") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None)))
json.dump(LOG, open(f"{OD}/fit.json", "w"), indent=1)
import pickle
pickle.dump(topinfo, open(f"{OD}/topinfo.pkl", "wb"))
print(json.dumps({k: v for k, v in LOG.items() if k not in ("rooms", "walls")}, indent=None))
