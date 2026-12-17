#!/usr/bin/env python
"""ground_fill: top-down ground hole fill layer (4th layer of the new gold), extends object_tmpl/ground_patch.py (camera-view only)
to a full top-down coverage.
Region  = (<= BUF m of the camera path, xy) U convex hull of all existing ground polygons, minus building / wall footprints (bld layer + base).
Holes   = region cells (RR m raster) with no ground-class polygon (road / sidewalk / terrain / marking / crosswalk / curb / ...).
Height  = known heights: existing ground top (polygon plane) on the boundary of the holes + measured LiDAR ground cells (_adref ground.npz, 1 m
          median, >= 3 pts) that are > ADJ m from existing ground; linear interpolation (scipy griddata) of those, nearest outside the hull.
          per-cell source: 'adjacent' (<= ADJ m from existing ground -> extends it), 'lidar' (LiDAR cell present), 'interp' (neither).
Pieces  = hole mask dilated by 0.5 m (seam overlap under the existing ground), quadtree tiles (TILE m, split while the per-tile plane misfits
          > 0.12 m, down to 4 m); per tile one plane, lowered so it is >= 2 cm under every existing ground top inside the piece (never covers
          markings, never pokes up through a neighbour).  Pieces < 0.5 m^2 are not emitted (no specks).  category terrain, inferred=true.
  python ground_fill.py --key K --out DIR [--bld BLD.json] [--drop ids]  ->  DIR/{fill.json, scene_filled.json, report.json, cov_top.png}"""
import argparse, json, os, sys, time
import numpy as np, cv2
from scipy import ndimage
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
P = os.environ["V2B_PROJ"]; G = f"{P}/blockout/gold_seqrun_v20"; V2 = f"{G}/v2far"
GROUND = {"road", "sidewalk", "terrain", "marking", "crosswalk", "curb", "parking", "driveway", "ground", "lane", "median", "grass", "bike lane"}


def box_xy(c, R, s):
    c = np.asarray(c, float); R = np.asarray(R, float); s = np.asarray(s, float)
    d = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * s
    return (c + d @ R.T)[:, :2]


def footprints(sc):
    out = []
    for o in sc["objects"]:
        c = str(o.get("category", "")).lower()
        if c not in ("building", "wall"):
            continue
        if "poly" in o:
            q = np.asarray(o["poly"], float)[:, :2]
            if len(q) >= 3:
                out.append(q)
            elif c == "wall" and len(q) == 2:
                d = q[1] - q[0]; n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-6) * max(float(o.get("thickness", 0.2)), 0.2) / 2
                out.append(np.array([q[0] + n, q[1] + n, q[1] - n, q[0] - n]))
        else:
            for p in (o.get("parts") or [])[:4000]:
                out.append(cv2.convexHull(box_xy(p["center"], p.get("R", np.eye(3)), p["size"]).astype(np.float32))[:, 0, :])
            if not o.get("parts"):
                for b in (o.get("boxes") or [])[:1]:
                    out.append(cv2.convexHull(box_xy(b["center"], b.get("R", np.eye(3)), b["size"]).astype(np.float32))[:, 0, :])
    return out


def plane(q):
    A = np.c_[q[:, :2], np.ones(len(q))]
    try:
        return np.linalg.lstsq(A, q[:, 2], rcond=None)[0]
    except Exception:
        return np.array([0, 0, q[:, 2].mean()])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--out", required=True); ap.add_argument("--scene", default="")
    ap.add_argument("--bld", default=""); ap.add_argument("--buf", type=float, default=60.0); ap.add_argument("--rr", type=float, default=0.25)
    ap.add_argument("--adj", type=float, default=3.0); ap.add_argument("--tile", type=float, default=48.0); ap.add_argument("--drop", default=""); ap.add_argument("--tol", type=float, default=0.25); ap.add_argument("--close", type=float, default=0.0); ap.add_argument("--tmin", type=float, default=1.5); ap.add_argument("--island_off", type=float, default=0.3); ap.add_argument("--mark_tol", type=float, default=0.3); ap.add_argument("--mark_lift", type=int, default=1); ap.add_argument("--ztol", type=float, default=99.0); ap.add_argument("--use_lidar", type=int, default=1); ap.add_argument("--min_piece", type=float, default=2.0); ap.add_argument("--hullmax", type=float, default=100.0)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); RR = a.rr
    S = a.scene or json.load(open(f"{G}/vehicle_tmpl/picks_map.json"))["picks"][a.key]
    sc = json.load(open(S))
    B = a.bld or f"{G}/gold_v2_bld/v3_all121/{a.key}/final/scene.json"
    fps = footprints(json.load(open(B))) if os.path.exists(B) else footprints(sc)      # the NEW building layer footprints (pushed-back volumes)
    cams = np.array([np.array(f["c2w"], float)[:3, 3] for f in sc["frames"]])
    gp = [o for o in sc["objects"] if "poly" in o and str(o.get("category", "")).lower() in GROUND and len(o["poly"]) >= 3]
    gq = [np.asarray(o["poly"], float) for o in gp]
    allv = np.concatenate([q[:, :2] for q in gq]) if gq else cams[:, :2]
    allv = allv[cKDTree(cams[:, :2]).query(allv)[0] <= a.hullmax]          # hull term: existing ground within HULLMAX m of the path
    lo = np.minimum(allv.min(0), cams[:, :2].min(0) - a.buf) - 2; hi = np.maximum(allv.max(0), cams[:, :2].max(0) + a.buf) + 2
    W, H = (np.ceil((hi - lo) / RR).astype(int) + 1)
    pix = lambda q: np.round((np.asarray(q)[:, :2] - lo) / RR - 0.5).astype(np.int32)
    # existing ground: index raster (highest top wins), plane per polygon
    order = np.argsort([float(q[:, 2].mean()) + float(o.get("height", 0) or 0) for q, o in zip(gq, gp)])
    idx = np.full((H, W), -1, np.int32); PL = np.zeros((len(gq), 3))
    for i in order:
        q = gq[i]; PL[i] = plane(q); PL[i, 2] += float(gp[i].get("height", 0) or 0)
        cv2.fillPoly(idx, [pix(q)], int(i))
    Cov = idx >= 0
    yy, xx = np.mgrid[0:H, 0:W]; X = lo[0] + (xx + 0.5) * RR; Y = lo[1] + (yy + 0.5) * RR
    Zt = np.full((H, W), np.nan); ci = idx[Cov]; Zt[Cov] = PL[ci, 0] * X[Cov] + PL[ci, 1] * Y[Cov] + PL[ci, 2]
    # ---- v5: disconnected far islands (map crossings / sidewalks / crosswalks) -> align to the main ground; markings onto their road
    changed = {}
    Cm0 = np.ones((H, W), np.uint8)
    for p in pix(cams):
        Cm0[min(max(p[1], 0), H - 1), min(max(p[0], 0), W - 1)] = 0
    dcam0 = cv2.distanceTransform(Cm0, cv2.DIST_L2, 5) * RR
    GlI = np.asarray(np.load(f"{V2}/_adref/{a.key}/ground.npz")["G"], float)[:, :3] if os.path.exists(f"{V2}/_adref/{a.key}/ground.npz") else np.zeros((0, 3))
    kdl = cKDTree(GlI[:, :2]) if len(GlI) else None
    lab, nlab = ndimage.label(cv2.dilate(Cov.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & True)
    lab = np.where(Cov, lab, 0)
    islands = []
    if nlab > 1:
        near = np.bincount(lab[(dcam0 <= 25) & Cov], minlength=nlab + 1); near[0] = 0
        mainc = int(np.argmax(near)) if near.max() > 0 else int(np.argmax(np.bincount(lab.ravel())[1:]) + 1)
        mm = lab == mainc; be = mm & ~cv2.erode(mm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        kM = np.c_[X[be], Y[be], Zt[be]]
        if len(kM) > 30000:
            kM = kM[np.random.default_rng(2).choice(len(kM), 30000, replace=False)]
        kdm = cKDTree(kM[:, :2])
        obj_comp = {}
        for i in range(len(gq)):
            cc_ = lab[idx == i]
            if len(cc_):
                obj_comp[i] = int(np.bincount(cc_).argmax())
        for c_ in range(1, nlab + 1):
            if c_ == mainc:
                continue
            m = lab == c_; ncell = int(m.sum())
            if ncell * RR * RR < 1.0:
                continue
            xs, ys, zs_ = X[m], Y[m], Zt[m]
            if ncell > 4000:
                s_ = np.random.default_rng(3).choice(ncell, 4000, replace=False); xs, ys, zs_ = xs[s_], ys[s_], zs_[s_]
            dM, jM = kdm.query(np.c_[xs, ys], k=min(16, len(kM))); w_ = 1.0 / np.maximum(dM, 0.25) ** 2; zm = (kM[jM, 2] * w_).sum(1) / w_.sum(1)
            lsup = None
            if kdl is not None:                       # the island's own height supported by LiDAR ground (<= 0.3 m) -> keep it
                dl, jl = kdl.query(np.c_[xs, ys]); okl = dl <= 1.0
                if okl.sum() >= max(5, 0.2 * len(xs)):
                    lsup = float(np.median(np.abs(zs_[okl] - GlI[jl[okl], 2])))
                    zm = np.where(okl, GlI[jl, 2], zm)                         # LiDAR ground where measured, main-ground IDW elsewhere
            off = float(np.median(zm - zs_))
            info = dict(comp=c_, area_m2=round(ncell * RR * RR, 1), offset_m=round(off, 3), lidar_dev=None if lsup is None else round(lsup, 3),
                        dist_main_m=round(float(np.median(dM[:, 0])), 1))
            if lsup is not None and lsup < 0.3:
                info["action"] = "keep (LiDAR supported)"
            elif abs(off) >= a.island_off:
                info["action"] = "shift"
                for i, cc_ in obj_comp.items():
                    if cc_ == c_:
                        o = gp[i]
                        for v in o["poly"]:
                            v[2] = round(float(v[2]) + off, 4)
                        gq[i] = np.asarray(o["poly"], float); changed[o["id"]] = f"island shift {off:+.2f} m"
            else:
                info["action"] = "keep (offset < %.1f m)" % a.island_off
            islands.append(info)
    # markings / crosswalks: z onto the road (non-marking ground) under them (+1 cm); none under -> nearest non-marking ground
    nm = [i for i, o in enumerate(gp) if str(o.get("category", "")).lower() not in ("marking", "crosswalk")]
    idn = np.full((H, W), -1, np.int32); PLn = np.zeros((len(gq), 3))
    for i in [j for j in np.argsort([float(q[:, 2].mean()) for q in gq]) if j in set(nm)]:
        PLn[i] = plane(gq[i]); PLn[i, 2] += float(gp[i].get("height", 0) or 0); cv2.fillPoly(idn, [pix(gq[i])], int(i))
    if (idn >= 0).any():
        dn_, (ny_, nx_) = ndimage.distance_transform_edt(idn < 0, return_indices=True)
        Mn = idn >= 0; Ztn = np.full((H, W), np.nan); cn = idn[Mn]; Ztn[Mn] = PLn[cn, 0] * X[Mn] + PLn[cn, 1] * Y[Mn] + PLn[cn, 2]
        for i, o in enumerate(gp):
            if str(o.get("category", "")).lower() not in ("marking", "crosswalk"):
                continue
            # v8: only floating marks (median off its ground by > MARK_TOL) move, as one rigid z shift so the mark lies 1 cm over the
            # HIGHEST non-marking ground anywhere under its footprint (R12); marks over no ground go to the nearest top.
            q = gq[i]; pp = pix(q); mk = np.zeros((H, W), np.uint8)
            x0_, y0_ = np.maximum(pp.min(0), 0); x1_, y1_ = np.minimum(pp.max(0), [W - 1, H - 1])
            if x1_ < x0_ or y1_ < y0_:
                continue
            sub = np.zeros((y1_ - y0_ + 1, x1_ - x0_ + 1), np.uint8); cv2.fillPoly(sub, [pp - [x0_, y0_]], 1); yy_, xx_ = np.nonzero(sub); yy_ += y0_; xx_ += x0_
            if not len(yy_):
                yy_, xx_ = np.clip(pp[:, 1], 0, H - 1), np.clip(pp[:, 0], 0, W - 1)
            pm = plane(q); zmk = pm[0] * X[yy_, xx_] + pm[1] * Y[yy_, xx_] + pm[2]
            under = Ztn[yy_, xx_]; has = np.isfinite(under)
            if has.any():
                need = float(np.max(under[has] - zmk[has])) + 0.01; offm = float(np.median(under[has] - zmk[has]))
            else:
                continue                                   # v9: marks over no ground are placed on the fill surface after the fill
            if abs(offm) <= a.mark_tol and not (has.any() and need > 0.005 and a.mark_lift):     # also lift marks that sink under ground (R12)
                continue
            if abs(offm) <= a.mark_tol:
                offm = need
            for v in o["poly"]:
                v[2] = round(float(v[2]) + need, 4)
            gq[i] = np.asarray(o["poly"], float); changed[o["id"]] = changed.get(o["id"], "") + f" floating mark {need:+.2f} m onto its ground"
    if changed:                                         # rebuild the rasters on the aligned ground
        order = np.argsort([float(q[:, 2].mean()) + float(o.get("height", 0) or 0) for q, o in zip(gq, gp)])
        idx = np.full((H, W), -1, np.int32); PL = np.zeros((len(gq), 3))
        for i in order:
            q = gq[i]; PL[i] = plane(q); PL[i, 2] += float(gp[i].get("height", 0) or 0); cv2.fillPoly(idx, [pix(q)], int(i))
        Cov = idx >= 0; Zt = np.full((H, W), np.nan); ci = idx[Cov]; Zt[Cov] = PL[ci, 0] * X[Cov] + PL[ci, 1] * Y[Cov] + PL[ci, 2]
    # region
    Rg = np.zeros((H, W), np.uint8)
    if len(allv) >= 3:
        cv2.fillPoly(Rg, [pix(cv2.convexHull(allv.astype(np.float32))[:, 0, :])], 1)
    Cm = np.ones((H, W), np.uint8); cp = pix(cams)
    for p in cp:
        Cm[min(max(p[1], 0), H - 1), min(max(p[0], 0), W - 1)] = 0
    dcam = cv2.distanceTransform(Cm, cv2.DIST_L2, 5) * RR
    Rg |= (dcam <= a.buf).astype(np.uint8)
    Bm = np.zeros((H, W), np.uint8)
    for q in fps:
        cv2.fillPoly(Bm, [pix(q)], 1)
    Reg = (Rg > 0) & (Bm == 0)
    CovN = np.zeros((H, W), bool)                     # v9: a marking alone is not ground (a mark over nothing is a hole to fill)
    for i, o in enumerate(gp):
        if str(o.get("category", "")).lower() not in ("marking", "crosswalk"):
            m_ = np.zeros((H, W), np.uint8); cv2.fillPoly(m_, [pix(gq[i])], 1); CovN |= m_.astype(bool)
    Hole = Reg & ~CovN
    cov_before = float((Cov & Reg).sum() / max(Reg.sum(), 1))
    # hole causes: seam (component <= 0.5 m from both sides: thin crack between polygons), enclosed (not touching the region / footprint
    # border: unpaved median / green belt / removed-object scar), edge (reaches the outer border of the region: ground not laid that far)
    hl, nh = ndimage.label(Hole); cause = dict(seam=0.0, enclosed=0.0, edge=0.0)
    if nh:
        dt = ndimage.distance_transform_edt(Hole) * RR; mx = ndimage.maximum(dt, hl, np.arange(1, nh + 1))
        outer = ~Reg & (Bm == 0); touch = np.zeros(nh + 1, bool)
        touch[np.unique(hl[cv2.dilate(outer.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (hl > 0)])] = True
        ar = np.bincount(hl.ravel(), minlength=nh + 1) * RR * RR
        for c_ in range(1, nh + 1):
            cause["seam" if mx[c_ - 1] <= 0.5 else ("edge" if touch[c_] else "enclosed")] += ar[c_]
    cause = {k: round(v, 1) for k, v in cause.items()}
    # known heights
    dg, (iy, ix) = ndimage.distance_transform_edt(~Cov, return_indices=True); dg = dg * RR
    Gl = np.asarray(np.load(f"{V2}/_adref/{a.key}/ground.npz")["G"], float)[:, :3] if os.path.exists(f"{V2}/_adref/{a.key}/ground.npz") else np.zeros((0, 3))
    lid = np.full((H, W), np.nan)
    if len(Gl):
        gi = np.floor((Gl[:, 0] - lo[0])).astype(int); gj = np.floor((Gl[:, 1] - lo[1])).astype(int)   # 1 m cells
        nx, ny = int((hi[0] - lo[0])) + 2, int((hi[1] - lo[1])) + 2; ok = (gi >= 0) & (gj >= 0) & (gi < nx) & (gj < ny)
        lin = gj[ok] * nx + gi[ok]; zs = Gl[ok, 2]; o_ = np.argsort(lin); lin, zs = lin[o_], zs[o_]
        uq, st, cnt = np.unique(lin, return_index=True, return_counts=True)
        Z1 = np.full(nx * ny, np.nan); med = np.array([np.median(zs[s:s + c]) for s, c in zip(st, cnt)]); Z1[uq[cnt >= 3]] = med[cnt >= 3]
        Z1 = Z1.reshape(ny, nx); lid = Z1[np.clip((Y - lo[1]).astype(int), 0, ny - 1), np.clip((X - lo[0]).astype(int), 0, nx - 1)]
    Hd = cv2.dilate(Hole.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (Bm == 0)          # +1 cell seam band
    kc = max(1, int(round(a.close / RR))) | 1 if a.close > 0 else 1                                                             # merge slivers into few big pieces
    Hd = (cv2.morphologyEx(Hd.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kc, kc), np.uint8)).astype(bool) | Hd) & (Bm == 0) & (Rg > 0)
    edge = Cov & cv2.dilate(Hole.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    kE = np.c_[X[edge], Y[edge], Zt[edge]]
    if len(kE) > 60000:
        kE = kE[np.random.default_rng(0).choice(len(kE), 60000, replace=False)]
    lm = np.isfinite(lid) & Hole & (dg > a.adj) & (a.use_lidar > 0); kL = np.c_[X[lm], Y[lm], lid[lm]]
    if len(kL) > 40000:
        kL = kL[np.random.default_rng(1).choice(len(kL), 40000, replace=False)]
    if len(kL) and len(kE):          # LiDAR cells must agree with the nearby existing ground within the slope band (rejects bridge decks / tops)
        dd, jj = cKDTree(kE[:, :2]).query(kL[:, :2]); kL = kL[np.abs(kL[:, 2] - kE[jj, 2]) <= np.minimum(0.5 + 0.05 * dd, 1.5)]
    # contact evidence: things that stand on the ground (people every frame, vehicles, tree trunks, lamp poles) -> their lowest point is
    # the ground height there (keeps R01 / R10 consistent: a person / trunk standing in a hole gets the ground under its feet)
    kO = []
    for o in sc["objects"]:
        c = str(o.get("category", "")).lower(); kd = o.get("kind")
        if not (kd == "human" or c in ("person", "pedestrian", "car", "truck", "bus", "van", "trailer", "vehicle", "tree", "palm", "street lamp", "pole", "bicycle", "motorcycle")):
            continue
        if o.get("parts"):
            pts = np.concatenate([box_xy(p["center"], p.get("R", np.eye(3)), p["size"]) for p in o["parts"]])
            zb = min(float(np.asarray(p["center"])[2]) - 0.5 * float(np.asarray(p["size"])[2]) for p in o["parts"]); kO.append([*pts.mean(0), zb])
        else:
            bx = o.get("boxes") or []
            for b in bx[::max(1, len(bx) // 40)]:
                cc = np.asarray(b["center"], float); sz = np.asarray(b["size"], float); Rm = np.asarray(b.get("R", np.eye(3)), float)
                zb = float(cc[2] - 0.5 * np.abs(Rm[2]) @ sz); kO.append([cc[0], cc[1], zb])
    kO = np.array(kO).reshape(-1, 3)
    if len(kO) and len(kE):          # only near-ground contacts (rejects anything parked on a structure / mis-placed far off the ground)
        dd, jj = cKDTree(kE[:, :2]).query(kO[:, :2]); kO = kO[np.abs(kO[:, 2] - kE[jj, 2]) <= np.minimum(0.5 + 0.05 * dd, 1.5)]
        hx = np.clip(((kO[:, 0] - lo[0]) / RR).astype(int), 0, W - 1); hy = np.clip(((kO[:, 1] - lo[1]) / RR).astype(int), 0, H - 1)
        kO = kO[Hole[hy, hx]]                                          # only where there is no existing ground
    K = np.concatenate([kE] + ([kL] if len(kL) else []) + ([kO] if len(kO) else []))
    q = np.c_[X[Hd], Y[Hd]]
    # smooth inverse-distance interpolation (k nearest known heights) -> no Voronoi steps far from the evidence
    dK, jK = cKDTree(K[:, :2]).query(q, k=min(24, len(K)), workers=16); w = 1.0 / np.maximum(dK, 0.25) ** 2
    zi = (K[jK, 2] * w).sum(1) / w.sum(1)
    Zf = np.full((H, W), np.nan); Zf[Hd] = zi
    src = np.full((H, W), 0, np.uint8); src[Hole & (dg <= a.adj)] = 1; src[Hole & (dg > a.adj) & np.isfinite(lid)] = 2; src[Hole & (dg > a.adj) & ~np.isfinite(lid)] = 3
    # ceiling: >= 2 cm below any existing top within 0.5 m
    Ztc = np.where(Cov, Zt, np.inf); ceil_ = ndimage.minimum_filter(Ztc, size=3) - 0.02
    Zfs = np.where(np.isfinite(Zf), Zf, np.nanmean(Zf) if np.isfinite(Zf).any() else 0.0)
    drop = set(x for x in a.drop.split(",") if x)
    pieces = []; T0 = int(round(a.tile / RR)); Tmin = int(round(a.tmin / RR))

    def emit(x0, y0, T):
        # v4: no plane / no overlap-under-islands; pieces = the hole cells (+1 cell seam band); per-vertex z on the interpolated
        # height field (continuous with every neighbouring edge, R05), 2 cm under any existing top at the seam band.  A tile whose piece
        # encloses an existing island / footprint is split (quadtree) so no piece ever spans over existing ground.
        sub = Hd[y0:y0 + T, x0:x0 + T]
        if not sub.any():
            return
        if T > int(round(3.0 / RR)):
            zz = Zfs[y0:y0 + T, x0:x0 + T][sub]; xx_ = X[y0:y0 + T, x0:x0 + T][sub]; yy_ = Y[y0:y0 + T, x0:x0 + T][sub]
            A_ = np.c_[xx_, yy_, np.ones(len(xx_))]; r_ = np.abs(A_ @ np.linalg.lstsq(A_, zz, rcond=None)[0] - zz)
            if len(r_) > 20 and np.percentile(r_, 95) > a.ztol:
                h = T // 2
                for dx in (0, h):
                    for dy in (0, h):
                        emit(x0 + dx, y0 + dy, (T - h) if (dx or dy) else h)
                return
        m8 = np.ascontiguousarray(sub.astype(np.uint8))
        cts, hier = cv2.findContours(m8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        has_hole = hier is not None and any(hh[3] >= 0 and cv2.contourArea(c_) * RR * RR >= 0.25 for c_, hh in zip(cts, hier[0]))
        if has_hole and T > Tmin:
            h = T // 2
            for dx in (0, h):
                for dy in (0, h):
                    emit(x0 + dx, y0 + dy, h if (dx == 0 and dy == 0) else h + (T - 2 * h) * 0) if False else emit(x0 + dx, y0 + dy, (T - h) if (dx or dy) else h)
            return
        for ct, hh in zip(cts, hier[0]):
            if hh[3] >= 0:
                continue
            apx = cv2.approxPolyDP(ct, 0.6, True)[:, 0, :]
            if len(apx) < 3:
                continue
            poly2 = (apx.astype(float) + [x0, y0] + 0.5) * RR + lo
            area = float(0.5 * abs(np.dot(poly2[:, 0], np.roll(poly2[:, 1], 1)) - np.dot(poly2[:, 1], np.roll(poly2[:, 0], 1))))
            if area < a.min_piece:
                continue
            dense = []
            for p0, p1 in zip(poly2, np.roll(poly2, -1, 0)):
                m_ = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / 1.5)))
                dense += [p0 + (p1 - p0) * t for t in np.arange(m_) / m_]
            poly2 = np.array(dense)
            gx = np.clip(((poly2[:, 0] - lo[0]) / RR).astype(int), 0, W - 1); gy = np.clip(((poly2[:, 1] - lo[1]) / RR).astype(int), 0, H - 1)
            zv = Zfs[gy, gx] - 0.02; cv_ = ceil_[gy, gx]; zv = np.where(np.isfinite(cv_), np.minimum(zv, cv_), zv)
            mk = np.zeros_like(m8); cv2.fillPoly(mk, [apx], 1); ss = src[y0:y0 + T, x0:x0 + T][mk.astype(bool)]; ns = np.bincount(ss, minlength=4)
            pieces.append(dict(id=f"gfill_{len(pieces):04d}", category="terrain", kind="stuff",
                               poly=[[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for (x, y), z in zip(poly2, zv)],
                               thickness=0.1, inferred=True,
                               provenance=dict(layer="ground_fill_v23", rule="top-down ground hole fill (physical continuity of the ground); per-vertex z on the interpolated ground height field (adjacent edge heights + LiDAR ground, IDW), 2 cm under any existing top at the seam",
                                               cells=dict(adjacent_extend=int(ns[1]), lidar=int(ns[2]), interp=int(ns[3]), seam_band=int(ns[0])),
                                               tile_m=round(T * RR, 1), area_m2=round(area, 2))))

    for y0 in range(0, H, T0):
        for x0 in range(0, W, T0):
            emit(x0, y0, T0)
    dropped = [p["id"] for p in pieces if p["id"] in drop]; pieces = [p for p in pieces if p["id"] not in drop]
    # v9: marks vs the fill (R12): fill surface raster (per-piece plane + 3 cm), marks over no road go onto the fill surface (+1 cm);
    # any mark lower than the highest ground under it (existing or fill) is lifted rigidly to 1 cm above it
    Fz = np.full((H, W), -np.inf)
    for p in pieces:
        q = np.asarray(p["poly"], float); pl_ = plane(q); mk_ = np.zeros((H, W), np.uint8); cv2.fillPoly(mk_, [pix(q)], 1); mm_ = mk_.astype(bool)
        Fz[mm_] = np.maximum(Fz[mm_], pl_[0] * X[mm_] + pl_[1] * Y[mm_] + pl_[2] + 0.03)
    ZtN = np.full((H, W), -np.inf)
    for i in np.argsort([float(q[:, 2].mean()) for q in gq]):
        if str(gp[i].get("category", "")).lower() in ("marking", "crosswalk"):
            continue
        q = gq[i]; mk_ = np.zeros((H, W), np.uint8); cv2.fillPoly(mk_, [pix(q)], 1); mm_ = mk_.astype(bool)
        ZtN[mm_] = np.maximum(ZtN[mm_], PL[i, 0] * X[mm_] + PL[i, 1] * Y[mm_] + PL[i, 2])
    Gtop = np.maximum(Fz, ZtN)
    for i, o in enumerate(gp):
        if str(o.get("category", "")).lower() not in ("marking", "crosswalk"):
            continue
        q = gq[i]; mk_ = np.zeros((H, W), np.uint8); cv2.fillPoly(mk_, [pix(q)], 1); yy_, xx_ = np.nonzero(mk_)
        if not len(yy_):
            continue
        pm = plane(q); zmk = pm[0] * X[yy_, xx_] + pm[1] * Y[yy_, xx_] + pm[2]; sh = 0.0
        if not np.isfinite(ZtN[yy_, xx_]).any():                 # over no road: onto the filled surface
            sh = float(np.median(Zfs[yy_, xx_] - zmk)) + 0.01 - 0.02
        gt = Gtop[yy_, xx_]; ok_ = np.isfinite(gt)
        if ok_.any():
            gap = float(np.max(gt[ok_] - (zmk[ok_] + sh)))
            if gap > -0.012:
                sh = sh + gap + 0.015
        if abs(sh) > 0.003:
            for v in o["poly"]:
                v[2] = round(float(v[2]) + sh, 4)
            changed[o["id"]] = changed.get(o["id"], "") + f" mark onto ground/fill {sh:+.2f} m"
    # top-down coverage after
    Fm = np.zeros((H, W), np.uint8)
    for p in pieces:
        cv2.fillPoly(Fm, [pix(np.asarray(p["poly"]))], 1)
    After = (Cov | (Fm > 0)) & Reg
    cov_after = float(After.sum() / max(Reg.sum(), 1))
    lab, nl = ndimage.label(Reg & ~After); sz = np.bincount(lab.ravel())[1:] * RR * RR
    out = json.loads(json.dumps(sc)); out["objects"] = out["objects"] + pieces
    json.dump(out, open(f"{a.out}/scene_filled.json", "w"))
    json.dump(dict(key=a.key, base=S, objects=pieces, changed_base_ids=changed), open(f"{a.out}/fill.json", "w"))
    vis = np.zeros((H, W, 3), np.uint8); vis[Reg] = (60, 60, 60); vis[Cov] = (160, 160, 160); vis[(Fm > 0) & ~Cov] = (60, 200, 60); vis[Reg & ~After] = (0, 0, 255); vis[Bm > 0] = (200, 120, 40)
    cv2.imwrite(f"{a.out}/cov_top.png", cv2.flip(vis, 0)[:, :, :] if True else vis)
    areas = [p["provenance"]["area_m2"] for p in pieces]
    rep = dict(key=a.key, base=S, rr=RR, region_m2=round(float(Reg.sum() * RR * RR), 1), hole_m2_before=round(float(Hole.sum() * RR * RR), 1),
               topdown_cov_before=round(cov_before, 4), hole_cause_m2=cause, topdown_cov_after=round(cov_after, 4), uncovered_blobs=int(nl),
               uncovered_blobs_ge1m2=int((sz >= 1).sum()), n_pieces=len(pieces), pieces_lt_0p5m2=int(sum(x < 0.5 for x in areas)),
               pieces_lt_2m2=int(sum(x < 2 for x in areas)), tiles_m={str(t): sum(p["provenance"]["tile_m"] == t for p in pieces) for t in sorted(set(p["provenance"]["tile_m"] for p in pieces))}, fill_area_m2=round(float(sum(areas)), 1), dropped=dropped,
               n_contact_pts=int(len(kO)), changed_base=len(changed), islands=islands, cells_src=dict(adjacent=int((src == 1).sum()), lidar=int((src == 2).sum()), interp=int((src == 3).sum())), sec=round(time.time() - t0, 1))
    json.dump(rep, open(f"{a.out}/report.json", "w"), indent=1)
    print("done", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
