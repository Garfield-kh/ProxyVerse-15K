#!/usr/bin/env python
"""fix_all_v2_v21 ground fix, version 2 (follow-up of fix_all_v21).
Region layout (road / curb / sidewalk / terrain) = fix_ground.py v1 with three changes; heights are new.
  regions  : v1 region algebra, plus
             (3) curb line: per 5 m of every road edge the face is MEASURED (Waymo lidar_seg curb points, else the LiDAR height step
                 across the edge); the map edge line is only kept where nothing is measured (occluded by cars / trees); the offset is
                 smoothed along the edge so curb / sidewalk stay parallel and smooth.
             (5) class: terrain cells whose evidence says paved are turned into road / sidewalk (Waymo lidar_seg road/lane-marker ->
                 road; sidewalk -> sidewalk; else structure layer (adref surfaces) + photo seg (points_static_sem) ; nuScenes map
                 drivable area -> road). Only green -> paved, never the other way.
             (4) footpaths: delivered sidewalk geometry that v1 dropped is put back where LiDAR sidewalk seg (Waymo 22/20; nuScenes:
                 map walkway) is present and the photo seg does not say green; outline = delivered geometry cut to the point-cloud
                 extent, simplified to straight edges (no default width).
  heights  : (1) each category (road / sidewalk+curb / terrain) has its OWN smooth field fitted only to its own LiDAR points (Waymo:
                 also its own lidar_seg labels), so slope breaks at curbs / kerb ramps are kept; per 2 m cell the LiDAR layer nearest
                 to the delivered surface is used (overpass / two-level places); where a category has no LiDAR within 2 m the height
                 fades (2 -> 6 m) to the DELIVERED surface height, no extrapolation.
             every output polygon is exactly planar (tile split until the field deviates < 2 cm from the tile plane), so render
             (ear-clip of vertex z) == checks (plane through vertices); markings / crosswalks are put 12-15 mm above the highest
             ground plane under them (always visible).
  gate     : (2) regression cells: 5 m cells with >= 50 LiDAR ground points where delivered |dz| <= 5 cm and new |dz| >= 10 cm are not allowed;
             violating cells are rolled back locally to the delivered height (feathered) and the check is re-run (up to 6 rounds); if
             any remain the whole ground layer falls back to the delivered one.
  python fix_ground_v2.py --key KEY --out DIR [--src SCENE]"""
import argparse, json, math, os, sys, time
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, MultiPolygon, box, Point
from shapely.ops import unary_union, split, linemerge
from scipy import ndimage
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/ground_fix_v21'))
import v2common as V
import gf_common as C
import fix_ground as F1
from fix_ground import resample, smooth, normals, polys_of, no_holes, tiles, U, POLY, DIFF, ring_xy, Field, cell_medians

PAR = dict(F1.PAR)
PAR.update(curb_bin=10,          # dense samples (0.5 m) per curb-face measurement bin = 5 m
           curb_shift_max=1.5, curb_shift_min=0.15,   # |measured face - map line| larger than this is not trusted
           curb_fill_gap=40,     # unmeasured bins (5 m) bridged by interpolation up to this many dense samples (20 m)
           fit_h=1.0, road_lam=12.0, sw_lam=8.0, ter_h=2.0, ter_lam=16.0,   # Waymo; nuScenes x16 (geometric-proxy LiDAR noise)
           layer_cell=2.0, layer_gap=0.5,
           sup_full=5.0, sup_zero=12.0,   # support distance (m) to the category's own LiDAR: full fit .. delivered height
           planar_tol=0.02, ter_planar_tol=0.03, min_tile=1.0, ter_min_tile=0.5, road_tile=6.0, sw_chunk=6.0, ter_tile=3.0,
           mark_off=0.015, cw_off=0.012, v_tile=2.5, curb_chunk=15.0, rounds=6, soft_rounds=3, rb_grow=2.5, rb_feather=3.0,
           cls_cell=0.5, cls_min_area=4.0, recat_area=15.0, rest_min_area=4.0, rest_open=0.5, rest_simplify=0.4)
WAY_ROAD, WAY_SIDE, WAY_GREEN, WAY_OTHER, WAY_CURB = (18, 19), (22,), (21,), (20,), (17,)
SEM = dict(road=0, sidewalk=1, vegetation=8, terrain=9)


def rows_to_poly(mask, x0, y0, h):
    """union of row runs of a boolean raster (row j = y0 + j h) -> shapely geometry"""
    bx = []
    for j in range(mask.shape[0]):
        r = mask[j]
        if not r.any():
            continue
        d = np.diff(np.r_[0, r.astype(np.int8), 0]); s = np.nonzero(d == 1)[0]; e = np.nonzero(d == -1)[0]
        for a, b in zip(s, e):
            bx.append(box(x0 + a * h, y0 + j * h, x0 + b * h, y0 + (j + 1) * h))
    return U(bx) if bx else Polygon()


def raster_of(geom, h, pad=1.0):
    x0, y0, x1, y1 = geom.bounds; x0 -= pad; y0 -= pad
    nx = int(math.ceil((x1 + pad - x0) / h)); ny = int(math.ceil((y1 + pad - y0) / h))
    gx = x0 + (np.arange(nx) + 0.5) * h; gy = y0 + (np.arange(ny) + 0.5) * h; X, Y = np.meshgrid(gx, gy)
    return x0, y0, nx, ny, X, Y


def layer_pick(P, zref_fn, cell, gap):
    """per cell, split the z values at gaps > gap; keep the cluster (>= max(3, 10 %) points) whose median is nearest the delivered
    surface (or the biggest cluster where there is no delivered surface). returns mask over P and number of multi-layer cells"""
    if len(P) == 0:
        return np.zeros(0, bool), 0
    ij = np.floor(P[:, :2] / cell).astype(np.int64); lin = ij[:, 0] * 2000003 + ij[:, 1]
    o = np.lexsort((P[:, 2], lin)); lin_s = lin[o]; z_s = P[o, 2]
    newc = np.r_[True, lin_s[1:] != lin_s[:-1]]; newk = newc | np.r_[True, np.diff(z_s) > gap]
    cid = np.cumsum(newk) - 1; cell_id = np.cumsum(newc) - 1
    ncl = cid[-1] + 1; ccell = np.zeros(ncl, np.int64); ccell[cid] = cell_id
    cnt = np.bincount(cid, minlength=ncl); ccnt = np.bincount(cell_id, weights=np.ones(len(cid)))
    keep = np.ones(len(P), bool); multi = np.nonzero(np.bincount(ccell, minlength=cell_id[-1] + 1) > 1)[0]
    if len(multi):
        st = np.r_[0, np.cumsum(cnt)]; med = np.array([np.median(z_s[st[c]:st[c + 1]]) for c in range(ncl)])
        cxy = np.array([P[o[st[c]], :2] for c in range(ncl)]); zr = zref_fn(cxy)
        kc = np.zeros(ncl, bool)
        firstc = np.r_[0, np.cumsum(np.bincount(ccell, minlength=cell_id[-1] + 1))]
        multis = set(multi.tolist())
        for c in range(cell_id[-1] + 1):
            cs = np.arange(firstc[c], firstc[c + 1])
            if c not in multis:
                kc[cs] = True; continue
            ok = cs[cnt[cs] >= max(3, 0.1 * ccnt[c])]
            if not len(ok):
                ok = cs
            zz = zr[ok[0]]
            best = ok[np.argmin(np.abs(med[ok] - zz))] if np.isfinite(zz) else ok[np.argmax(cnt[ok])]
            kc[best] = True
        ks = kc[cid]; keep[o] = ks
    return keep, int(len(multi))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--out", required=True); ap.add_argument("--src")
    a = ap.parse_args(); key = a.key; ds = key.split("_")[0]; t0 = time.time(); out = a.out; os.makedirs(out, exist_ok=True)
    if ds == "nuscenes":
        PAR.update(road_lam=192.0, sw_lam=256.0, ter_lam=256.0)
    PAR.update(json.loads(os.environ.get("GF_PAR", "{}")))
    src = a.src or C.delivered(key); sc = C.jl(src); cam = C.cam_path(sc); M = C.map_layers(key)
    G = np.load(f"{C.adref_dir(key)}/ground.npz")["G"].astype(np.float64)
    log = dict(key=key, src=src, par=PAR, ds=ds, version="fix_all_v2_v21")
    kcam = cKDTree(cam[:, :2]); dcam = lambda xy: kcam.query(np.atleast_2d(xy)[:, :2])[0]
    # ---- delivered surface: exact (checks) and a 0.5 m raster with nearest fill (heights)
    gd = V.GroundV(sc)
    gcat = set(C.GROUND_CATS) - {"marking", "crosswalk"}
    old = [o for o in sc["objects"] if "poly" in o and str(o.get("category", "")).lower() in gcat and len(o["poly"]) >= 3]
    opoly = []
    for o in old:
        p = Polygon(np.asarray(o["poly"], float)[:, :2])
        if not p.is_valid:
            p = shapely.make_valid(p)
        opoly.append((str(o["category"]).lower(), p))
    ROI = U([p for c, p in opoly]).buffer(1.0).buffer(-1.0).simplify(0.3)
    dx0, dy0, dnx, dny, DX, DY = raster_of(ROI.buffer(30), 0.5)
    ZD = gd.z(np.c_[DX.ravel(), DY.ravel()]).reshape(DX.shape); okd = np.isfinite(ZD)
    if not okd.all():
        _, (iy, ix) = ndimage.distance_transform_edt(~okd, return_indices=True); ZD = ZD[iy, ix]

    def zdel(xy):
        xy = np.atleast_2d(xy); i = np.clip(((xy[:, 0] - dx0) / 0.5 - 0.5), 0, dnx - 1.001); j = np.clip(((xy[:, 1] - dy0) / 0.5 - 0.5), 0, dny - 1.001)
        return ndimage.map_coordinates(ZD, [j, i], order=1, mode="nearest")
    cwx = [Polygon(np.asarray(o["poly"], float)[:, :2]).buffer(0) for o in sc["objects"] if "poly" in o and o.get("category") == "crosswalk" and len(o["poly"]) >= 3]
    R0 = U([p for c, p in opoly if c in ("road", "drivable_area", "lane", "parking", "carpark")] + cwx).buffer(0.75).buffer(-1.5).buffer(0.75).simplify(0.25)
    OLDSW = U([p for c, p in opoly if c in ("sidewalk", "walkway", "path", "curb")]); shapely.prepare(OLDSW)
    OLDSW_only = U([p for c, p in opoly if c in ("sidewalk", "walkway", "path")])
    OLDPAVED = U([p for c, p in opoly if c in ("road", "drivable_area", "lane", "parking", "carpark", "sidewalk", "walkway", "path", "curb")] + cwx)
    log["old"] = dict(roi_m2=round(ROI.area), road_m2=round(R0.area), sidewalk_m2=round(OLDSW.area), n_ground_polys=len(old))
    # ---- evidence: Waymo lidar_seg labels of the ground points, photo seg (points_static_sem near the delivered surface)
    LAB = np.full(len(G), -1)
    if ds == "waymo":
        pk = np.load(f"{C.staging(key)}/materials/points.npz"); PP = pk["P"].astype(np.float64); LS = pk["lidar_seg"].astype(int)
        mg = (LS >= 17) & (LS <= 22); dd_, ii_ = cKDTree(PP[mg]).query(G, distance_upper_bound=0.02)
        okl = np.isfinite(dd_); LAB[okl] = LS[mg][ii_[okl]]
        log["lab_match"] = round(float(okl.mean()), 4)
    # photo seg: labelpack seg layer (labels/seg/<frame>.png, cityscapes ids) sampled by projecting the delivered-surface point into
    # every 3rd frame (<= 30 m, in front); votes road / sidewalk / terrain(grass). vegetation is not counted (tree crowns in front).
    CAMJ = C.jl(f"{C.staging(key)}/materials/cameras.json"); segdir = f"{C.staging(key)}/materials/labels/seg"
    import cv2
    cams_ = []
    for fr in CAMJ["frames"][::3]:
        pth = f"{segdir}/{int(fr['frame']):05d}.png"
        if os.path.exists(pth):
            cams_.append((np.asarray(fr["K"], float), np.linalg.inv(np.asarray(fr["c2w"], float)), pth))
    seg_cache = {}

    def photo(xy):
        xy = np.atleast_2d(xy)[:, :2]; X = np.c_[xy, zdel(xy) + 0.05, np.ones(len(xy))]; v = np.zeros((len(xy), 3))
        for K_, w2c, pth in cams_:
            if pth not in seg_cache:
                seg_cache[pth] = cv2.imread(pth, cv2.IMREAD_UNCHANGED)
            sg = seg_cache[pth]; sx_ = sg.shape[1] / CAMJ["width"]; sy_ = sg.shape[0] / CAMJ["height"]
            Pc = (w2c @ X.T).T[:, :3]; ok = (Pc[:, 2] > 1.0) & (Pc[:, 2] < 30.0)
            if not ok.any():
                continue
            uv = (K_ @ Pc[ok].T).T; u = uv[:, 0] / uv[:, 2] * sx_; vv = uv[:, 1] / uv[:, 2] * sy_
            inn = (u >= 0) & (u < sg.shape[1] - 1) & (vv >= 0) & (vv < sg.shape[0] - 1)
            idx = np.nonzero(ok)[0][inn]; cl = sg[vv[inn].astype(int), u[inn].astype(int)]
            v[idx[cl == SEM["road"]], 0] += 1; v[idx[cl == SEM["sidewalk"]], 1] += 1; v[idx[cl == SEM["terrain"]], 2] += 1
        return v[:, 0], v[:, 1], v[:, 2]
    AR = C.jl(f"{C.adref_dir(key)}/adref.json")
    S_ROAD = U([Polygon(np.asarray(s["poly"])[:, :2]).buffer(0) for s in AR["surfaces"] if s["cls"] == "road" and len(s["poly"]) >= 3])
    S_SIDE = U([Polygon(np.asarray(s["poly"])[:, :2]).buffer(0) for s in AR["surfaces"] if s["cls"] == "sidewalk" and len(s["poly"]) >= 3])
    # ---- edge lines (smoothed), outward normals, road base region (v1)
    edges = []; D = None; W = None
    if ds == "nuscenes":
        D = unary_union([Polygon(e, holes=h).buffer(0) for e, h in M["road"]]); shapely.prepare(D)
        bnd = D.boundary.intersection(ROI.buffer(25))
        lines = [g for g in (bnd.geoms if hasattr(bnd, "geoms") else [bnd]) if isinstance(g, LineString) and not g.is_empty and g.length > 0]
        if lines:
            lines = linemerge(lines); lines = list(lines.geoms) if hasattr(lines, "geoms") else [lines]
        for L in lines:
            if L.length < 6:
                continue
            q = np.asarray(L.coords)[:, :2]; closed = np.linalg.norm(q[0] - q[-1]) < 1e-6
            q = smooth(resample(q, 0.5), PAR["edge_sigma"] / 0.5, closed)
            n = normals(q); test = q + 0.6 * n
            inside = shapely.contains_xy(D, test[:, 0], test[:, 1]); sgn = -1.0 if inside.mean() > 0.5 else 1.0
            edges.append(dict(xy=q, n=n * sgn, sgn=sgn, kind="drivable_area boundary"))
        Rbase = D.intersection(ROI).union(R0.difference(D.buffer(10)))
        W = unary_union([Polygon(e, holes=h).buffer(0) for e, h in M["walkway"]]) if M["walkway"] else Polygon(); shapely.prepare(W)
    else:
        lanes = np.concatenate([q[:, :2] for q in M["lanes"]]); kl = cKDTree(lanes)
        for q0, typ in zip(M["road_edge"], M["road_edge_type"]):
            q = resample(q0[:, :2], 0.5)
            if len(q) < 8:
                continue
            q = smooth(q, PAR["edge_sigma"] / 0.5); n = normals(q)
            da = kl.query(q + 3 * n)[0]; db = kl.query(q - 3 * n)[0]
            sgn = -1.0 if np.median(da) < np.median(db) else 1.0
            if min(da.min(), db.min()) > 25:
                continue
            edges.append(dict(xy=q, n=n * sgn, sgn=sgn, kind=f"waymo road_edge {typ}"))
    shapely.prepare(ROI)
    edges = [e for e in edges if shapely.contains_xy(ROI.buffer(8), e["xy"][:, 0], e["xy"][:, 1]).mean() > 0.2]
    for e in edges:
        e["line"] = LineString(e["xy"]); e["s"] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e["xy"], axis=0), axis=1))]
    log["n_edges"] = len(edges)
    tc = 0.0
    if ds == "waymo" and edges:
        allxy = np.concatenate([e["xy"] for e in edges]); alln = np.concatenate([e["n"] for e in edges]); ke = cKDTree(allxy)
        cp = PP[LS == 17]; dd, ii = ke.query(cp[:, :2]); m = dd < 1.5
        if m.sum() > 50:
            tc = float(np.median(((cp[m, :2] - allxy[ii[m]]) * alln[ii[m]]).sum(1)))
        log["curb_t_median_lidarseg"] = round(tc, 3)
    # global curb-face offset (v1 rule: half-height crossing of the median profile across all edges near the camera path)
    t_face, face_info = None, {}
    if edges:
        dx = np.concatenate([e["xy"] for e in edges]); dn = np.concatenate([e["n"] for e in edges])
        did = np.concatenate([np.full(len(e["xy"]), k) * 100000 + np.arange(len(e["xy"])) // 10 for k, e in enumerate(edges)])
        nearc = dcam(dx) <= 40
        if nearc.any():
            kd = cKDTree(dx[nearc]); dd, ii = kd.query(G[:, :2]); m = dd < 2.5
            gg = G[m]; jj = np.nonzero(nearc)[0][ii[m]]; tt = ((gg[:, :2] - dx[jj]) * dn[jj]).sum(1); bins = did[jj]
            o = np.argsort(bins); bins, tt, zz = bins[o], tt[o], gg[o, 2]; ub, st_ = np.unique(bins, return_index=True); en_ = np.r_[st_[1:], len(bins)]
            T_, R_ = [], []
            for a_, b_ in zip(st_, en_):
                t_ = tt[a_:b_]; z_ = zz[a_:b_]; rl = (t_ > -2.0) & (t_ < -0.6)
                if rl.sum() >= 5:
                    k_ = np.abs(t_) < 1.5; T_.append(t_[k_]); R_.append(z_[k_] - np.median(z_[rl]))
            if T_:
                T_ = np.concatenate(T_); R_ = np.concatenate(R_)
                tb = np.arange(-1.0, 1.0, 0.05); pm = np.array([np.median(R_[(T_ >= x) & (T_ < x + 0.05)]) if ((T_ >= x) & (T_ < x + 0.05)).sum() >= 20 else np.nan for x in tb])
                lo_l = np.nanmedian(pm[(tb >= -1.0) & (tb < -0.5)]); hi_l = np.nanmedian(pm[(tb >= 0.5) & (tb < 1.0)])
                if np.isfinite(lo_l) and np.isfinite(hi_l) and hi_l - lo_l >= 0.05:
                    half = (lo_l + hi_l) / 2; cr = np.nonzero((pm[:-1] < half) & (pm[1:] >= half))[0]
                    if len(cr):
                        c_ = cr[np.argmin(np.abs(tb[cr]))]; x0, x1, y0, y1 = tb[c_] + 0.025, tb[c_ + 1] + 0.025, pm[c_], pm[c_ + 1]
                        t_face = float(x0 + (half - y0) / max(y1 - y0, 1e-6) * (x1 - x0))
                        face_info = dict(t_face=round(t_face, 3), lo=round(float(lo_l), 3), hi=round(float(hi_l), 3), n=int(len(T_)))
    if t_face is None:
        t_face = tc if ds == "waymo" else 0.0; face_info["fallback"] = "waymo lidar_seg curb median" if ds == "waymo" else "map edge line"
    log["curb_face_fit"] = face_info
    # ---- (3) per-5 m measured curb face; map line only where nothing is measured
    cstat = dict(bins=0, seg=0, step=0, none=0); strips_add, strips_sub = [], []
    kcurb = cKDTree(PP[LS == 17][:, :2]) if (ds == "waymo" and (LS == 17).sum() > 0) else None
    curbpts = PP[LS == 17] if kcurb is not None else None
    kG = cKDTree(G[:, :2])
    for e in edges:
        nb = int(math.ceil(len(e["xy"]) / PAR["curb_bin"])); dl = np.full(nb, np.nan); src_ = np.zeros(nb, int)
        for b in range(nb):
            j0, j1 = b * PAR["curb_bin"], min(len(e["xy"]), (b + 1) * PAR["curb_bin"]); c = e["xy"][j0:j1].mean(0); nn = e["n"][j0:j1].mean(0)
            nn /= max(np.linalg.norm(nn), 1e-9); tg = np.array([nn[1], -nn[0]]); half_len = max(2.5, 0.25 * (j1 - j0)); cstat["bins"] += 1
            if kcurb is not None:
                ids = kcurb.query_ball_point(c, 3.0)
                if len(ids) >= 6:
                    q = curbpts[ids, :2] - c; t = q @ nn; al = q @ tg; k_ = (np.abs(al) < half_len) & (np.abs(t) < 2.0)
                    if k_.sum() >= 6:
                        dl[b] = float(np.median(t[k_])) - (tc - t_face); src_[b] = 1; cstat["seg"] += 1; continue
            ids = kG.query_ball_point(c, 4.0)
            if len(ids) >= 30:
                q = G[ids] - np.r_[c, 0]; t = q[:, :2] @ nn; al = q[:, :2] @ tg; k_ = (np.abs(al) < half_len) & (np.abs(t) < 2.5); t, z = t[k_], q[k_, 2]
                if len(t) >= 30:
                    best = None; base = np.abs(z - np.median(z)).sum()
                    for tau in np.arange(-1.5, 1.51, 0.1):
                        lo_, hi_ = z[t < tau], z[t >= tau]
                        if (np.abs(t[t < tau] - tau) < 1.5).sum() < 12 or (np.abs(t[t >= tau] - tau) < 1.5).sum() < 12:
                            continue
                        r_ = np.abs(lo_ - np.median(lo_)).sum() + np.abs(hi_ - np.median(hi_)).sum(); stp = np.median(hi_) - np.median(lo_)
                        if stp >= 0.05 and stp <= 0.35 and (best is None or r_ < best[0]):
                            best = (r_, tau, stp)
                    if best is not None and best[0] < 0.7 * base:
                        dl[b] = best[1] + 0.05; src_[b] = 2; cstat["step"] += 1; continue
            cstat["none"] += 1
        d = dl - t_face; d[np.abs(d) > PAR["curb_shift_max"]] = np.nan
        # fill: interpolate across short unmeasured gaps, else 0 (map line), taper; then smooth along the edge
        idx = np.arange(nb); okb = np.isfinite(d)
        dd_ = np.zeros(nb)
        if okb.sum() >= 2:
            dd_ = np.interp(idx, idx[okb], d[okb])
            dist_meas = ndimage.distance_transform_edt(~okb) if (~okb).any() else np.zeros(nb)
            far_ = dist_meas * PAR["curb_bin"] > PAR["curb_fill_gap"] / 2
            dd_[far_] = 0.0
        elif okb.sum() == 1:
            dd_[:] = 0.0
        if nb >= 3:
            dd_ = ndimage.median_filter(dd_, 5, mode="nearest"); dd_ = ndimage.gaussian_filter1d(dd_, 2.0, mode="nearest")
        dd_ = np.sign(dd_) * np.maximum(np.abs(dd_) - PAR["curb_shift_min"], 0.0)     # soft-shrink: sub-15 cm = measurement noise (no jogs)
        if nb >= 3:
            dd_ = ndimage.gaussian_filter1d(dd_, 2.0, mode="nearest")
        dense = np.interp(np.arange(len(e["xy"])) / PAR["curb_bin"] - 0.5, idx, dd_)
        e["shift"] = dense; e["shift_src"] = src_.tolist()
        xo = e["xy"].copy(); e["xy_map"] = xo; e["xy"] = xo + e["n"] * dense[:, None]
        e["line"] = LineString(e["xy"]); e["s"] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e["xy"], axis=0), axis=1))]
        if ds == "nuscenes":
            fo = xo + e["n"] * 0.0; fn = e["xy"]
            for i in range(len(xo) - 1):
                if abs(dense[i]) < 0.05 and abs(dense[i + 1]) < 0.05:
                    continue
                qd = Polygon([fo[i], fo[i + 1], fn[i + 1], fn[i]])
                if qd.is_valid and qd.area > 1e-4:
                    (strips_add if dense[i] + dense[i + 1] > 0 else strips_sub).append(qd)
    log["curb_measure"] = dict(cstat, median_abs_shift=round(float(np.median(np.abs(np.concatenate([e["shift"] for e in edges])))), 3) if edges else 0)
    t_c0 = t_face; t_c1 = t_c0 + PAR["curb_w"]; log["curb_band_t"] = [round(t_c0, 3), round(t_c1, 3)]
    if ds == "nuscenes" and (strips_add or strips_sub):
        SA = U(strips_add).buffer(0.01); SB = U(strips_sub).buffer(0.01)
        Rbase = Rbase.union(SA.intersection(ROI.buffer(1.0))).difference(SB)
    # ---- sidewalk presence / width per station (v1)
    if ds == "waymo":
        swp = PP[LS == 22]; anyg = PP[np.isin(LS, [17, 18, 19, 20, 21, 22])]
        ksw = cKDTree(swp[:, :2]) if len(swp) else None; kany = cKDTree(anyg[:, :2])
    for e in edges:
        st = e["xy"][::2]; sn = e["n"][::2]; ns = len(st); e["st"] = st; e["sn"] = sn; e["ss"] = e["s"][::2]
        pres = np.zeros(ns, bool); wid = np.full(ns, np.nan); known = np.zeros(ns, bool); gap = np.full(ns, np.nan)
        if ds == "nuscenes":
            ts = np.arange(0, 12.01, 0.25)
            for i in range(ns):
                pts = st[i] + np.outer(ts + t_c1, sn[i]); ins = shapely.contains_xy(W, pts[:, 0], pts[:, 1])
                k0 = np.argmax(ins) if ins.any() else -1
                if k0 >= 0 and ts[k0] <= PAR["max_gap"]:
                    k1 = k0
                    while k1 + 1 < len(ins) and ins[k1 + 1]:
                        k1 += 1
                    g0 = ts[k0] - 0.125 if k0 > 0 else 0.0
                    pres[i] = True; gap[i] = g0 if g0 > 0.5 else 0.0; wid[i] = ts[k1] + 0.125 - gap[i]; known[i] = True
                else:
                    known[i] = True
        else:
            for i in range(ns):
                if not kany.query_ball_point(st[i] + sn[i] * (t_c1 + 1.0), 2.0, return_length=True):
                    known[i] = False; pres[i] = OLDSW.contains(Point(*(st[i] + sn[i] * (t_c1 + 0.5)))); continue
                known[i] = True
                if ksw is None:
                    continue
                ids = ksw.query_ball_point(st[i] + sn[i] * (t_c1 + 4.0), 6.0)
                if not ids:
                    continue
                q = swp[ids, :2] - st[i]; t = q @ sn[i]; along = q @ np.array([sn[i][1], -sn[i][0]])
                t = t[(np.abs(along) < 1.0) & (t > t_c1 - 0.25) & (t < t_c1 + 12)] - t_c1
                hb = np.bincount(np.clip((t / 0.25).astype(int), 0, 47), minlength=48)
                if hb.max() < 4:
                    continue
                thr = max(2, 0.15 * hb.max()); okb = hb >= thr; k0 = int(np.argmax(okb))
                if k0 * 0.25 > PAR["max_gap"]:
                    continue
                k1 = k0
                while k1 + 1 < 48 and (okb[k1 + 1] or (k1 + 2 < 48 and okb[k1 + 2])):
                    k1 += 1
                g0 = k0 * 0.25; pres[i] = True; gap[i] = g0 if g0 > 0.5 else 0.0; wid[i] = (k1 + 1) * 0.25 - gap[i]
        pr = ndimage.binary_closing(np.r_[np.zeros(8, bool), pres, np.zeros(8, bool)], np.ones(9))[8:-8]
        lab, nl = ndimage.label(pr)
        for r in range(1, nl + 1):
            if (lab == r).sum() < 6:
                pr[lab == r] = False
        e["pres"] = pr; e["wid"] = wid; e["known"] = known; e["gap"] = gap
    runs = []; dropped_runs = []

    def segments(v, tol_abs, tol_rel, win=10):
        rm = ndimage.median_filter(v, win, mode="nearest"); segs = []; s0 = 0; cur = np.median(rm[:win]); k = 0
        while k < len(v):
            tol = max(tol_abs, tol_rel * abs(cur))
            if k + win <= len(v) and np.all(np.abs(rm[k:k + win] - cur) > tol) and k - s0 >= win:
                segs.append((s0, k)); s0 = k; cur = np.median(rm[k:k + win])
            k += 1
        segs.append((s0, len(v))); out_ = np.zeros(len(v))
        for a_, b_ in segs:
            out_[a_:b_] = np.median(v[a_:b_])
        return out_, len(segs)
    for ei, e in enumerate(edges):
        lab, nl = ndimage.label(e["pres"])
        for r in range(1, nl + 1):
            ix = np.nonzero(lab == r)[0]; w = e["wid"][ix]; gp = e["gap"][ix]
            if np.isfinite(w).sum() < 3:
                continue
            wf = np.where(np.isfinite(w), w, np.nanmedian(w)); gf = np.where(np.isfinite(gp), gp, np.nanmedian(gp))
            wp, nsw = segments(wf, PAR["w_tol"], 0.15); gpw, nsg = segments(gf, PAR["g_tol"], 0.0)
            ok = wp >= PAR["min_width"]
            if (~ok).any():
                dropped_runs.append(dict(edge=ei, len_m=int((~ok).sum()), width=round(float(np.median(wp[~ok])), 2), why="narrower than min_width"))
            l2, n2 = ndimage.label(ok)
            for q in range(1, n2 + 1):
                jx = np.nonzero(l2 == q)[0]
                if len(jx) < 6:
                    continue
                k_ = 5; pad = lambda v: np.r_[np.full(k_, v[0]), v, np.full(k_, v[-1])]
                ws = np.convolve(pad(wp[jx]), np.ones(k_) / k_, "same")[k_:-k_]; gs = np.convolve(pad(gpw[jx]), np.ones(k_) / k_, "same")[k_:-k_]
                gs = np.where(gs < 0.25, 0.0, gs); i0, i1 = int(ix[jx[0]]), int(ix[jx[-1]])
                runs.append(dict(edge=ei, i0=i0, i1=i1, ws=ws, gs=gs, width=round(float(np.median(ws)), 2), gap=round(float(np.median(gs)), 2),
                                 n_segments=[nsw, nsg], n_meas=int(np.isfinite(w[jx]).sum())))

    def band(e, i0, i1, ta, tb):
        j0, j1 = 2 * i0, min(len(e["xy"]) - 1, 2 * i1 + 1)
        if j1 - j0 < 1:
            return Polygon()
        L = LineString(e["xy"][j0:j1 + 1]); s = e["sgn"]

        def ss(d):
            if abs(d) < 1e-3:
                return Polygon()
            return L.buffer(d * s, single_sided=True, cap_style="flat", join_style="round", quad_segs=8)
        if ta >= 0:
            g = ss(tb).difference(ss(ta).buffer(1e-4)) if ta > 0 else ss(tb)
        elif tb <= 0:
            g = ss(ta).difference(ss(tb).buffer(1e-4)) if tb < 0 else ss(ta)
        else:
            g = ss(tb).union(ss(ta))
        return g.buffer(0)

    def dense(e, r, v):
        j0, j1 = 2 * r["i0"], min(len(e["xy"]) - 1, 2 * r["i1"] + 1); js = np.arange(j0, j1 + 1)
        return np.interp(js / 2.0, np.arange(r["i0"], r["i1"] + 1), v)

    def vband(e, r):
        j0, j1 = 2 * r["i0"], min(len(e["xy"]) - 1, 2 * r["i1"] + 1); xy = e["xy"][j0:j1 + 1]; n = e["n"][j0:j1 + 1]
        a_ = t_c1 + r["gd"]; b_ = a_ + r["wd"]
        return shapely.make_valid(Polygon(np.r_[xy + n * a_[:, None], (xy + n * b_[:, None])[::-1]])).buffer(0)
    for r in runs:
        e = edges[r["edge"]]; r["gd"] = dense(e, r, r["gs"]); r["wd"] = dense(e, r, r["ws"])
        r["poly"] = vband(e, r).intersection(ROI.buffer(3.0))
        adj = r["gs"] == 0; la, na = ndimage.label(adj); cb = []
        for q in range(1, na + 1):
            jx = np.nonzero(la == q)[0]
            if len(jx) >= 3:
                cb.append(band(e, r["i0"] + jx[0], r["i0"] + jx[-1], t_c0, t_c1))
        r["curb"] = unary_union(cb).intersection(ROI.buffer(3.0)) if cb else Polygon()
    SWall = unary_union([r["poly"] for r in runs] + [r["curb"] for r in runs])
    if ds == "nuscenes":
        Rpre = Rbase
    else:
        fill = unary_union([band(e, 0, len(e["st"]) - 1, -2.5, 0.0) for e in edges]).intersection(R0.buffer(3.0)) if edges else Polygon()
        outs = unary_union([band(e, 0, len(e["st"]) - 1, t_c0, t_c1 + 1.0) for e in edges]) if edges else Polygon()
        Rpre0 = R0.union(fill); Rpre = Rpre0.difference(outs)
    bb_ = Polygon()
    if ds == "nuscenes" and edges and abs(t_c0) > 0.02:
        bb_ = unary_union([band(e, 0, len(e["st"]) - 1, min(0.0, t_c0), max(0.0, t_c0)) for e in edges])
        Rpre = Rpre.union(bb_.intersection(ROI.buffer(1.0))) if t_c0 > 0 else Rpre.difference(bb_)
    shapely.prepare(Rpre)
    # ---- step per run (for curb presence only; heights come from the category fields): median sidewalk LiDAR - road LiDAR
    GR_ = G[shapely.contains_xy(Rpre.buffer(-0.3), G[:, 0], G[:, 1])]; kGR = cKDTree(GR_[:, :2]) if len(GR_) else None
    steps = []
    for r in runs:
        r["step"] = None; P_ = r["poly"].buffer(-0.1)
        if P_.is_empty or kGR is None:
            continue
        g = G[shapely.contains_xy(P_, G[:, 0], G[:, 1])]
        if len(g) < 20:
            continue
        dd, ii = kGR.query(g[:, :2]); m = dd < 3.0
        if m.sum() >= 20:
            r["step"] = float(np.clip(np.median(g[m, 2] - GR_[ii[m], 2]), 0.0, 0.35)); steps.append(r["step"])
    med_step = float(np.median(steps)) if steps else 0.10
    for r in runs:
        r["step_src"] = "measured" if r["step"] is not None else "scene median"
        if r["step"] is None:
            r["step"] = med_step
    curb_only = []
    for ei, e in enumerate(edges):
        adj = np.zeros(len(e["st"]), bool)
        for r_ in runs:
            if r_["edge"] == ei:
                adj[r_["i0"]:r_["i1"] + 1] |= r_["gs"] == 0
        lab, nl = ndimage.label(~adj)
        for r in range(1, nl + 1):
            ix = np.nonzero(lab == r)[0]
            if len(ix) < 6:
                continue
            ring = band(e, ix[0], ix[-1], t_c1 + 0.2, t_c1 + 1.5).intersection(ROI)
            if ring.is_empty or kGR is None:
                continue
            g = G[shapely.contains_xy(ring, G[:, 0], G[:, 1])]
            if len(g) < 20:
                continue
            dd, ii = kGR.query(g[:, :2]); m = dd < 3.0
            if m.sum() < 20:
                continue
            stp = float(np.median(g[m, 2] - GR_[ii[m], 2]))
            if ds == "waymo":
                j0, j1 = 2 * ix[0], min(len(e["xy"]) - 1, 2 * ix[-1] + 1); seg = e["xy"][j0:j1 + 1]
                cpn = kcurb.query_ball_point(seg[::4], 1.0, return_length=True) if kcurb is not None else np.zeros(1)
                has_curb = (np.asarray(cpn) > 0).mean() > 0.3
            else:
                has_curb = True
            if PAR["flush"] <= stp <= 0.35 and has_curb:
                curb_only.append(dict(edge=ei, i0=int(ix[0]), i1=int(ix[-1]), step=stp, n_pts=int(m.sum()),
                                      curb=band(e, ix[0], ix[-1], t_c0, t_c1).intersection(ROI.buffer(1.0))))
    log["n_curb_only_runs"] = len(curb_only)
    # ---- region algebra (v1): curb > sidewalk > road > terrain
    CURB = unary_union([r["curb"] for r in runs if r["step"] >= PAR["flush"]] + [c["curb"] for c in curb_only])
    SW = unary_union([r["poly"] for r in runs]).difference(CURB.buffer(1e-3))
    if D is not None:
        SW = SW.difference(D.buffer(-0.05))
    R = Rpre.difference(CURB.buffer(1e-3)).difference(SW.buffer(1e-3))
    R = R.buffer(-0.3, join_style="mitre").buffer(0.3, join_style="mitre").intersection(Rpre).simplify(0.05)
    R = R.difference(CURB).difference(SW)
    if ds == "nuscenes" and edges and t_c0 > 0.02:
        R = R.union(bb_.intersection(Rpre).difference(CURB.buffer(1e-3)).difference(SW.buffer(1e-3)))
    if ds == "waymo" and edges:
        back = POLY(DIFF(Rpre0.intersection(outs), U([CURB, SW]).buffer(0.02)))
        back = unary_union([p for p in polys_of(back) if p.area >= 0.5])
        if not back.is_empty:
            R = POLY(U([R, back])).difference(CURB).difference(SW)
        log["edge_band_back_to_road_m2"] = round(back.area, 1) if not back.is_empty else 0.0
    REF = W if ds == "nuscenes" else S_SIDE.buffer(0.5).buffer(-0.5)
    SW2 = DIFF(DIFF(shapely.make_valid(REF).intersection(ROI.buffer(1.0)), U([R, CURB]).buffer(0.02)), U([SW, CURB]).buffer(PAR["sw2_away"]))
    SW2 = POLY(DIFF(POLY(POLY(SW2).buffer(-PAR["sw2_open"]).buffer(PAR["sw2_open"]).simplify(0.2)), U([R, CURB, SW])))
    SW2 = unary_union([p for p in polys_of(SW2) if p.area >= PAR["sw2_min_area"]])
    R = R.difference(SW2)
    OLDFOOT = U([p for c, p in opoly]); FOOT = POLY(U([ROI, OLDFOOT]))
    TER = POLY(DIFF(FOOT, U([R, CURB, SW, SW2])))          # no simplify: it opened 3-5 cm slits next to the sidewalks (LiDAR points fell through)
    # ---- (5) class fix on the terrain + (4) footpath restore, raster evidence at cls_cell
    h = PAR["cls_cell"]; x0, y0, nx, ny, X, Y = raster_of(ROI, h)
    cx, cy = X.ravel(), Y.ravel(); inT = shapely.contains_xy(TER, cx, cy)
    cnt = {}
    gi = np.floor((G[:, 0] - x0) / h).astype(int); gj = np.floor((G[:, 1] - y0) / h).astype(int); okg = (gi >= 0) & (gi < nx) & (gj >= 0) & (gj < ny)
    for nm, labs in (("road", WAY_ROAD), ("side", WAY_SIDE + WAY_OTHER), ("green", WAY_GREEN), ("curb", WAY_CURB)):
        m = okg & np.isin(LAB, labs); a_ = np.zeros((ny, nx)); np.add.at(a_, (gj[m], gi[m]), 1)
        cnt[nm] = ndimage.uniform_filter(a_, 3, mode="constant") * 9          # 1.5 m window
    tot = cnt["road"] + cnt["side"] + cnt["green"]
    pr_, ps_, pg_ = [np.zeros(nx * ny) for _ in range(3)]
    sel = np.nonzero(inT | shapely.contains_xy(OLDSW_only.buffer(0.5), cx, cy))[0]
    if len(sel):
        a1, a2, a3 = photo(np.c_[cx[sel], cy[sel]]); pr_[sel], ps_[sel], pg_[sel] = a1, a2, a3
    pr_, ps_, pg_ = pr_.reshape(ny, nx), ps_.reshape(ny, nx), pg_.reshape(ny, nx)
    inT = inT.reshape(ny, nx)
    inSR = shapely.contains_xy(S_ROAD, cx, cy).reshape(ny, nx) if not S_ROAD.is_empty else np.zeros((ny, nx), bool)
    inSS = shapely.contains_xy(S_SIDE, cx, cy).reshape(ny, nx) if not S_SIDE.is_empty else np.zeros((ny, nx), bool)
    inOP = shapely.contains_xy(OLDPAVED, cx, cy).reshape(ny, nx)
    lid_ok = tot >= 3
    lid_road = lid_ok & (cnt["road"] >= 0.6 * tot); lid_side = lid_ok & (cnt["side"] >= 0.6 * tot)
    lid_green_r = lid_ok & (cnt["green"] >= 0.6 * tot)
    nv = pr_ + ps_ + pg_
    photo_green = (nv >= 3) & (pg_ > 0.6 * nv); photo_paved = (nv >= 3) & ((pr_ + ps_) > 0.6 * nv)
    # the ego vehicle drove there (camera path +- 1.5 m) or the photo seg says road (>= 60 % of >= 3 votes): road
    nearcam = (dcam(np.c_[cx, cy]) <= 1.5).reshape(ny, nx); photo_road = (nv >= 3) & (pr_ > 0.6 * nv)
    if ds == "waymo":
        # official map lane centre lines: a cell within 1.6 m of a lane is carriageway (Waymo map lanes are drivable)
        lanes_xy = np.concatenate([resample(q[:, :2], 0.5) for q in M["lanes"] if len(q) >= 2]) if M["lanes"] else np.zeros((0, 2))
        on_lane = (cKDTree(lanes_xy).query(np.c_[cx, cy])[0] <= 1.6).reshape(ny, nx) if len(lanes_xy) else np.zeros((ny, nx), bool)
        to_road = inT & (nearcam | photo_road | (~photo_green & (inSR | lid_road | on_lane)))
        to_side = inT & ~to_road & ~photo_green & (inSS | lid_side | (inOP & photo_paved))
    else:
        inD = shapely.contains_xy(D, cx, cy).reshape(ny, nx)
        to_road = inT & (nearcam | photo_road | (~photo_green & (inD | (inSR & photo_paved))))
        to_side = inT & ~to_road & ~photo_green & (inSS | (inOP & photo_paved))
    log["class_rule"] = "terrain cell -> road if on the ego path (+-1.5 m) or photo seg road, or (Waymo map lane within 1.6 m | structure-layer road | Waymo lidar_seg road | nuScenes map drivable area) and the photo seg is not grass; -> sidewalk if (structure-layer sidewalk | lidar_seg sidewalk | delivered paved + photo paved) and not grass"
    def clean(mk, min_area):
        mk = ndimage.binary_closing(mk, np.ones((5, 5)), iterations=1) & inT          # 1 m: no staircase specks
        mk = ndimage.binary_opening(mk, np.ones((5, 5)), iterations=1)
        lab, nl = ndimage.label(mk)
        if nl:
            ar = ndimage.sum(mk, lab, np.arange(1, nl + 1)) * h * h; mk = np.isin(lab, np.nonzero(ar >= min_area)[0] + 1)
        return mk
    if os.environ.get("GF2_DEBUG_PT"):
        _x, _y = map(float, os.environ["GF2_DEBUG_PT"].split(",")); _i = int((_x - x0) / h); _j = int((_y - y0) / h)
        print("DEBUGCLS", dict(inT=bool(inT[_j, _i]), pr=pr_[_j, _i], ps=ps_[_j, _i], pg=pg_[_j, _i], lidar=(cnt["road"][_j, _i], cnt["side"][_j, _i], cnt["green"][_j, _i]), inSR=bool(inSR[_j, _i]), to_road=bool(to_road[_j, _i]), nearcam=bool(nearcam[_j, _i])), flush=True)
    m_road = clean(to_road, PAR["cls_min_area"]); m_side = clean(to_side & ~m_road, PAR["cls_min_area"])
    CR = POLY(rows_to_poly(m_road, x0, y0, h).buffer(0.3).buffer(-0.3).simplify(0.5)).intersection(TER) if m_road.any() else Polygon()
    CS = POLY(rows_to_poly(m_side, x0, y0, h).buffer(0.3).buffer(-0.3).simplify(0.5)).intersection(TER).difference(CR) if m_side.any() else Polygon()
    log["class_fix_m2"] = dict(terrain_to_road=round(CR.area, 1), terrain_to_sidewalk=round(CS.area, 1))
    R = POLY(U([R, CR])); TER = POLY(DIFF(TER, CR.buffer(1e-3)))
    # (4) footpaths v1 dropped: delivered sidewalk geometry not covered by the new paved layout, LiDAR sidewalk seg present (Waymo
    #     22/20 within 1.5 m; nuScenes: map walkway), photo not green; outline = delivered geometry cut to the point extent
    PAVED = U([R, CURB, SW, SW2, CS])
    MISS = POLY(DIFF(OLDSW_only.intersection(ROI.buffer(0.5)), PAVED.buffer(0.05)))
    RS = Polygon()
    if not MISS.is_empty:
        inM = shapely.contains_xy(MISS, cx, cy).reshape(ny, nx)
        if ds == "waymo":
            occ = ndimage.binary_dilation(cnt["side"] + cnt["curb"] >= 2, np.ones((3, 3)))
        else:
            occ = shapely.contains_xy(W, cx, cy).reshape(ny, nx) if not W.is_empty else np.zeros((ny, nx), bool)
        occ = ndimage.binary_closing(occ, np.ones((3, 3)), iterations=1)
        mk = inM & occ & ~photo_green
        r_ = max(1, int(round(PAR["rest_open"] / h))); mk = ndimage.binary_opening(mk, np.ones((2 * r_ + 1, 2 * r_ + 1)))
        if mk.any():
            g_ = POLY(rows_to_poly(mk, x0, y0, h)).simplify(PAR["rest_simplify"]).intersection(MISS)
            RS = unary_union([p for p in polys_of(POLY(g_)) if p.area >= PAR["rest_min_area"]])
    log["footpath_restore_m2"] = round(RS.area, 1) if not RS.is_empty else 0.0
    SWX = POLY(U([CS, RS])).difference(U([R, CURB, SW, SW2]).buffer(1e-3)) if not (CS.is_empty and RS.is_empty) else Polygon()
    TER = POLY(DIFF(TER, SWX.buffer(1e-3)))
    thin = TER.difference(TER.buffer(-0.4).buffer(0.4))
    th_r = unary_union([p for p in polys_of(thin) if p.distance(R) < 0.05])
    if not th_r.is_empty:
        R = POLY(R.union(th_r).difference(CURB).difference(SW).difference(SW2).difference(SWX)); TER = POLY(TER.difference(th_r.buffer(1e-3)))
    GAPF = POLY(DIFF(FOOT, U([R, CURB, SW, SW2, SWX, TER])))
    if not GAPF.is_empty:
        TER = POLY(U([TER, GAPF]))
    log["footprint_gap_fill_m2"] = round(GAPF.area, 2) if not GAPF.is_empty else 0.0
    # painted lines (not crosswalks) lie on the carriageway: no curb / sidewalk under a marking (3711: edge line folded onto a
    # sidewalk wedge); that area is road
    MKS = U([Polygon(np.asarray(o["poly"], float)[:, :2]).buffer(0) for o in sc["objects"] if "poly" in o and o.get("category") == "marking" and len(o["poly"]) >= 3])
    if not MKS.is_empty:
        MKB = MKS.buffer(0.3); moved_ = U([g_.intersection(MKB) for g_ in (CURB, SW, SW2, SWX) if not g_.is_empty])
        CURB, SW, SW2, SWX = [POLY(DIFF(g_, MKB)) if not g_.is_empty else g_ for g_ in (CURB, SW, SW2, SWX)]
        R = POLY(U([R, moved_]))
        log["marking_area_to_road_m2"] = round(moved_.area, 1) if not moved_.is_empty else 0.0
    log["new_m2"] = dict(road=round(R.area), curb=round(CURB.area, 1), sidewalk=round(SW.area), sidewalk_off_edge=round(SW2.area),
                         sidewalk_added=round(SWX.area) if not SWX.is_empty else 0, terrain=round(TER.area))
    # ================================================================== heights
    SWG = U([SW, SW2, SWX, CURB])
    def inside(geom, m):
        g_ = geom.buffer(-m)
        return shapely.contains_xy(g_, G[:, 0], G[:, 1]) if not g_.is_empty else np.zeros(len(G), bool)
    if ds == "waymo":
        sel_road = inside(R, 0.3) & np.isin(LAB, WAY_ROAD)
        sel_sw = inside(SWG, 0.15) & np.isin(LAB, WAY_SIDE + WAY_OTHER)
        sel_ter = inside(TER, 0.3) & ~np.isin(LAB, WAY_ROAD + WAY_CURB)
    else:
        sel_road = inside(R, 0.3); sel_sw = inside(SWG, 0.2); sel_ter = inside(TER, 0.3)
    fields = {}; layer_log = {}
    for nm, sel_, reg, hh, lam in (("road", sel_road, R, PAR["fit_h"], PAR["road_lam"]), ("sw", sel_sw, SWG, PAR["fit_h"], PAR["sw_lam"]),
                                   ("ter", sel_ter, TER, PAR["ter_h"], PAR["ter_lam"])):
        Pc = G[sel_]
        keep, nmulti = layer_pick(Pc, zdel, PAR["layer_cell"], PAR["layer_gap"]); Pc = Pc[keep] if len(Pc) else Pc
        layer_log[nm] = dict(n=int(sel_.sum()), kept=int(len(Pc)), multi_layer_cells=nmulti)
        if len(Pc) < 30 or reg.is_empty:
            fields[nm] = None; continue
        S, _ = cell_medians(Pc, 0.5)
        lo = np.array(reg.bounds[:2]) - 6; hi = np.array(reg.bounds[2:]) + 6
        resid = nm == "ter"       # terrain: smooth CORRECTION of the delivered surface (keeps terraces / retaining walls)
        S_ = np.c_[S[:, :2], S[:, 2] - zdel(S[:, :2])] if resid else S
        F = Field(lo, hi, hh).fit(S_, lam, 0.03)
        fields[nm] = dict(F=F, kd=cKDTree(S[:, :2]), resid=resid, res_p50_cm=round(float(np.median(np.abs(S_[:, 2] - F(S_)))) * 100, 2))
        layer_log[nm]["res_p50_cm"] = fields[nm]["res_p50_cm"]
    log["fields"] = layer_log
    # rollback raster (1 m): 0 = new fit, 1 = delivered height
    rx0, ry0, rnx, rny, RXg, RYg = raster_of(ROI.buffer(10), 1.0); RB = np.zeros((rny, rnx))

    def rb_at(xy):
        i = np.clip((xy[:, 0] - rx0) / 1.0 - 0.5, 0, rnx - 1.001); j = np.clip((xy[:, 1] - ry0) / 1.0 - 0.5, 0, rny - 1.001)
        return ndimage.map_coordinates(RB, [j, i], order=1, mode="nearest")

    def zcat(nm):
        f = fields.get(nm)

        def z(xy):
            xy = np.atleast_2d(xy)[:, :2]; zd = zdel(xy)
            if f is None:
                return zd
            d = f["kd"].query(xy)[0]; s = np.clip((PAR["sup_zero"] - d) / (PAR["sup_zero"] - PAR["sup_full"]), 0, 1) * (1 - rb_at(xy))
            return zd + s * (f["F"](xy) if f["resid"] else f["F"](xy) - zd)
        return z

    def plane_fit(p, zf):
        """vertices + interior 0.5 m samples -> plane (a, b, c), max deviation"""
        c = ring_xy(p); x0_, y0_, x1_, y1_ = p.bounds
        gx = np.arange(x0_ + 0.25, x1_, 0.5); gy = np.arange(y0_ + 0.25, y1_, 0.5)
        if len(gx) and len(gy):
            XX, YY = np.meshgrid(gx, gy); m = shapely.contains_xy(p, XX.ravel(), YY.ravel()); pts = np.r_[c, np.c_[XX.ravel()[m], YY.ravel()[m]]]
        else:
            pts = c
        z = zf(pts); m_ = pts.mean(0); d_ = pts - m_
        # centred fit with a weak ridge on the slopes: thin slivers (near-collinear samples) get a sane plane instead of an
        # arbitrary steep one; slope capped at 35 %
        AtA = d_.T @ d_ + np.eye(2) * 1e-3 * len(pts); g_ = np.linalg.solve(AtA, d_.T @ (z - z.mean()))
        sl = np.linalg.norm(g_)
        if sl > 0.35:
            g_ *= 0.35 / sl
        b = np.array([g_[0], g_[1], z.mean() - g_ @ m_]); A_ = np.c_[pts, np.ones(len(pts))]
        return b, float(np.max(np.abs(A_ @ b - z))) if len(z) else 0.0

    def refine(p, zf, tol, depth=0, mint=None):
        mint = mint or PAR["min_tile"]; b, err = plane_fit(p, zf); x0_, y0_, x1_, y1_ = p.bounds
        if err <= tol or max(x1_ - x0_, y1_ - y0_) <= mint or depth > 10:
            return [(p, b, err)]
        if x1_ - x0_ >= y1_ - y0_:
            xm = (x0_ + x1_) / 2; parts = [p.intersection(box(x0_ - 1, y0_ - 1, xm, y1_ + 1)), p.intersection(box(xm, y0_ - 1, x1_ + 1, y1_ + 1))]
        else:
            ym = (y0_ + y1_) / 2; parts = [p.intersection(box(x0_ - 1, y0_ - 1, x1_ + 1, ym)), p.intersection(box(x0_ - 1, ym, x1_ + 1, y1_ + 1))]
        out_ = []
        for q in parts:
            for r_ in tiles(q, 1e9):
                out_ += refine(r_, zf, tol, depth + 1, mint)
        return out_

    def chop_runs(g, e, i0, i1, zf, tol):
        """sidewalk / curb of one run: perpendicular cuts every sw_chunk, halved where a chunk is not planar within tol"""
        if g.is_empty:
            return []
        res = []

        def cut(q, a_, b_):
            p0 = e["st"][a_] - e["sn"][a_] * 3.0; p1 = e["st"][a_] + e["sn"][a_] * 16.0; L = LineString([p0, p1])
            try:
                return polys_of(split(q, L)) if q.intersects(L) else [q]
            except Exception:
                return [q]

        def rec(q, a_, b_, depth=0):
            for r_ in tiles(q, 1e9):
                b, err = plane_fit(r_, zf)
                if err <= tol or b_ - a_ < 3 or depth > 6:
                    res.append((r_, b, err)); continue
                mid = (a_ + b_) // 2; parts = cut(r_, mid, mid)
                if len(parts) < 2:
                    res.extend(refine(r_, zf, tol)); continue
                for pp in parts:
                    ce = np.array(pp.representative_point().coords[0]); k_ = int(np.argmin(np.linalg.norm(e["st"][a_:b_ + 1] - ce, axis=1))) + a_
                    rec(pp, a_, mid, depth + 1) if k_ <= mid else rec(pp, mid, b_, depth + 1)
        n = max(1, int(round((i1 - i0) / PAR["sw_chunk"]))); cuts = np.linspace(i0, i1, n + 1).round().astype(int)
        parts = [g]
        for c_ in cuts[1:-1]:
            nxt = []
            for q in parts:
                nxt += cut(q, c_, c_)
            parts = nxt
        for q in parts:
            ce = np.array(q.representative_point().coords[0]); k_ = int(np.argmin(np.linalg.norm(e["st"][i0:i1 + 1] - ce, axis=1))) + i0
            j = int(np.searchsorted(cuts, k_, side="right")) - 1; j = min(max(j, 0), len(cuts) - 2)
            rec(q, int(cuts[j]), int(cuts[j + 1]))
        return res
    zR, zS, zT = zcat("road"), zcat("sw"), zcat("ter")
    run_sw = []; taken = Polygon()
    for k, r in enumerate(runs):
        g_ = DIFF(r["poly"].intersection(SW), taken); taken = U([taken, g_]); run_sw.append(g_)
    run_cb = []; takenc = Polygon()
    for k, r in enumerate(runs):
        gc = DIFF(r["curb"].intersection(CURB), takenc) if r["step"] >= PAR["flush"] and not r["curb"].is_empty else Polygon(); takenc = U([takenc, gc]); run_cb.append(gc)
    co_cb = []
    for c in curb_only:
        gc = DIFF(c["curb"].intersection(CURB), takenc); takenc = U([takenc, gc]); co_cb.append(gc)
    old_B = [np.linalg.lstsq(np.c_[np.asarray(o["poly"], float)[:, :2], np.ones(len(o["poly"]))], np.asarray(o["poly"], float)[:, 2], rcond=None)[0] for o in old]
    TERp = TER.buffer(0); shapely.prepare(TERp); ter_hits = []; ter_pieces = {}; cov = []; ter_cat = {}
    PAVED_CATS = {"sidewalk": "sidewalk", "walkway": "sidewalk", "path": "sidewalk", "curb": "curb", "road": "road", "drivable_area": "road",
                  "lane": "road", "parking": "road", "carpark": "road", "driveway": "road"}
    from collections import Counter as _Cn
    cat_stat = _Cn()

    def piece_cat(c0, q):
        """delivered piece left in the terrain region: a paved delivered category stays paved unless LiDAR seg / photo say grass;
        generic 'ground' / terrain / grass -> paved only if LiDAR seg or the photo seg say so"""
        xq, yq = q.representative_point().coords[0]; i_ = min(max(int((xq - x0) / h), 0), nx - 1); j_ = min(max(int((yq - y0) / h), 0), ny - 1)
        lg, lr, ls_ = lid_green_r[j_, i_], lid_road[j_, i_], lid_side[j_, i_]; pg, pp, prr = photo_green[j_, i_], photo_paved[j_, i_], photo_road[j_, i_]
        if c0 in PAVED_CATS:
            r_ = "terrain" if (lg or pg) else PAVED_CATS[c0]
        elif lr or prr:
            r_ = "road"
        elif ls_ or (pp and not lg):
            r_ = "sidewalk"
        else:
            r_ = "terrain"
        cat_stat[(c0, r_)] += 1
        return r_
    tr_old = shapely.STRtree([p for c, p in opoly])
    for j in tr_old.query(TERp, predicate="intersects"):
        pc = []
        for q in polys_of(opoly[j][1].intersection(TERp)):
            for r_ in no_holes(q):
                if r_.area >= 0.02:
                    pc.append(r_)
        if pc:
            ter_hits.append(int(j)); ter_pieces[int(j)] = pc; cov += pc
            ter_cat[int(j)] = [piece_cat(opoly[int(j)][0], q) for q in pc]
    # no salt-and-pepper: a connected patch (< 4 m2) of one category among the delivered pieces takes the category that surrounds it
    # most (by area within 0.75 m, the new road / sidewalk regions included); curbs are left alone
    flat = [(j, i, q, ter_cat[j][i]) for j in ter_hits for i, q in enumerate(ter_pieces[j])]
    n_recat = 0
    if flat:
        ctx = {"road": [R], "sidewalk": [SW, SW2, SWX, CURB], "terrain": []}
        for c_ in ("road", "sidewalk", "terrain"):
            ctx[c_] = ctx[c_] + [q for (_, _, q, cq) in flat if cq == c_]
        CU = {c_: U(v) for c_, v in ctx.items()}
        for c_ in ("road", "sidewalk", "terrain"):
            members = [(j, i, q) for (j, i, q, cq) in flat if cq == c_]
            if not members:
                continue
            comps = polys_of(U([q for _, _, q in members]).buffer(0.02))
            trc = shapely.STRtree(comps)
            small = [k_ for k_, g_ in enumerate(comps) if g_.area < PAR["recat_area"]]
            if not small:
                continue
            best = {}
            for k_ in small:
                ring_ = comps[k_].buffer(0.75).difference(comps[k_])
                sc_ = {c2: ring_.intersection(CU[c2]).area for c2 in CU if c2 != c_ and not CU[c2].is_empty}
                if sc_ and max(sc_.values()) > 0.3 * ring_.area:
                    best[k_] = max(sc_, key=sc_.get)
            for j, i, q in members:
                hit = trc.query(q.representative_point(), predicate="intersects")
                for k_ in hit:
                    if int(k_) in best:
                        ter_cat[j][i] = best[int(k_)]; n_recat += 1; break
    log["terrain_piece_recat_small"] = n_recat
    TER_rest = POLY(DIFF(TERp, U(cov).buffer(0.01))) if cov else TERp
    TER_rest = unary_union([p for p in polys_of(TER_rest) if p.area >= 0.05]) if not TER_rest.is_empty else TER_rest
    log["terrain_piece_category"] = {f"{a}->{b}": n for (a, b), n in cat_stat.items()}
    log["terrain_build"] = dict(delivered_pieces=len(cov), rest_m2=round(TER_rest.area, 1) if not TER_rest.is_empty else 0.0)

    def paste_delivered(objs, Z):
        """local hard rollback: new ground objects minus Z (each piece keeps its plane) + delivered ground polygons inside Z"""
        shapely.prepare(Z); res = []
        for o in objs:
            q = np.asarray(o["poly"], float); pq = Polygon(q[:, :2])
            if not pq.is_valid:
                pq = pq.buffer(0)
            if not pq.intersects(Z):
                res.append(o); continue
            b = np.linalg.lstsq(np.c_[q[:, :2], np.ones(len(q))], q[:, 2], rcond=None)[0]
            for r_ in tiles(DIFF(pq, Z), 1e9):
                c = ring_xy(r_)
                if len(c) >= 3 and Polygon(c).is_valid and Polygon(c).area >= 0.02:
                    o2 = dict(o); o2["poly"] = np.round(np.c_[c, c @ b[:2] + b[2]], 4).tolist(); o2["id"] = f"{o['id']}_c{len(res)}"; res.append(o2)
        for j in tr_old.query(Z, predicate="intersects"):
            o = old[int(j)]; b = old_B[int(j)]
            for r_ in tiles(opoly[int(j)][1].intersection(Z), 1e9):
                c = ring_xy(r_)
                if len(c) >= 3 and Polygon(c).is_valid and Polygon(c).area >= 0.005:
                    res.append(dict(id=f"gf2rb_{o.get('id')}_{len(res)}", category=o["category"], kind=o.get("kind", "stuff"), poly=np.round(np.c_[c, c @ b[:2] + b[2]], 4).tolist(),
                                    thickness=o.get("thickness", 0.1), provenance=dict(extent="delivered ground polygon (local hard rollback, fallback cell)", height="delivered plane")))
        return res

    def build():
        objs = []

        def add(cat, p, b, prov, thick, extra=None):
            c = ring_xy(p)
            if len(c) >= 3 and not Polygon(c).is_valid:
                for q in polys_of(shapely.make_valid(Polygon(c))):
                    for q2 in no_holes(q):
                        if q2.area >= 0.02 and Polygon(ring_xy(q2)).is_valid:
                            add(cat, q2, b, prov, thick, extra)
                return
            if len(c) < 3 or Polygon(c).area < 0.02:
                return
            z = c[:, 0] * b[0] + c[:, 1] * b[1] + b[2]
            o = dict(id=f"gf2_{cat}_{len(objs):05d}", category=cat, kind="stuff", poly=np.round(np.c_[c, z], 4).tolist(), thickness=round(float(thick), 3), provenance=prov)
            if extra:
                o.update(extra)
            objs.append(o)
        hp = "own-category LiDAR fit (layer nearest the delivered surface), fading to the delivered height beyond 2-6 m from LiDAR; per-vertex z on small tiles (continuous surface)"

        def addv(cat, p, zf, prov, thick, extra=None):
            c = ring_xy(p)
            if len(c) < 3:
                return
            z = zf(c); A_ = np.c_[c, np.ones(len(c))]; b = np.linalg.lstsq(A_, z, rcond=None)[0]
            if not Polygon(c).is_valid:
                add(cat, p, b, prov, thick, extra); return
            o = dict(id=f"gf2_{cat}_{len(objs):05d}", category=cat, kind="stuff", poly=np.round(np.c_[c, z], 4).tolist(), thickness=round(float(thick), 3), provenance=prov)
            if extra:
                o.update(extra)
            if Polygon(c).area >= 0.02:
                objs.append(o)
        TS = PAR["v_tile"]
        for p in tiles(R, TS):
            addv("road", p, zR, dict(extent="map drivable area" if ds == "nuscenes" else "delivered road snapped to the measured curb line", height=hp), 0.1)
        def chop(g, e, i0, i1, L_=None):
            if g.is_empty:
                return []
            n = max(1, int(round((i1 - i0) / (L_ or TS)))); cuts = np.linspace(i0, i1, n + 1).round().astype(int)[1:-1]; parts = [g]
            for c_ in cuts:
                p0 = e["st"][c_] - e["sn"][c_] * 3.0; p1 = e["st"][c_] + e["sn"][c_] * 16.0; L = LineString([p0, p1]); nxt = []
                for q in parts:
                    try:
                        nxt += polys_of(split(q, L)) if q.intersects(L) else [q]
                    except Exception:
                        nxt.append(q)
                parts = nxt
            return [r for q in parts for r in tiles(q, 1e9)]
        for k, r in enumerate(runs):
            e = edges[r["edge"]]
            for q in chop(run_sw[k], e, r["i0"], r["i1"], PAR["sw_chunk"]):
                ce = np.array(q.representative_point().coords[0])[None]; stp = float(zS(ce)[0] - zR(ce)[0])
                addv("sidewalk", q, zS, dict(extent=f"parallel offset of the measured curb line ({e['kind']}), width {r['width']:.2f} m measured", height=hp),
                     float(np.clip(stp + 0.15, PAR["skirt"], 1.0)), dict(surface_group=f"gf2_sw_run{k}"))
            for q in chop(run_cb[k], e, r["i0"], r["i1"], PAR["curb_chunk"]):
                ce = np.array(q.representative_point().coords[0])[None]; stp = float(zS(ce)[0] - zR(ce)[0])
                addv("curb", q, zS, dict(extent=f"{PAR['curb_w']} m strip at the measured curb face", height="top = sidewalk field"), float(np.clip(stp + 0.06, 0.06, 0.6)), dict(surface_group=f"gf2_sw_run{k}"))
        for k, c in enumerate(curb_only):
            e = edges[c["edge"]]
            for q in chop(co_cb[k], e, c["i0"], c["i1"], PAR["curb_chunk"]):
                ce = np.array(q.representative_point().coords[0])[None]; stp = float(zS(ce)[0] - zR(ce)[0])
                addv("curb", q, zS, dict(extent=f"{PAR['curb_w']} m strip at the measured curb face (no sidewalk)", height="top = sidewalk / verge field"), float(np.clip(stp + 0.06, 0.06, 0.6)))
        for G_, prov in ((SW2, "structure-layer / map walkway sidewalk away from road edges"), (SWX, "terrain re-classed as paved (seg/structure/photo) or delivered footpath restored (LiDAR sidewalk seg, photo not green)")):
            for p in tiles(G_, TS):
                addv("sidewalk", p, zS, dict(extent=prov, height=hp), PAR["skirt"])
        # terrain = the delivered ground polygons clipped to the terrain region, each on its own delivered plane + the smooth LiDAR
        # correction at its centre (terraces / retaining walls / slopes of the delivered terrain kept); terrain not covered by any
        # delivered polygon is tiled on the corrected surface
        hp_t = "delivered polygon plane + smooth correction to the terrain LiDAR (fading to 0 beyond 2-6 m from LiDAR)"
        covered = []
        for j in ter_hits:
            o = old[j]; bo = old_B[j]
            for q, cq in zip(ter_pieces[j], ter_cat[j]):
                ce = np.array(q.representative_point().coords[0])[None]; dz_ = float(zT(ce)[0] - zdel(ce)[0])
                add(cq, q, np.array([bo[0], bo[1], bo[2] + dz_]), dict(extent="delivered ground polygon clipped to the terrain region", height=hp_t), PAR["skirt"])
        for p in tiles(TER_rest, PAR["ter_tile"]):
            for q, b, err in refine(p, zT, PAR["ter_planar_tol"], 0, PAR["ter_min_tile"]):
                add("terrain", q, b, dict(extent="terrain region not covered by a delivered polygon", height=hp), PAR["skirt"])
        return objs
    if os.environ.get("GF2_DEBUG_PT"):
        _x, _y = map(float, os.environ["GF2_DEBUG_PT"].split(",")); _pt = Point(_x, _y)
        print("DEBUG", {n_: (g_.distance(_pt) if not g_.is_empty else None) for n_, g_ in (("R", R), ("CURB", CURB), ("SW", SW), ("SW2", SW2), ("SWX", SWX), ("TER", TER), ("TER_rest", TER_rest), ("FOOT", FOOT))},
              "run_sw", [round(g_.distance(_pt), 3) for g_ in run_sw if not g_.is_empty and g_.distance(_pt) < 1], "ter pieces", [round(q.distance(_pt), 3) for j in ter_hits for q in ter_pieces[j] if q.distance(_pt) < 0.5])
        _o = build(); print("DEBUG objs near", [(o["category"], round(Polygon(np.asarray(o["poly"])[:, :2]).distance(_pt), 3), Polygon(np.asarray(o["poly"])[:, :2]).is_valid) for o in _o if Polygon(np.asarray(o["poly"])[:, :2]).distance(_pt) < 0.3])
        return
    LM = V.layer_mask(gd, G); gvd_cells = V.cell_dz(gd, G, lmask=LM)
    HZ = Polygon(); hard_cells = set()
    rounds = []; viol_cells = np.zeros(0, bool)
    for it in range(PAR["rounds"]):
        objs = build()
        if not HZ.is_empty:
            objs = paste_delivered(objs, HZ)
        gvn = V.GroundV(objs)
        # markings / crosswalks on top of the highest ground plane under them
        other = []
        tree = gvn.tree; nmk_fail = 0
        for o in sc["objects"]:
            cat = str(o.get("category", "")).lower()
            if "poly" in o and cat in gcat:
                continue
            o = json.loads(json.dumps(o))
            if "poly" in o and cat in ("marking", "crosswalk"):
                # topmost ground under each vertex + offset; then lifted by any deficit against a tile inside the overlap
                P3 = np.asarray(o["poly"], float); off = PAR["cw_off"] if cat == "crosswalk" else PAR["mark_off"]
                zt = gvn.z(P3[:, :2]); zt = np.where(np.isfinite(zt), zt, zR(P3[:, :2])); P4 = np.c_[P3[:, :2], zt + off]
                m_, _ = V.mark_margin(P4, gvn)
                if m_ is not None and m_ < off:
                    P4[:, 2] += off - m_
                o["poly"] = np.round(P4, 4).tolist()
            elif "boxes" in o and cat in C.REGROUND_CATS and o.get("kind") != "dynamic":
                c0 = np.asarray(o["boxes"][0]["center"], float)[None, :2]; zo = gd.z(c0)[0]; znn = gvn.z(c0)[0]
                if np.isfinite(zo) and np.isfinite(znn) and 0.005 < abs(znn - zo) < 3.0:
                    for b_ in o["boxes"]:
                        b_["center"][2] = float(b_["center"][2] + znn - zo)
            other.append(o)
        cw_objs = [o for o in other if o.get("category") == "crosswalk" and "poly" in o]
        gvn2 = V.GroundV(objs + cw_objs); dn = V.cell_dz(gvn2, G, lmask=LM); viol = V.regress(gvd_cells, dn, dict(nmin=V.NMIN_DS[ds])); worse = V.worse(gvd_cells, dn, dict(nmin=V.NMIN_DS[ds])); n_reg = int(viol.sum()); viol = viol | worse
        zb_d = gd.z(G[:, :2]); zb_n = gvn2.z(G[:, :2]); hole = float((np.isfinite(zb_d) & ~np.isfinite(zb_n)).mean())
        a_ = np.abs(dn["dz"][(dn["n"] >= 50) & np.isfinite(dn["dz"])]); ad_ = np.abs(gvd_cells["dz"][(gvd_cells["n"] >= 50) & np.isfinite(gvd_cells["dz"])])
        rounds.append(dict(round=it, viol=int(viol.sum()), reg=n_reg, worse10=int(worse.sum()), n_objs=len(objs), lidar_pts_lost_surface=round(hole, 5), dz_p50_cm=round(float(np.median(a_)) * 100, 2), dz_p90_cm=round(float(np.percentile(a_, 90)) * 100, 2),
                           deliv_dz_p50_cm=round(float(np.median(ad_)) * 100, 2), deliv_dz_p90_cm=round(float(np.percentile(ad_, 90)) * 100, 2),
                           rb_m2=round(float((RB > 0.5).sum()), 0), hard_cells=len(hard_cells),
                           cells=[(tuple(((dn["ij"][n] + 0.5) * 5.0).round(1).tolist()), round(float(dn["dz"][n]) * 100, 1), round(float(gvd_cells["dz"][n]) * 100, 1)) for n in np.nonzero(viol)[0][:12]]))
        print(key, "round", it, "viol", int(viol.sum()), "objs", len(objs), "lost", round(hole, 5), "dz p50/p90", rounds[-1]["dz_p50_cm"], rounds[-1]["dz_p90_cm"], flush=True)
        if not viol.any():
            break
        if it >= PAR["soft_rounds"] - 1:      # soft rollback did not clear them: these cells take the delivered ground as it is
            for n in np.nonzero(viol)[0]:
                ci, cj = dn["ij"][n]; hard_cells.add((int(ci), int(cj)))
            HZ = U([box(ci * 5.0 - 0.5, cj * 5.0 - 0.5, ci * 5.0 + 5.5, cj * 5.0 + 5.5) for ci, cj in hard_cells])
            continue
        # local rollback: violating cells (+ rb_grow) -> delivered height, feathered over rb_feather
        mk = np.zeros((rny, rnx), bool)
        for n in np.nonzero(viol)[0]:
            ci, cj = dn["ij"][n]; xa, ya = ci * 5.0 - PAR["rb_grow"], cj * 5.0 - PAR["rb_grow"]; xb, yb = xa + 5.0 + 2 * PAR["rb_grow"], ya + 5.0 + 2 * PAR["rb_grow"]
            ia, ib = int(np.floor(xa - rx0)), int(np.ceil(xb - rx0)); ja, jb = int(np.floor(ya - ry0)), int(np.ceil(yb - ry0))
            mk[max(ja, 0):max(jb, 0), max(ia, 0):max(ib, 0)] = True
        dist = ndimage.distance_transform_edt(~(mk | (RB >= 0.999)))
        RB = np.maximum(RB, np.clip(1 - dist / PAR["rb_feather"], 0, 1))
        viol_cells = viol
    fallback = bool(rounds[-1]["viol"] > 0) and not PAR.get("no_fallback")
    if fallback:      # whole ground layer back to the delivered one (geometry + heights), markings untouched
        sc_raw = dict(sc); sc_raw["objects"] = objs + other; json.dump(sc_raw, open(f"{out}/scene_v2_pre_fallback.json", "w"))
        objs = [json.loads(json.dumps(o)) for o in old]
        other = [json.loads(json.dumps(o)) for o in sc["objects"] if not ("poly" in o and str(o.get("category", "")).lower() in gcat)]
    # mark check: every marking / crosswalk vertex above the highest ground plane under it
    gvf = V.GroundV(objs); mfail = 0; mtot = 0; mworst = []
    for o in other:
        if "poly" in o and o.get("category") in ("marking", "crosswalk"):
            m_, _ = V.mark_margin(np.asarray(o["poly"], float), gvf); mtot += 1
            if m_ is not None and m_ < 0.005:
                mfail += 1; mworst.append((o.get("id"), round(m_, 3)))
    log["mark_check"] = dict(n=mtot, below_ground=mfail, worst=sorted(mworst, key=lambda t: t[1])[:10])
    log["rounds"] = rounds; log["fallback_to_delivered_ground"] = fallback; log["rb_m2"] = round(float((RB > 0.5).sum()), 0)
    sc2 = dict(sc); sc2["objects"] = objs + other
    sc2["fix_all_v2_v21"] = dict(src=src, script="code/blockout_gold/fix_all_v2_v21/fix_ground_v2.py", par=PAR, now_local=(time.strftime("%m-%d %H:%M") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), fallback=fallback)
    json.dump(sc2, open(f"{out}/scene.json", "w"))
    from collections import Counter
    log["new_counts"] = dict(Counter(o["category"] for o in objs))
    log["runs"] = [dict(edge=r["edge"], len_m=r["i1"] - r["i0"] + 1, width=r["width"], gap=r["gap"], step=round(r["step"], 3), step_src=r["step_src"]) for r in runs]
    log["secs"] = round(time.time() - t0, 1)
    json.dump(log, open(f"{out}/fix_log.json", "w"), indent=1, default=float)
    json.dump(dict(edges=[np.round(e["xy"], 3).tolist() for e in edges], outward=[np.round(e["n"], 4).tolist() for e in edges], t_curb=[t_c0, t_c1],
                   map_edges=[np.round(e["xy_map"], 3).tolist() for e in edges]), open(f"{out}/edges.json", "w"))
    print(key, "done", log["new_counts"], "viol", rounds[-1]["viol"], "fallback", fallback, "marks below", mfail, log["secs"], "s", flush=True)


if __name__ == "__main__":
    main()
