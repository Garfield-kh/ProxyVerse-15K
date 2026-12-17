#!/usr/bin/env python
"""ground_quality.py (far_slope draft, copied unchanged; wired into blk ad as item (g) by ad_ground.py) -- "ground quality" check for AD blockouts.
Extends road_flat.py (carriageway, <=30 m, local-plane residual only) with:
  R  carriageway height vs LiDAR, NO distance limit, bands 0-30 / 30-80 / 80+ m from the camera path:
     dev_lidar  = share of road cells with |road z - LiDAR cell median| > 0.30 m (cells with >= 2 LiDAR ground pts)
     dev_ext    = (beyond 30 m) share of road cells with |road z - E| > 0.5 m + 1 % of the extrapolation distance, where E is a
                  robust plane fitted to the NEAR (<= 30 m) LiDAR road ground closest to the cell (catches roads pasted to overpasses /
                  bus roofs even when the LiDAR ground proxy itself is contaminated there)
     g_suspect  = share of far road cells whose LiDAR "ground" is > 1.0 m above E (proxy contaminated: overpass deck, vehicle roof)
  S  sidewalk flatness (0.25 m grid, all distances, same bands):
     s_bump     = share of sidewalk cells > 3 cm off the local plane of a 2 m window
     s_step     = share of 4-neighbour sidewalk cell pairs belonging to DIFFERENT polys whose heights differ by > 3 cm (tile steps)
     s_lidar    = share of sidewalk cells with |z - LiDAR| > 0.10 m
  C  curb / edge: curb step = (sidewalk|curb top) - adjacent road top within 1 m; share of road-sidewalk contact with step < 3 cm or
     > 35 cm or negative; outline raggedness = perimeter / perimeter after Douglas-Peucker(0.25 m) for sidewalk and curb polys
     (staircase raster outlines ~1.2-1.4, straight edges ~1.0); n_side_polys per 100 m of camera path.
  python ground_quality.py --scene PATH --adref DIR [--out JSON]"""
import argparse, json, math, os, sys
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import road_flat as RF

ROAD = ("road", "drivable_area", "lane"); SIDE = ("sidewalk",); CURB = ("curb",)
BANDS = ((0, 30), (30, 80), (80, 1e9))


def tris(sc, cats):
    T, I = [], []
    for k, o in enumerate(sc["objects"]):
        if "poly" not in o or str(o.get("category", "")).lower() not in cats:
            continue
        Pp = np.asarray(o["poly"], float)
        if len(Pp) < 3:
            continue
        for a, b, c in RF.earclip([tuple(p[:2]) for p in Pp]):
            T.append(Pp[[a, b, c], :3]); I.append(k)
    return (np.array(T) if T else np.zeros((0, 3, 3))), np.array(I, int)


def raster(T, I, x0, y0, nx, ny, res):
    Z = np.full((ny, nx), -np.inf); ID = np.full((ny, nx), -1)
    for t, k in zip(T, I):
        xs, ys = (t[:, 0] - x0) / res - 0.5, (t[:, 1] - y0) / res - 0.5
        i0, i1 = max(0, int(math.ceil(xs.min()))), min(nx - 1, int(math.floor(xs.max())))
        j0, j1 = max(0, int(math.ceil(ys.min()))), min(ny - 1, int(math.floor(ys.max())))
        if i1 < i0 or j1 < j0:
            continue
        II, JJ = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1)); px, py = II.ravel().astype(float), JJ.ravel().astype(float)
        (ax, ay), (bx, by), (cx, cy) = zip(xs, ys); d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-12:
            continue
        l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / d; l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / d; l3 = 1 - l1 - l2
        m = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        if not m.any():
            continue
        z = l1[m] * t[0, 2] + l2[m] * t[1, 2] + l3[m] * t[2, 2]; jj, ii = JJ.ravel()[m], II.ravel()[m]
        upd = z > Z[jj, ii]; Z[jj[upd], ii[upd]] = z[upd]; ID[jj[upd], ii[upd]] = k
    return Z, ID


def cell_median(G, x0, y0, nx, ny, res, minpts=2):
    g = G[(G[:, 0] >= x0) & (G[:, 0] < x0 + nx * res) & (G[:, 1] >= y0) & (G[:, 1] < y0 + ny * res)]
    L = np.full(ny * nx, np.nan)
    if not len(g):
        return L.reshape(ny, nx)
    lin = ((g[:, 1] - y0) / res).astype(int) * nx + ((g[:, 0] - x0) / res).astype(int)
    o = np.argsort(lin); lin, z = lin[o], g[o, 2]; u, st, cnt = np.unique(lin, return_index=True, return_counts=True)
    med = np.array([np.median(z[s:s + c]) for s, c in zip(st, cnt)]); k = cnt >= minpts; L[u[k]] = med[k]
    return L.reshape(ny, nx)


def local_resid(Z, M, win, res):
    """residual from LSQ plane of masked cells in a win x win window (same algebra as road_flat.plane_resid, any window)"""
    r = max(1, int(round(win / res / 2))); ny, nx = Z.shape
    J, I = np.mgrid[0:ny, 0:nx].astype(float); w = M.astype(float); z = np.where(M, Z, 0.0)
    S = {k: RF.box(v, r) for k, v in dict(n=w, x=w * I, y=w * J, z=w * z, xx=w * I * I, xy=w * I * J, yy=w * J * J, xz=w * I * z, yz=w * J * z).items()}
    A = np.stack([np.stack([S["xx"], S["xy"], S["x"]], -1), np.stack([S["xy"], S["yy"], S["y"]], -1), np.stack([S["x"], S["y"], S["n"]], -1)], -2)
    b = np.stack([S["xz"], S["yz"], S["z"]], -1); out = np.full(Z.shape, np.nan)
    ok = M & (S["n"] >= 0.3 * (2 * r + 1) ** 2) & (np.abs(np.linalg.det(A)) > 1e-6)
    if ok.any():
        sol = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]; out[ok] = Z[ok] - (sol[:, 0] * I[ok] + sol[:, 1] * J[ok] + sol[:, 2])
    return out


def dp(pts, tol):
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]; ab = b - a; n = np.linalg.norm(ab)
    d = np.abs(np.cross(ab, pts - a)) / n if n > 1e-9 else np.linalg.norm(pts - a, axis=1)
    i = int(np.argmax(d))
    if d[i] > tol:
        return np.vstack([dp(pts[:i + 1], tol)[:-1], dp(pts[i:], tol)])
    return np.vstack([a, b])


def ragged(sc, cats, tol=0.25):
    L0 = L1 = 0.0; n = 0; small = 0
    for o in sc["objects"]:
        if "poly" not in o or str(o.get("category", "")).lower() not in cats:
            continue
        p = np.asarray(o["poly"], float)[:, :2]
        if len(p) < 3:
            continue
        n += 1; ring = np.vstack([p, p[:1]]); per = np.linalg.norm(np.diff(ring, axis=0), axis=1).sum()
        area = 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
        small += area < 1.0
        k = int(np.argmax(np.linalg.norm(p - p[0], axis=1)))           # split ring at the farthest vertex, simplify both halves
        q = np.vstack([dp(ring[:k + 1], tol), dp(ring[k:], tol)[1:]]); per2 = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
        L0 += per; L1 += per2
    return dict(n=n, n_small_lt1m2=int(small), ragged=round(L0 / L1, 3) if L1 > 0 else None)


def band_of(d):
    return [(d >= a) & (d < b) for a, b in BANDS]


def check(sc, G, adref=None, cam=None, seg_ground=False):
    """seg_ground=True: G is semantic LiDAR ground (Waymo lidar_seg) -> far cells WITH LiDAR are trusted; False: geometric proxy (nuScenes)"""
    if cam is None:
        cam = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in sc["frames"]])
    camxy = cam[:, :2]; out = dict(n_frames=len(cam), path_len_m=round(float(np.linalg.norm(np.diff(camxy, axis=0), axis=1).sum()), 1))
    TR, IR = tris(sc, ROAD); TS, IS = tris(sc, SIDE); TC, IC = tris(sc, CURB)
    allT = [t for t in (TR, TS, TC) if len(t)]
    if not len(TR):
        out["err"] = "no road"; return out
    A = np.concatenate(allT)[..., :2].reshape(-1, 2)
    lo = np.maximum(A.min(0), camxy.min(0) - 150); hi = np.minimum(A.max(0), camxy.max(0) + 150)
    # ---------- R: carriageway (0.5 m)
    res = 0.5; nx, ny = int((hi[0] - lo[0]) / res) + 1, int((hi[1] - lo[1]) / res) + 1
    Zr, _ = raster(TR, IR, lo[0], lo[1], nx, ny, res); Mr = np.isfinite(Zr)
    gx, gy = np.meshgrid(lo[0] + (np.arange(nx) + 0.5) * res, lo[1] + (np.arange(ny) + 0.5) * res)
    kd = cKDTree(camxy); dcam = kd.query(np.stack([gx.ravel(), gy.ravel()], 1))[0].reshape(ny, nx)
    L = cell_median(G, lo[0], lo[1], nx, ny, res)
    ML = Mr & np.isfinite(L); dz = np.where(ML, Zr - L, np.nan)
    # near reference: LiDAR road cells within 30 m, on 1 m blocks, used for the far extrapolation
    near = ML & (dcam <= 30)
    ys, xs = np.nonzero(near); sub = (ys // 2) * 100000 + (xs // 2); _, first = np.unique(sub, return_index=True)
    NP = np.stack([gx[ys[first], xs[first]], gy[ys[first], xs[first]], L[ys[first], xs[first]]], 1)
    E = np.full(Zr.shape, np.nan); far = Mr & (dcam > 30)
    if len(NP) >= 30 and far.any():
        kn = cKDTree(NP[:, :2]); fy, fx = np.nonzero(far)
        blk = (fy // 4) * 100000 + (fx // 4); ub, inv = np.unique(blk, return_inverse=True)   # one fit per 2 m block
        K = min(800, len(NP))
        cy = np.zeros(len(ub)); cx = np.zeros(len(ub)); np.add.at(cy, inv, gy[fy, fx]); np.add.at(cx, inv, gx[fy, fx]); c = np.bincount(inv)
        ctr = np.stack([cx / c, cy / c], 1); dd, ii = kn.query(ctr, k=K); ev = np.zeros(len(ub))
        for j in range(len(ub)):
            q = NP[ii[j]]; Aq = np.c_[q[:, 0] - ctr[j, 0], q[:, 1] - ctr[j, 1], np.ones(len(q))]; bq = np.linalg.lstsq(Aq, q[:, 2], rcond=None)[0]
            for _ in range(4):
                e = q[:, 2] - Aq @ bq; w = np.minimum(1, 0.1 / np.maximum(np.abs(e), 1e-3)); bq = np.linalg.lstsq(Aq * w[:, None], q[:, 2] * w, rcond=None)[0]
            ev[j] = bq[2]
        E[fy, fx] = ev[inv]
        extd = np.full(Zr.shape, np.nan); extd[fy, fx] = dd[:, 0][inv]
    else:
        extd = np.full(Zr.shape, np.nan)
    tol = 0.5 + 0.01 * np.nan_to_num(extd)
    R = {}
    for (a, b), bm in zip(BANDS, band_of(dcam)):
        m = Mr & bm; tag = f"{a}-{int(b) if b < 1e8 else 'inf'}"
        if m.sum() < 20:
            R[tag] = dict(area=round(float(m.sum()) * res * res)); continue
        ml = ML & bm; v = np.abs(dz[ml])
        r = dict(area=round(float(m.sum()) * res * res), lidar_cov=round(float(ml.sum() / m.sum()), 3),
                 dev_lidar=round(float((v > 0.3).mean()), 4) if v.size >= 20 else None,
                 dev_lidar_p95=round(float(np.percentile(v, 95)), 2) if v.size >= 20 else None,
                 bias_lidar=round(float(np.median(dz[ml])), 3) if v.size >= 20 else None)
        if a >= 30:
            me = m & np.isfinite(E)
            if me.sum() >= 20:
                de = (Zr - E)[me]; r.update(dev_ext=round(float((np.abs(de) > tol[me]).mean()), 4), ext_p95=round(float(np.percentile(np.abs(de), 95)), 2),
                                            ext_up_max=round(float(de.max()), 2), ext_dn_min=round(float(de.min()), 2))
                gt = np.maximum(1.0, 0.03 * np.nan_to_num(extd[me]))
                has = ndimage.maximum_filter(np.isfinite(L).astype(np.uint8), size=5)[me] > 0      # LiDAR ground within ~1 m
                unsup = ~has if seg_ground else np.ones_like(has)
                r.update(gross_unsup_up_m2=round(float(((de > gt) & unsup).sum()) * res * res), gross_unsup_dn_m2=round(float(((de < -gt) & unsup).sum()) * res * res))
                r.update(gross_up_m2=round(float((de > gt).sum()) * res * res), gross_dn_m2=round(float((de < -gt).sum()) * res * res))
                mg = me & ML
                if mg.sum() >= 20:
                    gs = (L - E)[mg] > 1.0; r["g_suspect"] = round(float(gs.mean()), 4)
                    # road follows the suspect LiDAR (pasted to overpass / roof)
                    r["road_on_suspect"] = round(float((gs & (np.abs((Zr - L)[mg]) < 0.5)).mean()), 4)
        R[tag] = r
    out["road"] = R
    # ---------- S / C: sidewalk + curb (0.25 m)
    if len(TS):
        res2 = 0.25; nx2, ny2 = int((hi[0] - lo[0]) / res2) + 1, int((hi[1] - lo[1]) / res2) + 1
        Zs, Is = raster(TS, IS, lo[0], lo[1], nx2, ny2, res2); Ms = np.isfinite(Zs)
        Zr2, _ = raster(TR, IR, lo[0], lo[1], nx2, ny2, res2)
        Zc2, _ = raster(TC, IC, lo[0], lo[1], nx2, ny2, res2) if len(TC) else (np.full((ny2, nx2), -np.inf), None)
        gx2, gy2 = np.meshgrid(lo[0] + (np.arange(nx2) + 0.5) * res2, lo[1] + (np.arange(ny2) + 0.5) * res2)
        dcam2 = kd.query(np.stack([gx2.ravel(), gy2.ravel()], 1))[0].reshape(ny2, nx2)
        rs = local_resid(np.where(Ms, Zs, 0.0), Ms, 2.0, res2)
        L2 = cell_median(G, lo[0], lo[1], nx2 // 2, ny2 // 2, 0.5); L2 = np.kron(L2, np.ones((2, 2)))
        L2 = np.pad(L2, ((0, ny2 - L2.shape[0]), (0, nx2 - L2.shape[1])), constant_values=np.nan)
        # steps between different sidewalk polys (4-neighbours)
        st_h = Ms[:, 1:] & Ms[:, :-1] & (Is[:, 1:] != Is[:, :-1]); st_v = Ms[1:] & Ms[:-1] & (Is[1:] != Is[:-1])
        jh = np.abs(Zs[:, 1:] - Zs[:, :-1]); jv = np.abs(Zs[1:] - Zs[:-1])
        allh = Ms[:, 1:] & Ms[:, :-1]; allv = Ms[1:] & Ms[:-1]
        side_top = np.maximum(Zs, Zc2); Mside = np.isfinite(side_top)
        rd = ndimage.grey_dilation(np.where(np.isfinite(Zr2), Zr2, -1e9), size=(9, 9))
        cont = Mside & ~np.isfinite(Zr2) & (rd > -1e8)
        S = {}
        for (a, b), bm in zip(BANDS, band_of(dcam2)):
            m = Ms & bm; tag = f"{a}-{int(b) if b < 1e8 else 'inf'}"
            if m.sum() < 40:
                S[tag] = dict(area=round(float(m.sum()) * res2 * res2)); continue
            v = np.abs(rs[m & np.isfinite(rs)]) * 100
            bh, bv = bm[:, 1:] & bm[:, :-1], bm[1:] & bm[:-1]
            nst = int((st_h & bh & (jh > 0.03)).sum() + (st_v & bv & (jv > 0.03)).sum()); nall = int((allh & bh).sum() + (allv & bv).sum())
            ml = m & np.isfinite(L2); dl = (Zs - L2)[ml]
            c_ = cont & bm; step = (side_top - rd)[c_]
            s = dict(area=round(float(m.sum()) * res2 * res2), s_bump=round(float((v > 3).mean()), 4) if v.size else None,
                     s_bump_p95_cm=round(float(np.percentile(v, 95)), 1) if v.size else None,
                     s_step=round(nst / max(nall, 1), 4), s_step_cells=nst,
                     s_lidar=round(float((np.abs(dl) > 0.10).mean()), 4) if dl.size >= 40 else None,
                     s_bias=round(float(np.median(dl)), 3) if dl.size >= 40 else None)
            if step.size >= 20:
                s.update(curb_step_med=round(float(np.median(step)), 3), curb_lt3cm=round(float((step < 0.03).mean()), 3),
                         curb_gt35cm=round(float((step > 0.35).mean()), 3))
            # worst places: 10 m tiles with >= 20 m^2 sidewalk where > 30 % of the cells are > 3 cm off the 2 m plane
            tj, ti = np.nonzero(m & np.isfinite(rs)); tk = (tj // 40) * 100000 + ti // 40; bad = np.abs(rs[tj, ti]) > 0.03
            ut, inv_t = np.unique(tk, return_inverse=True); ntile = np.bincount(inv_t); nbad = np.bincount(inv_t, weights=bad)
            ok_t = ntile * res2 * res2 >= 20; s.update(bad_tiles=int(((nbad / ntile > 0.3) & ok_t).sum()), tiles=int(ok_t.sum()))
            S[tag] = s
        out["side"] = S
    out["side_outline"] = ragged(sc, SIDE); out["curb_outline"] = ragged(sc, CURB)
    out["n_side_per_100m"] = round(out["side_outline"]["n"] / max(out["path_len_m"], 1) * 100, 1)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--adref", required=True); ap.add_argument("--out")
    a = ap.parse_args(); sc = json.load(open(a.scene)); G = np.load(f"{a.adref}/ground.npz")["G"]
    r = check(sc, G); r["scene"] = a.scene; r["adref"] = a.adref
    s = json.dumps(r); print(s)
    if a.out:
        open(a.out, "w").write(s)


if __name__ == "__main__":
    main()
