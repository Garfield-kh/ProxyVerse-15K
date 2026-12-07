#!/usr/bin/env python
"""batch30_v20: carriageway flatness check (AD item f, added after a review of waymo_2105808889850693535: "road surface bumpy, lane
lines twist with it"; err_c and AD a-e did not catch it). Rule: the carriageway (categories road / drivable_area / lane) is ONE smooth
surface -- one plane or a few large triangles; no local ups and downs.
Measure (only the blockout's own road mesh, no prior shape is imposed):
  1. top surface of every road poly (ear-clipped, vertex z) rasterised on a 0.5 m xy grid (max z where polys overlap), cells within
     R_CAM = 30 m of the camera path (where the photos show the road and its lane lines);
  2. local plane residual: at each cell, least-squares plane over the road cells in the W = 10 m x 10 m window around it (a hill,
     a slope or a crossfall is a plane at this scale and costs nothing); residual = cell z - plane(cell);
  3. bump_p95_cm = 95th percentile of |residual| (cm); bump_frac = share of road cells with |residual| > 3 cm;
     slope_jump_deg_p95 = 95th percentile of the angle between neighbouring road triangles' normals (area-weighted, shared edges).
  The same residual on the LiDAR ground points (ad_ref ground.npz, 0.5 m cell medians, >= 3 points, same road cells) is reported as
  lidar_bump_p95_cm = sensor roughness + noise for reference.
  4. normal change: angle between the local-plane normals of road cells 5 m apart; nrm_frac = share > 2 deg; nrm_frac_flat = the same
     share counted only where the LiDAR ground normals of the same two cells differ by <= 2 deg (no real slope break / crown there).
  PASS = bump_frac <= TH_FRAC and nrm_frac_flat <= TH_FRAC (rule: any 5 m of carriageway within 3 cm of its plane, normals within 2 deg). Thresholds calibrated on the 10 finished scenes (dual 4 + step2 4 +
  step1 2, final versions; waymo_2105808889850693535 step2 fix = the known failure case).
  python road_flat.py --key K --scene PATH [--scene ...] [--out JSON]"""
import argparse, json, math, os, sys
import numpy as np
P = os.environ["V2B_PROJ"]; V2 = f"{P}/blockout/gold_seqrun_v20/v2far"
ROAD = ("road", "drivable_area", "lane")
RES = 0.5; WIN = 5.0; R_CAM = 30.0; BUMP_CM = 3.0; NRM_DEG = 2.0
TH_FRAC = 0.05; TH_NRM = 2.0      # calibrated (REVIEW_ISSUES.md, road flatness section)


def earclip(xy):
    n = len(xy)
    if n == 3:
        return [(0, 1, 2)]
    idx = list(range(n)); area = 0.5 * sum(xy[i][0] * xy[(i + 1) % n][1] - xy[(i + 1) % n][0] * xy[i][1] for i in range(n))
    if area < 0:
        idx = idx[::-1]
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    tris = []; guard = 0
    while len(idx) > 3 and guard < 10 * n:
        guard += 1; m = len(idx); ok = False
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = xy[i0], xy[i1], xy[i2]
            if cross(a, b, c) <= 1e-12:
                continue
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = xy[j]
                if cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0:
                    inside = True; break
            if inside:
                continue
            tris.append((i0, i1, i2)); idx.pop(k); ok = True; break
        if not ok:
            break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


def road_tris(sc):
    T = []
    for o in sc["objects"]:
        if "poly" not in o or str(o.get("category", "")).lower() not in ROAD:
            continue
        Pp = np.asarray(o["poly"], float)
        if len(Pp) < 3:
            continue
        for a, b, c in earclip([tuple(p[:2]) for p in Pp]):
            T.append(Pp[[a, b, c], :3])
    return np.array(T) if T else np.zeros((0, 3, 3))


def raster(T, x0, y0, nx, ny):
    Z = np.full((ny, nx), -np.inf)
    for t in T:
        xs, ys = (t[:, 0] - x0) / RES - 0.5, (t[:, 1] - y0) / RES - 0.5
        i0, i1 = max(0, int(math.ceil(xs.min()))), min(nx - 1, int(math.floor(xs.max())))
        j0, j1 = max(0, int(math.ceil(ys.min()))), min(ny - 1, int(math.floor(ys.max())))
        if i1 < i0 or j1 < j0:
            continue
        I, J = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
        px, py = I.ravel().astype(float), J.ravel().astype(float)
        (ax, ay), (bx, by), (cx, cy) = zip(xs, ys)
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-12:
            continue
        l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / d; l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / d; l3 = 1 - l1 - l2
        m = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        if not m.any():
            continue
        z = l1[m] * t[0, 2] + l2[m] * t[1, 2] + l3[m] * t[2, 2]; jj, ii = J.ravel()[m], I.ravel()[m]
        np.maximum.at(Z, (jj, ii), z)
    return Z


def box(a, r):
    """sum over a (2r+1)^2 window (zero padded), via cumulative sums"""
    c = np.pad(a, ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
    return c[2 * r + 1:, 2 * r + 1:] - c[:-2 * r - 1, 2 * r + 1:] - c[2 * r + 1:, :-2 * r - 1] + c[:-2 * r - 1, :-2 * r - 1]


def plane_resid(Z, M):
    """residual of each masked cell from the LSQ plane of the masked cells in its WIN window (local coordinates)"""
    r = int(round(WIN / RES / 2)); ny, nx = Z.shape
    J, I = np.mgrid[0:ny, 0:nx].astype(float); w = M.astype(float); z = np.where(M, Z, 0.0)
    out = np.full(Z.shape, np.nan)
    S = {k: box(v, r) for k, v in dict(n=w, x=w * I, y=w * J, z=w * z, xx=w * I * I, xy=w * I * J, yy=w * J * J, xz=w * I * z, yz=w * J * z).items()}
    A = np.stack([np.stack([S["xx"], S["xy"], S["x"]], -1), np.stack([S["xy"], S["yy"], S["y"]], -1), np.stack([S["x"], S["y"], S["n"]], -1)], -2)
    b = np.stack([S["xz"], S["yz"], S["z"]], -1)
    ok = M & (S["n"] >= 0.3 * (2 * r + 1) ** 2) & (np.abs(np.linalg.det(A)) > 1e-6)
    sol = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    out[ok] = Z[ok] - (sol[:, 0] * I[ok] + sol[:, 1] * J[ok] + sol[:, 2])
    N = np.full(Z.shape + (3,), np.nan); n_ = np.stack([-sol[:, 0] / RES, -sol[:, 1] / RES, np.ones(len(sol))], 1)
    N[ok] = n_ / np.linalg.norm(n_, axis=1, keepdims=True)
    return out, N


def normal_change(N, M):
    """angle (deg) between the local-plane normals of road cells WIN apart (x and y neighbours)"""
    s = int(round(WIN / RES)); out = []
    for a, b in ((N[:, :-s], N[:, s:]), (N[:-s], N[s:])):
        ma = (M[:, :-s] & M[:, s:]) if a.shape[1] != N.shape[1] else (M[:-s] & M[s:])
        d = np.einsum("...k,...k->...", a, b); v = d[ma & np.isfinite(d)]
        out.append(np.degrees(np.arccos(np.clip(v, -1, 1))))
    return np.concatenate(out) if out else np.zeros(0)


def normal_jumps(T):
    """area-weighted p95 angle between normals of road triangles sharing an edge (vertices matched at 1 mm)"""
    if len(T) < 2:
        return None
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = 0.5 * np.linalg.norm(n, axis=1); n = n / (2 * a[:, None] + 1e-12)
    n[n[:, 2] < 0] *= -1
    E = {}
    for t in range(len(T)):
        for u, v in ((0, 1), (1, 2), (2, 0)):
            k = tuple(sorted((tuple(np.round(T[t, u, :2] * 1000).astype(int)), tuple(np.round(T[t, v, :2] * 1000).astype(int)))))
            E.setdefault(k, []).append(t)
    ang, w = [], []
    for k, ts in E.items():
        if len(ts) == 2:
            i, j = ts; ang.append(math.degrees(math.acos(float(np.clip(n[i] @ n[j], -1, 1))))); w.append(min(a[i], a[j]))
    if not ang:
        return None
    ang, w = np.array(ang), np.array(w); o = np.argsort(ang); cw = np.cumsum(w[o]) / w.sum()
    return float(ang[o][np.searchsorted(cw, 0.95)])


def check(key, sc, ground=None, cam=None, adref=None, tri_jumps=True):
    """camera path = the scene's own frames (c2w translation), so the scene frame never has to match an AD reference; LiDAR ground =
    <adref>/ground.npz (default v2far/_adref/<key>; step1 scenes are in the step1 frame -> gold_seqrun_v20/adref/<key>)"""
    T = road_tris(sc)
    if cam is None:
        cam = np.array([np.asarray(f["c2w"], float)[:2, 3] for f in sc["frames"]])
    if ground is None:
        gz = f"{adref or f'{V2}/_adref/{key}'}/ground.npz"
        ground = np.load(gz)["G"] if os.path.exists(gz) else None
    res = dict(rule=f"road/drivable_area/lane top surface on a {RES} m grid within {R_CAM} m of the camera path; residual from the local "
                    f"LSQ plane of a {WIN} m window; PASS = share(|res| > {BUMP_CM} cm) <= {TH_FRAC} and share(normal change over {WIN} m > {NRM_DEG} deg where LiDAR shows <= {NRM_DEG} deg) <= {TH_FRAC}",
               n_road_polys=int(sum(1 for o in sc["objects"] if "poly" in o and str(o.get("category", "")).lower() in ROAD)), n_road_tris=int(len(T)))
    if not len(T):
        res.update(pass_=False, line="f road surface flatness FAIL (no road surface)"); return res
    lo = np.maximum(T[..., :2].reshape(-1, 2).min(0), cam.min(0) - R_CAM - 1); hi = np.minimum(T[..., :2].reshape(-1, 2).max(0), cam.max(0) + R_CAM + 1)
    nx, ny = int((hi[0] - lo[0]) / RES) + 1, int((hi[1] - lo[1]) / RES) + 1
    Z = raster(T, lo[0], lo[1], nx, ny); M = np.isfinite(Z)
    gx, gy = np.meshgrid(lo[0] + (np.arange(nx) + 0.5) * RES, lo[1] + (np.arange(ny) + 0.5) * RES)
    from scipy.spatial import cKDTree
    dcam = cKDTree(cam).query(np.stack([gx.ravel(), gy.ravel()], 1))[0].reshape(ny, nx); near = dcam <= R_CAM
    Mn = M & near
    rz, NZ = plane_resid(np.where(M, Z, 0.0), M); v = np.abs(rz[Mn & np.isfinite(rz)]) * 100; ang = normal_change(NZ, Mn)
    res.update(road_area_m2=round(float(Mn.sum()) * RES * RES), cells=int(v.size))
    if v.size < 50:
        res.update(pass_=False, line="f road surface flatness FAIL (almost no road surface within 30 m of camera)"); return res
    res.update(bump_p50_cm=round(float(np.percentile(v, 50)), 2), bump_p95_cm=round(float(np.percentile(v, 95)), 2), bump_p99_cm=round(float(np.percentile(v, 99)), 2),
               bump_frac=round(float((v > BUMP_CM).mean()), 4), nrm_p95_deg=round(float(np.percentile(ang, 95)), 2) if ang.size else None,
               nrm_frac=round(float((ang > NRM_DEG).mean()), 4) if ang.size else None,
               tri_jump_deg_p95=None if (len(T) > 60000 or not tri_jumps) else normal_jumps(T))
    if ground is not None and len(ground):
        g = ground[(ground[:, 0] >= lo[0]) & (ground[:, 0] < lo[0] + nx * RES) & (ground[:, 1] >= lo[1]) & (ground[:, 1] < lo[1] + ny * RES)]
        ii = ((g[:, 0] - lo[0]) / RES).astype(int); jj = ((g[:, 1] - lo[1]) / RES).astype(int); lin = jj * nx + ii
        o = np.argsort(lin); lin, gz_ = lin[o], g[o, 2]; u, st, cnt = np.unique(lin, return_index=True, return_counts=True)
        med = np.array([np.median(gz_[s:s + c]) for s, c in zip(st, cnt)]); keep = cnt >= 3
        L = np.full(ny * nx, np.nan); L[u[keep]] = med[keep]; L = L.reshape(ny, nx); ML = np.isfinite(L) & Mn
        if ML.sum() > 50:
            rl, NL = plane_resid(np.where(ML, L, 0.0), ML); vl = np.abs(rl[ML & np.isfinite(rl)]) * 100; al = normal_change(NL, ML)
            res.update(lidar_cells=int(vl.size), lidar_bump_p95_cm=round(float(np.percentile(vl, 95)), 2), lidar_bump_frac=round(float((vl > BUMP_CM).mean()), 4),
                       lidar_nrm_p95_deg=round(float(np.percentile(al, 95)), 2) if al.size else None)
            # normal change where the LiDAR ground shows NO slope change (both cell pairs measured, LiDAR angle <= NRM_DEG): a real slope
            # break / crown / shoulder seen by the sensor may bend the road, anything else may not
            s_ = int(round(WIN / RES)); ex = tot = 0
            for sl_a, sl_b in (((slice(None), slice(None, -s_)), (slice(None), slice(s_, None))), ((slice(None, -s_), slice(None)), (slice(s_, None), slice(None)))):
                m2 = ML[sl_a] & ML[sl_b] & Mn[sl_a] & Mn[sl_b]
                db = np.degrees(np.arccos(np.clip(np.einsum("...k,...k->...", NZ[sl_a], NZ[sl_b]), -1, 1)))
                dl = np.degrees(np.arccos(np.clip(np.einsum("...k,...k->...", NL[sl_a], NL[sl_b]), -1, 1)))
                f_ = m2 & np.isfinite(db) & np.isfinite(dl) & (dl <= NRM_DEG); tot += int(f_.sum()); ex += int((f_ & (db > NRM_DEG)).sum())
            res.update(nrm_flat_pairs=tot, nrm_frac_flat=round(ex / tot, 4) if tot else None)
            d = (Z - L)[ML] * 100; res["road_minus_lidar_cm"] = dict(p50=round(float(np.median(d)), 1), p95_abs=round(float(np.percentile(np.abs(d), 95)), 1))
    ok = res["bump_frac"] <= TH_FRAC and (res.get("nrm_frac_flat") or 0) <= TH_FRAC
    res["pass_"] = bool(ok)
    res["line"] = (f"f road surface flatness {'PASS' if ok else 'FAIL'}: within {R_CAM:.0f} m of the camera, carriageway {res['road_area_m2']} m²; relative to a local plane over a {WIN:.0f} m window, area with residual > {BUMP_CM:.0f} cm "
                   f"{res['bump_frac'] * 100:.1f}% (<= {TH_FRAC * 100:.0f}%, p95 {res['bump_p95_cm']} cm); where LiDAR shows no slope change, over {WIN:.0f} m the fraction with normal change > {NRM_DEG:.0f}° "
                   f"{(res.get('nrm_frac_flat') or 0) * 100:.1f}% (<= {TH_FRAC * 100:.0f}%; overall p95 {res['nrm_p95_deg']}°)"
                   + (f"; LiDAR ground, same definition, p95 {res['lidar_bump_p95_cm']} cm" if "lidar_bump_p95_cm" in res else ""))
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", action="append", required=True); ap.add_argument("--out"); ap.add_argument("--adref")
    a = ap.parse_args(); out = {}
    for s in a.scene:
        tag, p = s.split("=", 1) if "=" in s else (os.path.basename(os.path.dirname(s)), s)
        r = check(a.key, json.load(open(p)), adref=a.adref); r["path"] = p; out[tag] = r
        print(a.key, tag, json.dumps({k: v for k, v in r.items() if k not in ("rule", "line")}), flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
