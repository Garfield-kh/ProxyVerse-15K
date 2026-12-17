

import argparse, json, os, sys, time, copy
import numpy as np, cv2
from scipy.ndimage import gaussian_filter, binary_fill_holes, label as cc_label
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Polygon, MultiPolygon, LineString, box as sbox
from shapely.ops import unary_union
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r45_common import *

SIG_S, SIG_D, SIG_ISO = 5.0, 0.5, 1.0
D_MAX, DS, DD = 60.0, 0.5, 0.25
PATH_BUF = 1.2
TILE = 4.0

def ncv(a, w, sig):
    num = gaussian_filter(a * w, sig, mode="constant"); den = gaussian_filter(w, sig, mode="constant")
    return num / np.maximum(den, 1e-6), den

def road_mask(b, ref):
    lo = b["lo"]; rv = b["road_v"].astype(np.float32); ov = b["oth_v"].astype(np.float32)
    tot = rv + ov; p = np.where(tot > 0, rv / np.maximum(tot, 1), 0).astype(np.float32); w = np.minimum(tot, 5).astype(np.float32) / 5
    nx, ny = p.shape

    dd = np.arange(-D_MAX, D_MAX + 1e-6, DD); P = ref["xy"][:, None, :] + dd[None, :, None] * ref["nrm"][:, None, :]
    mi = ((P[..., 0] - lo[0]) / CELL).astype(np.float32); mj = ((P[..., 1] - lo[1]) / CELL).astype(np.float32)
    samp = lambda a: cv2.remap(a, mj, mi, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    psd, wsd = ncv(samp(p), samp(w), (SIG_S / DS, SIG_D / DD))
    road_sd = np.where(wsd > 0.03, psd, 0).astype(np.float32)

    gi, gj = np.mgrid[0:nx, 0:ny]; X = lo[0] + (gi + 0.5) * CELL; Y = lo[1] + (gj + 0.5) * CELL
    tree = cKDTree(ref["xy"]); dist, ii = tree.query(np.c_[X.ravel(), Y.ravel()], distance_upper_bound=D_MAX)
    inside = np.isfinite(dist); ii2 = np.where(inside, ii, 0)
    dvec = np.c_[X.ravel(), Y.ravel()] - ref["xy"][ii2]; dl = (dvec * ref["nrm"][ii2]).sum(1)
    di = ((dl + D_MAX) / DD).astype(np.float32); si = ii2.astype(np.float32)
    pw = cv2.remap(road_sd, di.reshape(nx, ny), si.reshape(nx, ny), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    piso, wiso = ncv(p, w, SIG_ISO / CELL); piso = np.where(wiso > 0.03, piso, 0)
    prob = np.where(inside.reshape(nx, ny), pw, piso)
    M = prob > 0.5

    ego = b["ego"][:, :2]; pb = LineString(ego).buffer(PATH_BUF, cap_style="flat")
    lab, n = cc_label(M)
    if n:
        pij = ((ego - lo) / CELL).astype(int); pij = pij[(pij[:, 0] >= 0) & (pij[:, 0] < nx) & (pij[:, 1] >= 0) & (pij[:, 1] < ny)]
        near = set(np.unique(lab[pij[:, 0], pij[:, 1]]).tolist()) - {0}

        pm = np.zeros((nx, ny), np.uint8); cv2.polylines(pm, [pij[:, ::-1].astype(np.int32)], False, 1, thickness=int(6 / CELL) + 1)
        near |= set(np.unique(lab[pm > 0]).tolist()) - {0}
        area = np.bincount(lab.ravel(), minlength=n + 1) * CELL * CELL
        corr = inside.reshape(nx, ny)
        big = set(np.where(area >= 300)[0].tolist()) - {0}
        bigc = {c for c in big if corr[lab == c].mean() > 0.5}
        keep = np.isin(lab, list(near | bigc))
    else:
        keep = M

    filled = binary_fill_holes(keep); holes = filled & ~keep; hl, hn = cc_label(holes)
    if hn:
        ha = np.bincount(hl.ravel(), minlength=hn + 1) * CELL * CELL; small = np.where(ha < 50)[0]; small = small[small > 0]
        keep = keep | np.isin(hl, small)

    cs, hier = cv2.findContours(keep.T.astype(np.uint8)[:, :], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys = []
    if hier is not None:
        hier = hier[0]
        toW = lambda c: lo + (c[:, 0, :].astype(float) + 0.5) * CELL
        for k, c in enumerate(cs):
            if hier[k][3] != -1 or len(c) < 3: continue
            holes_ = [toW(cs[h]) for h in range(len(cs)) if hier[h][3] == k and len(cs[h]) >= 3]
            pg = Polygon(toW(c), [h for h in holes_]).buffer(0)
            if pg.area > 2: polys.append(pg)
    gs, ginfo = grow_strip(b, ref)

    seedpg = gs if gs is not None else pb
    gi_, gj_ = np.mgrid[0:nx, 0:ny]; Xc = lo[0] + (gi_ + 0.5) * CELL; Yc = lo[1] + (gj_ + 0.5) * CELL
    inS = shapely.contains_xy(seedpg, Xc.ravel(), Yc.ravel()).reshape(nx, ny) & np.isfinite(b["zg"])
    Zr, den = ncv(np.where(inS, b["zg"], 0).astype(np.float32), inS.astype(np.float32), 4.0 / CELL)
    Zr2, den2 = ncv(np.where(inS, b["zg"], 0).astype(np.float32), inS.astype(np.float32), 12.0 / CELL)
    Zr = np.where(den > 0.05, Zr, np.where(den2 > 1e-4, Zr2, np.nan))
    raised = np.isfinite(b["zg"]) & np.isfinite(Zr) & (b["zg"] - Zr > 0.12) & ~inS
    rl, rn = cc_label(raised)
    polys2 = []
    if rn:
        rr = cv2.dilate(raised.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        cs2, hier2 = cv2.findContours(rr.T.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier2 is not None:
            hier2 = hier2[0]; toW = lambda c: lo + (c[:, 0, :].astype(float) + 0.5) * CELL
            for k2, c2 in enumerate(cs2):
                if hier2[k2][3] != -1 or len(c2) < 3: continue
                pg2 = Polygon(toW(c2)).buffer(0)
                if pg2.area > 0.5: polys2.append(pg2)
    RAISED = unary_union(polys2) if polys2 else None
    base = unary_union(polys)
    if RAISED is not None: base = base.difference(RAISED)
    R = unary_union([base, pb] + ([gs] if gs is not None else []))
    R = R.buffer(0.5, join_style="round").buffer(-0.5, join_style="round").simplify(0.2).buffer(0)
    return R, prob, dict(mask_m2=float(keep.sum() * CELL * CELL), n_comp=int(n), road_m2=float(R.area), path_buf_m2=float(pb.area), raised_m2=float(RAISED.area) if RAISED is not None else 0.0, grow=ginfo, grow_m2=float(gs.area) if gs is not None else 0.0)

def grow_strip(b, ref):

    from scipy.ndimage import median_filter, gaussian_filter1d
    lo = b["lo"]; dd = np.arange(-D_MAX, D_MAX + 1e-6, DD); P = ref["xy"][:, None, :] + dd[None, :, None] * ref["nrm"][:, None, :]
    ii = np.clip(((P[..., 0] - lo[0]) / CELL).astype(int), 0, b["zg"].shape[0] - 1); jj = np.clip(((P[..., 1] - lo[1]) / CELL).astype(int), 0, b["zg"].shape[1] - 1)
    zg = b["zg"][ii, jj]; zs = b["zsp"][ii, jj]; it = b["it_med"][ii, jj]; obs = np.isfinite(zg) & (b["ngnd"][ii, jj] >= 2)
    ego = b["ego"][:, :2]; tree = cKDTree(ref["xy"]); _, ei = tree.query(ego)
    de = ((ego - ref["xy"][ei]) * ref["nrm"][ei]).sum(1)
    ns = len(ref["s"]); dego = np.full(ns, np.nan); o = np.argsort(ei); dego_i = np.interp(np.arange(ns), ei[o], de[o])
    span = (np.arange(ns) >= ei.min()) & (np.arange(ns) <= ei.max() + int(40 / DS))
    c0 = np.clip(((dego_i + D_MAX) / DD).round().astype(int), 0, len(dd) - 1)
    seed = np.zeros_like(obs);
    for r in np.where(span)[0]:
        seed[r, max(0, c0[r] - 3):c0[r] + 4] = True
    sm = seed & obs
    if sm.sum() < 50: return None, dict(reason="too few seed cells")
    itv = it[sm]; it0 = np.median(itv); mad = 1.4826 * np.median(np.abs(itv - it0)) + 1.0
    zs95 = max(np.percentile(zs[sm], 95) * 1.5, 0.05)
    L = np.full(ns, np.nan); Rr = np.full(ns, np.nan)
    for r in np.where(span)[0]:
        c = c0[r]
        for sgn in (1, -1):
            k = c; zc = zg[r, c] if obs[r, c] else np.nan; gap = 0; bright = 0; last = c
            while 0 <= k + sgn < len(dd):
                k += sgn
                if not obs[r, k]:
                    gap += 1
                    if gap > 6: break
                    continue
                if np.isfinite(zc) and abs(zg[r, k] - zc) > 0.06 + 0.02 * gap: break
                if zs[r, k] > zs95: break
                if abs(it[r, k] - it0) > 3 * mad:
                    if it[r, k] > it0 and bright < 3: bright += 1
                    else: break
                else: bright = 0
                gap = 0; zc = zg[r, k]; last = k
            if sgn > 0: L[r] = dd[last] + DD / 2
            else: Rr[r] = dd[last] - DD / 2
    ok = np.isfinite(L) & np.isfinite(Rr)
    if ok.sum() < 20: return None, dict(reason="growth failed")
    idx = np.where(ok)[0]
    def sm1(e):
        v = median_filter(e[idx], size=int(15 / DS), mode="nearest"); return gaussian_filter1d(v, 4 / DS, mode="nearest")
    Ls, Rs = sm1(L), sm1(Rr)
    left = ref["xy"][idx] + Ls[:, None] * ref["nrm"][idx]; right = ref["xy"][idx] + Rs[:, None] * ref["nrm"][idx]
    pg = Polygon(np.r_[left, right[::-1]]).buffer(0)
    return pg, dict(it_road=float(it0), it_mad=float(mad), zs95=float(zs95), width_med=float(np.median(Ls - Rs)), rows=int(ok.sum()))

def grow_strip2(b, ref, veh, nr):

    from scipy.ndimage import median_filter, gaussian_filter1d
    lo = b["lo"]; dd = np.arange(-D_MAX, D_MAX + 1e-6, DD); P = ref["xy"][:, None, :] + dd[None, :, None] * ref["nrm"][:, None, :]
    ii = np.clip(((P[..., 0] - lo[0]) / CELL).astype(int), 0, b["zg"].shape[0] - 1); jj = np.clip(((P[..., 1] - lo[1]) / CELL).astype(int), 0, b["zg"].shape[1] - 1)
    zg = b["zg"][ii, jj]; zs = b["zsp"][ii, jj]; it = b["it_med"][ii, jj]; obs = np.isfinite(zg) & (b["ngnd"][ii, jj] >= 2); vh = veh[ii, jj]; nrr = nr[ii, jj]
    ego = b["ego"][:, :2]; tree = cKDTree(ref["xy"]); _, ei = tree.query(ego)
    de = ((ego - ref["xy"][ei]) * ref["nrm"][ei]).sum(1)
    ns = len(ref["s"]); dego = np.full(ns, np.nan); o = np.argsort(ei); dego_i = np.interp(np.arange(ns), ei[o], de[o])
    span = (np.arange(ns) >= ei.min()) & (np.arange(ns) <= ei.max() + int(40 / DS))
    c0 = np.clip(((dego_i + D_MAX) / DD).round().astype(int), 0, len(dd) - 1)
    seed = np.zeros_like(obs);
    for r in np.where(span)[0]:
        seed[r, max(0, c0[r] - 3):c0[r] + 4] = True
    sm = seed & obs
    if sm.sum() < 50: return None, dict(reason="too few seed cells")
    itv = it[sm]; it0 = np.median(itv); mad = 1.4826 * np.median(np.abs(itv - it0)) + 1.0
    zs95 = max(np.percentile(zs[sm], 95) * 1.5, 0.05)
    L = np.full(ns, np.nan); Rr = np.full(ns, np.nan)
    for r in np.where(span)[0]:
        c = c0[r]
        for sgn in (1, -1):
            k = c; zc = zg[r, c] if obs[r, c] else np.nan; gap = 0; bright = 0; last = c
            while 0 <= k + sgn < len(dd):
                k += sgn
                if vh[r, k]:
                    last = k; continue
                if nrr[r, k]: break
                if not obs[r, k]:
                    gap += 1
                    if gap > 6: break
                    continue
                if np.isfinite(zc) and abs(zg[r, k] - zc) > 0.06 + 0.02 * gap: break
                if zs[r, k] > zs95: break
                if abs(it[r, k] - it0) > 3 * mad:
                    if it[r, k] > it0 and bright < 3: bright += 1
                    else: break
                else: bright = 0
                gap = 0; zc = zg[r, k]; last = k
            if sgn > 0: L[r] = dd[last] + DD / 2
            else: Rr[r] = dd[last] - DD / 2
    ok = np.isfinite(L) & np.isfinite(Rr)
    if ok.sum() < 20: return None, dict(reason="growth failed")
    idx = np.where(ok)[0]
    def sm1(e):
        v = median_filter(e[idx], size=int(15 / DS), mode="nearest"); return gaussian_filter1d(v, 4 / DS, mode="nearest")
    Ls, Rs = sm1(L), sm1(Rr)
    left = ref["xy"][idx] + Ls[:, None] * ref["nrm"][idx]; right = ref["xy"][idx] + Rs[:, None] * ref["nrm"][idx]
    pg = Polygon(np.r_[left, right[::-1]]).buffer(0)
    return pg, dict(it_road=float(it0), it_mad=float(mad), zs95=float(zs95), width_med=float(np.median(Ls - Rs)), rows=int(ok.sum()))

def zfield(b, R):
    lo = b["lo"]; zg = b[os.environ.get("R45_ZSRC", "zg")]; rv = b["road_v"]; ok = np.isfinite(zg) & (rv > 0)
    z0 = np.where(ok, zg, 0).astype(np.float32); w = ok.astype(np.float32)
    zs, den = ncv(z0, w, 2.0 / CELL)

    zs2, den2 = ncv(z0, w, 8.0 / CELL)
    Z = np.where(den > 0.02, zs, np.where(den2 > 1e-4, zs2, np.nan))

    return Z

def zat(Z, lo, xy, fallback_tree=None, fallback_z=None):
    i = np.clip(((xy[:, 0] - lo[0]) / CELL - 0.5), 0, Z.shape[0] - 1.001); j = np.clip(((xy[:, 1] - lo[1]) / CELL - 0.5), 0, Z.shape[1] - 1.001)
    i0, j0 = i.astype(int), j.astype(int); fi, fj = i - i0, j - j0
    v = (Z[i0, j0] * (1 - fi) * (1 - fj) + Z[i0 + 1, j0] * fi * (1 - fj) + Z[i0, j0 + 1] * (1 - fi) * fj + Z[i0 + 1, j0 + 1] * fi * fj)
    bad = ~np.isfinite(v)
    if bad.any():
        v2 = Z[np.clip(np.rint(i).astype(int), 0, Z.shape[0] - 1), np.clip(np.rint(j).astype(int), 0, Z.shape[1] - 1)]
        v = np.where(bad, v2, v); bad = ~np.isfinite(v)
        if bad.any() and fallback_tree is not None:
            _, k = fallback_tree.query(xy[bad]); v[bad] = fallback_z[k]
    return v

def tiles(R, prefix, cat, thick, zfun):
    out = []; minx, miny, maxx, maxy = R.bounds
    x0 = np.floor(minx / TILE) * TILE; y0 = np.floor(miny / TILE) * TILE; n = 0
    from shapely import STRtree
    for gx in np.arange(x0, maxx, TILE):
        col = R.intersection(sbox(gx, miny - 1, gx + TILE, maxy + 1))
        if col.is_empty: continue
        for gy in np.arange(y0, maxy, TILE):
            t = col.intersection(sbox(gx, gy, gx + TILE, gy + TILE))
            if t.is_empty: continue
            for g in getattr(t, "geoms", [t]):
                if g.geom_type != "Polygon" or g.area < 0.005 or not g.is_valid or g.area / max(g.length, 1e-6) < 0.01: continue
                g = g.simplify(0.01)
                xy = np.round(np.array(g.exterior.coords)[:-1], 3)
                xy = xy[np.r_[True, np.any(np.diff(xy, axis=0) != 0, axis=1)]]
                if len(xy) > 1 and np.all(xy[0] == xy[-1]): xy = xy[:-1]
                if len(xy) < 3 or not Polygon(xy).is_valid or Polygon(xy).area < 0.005: continue
                z = zfun(xy)
                z = np.asarray(z, float)
                if not np.isfinite(z).all():
                    if not np.isfinite(z).any(): continue
                    z = np.where(np.isfinite(z), z, np.nanmedian(z))
                out.append(dict(id=f"{prefix}_{n:05d}", category=cat, kind="stuff", poly=[[round(float(a), 3), round(float(c), 3), round(float(e), 4)] for (a, c), e in zip(xy, z)],
                                thickness=thick, provenance=dict(module="m_road45_v3", note="no-map drivable: LiDAR-ground road votes, along-road smoothed edges; z = LiDAR road field")))
                n += 1
    return out

def paint(b, R, ref, Z):

    lo = b["lo"]; P = b["road_pts"]
    if len(P) < 1000: return [], dict(reason="too few road LiDAR points")
    Ri = R.buffer(-0.3)
    if Ri.is_empty: return [], dict(reason="road too small")
    tree = cKDTree(ref["xy"]); dist, ii = tree.query(P[:, :2], distance_upper_bound=D_MAX)
    m = np.isfinite(dist); P, ii = P[m], ii[m]
    m = shapely.contains_xy(Ri, P[:, 0], P[:, 1]); P, ii = P[m], ii[m]
    if len(P) < 1000: return [], dict(reason="too few road points inside the road")
    d = ((P[:, :2] - ref["xy"][ii]) * ref["nrm"][ii]).sum(1); s = ref["s"][ii]

    it = P[:, 3]
    sb = np.floor(s / 5.0).astype(int); o = np.argsort(sb); sbs = sb[o]; u, st, cnt = np.unique(sbs, return_index=True, return_counts=True)
    med = np.zeros(len(P)); mad = np.zeros(len(P))
    for a, c in zip(st, cnt):
        idx = o[a:a + c]; v = it[idx]; mm = np.median(v); md = np.median(np.abs(v - mm)) + 1.0
        med[idx] = mm; mad[idx] = md
    zsc = (it - med) / (1.4826 * mad)
    hi = zsc > 4.0

    s0 = s.min(); nsb = int((s.max() - s0) / 0.5) + 2; ndb = int(2 * D_MAX / 0.1) + 1
    si = ((s - s0) / 0.5).astype(int); di = ((d + D_MAX) / 0.1).astype(int)
    A = np.zeros((nsb, ndb), np.float32); Hh = np.zeros((nsb, ndb), np.float32)
    np.add.at(A, (si, di), 1); np.add.at(Hh, (si[hi], di[hi]), 1)
    lines = []; WIN = 60
    prof_all = []
    for w0 in range(0, nsb, WIN // 2):
        a = A[w0:w0 + WIN].sum(0); h = Hh[w0:w0 + WIN].sum(0)
        fr = np.where(a > 20, h / np.maximum(a, 1), 0); frs = np.convolve(fr, np.ones(3) / 3, "same")
        bg = np.median(frs[a > 20]) if (a > 20).sum() > 10 else 0
        pk = [k for k in range(2, ndb - 2) if frs[k] > max(0.08, 4 * bg) and frs[k] == frs[k - 2:k + 3].max() and a[k] > 40]
        prof_all.append((w0, pk))

    chains = []
    for w0, pk in prof_all:
        for k in pk:
            dk = -D_MAX + k * 0.1; best = None
            for c in chains:
                if c["w"][-1] in (w0 - WIN // 2,) and abs(c["d"][-1] - dk) <= 0.4 and (best is None or abs(c["d"][-1] - dk) < abs(best["d"][-1] - dk)): best = c
            if best is not None and best["w"][-1] != w0: best["w"].append(w0); best["d"].append(dk)
            else: chains.append(dict(w=[w0], d=[dk]))
    objs = []; n = 0; info = []
    for c in chains:
        if len(c["w"]) < 2: continue
        ws = np.array(c["w"]) + WIN // 2; dk = np.array(c["d"])
        sidx = np.arange(max(0, ws.min() - WIN // 2), min(nsb, ws.max() + WIN // 2))
        dline = np.interp(sidx, ws, dk)
        occ = np.zeros(len(sidx), bool); wid = []
        for q, (sj, dj) in enumerate(zip(sidx, dline)):
            k0 = int((dj + D_MAX) / 0.1); sl = slice(max(0, k0 - 2), k0 + 3)
            if A[sj, sl].sum() >= 3: occ[q] = Hh[sj, sl].sum() / max(A[sj, sl].sum(), 1) > 0.25

        runs = []; q = 0
        while q < len(occ):
            if occ[q]:
                r0 = q
                while q < len(occ) and occ[q]: q += 1
                runs.append([r0, q])
            else: q += 1
        mr = []
        for r in runs:
            if mr and (r[0] - mr[-1][1]) * 0.5 < 1.0: mr[-1][1] = r[1]
            else: mr.append(r)
        mr = [r for r in mr if (r[1] - r[0]) * 0.5 >= 1.0]
        cover = sum(r[1] - r[0] for r in mr) / max(len(occ), 1)
        if cover < 0.05: continue

        ssel = np.isin(si, sidx[occ]) & hi
        if ssel.sum() > 20:
            dl = np.interp(si[ssel], sidx, dline); res = d[ssel] - dl; res = res[np.abs(res) < 0.4]
            width = float(np.clip(2.355 * np.std(res), 0.10, 0.30)) if len(res) > 20 else 0.15
        else:
            width = 0.15
        info.append(dict(d_med=float(np.median(dk)), n_runs=len(mr), cover=round(cover, 3), width=round(width, 3)))
        for r in mr:
            sv = s0 + (sidx[r[0]:r[1]] + 0.5) * 0.5; dv = dline[r[0]:r[1]]
            if len(sv) < 2: continue
            ri = np.clip(np.searchsorted(ref["s"], sv), 0, len(ref["s"]) - 1)
            cxy = ref["xy"][ri] + dv[:, None] * ref["nrm"][ri]
            ln = LineString(cxy).simplify(0.05)
            if ln.length < 0.8: continue
            pg = ln.buffer(width / 2, cap_style="flat").intersection(R)
            for g in getattr(pg, "geoms", [pg]):
                if g.geom_type != "Polygon" or g.area < 0.05: continue
                xy = np.array(g.exterior.coords)[:-1]; z = zat(Z, lo, xy) + 0.02
                if not np.isfinite(z).all(): continue
                objs.append(dict(id=f"r45_paint_{n:04d}", category="marking", kind="stuff",
                                 poly=[[round(float(a), 3), round(float(b_), 3), round(float(e), 4)] for (a, b_), e in zip(xy, z)], thickness=0.01,
                                 provenance=dict(module="m_road45_v3", note="LiDAR intensity paint: robust z-score>4 road points, lateral peak line, along-track runs; width measured")))
                n += 1
    return objs, dict(n_lines=len(info), lines=info, n_paint=len(objs))

def old_ground_z(scene):
    V = []
    for o in scene["objects"]:
        if o.get("kind") == "stuff" and o.get("category") in ("road", "terrain", "curb", "sidewalk") and o.get("poly"):
            V.extend(o["poly"])
    V = np.array(V, float)
    return cKDTree(V[:, :2]), V[:, 2]

def terrain_lift_fn(b):

    from scipy.ndimage import grey_opening, median_filter
    from scipy.spatial import Delaunay
    z = b["zlow2"].astype(float); n = b["n2"]; lo2 = b["lo2"]
    ok = np.isfinite(z) & (n >= 3)
    zz = np.where(ok, z, 1e4); op = grey_opening(zz, size=(15, 15))
    g = ok & (z - op < 1.0)
    zm = median_filter(np.where(g, z, np.nan), size=3, mode="nearest")
    zm = np.where(np.isfinite(zm), zm, z)
    gi, gj = np.where(g); xy = np.c_[lo2[0] + (gi + 0.5) * 2.0, lo2[1] + (gj + 0.5) * 2.0]; zv = zm[gi, gj]
    key = np.floor(xy / 4.0).astype(int); _, first = np.unique(key[:, 0] * 100000 + key[:, 1], return_index=True)
    xy, zv = xy[first], zv[first]
    if len(xy) < 10: return None, dict(reason="no lidar ground")
    tri = Delaunay(xy); E = xy[tri.simplices]; emax = np.max(np.linalg.norm(E - E[:, [1, 2, 0]], axis=2), axis=1)
    from scipy.spatial import ConvexHull
    hull = Polygon(xy[ConvexHull(xy).vertices]); ring = hull.exterior; cen = np.array(hull.centroid.coords[0])
    def lin(q):
        s = tri.find_simplex(q); out = np.full(len(q), np.nan); good = s >= 0
        if good.any():
            T = tri.transform[s[good]]; bc = np.einsum("nij,nj->ni", T[:, :2], q[good] - T[:, 2]); bc = np.c_[bc, 1 - bc.sum(1)]
            out[good] = (bc * zv[tri.simplices[s[good]]]).sum(1)
        return out
    def f(q):
        q = np.asarray(q, float); out = lin(q); bad = ~np.isfinite(out)
        if bad.any():
            pts = shapely.points(q[bad]); t = shapely.line_locate_point(ring, pts); pp = shapely.get_coordinates(shapely.line_interpolate_point(ring, t))
            pp = pp + (cen - pp) * 1e-3 / (np.linalg.norm(cen - pp, axis=1, keepdims=True) + 1e-9) * 1.0
            v = lin(pp); v[~np.isfinite(v)] = zv[cKDTree(xy).query(pp[~np.isfinite(v)])[1]] if (~np.isfinite(v)).any() else v[~np.isfinite(v)]
            out[bad] = v
        return out
    return f, dict(n_samples=int(len(xy)), n_tri=int(len(tri.simplices)), n_tri_ok=int((emax <= 12).sum()))

def carry(o, f_old, f_new, tol=0.5):

    moved = 0
    for bx in o.get("boxes", []):
        c = np.array(bx["center"], float); sz = np.array(bx["size"], float); bot = c[2] - sz[2] / 2
        zo = f_old(c[None, :2])[0]; zn = f_new(c[None, :2])[0]
        if not (np.isfinite(zo) and np.isfinite(zn)): continue
        dz = zn - zo
        if abs(bot - zo) < tol and abs(dz) > 0.02:
            bx["center"][2] = float(c[2] + dz); moved += 1
            if bx.get("frame", -1) == -1:
                for p in o.get("parts", []): p["center"][2] = float(p["center"][2] + dz)
    return moved

def grow2d(b, R, S, ego_xy):
    from collections import deque
    lo = b["lo"]; zg = b["zg"]; nx, ny = zg.shape
    obs = np.isfinite(zg) & (b["ngnd"] >= 2); zsp = b["zsp"]
    rv, sv, ov = b["road_v"], b["side_v"], b["oth_v"]
    notroad = ((sv >= 3) & (sv > rv)) | ((ov >= 3) & (ov > rv))
    gi_, gj_ = np.mgrid[0:nx, 0:ny]; Xc = lo[0] + (gi_ + 0.5) * CELL; Yc = lo[1] + (gj_ + 0.5) * CELL
    seed = shapely.contains_xy(R, Xc.ravel(), Yc.ravel()).reshape(nx, ny)
    vp = []
    for o in S["objects"]:
        if not re_veh(str(o.get("category", ""))): continue
        for bx in o.get("boxes") or []:
            if "center" in bx and "size" in bx:
                c = np.array(bx["center"], float); sz = np.array(bx["size"], float); Rm = np.array(bx.get("R", np.eye(3)), float)
                pts = [c + Rm @ (sz * np.array([u, v, 0.0])) for u, v in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]
                vp.append(Polygon(np.array(pts)[:, :2]).buffer(0))
    veh = shapely.contains_xy(unary_union(vp), Xc.ravel(), Yc.ravel()).reshape(nx, ny) if vp else np.zeros((nx, ny), bool)
    near = np.zeros((nx, ny), np.uint8); pij = ((ego_xy - lo) / CELL).astype(int)
    cv2.polylines(near, [pij[:, ::-1].astype(np.int32)], False, 1, thickness=int(60 / CELL) + 1); near = near > 0
    sm = seed & obs
    if sm.sum() < 50: return R, dict(reason="too few seed cells")
    zs95 = max(float(np.percentile(zsp[sm], 95)) * 1.5, 0.05)
    Zc = np.where(sm, zg, np.nan).astype(np.float64); vis = seed & (obs | veh); q = deque(zip(*np.where(sm)))
    while q:
        i, j = q.popleft(); zc = Zc[i, j]
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a_, b_ = i + di, j + dj
            if a_ < 0 or b_ < 0 or a_ >= nx or b_ >= ny or vis[a_, b_] or not near[a_, b_]: continue
            if obs[a_, b_]:
                if notroad[a_, b_] and not veh[a_, b_]: continue
                if abs(zg[a_, b_] - zc) > 0.06 or zsp[a_, b_] > zs95: continue
                Zc[a_, b_] = zg[a_, b_]
            elif veh[a_, b_]:
                Zc[a_, b_] = zc
            else:
                continue
            vis[a_, b_] = True; q.append((a_, b_))
    keep = vis
    filled = binary_fill_holes(keep); holes = filled & ~keep; hl, hn = cc_label(holes)
    if hn:
        ha = np.bincount(hl.ravel(), minlength=hn + 1) * CELL * CELL; small = np.where(ha < 50)[0]; small = small[small > 0]
        keep = keep | np.isin(hl, small)
    cs, hier = cv2.findContours(keep.T.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); polys = []
    if hier is not None:
        hier = hier[0]; toW = lambda c: lo + (c[:, 0, :].astype(float) + 0.5) * CELL
        for k, c in enumerate(cs):
            if hier[k][3] != -1 or len(c) < 3: continue
            hs = [toW(cs[h]) for h in range(len(cs)) if hier[h][3] == k and len(cs[h]) >= 3]
            pg = Polygon(toW(c), hs).buffer(0)
            if pg.area > 2: polys.append(pg)
    R2 = unary_union([R] + polys).buffer(0.5, join_style="round").buffer(-0.5, join_style="round").simplify(0.2).buffer(0)
    return R2, dict(seed_m2=float(sm.sum() * CELL * CELL), grown_m2=float(keep.sum() * CELL * CELL), road_m2_v3=float(R.area), road_m2=float(R2.area), zs95=zs95)

import re as _re
_VEH = _re.compile(r"^(car|truck|bus|van|vehicle|trailer|construction vehicle|other vehicle|pickup|suv|emergency vehicle|motorcycle|bicycle)", _re.I)
def re_veh(c): return bool(_VEH.match(c.strip()))

def veh_grid(b, S):

    lo = b["lo"]; zg = b["zg"]; nx, ny = zg.shape
    gi_, gj_ = np.mgrid[0:nx, 0:ny]; Xc = lo[0] + (gi_ + 0.5) * CELL; Yc = lo[1] + (gj_ + 0.5) * CELL
    vp = []
    for o in S["objects"]:
        if not re_veh(str(o.get("category", ""))): continue
        for bx in o.get("boxes") or []:
            if "center" in bx and "size" in bx:
                c = np.array(bx["center"], float); sz = np.array(bx["size"], float); Rm = np.array(bx.get("R", np.eye(3)), float)
                pts = [c + Rm @ (sz * np.array([u, v, 0.0])) for u, v in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]
                vp.append(Polygon(np.array(pts)[:, :2]).buffer(0))
    veh = shapely.contains_xy(unary_union(vp), Xc.ravel(), Yc.ravel()).reshape(nx, ny) if vp else np.zeros((nx, ny), bool)
    rv, sv, ov = b["road_v"], b["side_v"], b["oth_v"]
    nr = ((sv >= 3) & (sv > rv)) | ((ov >= 3) & (ov > rv))
    return veh, nr

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--key", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--terrain", type=int, default=0); a = ap.parse_args()
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    K = a.key; b = dict(np.load(f"{R45}/bev/{K}.npz")); lo = b["lo"]
    S = json.load(open(a.inp)); ref = smooth_ref(b["ego"][:, :2], step=DS, sigma_m=15.0, extend_m=80.0)
    R, prob, mi = road_mask(b, ref)
    _veh, _nr = veh_grid(b, S)
    gs2, gi2 = grow_strip2(b, ref, _veh, _nr); mi["strip2"] = dict(gi2, m2=float(gs2.area) if gs2 is not None else 0.0, road_m2_v3=float(R.area))
    if gs2 is not None:
        R = unary_union([R, gs2]).buffer(0.5, join_style="round").buffer(-0.5, join_style="round").simplify(0.2).buffer(0)
    mi["strip2"]["road_m2"] = float(R.area)

    sw = []
    for o in S["objects"]:
        if not re_veh(str(o.get("category", ""))): continue
        bs = [bx for bx in o.get("boxes") or [] if "center" in bx and "size" in bx]
        if len(bs) <= 3: continue
        cs = np.array([bx["center"][:2] for bx in bs])
        if np.linalg.norm(cs.max(0) - cs.min(0)) <= 3: continue
        for bx in bs:
            c = np.array(bx["center"], float); sz = np.array(bx["size"], float); Rm = np.array(bx.get("R", np.eye(3)), float)
            pts = [c + Rm @ (sz * np.array([u, v, 0.0])) for u, v in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]
            sw.append(Polygon(np.array(pts)[:, :2]).buffer(0))
    if sw:
        SW = unary_union(sw).buffer(0.5, join_style="round").buffer(-0.5, join_style="round")
        R = unary_union([R, SW]).buffer(0.5, join_style="round").buffer(-0.5, join_style="round").simplify(0.2).buffer(0)
    mi["sweep"] = dict(n_boxes=len(sw), m2=float(unary_union(sw).area) if sw else 0.0, road_m2=float(R.area))
    Z = zfield(b, R)
    ego = b["ego"]; et = cKDTree(ego[:, :2])
    zfun = lambda xy: zat(Z, lo, xy, et, ego[:, 2])
    told, zold = old_ground_z(S)
    f_old = lambda xy: zold[told.query(xy)[1]]
    new = []; drop = {"road": 0, "curb": 0}; clipped = 0; conv = 0
    oldroad = []
    STREET = unary_union([Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in S["objects"] if o.get("kind") == "stuff" and o.get("category") in ("sidewalk", "curb") and len(o.get("poly") or []) >= 3])
    Rin = R
    RS = unary_union([Rin, STREET]) if not STREET.is_empty else Rin
    for o in S["objects"]:
        c = o.get("category")
        if o.get("kind") == "stuff" and c in ("road",) and o.get("poly"):
            drop["road"] += 1
            pg = Polygon(np.array(o["poly"])[:, :2]).buffer(0); rest = pg.difference(R)
            if not rest.is_empty and rest.area > 0.2: oldroad.append((o, rest))
            continue
        if o.get("kind") == "stuff" and c in ("terrain", "sidewalk", "curb") and o.get("poly"):
            pg = Polygon(np.array(o["poly"])[:, :2]).buffer(0)
            CUT = RS if c == "terrain" else Rin
            if not pg.intersects(CUT): new.append(o); continue
            rest = pg.difference(CUT); clipped += 1
            if rest.is_empty or rest.area < 0.01: continue
            P3 = np.array(o["poly"], float); tz = cKDTree(P3[:, :2])

            for k, g in enumerate(getattr(rest, "geoms", [rest])):
                if g.geom_type != "Polygon" or g.area < 0.01: continue
                if True:
                    for t_ in tiles(g, f"{o['id']}_r45c{k}", c, o.get("thickness", 0.3), lambda xy: P3[tz.query(xy)[1], 2]):
                        new.append(dict(o, id=t_["id"], poly=t_["poly"]))
                    continue
                xy = np.array(g.exterior.coords)[:-1]; z = P3[tz.query(xy)[1], 2]
                o2 = dict(o, id=f"{o['id']}_r45c{k}", poly=[[round(float(x), 3), round(float(y), 3), round(float(e), 4)] for (x, y), e in zip(xy, z)]); new.append(o2)
            continue
        new.append(o)

    for o, rest in oldroad:
        P3 = np.array(o["poly"], float); tz = cKDTree(P3[:, :2])
        for k, g in enumerate(getattr(rest, "geoms", [rest])):
            if g.geom_type != "Polygon" or g.area < 0.2: continue
            xy = np.array(g.exterior.coords)[:-1]; z = P3[tz.query(xy)[1], 2]
            new.append(dict(id=f"{o['id']}_r45t{k}", category="terrain", kind="stuff", poly=[[round(float(x), 3), round(float(y), 3), round(float(e), 4)] for (x, y), e in zip(xy, z)],
                            thickness=0.3, provenance=dict(module="m_road45_v3", note="old road area outside the rebuilt drivable -> terrain, z kept"))); conv += 1
    rt = tiles(R, "r45_road", "road", 0.15, zfun)
    pa, pinfo = paint(b, R, ref, Z)

    oldg = unary_union([Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in S["objects"] if o.get("kind") == "stuff" and o.get("category") in ("road", "terrain", "curb", "sidewalk") and o.get("poly") and len(o["poly"]) >= 3])
    cover = unary_union([R] + [Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in new if o.get("kind") == "stuff" and o.get("category") in ("terrain", "curb", "sidewalk") and o.get("poly") and len(o["poly"]) >= 3])
    gap = oldg.difference(cover)
    gp = [g.buffer(0.02, join_style="mitre").simplify(0.01) for g in getattr(gap, "geoms", [gap]) if g.geom_type == "Polygon" and g.area > 0.01]
    gap = unary_union([g for g in gp if g.is_valid and g.area > 0.02]).difference(Rin) if gp else shapely.Polygon()

    def _gz(xy):
        zo = np.asarray(f_old(xy), float); zr = np.asarray(zfun(xy), float); return np.where(np.abs(zo - zr) > 0.5, zr, zo)
    gt = tiles(gap, "r45_gap", "terrain", 0.3, _gz) if not gap.is_empty else []
    new += gt
    tinfo = None
    if a.terrain:
        ft, tinfo = terrain_lift_fn(b)
        if ft is not None:
            nl = 0
            for o in new:
                if o.get("kind") == "stuff" and o.get("category") == "terrain" and o.get("poly"):
                    P3 = np.array(o["poly"], float); zt = ft(P3[:, :2])
                    o["poly"] = [[p[0], p[1], round(float(zz), 4)] for p, zz in zip(o["poly"], zt)]; nl += 1
            tinfo["lifted_tiles"] = nl
    out = dict(S); out["objects"] = new + rt + pa

    sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/final121_v2/modules"))
    try:
        import m_ground_z as GZ
        out, zlog = GZ.fix(out, dict(key=K))
    except Exception as ex:
        zlog = dict(error=repr(ex))

    gt_new = []
    for o in out["objects"]:
        if o.get("kind") == "stuff" and o.get("category") in ("road", "terrain", "curb", "sidewalk") and o.get("poly"): gt_new.extend(o["poly"])
    gt_new = np.array(gt_new, float); tn = cKDTree(gt_new[:, :2]); f_new = lambda xy: gt_new[tn.query(xy)[1], 2]
    nm = 0
    for o in out["objects"]:
        if o.get("kind") in ("static", "dynamic"): nm += carry(o, f_old, f_new)

    _Rb = R.boundary; ncurb = 0
    for o in out["objects"]:
        if o.get("category") == "curb" and o.get("poly") and len(o["poly"]) >= 3:
            try:
                if Polygon(np.array(o["poly"])[:, :2]).buffer(0).distance(_Rb) > 0.5: o["category"] = "terrain"; ncurb += 1
            except Exception: pass
    mi["curb_to_terrain"] = ncurb
    json.dump(out, open(f"{a.out}/scene.json", "w"))
    info = dict(key=K, module="m_road45_v3", ground_z_fix=zlog, mask=mi, gap_tiles=len(gt), gap_m2=float(gap.area) if not gap.is_empty else 0.0, road_m2_old=None, n_road_tiles=len(rt), dropped=drop, clipped_terrain=clipped, oldroad_to_terrain=conv,
                paint=pinfo, terrain=tinfo, carried_boxes=nm, secs=round(time.time() - t0, 1))
    json.dump(info, open(f"{a.out}/road45.json", "w"), indent=1)
    print(json.dumps(dict((k, v) for k, v in info.items() if k != "paint")), "paint", pinfo.get("n_lines"), pinfo.get("n_paint"))

if __name__ == "__main__":
    main()
