

import argparse, json, os, shutil, sys, time
import numpy as np
import cv2
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.segmentation import watershed
from skimage.feature import peak_local_max

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from waymo_lidar import decode

P = (__import__('os').environ['V2B_PROJ'])
FIT = "gt_lidar+gt_seg"
CURB, ROAD, MARK, OTHER, WALK, SIDE = 17, 18, 19, 20, 21, 22
GROUND = (CURB, ROAD, MARK, OTHER, WALK, SIDE)

BASE = (ROAD, WALK, SIDE)
BASE_CAT = {ROAD: "road", WALK: "terrain", SIDE: "sidewalk"}
ZOFF = {ROAD: 0.0, WALK: 0.02, SIDE: 0.02}
PAINT = {MARK: "marking", OTHER: "crosswalk"}
TREE_PRIOR = 7.0
BLD_PRIOR = 15.0
STATIC = (8, 9, 10, 14, 15, 16) + GROUND
NAMES = {8: "sign", 9: "traffic light", 10: "pole", 14: "building", 15: "vegetation", 16: "tree trunk",
         17: "curb", 18: "road", 19: "lane marker", 20: "other ground", 21: "walkable", 22: "sidewalk"}

def gquant(key, val, n, q=0.5):

    o = np.lexsort((val, key)); k = key[o]; v = val[o]
    u, st, cnt = np.unique(k, return_index=True, return_counts=True)
    out = np.full(n, np.nan, np.float32); out[u] = v[st + np.floor((cnt - 1) * q).astype(int)]
    c = np.zeros(n, np.int32); c[u] = cnt
    return out, c

def fill_nearest(a, valid, maxd=None):

    if not valid.any():
        return a, valid
    d, (iy, ix) = ndimage.distance_transform_edt(~valid, return_indices=True)
    out = a[iy, ix]
    m = np.ones_like(valid) if maxd is None else d <= maxd
    return np.where(m, out, a), m | valid

def smooth_masked(z, valid, sigma):
    zz = np.where(valid, z, 0).astype(np.float64)
    w = ndimage.gaussian_filter(valid.astype(np.float64), sigma)
    s = ndimage.gaussian_filter(zz, sigma)
    out = np.where(w > 1e-3, s / np.maximum(w, 1e-9), np.nan)
    return np.where(valid, out, np.nan).astype(np.float32)

class Grid:
    def __init__(self, lo, hi, cell):
        self.cell = cell; self.x0, self.y0 = lo
        self.nx = int(np.ceil((hi[0] - lo[0]) / cell)); self.ny = int(np.ceil((hi[1] - lo[1]) / cell))
        self.n = self.nx * self.ny

    def ij(self, xy):
        ix = np.floor((xy[:, 0] - self.x0) / self.cell).astype(np.int64)
        iy = np.floor((xy[:, 1] - self.y0) / self.cell).astype(np.int64)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return ix, iy, ok

    def key(self, xy):
        ix, iy, ok = self.ij(xy)
        return iy * self.nx + ix, ok

    def world(self, px, py):
        return self.x0 + (np.asarray(px) + 0.5) * self.cell, self.y0 + (np.asarray(py) + 0.5) * self.cell

    def sample(self, img, x, y):
        ix, iy, ok = self.ij(np.c_[x, y])
        return img[np.clip(iy, 0, self.ny - 1), np.clip(ix, 0, self.nx - 1)]

def contours(mask, eps_px, min_area_px, up=1):

    m = mask.astype(np.uint8)
    if up > 1:
        m = cv2.resize(m, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < min_area_px * up * up:
            continue
        a = cv2.approxPolyDP(c, eps_px * up, True)[:, 0, :].astype(np.float64)
        if len(a) < 3:
            continue

        _, ui = np.unique(a, axis=0, return_index=True)
        a = a[np.sort(ui)]
        if len(a) >= 3:
            out.append((a + 0.5) / up - 0.5)
    return out

def box_obj(oid, cat, center, size, yaw=0.0, **kw):
    c, s = np.cos(yaw), np.sin(yaw)
    R = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    return dict(id=oid, category=cat, kind="static", fitted=FIT,
                boxes=[dict(frame=-1, center=[float(v) for v in center], size=[float(v) for v in size], R=R)], **kw)

def pca_yaw(xy):
    if len(xy) < 3:
        return 0.0
    c = np.cov((xy - xy.mean(0)).T)
    w, v = np.linalg.eigh(c)
    return float(np.arctan2(v[1, 1], v[0, 1]))

def oriented_extent(xy, yaw, q=(2, 98)):
    c, s = np.cos(yaw), np.sin(yaw)
    u = xy @ np.array([c, s]); v = xy @ np.array([-s, c])
    ul, uh = np.percentile(u, q); vl, vh = np.percentile(v, q)
    cu, cv = (ul + uh) / 2, (vl + vh) / 2
    return np.array([cu * c - cv * s, cu * s + cv * c]), uh - ul, vh - vl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", required=True)
    ap.add_argument("--dir", default=None)
    ap.add_argument("--radius", type=float, default=50.0)
    ap.add_argument("--cell", type=float, default=0.25)
    ap.add_argument("--tile", type=float, default=4.0, help="ground polygon tile (small -> near-planar ngons)")
    ap.add_argument("--paint-cell", type=float, default=0.125)
    ap.add_argument("--sweep", type=float, default=8.0, help="push building footprints this far away from the street")
    ap.add_argument("--seg", action="store_true", help="seg-top heights for FOV-truncated buildings / trees (see top)")
    ap.add_argument("--seg-stride", type=int, default=1, help="use every n-th camera frame for --seg")
    a = ap.parse_args()
    seg = a.segment
    D = a.dir or f"{P}/data/_unused/gt_blockout/waymo/{seg}"
    if not os.path.exists(f"{D}/scene_L0.json"):
        shutil.copy(f"{D}/scene.json", f"{D}/scene_L0.json")
    sc = json.load(open(f"{D}/scene_L0.json"))
    off = np.array(sc["world_origin_offset"])
    t0 = time.time()

    d = decode(seg)
    xyz = (d["xyz"] - off).astype(np.float32); lab = d["lab"].astype(np.int16); fr = d["fr"]
    toprow = d["toprow"]; las = d["las"]
    print(f"decoded {len(xyz)/1e6:.1f} M pts, labelled frames {np.unique(fr[lab >= 0]).size} ({time.time()-t0:.0f}s)")

    traj = np.array([np.array(f["c2w"])[:3, 3] for f in sc["frames"]])
    lo = traj[:, :2].min(0) - a.radius; hi = traj[:, :2].max(0) + a.radius
    keep = np.all((xyz[:, :2] > lo) & (xyz[:, :2] < hi), 1)
    xyz, lab, fr, toprow, las = xyz[keep], lab[keep], fr[keep], toprow[keep], las[keep]

    vs = 0.2
    vk = np.floor((xyz - np.r_[lo, xyz[:, 2].min()].astype(np.float32)) / vs).astype(np.int64)
    vk = (vk[:, 0] * 4096 + vk[:, 1]) * 2048 + vk[:, 2]
    L = lab >= 0
    kl = vk[L] * 32 + lab[L]
    u, cnt = np.unique(kl, return_counts=True)
    vox, cl = u // 32, u % 32
    o = np.lexsort((-cnt, vox)); vox, cl = vox[o], cl[o]
    first = np.r_[True, vox[1:] != vox[:-1]]
    vox, cl = vox[first], cl[first]
    U = ~L
    pos = np.clip(np.searchsorted(vox, vk[U]), 0, len(vox) - 1)
    hit = vox[pos] == vk[U]
    lab2 = lab.copy(); prop = np.full(U.sum(), -1, np.int16); prop[hit] = cl[pos[hit]]
    lab2[U] = prop
    print(f"propagated labels to {hit.sum()/1e6:.1f}/{U.sum()/1e6:.1f} M unlabelled-frame pts")
    lab = lab2

    G = Grid(lo, hi, a.cell)
    tm = np.zeros((G.ny, G.nx), bool)
    tix, tiy, tok = G.ij(traj[:, :2]); tm[tiy[tok], tix[tok]] = True

    for i in range(len(traj) - 1):
        cv2.line(tm.view(np.uint8), (int(tix[i]), int(tiy[i])), (int(tix[i + 1]), int(tiy[i + 1])), 1, 1)
    corridor = ndimage.distance_transform_edt(~tm) * a.cell <= a.radius

    gm = np.isin(lab, GROUND)
    gk, gok = G.key(xyz[gm, :2]); gl = lab[gm][gok]; gz = xyz[gm, 2][gok]; gk = gk[gok]
    cidx = {c: i for i, c in enumerate(GROUND)}
    cc = np.zeros((len(GROUND), G.n), np.int32)
    np.add.at(cc, (np.vectorize(cidx.get)(gl), gk), 1)
    cc = cc.reshape(len(GROUND), G.ny, G.nx)
    tot = cc.sum(0)
    zc = {}
    for c in GROUND:
        m = gl == c
        z, n = gquant(gk[m], gz[m], G.n, 0.5 if c != CURB else 0.9)
        zc[c] = z.reshape(G.ny, G.nx)
    zall, _ = gquant(gk, gz, G.n, 0.3)
    zall = zall.reshape(G.ny, G.nx)
    have = (tot > 0) & corridor

    bidx = [cidx[c] for c in BASE]
    bcnt = cc[bidx]
    base = np.where(bcnt.sum(0) > 0, np.array(BASE)[bcnt.argmax(0)], 0)
    base[~corridor] = 0

    bv = base > 0
    base_f, filled = fill_nearest(base, bv, maxd=2.5 / a.cell)

    holes = ndimage.binary_fill_holes(filled) & ~filled
    lbl, nh = ndimage.label(holes)
    if nh:
        sz = ndimage.sum(holes, lbl, range(1, nh + 1)) * a.cell ** 2
        small = np.isin(lbl, 1 + np.nonzero(sz < 60)[0])
        bf2, _ = fill_nearest(base_f, base_f > 0)
        base_f = np.where(small, bf2, base_f)
    base = np.where(corridor, base_f, 0)

    oh = np.stack([ndimage.uniform_filter((base == c).astype(np.float32), 5) for c in BASE])
    base = np.where(base > 0, np.array(BASE)[oh.argmax(0)], 0)

    curb = (cc[cidx[CURB]] >= np.maximum(1, 0.3 * tot)) & corridor
    curb = ndimage.binary_closing(curb, np.ones((3, 3)))

    zg = {}
    for c in GROUND:
        z = zc[c]; v = np.isfinite(z) & corridor
        zs = smooth_masked(z, v, 1.5 if c not in (CURB, MARK) else 1.0)
        zg[c], _ = fill_nearest(zs, np.isfinite(zs))
    za = smooth_masked(zall, np.isfinite(zall) & corridor, 2.0)
    zground, _ = fill_nearest(za, np.isfinite(za))

    objs = [o for o in sc["objects"] if not str(o["id"]).startswith("ground_")]
    l0_ground = [o for o in sc["objects"] if str(o["id"]).startswith("ground_")]
    counts = {}

    def add(o):
        objs.append(o); counts[o["category"]] = counts.get(o["category"], 0) + 1

    T = int(round(a.tile / a.cell)); mg = 1
    eps = 0.3 / a.cell
    for ty in range(0, G.ny, T):
        for tx in range(0, G.nx, T):
            ys, xs = slice(max(0, ty - mg), min(G.ny, ty + T + mg)), slice(max(0, tx - mg), min(G.nx, tx + T + mg))
            oy, ox = ys.start, xs.start
            for c in BASE:
                m = base[ys, xs] == c
                if m.sum() < 8:
                    continue
                m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                for k, poly in enumerate(contours(m, eps, 8)):
                    px, py = poly[:, 0] + ox, poly[:, 1] + oy
                    X, Y = G.world(px, py)
                    Z = G.sample(zg[c], X, Y) + ZOFF[c]
                    add(dict(id=f"{BASE_CAT[c]}_{tx}_{ty}_{k}", category=BASE_CAT[c], kind="stuff", fitted=FIT,
                             waymo_class=NAMES[c], poly=np.c_[X, Y, Z].round(3).tolist(), thickness=0.4))
            m = curb[ys, xs]
            if m.sum() >= 4:
                for k, poly in enumerate(contours(m, 0.2 / a.cell, 3)):
                    X, Y = G.world(poly[:, 0] + ox, poly[:, 1] + oy)
                    Z = np.maximum(G.sample(zg[CURB], X, Y), G.sample(zg[ROAD], X, Y) + 0.08) + 0.03
                    add(dict(id=f"curb_{tx}_{ty}_{k}", category="curb", kind="stuff", fitted=FIT,
                             waymo_class=NAMES[CURB], poly=np.c_[X, Y, Z].round(3).tolist(), thickness=0.4))

    F = Grid(lo, hi, a.paint_cell)
    fm = L & np.isin(lab, GROUND)
    fk, fok = F.key(xyz[fm, :2]); fk = fk[fok]; fl = lab[fm][fok]
    ftot = np.bincount(fk, minlength=F.n)
    fyy, fxx = np.mgrid[0:F.ny, 0:F.nx]
    FX, FY = F.world(fxx.ravel(), fyy.ravel())
    fbase = G.sample(base, FX, FY).reshape(F.ny, F.nx)
    del fyy, fxx
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    pm = {}
    for c in PAINT:
        pc_ = np.bincount(fk[fl == c], minlength=F.n)
        m = ((pc_ >= 1) & (pc_ >= 0.5 * ftot)).reshape(F.ny, F.nx)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, ker) > 0
        pm[c] = m & (fbase > 0) & (fbase != SIDE)
    pm[MARK] &= ~pm[OTHER]
    TF = int(round(8.0 / a.paint_cell))
    for ty in range(0, F.ny, TF):
        for tx in range(0, F.nx, TF):
            ys, xs = slice(ty, min(F.ny, ty + TF)), slice(tx, min(F.nx, tx + TF))
            for c, cat in PAINT.items():
                m = pm[c][ys, xs]
                if m.sum() < 4:
                    continue
                for k, poly in enumerate(contours(m, 0.08 / a.paint_cell, 4, up=2)):
                    X, Y = F.world(poly[:, 0] + tx, poly[:, 1] + ty)
                    Zb = G.sample(base, X, Y)
                    Z = np.where(Zb == WALK, G.sample(zg[WALK], X, Y), G.sample(zg[ROAD], X, Y)) + 0.035
                    add(dict(id=f"{cat}_{tx}_{ty}_{k}", category=cat, kind="stuff", fitted=FIT,
                             waymo_class=NAMES[c], poly=np.c_[X, Y, Z].round(3).tolist(), thickness=0.1))

    gdist = ndimage.distance_transform_edt(~have) * a.cell
    nre = 0
    for o in l0_ground:
        b = o["boxes"][0]; c = np.array(b["center"]); s = b["size"]
        x = np.linspace(c[0] - s[0] / 2, c[0] + s[0] / 2, 9); y = np.linspace(c[1] - s[1] / 2, c[1] + s[1] / 2, 9)
        X, Y = [q.ravel() for q in np.meshgrid(x, y)]
        if G.sample(gdist, X, Y).min() < 10:
            ztop = float(np.percentile(G.sample(zground, X, Y), 5)) - 0.25
            b = dict(b, center=[c[0], c[1], ztop - s[2] / 2], R=np.eye(3).tolist()); nre += 1
        o = dict(o, boxes=[b]); objs.append(o)
    counts["ground(fallback)"] = len(l0_ground)

    B = Grid(lo, hi, 0.5)
    def zgr(x, y):
        return G.sample(zground, x, y)
    bm = lab == 14
    bx = xyz[bm]
    bx = bx[bx[:, 2] > zgr(bx[:, 0], bx[:, 1]) + 0.3]
    bk, bok = B.key(bx[:, :2]); bk, bxz = bk[bok], bx[bok]
    z95, bc = gquant(bk, bxz[:, 2], B.n, 0.95)
    z95 = z95.reshape(B.ny, B.nx); bc = bc.reshape(B.ny, B.nx)
    bmask = (bc >= 2)
    bmask = ndimage.binary_closing(bmask, np.ones((3, 3))) | bmask
    zb = np.where(bmask, z95, np.nan)
    zb, _ = fill_nearest(zb, np.isfinite(zb)); zb = np.where(bmask, zb, np.nan)
    zb = np.where(bmask, ndimage.median_filter(np.nan_to_num(zb), 3), np.nan)

    cyy, cxx = np.mgrid[0:B.ny, 0:B.nx]
    WX, WY = B.world(cxx, cyy)
    zgb = G.sample(zground, WX.ravel(), WY.ravel()).reshape(B.ny, B.nx)
    hgt = zb - zgb

    cm = (lab == 14) | (lab == -1)
    cx_ = xyz[cm]; ctr_ = toprow[cm]
    ab_ = cx_[:, 2] > zgr(cx_[:, 0], cx_[:, 1]) + 0.5
    cx_, ctr_ = cx_[ab_], ctr_[ab_]
    ck, cok = B.key(cx_[:, :2]); ck, cx_, ctr_ = ck[cok], cx_[cok], ctr_[cok]
    zhi = gquant(ck, cx_[:, 2], B.n, 0.99)[0].reshape(B.ny, B.nx)
    ntop = np.bincount(ck[ctr_], minlength=B.n).reshape(B.ny, B.nx)

    idx = -np.ones(bmask.shape, np.int64); cells = np.flatnonzero(bmask.ravel()); idx.ravel()[cells] = np.arange(len(cells))
    rows, cols = [], []
    hz = hgt.ravel()[cells]
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y0, y1 = max(0, -dy), B.ny - max(0, dy); x0, x1 = max(0, -dx), B.nx - max(0, dx)
        A = idx[y0:y1, x0:x1]; Bn = idx[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        ok = (A >= 0) & (Bn >= 0)
        ia, ib = A[ok], Bn[ok]
        good = np.abs(hz[ia] - hz[ib]) < 3.0
        rows += [ia[good]]; cols += [ib[good]]
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    ncomp, comp = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(cells),) * 2), directed=False)
    reg = -np.ones(bmask.shape, np.int64); reg.ravel()[cells] = comp
    sizes = np.bincount(comp, minlength=ncomp)

    big = sizes[np.maximum(reg, 0)] >= 8
    bigm = bmask & big
    if bigm.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~bigm, return_indices=True)
        dd = ndimage.distance_transform_edt(~bigm)
        reg = np.where(bmask & ~big & (dd <= 4), reg[iy, ix], np.where(bigm, reg, -1))
    groundcells = cv2.resize((base > 0).astype(np.uint8), (B.nx, B.ny), interpolation=cv2.INTER_AREA) > 0
    groundcells &= cv2.resize(have.astype(np.uint8), (B.nx, B.ny), interpolation=cv2.INTER_AREA) > 0
    nb = 0; ntr = 0
    breg = []
    for r in np.unique(reg[reg >= 0]):
        m = reg == r
        if m.sum() < 8:
            continue
        base_z = float(np.percentile(zgb[m], 20))
        top = float(np.percentile(zb[m], 90))
        md = ndimage.binary_dilation(m, iterations=1)
        zh = zhi[md & np.isfinite(zhi)]
        if len(zh) > 3:
            top = max(top, float(np.percentile(zh, 90)))
        H = top - base_z
        if H < 2.0:
            continue
        trunc = int(ntop[md].sum()) >= 3
        Hout = max(H, BLD_PRIOR) if trunc else H

        cy_, cx_ = np.argwhere(m).mean(0)
        cxw, cyw = B.world(cx_, cy_)
        j = np.argmin(np.hypot(traj[:, 0] - cxw, traj[:, 1] - cyw))
        dvec = np.array([cxw - traj[j, 0], cyw - traj[j, 1]]); dvec /= max(np.linalg.norm(dvec), 1e-6)
        sw = m.copy()
        for step in np.arange(0.5, a.sweep + 1e-6, 0.5):
            sh = ndimage.shift(m.astype(np.uint8), (dvec[1] * step / 0.5, dvec[0] * step / 0.5), order=0) > 0
            sw |= sh & ~groundcells
        sw = ndimage.binary_closing(sw, np.ones((3, 3))) | m
        breg.append((r, H, trunc, []))
        for k, poly in enumerate(contours(cv2.dilate(sw.astype(np.uint8), np.ones((2, 2), np.uint8)), 0.5 / 0.5, 6)):
            X, Y = B.world(poly[:, 0], poly[:, 1])
            Z = np.full(len(X), base_z - 0.3)
            add(dict(id=f"bld_{r}_{k}", category="building", kind="static", fitted=FIT,
                     poly=np.c_[X, Y, Z].round(3).tolist(), height=round(Hout + 0.3, 2),
                     height_measured=round(H, 2), height_source="prior(lidar FOV-truncated)" if trunc else "lidar"))
            breg[-1][3].append(objs[-1])
            ntr += trunc
            nb += 1

    V = Grid(lo, hi, 0.5)
    vm = np.isin(lab, (15, 16))
    vx = xyz[vm]; vl = lab[vm]; vtr = toprow[vm]
    vzg = zgr(vx[:, 0], vx[:, 1])
    ab = vx[:, 2] > vzg + 0.25
    vx, vl, vzg, vtr = vx[ab], vl[ab], vzg[ab], vtr[ab]
    vk, vok = V.key(vx[:, :2]); vk, vx, vl, vzg, vtr = vk[vok], vx[vok], vl[vok], vzg[vok], vtr[vok]
    vtop_hits = np.bincount(vk[vtr], minlength=V.n).reshape(V.ny, V.nx)
    vtop, vc = gquant(vk, vx[:, 2], V.n, 0.98)
    vtop = vtop.reshape(V.ny, V.nx); vc = vc.reshape(V.ny, V.nx)
    vmask = vc >= 2
    vmask = ndimage.binary_closing(vmask, np.ones((3, 3))) | vmask
    vtop_f, _ = fill_nearest(np.where(np.isfinite(vtop), vtop, np.nan), np.isfinite(vtop))
    vy_, vx_ = np.mgrid[0:V.ny, 0:V.nx]
    VX, VY = V.world(vx_, vy_)
    vzg_grid = G.sample(zground, VX.ravel(), VY.ravel()).reshape(V.ny, V.nx)
    vh = np.where(vmask, vtop_f - vzg_grid, 0)
    vhs = ndimage.gaussian_filter(vh, 1.5)
    peaks = peak_local_max(vhs, min_distance=6, threshold_abs=1.5, labels=ndimage.label(vmask)[0])
    markers = np.zeros(vmask.shape, np.int32)
    for i, (py, px) in enumerate(peaks):
        markers[py, px] = i + 1

    tk = vk[vl == 16]
    if len(tk):
        tcnt = np.bincount(tk, minlength=V.n).reshape(V.ny, V.nx)
        tl, nt = ndimage.label(ndimage.binary_dilation(tcnt >= 3))
        for i, (sy, sx) in enumerate(ndimage.center_of_mass(tcnt >= 3, tl, range(1, nt + 1))):
            sy, sx = int(round(sy)), int(round(sx))
            if vmask[sy, sx] and ndimage.maximum_filter(markers, 7)[sy, sx] == 0:
                markers[sy, sx] = markers.max() + 1

    cl_, ncl = ndimage.label(vmask)
    for i in range(1, ncl + 1):
        mm = cl_ == i
        if not (markers[mm] > 0).any():
            yy, xx = np.unravel_index(np.argmax(np.where(mm, vhs, -1)), mm.shape)
            markers[yy, xx] = markers.max() + 1
    seg_t = watershed(-vhs, markers, mask=vmask)
    ntree = 0
    treg = []
    for i in range(1, seg_t.max() + 1):
        mm = seg_t == i
        if mm.sum() < 3:
            continue
        ys_, xs_ = np.nonzero(mm)
        X, Y = V.world(xs_, ys_)
        zg0 = float(np.median(vzg_grid[mm]))
        top = float(np.percentile(vtop_f[mm], 95))
        H = top - zg0
        if H < 0.6:
            continue
        ttr = vtop_hits[mm].sum() >= 3 and H >= 2.0
        Hm = H
        if ttr:
            H = max(H, TREE_PRIOR)
        xy = np.c_[X, Y]
        yaw = pca_yaw(xy) if len(xy) > 4 else 0.0
        ctr, l, w = oriented_extent(xy, yaw, (0, 100))
        l, w = l + 0.5, w + 0.5
        add(box_obj(f"tree_{i}", "tree", [ctr[0], ctr[1], zg0 + H / 2], [l, w, H], yaw, crown_only=False,
                    waymo_class="vegetation" if H >= 2.5 else "vegetation(low)",
                    height_measured=round(Hm, 2), height_source="prior(lidar FOV-truncated)" if ttr else "lidar"))
        treg.append((i, Hm, zg0, ttr, objs[-1]))
        ntree += 1

    signs_l0 = np.array([o["boxes"][0]["center"][:2] for o in sc["objects"] if o["category"] == "sign"]).reshape(-1, 2)
    Q = Grid(lo, hi, 0.3)
    pole_axes = []
    for cls in (10, 8, 9):
        pm = lab == cls
        px_ = xyz[pm]
        if len(px_) == 0:
            continue
        pz = zgr(px_[:, 0], px_[:, 1])
        ok = px_[:, 2] > pz + 0.1
        px_, pz = px_[ok], pz[ok]
        k_, kok = Q.key(px_[:, :2]); k_, px_, pz = k_[kok], px_[kok], pz[kok]
        cnt = np.bincount(k_, minlength=Q.n).reshape(Q.ny, Q.nx)
        occ = cnt >= 2
        cl3, n3 = ndimage.label(ndimage.binary_dilation(occ, np.ones((3, 3))))
        pl = cl3.ravel()[k_]
        for i in range(1, n3 + 1):
            sel = pl == i
            if sel.sum() < 8:
                continue
            p = px_[sel]; zg0 = float(np.median(pz[sel]))
            top = float(np.percentile(p[:, 2], 99)); bot = float(np.percentile(p[:, 2], 1))
            H = top - zg0
            if cls == 10:
                low = p[p[:, 2] < bot + 2.0]
                axis = np.median(low[:, :2], 0)
                if H < 1.5:
                    continue
                add(box_obj(f"pole_{i}", "pole", [axis[0], axis[1], zg0 + H / 2], [0.3, 0.3, H]))
                pole_axes.append(axis)
                hiP = p[(p[:, 2] > zg0 + 3) & (np.hypot(p[:, 0] - axis[0], p[:, 1] - axis[1]) > 1.0)]
                if len(hiP) > 10:
                    rr = np.hypot(hiP[:, 0] - axis[0], hiP[:, 1] - axis[1])
                    far = hiP[np.argmax(rr)]
                    Lm = float(np.percentile(rr, 98))
                    if Lm > 1.5:
                        dv = (np.median(hiP[:, :2], 0) - axis); dv /= np.linalg.norm(dv) + 1e-9
                        zc_ = float(np.median(hiP[:, 2]))
                        cen = axis + dv * Lm / 2
                        add(box_obj(f"mastarm_{i}", "mast arm", [cen[0], cen[1], zc_], [Lm, 0.25, 0.25],
                                    float(np.arctan2(dv[1], dv[0]))))
            elif cls == 8:
                c2 = np.median(p[:, :2], 0)
                if len(signs_l0) and np.min(np.hypot(*(signs_l0 - c2).T)) < 2.0:
                    continue
                yaw = pca_yaw(p[:, :2]); ctr, l, w = oriented_extent(p[:, :2], yaw)
                if H < 0.8:
                    continue
                add(box_obj(f"sign_{i}", "sign", [ctr[0], ctr[1], zg0 + H / 2], [max(l, 0.3), max(w, 0.1), H], yaw))
            else:
                c2 = np.median(p[:, :2], 0)
                near_pole = len(pole_axes) and np.min(np.hypot(*(np.array(pole_axes) - c2).T)) < 1.0
                yaw = pca_yaw(p[:, :2]); ctr, l, w = oriented_extent(p[:, :2], yaw)
                if bot - zg0 < 2.5 or near_pole:
                    add(box_obj(f"tlight_{i}", "traffic light", [ctr[0], ctr[1], zg0 + H / 2],
                                [max(l, 0.35), max(w, 0.35), H], yaw))
                else:
                    hh = max(top - bot, 0.6)
                    add(box_obj(f"lighthead_{i}", "light head", [ctr[0], ctr[1], (top + bot) / 2],
                                [max(l, 0.35), max(w, 0.35), hh], yaw))

    segst = {}
    if a.seg:
        import seg_refine as SR
        cams = SR.Cams(sc, D, a.seg_stride)
        gzf = lambda q: zgr(q[:, 0], q[:, 1])

        def vox(X, s=0.2):
            k_ = np.floor(X / s).astype(np.int64); k_ -= k_.min(0)
            _, ui = np.unique((k_[:, 0] << 42) | (k_[:, 1] << 21) | k_[:, 2], return_index=True)
            return np.sort(ui)

        tb = [q for q in breg if q[2]]
        if tb:
            rid = np.full(int(reg.max()) + 2, -1, np.int64)
            for g_, q in enumerate(tb):
                rid[q[0]] = g_
            regd = ndimage.grey_dilation(reg + 1, size=(3, 3)); regd = np.where(reg >= 0, reg + 1, regd) - 1
            Bp = bx[vox(bx)]
            ix, iy, okb = B.ij(Bp[:, :2]); Bp, ix, iy = Bp[okb], ix[okb], iy[okb]
            r_ = regd[iy, ix]; bid = np.where(r_ >= 0, rid[np.maximum(r_, 0)], -1)
            Bp, bid = Bp[bid >= 0], bid[bid >= 0]
            S_all = SR.building_heights(cams, Bp, None, gzf, bid, len(tb), np.ones(len(Bp), bool))
            hb_, ha_, srcs = [], [], {}
            for (r, H, _, obl), S_ in zip(tb, S_all):
                H2, src, lbf, info = SR.aggregate_height(S_, H)

                lbp = src == "seg_top" and lbf and H2 < max(H, BLD_PRIOR)
                if lbp:
                    src = "seg_top_lb<prior"
                hb_.append(max(H, BLD_PRIOR)); srcs[src] = srcs.get(src, 0) + len(obl)
                ha_.append(H2 if src == "seg_top" else max(H, BLD_PRIOR))
                for ob in obl:
                    ob["height_prior"] = ob["height"]; ob["height_seg_info"] = info
                    if src == "seg_top":
                        ob["height"] = round(H2 + 0.3, 2); ob["height_source"] = "seg_top"
                        ob["height_is_lower_bound"] = bool(lbf)
                    else:
                        if lbp:
                            ob["height_source"] = "prior>=seg_top_lb"; ob["height_seg_top_lb"] = round(H2 + 0.3, 2)
                        ob["height_is_lower_bound"] = True
                unc_ = S_[S_[:, 1] == 0, 0]; cut_ = S_[S_[:, 1] == 1, 0]
                print(f"  bld reg {r:4d}: lidar {H:5.1f} | uncut n={len(unc_):5d} med {np.median(unc_) if len(unc_) else 0:5.1f}"
                      f" | cut n={len(cut_):5d} med {np.median(cut_) if len(cut_) else 0:5.1f} -> "
                      f"{H2 if src == 'seg_top' else max(H, BLD_PRIOR):5.1f} {src}{' LB' if lbf else ''}")
            segst["building_height"] = dict(regions=len(tb), median_before=round(float(np.median(hb_)), 2),
                                            median_after=round(float(np.median(ha_)), 2), sources=srcs)
            print(f"seg building heights (truncated regions): median {np.median(hb_):.1f} -> {np.median(ha_):.1f} m; {srcs}")

        tt = [q for q in treg if q[3]]
        if tt:
            tid = np.full(int(seg_t.max()) + 1, -1, np.int64)
            for g_, q in enumerate(tt):
                tid[q[0]] = g_
            Tp = vx[vox(vx)]
            ix, iy, okt = V.ij(Tp[:, :2]); Tp, ix, iy = Tp[okt], ix[okt], iy[okt]
            bid = tid[seg_t[iy, ix]]
            Tp, bid = Tp[bid >= 0], bid[bid >= 0]
            thin = np.zeros(256, bool); thin[[SR.POLE, SR.TLIGHT, SR.TSIGN]] = True
            S_all = SR.building_heights(cams, Tp, None, gzf, bid, len(tt), np.ones(len(Tp), bool), hmax=40.0,
                                        gap_m=1.0, min_pts=10, target=SR.VEG, occl=thin)
            hb_, ha_, srcs = [], [], {}
            for (i, Hm, zg0, _, ob), S_ in zip(tt, S_all):
                H2, src, lbf, info = SR.aggregate_height(S_, Hm, hmax=40.0, min_uncut=8)
                srcs[src] = srcs.get(src, 0) + 1
                Hp = ob["boxes"][0]["size"][2]; hb_.append(Hp)
                ob["height_prior"] = round(Hp, 2); ob["height_seg_info"] = info
                if src == "seg_top":
                    b = ob["boxes"][0]; b["size"][2] = float(H2); b["center"][2] = float(zg0 + H2 / 2)
                    ob["height_source"] = "seg_top"; ob["height_is_lower_bound"] = bool(lbf); ha_.append(H2)
                else:
                    ob["height_is_lower_bound"] = True; ha_.append(Hp)
            segst["tree_height"] = dict(trees=len(tt), median_before=round(float(np.median(hb_)), 2),
                                        median_after=round(float(np.median(ha_)), 2), sources=srcs)
            print(f"seg tree heights (truncated crowns): median {np.median(hb_):.1f} -> {np.median(ha_):.1f} m; {srcs}")
        segst["model"] = sc.get("seg_source", {}).get("model")

    sc["objects"] = objs
    sc["level"] = "L1"
    sc["env_source"] = dict(script="conv_waymo_env.py", lidar="TOP, returns 1+2, per-pixel lidar_pose",
                            labels="lidar_segmentation (labelled frames) + 0.2 m voxel majority propagation",
                            cell=a.cell, radius=a.radius, counts=counts)
    if a.seg:
        sc["env_source"]["seg"] = segst
    json.dump(sc, open(f"{D}/scene.json", "w"))
    print(f"buildings: {nb} polys, {ntr} FOV-truncated -> height >= {BLD_PRIOR} m")
    print(f"{seg}: counts {counts}; fallback tiles re-seated {nre}/{len(l0_ground)} ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
