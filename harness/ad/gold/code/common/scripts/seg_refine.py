

import os, time
import numpy as np
import cv2
from scipy import ndimage

BUILDING, WALL, FENCE, POLE, TLIGHT, TSIGN, VEG, TERRAIN, SKY = 2, 3, 4, 5, 6, 7, 8, 9, 10
GROUP = np.full(256, 3, np.int64)
GROUP[[BUILDING, WALL, FENCE]] = 0
GROUP[[POLE, TLIGHT, TSIGN]] = 1
GROUP[[VEG, TERRAIN]] = 2
OCCL = np.zeros(256, bool)
OCCL[[BUILDING, WALL, FENCE, POLE, TLIGHT, TSIGN, VEG]] = True

class Cams:
    def __init__(self, sc, scene_dir, stride=1):
        self.ids = list(range(0, len(sc["frames"]), stride))
        self.K = [np.array(sc["frames"][i]["K"]) for i in self.ids]
        self.w2c = [np.linalg.inv(np.array(sc["frames"][i]["c2w"])) for i in self.ids]
        self.C = [np.array(sc["frames"][i]["c2w"])[:3, 3] for i in self.ids]
        self.seg = [cv2.imread(f"{scene_dir}/seg/{i:04d}.png", cv2.IMREAD_UNCHANGED) for i in self.ids]
        assert all(s is not None for s in self.seg), "missing seg maps (run seg_nuscenes.py)"
        self.H, self.W = self.seg[0].shape

    def project(self, k, X):
        M = self.w2c[k]
        Xc = X @ M[:3, :3].T + M[:3, 3]
        z = Xc[:, 2]
        K = self.K[k]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = K[0, 0] * Xc[:, 0] / z + K[0, 2]
            v = K[1, 1] * Xc[:, 1] / z + K[1, 2]
        return u, v, z

    def visible(self, k, X, zmax=80.0, ds=8):

        u, v, z = self.project(k, X)
        ok = (z > 0.5) & (z < zmax) & (u >= 0) & (u < self.W - 0.5) & (v >= 0) & (v < self.H - 0.5)
        ii = np.where(ok)[0]
        u, v, z = u[ii], v[ii], z[ii]
        gw = (self.W + ds - 1) // ds
        cell = (v // ds).astype(np.int64) * gw + (u // ds).astype(np.int64)
        zb = np.full(gw * ((self.H + ds - 1) // ds), np.inf)
        np.minimum.at(zb, cell, z)
        vis = z <= zb[cell] * 1.05 + 0.5
        return ii[vis], u[vis], v[vis], z[vis]

def vote(cams, B, log=print):

    t0 = time.time()
    V = np.zeros((len(B), 4), np.uint16)
    sky = np.zeros(len(B), np.uint16)
    for k in range(len(cams.ids)):
        ii, u, v, _ = cams.visible(k, B)
        lab = cams.seg[k][np.round(v).astype(int).clip(0, cams.H - 1), np.round(u).astype(int).clip(0, cams.W - 1)]
        np.add.at(V, (ii, GROUP[lab]), 1)
        sky[ii[lab == SKY]] += 1
    log(f"seg vote: {len(cams.ids)} frames, {time.time() - t0:.1f}s, points with >=1 vote "
        f"{(V.sum(1) > 0).mean():.1%}")
    return V, sky

def ground_votes(cams, X, zmax=40.0, stride=2, log=print):

    t0 = time.time()
    G = np.full(256, -1, np.int64); G[0] = 0; G[1] = 1; G[[VEG, TERRAIN]] = 2
    V = np.zeros((len(X), 3), np.uint16)
    for k in range(0, len(cams.ids), stride):
        ii, u, v, _ = cams.visible(k, X, zmax=zmax)
        lab = G[cams.seg[k][np.round(v).astype(int).clip(0, cams.H - 1), np.round(u).astype(int).clip(0, cams.W - 1)]]
        ok = lab >= 0
        np.add.at(V, (ii[ok], lab[ok]), 1)
    log(f"ground seg vote: {len(X)} pts, {time.time() - t0:.1f}s, voted {(V.sum(1) > 0).mean():.1%}")
    return V

def relabel(pcls, V, nmin=3, share=0.5):

    n = V.sum(1).astype(int)
    g = np.argmax(V[:, :3], 1)
    top = V[np.arange(len(V)), g].astype(int)
    use = (n >= nmin) & (top >= share * n)
    out = pcls.copy()
    out[use] = g[use]
    return out, use

def building_heights(cams, B, hB, gz, bid, nb, fac_mask, log=print, hmax=120.0, step=0.1, gap_m=3.0,
                     colpx=8, min_pts=15, target=BUILDING, occl=None):

    occl = OCCL if occl is None else occl
    t0 = time.time()
    samples = [[] for _ in range(nb)]
    hs = np.arange(0, hmax + step, step)
    gap = int(round(gap_m / step))
    for k in range(len(cams.ids)):
        ii, u, v, z = cams.visible(k, B)
        m = fac_mask[ii] & (bid[ii] >= 0)
        ii, u, v, z = ii[m], u[m], v[m], z[m]
        if len(ii) == 0:
            continue
        b = bid[ii]

        key = b.astype(np.int64) * 10000 + (u // colpx).astype(np.int64)
        o = np.lexsort((v, key))
        key_s = key[o]
        first = o[np.r_[True, key_s[1:] != key_s[:-1]]]
        cnt_b = np.bincount(b, minlength=nb)
        first = first[cnt_b[b[first]] >= min_pts]
        if len(first) == 0:
            continue
        X = B[ii[first]]
        g0 = gz(X[:, :2])

        zs = X[:, 2:3] + hs[None, :]
        keepT = zs - g0[:, None] <= hmax
        Y = np.repeat(X[:, None, :], len(hs), 1)
        Y[:, :, 2] = zs
        uu, vv, zz = cams.project(k, Y.reshape(-1, 3))
        uu, vv, zz = uu.reshape(Y.shape[:2]), vv.reshape(Y.shape[:2]), zz.reshape(Y.shape[:2])
        inimg = (zz > 0.5) & (uu >= 0) & (uu < cams.W) & (vv >= 0) & (vv < cams.H) & keepT
        lab = np.full(Y.shape[:2], 255, np.uint8)
        lab[inimg] = cams.seg[k][vv[inimg].astype(int), uu[inimg].astype(int)]
        for s in range(len(X)):
            L = lab[s]; ok = inimg[s]
            nin = int(np.argmin(ok)) if not ok.all() else len(ok)
            if nin < 5:
                continue
            Ls = L[:nin]
            bld = Ls == target
            if bld[:5].sum() < 3:
                continue
            sk = np.where((Ls[:-1] == SKY) & (Ls[1:] == SKY))[0]
            end = sk[0] if len(sk) else nin
            bi = np.where(bld[:end])[0]
            if len(bi) == 0:
                continue

            hard = np.cumsum(~occl[Ls[:end]])
            gh = hard[bi[1:]] - hard[bi[:-1]]
            brk = np.where(gh > gap)[0]
            last = bi[brk[0]] if len(brk) else bi[-1]

            cut = bool(len(sk) == 0 and len(brk) == 0 and last >= nin - 1 - gap
                       and nin < len(hs) and keepT[s, nin])
            samples[bid[ii[first[s]]]].append((float(zs[s, last] - g0[s]), cut, k))
    log(f"seg tops (class {target}): {len(cams.ids)} frames, {time.time() - t0:.1f}s, "
        f"{sum(len(s) for s in samples)} column samples over {sum(1 for s in samples if s)} buildings")
    return [np.array(s, float).reshape(-1, 3) for s in samples]

def aggregate_height(S, h_lb, hmax=120.0, min_uncut=12, min_frames=3):

    if len(S) == 0:
        return h_lb, "lidar_lb", True, {}
    unc, cut = S[S[:, 1] == 0], S[S[:, 1] == 1]
    info = dict(n_uncut=int(len(unc)), n_cut=int(len(cut)))
    if len(unc) >= min_uncut and len(np.unique(unc[:, 2])) >= min_frames:

        fm = np.array([np.median(unc[unc[:, 2] == f, 0]) for f in np.unique(unc[:, 2])])
        H = float(np.median(fm))
        lb = False
        if len(cut) >= 0.3 * len(S):
            H = max(H, float(np.percentile(cut[:, 0], 50)))
        info["frames"] = int(len(fm))
    elif len(cut):
        fm = np.array([np.median(cut[cut[:, 2] == f, 0]) for f in np.unique(cut[:, 2])])
        H = float(np.max(fm)) if len(fm) < 3 else float(np.percentile(fm, 90))
        lb = True
        info["frames"] = int(len(fm))
    else:
        return h_lb, "lidar_lb", True, info
    if H <= h_lb:
        return h_lb, "lidar_lb", lb, info
    return float(min(H, hmax)), "seg_top", lb, info

def veg_instances(B, hB, sel, bg, br, bc, gz, log=print, min_pts=25):

    RB = bg.res
    ids = np.where(sel)[0]
    cnt = np.zeros((bg.H, bg.W), np.int32)
    np.add.at(cnt, (br[ids], bc[ids]), 1)
    occ = (cnt >= 2).astype(np.uint8)
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    hmaxr = np.zeros((bg.H, bg.W), np.float32)
    np.maximum.at(hmaxr, (br[ids], bc[ids]), hB[ids].astype(np.float32))
    n, lab = cv2.connectedComponents(occ, connectivity=8)
    pl = lab[br[ids], bc[ids]]
    out = []
    from skimage.segmentation import watershed
    for L in range(1, n):
        jj = ids[pl == L]
        if len(jj) < min_pts:
            continue
        cells = np.argwhere(lab == L)
        if len(cells) * RB * RB < 1.5:
            continue
        xy = B[jj, :2]; hh = hB[jj]
        rect = cv2.minAreaRect(xy.astype(np.float32))
        (cx, cy), (rw, rh), ang = rect
        lng, sht = max(rw, rh), min(rw, rh)
        h95, h5 = np.percentile(hh, 95), np.percentile(hh, 5)
        if lng >= 5.0 and sht <= 3.0 and lng >= 2.5 * sht and h95 < 6.0 and np.std(hh) < 1.0:
            th = np.deg2rad(ang) if rw >= rh else np.deg2rad(ang + 90)
            Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
            g0 = float(gz(np.array([[cx, cy]]))[0])
            out.append(dict(category="hedge", center=[cx, cy, g0 + h95 / 2], size=[lng, max(sht, 0.8), h95],
                            R=Rz, n=len(jj)))
            continue

        r0, c0 = cells.min(0) - 2; r1, c1 = cells.max(0) + 3
        r0, c0 = max(r0, 0), max(c0, 0)
        msk = lab[r0:r1, c0:c1] == L
        hm = ndimage.gaussian_filter(np.where(msk, hmaxr[r0:r1, c0:c1], 0), 2.0)
        pk = (hm == ndimage.maximum_filter(hm, size=11)) & msk & (hm > 2.0)
        mk, nm = ndimage.label(pk)
        if nm <= 1:
            seg = msk.astype(int)
        else:
            seg = watershed(-hm, mk, mask=msk)
        sp = seg[br[jj] - r0, bc[jj] - c0]
        parts = []
        for q in np.unique(sp):
            if q == 0:
                continue
            kk = jj[sp == q]

            xy = B[kk, :2]
            ev, evec = np.linalg.eigh(np.cov((xy - xy.mean(0)).T)) if len(kk) > 3 else (None, None)
            if ev is not None:
                t = (xy - xy.mean(0)) @ evec[:, 1]
                L_ = np.percentile(t, 97) - np.percentile(t, 3)
                npc = int(round(L_ / 8.0))
                if npc > 1:
                    edges = np.quantile(t, np.linspace(0, 1, npc + 1))
                    pi = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, npc - 1)
                    parts += [kk[pi == j] for j in range(npc)]
                    continue
            parts.append(kk)
        for kk in parts:
            if len(kk) < min_pts:
                continue
            xy = B[kk, :2]
            lo, hi = np.percentile(xy, 3, 0), np.percentile(xy, 97, 0)
            ext = np.clip((hi - lo) * 0.8, 1.5, 10.0)
            ht = float(np.clip(np.percentile(hB[kk], 95), 3.0, 30.0))
            c = 0.5 * (lo + hi); g0 = float(gz(c[None])[0])
            out.append(dict(category="tree", center=[c[0], c[1], g0 + ht / 2], size=[ext[0], ext[1], ht],
                            R=np.eye(3), n=len(kk)))
    log(f"veg instances: {n - 1} components -> {sum(o['category'] == 'tree' for o in out)} trees, "
        f"{sum(o['category'] == 'hedge' for o in out)} hedges")
    return out
