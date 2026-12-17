#!/usr/bin/env python
"""carve.py (TREE-CROWN): vegetation occupancy from ALL frames = positive evidence (vegetation LiDAR: Waymo seg 15/16 +
photo-sem static cloud; camera vegetation pixels back-projected with the merged depth) and NEGATIVE evidence (camera free-space carving:
every non-vegetation pixel with depth d frees the ray up to d - 0.5 m, every sky pixel frees the ray up to RMAX, every vegetation
pixel frees the ray up to d - 1.0 m).  Inputs are DS materials only (staging labels/seg + labels/depth + cameras.json, sensor LiDAR);
no gold scene data.  Grid cached at g4/treecrown/grids/KEY.npz (shared by the rebuild module and the eval)."""
import json, os, sys
import numpy as np
import cv2


def rd(f):
    a = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise IOError(f)
    return a
STG = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
GD = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/treecrown/grids')
VX, VZ, RMAX, MAXP, ZTOP = 0.5, 0.5, 60.0, 55.0, 32.0
SKY, VEG = 10, 8
STRIDE, FSTEP = int(os.environ.get('CV_STRIDE', 5)), int(os.environ.get('CV_FSTEP', 2))


_DS = {}


def dscale(M):
    """labels/depth uint16 unit (m): median ratio sensor_depth (x 0.001 m) / labels/depth over the first frames with both"""
    if M in _DS:
        return _DS[M]
    sc = 4e-3
    try:
        fs = sorted(set(os.listdir(M + '/labels/depth')) & set(os.listdir(M + '/sensor_depth')))[:5]; rs = []
        for f in fs:
            a = rd(f'{M}/labels/depth/{f}').astype(float); b = rd(f'{M}/sensor_depth/{f}').astype(float)
            if b.shape != a.shape:
                b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
            m = (a > 0) & (b > 0)
            if m.sum() > 100:
                rs.append(np.median(b[m] / a[m]) * 1e-3)
        if rs:
            sc = float(np.median(rs))
    except Exception:
        pass
    _DS[M] = sc
    return sc


def _cams(key):
    M = f'{STG}/{key}/materials'; c = json.load(open(M + '/cameras.json'))
    return M, c


def build(key, C=None, force=False):
    os.makedirs(GD, exist_ok=True); fn = f'{GD}/{key}.npz'
    if os.path.exists(fn) and not force:
        d = np.load(fn); return {k: d[k] for k in d.files}
    M, cj = _cams(key); W, H = cj['width'], cj['height']
    fr = cj['frames']; cams = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in fr])
    lo = cams[:, :2].min(0) - MAXP; hi = cams[:, :2].max(0) + MAXP
    # ground reference z: from C (LiDAR ground grid) if given, else camera height - 1.6
    z0 = float(cams[:, 2].min() - 8.0)
    nx, ny = np.ceil((hi - lo) / VX).astype(int); nz = int(np.ceil((ZTOP + 8.0 + (cams[:, 2].max() - cams[:, 2].min())) / VZ))
    N = nx * ny * nz
    FREE = np.zeros(N, np.int32); PC = np.zeros(N, np.int32); PL = np.zeros(N, np.int32)
    def vidx(X):
        i = np.floor((X[:, 0] - lo[0]) / VX).astype(np.int64); j = np.floor((X[:, 1] - lo[1]) / VX).astype(np.int64); k = np.floor((X[:, 2] - z0) / VZ).astype(np.int64)
        ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny) & (k >= 0) & (k < nz)
        return (i * ny + j) * nz + k, ok
    dfiles = set(os.listdir(M + '/labels/depth'))
    used = 0
    for fi, f in enumerate(fr):
        g = int(f['frame']); nm = f'{g:05d}.png'
        if nm not in dfiles or fi % FSTEP:
            continue
        try:
            seg = rd(f'{M}/labels/seg/{nm}'); dep = rd(f'{M}/labels/depth/{nm}').astype(np.float32) * dscale(M)
            cf = rd(f'{M}/labels/depth_conf/{nm}')
        except Exception:
            continue
        hs, ws = seg.shape; hd, wd = dep.shape
        K = np.asarray(f['K'], float); T = np.asarray(f['c2w'], float); R, o = T[:3, :3], T[:3, 3]
        v, u = np.mgrid[STRIDE // 2:hs:STRIDE, STRIDE // 2:ws:STRIDE]; u = u.ravel(); v = v.ravel()
        cl = seg[v, u]; ud = np.minimum((u * wd / ws).astype(int), wd - 1); vd = np.minimum((v * hd / hs).astype(int), hd - 1)
        d = dep[vd, ud]; c = cf[vd, ud]
        px = (u + 0.5) * W / ws; py = (v + 0.5) * H / hs
        dc = np.stack([(px - K[0, 2]) / K[0, 0], (py - K[1, 2]) / K[1, 1], np.ones_like(px)], 1); dw = dc @ R.T
        lim = np.full(len(u), -1.0, np.float32)
        good = (d > 0.5) & (c >= 2)
        lim[cl == SKY] = RMAX
        nv = (cl != SKY) & (cl != VEG) & good; lim[nv] = d[nv] - 0.5
        vg = (cl == VEG) & good; lim[vg] = d[vg] - 1.0
        lim = np.minimum(lim, RMAX)
        # positive camera vegetation endpoints
        if vg.any():
            Xe = o + dw[vg] * d[vg][:, None]; ii, ok = vidx(Xe); np.add.at(PC, ii[ok], 1)
        m = lim > 1.0
        if not m.any():
            continue
        dwm = dw[m]; lm = lim[m]; ts = np.arange(1.0, RMAX, 0.35, dtype=np.float32)
        for a in range(0, len(lm), 4000):
            Dd = dwm[a:a + 4000]; L = lm[a:a + 4000]
            TT = np.broadcast_to(ts, (len(L), len(ts))); mk = TT < L[:, None]
            r, s = np.nonzero(mk)
            X = o + Dd[r] * ts[s][:, None]; ii, ok = vidx(X)
            ii = np.unique(ii[ok] + 0)          # each voxel freed at most once per frame batch
            FREE[ii] += 1
        used += 1
    # positive LiDAR vegetation
    if C is not None:
        sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/fill'))
        import m_fill_ds as F
        Xs, sem, cls = F.sem_cloud(key); vi = cls.index('vegetation') if 'vegetation' in cls else -1
        Vs = Xs[sem == vi] if vi >= 0 else np.zeros((0, 3))
        ii, ok = vidx(Vs); np.add.at(PC, ii[ok], 1)        # photo-sem static cloud = camera mask + depth (counts as camera)
        if C.has_seg:
            Vl = C.P[np.isin(C.seg, [15, 16])]; ii, ok = vidx(Vl); np.add.at(PL, ii[ok], 1)
    # ground per column
    gx = lo[0] + (np.arange(nx) + 0.5) * VX; gy = lo[1] + (np.arange(ny) + 0.5) * VX
    GX, GY = np.meshgrid(gx, gy, indexing='ij')
    G = C.ground(np.c_[GX.ravel(), GY.ravel()]).reshape(nx, ny).astype(np.float32) if C is not None else np.full((nx, ny), cams[:, 2].mean() - 1.6, np.float32)
    out = dict(FREE=FREE.reshape(nx, ny, nz).astype(np.int16), PC=PC.reshape(nx, ny, nz).astype(np.int16), PL=PL.reshape(nx, ny, nz).astype(np.int16),
               G=G, lo=lo, z0=np.array(z0), shape=np.array([nx, ny, nz]), n_frames=np.array(used), dscale=np.array(dscale(M)))
    np.savez_compressed(fn + '.tmp.npz', **out); os.replace(fn + '.tmp.npz', fn)
    return out


def occ(g, free_t=3, k_free=1.5):
    """occupied vegetation voxels: positive evidence not overruled by free-space observations"""
    P = g['PL'].astype(np.int32) * 3 + g['PC'].astype(np.int32)
    Fr = g['FREE'].astype(np.int32)
    return (P >= 2) & ~((Fr >= free_t) & (Fr > k_free * P)), (Fr >= free_t) & (P == 0)


def ell_vox(g, cxy, yaw, L, W, zb, top, step=None):
    """voxel indices (i,j,k) inside a crown ellipsoid"""
    lo = g['lo']; z0 = float(g['z0']); nx, ny, nz = g['shape']
    r = max(L, W) / 2 + VX
    i0 = max(int((cxy[0] - r - lo[0]) / VX), 0); i1 = min(int((cxy[0] + r - lo[0]) / VX) + 1, nx)
    j0 = max(int((cxy[1] - r - lo[1]) / VX), 0); j1 = min(int((cxy[1] + r - lo[1]) / VX) + 1, ny)
    k0 = max(int((zb - z0) / VZ), 0); k1 = min(int((top - z0) / VZ) + 1, nz)
    if i1 <= i0 or j1 <= j0 or k1 <= k0:
        return None
    I, J, Kk = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), np.arange(k0, k1), indexing='ij')
    X = lo[0] + (I + .5) * VX - cxy[0]; Y = lo[1] + (J + .5) * VX - cxy[1]; Z = z0 + (Kk + .5) * VZ - (zb + top) / 2
    c, s = np.cos(yaw), np.sin(yaw); u = c * X + s * Y; v = -s * X + c * Y
    m = (u / (L / 2)) ** 2 + (v / (W / 2)) ** 2 + (Z / ((top - zb) / 2)) ** 2 <= 1.0
    return I[m], J[m], Kk[m]
