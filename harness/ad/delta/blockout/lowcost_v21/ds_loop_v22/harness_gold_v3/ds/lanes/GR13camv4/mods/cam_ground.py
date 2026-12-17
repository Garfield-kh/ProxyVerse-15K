"""cam_ground.py (GROUND-2, DS, generic): camera ground samples for the GR field fit where staging LiDAR ground is sparse.

Class: GS_NOOLD H variants float high where staging LiDAR ground is sparse (DS old-surface fallback off -> harmonic fill anchored only on
the few, often high, returns).  Fix: add measured ground from the photos instead of DS's old surface.
  source  = g4/camcache/<key> (visible frames only; held-out frames never read): compact seg cls 4 road / 5 sidewalk / 6 curb,
            eroded 2 px (no edge bleed onto cars / kerb faces), DA3 depth already LiDAR-scaled per frame, valid bit, range <= RMAX m.
  geometry= back-projected with the scene's own frame K / c2w (OpenCV, z-up world), depth map at half res (K * 0.5).
  fuse    = 0.5 m xy cells, conf-weighted median z, >= 3 obs from >= 2 frames, cell z spread (MAD) <= 0.15 m.
  z align = per key, camera cells that DO have staging LiDAR ground within 0.75 m give a robust offset dz = median(lidar p25 - cam);
            applied to all cells (same z source as the LiDAR field, incl. nuScenes corrected LiDAR z).  |dz| > 0.5 or MAD > 0.15 -> no samples.
  keep    = only cells where the LiDAR is sparse: < N_SPARSE staging LiDAR ground returns within R_SPARSE m (never overrides a measurement).
Output points get labels road / sidewalk / curb and are appended to the LiDAR ground set X; the rebuild's own slope limit + harmonic fill
(no interior extrema, maximum principle) extrapolates from them.  Env: GS_CAM=1 enables (default off -> byte-identical behaviour).
"""
import os, glob, json
import numpy as np
from scipy.spatial import cKDTree

CC = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/camcache')
RMAX = float(os.environ.get('GS_CAM_RMAX', '35')); STRIDE = 3; CELL = 0.5; R_SPARSE = 1.5; N_SPARSE = 5
LAB = {4: 'road', 5: 'sidewalk', 6: 'curb', 2: 'terrain'}
ERODE = int(os.environ.get('GS_CAM_ERODE', '2'))


def _cls_half(path, hw):
    import cv2
    from scipy.ndimage import binary_erosion
    c = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    H, Wd = hw
    ys = np.minimum((np.arange(H) + 0.5) * c.shape[0] / H, c.shape[0] - 1).astype(int)
    xs = np.minimum((np.arange(Wd) + 0.5) * c.shape[1] / Wd, c.shape[1] - 1).astype(int)
    c = c[ys][:, xs]
    out = np.zeros_like(c)
    for k in LAB:
        m = binary_erosion(c == k, iterations=ERODE)
        out[m] = k
    return out


def cam_points(key, frames):
    d = f'{CC}/{key}'
    if not os.path.isdir(d):
        return None, dict(status='no camcache')
    meta = json.load(open(f'{d}/meta.json')); held = set(meta.get('heldout', []))
    F = {int(f['frame']): f for f in frames}
    P, Lb, Wt, Fi = [], [], [], []
    for fp in sorted(glob.glob(f'{d}/depth/*.npz')):
        fi = int(os.path.basename(fp)[:5])
        if fi in held or fi not in F:
            continue
        z = np.load(fp)
        if str(z['scale_src']) == 'none':
            continue
        dep = z['depth'].astype(np.float32); conf = z['conf'].astype(np.float32); val = z['valid'].astype(bool)
        sp = f'{d}/seg/{fi:05d}_cls.png'
        if not os.path.exists(sp):
            continue
        cl = _cls_half(sp, dep.shape)
        m = val & (cl > 0) & (dep > 0.5) & (dep < RMAX)
        sub = np.zeros_like(m); sub[::STRIDE, ::STRIDE] = True; m &= sub
        v, u = np.nonzero(m)
        if len(v) == 0:
            continue
        K = np.array(F[fi]['K'], float).copy(); K[:2] *= 0.5
        c2w = np.array(F[fi]['c2w'], float)
        dd = dep[v, u]
        xc = ((u + 0.5) - K[0, 2]) / K[0, 0] * dd; yc = ((v + 0.5) - K[1, 2]) / K[1, 1] * dd
        Pc = np.c_[xc, yc, dd, np.ones_like(dd)]
        Pw = (c2w @ Pc.T).T[:, :3]
        P.append(Pw); Lb.append(cl[v, u]); Wt.append(conf[v, u] / max(float(np.median(conf[val])) if val.any() else 1.0, 1e-6)); Fi.append(np.full(len(v), fi))
    if not P:
        return None, dict(status='no samples')
    return (np.vstack(P), np.concatenate(Lb), np.concatenate(Wt), np.concatenate(Fi)), dict(status='ok', n_raw=int(sum(len(p) for p in P)))


def fuse(P, Lb, Wt, Fi):
    ij = np.floor(P[:, :2] / CELL).astype(np.int64)
    order = np.lexsort((ij[:, 1], ij[:, 0])); ij, P, Lb, Wt, Fi = ij[order], P[order], Lb[order], Wt[order], Fi[order]
    br = np.flatnonzero(np.any(np.diff(ij, axis=0) != 0, axis=1)) + 1
    out = []
    for a, b in zip(np.r_[0, br], np.r_[br, len(P)]):
        if b - a < 3 or len(np.unique(Fi[a:b])) < 2:
            continue
        z = P[a:b, 2]; w = Wt[a:b]; o = np.argsort(z); cw = np.cumsum(w[o]); zm = z[o][np.searchsorted(cw, cw[-1] / 2)]
        if np.median(np.abs(z - zm)) > 0.15:
            continue
        lab = np.bincount(Lb[a:b], weights=w, minlength=7).argmax()
        out.append((P[a:b, 0].mean(), P[a:b, 1].mean(), zm, lab))
    return np.array(out) if out else np.zeros((0, 4))


def augment(key, X, lab, frames, log=None):
    """X (N,3) staging LiDAR ground, lab (N,) object labels -> (X', lab') with camera samples appended where LiDAR is sparse."""
    info = dict(enabled=os.environ.get('GS_CAM') == '1')
    if not info['enabled']:
        return X, lab
    try:
        r, st = cam_points(key, frames); info.update(st)
        if r is None:
            return X, lab
        C = fuse(*r); info['cells'] = int(len(C))
        if len(C) == 0:
            return X, lab
        kd = cKDTree(X[:, :2])
        # z alignment against co-located LiDAR ground (per key)
        dz = []
        for c, idx in zip(C, kd.query_ball_point(C[:, :2], 0.75)):
            if len(idx) >= 3:
                dz.append(np.percentile(X[idx, 2], 25) - c[2])
        dz = np.array(dz); info['n_align'] = int(len(dz))
        if len(dz) < 50:
            info['status'] = 'too few align cells'; return X, lab
        off = float(np.median(dz)); mad = float(np.median(np.abs(dz - off))); info.update(dz=round(off, 3), dz_mad=round(mad, 3))
        if abs(off) > 0.5 or mad > 0.15:
            info['status'] = 'alignment rejected'; return X, lab
        C[:, 2] += off
        cnt = np.array([len(i) for i in kd.query_ball_point(C[:, :2], R_SPARSE)])
        keep = cnt < N_SPARSE
        A = C[keep]; info['added'] = int(len(A)); info['added_by_lab'] = {LAB[k]: int((A[:, 3] == k).sum()) for k in LAB}
        if len(A) == 0:
            return X, lab
        X2 = np.vstack([X, A[:, :3]]); lab2 = np.concatenate([lab, np.array([LAB[int(k)] for k in A[:, 3]], dtype=object)])
        info['status'] = 'added'
        return X2, lab2
    except Exception as e:
        info['status'] = 'error ' + repr(e)[:200]; return X, lab
    finally:
        if log is not None:
            log['gs_cam'] = info
        print('[gs_cam]', json.dumps(info))
