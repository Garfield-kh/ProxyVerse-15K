"""Shared instance re-split: used by L3 (oversize-for-class pieces, W227 at the source) and by p1_regen.py (W225 / W227 / W228 fixes).
split_pieces(vs, xyz): top-view footprint split (min-area-rect frame, peel the largest inscribed rectangles while the fill < 0.85) and then a
height-profile split of each footprint piece (10 cm columns, tops within 25 cm and touching = one piece: counter run vs tall column).
fit_job(eid, pv, ...): the instance mesh triangles of the voxel set pv -> (eid, Vo, Fo, T, mp, dec) job for objects_video.work (L3 template fitter)."""
import numpy as np
from p1_l1 import footprint_split, mar_frame


def top_split(pv, xyz, cell=0.10, dz=0.25, min_n=8):
    X = xyz[pv].astype(float); ij = np.floor((X[:, :2] - X[:, :2].min(0)) / cell).astype(int); key = ij[:, 0] * 100000 + ij[:, 1]
    uk, inv = np.unique(key, return_inverse=True); top = np.array([np.percentile(X[inv == i, 2], 95) for i in range(len(uk))])
    cij = np.c_[uk // 100000, uk % 100000]; pos = {tuple(c): i for i, c in enumerate(cij)}; comp = -np.ones(len(uk), int); nc = 0
    for i in np.argsort(-top):
        if comp[i] >= 0: continue
        comp[i] = nc; st = [i]
        while st:
            a = st.pop()
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    j = pos.get((cij[a, 0] + da, cij[a, 1] + db))
                    if j is not None and comp[j] < 0 and abs(top[j] - top[a]) < dz: comp[j] = nc; st.append(j)
        nc += 1
    lab = comp[inv]; out = [pv[lab == c] for c in range(nc) if (lab == c).sum() >= min_n]
    return out if out else [pv]


def split_pieces(vs, xyz, min_fill=0.85):
    if len(vs) < 8: return []
    lab = footprint_split(xyz[vs].astype(float), min_fill=min_fill)
    pieces = []
    for k in range(lab.max() + 1):
        pieces += top_split(vs[lab == k], xyz)
    return [p for p in pieces if len(p) >= 8]


def fit_job(eid, pv, V, F, tri, tvox, mp, dec, nmax=20000):
    Fi = F[tri[np.isin(tvox, pv)]]
    if not len(Fi): return None
    u_, inv = np.unique(Fi.ravel(), return_inverse=True); Vo = V[u_]; Fo = inv.reshape(-1, 3)
    if len(Fo) > nmax: Fo = Fo[np.random.default_rng(0).choice(len(Fo), nmax, replace=False)]
    ax = mar_frame(Vo[:, :2] - Vo[:, :2].mean(0))[:, 0]; yaw = np.arctan2(ax[1], ax[0])
    T = np.eye(4); T[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]; T[:3, 3] = Vo.mean(0)
    return (eid, Vo, Fo, T, mp, dec)


def cut_to_cap(pv, xyz, cap, res=0.05, margin=0.25, depth=0):
    """an instance piece that the footprint / height split cannot separate but is still larger than its class cap (gold maximum: long, short,
    height): cut it where the scan has the LEAST material (minimum point count of 5 cm slabs, >= 25 cm from either end; e.g. the gap between two
    facing desk rows), along the first axis over the cap (top-view long side, short side, then height), recursively.  No fixed module size."""
    if len(pv) < 16 or depth > 6: return [pv]
    X = xyz[pv].astype(float); E = mar_frame(X[:, :2] - X[:, :2].mean(0)); q = np.c_[(X[:, :2] - X[:, :2].mean(0)) @ E, X[:, 2]]
    ext = q.max(0) - q.min(0)
    if ext[1] > ext[0]: q[:, [0, 1]] = q[:, [1, 0]]; ext = ext[[1, 0, 2]]
    ax = next((a for a in range(3) if ext[a] > cap[a] + 1e-6), None)
    if ax is None: return [pv]
    t = q[:, ax] - q[:, ax].min(); nb = int(np.ceil(ext[ax] / res)); h = np.bincount(np.minimum((t / res).astype(int), nb - 1), minlength=nb)
    m = int(np.ceil(margin / res))
    if nb - 2 * m < 1: return [pv]
    b = m + int(np.argmin(h[m:nb - m])); cut = (b + 0.5) * res
    A, B = pv[t < cut], pv[t >= cut]
    if len(A) < 8 or len(B) < 8: return [pv]
    return cut_to_cap(A, xyz, cap, res, margin, depth + 1) + cut_to_cap(B, xyz, cap, res, margin, depth + 1)
