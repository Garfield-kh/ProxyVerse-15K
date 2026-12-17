"""Mesh measurement tools: surface sampling, solid voxelization, slice connected components, volume IoU, chamfer distance, template primitive voxelization.
All computed in object local frame (Z up, meters)."""
import numpy as np
from scipy import ndimage as ndi


def tri_areas(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def sample_surface(V, F, n, seed=0):
    a = tri_areas(V, F)
    if a.sum() <= 0:
        return V.copy()
    rng = np.random.default_rng(seed)
    i = rng.choice(len(F), n, p=a / a.sum()); r = rng.random((n, 2))
    m = r.sum(1) > 1; r[m] = 1 - r[m]
    A, B, C = V[F[i, 0]], V[F[i, 1]], V[F[i, 2]]
    return A + r[:, :1] * (B - A) + r[:, 1:] * (C - A)


def dense_surface(V, F, pitch, seed=0, cap=3_000_000):
    """Sufficiently dense surface points (about 6 points per voxel) to keep the voxelized surface connected."""
    n = int(min(cap, max(20000, 6 * tri_areas(V, F).sum() / (pitch * pitch))))
    return np.concatenate([sample_surface(V, F, n, seed), V])


class Grid:
    def __init__(self, lo, hi, pitch, pad=2):
        self.pitch = float(pitch); self.lo = np.asarray(lo, float) - pad * pitch
        self.shape = tuple(np.ceil((np.asarray(hi, float) + pad * pitch - self.lo) / pitch).astype(int) + 1)

    def idx(self, X):
        return np.clip(np.floor((X - self.lo) / self.pitch).astype(int), 0, np.array(self.shape) - 1)

    def centers(self):
        g = [self.lo[k] + (np.arange(self.shape[k]) + 0.5) * self.pitch for k in range(3)]
        return np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)


def pick_pitch(size):
    return float(np.clip(max(size) / 90.0, 0.004, 0.02))


def voxelize_solid(V, F, grid):
    """Surface voxels + 1 closing -> shell; interior = voxels blocked by the shell in all six axis directions (robust to small holes common in generated assets,
    open cavities such as cup interiors and under-table space are not filled). Then use fill_holes for truly closed cavities."""
    X = dense_surface(V, F, grid.pitch)
    occ = np.zeros(grid.shape, bool); i = grid.idx(X); occ[i[:, 0], i[:, 1], i[:, 2]] = True
    shell = occ.copy()
    occ = ndi.binary_closing(occ, iterations=1) | shell
    blocked = np.ones(grid.shape, bool)
    for ax in range(3):
        a = np.maximum.accumulate(occ, axis=ax)
        b = np.flip(np.maximum.accumulate(np.flip(occ, ax), axis=ax), ax)
        blocked &= a & b
    occ = ndi.binary_fill_holes(occ | blocked)
    return occ, shell


def prims_occupancy(prims, grid, inside_fn):
    C = grid.centers(); occ = np.zeros(len(C), bool)
    for p in prims:
        occ |= inside_fn(p, C)
    return occ.reshape(grid.shape)


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def chamfer(Xa, Xb, cap=20000, seed=0):
    """Symmetric mean chamfer distance (meters) and p95 of one-way distance; cKDTree."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    if len(Xa) > cap:
        Xa = Xa[rng.choice(len(Xa), cap, replace=False)]
    if len(Xb) > cap:
        Xb = Xb[rng.choice(len(Xb), cap, replace=False)]
    da = cKDTree(Xb).query(Xa)[0]; db = cKDTree(Xa).query(Xb)[0]
    return dict(chamfer=float(0.5 * (da.mean() + db.mean())), gt_to_blk_p95=float(np.percentile(da, 95)),
                blk_to_gt_p95=float(np.percentile(db, 95)))


# ---------------------------------------------------------------- slicing
def band_mask2d(occ, k0, k1):
    """Top-down occupancy of z layers [k0, k1) (true if any layer is occupied)."""
    return occ[:, :, k0:k1].any(2)


def components2d(m, min_cells=1):
    lab, n = ndi.label(m)
    out = []
    for k in range(1, n + 1):
        w = np.argwhere(lab == k)
        if len(w) >= min_cells:
            out.append(dict(cells=len(w), lo=w.min(0), hi=w.max(0) + 1, mask=lab == k))
    return out


def layer_profile(occ):
    """Per z layer: occupied cell count, xy bounding box."""
    prof = []
    for k in range(occ.shape[2]):
        w = np.argwhere(occ[:, :, k])
        prof.append(None if not len(w) else dict(n=len(w), lo=w.min(0), hi=w.max(0) + 1))
    return prof


def box_from_cells(grid, lo3, hi3):
    """Cell range [lo3, hi3) -> (center, size) (local coordinates)."""
    lo = grid.lo + np.asarray(lo3) * grid.pitch; hi = grid.lo + np.asarray(hi3) * grid.pitch
    return (lo + hi) / 2, hi - lo


def occ_bbox(occ):
    w = np.argwhere(occ)
    return (w.min(0), w.max(0) + 1) if len(w) else (None, None)
