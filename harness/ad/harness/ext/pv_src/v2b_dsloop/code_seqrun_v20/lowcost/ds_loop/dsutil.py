"""dsutil.py (r5): small helpers for the sandbox (no sklearn there). Copied into the scene work dir by the r5 harness.
  dbscan(X, eps, min_pts)  -> labels (int array, -1 = noise); X = (N, 2) or (N, 3); scipy cKDTree, O(N * neighbours)
  iter_geoms(g)            -> yields the parts of any shapely geometry (single or Multi* / GeometryCollection); skips empty
  load_points(work='.')    -> dict of the point layers that exist (P, lidar_seg, ground, static_xyz, static_sem, static_rgb, seg_classes)
  describe(work='.')       -> prints that dict's shapes and the class names
"""
import os
import numpy as np


def dbscan(X, eps, min_pts=5):
    from scipy.spatial import cKDTree
    X = np.asarray(X, float)
    n = len(X); lab = np.full(n, -1, int)
    if n == 0:
        return lab
    T = cKDTree(X); nb = T.query_ball_point(X, eps)
    core = np.array([len(v) >= min_pts for v in nb])
    c = 0
    for i in range(n):
        if lab[i] != -1 or not core[i]:
            continue
        lab[i] = c; stack = [i]
        while stack:
            j = stack.pop()
            if not core[j]:
                continue
            for k in nb[j]:
                if lab[k] == -1:
                    lab[k] = c
                    if core[k]:
                        stack.append(k)
        c += 1
    return lab


def iter_geoms(g):
    if g is None or getattr(g, "is_empty", True):
        return
    if hasattr(g, "geoms"):
        for h in g.geoms:
            yield from iter_geoms(h)
    else:
        yield g


def load_points(work="."):
    out = {}
    def _ld(p):
        p = os.path.join(work, p)
        return np.load(p, allow_pickle=False) if os.path.exists(p) else None
    d = _ld("points.npz")
    if d is not None and "P" in d.files:
        out["P"] = d["P"]
    d = _ld("newlabels/points.npz")
    if d is not None:
        if "lidar_seg" in d.files:
            out["lidar_seg"] = d["lidar_seg"]
        if "P" not in out and "P" in d.files:
            out["P"] = d["P"]
    d = _ld("ad_ref/ground.npz")
    if d is not None and "G" in d.files:
        out["ground"] = d["G"]
    d = _ld("newlabels/points_static_sem.npz")
    if d is not None:
        for k, n in (("xyz", "static_xyz"), ("sem", "static_sem"), ("rgb", "static_rgb"), ("weight", "static_weight"), ("seg_classes", "seg_classes")):
            if k in d.files:
                out[n] = d[k]
    return out


def describe(work="."):
    L = load_points(work)
    for k, v in L.items():
        print(k, getattr(v, "shape", None), v.dtype if hasattr(v, "dtype") else "")
    if "seg_classes" in L:
        print("static_sem classes:", list(L["seg_classes"]))
    if "lidar_seg" in L:
        u, c = np.unique(L["lidar_seg"], return_counts=True)
        print("lidar_seg ids / counts:", dict(zip(u.tolist(), c.tolist())), "(class names: see newlabels/SOURCES.md / FORMAT.md)")
    return L
