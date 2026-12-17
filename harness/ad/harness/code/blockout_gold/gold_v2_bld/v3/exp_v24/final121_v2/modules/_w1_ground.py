"""W1 (FINAL121_v2) shared ground helpers: ground-slab selection, renderer-identical ear clipping, membrane (harmonic) z fields,
lattice re-tiling of a polygon region with per-vertex z.  Generic: no scene ids, no defaults beyond physical continuity."""
import json, math, os, re
import numpy as np

GROUND_CATS = {"terrain", "road", "sidewalk", "ground", "drivable_area", "grass", "carpark", "parking", "path", "walkway", "lane"}
OVERLAY_CATS = {"crosswalk", "ped_crossing", "marking", "curb"}
BLD_CATS = {"building", "wall", "house"}


def is_ground(o):
    return o.get("kind") == "stuff" and "poly" in o and str(o.get("category", "")).lower() in GROUND_CATS and not o.get("height")


def poly3(o):
    return np.asarray(o["poly"], float)


# ---------------------------------------------------------------- renderer-identical ear clipping (gpu_render._earclip)
def earclip(xy):
    """returns (tris, fan_fallback) exactly as common/scripts/gpu_render.py _earclip triangulates a slab cap."""
    n = len(xy)
    if n == 3:
        return [(0, 1, 2)], False
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]
    tris = []; guard = 0; fb = False

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    while len(idx) > 3 and guard < 4 * n * n:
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
            fb = True; tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]; idx = idx[:3]; break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris, fb


# ---------------------------------------------------------------- boundary z: linear along the nearest boundary edge
class BoundaryZ:
    """z at any xy = z of the nearest point on the polygon boundary (linear along that edge)."""

    def __init__(self, P):
        P = np.asarray(P, float); self.A = P; self.B = np.roll(P, -1, 0)

    def __call__(self, xy):
        xy = np.atleast_2d(xy); A, B = self.A[None], self.B[None]
        d = (B - A)[..., :2]; L2 = np.maximum((d ** 2).sum(-1), 1e-12)
        t = np.clip(((xy[:, None, :] - A[..., :2]) * d).sum(-1) / L2, 0, 1)
        Q = A[..., :2] + t[..., None] * d; dist = ((xy[:, None, :] - Q) ** 2).sum(-1)
        k = dist.argmin(1); r = np.arange(len(xy))
        return A[0, k, 2] + t[r, k] * (B[0, k, 2] - A[0, k, 2]), np.sqrt(dist[r, k])


# ---------------------------------------------------------------- membrane solve on a raster
def membrane(known, val, free, iters=None):
    """harmonic interpolation on a 2-D grid: cells with known=True keep val; free cells solve Laplace (4-neighbour, Neumann at the
    grid border / at cells that are neither known nor free).  Sparse direct solve."""
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    H, W = known.shape
    fid = -np.ones((H, W), int); fi = np.flatnonzero(free.ravel()); fid.ravel()[fi] = np.arange(len(fi))
    if not len(fi):
        return val.copy()
    rows, cols, data = [], [], []; b = np.zeros(len(fi))
    ii, jj = np.unravel_index(fi, (H, W))
    deg = np.zeros(len(fi))
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ni, nj = ii + di, jj + dj; ok = (ni >= 0) & (ni < H) & (nj >= 0) & (nj < W)
        ni_, nj_ = np.where(ok, ni, 0), np.where(ok, nj, 0)
        isk = ok & known[ni_, nj_]; isf = ok & free[ni_, nj_]
        deg += isk | isf
        b[isk] += val[ni_[isk], nj_[isk]]
        r = np.flatnonzero(isf); rows += list(r); cols += list(fid[ni_[isf], nj_[isf]]); data += [-1.0] * len(r)
    iso = deg == 0
    deg[iso] = 1.0
    rows += list(range(len(fi))); cols += list(range(len(fi))); data += list(deg)
    A = sp.csr_matrix((data, (rows, cols)), shape=(len(fi), len(fi)))
    # components with no known neighbour anywhere are singular -> tiny regularisation toward the initial value
    A = A + sp.identity(len(fi)) * 1e-6; b = b + 1e-6 * val.ravel()[fi]
    x = sl.spsolve(A.tocsc(), b)
    out = val.copy(); out.ravel()[fi] = x
    return out


def bilinear(Z, x0, y0, res, xy):
    """Z[i, j] sampled at (x0 + j*res, y0 + i*res) (grid nodes)."""
    H, W = Z.shape
    u = (xy[:, 0] - x0) / res; v = (xy[:, 1] - y0) / res
    j0 = np.clip(np.floor(u).astype(int), 0, W - 2); i0 = np.clip(np.floor(v).astype(int), 0, H - 2)
    fu = np.clip(u - j0, 0, 1); fv = np.clip(v - i0, 0, 1)
    return (Z[i0, j0] * (1 - fu) * (1 - fv) + Z[i0, j0 + 1] * fu * (1 - fv) + Z[i0 + 1, j0] * (1 - fu) * fv + Z[i0 + 1, j0 + 1] * fu * fv)


# ---------------------------------------------------------------- lattice tiling of a (multi)polygon
def lattice_pieces(region, cell):
    """region (shapely) cut by the cell x cell lattice -> [(i, j, k, Polygon)] (k = piece number inside the cell) (only simple valid polygonal pieces, area > 1e-3)."""
    from shapely.geometry import box, Polygon, MultiPolygon
    from shapely import STRtree
    import shapely
    out = []
    if region.is_empty:
        return out
    x0, y0, x1, y1 = region.bounds
    I0, J0 = math.floor(y0 / cell), math.floor(x0 / cell); I1, J1 = math.ceil(y1 / cell), math.ceil(x1 / cell)
    shapely.prepare(region)
    for i in range(I0, I1):
        for j in range(J0, J1):
            b = box(j * cell, i * cell, (j + 1) * cell, (i + 1) * cell)
            if not region.intersects(b):
                continue
            if region.contains(b):
                out.append((i, j, 0, b)); continue
            g = region.intersection(b)
            gs = [g] if g.geom_type == "Polygon" else [x for x in getattr(g, "geoms", []) if x.geom_type == "Polygon"]
            for k, q in enumerate(gs):
                q = q.simplify(0.01)
                if q.is_empty or q.area < 1e-3 or q.geom_type != "Polygon":
                    continue
                if len(q.interiors):
                    continue    # a lattice cell holding a hole is impossible for cell <= hole size; skip pathological ones
                out.append((i, j, k, q))
    return out


def ring_xy(q):
    c = np.asarray(q.exterior.coords)[:-1, :2]
    # counter-clockwise (renderer handles both; keep consistent)
    a = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    return c if a > 0 else c[::-1]


def lattice_cells(scene):
    from collections import Counter
    """-> (H, [indices of lattice cells]) ; lattice cell = 4-vertex axis-aligned square terrain slab, side H shared by >= 50 cells,
    corners on multiples of H/2."""
    side = Counter(); cand = []
    for k, o in enumerate(scene["objects"]):
        if not is_ground(o) or o["category"] != "terrain" or len(o["poly"]) != 4 or "w1_tri" in (o.get("provenance") or {}):
            continue
        P = poly3(o)[:, :2]; xs, ys = np.unique(np.round(P[:, 0], 3)), np.unique(np.round(P[:, 1], 3))
        if len(xs) != 2 or len(ys) != 2:
            continue
        s = round(float(xs[1] - xs[0]), 3)
        if abs(s - (ys[1] - ys[0])) > 1e-3 or s <= 0:
            continue
        cand.append((k, s, xs[0], ys[0])); side[s] += 1
    if not side:
        return None, []
    H, n = side.most_common(1)[0]
    if n < 50:
        return None, []
    idx = [k for k, s, x, y in cand if s == H and abs(x / (H / 2) - round(x / (H / 2))) < 1e-3 and abs(y / (H / 2) - round(y / (H / 2))) < 1e-3]
    return H, idx


def top_sampler(objs, res=0.25):
    """top z of the given flat slabs (renderer ear clipping, max over overlaps) at xy; nan where uncovered."""
    import sys as _s
    _s.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks'))
    import gclib as G
    if not objs:
        return lambda xy: np.full(len(np.atleast_2d(xy)), np.nan)
    R = G.Raster({"objects": objs, "frames": []}, res=res, pad=2.0)
    return lambda xy: R.ground_z(np.atleast_2d(xy))


def valid_ring(xy, z):
    """rounded [[x, y, z]] ring, or None when the rounded ring is not a valid polygon of area >= 1e-3 (cut slivers)."""
    from shapely.geometry import Polygon
    pl = [[round(float(a), 4), round(float(b), 4), round(float(c), 4)] for (a, b), c in zip(xy, z)]
    # drop consecutive duplicates / collinear vertices
    P = np.array(pl); keep = []
    n = len(P)
    for i in range(n):
        a, b, c = P[i - 1, :2], P[i, :2], P[(i + 1) % n, :2]
        if np.hypot(*(b - a)) < 1e-4:
            continue
        if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1e-8:
            continue
        keep.append(i)
    if len(keep) < 3:
        return None
    pl = [pl[i] for i in keep]
    g = Polygon([p[:2] for p in pl])
    if not g.is_valid or g.area < 1e-3:
        return None
    return pl


def load(p):
    return json.load(open(p))


def save_guard(outdir):
    os.makedirs(outdir, exist_ok=True)
    if os.path.exists(os.path.join(outdir, "scene.json")):
        raise SystemExit(f"refuse: {outdir}/scene.json exists")
