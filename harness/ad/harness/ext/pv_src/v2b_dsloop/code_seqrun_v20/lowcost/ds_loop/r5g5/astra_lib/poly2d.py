"""astra_lib.poly2d - 2-D polygon and raster-mask helpers without shapely.

Sources: nuscenes_scene-0982 polygon_ops.py (area/clean/halfclip/clip/union_adjacent/ear-clip), nuscenes_scene-0847 geom.py
(contour_polys, subtract_convex), waymo_11392.. build_ground.py / waymo_13619.. refine_ground.py (raster outlines at
0.1-0.2 m with cv2.fillPoly + MORPH_CLOSE + small-hole fill + approxPolyDP)."""
import numpy as np
import cv2
from scipy import ndimage


def area(p):
    """Signed area (CCW > 0) of an (N,2+) polygon."""
    p = np.asarray(p, float)
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)))


def clean(p, eps=1e-7):
    """Drop repeated and collinear vertices (polygon_ops.clean, nuscenes_scene-0982)."""
    p = np.asarray(p, float)
    out = []
    for a in p:
        if not out or np.linalg.norm(a[:2] - out[-1][:2]) > eps:
            out.append(a)
    p = np.array(out)
    if len(p) > 2 and np.linalg.norm(p[0, :2] - p[-1, :2]) < eps:
        p = p[:-1]
    changed = True
    while changed and len(p) > 3:
        changed = False
        for i in range(len(p)):
            a, b, c = p[(i - 1) % len(p), :2], p[i, :2], p[(i + 1) % len(p), :2]
            if abs(np.cross(b - a, c - b)) < 1e-9:
                p = np.delete(p, i, axis=0); changed = True; break
    return p


def contains(poly, pts):
    """Vectorised even-odd point-in-polygon test: poly (M,2+), pts (N,2) -> bool (N,)."""
    poly = np.asarray(poly, float)[:, :2]
    pts = np.atleast_2d(np.asarray(pts, float))[:, :2]
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    xa, ya = poly[:, 0], poly[:, 1]
    xb, yb = np.roll(xa, -1), np.roll(ya, -1)
    for i in range(len(poly)):
        c = ((ya[i] > y) != (yb[i] > y))
        if not c.any():
            continue
        xi = xa[i] + (y[c] - ya[i]) * (xb[i] - xa[i]) / (yb[i] - ya[i] + 1e-300)
        inside[c] ^= x[c] < xi
    return inside


def halfclip(p, n, b, positive=True):
    """Keep the part of polygon p with n.x >= b (positive) or <= b.  Source: polygon_ops.halfclip (nuscenes_scene-0982)."""
    p = np.asarray(p, float)
    out = []
    for a, c in zip(p, np.roll(p, -1, axis=0)):
        da = float(np.dot(n, a[:2]) - b); dc = float(np.dot(n, c[:2]) - b)
        if not positive:
            da, dc = -da, -dc
        ina, inc = da >= -1e-9, dc >= -1e-9
        if ina:
            out.append(a)
        if ina != inc:
            out.append(a + (c - a) * da / (da - dc))
    return clean(np.array(out)) if len(out) > 2 else np.empty((0, p.shape[1] if p.ndim == 2 else 2))


def clip_convex(p, clipper):
    """Sutherland-Hodgman clip of p by a CONVEX polygon.  Source: polygon_ops.clip (nuscenes_scene-0982)."""
    c = np.asarray(clipper, float)[:, :2]
    if area(c) < 0:
        c = c[::-1]
    for a, b in zip(c, np.roll(c, -1, axis=0)):
        if len(p) < 3:
            return np.empty((0, 2))
        d = b - a
        n = np.array([-d[1], d[0]])
        p = halfclip(p, n, float(n @ a), True)
    return p


def triangulate(poly):
    """Ear-clipping triangulation of a simple polygon -> list of (3,D) arrays.  Source: polygon_ops.triangulate / geom.earclip."""
    p = clean(poly)
    if area(p) < 0:
        p = p[::-1]
    ids = list(range(len(p))); tris = []; count = 0
    while len(ids) > 3 and count < len(p) ** 2:
        count += 1; found = False
        for j, k in enumerate(ids):
            a, b, c = p[ids[j - 1], :2], p[k, :2], p[ids[(j + 1) % len(ids)], :2]
            if np.cross(b - a, c - b) <= 1e-9:
                continue
            others = p[[v for v in ids if v not in (ids[j - 1], k, ids[(j + 1) % len(ids)])], :2]
            if len(others):
                ins = (np.cross(b - a, others - a) > 1e-8) & (np.cross(c - b, others - b) > 1e-8) & (np.cross(a - c, others - c) > 1e-8)
                if ins.any():
                    continue
            tris.append(p[[ids[j - 1], k, ids[(j + 1) % len(ids)]]]); ids.pop(j); found = True; break
        if not found:
            break
    if len(ids) == 3:
        tris.append(p[ids])
    return tris


def segment_runs_outside(a, b, inside_fn, step=0.25, min_len=0.65):
    """Split segment a->b into runs whose samples are NOT inside_fn(xy) (e.g. a road mask) -> list of (a', b').
    Used to cut facade footprints that would overlap the carriageway (waymo_11017.. refine_buildings.py did
    Polygon(xy).difference(road) - this is the shapely-free equivalent for thin footprints)."""
    a = np.asarray(a, float)[:2]; b = np.asarray(b, float)[:2]
    L = np.linalg.norm(b - a)
    n = max(2, int(np.ceil(L / step)) + 1)
    t = np.linspace(0, 1, n)
    q = a[None] + t[:, None] * (b - a)[None]
    bad = np.asarray(inside_fn(q), bool)
    runs = []; s = None
    for i in range(n):
        if not bad[i] and s is None:
            s = i
        if (bad[i] or i == n - 1) and s is not None:
            e = i if not bad[i] else i - 1
            if (t[e] - t[s]) * L >= min_len:
                runs.append((q[s], q[e]))
            s = None
    return runs


# ------------------------------------------------------------------ raster grid
class Grid:
    """Metric raster covering a bbox: origin (x0,y0), res (m/px), shape (rows, cols).  Row = y, col = x.
    Source: the 0.1-0.2 m outline rasters in waymo_11392.. build_ground.py / nuscenes_scene-0982 build_scene.py."""

    def __init__(self, lo, hi, res=0.2):
        self.res = float(res)
        self.lo = np.floor(np.asarray(lo, float)[:2] / res) * res
        hi = np.asarray(hi, float)[:2]
        self.shape = (int(np.ceil((hi[1] - self.lo[1]) / res)) + 1, int(np.ceil((hi[0] - self.lo[0]) / res)) + 1)

    def pix(self, xy):
        """xy -> integer (col,row) pixel coords (unclipped)."""
        return np.round((np.atleast_2d(np.asarray(xy, float))[:, :2] - self.lo) / self.res).astype(np.int32)

    def xy(self, colrow):
        return np.asarray(colrow, float) * self.res + self.lo

    def zeros(self):
        return np.zeros(self.shape, np.uint8)

    def rasterize(self, polys, m=None, value=1):
        """Fill polygons (list of (N,2+)) into a uint8 mask."""
        m = self.zeros() if m is None else m
        pp = [self.pix(np.asarray(p)[:, :2]) for p in polys if len(p) >= 3]
        if pp:
            cv2.fillPoly(m, pp, value)
        return m

    def sample(self, m, xy):
        """Mask value at xy (0 outside the grid)."""
        ij = self.pix(xy)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < self.shape[0])
        out = np.zeros(len(ij), m.dtype)
        out[ok] = m[ij[ok, 1], ij[ok, 0]]
        return out

    def close(self, m, r_m):
        """Morphological closing with a disc of radius r_m metres (closes slits between map polygons)."""
        if r_m <= 0:
            return m
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(r_m / self.res)) + 1,) * 2)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    def dilate(self, m, r_m):
        if r_m <= 0:
            return m
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(r_m / self.res)) + 1,) * 2)
        return cv2.dilate(m, k)

    def erode(self, m, r_m):
        if r_m <= 0:
            return m
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(r_m / self.res)) + 1,) * 2)
        return cv2.erode(m, k)

    def fill_holes(self, m, max_area_m2):
        """Fill holes smaller than max_area_m2 (scan holes under parked cars), keep larger islands.
        Source: waymo_11392.. build_ground.py (ndimage.label of 1-road, size<5000 px)."""
        lab, n = ndimage.label(1 - m)
        if n == 0:
            return m
        sz = np.bincount(lab.ravel())
        border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        small = np.where(sz * self.res ** 2 < max_area_m2)[0]
        small = np.setdiff1d(small, np.r_[0, border])
        out = m.copy()
        out[np.isin(lab, small)] = 1
        return out

    def drop_small(self, m, min_area_m2):
        lab, n = ndimage.label(m)
        if n == 0:
            return m
        sz = np.bincount(lab.ravel())
        keep = np.where(sz * self.res ** 2 >= min_area_m2)[0]
        keep = keep[keep > 0]
        return np.isin(lab, keep).astype(np.uint8)

    def contours(self, m, tol=0.25, min_area_m2=1.0):
        """All boundary loops (outer + holes) of a mask, simplified with approxPolyDP(tol m) -> list of (N,2) world xy.
        Source: contours() waymo_11392.. build_ground.py; contour_polys() nuscenes_scene-0847 geom.py."""
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cs:
            if cv2.contourArea(c) * self.res ** 2 < min_area_m2:
                continue
            c = cv2.approxPolyDP(c, tol / self.res, True)[:, 0, :]
            if len(c) > 2:
                out.append(self.xy(c))
        return out

    def outer_polys(self, m, tol=0.25, min_area_m2=1.0):
        """Outer boundaries only (RETR_EXTERNAL) -> list of CCW polygons."""
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cs:
            if cv2.contourArea(c) * self.res ** 2 < min_area_m2:
                continue
            p = self.xy(cv2.approxPolyDP(c, tol / self.res, True)[:, 0, :])
            if len(p) > 2:
                out.append(p if area(p) > 0 else p[::-1])
        return out

    def dist_to(self, m):
        """Distance (m) from every pixel to the nearest pixel of mask m, plus index arrays of that nearest pixel."""
        d, inds = ndimage.distance_transform_edt(1 - m.astype(np.uint8), return_indices=True)
        return d * self.res, inds
