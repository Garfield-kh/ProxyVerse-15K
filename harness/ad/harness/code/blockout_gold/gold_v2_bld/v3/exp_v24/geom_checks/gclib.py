"""geom_checks shared geometry helpers (exp_v24/geom_checks).
Primitive = dict(shape in box|cyl|ell|prism, c, s, R) or prism dict(poly, up, down). Pure numpy + shapely."""
import json, math
import numpy as np

GROUND_FLAT_H = 0.3          # poly with height < 0.3 renders as a flat ground slab (gpu_render 'flat')
DRIVE_CATS = {"road", "crosswalk", "marking", "drivable_area", "lane", "parking", "carpark", "ped_crossing"}
BLD_CATS = {"building", "house"}
SKIP_KINDS = {"dynamic", "human"}
MOBILE = {"car", "truck", "bus", "trailer", "van", "vehicle", "motorcycle", "bicycle", "construction_vehicle", "emergency_vehicle",
          "person", "pedestrian", "rider", "human", "vehicle.car", "animal"}
# allowed inside the carriageway (NAVSIM/nuPlan: only vehicles and poles are legit in lanes; cones/barriers = works zones)
ROAD_OK = MOBILE | {"pole", "street lamp", "street light", "lamp", "traffic light", "traffic_light", "sign", "traffic sign", "cone", "traffic_cone",
                    "barrier", "bollard", "post", "hydrant", "manhole", "speed bump", "speed_bump", "column", "pillar"}


def cat(o):
    return str(o.get("category", "")).lower()


def is_flat_poly(o):
    return "poly" in o and float(o.get("height") or 0.0) < GROUND_FLAT_H


def prims_of(o, static_only=True):
    """renderable solid primitives of an object (not flat ground slabs)."""
    if static_only and str(o.get("kind", "")).lower() in SKIP_KINDS:
        return []
    out = []
    if "poly" in o:
        up = float(o.get("height") or 0.0)
        if up < GROUND_FLAT_H:
            return []
        down = float(o.get("thickness", 0.02 if not up else 0.0) or 0.0)
        P = np.asarray(o["poly"], float)
        if P.ndim != 2 or len(P) < 3:
            return []
        if P.shape[1] == 2:
            P = np.c_[P, np.zeros(len(P))]
        if len(P) > 3 and np.allclose(P[0], P[-1]):
            P = P[:-1]
        out.append(dict(shape="prism", poly=P[:, :3], up=up, down=down, name=str(o.get("id")), role="body"))
        return out
    parts = o.get("parts") or []
    if parts:
        for i, p in enumerate(parts):
            if "center" not in p or "size" not in p:
                continue
            out.append(dict(shape=p.get("shape", "box"), c=np.asarray(p["center"], float), s=np.abs(np.asarray(p["size"], float)),
                            R=np.asarray(p.get("R", np.eye(3)), float), name=p.get("name", f"p{i}"), role=p.get("role", "body"),
                            sub=p.get("sub"), prov=p.get("provenance")))
        return out
    bx = [b for b in (o.get("boxes") or []) if b.get("frame", -1) == -1] or (o.get("boxes") or [])[:1]
    for b in bx:
        out.append(dict(shape="box", c=np.asarray(b["center"], float), s=np.abs(np.asarray(b["size"], float)), R=np.asarray(b.get("R", np.eye(3)), float),
                        name="box", role="body"))
    return out


_UB = np.array([[x, y, z] for z in (-.5, .5) for y in (-.5, .5) for x in (-.5, .5)])   # unit box corners


def box_corners(p):
    return (p["R"] @ (_UB * p["s"]).T).T + p["c"]


def prim_vertices(p, n=16):
    """world vertices approximating the primitive hull."""
    if p["shape"] == "prism":
        P = p["poly"]
        return np.concatenate([P + [0, 0, p["up"]], P - [0, 0, p["down"]]])
    if p["shape"] == "box":
        return box_corners(p)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    if p["shape"] == "cyl":
        L = np.concatenate([np.c_[0.5 * np.cos(a), 0.5 * np.sin(a), np.full(n, z)] for z in (-.5, .5)])
    else:  # ell: rings
        L = []
        for el in np.linspace(-np.pi / 2, np.pi / 2, 7):
            L.append(np.c_[0.5 * np.cos(el) * np.cos(a), 0.5 * np.cos(el) * np.sin(a), np.full(n, 0.5 * np.sin(el))])
        L = np.concatenate(L)
    return (p["R"] @ (L * p["s"]).T).T + p["c"]


def prim_zrange(p):
    V = prim_vertices(p)
    return float(V[:, 2].min()), float(V[:, 2].max())


def footprint(p):
    """shapely polygon (xy) of the primitive's vertical projection."""
    from shapely.geometry import Polygon, MultiPoint
    if p["shape"] == "prism":
        g = Polygon(p["poly"][:, :2])
        if not g.is_valid:
            g = g.buffer(0)
        return g
    V = prim_vertices(p)
    return MultiPoint(V[:, :2]).convex_hull


def upright(p, tol=0.98):
    if p["shape"] == "prism":
        return True
    return abs(p["R"][2, 2]) >= tol


# ---------------------------------------------------------------- contact tests
def _obb_from(p, inflate=0.0):
    """(c, axes 3x3 cols, half extents) for box/cyl (cyl approximated by its box); ell handled by sampling."""
    if p["shape"] == "prism":
        V = prim_vertices(p)
        lo, hi = V.min(0), V.max(0)
        return (lo + hi) / 2, np.eye(3), (hi - lo) / 2 + inflate
    return p["c"], p["R"], p["s"] / 2 + inflate


def obb_overlap(a, b, inflate=0.0):
    """separating-axis test of two OBBs (each inflated by `inflate`)."""
    ca, Ra, ea = _obb_from(a, inflate / 2)
    cb, Rb, eb = _obb_from(b, inflate / 2)
    t = cb - ca
    axes = [Ra[:, i] for i in range(3)] + [Rb[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            c = np.cross(Ra[:, i], Rb[:, j])
            if np.linalg.norm(c) > 1e-6:
                axes.append(c / np.linalg.norm(c))
    for L in axes:
        ra = np.sum(ea * np.abs(Ra.T @ L)); rb = np.sum(eb * np.abs(Rb.T @ L))
        if abs(t @ L) > ra + rb:
            return False
    return True


def surface_samples(p, spacing=0.05, cap=3000):
    """points on the primitive surface (for ell / cyl contact tests)."""
    s = p["s"] if p["shape"] != "prism" else None
    if p["shape"] == "prism":
        return prim_vertices(p)
    area = 2 * (s[0] * s[1] + s[1] * s[2] + s[0] * s[2])
    n = int(min(cap, max(200, area / spacing ** 2)))
    rng = np.random.default_rng(0)
    if p["shape"] == "ell":
        v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True); L = 0.5 * v
    elif p["shape"] == "cyl":
        a = rng.uniform(0, 2 * np.pi, n); z = rng.uniform(-.5, .5, n)
        L = np.c_[0.5 * np.cos(a), 0.5 * np.sin(a), z]
        k = max(20, n // 6); r = 0.5 * np.sqrt(rng.uniform(0, 1, 2 * k)); a2 = rng.uniform(0, 2 * np.pi, 2 * k)
        L = np.concatenate([L, np.c_[r * np.cos(a2), r * np.sin(a2), np.r_[np.full(k, -.5), np.full(k, .5)]]])
    else:
        f = rng.integers(0, 3, n); sg = rng.choice([-.5, .5], n); L = rng.uniform(-.5, .5, (n, 3)); L[np.arange(n), f] = sg
        L = np.concatenate([L, _UB])
    return (p["R"] @ (L * s).T).T + p["c"]


def inside(p, X, tol=0.0):
    """bool mask: points X (n,3) within primitive p inflated by tol (approximate for ell/cyl)."""
    if p["shape"] == "prism":
        from shapely import contains_xy
        from shapely.geometry import Polygon
        P = p["poly"]; g = Polygon(P[:, :2]).buffer(tol)
        zlo = P[:, 2].min() - p["down"] - tol; zhi = P[:, 2].max() + p["up"] + tol
        m = (X[:, 2] >= zlo) & (X[:, 2] <= zhi)
        if m.any():
            m[m] = contains_xy(g, X[m, 0], X[m, 1])
        return m
    L = (X - p["c"]) @ p["R"]
    h = p["s"] / 2
    if p["shape"] == "box":
        return np.all(np.abs(L) <= h + tol, axis=1)
    if p["shape"] == "cyl":
        rr = np.sqrt((L[:, 0] / max(h[0] + tol, 1e-6)) ** 2 + (L[:, 1] / max(h[1] + tol, 1e-6)) ** 2)
        return (rr <= 1.0) & (np.abs(L[:, 2]) <= h[2] + tol)
    q = np.sum((L / np.maximum(h + tol, 1e-6)) ** 2, axis=1)
    return q <= 1.0


def contact(a, b, tol=0.01):
    """True if primitives a, b touch / overlap within tol."""
    if not obb_overlap(a, b, inflate=2 * tol + (0.0 if (a["shape"] in ("box", "prism") and b["shape"] in ("box", "prism")) else 0.0)):
        return False
    if a["shape"] in ("box", "prism") and b["shape"] in ("box", "prism"):
        return True
    # curved: sample both ways
    if inside(b, surface_samples(a), tol).any():
        return True
    if inside(a, surface_samples(b), tol).any():
        return True
    return False


# ---------------------------------------------------------------- polygon triangulation (same ear clip as gpu_render)
def earclip(xy):
    n = len(xy)
    if n == 3:
        return [(0, 1, 2)]
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]
    tris = []; guard = 0
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1; m = len(idx); ok = False
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = xy[i0], xy[i1], xy[i2]
            if cross(a, b, c) <= 1e-12:
                continue
            ins = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                q = xy[j]
                if cross(a, b, q) >= 0 and cross(b, c, q) >= 0 and cross(c, a, q) >= 0:
                    ins = True; break
            if ins:
                continue
            tris.append((i0, i1, i2)); idx.pop(k); ok = True; break
        if not ok:
            tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]; idx = idx[:3]; break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


class Raster:
    """BEV raster: ground top z (max over flat slabs), coverage mask, drivable mask."""
    def __init__(self, sc, res=0.25, pad=10.0, extra_xy=None):
        self.res = res
        polys = [o for o in sc["objects"] if is_flat_poly(o)]
        pts = [np.asarray(o["poly"], float)[:, :2] for o in polys if len(o["poly"]) >= 3]
        cams = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in sc.get("frames", []) if "c2w" in f]) if sc.get("frames") else np.zeros((0, 3))
        allp = np.concatenate(pts + ([cams[:, :2]] if len(cams) else []) + ([extra_xy] if extra_xy is not None and len(extra_xy) else []))
        lo = allp.min(0) - pad; hi = allp.max(0) + pad
        self.x0, self.y0 = lo
        self.W = int(math.ceil((hi[0] - lo[0]) / res)); self.H = int(math.ceil((hi[1] - lo[1]) / res))
        self.z = np.full((self.H, self.W), -np.inf, np.float32)
        self.cov = np.zeros((self.H, self.W), bool)
        self.drv = np.zeros((self.H, self.W), bool)
        for o in polys:
            P = np.asarray(o["poly"], float)
            if len(P) < 3:
                continue
            if P.shape[1] == 2:
                P = np.c_[P, np.zeros(len(P))]
            ztop = P[:, 2] + float(o.get("height") or 0.0)
            drive = cat(o) in DRIVE_CATS
            for t in earclip(P[:, :2]):
                self._tri(P[list(t), :2], ztop[list(t)], drive)
        self.cams = cams

    def ij(self, xy):
        xy = np.atleast_2d(xy)
        j = np.floor((xy[:, 0] - self.x0) / self.res).astype(int); i = np.floor((xy[:, 1] - self.y0) / self.res).astype(int)
        return i, j

    def valid(self, i, j):
        return (i >= 0) & (i < self.H) & (j >= 0) & (j < self.W)

    def _tri(self, T, zt, drive):
        r = self.res
        jx = (T[:, 0] - self.x0) / r - 0.5; iy = (T[:, 1] - self.y0) / r - 0.5
        j0 = max(0, int(math.floor(jx.min()))); j1 = min(self.W - 1, int(math.ceil(jx.max())))
        i0 = max(0, int(math.floor(iy.min()))); i1 = min(self.H - 1, int(math.ceil(iy.max())))
        if j1 < j0 or i1 < i0:
            return
        J, I = np.meshgrid(np.arange(j0, j1 + 1), np.arange(i0, i1 + 1))
        (xa, ya), (xb, yb), (xc, yc) = zip(jx, iy)
        d = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        if abs(d) < 1e-12:
            return
        l1 = ((yb - yc) * (J - xc) + (xc - xb) * (I - yc)) / d
        l2 = ((yc - ya) * (J - xc) + (xa - xc) * (I - yc)) / d
        l3 = 1 - l1 - l2
        e = -1e-6
        m = (l1 >= e) & (l2 >= e) & (l3 >= e)
        if not m.any():
            return
        zz = l1 * zt[0] + l2 * zt[1] + l3 * zt[2]
        Ii, Jj = I[m], J[m]
        self.z[Ii, Jj] = np.maximum(self.z[Ii, Jj], zz[m])
        self.cov[Ii, Jj] = True
        if drive:
            self.drv[Ii, Jj] = True

    def ground_z(self, xy, r_search=1.0):
        """ground top z under points (nan if uncovered); falls back to max in a small window."""
        i, j = self.ij(xy)
        v = self.valid(i, j)
        out = np.full(len(i), np.nan)
        out[v] = self.z[i[v], j[v]]
        out[~np.isfinite(out)] = np.nan
        return out

    def rasterize_poly(self, g):
        """bool mask of a shapely (multi)polygon."""
        import cv2
        m = np.zeros((self.H, self.W), np.uint8)
        geoms = getattr(g, "geoms", [g])
        for gg in geoms:
            if gg.is_empty or gg.geom_type != "Polygon":
                continue
            ext = np.asarray(gg.exterior.coords)[:, :2]
            pi = np.c_[(ext[:, 0] - self.x0) / self.res, (ext[:, 1] - self.y0) / self.res]
            cv2.fillPoly(m, [np.round(pi * 4).astype(np.int32)], 1, shift=2)
            for h in gg.interiors:
                hh = np.asarray(h.coords)[:, :2]
                ph = np.c_[(hh[:, 0] - self.x0) / self.res, (hh[:, 1] - self.y0) / self.res]
                cv2.fillPoly(m, [np.round(ph * 4).astype(np.int32)], 0, shift=2)
        return m.astype(bool)


def load(p):
    return json.load(open(p))
