"""Structure layer: shared geometry, schema, metrics and rendering.

CPU only, no learned models. All coordinates: world Z up, metres.
Geometry conventions used in structure.json:
  plane: n.x + d = 0, n unit, n points to the observed side (room interior / sensor side).
  frame: origin o, axes u, v, w(=n); a world point p maps to (u,v) = ((p-o).u, (p-o).v).
  extruded_polygon: outer ring + holes in (u,v) [m]; extrusion along -w (into the wall body) by
  `thickness` (null = not measured; renderer decides, flagged in missing.thickness).
"""
import json, math, os
import numpy as np
import cv2

CELL = 0.05          # raster cell for polygonisation [m]
PLANE_THR = 0.03     # RANSAC inlier threshold [m]
MIN_AREA = 0.30      # minimum observed area of a structure surface [m^2]
CLOSE_M = 0.20       # morphological closing for polygon (bridges small gaps) [m]
SIMPLIFY_M = 0.06    # Douglas-Peucker tolerance [m]
COVER_THR = 0.05     # point counts as "explained" within this distance [m]


# ----------------------------------------------------------------------------- basic geometry
def voxel_down(P, vs, extra=None):
    k = np.floor(P / vs).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    idx = np.sort(idx)
    return (P[idx], idx) if extra is None else (P[idx], extra[idx], idx)


def fit_plane_lsq(P):
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    n = Vt[2]
    return n, -n @ c


def ransac_plane(P, thr=PLANE_THR, iters=400, rng=None):
    rng = rng or np.random.default_rng(0)
    N = len(P)
    best, bestn, bestd = None, None, None
    for _ in range(iters):
        s = P[rng.choice(N, 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        L = np.linalg.norm(n)
        if L < 1e-9:
            continue
        n /= L
        d = -n @ s[0]
        m = np.abs(P @ n + d) < thr
        if best is None or m.sum() > best.sum():
            best, bestn, bestd = m, n, d
    # refine with LSQ on inliers (twice)
    for _ in range(2):
        n, d = fit_plane_lsq(P[best])
        best = np.abs(P @ n + d) < thr
    return n, d, best


def plane_frame(n, d, P_ref):
    """u horizontal along the surface (for walls), v in-plane 'up-ish', w = n. Origin = projection of P_ref centroid."""
    z = np.array([0., 0., 1.])
    if abs(n[2]) < 0.9:                      # wall-like: u horizontal
        u = np.cross(z, n); u /= np.linalg.norm(u)
        v = np.cross(n, u)
        if v[2] < 0:
            u, v = -u, -v
    else:                                     # floor/ceiling-like: u ~ world x projected
        x = np.array([1., 0., 0.])
        u = x - (x @ n) * n; u /= np.linalg.norm(u)
        v = np.cross(n, u)
    c = P_ref.mean(0)
    o = c - (n @ c + d) * n
    return o, u, v, n


def to_uv(P, o, u, v):
    Q = P - o
    return np.stack([Q @ u, Q @ v], 1)


def from_uv(UV, o, u, v):
    return o + UV[:, :1] * u + UV[:, 1:2] * v


# ----------------------------------------------------------------------------- rasters / polygons
class Grid:
    def __init__(self, UV, pad=0.5, cell=CELL):
        self.cell = cell
        self.lo = UV.min(0) - pad
        hi = UV.max(0) + pad
        self.W = int(math.ceil((hi[0] - self.lo[0]) / cell)) + 1
        self.H = int(math.ceil((hi[1] - self.lo[1]) / cell)) + 1

    def idx(self, UV):
        ij = np.floor((UV - self.lo) / self.cell).astype(int)
        return np.clip(ij[:, 0], 0, self.W - 1), np.clip(ij[:, 1], 0, self.H - 1)

    def occ(self, UV):
        m = np.zeros((self.H, self.W), np.uint8)
        x, y = self.idx(UV)
        m[y, x] = 1
        return m

    def rect(self, m, u0, v0, u1, v1, val=1):
        x0, y0 = self.idx(np.array([[u0, v0]]))
        x1, y1 = self.idx(np.array([[u1, v1]]))
        m[min(y0[0], y1[0]):max(y0[0], y1[0]) + 1, min(x0[0], x1[0]):max(x0[0], x1[0]) + 1] = val
        return m

    def px_to_uv(self, cnt):
        c = cnt.reshape(-1, 2).astype(float)
        return (c + 0.5) * self.cell + self.lo


def close_fill(m, close_m=CLOSE_M, cell=CELL, fill_holes=True):
    k = max(1, int(round(close_m / cell)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    mc = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
    mc = np.maximum(mc, m)
    if not fill_holes:
        return mc, 0.0
    cnts, _ = cv2.findContours(mc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    f = np.zeros_like(mc)
    cv2.drawContours(f, cnts, -1, 1, -1)
    filled = float(((f > 0) & (mc == 0)).sum())
    return f, filled * cell * cell


def components(m, min_area=MIN_AREA, cell=CELL):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA] * cell * cell
        if a >= min_area:
            out.append((lab == i).astype(np.uint8))
    out.sort(key=lambda x: -int(x.sum()))
    return out


def mask_to_polygons(m, grid, simplify_m=SIMPLIFY_M):
    """mask -> (outer ring, [holes]) of the largest outer contour, simplified, in (u,v) metres."""
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None, []
    hier = hier[0]
    outers = [i for i in range(len(cnts)) if hier[i][3] < 0]
    oi = max(outers, key=lambda i: cv2.contourArea(cnts[i]))
    eps = simplify_m / grid.cell
    outer = cv2.approxPolyDP(cnts[oi], eps, True)
    holes = [cv2.approxPolyDP(cnts[i], eps, True) for i in range(len(cnts)) if hier[i][3] == oi]
    holes = [h for h in holes if len(h) >= 3 and cv2.contourArea(h) * grid.cell ** 2 > 0.01]
    return grid.px_to_uv(outer), [grid.px_to_uv(h) for h in holes]


def ring_area(R):
    x, y = R[:, 0], R[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def poly_mask_lookup(outer, holes, cell=0.02, pad=0.05):
    """Build a fast point-in-polygon lookup (raster) for a polygon with holes in (u,v)."""
    lo = outer.min(0) - pad
    hi = outer.max(0) + pad
    W = int(math.ceil((hi[0] - lo[0]) / cell)) + 1
    H = int(math.ceil((hi[1] - lo[1]) / cell)) + 1
    m = np.zeros((H, W), np.uint8)
    tp = lambda R: np.round((R - lo) / cell).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(m, [tp(outer)], 1)
    for h in holes:
        cv2.fillPoly(m, [tp(h)], 0)

    def inside(UV, dil=0):
        ij = np.floor((UV - lo) / cell).astype(int)
        mm = m if dil == 0 else cv2.dilate(m, np.ones((2 * dil + 1, 2 * dil + 1), np.uint8))
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < W) & (ij[:, 1] >= 0) & (ij[:, 1] < H)
        r = np.zeros(len(UV), bool)
        r[ok] = mm[ij[ok, 1], ij[ok, 0]] > 0
        return r
    return inside


# ----------------------------------------------------------------------------- entities
def r3(a, k=4):
    return np.round(np.asarray(a, float), k).tolist()


def surface_entity(eid, cls, n, d, o, u, v, outer, holes, provenance, extra=None):
    e = {
        "id": eid, "entity_type": "structure", "cls": cls, "motion_type": "static",
        "template": {"wall": "wall_slab", "floor": "floor_slab", "ceiling": "ceiling_slab"}.get(cls, cls),
        "geometry": {
            "type": "extruded_polygon",
            "plane": {"n": r3(n, 5), "d": round(float(d), 4)},
            "frame": {"origin": r3(o), "u": r3(u, 5), "v": r3(v, 5), "w": r3(n, 5)},
            "outer_uv": r3(outer, 3), "holes_uv": [r3(h, 3) for h in holes],
            "extrude": "-w", "thickness": None,
        },
        "area_m2": round(ring_area(outer) - sum(ring_area(h) for h in holes), 3),
        "tilt_deg": round(math.degrees(math.acos(min(1, abs(n[2])))), 2),
        "provenance": provenance,
        "missing": {"thickness": "not_observed"},
        "extent": {"scope": "observed_only"},
        "presence": "present",
    }
    if extra:
        e.update(extra)
    return e


def wall_params(o, u, v, n, outer):
    """a,b endpoints (bottom edge at min v), z0, height — wall(a,b,h,t) parametrisation of BLOCKOUT spec."""
    umin, umax = outer[:, 0].min(), outer[:, 0].max()
    vmin, vmax = outer[:, 1].min(), outer[:, 1].max()
    a = o + umin * u + vmin * v
    b = o + umax * u + vmin * v
    top = o + 0.5 * (umin + umax) * u + vmax * v
    return {"a": r3(a), "b": r3(b), "z0": round(float(min(a[2], b[2])), 3),
            "height": round(float(top[2] - 0.5 * (a[2] + b[2])), 3),
            "length": round(float(umax - umin), 3)}


def entity_plane(e):
    g = e["geometry"]
    return (np.array(g["plane"]["n"]), g["plane"]["d"], np.array(g["frame"]["origin"]),
            np.array(g["frame"]["u"]), np.array(g["frame"]["v"]))


def build_lookups(ents):
    L = {}
    for e in ents:
        if e.get("geometry", {}).get("type") != "extruded_polygon":
            continue
        g = e["geometry"]
        outer = np.array(g["outer_uv"]); holes = [np.array(h) for h in g["holes_uv"]]
        L[e["id"]] = (entity_plane(e), poly_mask_lookup(outer, holes))
        for k, r in enumerate(e.get("merged_reveals", [])):
            L[f'{e["id"]}#rev{k}'] = (entity_plane(r), poly_mask_lookup(np.array(r["geometry"]["outer_uv"]), []))
    return L


def measured_thickness(walls, max_t=0.5, min_t=0.04):
    """Wall thickness only where both faces were observed: opposite-facing parallel wall planes
    within [min_t, max_t] whose u-extents overlap >= 30%. Returns {id: (t, partner)}."""
    out = {}
    info = []
    for e in walls:
        n, d, o, u, v = entity_plane(e)
        R = np.array(e["geometry"]["outer_uv"])
        P = from_uv(R, o, u, v)
        info.append((e["id"], n, d, P))
    for i, (ia, na, da, Pa) in enumerate(info):
        for ib, nb, db, Pb in info[i + 1:]:
            if na @ nb > -0.996:            # need opposite normals (< 5 deg)
                continue
            dist = np.abs(Pb @ na + da).mean()
            if not (min_t <= dist <= max_t):
                continue
            # backs must face each other: b lies behind a (negative side)
            if (Pb @ na + da).mean() > 0:
                continue
            ua = np.cross([0, 0, 1], na); ua /= max(np.linalg.norm(ua), 1e-9)
            sa, sb = Pa @ ua, Pb @ ua
            ov = min(sa.max(), sb.max()) - max(sa.min(), sb.min())
            if ov < 0.3 * min(np.ptp(sa), np.ptp(sb)):
                continue
            for x, y in ((ia, ib), (ib, ia)):
                if x not in out or out[x][0] > dist:
                    out[x] = (float(dist), y)
    return out


# ----------------------------------------------------------------------------- metrics
def coverage(P, ents_by_cls, lookups, thr=COVER_THR, dil_cells=3):
    """For GT points P of a class: distance to the nearest same-class surface whose polygon
    (dilated dil_cells*2cm) contains the projection. Returns stats dict."""
    best = np.full(len(P), np.inf)
    keys = []
    for e in ents_by_cls:
        keys += [e["id"]] + [f'{e["id"]}#rev{k}' for k in range(len(e.get("merged_reveals", [])))]
    for key in keys:
        (n, d, o, u, v), inside = lookups[key]
        dist = np.abs(P @ n + d)
        ok = inside(to_uv(P, o, u, v), dil=dil_cells)
        dd = np.where(ok, dist, np.inf)
        best = np.minimum(best, dd)
    cov = best < thr
    fin = best[np.isfinite(best)]
    r = {"n_pts": int(len(P)), "coverage@%dcm" % int(thr * 100): round(float(cov.mean()) if len(P) else 0, 4)}
    if cov.any():
        b = best[cov]
        r.update({"resid_med_cm": round(float(np.median(b)) * 100, 2),
                  "resid_p90_cm": round(float(np.percentile(b, 90)) * 100, 2),
                  "resid_rms_cm": round(float(np.sqrt((b ** 2).mean())) * 100, 2)})
    r["frac_no_surface"] = round(float((~np.isfinite(best)).mean()) if len(P) else 0, 4)
    return r


def entity_fit(P, e):
    n, d, o, u, v = entity_plane(e)
    r = np.abs(P @ n + d)
    return {"n_pts": int(len(P)), "resid_med_cm": round(float(np.median(r)) * 100, 2),
            "resid_p90_cm": round(float(np.percentile(r, 90)) * 100, 2),
            "resid_rms_cm": round(float(np.sqrt((r ** 2).mean())) * 100, 2)}


# ----------------------------------------------------------------------------- rendering
PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
                    [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212],
                    [0, 128, 128], [220, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0],
                    [170, 255, 195], [128, 128, 0], [255, 215, 180], [0, 0, 128], [128, 128, 128]])
CLS_COL = {"floor": (90, 200, 90), "ceiling": (200, 200, 90), "door": (255, 40, 40), "window": (40, 220, 255)}


def ent_color(e, i):
    if e["cls"] in CLS_COL:
        return CLS_COL[e["cls"]]
    return tuple(int(x) for x in PALETTE[i % len(PALETTE)])


def ring_world(e, R):
    n, d, o, u, v = entity_plane(e)
    return from_uv(np.asarray(R), o, u, v)


def render_topdown(path, Pgt, Cgt, struct, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ents = struct["entities"]
    fig, ax = plt.subplots(figsize=(11, 11), dpi=110)
    ax.scatter(Pgt[:, 0], Pgt[:, 1], s=0.15, c=Cgt / 255.0, alpha=0.5, linewidths=0, rasterized=True)
    for i, e in enumerate(ents):
        g = e.get("geometry", {})
        if g.get("type") != "extruded_polygon":
            continue
        col = np.array(ent_color(e, i)) / 255.0
        W = ring_world(e, g["outer_uv"])
        if e["cls"] == "wall":
            n, d, o, u, v = entity_plane(e)
            um = np.array(g["outer_uv"])
            vmid = 0.5 * (um[:, 1].min() + um[:, 1].max())
            ab = from_uv(np.array([[um[:, 0].min(), vmid], [um[:, 0].max(), vmid]]), o, u, v)
            t = g["thickness"]
            ax.plot(ab[:, 0], ab[:, 1], '-', color=col, lw=3.5 if t is None else 6, solid_capstyle='butt')
            m = ab.mean(0)
            ax.arrow(m[0], m[1], 0.25 * n[0], 0.25 * n[1], color=col, width=0.01, head_width=0.06)
            ax.text(m[0], m[1], e["id"].split("_")[-1], fontsize=6, color='k')
        elif e["cls"] in ("floor", "ceiling"):
            WW = np.vstack([W, W[:1]])
            ax.plot(WW[:, 0], WW[:, 1], '-' if e["cls"] == "floor" else '--', color=col, lw=1.5)
    for e in ents:
        if e["cls"] in ("door", "window") and e.get("opening"):
            q = np.array(e["opening"]["corners_world"])
            ax.plot(q[[0, 1], 0], q[[0, 1], 1], '-', color=np.array(CLS_COL[e["cls"]]) / 255, lw=7, alpha=0.8)
        elif e["cls"] in ("door", "window") and e.get("obb_world"):
            c = np.array(e["obb_world"]["corners"])[:4]
            cc = np.vstack([c, c[:1]])
            ax.plot(cc[:, 0], cc[:, 1], ':', color=np.array(CLS_COL[e["cls"]]) / 255, lw=2)
    for r in struct.get("regions", []):
        R = np.array(r["polygon_xy"]); R = np.vstack([R, R[:1]])
        ax.plot(R[:, 0], R[:, 1], 'k-', lw=1.0, alpha=0.8)
    ax.set_aspect('equal'); ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def render_camera(img, K, c2w, struct, scale=0.5, alpha=0.45, gt_pts=None, gt_depth_img=None):
    """Exact per-pixel ray/plane rendering of all extruded polygons (no occlusion by GT objects),
    alpha-blended over img, plus polygon outlines. Returns BGR image."""
    H0, W0 = img.shape[:2]
    W, H = int(W0 * scale), int(H0 * scale)
    im = cv2.resize(img, (W, H))
    Ks = K.copy(); Ks[:2] *= scale
    ys, xs = np.mgrid[0:H, 0:W]
    rays_c = np.stack([(xs + 0.5 - Ks[0, 2]) / Ks[0, 0], (ys + 0.5 - Ks[1, 2]) / Ks[1, 1], np.ones_like(xs, float)], -1).reshape(-1, 3)
    R, t = c2w[:3, :3], c2w[:3, 3]
    rays = rays_c @ R.T
    zbuf = np.full(len(rays), np.inf); cid = np.full(len(rays), -1)
    ents = [e for e in struct["entities"] if e.get("geometry", {}).get("type") == "extruded_polygon"]
    cols = []
    for i, e in enumerate(ents):
        g = e["geometry"]
        n, d, o, u, v = entity_plane(e)
        den = rays @ n
        lam = -(t @ n + d) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        ok = lam > 0.05
        X = t + lam[:, None] * rays
        inside = poly_mask_lookup(np.array(g["outer_uv"]), [np.array(h) for h in g["holes_uv"]])
        ok &= inside(to_uv(X, o, u, v))
        upd = ok & (lam < zbuf)
        zbuf[upd] = lam[upd]; cid[upd] = i
        cols.append(ent_color(e, struct["entities"].index(e)))
    cols = np.array(cols + [(0, 0, 0)], np.uint8)[:, ::-1]  # BGR
    ov = cols[cid].reshape(H, W, 3)
    m = (cid >= 0).reshape(H, W)
    out = im.copy()
    if gt_pts is not None or gt_depth_img is not None:
        # occlusion by GT geometry: structure hidden behind GT surfaces (>8 cm in front) drawn faint
        if gt_depth_img is not None:   # same optical centre/pose, possibly other resolution (z-depth)
            zg = cv2.resize(gt_depth_img, (W, H), interpolation=cv2.INTER_NEAREST)
            zg = np.where(zg > 0, zg, np.inf)
        else:
            zg = gt_depth(gt_pts, Ks, c2w, W, H)
        rz = (rays_c[:, 2] * zbuf).reshape(H, W)   # z-depth of structure hit
        vis = m & ~(zg < rz - 0.08)
        occ = m & ~vis
        out[vis] = (alpha * ov[vis] + (1 - alpha) * im[vis]).astype(np.uint8)
        out[occ] = (0.12 * ov[occ] + 0.88 * im[occ]).astype(np.uint8)
    else:
        out[m] = (alpha * ov[m] + (1 - alpha) * im[m]).astype(np.uint8)
    # outlines
    w2c = np.linalg.inv(c2w)
    for i, e in enumerate(ents):
        g = e["geometry"]
        for ring in [g["outer_uv"]] + g["holes_uv"]:
            Rr = np.asarray(ring)
            Rr = np.vstack([Rr, Rr[:1]])
            seg = []
            for a, b in zip(Rr[:-1], Rr[1:]):
                k = max(2, int(np.linalg.norm(b - a) / 0.02))
                seg.append(a + (b - a) * np.linspace(0, 1, k)[:, None])
            Wp = ring_world(e, np.vstack(seg))
            Pc = Wp @ w2c[:3, :3].T + w2c[:3, 3]
            ok = Pc[:, 2] > 0.05
            uvp = (Pc[ok] @ Ks.T)
            uvp = uvp[:, :2] / uvp[:, 2:3]
            col = tuple(int(c) for c in cols[i])
            for p in uvp.astype(int):
                if 0 <= p[0] < W and 0 <= p[1] < H:
                    cv2.circle(out, (int(p[0]), int(p[1])), 1, col, -1)
    for e in struct["entities"]:
        if e["cls"] in ("door", "window") and e.get("opening"):
            q = np.array(e["opening"]["corners_world"])
            Pc = q @ w2c[:3, :3].T + w2c[:3, 3]
            if (Pc[:, 2] > 0.05).all():
                uvp = Pc @ Ks.T; uvp = (uvp[:, :2] / uvp[:, 2:3]).astype(np.int32)
                cv2.polylines(out, [uvp.reshape(-1, 1, 2)], True, CLS_COL[e["cls"]][::-1], 2)
    return out


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(o, f, indent=1, ensure_ascii=False)


def gt_depth(P, Ks, c2w, W, H, fill=9):
    """z-buffer of GT points (splat 1 px) + min-filter hole fill. Returns HxW depth (inf = none)."""
    w2c = np.linalg.inv(c2w)
    Pc = P @ w2c[:3, :3].T + w2c[:3, 3]
    Pc = Pc[Pc[:, 2] > 0.05]
    uv = Pc @ Ks.T
    x = (uv[:, 0] / uv[:, 2]).astype(int); y = (uv[:, 1] / uv[:, 2]).astype(int)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    z = np.full(H * W, np.inf, np.float32)
    np.minimum.at(z, y[ok] * W + x[ok], Pc[ok, 2].astype(np.float32))
    z = z.reshape(H, W)
    zf = np.where(np.isfinite(z), z, 1e4).astype(np.float32)
    zm = cv2.erode(zf, np.ones((fill, fill), np.uint8))
    z = np.where(np.isfinite(z), z, zm)
    z[z >= 1e4] = np.inf
    return z


def room_footprint(floor_xy, wall_ents, z_floor, cell=0.05, close_m=0.50):
    """XY footprint = closure of observed floor points + bases of walls standing on this floor.
    Returns list of (polygon_xy, area) per connected component (>=1 m^2)."""
    segs = []
    for e in wall_ents:
        p = e["params"]
        # vertical walls that reach below 1.5 m above this floor and rise above 1.0 m (furniture may hide the base)
        ztop = p["z0"] + p["height"]
        if e["tilt_deg"] < 75 or p["z0"] - z_floor > 1.5 or ztop - z_floor < 1.0 or p["z0"] - z_floor < -0.5:
            continue
        segs.append((np.array(p["a"][:2]), np.array(p["b"][:2])))
    pts = [floor_xy] + [np.vstack([a, b]) for a, b in segs]
    g = Grid(np.vstack(pts), cell=cell)
    m = g.occ(floor_xy)
    for a, b in segs:
        xa, ya = g.idx(a[None]); xb, yb = g.idx(b[None])
        cv2.line(m, (int(xa[0]), int(ya[0])), (int(xb[0]), int(yb[0])), 1, 1)
    m, _ = close_fill(m, close_m=close_m, cell=cell)
    out = []
    for cm in components(m, min_area=1.0, cell=cell):
        outer, _ = mask_to_polygons(cm, g)
        if outer is not None:
            out.append((outer, ring_area(outer)))
    return out


# ----------------------------------------------------------------------------- reveals / render thickness
DISPLAY_THICKNESS = {"wall": 0.10, "floor": 0.05, "ceiling": 0.05}


def tag_reveals(wall_ents, ents, max_len=0.30, near=1.5):
    """short wall segments next to an opening hosted on another wall = jamb/reveal candidates."""
    for e in wall_ents:
        if e["params"]["length"] >= max_len:
            continue
        ab = np.array([e["params"]["a"][:2], e["params"]["b"][:2]])
        for o_ in ents:
            if o_.get("host_wall") and o_["host_wall"] != e["id"] and o_.get("opening"):
                c = np.array(o_["opening"]["corners_world"])[:, :2].mean(0)
                if np.min(np.linalg.norm(ab - c, axis=1)) < near:
                    e["subtype"] = "reveal_candidate"
                    break


def merge_reveals(ents):
    """Merge reveal_candidate walls into the perpendicular host wall whose face they start at; the reveal
    depth (extent along the host normal) becomes the host's measured thickness (source=fit) when the host
    has no two-face measurement. Modifies ents in place. Returns a log list."""
    walls = [e for e in ents if e["cls"] == "wall"]
    revs = [e for e in walls if e.get("subtype") == "reveal_candidate"]
    hosts = [e for e in walls if e.get("subtype") != "reveal_candidate"]
    ops = [e for e in ents if e["cls"] in ("door", "window") and e.get("opening") and e.get("host_wall")]
    log, merged = [], {}
    for R in revs:
        nR, dR, oR, uR, vR = entity_plane(R)
        PR = ring_world(R, R["geometry"]["outer_uv"])
        best = None
        for H in hosts:
            nH, dH, oH, uH, vH = entity_plane(H)
            if abs(nR @ nH) > 0.25:
                continue
            s = PR @ nH + dH                     # >0 in front of the host face, <0 inside the wall body
            if s.max() < -0.08 or s.max() > 0.10 or s.min() < -0.85:
                continue
            ins = poly_mask_lookup(np.array(H["geometry"]["outer_uv"]), [np.array(h) for h in H["geometry"]["holes_uv"]])
            if not ins(to_uv(PR, oH, uH, vH), dil=15).any():   # within 0.3 m of the host polygon
                continue
            depth = float(s.max() - s.min())
            if not (0.04 <= depth <= 0.80):
                continue
            hops = [np.array(o["opening"]["corners_world"]) for o in ops if o["host_wall"] == H["id"]]
            dop = min([np.min(np.linalg.norm(q - PR.mean(0), axis=1)) for q in hops], default=9.0)
            key = (dop, abs(s.max()))
            if best is None or key < best[0]:
                best = (key, H, depth)
        if best is None:
            log.append({"reveal": R["id"], "merged_into": None, "reason": "no perpendicular host face within 0.3 m"})
            continue
        _, H, depth = best
        g = dict(R["geometry"]); g.pop("thickness", None); g.pop("extrude", None)
        H.setdefault("merged_reveals", []).append({"src_entity": R["id"], "geometry": g, "depth_m": round(depth, 3),
                                                   "src_instances": R.get("src_instances", R.get("src_boxes"))})
        merged[R["id"]] = H["id"]
        log.append({"reveal": R["id"], "merged_into": H["id"], "depth_m": round(depth, 3)})
    for H in hosts:
        rv = H.get("merged_reveals")
        if not rv:
            continue
        dep = float(np.median([r["depth_m"] for r in rv]))
        H["thickness_evidence"] = {"reveal_depths_m": [r["depth_m"] for r in rv], "two_face": H["geometry"]["thickness"]}
        if H["geometry"]["thickness"] is None:
            H["geometry"]["thickness"] = round(dep, 3); H["params"]["thickness"] = round(dep, 3)
            H["provenance"]["thickness"] = "fit"
            H["thickness_method"] = "reveal_depth (median of merged jamb/reveal depths; for a window set inside the wall this is a lower bound)"
            H["missing"].pop("thickness", None)
    if merged:
        ents[:] = [e for e in ents if e["id"] not in merged]
        for e in ents:
            if e.get("host_wall") in merged:
                e["host_wall"] = merged[e["host_wall"]]
    return log


def add_render_thickness(ents):
    """render-only thickness: the measured value when there is one, else a display default.
    NEVER a measurement: geometry.thickness stays null when not measured."""
    for e in ents:
        g = e.get("geometry", {})
        if g.get("type") != "extruded_polygon":
            continue
        if g.get("thickness") is not None:
            g["render_thickness"] = {"value": g["thickness"], "source": "measured"}
        else:
            g["render_thickness"] = {"value": DISPLAY_THICKNESS.get(e["cls"], 0.05), "source": "display_default",
                                     "note": "render-only placeholder, not a measurement"}
