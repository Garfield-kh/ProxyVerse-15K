"""astra_lib.ground - classified ground outlines, robust smooth height fields, shared-vertex triangulation, curbs.

Pipeline (what the expert's accepted ground rebuilds did; see expert workflow 2.5 / 3.2):
    m  = class_masks(sc)                       # road / sidewalk / terrain rasters: union, close slits, fill scan holes,
                                               #   priority sidewalk > road > terrain, tiny pieces dropped
    F  = fit_class_fields(sc, m)               # per class: 1 m cell medians -> Huber-IRLS piecewise-linear field on a coarse
                                               #   grid aligned with the camera path (keeps crown / cross-fall, ignores noise)
    gobjs, mesh = triangulate_ground(sc, m, F) # constrained triangulation of the class outlines + tile lines; triangles merged
                                               #   per (class, tile); vertices shared; terrain seams stitched to paved z
    gobjs += curb_strips(sc, F)                # thin ribbons along ad_ref curbs, measured height
    surf = Surface(gobjs)                      # z lookup on the final ground (paint re-seat, object re-grounding)
"""
import numpy as np
from collections import Counter, defaultdict
from scipy import sparse
from scipy.sparse.linalg import lsqr
from scipy.spatial import Delaunay, cKDTree

from .poly2d import Grid, area as parea, contains
from .common import poly_obj, GROUND_CATS

LABELS = {1: "road", 2: "sidewalk", 3: "terrain"}


# ------------------------------------------------------------------ outlines
def class_masks(sc, res=0.2, close_m=0.4, road_hole_m2=150.0, side_hole_m2=20.0, terrain_close_m=2.0,
                terrain_hole_m2=150.0, min_piece_m2=1.0, margin=6.0, extra=None):
    """Classified ground rasters from ad_ref surfaces (map / semi-GT outlines) and the LiDAR ground footprint.

    Returns dict(grid=Grid, road, sidewalk, terrain, label) with uint8 masks; label = 0 none / 1 road / 2 sidewalk / 3 terrain.
    - road, sidewalk: union of adref.surfaces of that cls, closed with a disc of close_m (slits between map pieces),
      holes < *_hole_m2 filled (occlusion under parked cars); sidewalk wins over road.
    - terrain: cells covered by LiDAR ground points (ad_ref/ground.npz), closed with terrain_close_m, minus road / sidewalk.
    - pieces < min_piece_m2 dropped (the final poly filter also drops < 0.005 m^2).
    extra: optional {cls: [poly,...]} to OR into a class (e.g. a carriageway extension you measured on photos - log frames).
    Source: waymo_11392.. build_ground.py (10 cm raster, MORPH_CLOSE 19 px, holes < 5000 px filled, sw cut from road),
    waymo_13619.. refine_ground.py (0.2 m raster, 9x9 close, holes < 150 m^2), nuscenes_scene-0982 build_scene.py
    (terrain = sensor-ground hull minus paved), DS SNIPPETS D2."""
    A = sc.adref
    G = sc.G
    allxy = [G[:, :2]] + [np.asarray(s["poly"], float)[:, :2] for s in A.get("surfaces", [])]
    allxy = np.vstack(allxy)
    grid = Grid(allxy.min(0) - margin, allxy.max(0) + margin, res)
    polys = defaultdict(list)
    for s in A.get("surfaces", []):
        polys[s["cls"]].append(np.asarray(s["poly"], float))
    for k, v in (extra or {}).items():
        polys[k].extend([np.asarray(p, float) for p in v])
    road = grid.rasterize(polys.get("road", []))
    road = grid.fill_holes(grid.close(road, close_m), road_hole_m2)
    side = grid.rasterize(polys.get("sidewalk", []))
    side = grid.fill_holes(grid.close(side, close_m), side_hole_m2)
    road[side > 0] = 0
    dom = grid.zeros()
    ij = grid.pix(G[:, :2])
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < grid.shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < grid.shape[0])
    dom[ij[ok, 1], ij[ok, 0]] = 1
    dom = grid.fill_holes(grid.close(dom, terrain_close_m), terrain_hole_m2)
    for p in polys.get("terrain", []) + polys.get("ground", []):
        grid.rasterize([p], dom)
    road = grid.drop_small(road, min_piece_m2)
    side = grid.drop_small(side, min_piece_m2)
    terr = dom.copy()
    terr[(road > 0) | (side > 0)] = 0
    terr = grid.drop_small(terr, min_piece_m2)
    label = np.zeros(grid.shape, np.uint8)
    label[terr > 0] = 3
    label[road > 0] = 1
    label[side > 0] = 2
    return dict(grid=grid, road=road, sidewalk=side, terrain=terr, label=label)


def in_class(masks, cls, xy):
    """True where xy falls in mask `cls` ('road' / 'sidewalk' / 'terrain')."""
    return masks["grid"].sample(masks[cls], xy) > 0


# ------------------------------------------------------------------ height fields
def road_axis_angle(sc):
    """Dominant direction (rad) of the camera path (PCA) - evidence-based orientation for the anisotropic road grid."""
    cp = sc.camera_path_xy
    if len(cp) < 3:
        return 0.0
    _, _, vt = np.linalg.svd(cp - cp.mean(0), full_matrices=False)
    return float(np.arctan2(vt[0, 1], vt[0, 0]))


def cell_medians(pts, cell=1.0, min_pts=3):
    """Median point per cell x cell (m) xy bin with >= min_pts points -> (M,3); dense sweeps cannot dominate the fit.
    Source: fit_class() DS SNIPPETS D3 (waymo_13619.. refine_ground.py), waymo_11392.. build_ground.py (2 m cells)."""
    pts = np.asarray(pts, float)
    if len(pts) == 0:
        return np.zeros((0, 3))
    key = np.floor(pts[:, :2] / cell).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    groups = np.split(order, np.cumsum(cnt)[:-1])
    return np.array([np.median(pts[g], axis=0) for g in groups if len(g) >= min_pts]).reshape(-1, 3)


class HeightField:
    """Piecewise-linear height field on a rotated node grid (2 triangles per cell).  z(xy) -> heights; outside the
    node box the field is held constant (clamped), never extrapolated with a slope."""

    def __init__(self, origin, angle, xs, ys, h, stats=None):
        self.origin = np.asarray(origin, float); self.angle = float(angle)
        self.xs = np.asarray(xs, float); self.ys = np.asarray(ys, float); self.h = np.asarray(h, float)
        self.stats = stats or {}
        c, s = np.cos(angle), np.sin(angle)
        self.Rt = np.array([[c, s], [-s, c]])        # world -> local (s along, t across)

    def local(self, xy):
        return (np.atleast_2d(np.asarray(xy, float))[:, :2] - self.origin) @ self.Rt.T

    def design(self, xy):
        q = self.local(xy)
        xs, ys = self.xs, self.ys
        nx, ny = len(xs), len(ys)
        dx = xs[1] - xs[0] if nx > 1 else 1.0
        dy = ys[1] - ys[0] if ny > 1 else 1.0
        i = np.clip(np.searchsorted(xs, q[:, 0]) - 1, 0, max(nx - 2, 0))
        j = np.clip(np.searchsorted(ys, q[:, 1]) - 1, 0, max(ny - 2, 0))
        u = np.clip((q[:, 0] - xs[i]) / dx, 0, 1); v = np.clip((q[:, 1] - ys[j]) / dy, 0, 1)
        inds = np.c_[j * nx + i, j * nx + np.minimum(i + 1, nx - 1), np.minimum(j + 1, ny - 1) * nx + i,
                     np.minimum(j + 1, ny - 1) * nx + np.minimum(i + 1, nx - 1)]
        ws = np.c_[1 - np.maximum(u, v), np.maximum(u - v, 0), np.maximum(v - u, 0), np.minimum(u, v)]
        return sparse.csr_matrix((ws.ravel(), (np.repeat(np.arange(len(q)), 4), inds.ravel())), shape=(len(q), nx * ny))

    def z(self, xy):
        return np.asarray(self.design(xy) @ self.h).ravel()

    def shifted(self, dz):
        return HeightField(self.origin, self.angle, self.xs, self.ys, self.h + dz, dict(self.stats, shifted=dz))


def fit_height_field(pts, node=(12.0, 6.0), angle=0.0, cell=1.0, lam=0.3, huber=0.035, iters=7, margin=6.0,
                     prior_w=1e-3, reject=0.6):
    """Robust smooth surface through ground points.

    pts (N,3) LiDAR ground returns of ONE class; node = (along, across) node spacing in metres in the frame rotated by
    `angle` (use road_axis_angle(sc) for the carriageway: 12 x 6 m keeps crown and cross-fall but not 2-5 cm LiDAR
    noise; sidewalks ~10 x 5; terrain ~10 x 10).  Observations are cell medians (cell m), fitted with a second-difference
    regulariser (lam) and Huber-like IRLS weights (scale `huber` m); cells off the first fit by > reject m are dropped
    (canopy / car-roof / curb contamination).  Returns HeightField with stats {n_cells, res_p50, res_p90}.
    Source: refine_ground.py waymo_13619.. (5 x 10 m grid, 1 m medians, IRLS c=0.02, 2nd-diff reg) [DS SNIPPETS D3];
    waymo_11392.. build_ground.py (40 m along x 15 lateral knots, IRLS .035) and fit_road.py fbfix (Huber IRLS .035,
    reduces road roughness and lane-line distortion); nuscenes_scene-0982 round5_edit.py (soft_l1 .035)."""
    q = cell_medians(pts, cell)
    if len(q) < 4:
        return None
    c, s = np.cos(angle), np.sin(angle)
    origin = q[:, :2].mean(0)
    loc = (q[:, :2] - origin) @ np.array([[c, s], [-s, c]]).T
    lo = loc.min(0) - margin; hi = loc.max(0) + margin
    xs = np.arange(lo[0], hi[0] + node[0], node[0]); ys = np.arange(lo[1], hi[1] + node[1], node[1])
    if len(xs) < 2: xs = np.array([lo[0], lo[0] + node[0]])
    if len(ys) < 2: ys = np.array([lo[1], lo[1] + node[1]])
    nx, ny = len(xs), len(ys); N = nx * ny
    hf = HeightField(origin, angle, xs, ys, np.zeros(N))
    rr, cc, vv, k = [], [], [], 0
    for j in range(ny):
        for i in range(nx):
            if 0 < i < nx - 1:
                rr += [k] * 3; cc += [j * nx + i - 1, j * nx + i, j * nx + i + 1]; vv += [1, -2, 1]; k += 1
            if 0 < j < ny - 1:
                rr += [k] * 3; cc += [(j - 1) * nx + i, j * nx + i, (j + 1) * nx + i]; vv += [1, -2, 1]; k += 1
    REG = sparse.csr_matrix((vv, (rr, cc)), shape=(max(k, 1), N))
    PRI = sparse.identity(N, format="csr")
    zmed = float(np.median(q[:, 2]))
    keep = np.ones(len(q), bool)
    h = np.full(N, zmed)
    for rnd in range(2):
        B = hf.design(q[keep, :2]); z = q[keep, 2]; w = np.ones(len(z))
        for _ in range(iters):
            L = sparse.vstack([B.multiply(w[:, None]), REG * lam, PRI * prior_w]).tocsr()
            t = np.r_[z * w, np.zeros(REG.shape[0]), np.full(N, zmed * prior_w)]
            h = lsqr(L, t, atol=1e-9, btol=1e-9, iter_lim=3000, x0=h)[0]
            err = np.abs(B @ h - z)
            w = np.sqrt(np.minimum(1, huber / np.maximum(err, 1e-6)))
        hf.h = h
        r = np.abs(hf.z(q[:, :2]) - q[:, 2])
        newkeep = r < reject
        if newkeep.sum() < 4 or (newkeep == keep).all():
            break
        keep = newkeep
    r = np.abs(hf.z(q[keep, :2]) - q[keep, 2])
    hf.stats = dict(n_cells=int(keep.sum()), n_rejected=int((~keep).sum()), res_p50=float(np.quantile(r, .5)),
                    res_p90=float(np.quantile(r, .9)), node=list(node), angle=float(angle))
    return hf


def robust_plane(pts, scale=0.06, iters=5):
    """IRLS plane z = a x + b y + c through pts (cell medians recommended) -> (a,b,c).
    Source: per-sidewalk-run plane in waymo_11392.. build_ground.py (scale .06); fit() nuscenes_scene-0982 build_scene.py."""
    pts = np.asarray(pts, float)
    c0 = np.median(pts[:, :2], axis=0)
    D = np.c_[pts[:, :2] - c0, np.ones(len(pts))]
    b = np.linalg.lstsq(D, pts[:, 2], rcond=None)[0]
    for _ in range(iters):
        e = D @ b - pts[:, 2]
        w = np.minimum(1, scale / np.maximum(np.abs(e), 1e-6))
        b = np.linalg.lstsq(D * w[:, None], pts[:, 2] * w, rcond=None)[0]
    return np.array([b[0], b[1], b[2] - b[0] * c0[0] - b[1] * c0[1]])


def fit_class_fields(sc, masks, node_road=(12.0, 6.0), node_side=(10.0, 5.0), node_terrain=(10.0, 10.0),
                     erode_m=0.3, lam=0.3, huber=0.035):
    """One robust field per class from the LiDAR ground points inside that class (road only from road points, etc.).

    Returns (fields {road, sidewalk, terrain} -> HeightField, report).  A class with too few cells reuses its neighbour
    field shifted by the measured median offset (offset 0 and a 'no_data' note when nothing is measured - no invented
    curb height).  Source: expert workflow 3.2 (AD(c): 'fit categories separately, road only with road points');
    waymo_11392.. build_ground.py; waymo_13619.. refine_ground.py fit_class()."""
    grid = masks["grid"]
    G = sc.G
    ang = road_axis_angle(sc)
    F, rep = {}, {}
    spec = [("road", node_road), ("sidewalk", node_side), ("terrain", node_terrain)]
    for cls, node in spec:
        m = grid.erode(masks[cls], erode_m) if erode_m > 0 else masks[cls]
        q = G[grid.sample(m, G[:, :2]) > 0]
        hf = fit_height_field(q, node=node, angle=ang, lam=lam, huber=huber) if len(q) >= 30 else None
        if hf is not None and hf.stats["n_cells"] >= 8:
            F[cls] = hf
            rep[cls] = dict(hf.stats, n_pts=int(len(q)))
        else:
            rep[cls] = dict(n_pts=int(len(q)), note="too few points; borrowed neighbour field")
            F[cls] = None
            rep[cls]["_pts"] = q
    base = F.get("road") or F.get("terrain") or F.get("sidewalk")
    if base is None:
        q = cell_medians(G, 1.0)
        base = fit_height_field(G, node=node_terrain, angle=ang, lam=lam, huber=huber)
        rep["road"] = dict(note="no classified points: whole-ground field")
    for cls in ("road", "sidewalk", "terrain"):
        if F.get(cls) is None:
            q = rep[cls].pop("_pts", np.zeros((0, 3)))
            dz = float(np.median(q[:, 2] - base.z(q[:, :2]))) if len(q) >= 10 else 0.0
            F[cls] = base.shifted(dz)
            rep[cls]["offset_from_neighbour"] = dz
            if len(q) < 10:
                rep[cls]["no_data"] = True
        rep[cls].pop("_pts", None)
    return F, rep


# ------------------------------------------------------------------ triangulation
def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _split_segments(segs):
    """Split every segment at its intersections with all others (vectorised).  Source: waymo_11392.. build_ground.py."""
    segs = np.asarray(segs, float)
    starts = segs[:, 0]; ds = segs[:, 1] - starts
    out = []
    for a, b in segs:
        den = _cross(b - a, ds); delta = starts - a
        with np.errstate(divide="ignore", invalid="ignore"):
            t = _cross(delta, ds) / den; u = _cross(delta, b - a) / den
        good = (np.abs(den) > 1e-9) & (t > 1e-7) & (t < 1 - 1e-7) & (u >= -1e-7) & (u <= 1 + 1e-7)
        ts = np.unique(np.r_[0, t[good], 1]); ps = a + ts[:, None] * (b - a)
        for p, r in zip(ps[:-1], ps[1:]):
            if np.linalg.norm(p - r) > 0.01:
                out.append((p, r))
    return out


def _loops_from_tris(T, V):
    """Boundary loops (vertex index lists) of a triangle set; CCW outer loops have positive area.
    Source: loops_from_tris() waymo_11392.. build_ground.py."""
    ec = Counter()
    for t in T:
        t = list(t)
        if _cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]]) < 0:
            t = t[::-1]
        for a, b in zip(t, t[1:] + t[:1]):
            if ec[(b, a)]:
                ec[(b, a)] -= 1
            else:
                ec[(a, b)] += 1
    adj = defaultdict(list)
    for (a, b), c in ec.items():
        for _ in range(c):
            adj[a].append(b)
    outs = []
    while adj:
        start = next(iter(adj)); loop = [start]; cur = start
        for _ in range(len(ec) + 2):
            if cur not in adj:
                break
            nxt = adj[cur].pop()
            if not adj[cur]:
                del adj[cur]
            if nxt == start:
                break
            loop.append(nxt); cur = nxt
        if len(loop) >= 3:
            outs.append(loop)
    return outs


def triangulate_ground(sc, masks, fields, tile=10.0, tol=0.25, tol_terrain=0.35, sliver_area=2.0, sliver_width=0.3,
                       min_area=0.005, id_prefix="gnd", thickness=None, max_recover=20):
    """Constrained triangulation of the class outlines + tile grid lines -> ground poly objects with shared vertices.

    1. loops of every class mask (approxPolyDP tol m) + lines every `tile` m are split at intersections;
    2. Delaunay with midpoint insertion until every constraint edge is present;
    3. triangles labelled sidewalk > road > terrain by the loops (even-odd); outside every class -> dropped;
       thin / small label components (area < sliver_area or mean width < sliver_width) take the label of the
       neighbour sharing most edge length (kills slivers where two outlines approximate the same boundary);
    4. vertex z from that class's field; terrain vertices touching road / sidewalk take the paved z (seam stitched,
       no crack), road-sidewalk vertices keep their own z (the curb step);
    5. triangles merged per (class, tile) into loops; hole-bearing groups stay triangles; pieces < min_area m^2 dropped.
    Returns (objects, mesh dict(V, T, label, zv)).
    Source: waymo_11392.. build_ground.py (common constrained planar graph, 18-iteration edge recovery, loops per
    40 m patch, area<.005 dropped), DS SNIPPETS D4/D5 (nuscenes_scene-0553 stitch_ground.py), nuscenes_scene-0982
    round5_edit.py (`if abs(area(q))<.005: continue`)."""
    grid = masks["grid"]
    th = thickness or dict(road=0.12, sidewalk=0.15, terrain=0.10)
    loops = {}
    for code, cls in LABELS.items():
        loops[cls] = grid.contours(masks[cls], tol_terrain if cls == "terrain" else tol, min_area_m2=1.0)
    allp = np.vstack([l for ls in loops.values() for l in ls]) if any(loops.values()) else None
    if allp is None:
        return [], None
    lo = np.floor(allp.min(0) / tile) * tile; hi = np.ceil(allp.max(0) / tile) * tile
    segs = []
    for ls in loops.values():
        for c in ls:
            for a, b in zip(c, np.roll(c, -1, axis=0)):
                if np.linalg.norm(a - b) > 0.03:
                    segs.append([a, b])
    for x in np.arange(lo[0], hi[0] + 1e-6, tile):
        segs.append([[x, lo[1]], [x, hi[1]]])
    for y in np.arange(lo[1], hi[1] + 1e-6, tile):
        segs.append([[lo[0], y], [hi[0], y]])
    split = _split_segments(segs)
    verts, ids = [], {}

    def vid(p):
        k = (round(float(p[0]), 4), round(float(p[1]), 4))
        if k not in ids:
            ids[k] = len(verts); verts.append(k)
        return ids[k]
    edges = [(vid(a), vid(b)) for a, b in split]
    edges = [e for e in edges if e[0] != e[1]]
    missing = 0
    for _ in range(max_recover):
        vv = np.array(verts); tri = Delaunay(vv)
        es = set()
        for t in tri.simplices:
            es.update({tuple(sorted((t[0], t[1]))), tuple(sorted((t[1], t[2]))), tuple(sorted((t[0], t[2])))})
        nex = []; missing = 0
        for a, b in edges:
            if tuple(sorted((a, b))) in es:
                nex.append((a, b)); continue
            if np.linalg.norm(vv[a] - vv[b]) < 0.03:
                continue
            c = vid((vv[a] + vv[b]) / 2); nex.extend([(a, c), (c, b)]); missing += 1
        edges = nex
        if not missing:
            break
    vv = np.array(verts); tri = Delaunay(vv); T = tri.simplices
    cen = vv[T].mean(1)
    lab = np.zeros(len(T), np.int8)
    for code in (3, 1, 2):                                  # later wins: sidewalk > road > terrain
        cls = LABELS[code]; inside = np.zeros(len(T), bool)
        for l in loops[cls]:
            bb0 = l.min(0); bb1 = l.max(0)
            sel = np.all((cen >= bb0) & (cen <= bb1), axis=1)
            if sel.any():
                inside[sel] ^= contains(l, cen[sel])
        lab[inside] = code
    keep = lab > 0
    T = T[keep]; lab = lab[keep]; cen = cen[keep]
    tri_area = np.abs(_cross(vv[T[:, 1]] - vv[T[:, 0]], vv[T[:, 2]] - vv[T[:, 0]])) / 2
    # --- sliver relabel
    edge_tris = defaultdict(list)
    for ti, t in enumerate(T):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edge_tris[(min(a, b), max(a, b))].append(ti)
    for _ in range(3):
        parent = np.arange(len(T))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for e, ts in edge_tris.items():
            if len(ts) == 2 and lab[ts[0]] == lab[ts[1]]:
                ra, rb = find(ts[0]), find(ts[1])
                if ra != rb:
                    parent[ra] = rb
        root = np.array([find(i) for i in range(len(T))])
        comp_area = defaultdict(float); comp_perim = defaultdict(float); nb = defaultdict(lambda: defaultdict(float))
        for i in range(len(T)):
            comp_area[root[i]] += tri_area[i]
        for e, ts in edge_tris.items():
            L = float(np.linalg.norm(vv[e[0]] - vv[e[1]]))
            if len(ts) == 1:
                comp_perim[root[ts[0]]] += L
            elif lab[ts[0]] != lab[ts[1]]:
                comp_perim[root[ts[0]]] += L; comp_perim[root[ts[1]]] += L
                nb[root[ts[0]]][lab[ts[1]]] += L; nb[root[ts[1]]][lab[ts[0]]] += L
        changed = 0
        for r, a in comp_area.items():
            width = 2 * a / max(comp_perim[r], 1e-9)
            if (a < sliver_area or width < sliver_width) and nb[r]:
                new = max(nb[r].items(), key=lambda kv: kv[1])[0]
                sel = root == r
                if new != lab[sel][0]:
                    lab[sel] = new; changed += 1
        if not changed:
            break
    # --- vertex heights
    nV = len(vv)
    zc = {cls: fields[cls].z(vv) for cls in ("road", "sidewalk", "terrain")}
    touch = np.zeros((nV, 4), bool)
    for code in (1, 2, 3):
        touch[np.unique(T[lab == code]), code] = True
    zterr = zc["terrain"].copy()
    zterr[touch[:, 2]] = zc["sidewalk"][touch[:, 2]]
    zterr[touch[:, 1]] = zc["road"][touch[:, 1]]           # road seam wins (vehicles drive onto shoulders)
    zv = {1: zc["road"], 2: zc["sidewalk"], 3: zterr}
    # --- merge per (class, tile)
    groups = defaultdict(list)
    for i, c in enumerate(cen):
        groups[(int(lab[i]), int(np.floor(c[0] / tile)), int(np.floor(c[1] / tile)))].append(i)
    out = []
    for (code, _, _), inds in groups.items():
        cls = LABELS[code]; Ts = T[inds]
        tot = float(tri_area[inds].sum())
        ls = _loops_from_tris(Ts, vv)
        areas = [parea(vv[np.array(l)]) for l in ls]
        if any(a <= 0 for a in areas) or abs(sum(areas) - tot) > 1e-3 * max(tot, 1):
            ls = [list(t) for t in Ts]
        for l in ls:
            l = np.array(l); p = vv[l]
            a = abs(parea(p))
            if a < min_area:
                continue
            out.append(poly_obj(f"{id_prefix}_{cls}_{len(out):05d}", cls, p, zv[code][l], thickness=th[cls],
                                provenance="fitted: LiDAR ground (robust field) on map/semi-GT outline"))
    mesh = dict(V=vv, T=T, label=lab, zv=zv)
    return out, mesh


def curb_strips(sc, fields, half_width=0.09, simplify=0.22, min_rise=0.05, max_rise=0.25, id_prefix="curb"):
    """Narrow curb ribbons along ad_ref curbs (adref['curbs'] polylines).  Top = road field + measured rise
    (median of curb-line z minus road z, clamped to [min_rise, max_rise]); thickness reaches below the road.
    No curbs in the reference (e.g. nuScenes) -> [].
    Source: waymo_11392.. build_ground.py (approxPolyDP .22, +-0.09 m ribbon, roadz+.14), DS SNIPPETS D2."""
    import cv2
    out = []
    road = fields["road"]
    for i, line in enumerate(sc.adref.get("curbs", []) or []):
        q = np.asarray(line, float)
        if len(q) < 2:
            continue
        rise = float(np.clip(np.median(q[:, 2] - road.z(q[:, :2])), min_rise, max_rise)) if q.shape[1] > 2 else min_rise
        q2 = cv2.approxPolyDP(q[:, :2].astype("float32"), simplify, False)[:, 0, :].astype(float)
        for j, (a, b) in enumerate(zip(q2[:-1], q2[1:])):
            d = b - a; L = np.linalg.norm(d)
            if L < 0.15:
                continue
            n = np.array([-d[1], d[0]]) / L * half_width
            p = np.array([a + n, b + n, b - n, a - n])
            out.append(poly_obj(f"{id_prefix}_{i}_{j}", "curb", p, road.z(p) + rise, thickness=0.16 + rise,
                                provenance=f"fitted: adref curb line, measured rise {rise:.2f} m"))
    return out


# ------------------------------------------------------------------ queries on the final ground
class Surface:
    """z lookup on ground poly objects (road / sidewalk / curb / ground / terrain): barycentric on each poly's Delaunay
    (or its plane when 3 vertices); where polys overlap the highest wins.  query(xy) -> z (NaN off the ground).
    Source: ground_tools.py Surface (waymo_11392.. fbfix)."""

    def __init__(self, objects, cats=GROUND_CATS):
        self.objs = [o for o in objects if o.get("category") in cats and "poly" in o]
        self.info = []
        for o in self.objs:
            p = np.asarray(o["poly"], float); tri = None
            if len(p) > 3:
                try:
                    tri = Delaunay(p[:, :2])
                except Exception:
                    tri = None
            self.info.append((p, tri))

    def query(self, xy, retid=False):
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
        z = np.full(len(xy), np.nan); ids = np.full(len(xy), -1)
        if not len(xy):
            return (z, ids) if retid else z
        tree = cKDTree(xy)
        for j, (p, tri) in enumerate(self.info):
            lo = p[:, :2].min(0) - 1e-7; hi = p[:, :2].max(0) + 1e-7
            ix = np.array(tree.query_ball_point((lo + hi) / 2, np.linalg.norm(hi - lo) / 2 + 1e-6), dtype=int)
            if not len(ix):
                continue
            ix = ix[np.all((xy[ix] >= lo) & (xy[ix] <= hi), axis=1)]
            if not len(ix):
                continue
            ix = ix[contains(p, xy[ix])]
            if not len(ix):
                continue
            if tri is None:
                co = np.linalg.lstsq(np.c_[p[:, :2], np.ones(len(p))], p[:, 2], rcond=None)[0]
                zz = np.c_[xy[ix], np.ones(len(ix))] @ co
            else:
                t = tri.find_simplex(xy[ix], tol=1e-6); ok = t >= 0; ix = ix[ok]; t = t[ok]
                b = np.einsum("nij,nj->ni", tri.transform[t, :2], xy[ix] - tri.transform[t, 2])
                w = np.c_[b, 1 - b.sum(1)]
                zz = np.sum(w * p[tri.simplices[t], 2], axis=1)
            upd = np.isnan(z[ix]) | (zz > z[ix])
            z[ix[upd]] = zz[upd]; ids[ix[upd]] = j
        return (z, ids) if retid else z

    def zfun(self, fallback):
        """Callable xy -> z: this surface, NaN filled by fallback(xy) (e.g. sc.ground_z or a HeightField.z)."""
        def f(xy):
            xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
            z = self.query(xy); bad = ~np.isfinite(z)
            if bad.any():
                z[bad] = fallback(xy[bad])
            return z
        return f


def stitch_seams(objects, tol=0.025, src=("road", "sidewalk", "curb"), dst=("terrain", "ground")):
    """Snap dst-poly vertices lying within tol of a src poly onto that poly's plane (closes cracks at class borders).
    Source: nuscenes_scene-0553 stitch_ground.py (err_c .0667->.0576, hole .0087->.0012) [DS SNIPPETS D5]."""
    S = [o for o in objects if o.get("category") in src and "poly" in o]
    if not S:
        return 0
    planes = []; boxes = []
    for o in S:
        a = np.asarray(o["poly"], float)
        planes.append(np.linalg.lstsq(np.c_[a[:, :2], np.ones(len(a))], a[:, 2], rcond=None)[0])
        boxes.append((a[:, :2].min(0) - tol, a[:, :2].max(0) + tol, a[:, :2]))
    n = 0
    for o in objects:
        if o.get("category") not in dst or "poly" not in o:
            continue
        for v in o["poly"]:
            xy = np.array(v[:2])
            for (b0, b1, a), pl in zip(boxes, planes):
                if np.all(xy >= b0) and np.all(xy <= b1):
                    d = _dist_point_poly(xy, a)
                    if d < tol:
                        v[2] = round(float(np.r_[xy, 1] @ pl), 5); n += 1; break
    return n


def _dist_point_poly(p, poly):
    a = poly; b = np.roll(poly, -1, axis=0); ab = b - a
    t = np.clip(np.sum((p - a) * ab, 1) / np.maximum(np.sum(ab * ab, 1), 1e-12), 0, 1)
    d = np.linalg.norm(a + t[:, None] * ab - p, axis=1).min()
    return 0.0 if contains(poly, p[None])[0] else float(d)


def ground_residuals(sc, objects, cell=5.0, min_pts=5, max_abs=1.5):
    """AD(c)-style locator: per class, signed / absolute residual (surface - LiDAR ground) over cell x cell medians,
    plus the LiDAR ground share not covered by any ground poly.  Points more than max_abs m off the surface are counted
    separately ('elevated' = roofs / bridges / car tops in the ground proxy - the ground must NOT follow them).
    Returns dict; compare with `blk ad` before trusting.
    Source: ground_tools.py __main__ (waymo_11392.. fbfix), DS SNIPPETS T1-a audit_ground.py."""
    surf = Surface(objects)
    G = sc.G
    z, idx = surf.query(G[:, :2], True)
    cat = np.array([surf.objs[i]["category"] if i >= 0 else "" for i in idx])
    rep = dict(uncovered_frac=float(np.isnan(z).mean()))
    for c in sorted(set(cat) - {""}):
        m = cat == c
        p = G[m].copy(); p[:, 2] = z[m] - p[:, 2]
        off = np.abs(p[:, 2]) > max_abs
        p = p[~off]
        cc = cell_medians(p, cell, min_pts)
        if len(cc):
            rep[c] = dict(n=int(m.sum()), n_far_off=int(off.sum()), cells=len(cc), signed_p10_50_90=np.quantile(cc[:, 2], [.1, .5, .9]).round(3).tolist(),
                          abs_p50_90=np.quantile(np.abs(cc[:, 2]), [.5, .9]).round(3).tolist())
    return rep
