#!/usr/bin/env python
"""FINAL121_v2 W1 module m_ground_edge: lattice ground fill (f16 step H apron = axis-aligned square terrain cells on one lattice)
with a staircase / comb outer edge, spikes, enclosed holes and linear-interpolation facets.

detect (zero token, geometry only):
  EDGE_STAIR   outer ring(s) of the ground union whose length is > 1.15 x the length of the same ring smoothed at 4 lattice cells
  GROUND_HOLE  enclosed holes of the ground union (area >= 1 m2) not covered >= 50 % by a building / wall footprint
  APRON_SPIKE  lattice nodes whose z differs > 0.6 m from the median of their 3x3 node neighbourhood
  ISO_CELL     lattice cells joined to the rest of the ground by <= 1 edge (comb teeth / islands)
fix:
  1. region = union of all ground slabs; each outer ring -> smoothed ring (0.5 m resampling, circular moving average over 4 cells,
     simplify 0.2 m); enclosed holes are filled; building / wall footprints are cut out again (buildings stand in their own hole).
  2. the lattice cells of that region not fully covered by the other (non-lattice) ground are the new fill (clipped to the region at the
     outer edge -> straight edges instead of 2 m steps); fully covered cells are not added (same rule as f16 step H).
  3. node heights: screened-Poisson smoothing of the old cell-corner heights (data weight 1, smoothness weight LAMBDA, i.e. ~4 cells),
     nodes next to the other ground pinned to their old height (seams unchanged), spike nodes and new nodes carry no data
     (harmonic fill from their neighbours).  Per-vertex z = bilinear of the nodes.
  The old lattice cells are replaced as a whole layer (same id scheme <prefix><cx>_<cy>, extra pieces of one cell _p<k>).
CLI: python m_ground_edge.py --in IN/scene.json --out OUTDIR --key K [--detect-only] [--frozen]
"""
import argparse, json, math, os, re, sys, time
from collections import Counter
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _w1_ground as W

GCD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks')
sys.path.insert(0, GCD)
CLIP_OTHER = os.environ.get("EDGE_CLIP_OTHER", "1") == "1"   # GM: cut partly covered cells to the uncovered part (EDGE_CLIP_OTHER=0 = old)
STAIR_RATIO = 1.15; SMOOTH_CELLS = 4; HOLE_MIN = 1.0; SPIKE = 0.6; LAMBDA = 8.0; MIN_LATTICE = 50; CLAMP = 0.03; H_DEFAULT = 2.0; CLOSE_R = 12.0; BAY_MIN = 20.0; SLOPE = 0.15
# I3: anchor conflicts.  SMAX = steepest slope two adjacent pinned lattice nodes may span (30 deg; D46 = 35 deg, > 1 m);
# STAND = standing fixtures whose foot is ground evidence; FOOT_DZ = foot used only within this of the old node height (not a floating
# or wall-mounted fixture); LID_R / LID_SPREAD = LiDAR ground disc and single-surface test for conflict nodes.
SMAX = 0.58; FOOT_DZ = 2.5; LID_R = 2.0; LID_MIN = 8; LID_SPREAD = 0.6
STAND = ("pole", "lamp", "streetlight", "street_light", "traffic_light", "traffic_sign", "sign", "hydrant", "bollard", "post", "tree", "trunk")
F16D = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
NB8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


def _shift(ny, nx, di, dj):
    return (slice(max(di, 0), ny + min(di, 0)), slice(max(dj, 0), nx + min(dj, 0)),
            slice(max(-di, 0), ny + min(-di, 0)), slice(max(-dj, 0), nx + min(-dj, 0)))


def foot_anchors(objs, gx, gy, H, val, has):
    """I3: standing fixtures (pole / lamp / sign / tree ...) -> (mask, z) of lattice nodes within 0.75 H of their footprint: the ground
    under a standing thing is at its foot.  Only feet within FOOT_DZ of the old ground there (floating / wall-mounted ones are no evidence)."""
    import shapely
    from shapely.ops import unary_union
    import gclib as GL
    m = np.zeros(gx.shape, bool); z = np.full(gx.shape, np.nan)
    for o in objs:
        c = str(o.get("category", "")).lower()
        if not any(t in c for t in STAND) or W.is_ground(o) or FG_is_bld(o):
            continue
        try:
            ps = GL.prims_of(o, static_only=False)
            if not ps:
                continue
            V = np.vstack([GL.prim_vertices(p) for p in ps]); zf = float(V[:, 2].min())
            fp = unary_union([GL.footprint(p).buffer(0) for p in ps]).buffer(0.75 * H)
        except Exception:
            continue
        mm = shapely.contains_xy(fp, gx, gy) & has & (np.abs(val - zf) <= FOOT_DZ)
        z[mm] = np.where(np.isfinite(z[mm]), np.minimum(z[mm], zf), zf); m |= mm
    return m, z


def pin_conflicts(val, pin, H):
    """I3: pinned nodes in an 8-neighbour pinned pair whose height difference is steeper than SMAX; returns (mask, lower bound):
    lower bound = min over its conflicting neighbours of (their z + SMAX * distance), i.e. the highest z that is not steep to them."""
    ny, nx = val.shape; conf = np.zeros_like(pin); lb = np.full(val.shape, np.inf)
    for di, dj in NB8:
        dd = H * (1.4142 if di and dj else 1.0); sy, sx, ty, tx = _shift(ny, nx, di, dj)
        a, b = val[ty, tx], val[sy, sx]; both = pin[ty, tx] & pin[sy, sx]
        hi = both & (a - b > SMAX * dd)                   # target node higher than its neighbour by more than SMAX
        conf[ty, tx] |= hi; conf[sy, sx] |= hi
        lb[ty, tx] = np.where(hi, np.minimum(lb[ty, tx], b + SMAX * dd), lb[ty, tx])
    return conf, lb


def lidar_nodes(key, gx, gy, mask):
    """I3: LiDAR ground z (p10 of the ground returns within LID_R, one surface only) at the masked nodes, nan elsewhere / no LiDAR."""
    out = np.full(gx.shape, np.nan)
    if not key or not mask.any():
        return out
    try:
        sys.path.insert(0, F16D)
        import f16_ground as FGr
        g = FGr.LidarGround(key)
        if g.kd is None:
            return out
        X = g.X; ii = np.flatnonzero(mask.ravel())
        for i, idx in zip(ii, g.kd.query_ball_point(np.c_[gx.ravel()[ii], gy.ravel()[ii]], LID_R)):
            if len(idx) < LID_MIN:
                continue
            zz = X[idx, 2]; p10, p60 = np.percentile(zz, [10, 60])
            if p60 - p10 <= LID_SPREAD:
                out.ravel()[i] = p10
    except Exception:
        pass
    return out


def lattice_cells(scene):
    return W.lattice_cells(scene)


def FG_is_bld(o):
    c = str(o.get("category", "")).lower()
    return any(t in c for t in ("building", "house", "wall", "facade")) and not ("poly" in o and not o.get("height"))


def bld_union(scene):
    import gclib as G
    from shapely.ops import unary_union
    fp = []
    for o in scene["objects"]:
        c = str(o.get("category", "")).lower()
        if not any(t in c for t in ("building", "wall", "house", "facade")):
            continue
        if "poly" in o and o.get("kind") == "stuff" and not o.get("height"):
            continue
        try:
            for p in G.prims_of(o, static_only=False):
                g = G.footprint(p)
                if g is not None and not g.is_empty:
                    fp.append(g.buffer(0))
        except Exception:
            continue
    return unary_union(fp) if fp else None


def ground_union(scene, skip=()):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    gs = []
    for k, o in enumerate(scene["objects"]):
        if k in skip or not W.is_ground(o):
            continue
        g = Polygon(W.poly3(o)[:, :2])
        gs.append(g if g.is_valid else g.buffer(0))
    return unary_union(gs).buffer(0.02).buffer(-0.02) if gs else None


def overlay_union(scene):
    """GM (D44): flat stuff slabs that are not W.GROUND_CATS (crosswalk, marking, curb ...): drawn on top of / instead of the ground."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    gs = []
    for o in scene["objects"]:
        if o.get("kind") == "stuff" and "poly" in o and not o.get("height") and not W.is_ground(o) and str(o.get("category", "")).lower() in OVERLAY_CATS:
            g = Polygon(W.poly3(o)[:, :2]); gs.append(g if g.is_valid else g.buffer(0))
    return unary_union(gs).buffer(0.02).buffer(-0.02) if gs else None


OVERLAY_CATS = {"crosswalk", "marking", "roadmarking", "curb", "ped_crossing", "median", "island"}


def ground_bld(U, B):
    """ground union + the building footprints standing at it (<= 2 m): the ground has to reach every building it surrounds, so a gap
    ground | building (courtyard, strip along a facade) is a hole of this union."""
    from shapely.ops import unary_union
    if B is None or U is None:
        return U
    near = [b for b in _polys(B) if b.distance(U) <= 2.0]
    return unary_union([U] + near).buffer(0) if near else U


def closed(G):
    """morphological closing (CLOSE_R): bays / courtyards / gaps between the ground and its buildings narrower than 2 CLOSE_R."""
    return G.buffer(CLOSE_R, quad_segs=4).buffer(-CLOSE_R, quad_segs=4).buffer(0) if G is not None else None


def smooth_ring(ring, H):
    from shapely.geometry import LineString, Polygon
    L = LineString(ring.coords); n = max(int(L.length / 0.5), 8)
    pts = np.array([L.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, n, endpoint=False)])
    w = max(int(SMOOTH_CELLS * H / 0.5), 3) | 1
    k = np.ones(w) / w; pad = w // 2
    xs = np.convolve(np.r_[pts[-pad:, 0], pts[:, 0], pts[:pad, 0]], k, "valid")
    ys = np.convolve(np.r_[pts[-pad:, 1], pts[:, 1], pts[:pad, 1]], k, "valid")
    g = Polygon(np.c_[xs, ys]).buffer(0).simplify(0.2)
    return g


def _polys(g):
    if g is None or g.is_empty:
        return []
    return [g] if g.geom_type == "Polygon" else [x for x in getattr(g, "geoms", []) if x.geom_type == "Polygon"]


def node_field(scene, H, idx):
    """old corner heights on the lattice nodes: {(a, b): z} with node = (a*H, b*H) ... nodes at multiples of H."""
    acc = {}
    for k in idx:
        for x, y, z in scene["objects"][k]["poly"]:
            key = (int(round(x / H)), int(round(y / H)))
            acc.setdefault(key, []).append(z)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def detect(scene, ctx=None):
    from shapely.geometry import Polygon
    hits = []
    H, idx = lattice_cells(scene)
    U = ground_union(scene)
    B = bld_union(scene)
    for g in _polys(U):
        if g.area < 50:
            continue
        if True:
            s = smooth_ring(g.exterior, H or H_DEFAULT)
            if s.length > 0 and g.exterior.length / max(s.exterior.length if s.geom_type == "Polygon" else s.length, 1e-6) > STAIR_RATIO:
                hits.append(dict(kind="EDGE_STAIR", area=round(g.area), ratio=round(g.exterior.length / s.length, 3)))
    GB = ground_bld(U, B)
    OV = overlay_union(scene)                  # GM: overlays (crosswalk / marking / curb) cover the ground too
    if GB is not None:
        bay = closed(GB).difference(GB)
        if B is not None:
            bay = bay.difference(B)
        if OV is not None:
            bay = bay.difference(OV)
        for q in _polys(bay):
            if q.area >= BAY_MIN:
                hits.append(dict(kind="GROUND_BAY", area=round(q.area, 1), xy=[round(v, 1) for v in q.representative_point().coords[0]]))
    for g in _polys(GB):
        for r in g.interiors:
            h = Polygon(r)
            if h.area < HOLE_MIN:
                continue
            un = h.difference(B) if B is not None else h
            if OV is not None:
                un = un.difference(OV)
            if un.area >= HOLE_MIN:
                hits.append(dict(kind="GROUND_HOLE", area=round(un.area, 1), xy=[round(v, 1) for v in un.representative_point().coords[0]]))
    if H:
        Z = node_field(scene, H, idx)
        for (a, b), z in Z.items():
            nb = [Z[(a + i, b + j)] for i in (-1, 0, 1) for j in (-1, 0, 1) if (i or j) and (a + i, b + j) in Z]
            if len(nb) >= 3 and abs(z - np.median(nb)) > SPIKE:
                hits.append(dict(kind="APRON_SPIKE", xy=[a * H, b * H], dz=round(z - float(np.median(nb)), 2)))
        cc = set()
        for k in idx:
            P = W.poly3(scene["objects"][k]); x0, y0 = P[:, 0].min(), P[:, 1].min(); cc.add((int(round(x0 / H)), int(round(y0 / H))))
        nonl = ground_union(scene, skip=set(idx))
        import shapely
        if nonl is not None:
            shapely.prepare(nonl)
        for (i, j) in cc:
            nn = sum((i + di, j + dj) in cc for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)))
            if nn <= 1:
                cx, cy = (i + 0.5) * H, (j + 0.5) * H
                touch = nonl is not None and nonl.distance(shapely.geometry.Point(cx, cy)) < 0.6 * H
                if not touch:
                    hits.append(dict(kind="ISO_CELL", xy=[cx, cy], nbrs=nn))
    return hits


def _simple(g, x0, y0, size, depth=0):
    """GM: polygons of g in the cell; one with an island (interior ring) is split into quarter cells (<= 3 levels) so every slab is a
    simple polygon the renderer can ear-clip; anything left with an island at the last level is dropped (< 1/64 cell)."""
    from shapely.geometry import box
    out = []
    for p in _polys(g):
        if not len(p.interiors):
            out.append(p); continue
        if depth >= 3:
            continue
        h = size / 2
        for dx in (0, h):
            for dy in (0, h):
                out += _simple(p.intersection(box(x0 + dx, y0 + dy, x0 + dx + h, y0 + dy + h)), x0 + dx, y0 + dy, h, depth + 1)
    return out


def fix(scene, ctx=None):
    import shapely
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union
    t0 = time.time(); log = dict(module="m_ground_edge")
    h0 = detect(scene); log["before"] = dict(Counter(h["kind"] for h in h0))
    H, idx = lattice_cells(scene)
    if not H:                                  # no lattice fill layer yet: holes / outer edge are filled with a new one on the 2 m lattice
        H, idx = H_DEFAULT, []
    objs = scene["objects"]; sidx = set(idx)
    pre = "w1a_" if not idx else Counter(re.match(r"^(.*?_)-?\d+_-?\d+$", objs[k]["id"]).group(1) if re.match(r"^(.*?_)-?\d+_-?\d+$", objs[k]["id"]) else "w1a_" for k in idx).most_common(1)[0][0]
    tmpl = {kk: v for kk, v in objs[idx[0]].items() if kk not in ("id", "poly", "provenance")} if idx else dict(category="terrain", kind="stuff", thickness=0.3)
    prov0 = objs[idx[0]].get("provenance") if idx else {"extent": "m_ground_edge: lattice fill of enclosed holes / outer edge (no f16 apron layer present)"}
    prov0 = dict(prov0) if isinstance(prov0, dict) else {"orig": prov0}
    U = ground_union(scene); B = bld_union(scene)
    nonl = ground_union(scene, skip=sidx)
    # 1. region: smoothed outer rings, holes filled, buildings cut out
    parts = []
    for g in _polys(closed(ground_bld(U, B))):
        if g.area < 4 * H * H:
            parts.append(Polygon(g.exterior)); continue
        s = smooth_ring(g.exterior, H)
        parts.append(unary_union(_polys(s) + [Polygon(g.exterior).buffer(-SMOOTH_CELLS * H / 2)]))   # smoothing never opens the interior
    reg = unary_union(parts)
    if B is not None:
        reg = reg.difference(B)
    reg = reg.buffer(0)
    # 2. lattice cells of the region not fully covered by the other ground
    shapely.prepare(reg)
    if nonl is not None:
        shapely.prepare(nonl)
    other = [o for k, o in enumerate(objs) if k not in sidx and W.is_ground(o)]
    top = W.top_sampler(other)
    from shapely import STRtree
    ogeo = [Polygon(W.poly3(o)[:, :2]).buffer(0) for o in other]; otree = STRtree(ogeo)
    pieces = []; nclip = 0
    for i, j, kp, q in W.lattice_pieces(reg, H):
        cx, cy = (j + 0.5) * H, (i + 0.5) * H     # f16 step H rule: a cell fully covered (5 samples) by other ground is not filled
        smp = np.array([[cx + dx * H, cy + dy * H] for dx, dy in ((0, 0), (-.45, -.45), (.45, -.45), (-.45, .45), (.45, .45))])
        if np.isfinite(top(smp)).all():
            cand = [ogeo[c] for c in otree.query(q)]
            if not cand or q.difference(unary_union(cand)).area < 0.01 * H * H:
                continue                           # really covered (no crack left between the other slabs)
        if CLIP_OTHER and nonl is not None and q.intersects(nonl):
            # GM (D73 EDGE_POKE): a partly covered cell is cut to the part NOT under the other ground, so the fill keeps the original
            # road / sidewalk / curb boundary exactly; before, the whole 2 m cell lay under the street slab and its slanted face (free outer
            # nodes higher than the clamped ones) poked up through the road edge as a row of grey sawtooth triangles.
            q2 = q.difference(nonl)
            for qq in _simple(q2, j * H, i * H, H):
                if qq.area >= 0.01:
                    pieces.append((i, j, kp, qq))
            nclip += 1
            continue
        pieces.append((i, j, kp, q))
    # 3. node heights: screened Poisson on the lattice nodes covering the pieces
    Z0 = node_field(scene, H, idx) if idx else {}
    I = [i for i, _, _, _ in pieces]; J = [j for _, j, _, _ in pieces]
    if not pieces:
        log.update(skipped="empty region", after=log["before"]); return scene, log
    i0, i1, j0, j1 = min(I) - 1, max(I) + 2, min(J) - 1, max(J) + 2
    ny, nx = i1 - i0 + 1, j1 - j0 + 1
    val = np.zeros((ny, nx)); has = np.zeros((ny, nx), bool)
    for (a, b), z in Z0.items():
        if j0 <= a <= j1 and i0 <= b <= i1:
            val[b - i0, a - j0] = z; has[b - i0, a - j0] = True
    # spike nodes lose their data
    spk = 0
    for (a, b), z in Z0.items():
        if not (j0 <= a <= j1 and i0 <= b <= i1):
            continue
        nb = [Z0[(a + u, b + v)] for u in (-1, 0, 1) for v in (-1, 0, 1) if (u or v) and (a + u, b + v) in Z0]
        if len(nb) >= 3 and abs(z - np.median(nb)) > SPIKE:
            has[b - i0, a - j0] = False; spk += 1
    # pinned nodes: next to the other ground
    gx, gy = np.meshgrid((j0 + np.arange(nx)) * H, (i0 + np.arange(ny)) * H)
    pin = np.zeros((ny, nx), bool)
    if nonl is not None:
        d = shapely.distance(nonl, shapely.points(gx.ravel(), gy.ravel())).reshape(ny, nx)
        pin = has & (d <= 0.75 * H)
    zt = top(np.c_[gx.ravel(), gy.ravel()]).reshape(ny, nx); cov = np.isfinite(zt)    # nodes under other ground: its top - 3 cm
    val[cov] = zt[cov] - CLAMP; has |= cov; pin |= cov
    # I3: anchor conflicts.  (a) standing fixtures' feet anchor the fill under them (0892: lamp foot = LiDAR sidewalk, the fill
    # was pulled 2 m under it).  (b) two pinned nodes too steep to each other (fill pinned between two ground slabs at different heights
    # -> D46 connecting ramp): the higher one is not held -- it takes the LiDAR ground if there is one, else the lower anchor + SMAX * d.
    # Nodes under other ground stay pinned but lower (hidden under that slab); free-edge pins are released to soft data.  No cell removed.
    key = (ctx or {}).get("key"); nfoot = nconf = nrel = nlid = 0
    fm, fz = foot_anchors(objs, gx, gy, H, val, has)
    add = fm & ~cov
    if add.any():
        val[add] = fz[add] - CLAMP; pin |= add; nfoot = int(add.sum())
    lidz = None
    for _it in range(4):
        conf, lb = pin_conflicts(val, pin, H)
        hi = conf & np.isfinite(lb)
        if not hi.any():
            break
        if lidz is None:
            lidz = lidar_nodes(key, gx, gy, conf | np.isfinite(lb))
        t = np.where(np.isfinite(lidz) & (lidz < val), np.maximum(lidz, lb - 2 * SMAX * H), lb)   # LiDAR first, never steep again
        t = np.minimum(t, val)
        nconf += int(hi.sum()); nlid += int((hi & np.isfinite(lidz)).sum())
        val[hi] = t[hi]
        rel = hi & ~cov & ~fm                             # free-edge pins released (soft data), under-slab / foot pins stay
        pin[rel] = False; nrel += int(rel.sum())
    # nodes with no data and no old value: seed with nearest old value (only the regulariser start; weight 0)
    if (~has).any() and has.any():
        from scipy.spatial import cKDTree
        t = cKDTree(np.c_[gx[has], gy[has]]); _, q = t.query(np.c_[gx[~has], gy[~has]])
        val[~has] = val[has][q]
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    N = ny * nx; idg = np.arange(N).reshape(ny, nx)
    w = np.where(pin, 1e6, np.where(has, 1.0, 0.0)).ravel()
    rows, cols, data = [], [], []
    for di, dj in ((1, 0), (0, 1)):
        a = idg[:ny - di, :nx - dj].ravel(); b = idg[di:, dj:].ravel()
        rows += list(a) + list(b) + list(a) + list(b); cols += list(a) + list(b) + list(b) + list(a)
        data += [LAMBDA] * (2 * len(a)) + [-LAMBDA] * (2 * len(a))
    A = sp.csr_matrix((data, (rows, cols)), shape=(N, N)) + sp.diags(w + 1e-6)
    Zs = sl.spsolve(A.tocsc(), w * val.ravel() + 1e-6 * val.ravel()).reshape(ny, nx)
    # slope envelope: fill terrain may rise / fall at most SLOPE away from what holds it (other ground, building bottoms):
    # Lipschitz envelopes from the anchor nodes (8-neighbour chamfer), the smoothed field is clipped into them (curled edges / spikes)
    anc = pin.copy(); av = np.where(pin, val, np.nan)
    for o in objs:
        if not FG_is_bld(o):
            continue
        try:
            import gclib as GL
            ps = GL.prims_of(o, static_only=False)
            if not ps:
                continue
            Vb = np.vstack([GL.prim_vertices(p) for p in ps]); zb = float(Vb[:, 2].min())
            fpb = unary_union([GL.footprint(p).buffer(0) for p in ps]).buffer(H)
            m_ = shapely.contains_xy(fpb, gx, gy) & ~cov
            av[m_] = np.where(np.isfinite(av[m_]), np.minimum(av[m_], zb - CLAMP), zb - CLAMP); anc |= m_
        except Exception:
            continue
    up = np.where(anc, av, np.inf); lo = np.where(anc, av, -np.inf)
    steps = [((1, 0), H), ((-1, 0), H), ((0, 1), H), ((0, -1), H), ((1, 1), H * 1.4142), ((1, -1), H * 1.4142), ((-1, 1), H * 1.4142), ((-1, -1), H * 1.4142)]
    for it in range(max(ny, nx)):
        u0, l0 = up.copy(), lo.copy()
        for (di, dj), dd in steps:
            sy = slice(max(di, 0), ny + min(di, 0)); ty = slice(max(-di, 0), ny + min(-di, 0))
            sx = slice(max(dj, 0), nx + min(dj, 0)); tx = slice(max(-dj, 0), nx + min(-dj, 0))
            up[ty, tx] = np.minimum(up[ty, tx], up[sy, sx] + SLOPE * dd); lo[ty, tx] = np.maximum(lo[ty, tx], lo[sy, sx] - SLOPE * dd)
        if np.array_equal(u0, up) and np.array_equal(l0, lo):
            break
    ok = np.isfinite(up) & np.isfinite(lo) & (lo <= up)
    bad = np.isfinite(up) & np.isfinite(lo) & (lo > up) & ~pin    # I3: anchor conflict in the envelope -> the lower envelope (no ramp up)
    n_envc = int((bad & (Zs > up + 0.05)).sum())
    Zc = np.where(ok, np.clip(Zs, lo, up), Zs);   # I3: lowering to the lower envelope at lo>up tried -> pits (5614 dz 331 m), off; conflicts are resolved at the pins
    n_envc = 0; n_env = int((np.abs(Zc - Zs) > 0.05).sum()); Zs = Zc
    # 4. new layer
    keep = [o for k, o in enumerate(objs) if k not in sidx]
    seen = Counter(); new = []; nclamp = [0]; ndrop = [0]
    prov = dict(prov0); prov["w1_edge"] = ("m_ground_edge: lattice fill re-cut to the smoothed outer edge, enclosed holes filled, node heights "
                                          f"screened-Poisson smoothed (lambda {LAMBDA}), seams to other ground pinned")
    for i, j, kpart, q in pieces:
        xy = W.ring_xy(q); z = W.bilinear(Zs, j0 * H, i0 * H, H, xy)
        zt = top(xy); lo = np.isfinite(zt) & (z > zt - CLAMP); z = np.where(lo, zt - CLAMP, z); nclamp[0] += int(lo.sum())
        cx, cy = int(round((j + 0.5) * H)), int(round((i + 0.5) * H))
        nid = f"{pre}{cx}_{cy}"; seen[nid] += 1
        if seen[nid] > 1:
            nid = f"{nid}_p{seen[nid] - 1}"
        pl = W.valid_ring(xy, z)
        if not __import__('gm_rings').ring_ok(pl, q):                          # GM (gm_rings): cut pieces that fail the rounding check are covered by triangles, not dropped
            import gm_rings as GRG
            def zf(xy_, Zs=Zs):
                z_ = W.bilinear(Zs, j0 * H, i0 * H, H, xy_); zt_ = top(xy_); lo_ = np.isfinite(zt_) & (z_ > zt_ - CLAMP)
                return np.where(lo_, zt_ - CLAMP, z_)
            pls, _nt = GRG.cover_rings(q, zf)
            if not pls:
                ndrop[0] += 1; continue
            for r_, pl_ in enumerate(pls):
                o = dict(tmpl); o.update(id=nid if r_ == 0 else f"{nid}_g{r_}", poly=pl_, provenance=prov); new.append(o)
            continue
        o = dict(tmpl); o.update(id=nid, poly=pl, provenance=prov)
        new.append(o)
    scene = dict(scene, objects=keep + new)
    h1 = detect(scene)
    log.update(gm_clipped_cells=nclip, lattice_H=H, cells_before=len(idx), cells_after=len(new), area_before=round(len(idx) * H * H), area_after=round(sum(Polygon(np.asarray(o["poly"])[:, :2]).area for o in new)),
               spike_nodes=spk, envelope_clipped_nodes=n_env, i3_foot_nodes=nfoot, i3_conflict_nodes=nconf, i3_released_pins=nrel, i3_lidar_nodes=nlid, i3_envelope_conflict_lowered=n_envc, clamped_vertices=nclamp[0], dropped_degenerate=ndrop[0], pinned_nodes=int(pin.sum()), max_dz_vs_old=round(float(np.max(np.abs((Zs - val)[has]))) if has.any() else 0.0, 3),
               after=dict(Counter(h["kind"] for h in h1)), secs=round(time.time() - t0, 1))
    return scene, log


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True); ap.add_argument("--detect-only", action="store_true"); ap.add_argument("--frozen", action="store_true")
    a = ap.parse_args(); sc = W.load(a.inp)
    if a.detect_only:
        h = detect(sc); print(json.dumps(dict(key=a.key, module="m_ground_edge", n=len(h), by_kind=dict(Counter(x["kind"] for x in h))))); return
    W.save_guard(a.out)
    sc2, log = fix(sc, dict(key=a.key))
    log.update(key=a.key, inp=a.inp, frozen=a.frozen)
    json.dump(sc2, open(os.path.join(a.out, "scene.json"), "w"))
    json.dump(log, open(os.path.join(a.out, "m_ground_edge_log.json"), "w"), indent=1)
    print(json.dumps({k: log.get(k) for k in ("key", "before", "after", "cells_before", "cells_after", "area_before", "area_after", "spike_nodes", "max_dz_vs_old", "i3_foot_nodes", "i3_conflict_nodes", "i3_released_pins", "i3_lidar_nodes", "i3_envelope_conflict_lowered", "secs")}))


if __name__ == "__main__":
    main()
