#!/usr/bin/env python
"""m_ground_rebuild_ds (G12-ground): DS port of GR1 m_ground_rebuild_w.py (= m_ground_rebuild_next.py, GR1 v14, stable per GR1 notes
+ m_ground_carry + m_ground_reland in ONE chain module (the chain runner gives one --in; carry/reland --ref = that --in = the DS scene
itself, never a gold scene).  Differences to GR1 (input policy only, no logic change otherwise):
  * map polygons read from the DS-owned copies g4/g12/mods/ground_inputs/{map,gr2}/<key>.json (byte copies of the official-map footprints
    GM/C7/MAP/gt_footprints_nullfixed and the GR2 Waymo polygons, made by prep_ground_inputs_g12.py with sha256 MANIFEST);
  * NO _adref consensus (v2far/_adref = the evaluator's dense ground, not a generator input under the DS policy);
  * NO D77 derived_active snap (GM/C7/D77 validation masks are not on the allowed list);
  * staging LiDAR path via the DS policy (default_ds_staging()); runs under the DS generator boundary (audit hook, empty PATCH_DIR).
  python m_ground_rebuild_ds.py --in DS/scene.json --key KEY --out OUTDIR [--frozen] [--guard]   -> OUTDIR/scene.json (+ logs)
  --guard (G12-ground, DS strict-gate classes; default off = plain port):
    G1 road never newly under a standing entity: static non-ground entities (not moving tracks) whose footprint was NOT on the input scene's
       old road get road+curb replaced under footprint + GUARD_BUF by terrain pieces at the SAME road-field height (no hole, no step; convex
       pieces of each cut component, no lattice -> no slivers; components < GUARD_AMIN m2 are left as road); per-entity log;
    G2 new floaters landed: static entities that stood on the old ground (gap <= 0.3 m) or had no old ground under them and now hover
       0.3 .. GUARD_MAXDZ (3) m over the rebuilt ground are lowered onto it (vegetation: trunk extended down, crown kept = GR1 trunk_only);
       > 3 m: not moved, logged as suspicious.  Per-entity log (id, category, dz, rule).
    G1 uses the CONTACT footprint (vertices within 0.3 m of the entity's lowest point), never the crown / whole hull.
    G3 carriageway gap (CW_GAP; 'painted hatch area is not an island'): a non-road, non-walkway component whose outline runs mostly along the
       road (>= CW_ADJ), whose LiDAR ground returns are paved (>= CW_PAVED) with no kerb step (|dz| < CW_STEP vs the paved road ring; (15 cm branch removed; a step >= 8 cm becomes a thin raised kerb at the LiDAR step, rest road)
       ) and with no
       standing-entity contact inside -> road (same road field, no curb).  Real islands (step / unpaved / trees, poles) stay.
  --detect-cwgap: detector only on any scene (terrain/sidewalk pieces vs road+curb pieces) -> OUT/cwgap.json, no scene written.
-------- original GR1 docstring --------
m_ground_rebuild (GR1,; generic, no scene ids).  Clean one-shot rebuild of the ground layer of a gold scene.

Class: curb "sawtooth" -- the road / sidewalk / curb outlines follow 2 m fill cells as stair steps, because the ground is a patchwork of
~20k caps stacked by many repair rounds.  Patching it cannot fix the outlines, so inside a working region the ground is rebuilt from the
official map + LiDAR, once:
  region   = camera-path convex hull buffered by ROI_BUF (+PAD) (= the map ROI of the GT footprints; the GT drivable polygon lies inside it).
             Outside: the old ground is kept; caps crossing the region boundary are clipped (outside part kept, own heights).
  road     = GT drivable polygon (+ carpark area), plus old road footprint in the thin seam ring (road keeps running across the seam).
  curb     = continuous strip of width CURB_W just outside the drivable boundary (not towards carparks), top = adjacent sidewalk / terrain
             height clamped to road + [CURB_MIN, CURB_MAX]; a few cell-cut pieces per boundary run sharing one surface_group.
  sidewalk = GT walkway polygon minus road / curb.
  terrain  = everything else in the region.
  heights  = per-class smooth fields on a 1 m raster: median of the class's (ghost-filtered) LiDAR ground returns within 1.5 m, harmonic
             fill between them, Gaussian smoothing; sidewalk near the road never below road + CURB_MIN; near the seam blended to the old
             ground surface.  So vertices sit on the LiDAR ground (D45), no steep slabs (D46).
  pieces   = class polygon cut on a CELL m lattice (interior lines only; outlines are the map polygons) then split into convex pieces
             (constrained Delaunay + greedy convex merge) -> the renderer's ear clip never fans (D42 / D74).  The class polygons partition
             the region with no overlap, so nothing pokes through the street (EDGE_POKE) and no terrain / sidewalk lies in drivable (D77).
  markings = existing crosswalk / marking entities kept, re-draped onto the new surface (+MARK_UP).
Every non-ground object is untouched.
  python m_ground_rebuild.py --in scene.json --key KEY --out OUTDIR
Acceptance: absolute ground checks D42 = D45 = D46 = D74 = EDGE_POKE = D77 = 0, non-ground checks not worse.
"""
import argparse, json, math, os, sys, time
import numpy as np
import shapely
import shapely.geometry
from shapely.geometry import Polygon, MultiPoint, shape, box
from shapely.ops import unary_union
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, median_filter

MOD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, MOD)
import _w1_ground as W

MAPD = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs/map')
ADREF = None   # DS: evaluator dense ground not used
GR2 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs/gr2')
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'))
from _ds_input_policy import default_ds_staging
STG = default_ds_staging()
LG_CLS = ("road", "sidewalk", "terrain", "ground", "parking", "other_ground", "lane_marking", "crosswalk", "curb")
ROI_BUF = float(os.environ.get('GR_ROI_BUF', '80')); PAD = 0.5; SEAM = 1.5
FAR_BUF = float(os.environ.get('GR_FAR_BUF', '220')); FAR_RES = 4.0; FAR_CELL = 8.0; FAR_SLOPE = 0.25   # far apron: fill what the orbit sees beyond the region
CELL = float(os.environ.get('GR_CELL', '4')); RES = 1.0; R_PTS = 1.5; N_PTS = 5; SIGMA = 1.0
WALK_OPEN = 0.5; SNAP_DRV = 1.0; CURB_W = 0.2; CURB_MIN = 0.06; CURB_MAX = 0.25; SIDE_CLAMP_R = 2.0; MARK_UP = 0.02; EPS = 5e-3; GRID = 1e-3; BLEND = 4.0
SLOPE = dict(road=0.25, sidewalk=0.35, terrain=0.6)   # max gradient of each field (D46: no slab > 35 deg)
GHOST_R = 2.0; GHOST_DZ = 1.5; GHOST_N = 5; GHOST_R2 = 8.0; ML_DZ = 1.0; ML_N = 8; ML_AMIN = 20.0; LG_ITERS = 4; LG_FRAC = 0.8; VFIX_MAX = 1.5; FB_D = 3.0; TER_PCT = 25; ST_PCT = 25   # low percentiles: vehicle / canopy returns mislabelled as ground sit above it
G1CUT = []; KERBS = []
G1_ON = [True]   # G14-gr13: lane GR13 v14k runs G2 + G3 (8 cm CW_GAP + thin kerb) without G1
CW_ADJ = 0.6; CW_PAVED = 0.6; CW_STEP = 0.08; KERB_R = 0.15; KERB_WMAX = 0.6; KERB_AMIN = 0.3   # step >= 8 cm = real kerb (G13)
CW_NMIN = 10; CW_AMIN = 1.0
GUARD = [False]; GUARD_BUF = 0.4; GUARD_MAXDZ = 3.0; GUARD_FLOAT = 0.3; GUARD_AMIN = 0.2
THICK = dict(road=0.15, sidewalk=0.3, terrain=0.3, curb=0.4)
REMOVE = set(W.GROUND_CATS) | {"curb"}
DRAPE = {"crosswalk", "ped_crossing", "marking", "lane_marking"}


def poly3(o):
    p = o.get('poly')
    return np.asarray(json.loads(p) if isinstance(p, str) else p, float)


def polys(g, amin=1e-3):
    if g is None or g.is_empty:
        return []
    if g.geom_type == 'Polygon':
        return [g] if g.area >= amin else []
    return [p for q in getattr(g, 'geoms', []) for p in polys(q, amin)]


def is_convex(p):
    return abs(p.convex_hull.area - p.area) < 1e-6 * max(p.area, 1e-3) and not p.interiors


def convex_pieces(p):
    """polygon (holes allowed) -> convex pieces: constrained Delaunay, then greedy merge of neighbours while the union stays convex"""
    if is_convex(p):
        return [p]
    tris = [t for t in shapely.constrained_delaunay_triangles(p).geoms if t.area > 1e-8]
    out = []
    while tris:
        cur = tris.pop(0); grown = True
        while grown:
            grown = False
            for i, t in enumerate(tris):
                if cur.intersection(t).length > 1e-6:
                    u = cur.union(t)
                    if u.geom_type == 'Polygon' and is_convex(u):
                        cur = u.simplify(0); tris.pop(i); grown = True; break
        out.append(cur)
    return out


class Field:
    """smooth height field on a 1 m raster; bilinear sampling"""
    def __init__(self, Z, x0, y0):
        self.Z, self.x0, self.y0 = Z, x0, y0

    def __call__(self, xy):
        return W.bilinear(self.Z, self.x0, self.y0, RES, np.atleast_2d(np.asarray(xy, float)))


def lidar_ground(key):
    f = f"{STG}/{key}/materials/points_static_sem.npz"
    d = np.load(f); cls = [str(x) for x in d["seg_classes"]]
    ids = [i for i, c in enumerate(cls) if c in LG_CLS]
    m = np.isin(d["sem"], ids); X = d["xyz"][m].astype(np.float64); lab = np.array(cls, dtype=object)[d["sem"][m]]
    kd = cKDTree(X[:, :2]); keep = np.ones(len(X), bool)             # same ghost filter as m_ground_z.LG (D45 detector)
    for s0 in range(0, len(X), 20000):
        nb = kd.query_ball_point(X[s0:s0 + 20000, :2], GHOST_R)
        for j, idx in enumerate(nb):
            if len(idx) >= GHOST_N and X[s0 + j, 2] - np.percentile(X[idx, 2], 5) > GHOST_DZ:
                keep[s0 + j] = False
    X, lab = X[keep], lab[keep]; n1 = int((~keep).sum())
    kd = cKDTree(X[:, :2]); keep = np.ones(len(X), bool)             # wide pass: isolated high "ground" returns (canopy / rain ghosts with no
    for s0 in range(0, len(X), 20000):                                # low return within 2 m) against the lowest returns within 8 m
        nb = kd.query_ball_point(X[s0:s0 + 20000, :2], GHOST_R2)
        for j, idx in enumerate(nb):
            if len(idx) >= 10 and X[s0 + j, 2] - np.percentile(X[idx, 2], 5) > GHOST_DZ:
                keep[s0 + j] = False
    return X[keep], lab[keep], n1 + int((~keep).sum())


def node_median(X, nodes, pct=50, r=None):
    val = np.full(len(nodes), np.nan)
    if len(X) < N_PTS:
        return val
    kd = cKDTree(X[:, :2])
    for i, idx in enumerate(kd.query_ball_point(nodes, r or R_PTS)):
        if len(idx) >= N_PTS:
            val[i] = np.percentile(X[idx, 2], pct)
    return val


def limit_slope(Z, s, iters=8):
    """nodes steeper than s (and a growing ring around them) are re-solved as a harmonic membrane from the non-steep nodes; robust to
    isolated spikes (they are steep on every side -> replaced by their surroundings); unchanged where Z is already smooth"""
    from scipy.ndimage import binary_dilation
    for it in range(iters):
        gy, gx = np.gradient(Z, RES)
        bad = np.hypot(gx, gy) > s
        if not bad.any():
            break
        bad = binary_dilation(bad, iterations=it + 1)
        if bad.all():
            break
        Z = W.membrane(~bad, Z, bad)
    return Z


def _limit_coarse(Z):
    """slope limit on the FAR_RES grid (same rule as limit_slope, gradient in m/m)"""
    from scipy.ndimage import binary_dilation
    for it in range(30):
        gy, gx = np.gradient(Z, FAR_RES); bad = np.hypot(gx, gy) > FAR_SLOPE
        if not bad.any():
            break
        bad = binary_dilation(bad, iterations=it + 1)
        if bad.all():
            break
        Z = W.membrane(~bad, Z, bad)
    return Z


def build_field(known_val, shape_, fallback=None):
    """known_val: (H*W,) with nan = unknown.  fallback (optional) fills nodes far from any measurement before the harmonic solve."""
    v = known_val.reshape(shape_).copy()
    if fallback is not None:
        fb = fallback.reshape(shape_)
        m = ~np.isfinite(v) & np.isfinite(fb); v[m] = fb[m]
    known = np.isfinite(v)
    if not known.any():
        return np.zeros(shape_)
    init = np.where(known, v, np.nanmedian(v))
    Z = W.membrane(known, init, ~known)
    return gaussian_filter(Z, SIGMA, mode='nearest')


def ring_z(p, zf):
    xy = np.asarray(p.exterior.coords)[:-1]
    if not p.exterior.is_ccw:
        xy = xy[::-1]
    return W.valid_ring(xy, zf(xy))


LOST = [0]


def tile(C, zf, cell=CELL, convex=True):
    """class polygon -> list of [[x,y,z]] rings: lattice cut (interior lines), convex pieces"""
    out = []
    if C.is_empty:
        return out
    x0, y0, x1, y1 = C.bounds
    i0, j0 = math.floor(x0 / cell), math.floor(y0 / cell)
    cells = [box(i * cell, j * cell, (i + 1) * cell, (j + 1) * cell) for i in range(i0, math.ceil(x1 / cell)) for j in range(j0, math.ceil(y1 / cell))]
    cells = np.array(cells, dtype=object)
    shapely.prepare(C)
    hit = shapely.intersects(cells, C)
    for q in shapely.intersection(cells[hit], C):
        q = shapely.set_precision(q, GRID)                  # snap-rounding: no near-duplicate vertices -> no degenerate CDT pieces
        q = q.simplify(2 * GRID) if not q.is_empty else q
        for p in polys(q):
            ps = convex_pieces(p) if convex else ([p] if not p.interiors else convex_pieces(p))
            for pc in ps:
                if not convex and not is_convex(pc):
                    r = ring_z(pc, zf)
                    if r is not None and W.earclip(np.asarray(r)[:, :2])[1]:
                        out += [x for x in (ring_z(c, zf) for c in convex_pieces(pc)) if x is not None]; continue
                    if r is not None:
                        out.append(r)
                    continue
                r = ring_z(pc, zf)
                if r is None:                                # rounding broke the piece -> its triangles
                    rs = [ring_z(t, zf) for t in shapely.constrained_delaunay_triangles(pc).geoms if t.area > 1e-4]
                    out += [x for x in rs if x is not None]; LOST[0] += sum(1 for x in rs if x is None)
                else:
                    out.append(r)
    return out


def zfun_old(P):
    from scipy.interpolate import LinearNDInterpolator
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]; c, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    try:
        f = LinearNDInterpolator(P[:, :2], P[:, 2]) if len(P) > 3 else None
    except Exception:
        f = None
    def z(xy):
        xy = np.atleast_2d(xy); v = f(xy) if f is not None else np.full(len(xy), np.nan)
        v = np.asarray(v, float).ravel(); bad = ~np.isfinite(v)
        v[bad] = c[0] * xy[bad, 0] + c[1] * xy[bad, 1] + c[2]
        orig = {(round(a, 4), round(b, 4)): zz for a, b, zz in P}
        return np.array([orig.get((round(a, 4), round(b, 4)), vv) for (a, b), vv in zip(xy, v)])
    return z


def zfun_orig(P):
    tris, _ = W.earclip(P[:, :2]); zo = zfun_old(P)
    def z(xy):
        xy = np.atleast_2d(xy); out = np.full(len(xy), np.nan)
        for a, b, c in tris:
            A, B, C = P[a], P[b], P[c]
            v0 = B[:2] - A[:2]; v1 = C[:2] - A[:2]; den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-12:
                continue
            d = xy - A[:2]
            u = (d[:, 0] * v1[1] - v1[0] * d[:, 1]) / den; v = (v0[0] * d[:, 1] - d[:, 0] * v0[1]) / den
            m = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & np.isnan(out)
            out[m] = A[2] + u[m] * (B[2] - A[2]) + v[m] * (C[2] - A[2])
        bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = zo(xy[bad])
        return out
    return z


def building_footprints(objs):
    """plan footprints of standing buildings / walls: poly prisms directly, part-built ones as the union of their primitives' hulls"""
    sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks'))
    import gclib as GC
    out = []
    for o in objs:
        c = str(o.get('category', '')).lower()
        if not any(t in c for t in ('building', 'house', 'wall', 'garage')) or o.get('kind') == 'stuff' and not o.get('height'):
            continue
        if o.get('poly') and o.get('height'):
            P = poly3(o)
            if len(P) >= 3:
                out.append(Polygon(P[:, :2]).buffer(0))
            continue
        try:
            for p in GC.prims_of(o, static_only=False):
                V = np.asarray(GC.prim_vertices(p), float)
                if len(V) >= 3:
                    out.append(MultiPoint(V[:, :2]).convex_hull)
        except Exception:
            pass
    return [g for g in out if g.geom_type == 'Polygon' and g.area > 0.05]


def rebuild(s, key):
    import types
    a = types.SimpleNamespace(key=key); t0 = time.time()
    gt = json.load(open(f'{MAPD}/{a.key}.json')) if os.path.exists(f'{MAPD}/{a.key}.json') else {}; reg = gt.get('regions', {})
    log = dict(key=a.key, module='m_ground_rebuild', acceptance='absolute ground checks', map='official')
    if not reg.get('drivable_area') and os.path.exists(f'{GR2}/{a.key}.json'):
        # Waymo: GR2 road polygon from official road_edge / lane lines (+LiDAR road fallback); no GT walkway -> the LiDAR sidewalk band,
        # opened by WALK_OPEN m (thin bleeds onto planting strips removed); driveways are drivable like carparks
        g2 = json.load(open(f'{GR2}/{a.key}.json')); r2 = g2.get('regions', {}); aux = g2.get('regions_aux', {})
        reg = dict(drivable_area=r2.get('drivable_area'))
        if r2.get('driveway') and r2.get('drivable_area'):           # official driveways that join the road (isolated ones are dropped)
            d0 = shape(r2['drivable_area']).buffer(0)
            dw = [p for p in polys(shape(r2['driveway']).buffer(0), 1.0) if p.buffer(0.5).intersects(d0)]
            reg['carpark_area'] = shapely.geometry.mapping(unary_union(dw)) if dw else None
        log['derived_snap'] = 'not used (DS policy)'
        wl = aux.get('walkway_lidar_lowconf')
        if wl:
            w = shape(wl).buffer(0).buffer(-WALK_OPEN).buffer(WALK_OPEN)
            reg['walkway'] = shapely.geometry.mapping(w) if not w.is_empty else None
        log['map'] = 'GR2 derived road polygon; walkway = LiDAR sidewalk band (low confidence)'
    if not reg.get('drivable_area'):
        log['status'] = 'skipped: no drivable polygon'
        return s, log
    cam = np.array([[f['c2w'][0][3], f['c2w'][1][3]] for f in s['frames']])
    roi = MultiPoint(cam).convex_hull.buffer(ROI_BUF, quad_segs=32)
    region = roi.buffer(PAD, quad_segs=32)
    inner = roi.buffer(-SEAM, quad_segs=32)

    # ---- raster grid, LiDAR ground, robust old surface
    X, lab, nghost = lidar_ground(a.key); log['lidar_ground_pts'] = len(X); log['ghost_dropped'] = nghost
    import cam_ground as _CG; X, lab = _CG.augment(a.key, X, lab, s["frames"], log); log["lidar_ground_pts_cam"] = len(X)   # GROUND-2 H-cam
    bx0, by0, bx1, by1 = region.bounds
    gx0, gy0 = math.floor(bx0) - 2, math.floor(by0) - 2
    nx, ny = int(math.ceil(bx1 - gx0)) + 3, int(math.ceil(by1 - gy0)) + 3
    gx, gy = np.meshgrid(gx0 + np.arange(nx) * RES, gy0 + np.arange(ny) * RES)
    nodes = np.c_[gx.ravel(), gy.ravel()]
    og = [o for o in s['objects'] if o.get('kind') == 'stuff' and o.get('poly') and str(o.get('category', '')).lower() in REMOVE
          and not o.get('height') and len(poly3(o)) >= 3]
    top = W.top_sampler(og, res=1.0) if og else (lambda xy: np.full(len(xy), np.nan))
    oldz = np.asarray(top(nodes), float)
    oz_r = oldz.reshape(gx.shape)                                           # robust old surface: max-over-stack top has spikes ->
    oz_f = np.where(np.isfinite(oz_r), oz_r, np.nanmedian(oz_r) if np.isfinite(oz_r).any() else 0.0)   # median 7 m, Gaussian 1.5 m
    oz_s = gaussian_filter(median_filter(oz_f, size=7, mode='nearest'), 1.5, mode='nearest')
    oldz = np.where(np.isfinite(oz_r), oz_s, np.nan).ravel()
    if os.environ.get("GS_NOOLD") == "1":   # GROUND-SYNC (DS only): the input scene height never steers the field (no far fallback / seam blend / multi-level keep)
        oldz = np.full_like(oldz, np.nan)
    dmin, _ = cKDTree(X[:, :2]).query(nodes, distance_upper_bound=FB_D)
    far_fb = np.where(np.isinf(dmin), oldz, np.nan)                     # no LiDAR ground within FB_D: old surface steers the fill
    # ---- multi-level areas (overpass / deck over a lower road): the old surface lies > ML_DZ off the LiDAR-ground field there, but the
    # LiDAR also has ground returns at the old surface's level -> two measured levels; a single-valued rebuild cannot hold both, so the
    # old ground is kept there (logged; not rebuilt).  An old surface with no returns at its level (pit / spike) is simply rebuilt.
    Ft0 = build_field(node_median(X, nodes, TER_PCT), gx.shape, far_fb).ravel()
    cand_ml = np.isfinite(oldz) & (np.abs(oldz - Ft0) > ML_DZ)
    K = Polygon()
    if cand_ml.any():
        kd = cKDTree(X)
        idx = np.flatnonzero(cand_ml); sup = np.zeros(len(nodes), bool)
        for i in idx:
            if len(kd.query_ball_point([nodes[i, 0], nodes[i, 1], oldz[i]], 1.0)) >= ML_N:
                sup[i] = True
        if sup.any():
            from scipy.ndimage import binary_dilation
            m = binary_dilation(sup.reshape(gx.shape), iterations=3).ravel()
            K = unary_union([box(x - RES / 2, y - RES / 2, x + RES / 2, y + RES / 2) for x, y in nodes[m]]).buffer(1.0).buffer(-1.0)
            K = unary_union(polys(K, ML_AMIN)) if not K.is_empty else K
    if not K.is_empty:
        region = region.difference(K); inner = inner.difference(K.buffer(SEAM))
        log['multilevel_kept_old_m2'] = round(K.area)

    # ---- old ground: drop inside region, clip caps crossing the boundary
    keep, old_ground, old_road = [], [], []
    n_drop = n_clip = n_clip_keep = 0
    shapely.prepare(region)
    for o in s['objects']:
        cat = str(o.get('category', '')).lower()
        if not (o.get('kind') == 'stuff' and o.get('poly') and cat in REMOVE and not o.get('height')):
            keep.append(o); continue
        P = poly3(o)
        if P.ndim != 2 or len(P) < 3:
            keep.append(o); continue
        g = Polygon(P[:, :2]).buffer(0)
        old_ground.append(o)
        if cat in ('road', 'parking', 'carpark', 'drivable_area', 'lane') and g.intersects(region.difference(inner)):
            old_road.append(g)
        if not g.intersects(region):
            keep.append(o); continue
        if g.within(region):
            n_drop += 1; continue
        zf = zfun_orig(P)                                       # the original cap's rendered surface (its own ear clipping)
        rings = tile(unary_union(polys(g.difference(region), 0.05)), zf)
        for j, r in enumerate(rings):                           # tiles of one parent slab: <id>~t<j>_0 (m_ground_tri tile convention)
            q = dict(o); q['id'] = f"{o['id']}~t{j}_0"; q['poly'] = r; keep.append(q)
        n_clip += 1
    log.update(old_ground=len(old_ground), dropped=n_drop, clipped=n_clip, clip_tri_fallback=n_clip_keep)
    cut = [o for o in keep if '~t' in str(o.get('id')) and str(o.get('id')).endswith('_0') and o.get('kind') == 'stuff']
    if cut:                                                          # the cut vertices of clipped old caps sample the old surface, which can
        import m_ground_z as MZ                                      # be off the LiDAR inside -> the D45 rule's own correction on those
        sub, zlog = MZ.fix(dict(s, objects=cut), dict(key=a.key))     # slabs only (outside the rebuilt region)
        fixed = {o['id']: o for o in sub['objects']}
        keep = [fixed.get(o.get('id'), o) if '~t' in str(o.get('id')) else o for o in keep]
        log['clipped_zfix'] = {kk: zlog[kk] for kk in zlog if isinstance(zlog[kk], (int, float))}

    # ---- class polygons
    drv = shape(reg['drivable_area']).buffer(0).intersection(region)
    seam_road = unary_union(old_road).intersection(region.difference(inner)) if old_road else None
    if seam_road is not None and not seam_road.is_empty:              # only seam pieces that continue a mapped road (no isolated stubs)
        sr = [p for p in polys(seam_road.buffer(0.05).buffer(-0.05), 0.5) if p.buffer(0.1).intersects(drv)]
        if sr:
            drv = unary_union([drv] + sr).intersection(region)
    cp = shape(reg['carpark_area']).buffer(0) if reg.get('carpark_area') else None
    cp = cp.intersection(region).difference(drv) if cp is not None and not cp.is_empty else None
    blds = building_footprints(s['objects'])
    if cp is not None and blds:                                      # carpark polygons of the map cover buildings (garages, depots):
        cp = cp.difference(unary_union(blds).buffer(0.3))            # the building footprint is not drivable
        cp = unary_union(polys(cp, 1.0)) if not cp.is_empty else None
    street = unary_union([drv] + ([cp] if cp is not None else [])).buffer(0)
    street = unary_union(polys(street, 0.5))
    if GUARD[0]:                                                     # G3 (--guard): painted carriageway gaps -> road (no kerb, no island)
        wk0 = shape(reg['walkway']).buffer(0) if reg.get('walkway') else Polygon()
        acc, info = cwgap(region.difference(street.buffer(EPS)).difference(wk0), street, X, lab, contact_footprints(s['objects']), KERBS)
        if acc:
            street = unary_union(polys(unary_union([street] + acc).buffer(0), 0.5))
        log['guard_G3_cwgap'] = dict(n=len(acc), area_m2=round(sum(p.area for p in acc), 1), kerbs=len(KERBS), kerb_m2=round(sum(k.area for k, _ in KERBS), 2), items=info)
    drv_e = street.buffer(EPS)
    band = street.buffer(CURB_W, quad_segs=8).difference(drv_e).intersection(inner)
    curb = unary_union([p for p in polys(band, 0.02)])
    wk = shape(reg['walkway']).buffer(0) if reg.get('walkway') else None
    side = wk.intersection(region).difference(drv_e).difference(curb.buffer(EPS)) if wk is not None and not wk.is_empty else Polygon()
    side = unary_union(polys(side, 0.05)) if not side.is_empty else side
    terr = region.difference(drv_e).difference(curb.buffer(EPS))
    if not side.is_empty:
        terr = terr.difference(side.buffer(EPS))
    terr = unary_union(polys(terr, 0.05))
    log['area'] = dict(region=round(region.area), road=round(street.area), curb=round(curb.area, 1), sidewalk=round(side.area), terrain=round(terr.area))

    # ---- height fields (raster + LiDAR prepared above)
    v_all = node_median(X, nodes, TER_PCT)                              # terrain: low-ish percentile (grass / low plants)
    v_road = node_median(X[np.isin(lab, ['road', 'parking', 'lane_marking', 'crosswalk'])], nodes, ST_PCT)
    v_side = node_median(X[np.isin(lab, ['sidewalk', 'curb'])], nodes, ST_PCT)
    # second LiDAR ground reference (the evaluator's dense ground, _adref/<key>/ground.npz): where both exist the field takes their
    # mean, so it stays within half their disagreement of each (the two can differ by a few dm in a scene)
    fad = None
    if fad and os.path.exists(fad):
        A = np.asarray(np.load(fad)['G'], float)[:, :3]
        A = A[(A[:, 0] > bx0 - 5) & (A[:, 0] < bx1 + 5) & (A[:, 1] > by0 - 5) & (A[:, 1] < by1 + 5)]
        v_ad = node_median(A, nodes, 50)
        both = lambda v: np.where(np.isfinite(v) & np.isfinite(v_ad), 0.5 * (v + v_ad), v)
        v_all, v_road, v_side = both(v_all), both(v_road), both(v_side)
        log['adref_consensus_nodes'] = int(np.isfinite(v_ad).sum())
    F = {}
    F['terrain'] = build_field(v_all, gx.shape, far_fb)
    in_st = shapely.contains_xy(street.buffer(1.0), nodes[:, 0], nodes[:, 1])   # own-class returns first; other ground returns inside
    in_sd = shapely.contains_xy(side.buffer(1.0), nodes[:, 0], nodes[:, 1]) if not side.is_empty else np.zeros(len(nodes), bool)
    F['road'] = build_field(np.where(np.isfinite(v_road), v_road, np.where(in_st, v_all, np.nan)), gx.shape, far_fb)   # the polygon
    F['sidewalk'] = build_field(np.where(np.isfinite(v_side), v_side, np.where(in_sd, v_all, np.nan)), gx.shape, far_fb)
    # seam blend to the old surface (only where the old surface exists)
    dseam = np.asarray(shapely.distance(shapely.points(nodes), region.boundary)).reshape(gx.shape)
    w = np.clip(dseam / BLEND, 0, 1); oz = oldz.reshape(gx.shape); has = np.isfinite(oz)
    for k in F:
        F[k] = np.where(has, w * F[k] + (1 - w) * np.where(has, oz, 0), F[k])
        F[k] = limit_slope(F[k], SLOPE[k])
    # LiDAR consistency at field level (replaces per-vertex m_ground_z): nodes the D45 rule (m_ground_z.LG, same discs / tolerances /
    # confirmation) would flag are pinned to its LiDAR reference and the field around them is re-solved as a membrane -> vertices stay
    # on the measured ground without single-vertex spikes (D46)
    import m_ground_z as MZ
    lg = MZ.LG(a.key); log['lg_fixed_nodes'] = {}
    from scipy.ndimage import binary_dilation
    for k, poly_k in (('road', unary_union([street, curb])), ('sidewalk', side), ('terrain', terr)):
        if poly_k.is_empty:
            continue
        mask = shapely.contains_xy(poly_k.buffer(2.0), nodes[:, 0], nodes[:, 1]); nfix = 0
        for it in range(LG_ITERS):
            idx = np.flatnonzero(mask); Zr = F[k].ravel()
            zl, tol = lg.z(nodes[idx], Zr[idx])
            bad = np.isfinite(zl) & (np.abs(Zr[idx] - zl) > LG_FRAC * tol)
            if not bad.any():
                break
            T = Zr.copy(); T[idx[bad]] = zl[bad]; badm = np.zeros(len(nodes), bool); badm[idx[bad]] = True
            ring = binary_dilation(badm.reshape(gx.shape), iterations=4).ravel()
            known = ~ring | badm
            F[k] = W.membrane(known.reshape(gx.shape), T.reshape(gx.shape), (~known).reshape(gx.shape))
            nfix += int(bad.sum()); mask = ring & mask
        log['lg_fixed_nodes'][k] = nfix
    fr = Field(F['road'], gx0, gy0); fs0 = Field(F['sidewalk'], gx0, gy0); ft = Field(F['terrain'], gx0, gy0)
    shapely.prepare(drv)

    def fs(xy):
        xy = np.atleast_2d(xy); z = fs0(xy); zr = fr(xy)
        near = np.asarray(shapely.distance(shapely.points(xy), street)) < SIDE_CLAMP_R
        return np.where(near, np.clip(z, zr + CURB_MIN, zr + CURB_MAX), z)

    sidec = side.buffer(CURB_W + 0.3) if not side.is_empty else None

    def fc(xy):
        xy = np.atleast_2d(xy); zr = fr(xy)
        on_side = shapely.contains_xy(sidec, xy[:, 0], xy[:, 1]) if sidec is not None else np.zeros(len(xy), bool)
        zadj = np.where(on_side, fs0(xy), ft(xy))
        return np.clip(zadj, zr + CURB_MIN, zr + CURB_MAX)

    # ---- pieces
    new = []; cnt = {}
    def emit(cat, rings, prov, group=None):
        for r in rings:
            n = cnt.get(cat, 0); cnt[cat] = n + 1
            o = dict(id=f"gr1_{cat}_{n:05d}", category=cat, kind='stuff', poly=r, thickness=THICK[cat], provenance=dict(module='m_ground_rebuild', note=prov))
            if group:
                o['surface_group'] = group
            new.append(o)
    road_poly = unary_union([street, curb]).buffer(EPS + GRID, join_style='mitre')   # overlaps its neighbours by ~1 mm: no pixel gaps
    if blds:                                                         # a building standing in the map drivable (map / footprint conflict):
        road_poly = road_poly.difference(unary_union(blds).buffer(0.05))   # no road under it (nor terrain: D77) -- the building covers it
    if GUARD[0] and G1_ON[0]:                                        # G1 (--guard): no road newly under an entity that was off the old road  (G14-gr13: G1_ON switch; G1 terrain-in-drivable = D77 > 0 under the gold abs rule)
        offr = offroad_footprints(s['objects'], og); g1 = []
        cut = [p for p in polys(unary_union([g for _, _, g in offr]).intersection(road_poly), GUARD_AMIN)] if offr else []
        if cut:
            cutg = unary_union(cut); road_poly = road_poly.difference(cutg)
            for i_, c_, g_ in offr:
                ar = g_.intersection(cutg).area
                if ar > 1e-3:
                    g1.append(dict(id=i_, category=c_, road_replaced_m2=round(ar, 2), why='entity footprint was off the input scene road'))
            G1CUT[:] = cut
        log['guard_G1'] = dict(entities=len(g1), road_replaced_m2=round(sum(p.area for p in cut), 1), items=g1)
    if KERBS:                                                        # G3 kerb: thin raised curb at the LiDAR step, cut out of the road
        ku = unary_union([k for k, _ in KERBS]); road_poly = road_poly.difference(ku)
        for kp_, st_ in KERBS:
            h_ = float(np.clip(st_, CURB_MIN, CURB_MAX))
            emit('curb', [r for q_ in polys(shapely.set_precision(kp_.buffer(2 * GRID, join_style='mitre'), GRID), 1e-3) for c_ in convex_pieces(q_)
                          for r in [ring_z(c_, lambda xy, h_=h_: fr(xy) + h_)] if r is not None], f'guard G3: thin raised kerb at the LiDAR step ({h_:.2f} m)')
        KERBS[:] = []
    if G1CUT:                                                        # G1 fill: terrain at the road-field height (no hole, no step)
        emit('terrain', [r for p_ in G1CUT for q_ in polys(shapely.set_precision(p_.buffer(2 * GRID, join_style='mitre'), GRID), 1e-3) for c_ in convex_pieces(q_)
                         for r in [ring_z(c_, fr)] if r is not None], 'guard G1: off-road entity footprint, terrain at road height')
        G1CUT[:] = []
    emit('road', tile(road_poly, fr),   # road runs on under the curb strip (no gap)
          'GT drivable (+carpark) outline; height = smooth LiDAR road field')
    emit('sidewalk', tile(side.buffer(2 * GRID, join_style='mitre') if not side.is_empty else side, fs), 'GT walkway minus road/curb; height = smooth LiDAR sidewalk field, >= road + 6 cm near road')
    emit('terrain', tile(terr, ft), 'region minus street/curb/sidewalk; height = smooth LiDAR ground field (old surface where no LiDAR)')
    for k, run in enumerate(polys(curb, 0.02)):
        emit('curb', tile(run.buffer(2 * GRID, join_style='mitre'), fc, cell=8.0, convex=False), f'curb strip {CURB_W} m along the drivable boundary; top = adjacent surface clamped to road + [{CURB_MIN}, {CURB_MAX}]', group=f'gr1_curb_run{k:03d}')
    log['pieces'] = dict(cnt); log['pieces_lost'] = LOST[0]

    # ---- markings re-draped
    shapely.prepare(street)
    sidep = side if not side.is_empty else None

    def surf(xy):
        xy = np.atleast_2d(xy); z = ft(xy)
        if sidep is not None:
            m = shapely.contains_xy(sidep.buffer(0.05), xy[:, 0], xy[:, 1]); z = np.where(m, fs(xy), z)
        m = shapely.contains_xy(curb.buffer(0.05), xy[:, 0], xy[:, 1]); z = np.where(m, fc(xy), z)
        m = shapely.contains_xy(street.buffer(0.05), xy[:, 0], xy[:, 1]); z = np.where(m, fr(xy), z)
        return z
    paved = unary_union([street, curb] + ([side] if not side.is_empty else [])).buffer(0.01)
    paved = paved.union(MultiPoint(cam).convex_hull.buffer(FAR_BUF + 50).difference(region))   # outside the region: untouched
    if blds:
        paved = paved.difference(unary_union(blds))                      # no paint under a building footprint either
    nd = 0; out_objs = []
    for o in keep:
        cat = str(o.get('category', '')).lower()
        if o.get('kind') == 'stuff' and o.get('poly') and cat in DRAPE and not o.get('height'):
            P = poly3(o)
            g = Polygon(P[:, :2]).buffer(0) if P.ndim == 2 and len(P) >= 3 else None
            if g is not None and g.intersects(region):
                ins = g.intersection(paved)
                if ins.area >= g.area - 0.01:
                    z = surf(P[:, :2]) + MARK_UP
                    q = dict(o); q['poly'] = [[float(x), float(y), round(float(zz), 4)] for (x, y), zz in zip(P[:, :2], z)]
                    out_objs.append(q); nd += 1; continue
                # paint never lies on terrain (island / verge): the part over terrain is cut off, the paved part kept in convex pieces
                rs = [r for p_ in polys(ins, 0.02) for c_ in convex_pieces(p_) for r in [ring_z(c_, lambda xy: surf(xy) + MARK_UP)] if r is not None]
                for j, r in enumerate(rs):
                    q = dict(o); q['id'] = f"{o['id']}~mk{j}"; q['poly'] = r; out_objs.append(q)
                nd += 1; log['markings_cut_off_terrain'] = log.get('markings_cut_off_terrain', 0) + 1; continue
        out_objs.append(o)
    log['markings_redraped'] = nd

    # ---- far apron: terrain over (hull + FAR_BUF) not covered by the region or by the kept old ground (so the orbit sees no sky edge)
    far = MultiPoint(cam).convex_hull.buffer(FAR_BUF, quad_segs=32).difference(region)
    olds = [Polygon(poly3(o)[:, :2]).buffer(0) for o in out_objs if o.get('kind') == 'stuff' and o.get('poly')
            and str(o.get('category', '')).lower() in REMOVE and not o.get('height')]
    oldu = unary_union([g for g in olds if not g.is_empty]) if olds else Polygon()
    far = unary_union(polys(far.difference(oldu.buffer(EPS)), 1.0)) if not far.is_empty else far
    if not far.is_empty:
        fx0, fy0, fx1, fy1 = far.bounds
        fgx, fgy = np.meshgrid(np.arange(fx0 - FAR_RES, fx1 + 2 * FAR_RES, FAR_RES), np.arange(fy0 - FAR_RES, fy1 + 2 * FAR_RES, FAR_RES))
        fn = np.c_[fgx.ravel(), fgy.ravel()]
        kept_old = [o for o in out_objs if o.get('kind') == 'stuff' and o.get('poly') and str(o.get('category', '')).lower() in REMOVE and not o.get('height')]
        zo = np.asarray(W.top_sampler(kept_old, res=1.0)(fn), float) if kept_old else np.full(len(fn), np.nan)
        inreg = shapely.contains_xy(region, fn[:, 0], fn[:, 1])
        known = np.where(inreg, ft(fn), zo)                     # region: new terrain field; outside: the kept old surface
        known[~inreg & ~np.isfinite(zo)] = np.nan
        XL = X      # measured ground out there (sparse) beats the old surface
        vl = node_median(XL, fn, 30, r=FAR_RES)
        known = np.where(~inreg & np.isfinite(vl), vl, known)
        Zf = build_field(known, fgx.shape)
        Zf = _limit_coarse(Zf)
        ffar = lambda xy: W.bilinear(Zf, fgx[0, 0], fgy[0, 0], FAR_RES, np.atleast_2d(np.asarray(xy, float)))
        emit('terrain', tile(far.buffer(EPS + GRID, join_style='mitre'), ffar, cell=FAR_CELL), 'far apron beyond the working region (orbit view): harmonic fill between the new terrain and the kept old ground')
        log['far_apron_m2'] = round(far.area)
    log['pieces'] = dict(cnt)
    # residual: piece vertices the D45 rule still flags (between raster nodes, far apron) -> its LiDAR reference, only when within VFIX_MAX
    # (a shared vertex has the same xy and z in every piece -> the same result -> no cracks)
    allv = np.array([v for o in new for v in o['poly']], float)
    if len(allv):
        key_ = lambda x, y: (round(x, 4), round(y, 4))
        uniq = {}
        for x, y, z in allv:
            uniq.setdefault(key_(x, y), z)
        U = np.array([[x, y, z] for (x, y), z in uniq.items()])
        zl, tol = lg.z(U[:, :2], U[:, 2])
        bad = np.isfinite(zl) & (np.abs(U[:, 2] - zl) > tol) & (np.abs(U[:, 2] - zl) <= VFIX_MAX)
        fixz = {key_(x, y): float(t) for (x, y), t in zip(U[bad, :2], zl[bad])}
        for o in new:
            if any(key_(v[0], v[1]) in fixz for v in o['poly']):
                o['poly'] = [[v[0], v[1], round(fixz.get(key_(v[0], v[1]), v[2]), 4)] for v in o['poly']]
        log['vertex_lidar_fix'] = int(bad.sum())
    s['objects'] = out_objs + new
    log['secs'] = round(time.time() - t0, 1)
    return s, log


def contact_footprints(objs):
    """(id, category, contact footprint) of static non-ground entities (not moving tracks / humans): hull of the vertices within 0.3 m of the
    lowest vertex (trunk / pole foot / building base)"""
    sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks'))
    sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix'))
    import gclib as GC, f16_ground as FG
    out = []
    for o in objs:
        c = str(o.get('category', '')).lower()
        if o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and (c in REMOVE or c in DRAPE):
            continue
        if str(o.get('kind', '')).lower() == 'human' or (FG.track(o) and not FG.G.is_flat_poly(o)):
            continue
        try:
            V = np.vstack([np.asarray(GC.prim_vertices(p), float) for p in GC.prims_of(o, static_only=False)])
        except Exception:
            continue
        if len(V) < 3:
            continue
        low = V[V[:, 2] <= V[:, 2].min() + 0.3]
        g = MultiPoint(low[:, :2]).convex_hull
        if g.geom_type != 'Polygon' or g.area < 0.01:
            g = g.buffer(0.1)
        out.append((str(o.get('id')), c, g))
    return out


def cwgap(cand, street, X, lab, fps, kerbs=None):
    """G3 / CW_GAP detector: components of cand -> (accepted polygons, per-component info)"""
    acc, info = [], []
    if cand is None or cand.is_empty or street.is_empty or len(X) < CW_NMIN:
        return acc, info
    paved = np.isin(lab, ['road', 'parking', 'lane_marking', 'crosswalk'])
    stb = street.buffer(0.3); shapely.prepare(stb)
    for p in polys(cand, CW_AMIN):
        L = p.exterior.length
        adj = p.exterior.intersection(stb).length / L if L > 0 else 0.0
        if adj < CW_ADJ:
            continue
        x0, y0, x1, y1 = p.bounds
        def pts(g, bx):
            m = (X[:, 0] >= bx[0]) & (X[:, 0] <= bx[2]) & (X[:, 1] >= bx[1]) & (X[:, 1] <= bx[3]); idx = np.flatnonzero(m)
            return idx[shapely.contains_xy(g, X[idx, 0], X[idx, 1])] if len(idx) else idx
        ins = pts(p, p.bounds)
        rec = dict(xy=[round((x0 + x1) / 2, 1), round((y0 + y1) / 2, 1)], area=round(p.area, 1), adj=round(adj, 2), n=int(len(ins)))
        if len(ins) < CW_NMIN:
            rec['verdict'] = 'keep: no LiDAR'; info.append(rec); continue
        ring = p.buffer(3.0).difference(p.buffer(0.3)).intersection(street)
        rg = pts(ring, ring.bounds) if not ring.is_empty else ins[:0]
        rg = rg[paved[rg]] if len(rg) else rg
        pf = float(paved[ins].mean()); rec['paved'] = round(pf, 2)
        step = float(np.median(X[ins, 2]) - np.median(X[rg, 2])) if len(rg) >= CW_NMIN else None
        rec['step'] = None if step is None else round(step, 3)
        core = p.buffer(-0.2)
        ents = [i for i, c, g in fps if not core.is_empty and g.intersects(core)]
        rec['entities'] = ents[:5]
        if step is not None and not ents and pf >= CW_PAVED and abs(step) < CW_STEP:
            rec['verdict'] = 'ROAD (painted gap, no kerb step)'; acc.append(p)
        elif kerbs is not None and step is not None and not ents and pf >= CW_PAVED and step >= CW_STEP:
            zr = float(np.median(X[rg, 2])); hi = ins[X[ins, 2] > zr + 0.5 * step]
            kp = unary_union(shapely.points(X[hi, :2]).tolist()).buffer(KERB_R, quad_segs=4).intersection(p).simplify(0.05) if len(hi) else Polygon()
            kp = unary_union(polys(kp, KERB_AMIN)) if not kp.is_empty else kp
            kp = kp.buffer(0.1).buffer(-0.1).intersection(p) if not kp.is_empty else kp   # close point-buffer gaps -> smooth strip
            kp = unary_union(polys(kp, KERB_AMIN)) if not kp.is_empty else kp
            kp = unary_union(polys(kp.convex_hull.intersection(p), KERB_AMIN)) if not kp.is_empty else kp   # G14-gr13: one coherent strip along the step (no bead fragments)
            wk_ = 2 * kp.area / kp.length if not kp.is_empty and kp.length > 0 else 0.0   # mean width of a strip (2A/L)
            rec['raised_frac'] = round(kp.area / p.area, 2); rec['raised_width_m'] = round(wk_, 2)
            if not kp.is_empty and wk_ <= KERB_WMAX:
                rec['verdict'] = 'KERB (thin raised kerb at the LiDAR step, rest road)'; acc.append(p); kerbs.append((kp, step))
            else:
                rec['verdict'] = 'keep: raised island wider than a kerb'
        else:
            rec['verdict'] = 'keep: island evidence'
        info.append(rec)
    return acc, info


def detect_cwgap(sc, key):
    """CW_GAP on a finished scene: terrain / sidewalk ground pieces vs road + curb pieces, within the camera hull + 80 m"""
    cam = np.array([[f['c2w'][0][3], f['c2w'][1][3]] for f in sc['frames']]); roi = MultiPoint(cam).convex_hull.buffer(80)
    gp = [o for o in sc['objects'] if o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and len(poly3(o)) >= 3]
    U = lambda cats: unary_union([g for g in (Polygon(poly3(o)[:, :2]).buffer(0) for o in gp if str(o.get('category', '')).lower() in cats) if not g.is_empty and g.intersects(roi)])
    street = U(('road', 'parking', 'carpark', 'drivable_area', 'lane', 'curb')); cand = U(('terrain', 'ground', 'other_ground', 'sidewalk')).intersection(roi)
    X, lab, _ = lidar_ground(key)
    acc, info = cwgap(cand, street, X, lab, contact_footprints(sc['objects']))
    return dict(key=key, n=len(acc), area=round(sum(p.area for p in acc), 1), hits=[r for r in info if r.get('verdict', '').startswith('ROAD')],
                kept=[r for r in info if not r.get('verdict', '').startswith('ROAD')])


def offroad_footprints(objs, og):
    """G1: CONTACT footprints (+GUARD_BUF) of static non-ground entities that were not on the old road of the input scene"""
    rd = [Polygon(poly3(o)[:, :2]).buffer(0) for o in og if str(o.get('category', '')).lower() in ('road', 'parking', 'carpark', 'drivable_area', 'lane')]
    oldroad = unary_union([g for g in rd if not g.is_empty]) if rd else Polygon()
    return [(i_, c_, g.buffer(GUARD_BUF)) for i_, c_, g in contact_footprints(objs) if oldroad.is_empty or g.intersection(oldroad).area < 0.5 * g.area]


def land_new_floaters(S, ref):
    """G2 (see docstring); in place -> log"""
    import m_ground_carry_ds as GC_
    FG, G = GC_.FG, GC_.G
    Rn, Ro = GC_.ground(S), GC_.ground(ref); n = nv = 0; dzs = []; ents = []; susp = []
    for o in S['objects']:
        if FG.track(o) or G.is_flat_poly(o) or FG.is_bld(o) or str(o.get('kind', '')).lower() in ('stuff', 'human'):
            continue
        ps = FG._static_prims(o)
        if not ps:
            continue
        V = np.vstack([G.prim_vertices(p) for p in ps]); zb = float(V[:, 2].min()); low = V[V[:, 2] <= zb + 0.3][:, :2]
        gn, go = Rn.ground_z(low), Ro.ground_z(low)
        if not np.isfinite(gn).any():
            continue
        gap_new = zb - float(np.nanmax(gn))
        gap_old = zb - float(np.nanmax(go)) if np.isfinite(go).any() else None
        if gap_new <= GUARD_FLOAT or (gap_old is not None and gap_old > GUARD_FLOAT):
            continue
        why = 'stood on old ground (gap %.2f)' % gap_old if gap_old is not None else 'no old ground under it'
        if gap_new > GUARD_MAXDZ:
            susp.append(dict(id=o.get('id'), category=o.get('category'), gap_new=round(gap_new, 2), why=why)); continue
        if str(o.get('category', '')).lower() in GC_.VEG and GC_.trunk_only(o, -gap_new):
            nv += 1; rule = 'veg trunk extended down'
        else:
            FG.shift_static(o, gap_new); n += 1; rule = 'static lowered'
        dzs.append(round(gap_new, 2)); ents.append(dict(id=o.get('id'), category=o.get('category'), dz=-round(gap_new, 3), rule=rule, why=why))
    return dict(landed=n, veg_trunk_extended=nv, dz_max=max(dzs, default=0.0), entities=ents, suspicious_gt3m=susp)


def main():
    import copy
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--frozen', action='store_true'); ap.add_argument('--guard', action='store_true'); ap.add_argument('--detect-cwgap', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); GUARD[0] = a.guard
    if a.detect_cwgap:
        r = detect_cwgap(json.load(open(a.inp)), a.key); json.dump(r, open(f'{a.out}/cwgap.json', 'w'), indent=1); print(json.dumps(dict(key=a.key, n=r['n'], area=r['area']))); return
    ref = json.load(open(a.inp))                                   # old ground = the DS scene itself (never a gold scene)
    s, log = rebuild(copy.deepcopy(ref), a.key)
    json.dump(log, open(f'{a.out}/m_ground_rebuild_log.json', 'w'), indent=1)
    if str(log.get('status', '')).startswith('skipped'):
        json.dump(ref, open(f'{a.out}/scene.json', 'w')); print(json.dumps(log)); return
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import m_ground_carry_ds as GC_
    clog = GC_.carry(s, ref); json.dump(clog, open(f'{a.out}/m_ground_carry_log.json', 'w'), indent=1)
    import m_ground_reland as RL                                   # gold CODE (final121_v2/modules), unchanged; --ref = DS input
    s, rlog = RL.fix(s, dict(key=a.key, ref=ref)); json.dump(rlog, open(f'{a.out}/m_ground_reland_log.json', 'w'), indent=1, default=str)
    if GUARD[0]:
        rlog['guard_G2'] = land_new_floaters(s, ref); json.dump(rlog, open(f'{a.out}/m_ground_reland_log.json', 'w'), indent=1, default=str)
    json.dump(s, open(f'{a.out}/scene.json', 'w'))
    print(json.dumps(dict(rebuild={k: log.get(k) for k in ('pieces', 'area', 'map', 'secs')}, carry=clog, reland=rlog), default=str))


if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
 main()
