

if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import sys as _gr13_sys
for _p in ((__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g13/mods'), (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'), (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/GR13/mods')):
    if _p not in _gr13_sys.path:
        _gr13_sys.path.insert(1, _p)

import argparse, json, math, os, sys, time
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPoint, shape, box
from shapely.ops import unary_union
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, median_filter

MOD = (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, MOD)
import _w1_ground as W

MAPD = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs/map')
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'))
from _ds_input_policy import default_ds_staging
STG = default_ds_staging()
LG_CLS = ("road", "sidewalk", "terrain", "ground", "parking", "other_ground", "lane_marking", "crosswalk", "curb")
ROI_BUF = float(os.environ.get('GR_ROI_BUF', '80')); PAD = 0.5; SEAM = 1.5
FAR_BUF = float(os.environ.get('GR_FAR_BUF', '220')); FAR_RES = 4.0; FAR_CELL = 8.0; FAR_SLOPE = 0.4
CELL = float(os.environ.get('GR_CELL', '4')); RES = 1.0; R_PTS = 1.5; N_PTS = 5; SIGMA = 1.0
CURB_W = 0.2; CURB_MIN = 0.06; CURB_MAX = 0.25; SIDE_CLAMP_R = 2.0; MARK_UP = 0.02; EPS = 5e-3; GRID = 1e-3; BLEND = 4.0
SLOPE = dict(road=0.25, sidewalk=0.35, terrain=0.6)
GHOST_R = 2.0; GHOST_DZ = 1.5; GHOST_N = 5; GHOST_R2 = 8.0; FB_D = 3.0; TER_PCT = 25; ST_PCT = 25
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

    def __init__(self, Z, x0, y0):
        self.Z, self.x0, self.y0 = Z, x0, y0

    def __call__(self, xy):
        return W.bilinear(self.Z, self.x0, self.y0, RES, np.atleast_2d(np.asarray(xy, float)))

def lidar_ground(key):
    f = f"{STG}/{key}/materials/points_static_sem.npz"
    d = np.load(f); cls = [str(x) for x in d["seg_classes"]]
    ids = [i for i, c in enumerate(cls) if c in LG_CLS]
    m = np.isin(d["sem"], ids); X = d["xyz"][m].astype(np.float64); lab = np.array(cls, dtype=object)[d["sem"][m]]
    kd = cKDTree(X[:, :2]); keep = np.ones(len(X), bool)
    for s0 in range(0, len(X), 20000):
        nb = kd.query_ball_point(X[s0:s0 + 20000, :2], GHOST_R)
        for j, idx in enumerate(nb):
            if len(idx) >= GHOST_N and X[s0 + j, 2] - np.percentile(X[idx, 2], 5) > GHOST_DZ:
                keep[s0 + j] = False
    X, lab = X[keep], lab[keep]; n1 = int((~keep).sum())
    kd = cKDTree(X[:, :2]); keep = np.ones(len(X), bool)
    for s0 in range(0, len(X), 20000):
        nb = kd.query_ball_point(X[s0:s0 + 20000, :2], GHOST_R2)
        for j, idx in enumerate(nb):
            if len(idx) >= 10 and X[s0 + j, 2] - np.percentile(X[idx, 2], 5) > GHOST_DZ:
                keep[s0 + j] = False
    return X[keep], lab[keep], n1 + int((~keep).sum())

def node_median(X, nodes, pct=50):
    val = np.full(len(nodes), np.nan)
    if len(X) < N_PTS:
        return val
    kd = cKDTree(X[:, :2])
    for i, idx in enumerate(kd.query_ball_point(nodes, R_PTS)):
        if len(idx) >= N_PTS:
            val[i] = np.percentile(X[idx, 2], pct)
    return val

def limit_slope(Z, s, iters=8):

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
        q = shapely.set_precision(q, GRID)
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
                if r is None:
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

    sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks'))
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
    log = dict(key=a.key, module='m_ground_rebuild', acceptance='absolute ground checks')
    if not reg.get('drivable_area'):
        log['status'] = 'skipped: no official drivable polygon (Waymo = phase 2)'
        return s, log
    cam = np.array([[f['c2w'][0][3], f['c2w'][1][3]] for f in s['frames']])
    roi = MultiPoint(cam).convex_hull.buffer(ROI_BUF, quad_segs=32)
    region = roi.buffer(PAD, quad_segs=32)
    inner = roi.buffer(-SEAM, quad_segs=32)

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
        zf = zfun_orig(P)
        rings = tile(unary_union(polys(g.difference(region), 0.05)), zf)
        for j, r in enumerate(rings):
            q = dict(o); q['id'] = f"{o['id']}~t{j}_0"; q['poly'] = r; keep.append(q)
        n_clip += 1
    log.update(old_ground=len(old_ground), dropped=n_drop, clipped=n_clip, clip_tri_fallback=n_clip_keep)

    drv = shape(reg['drivable_area']).buffer(0).intersection(region)
    seam_road = unary_union(old_road).intersection(region.difference(inner)) if old_road else None
    if seam_road is not None and not seam_road.is_empty:
        sr = [p for p in polys(seam_road.buffer(0.05).buffer(-0.05), 0.5) if p.buffer(0.1).intersects(drv)]
        if sr:
            drv = unary_union([drv] + sr).intersection(region)
    cp = shape(reg['carpark_area']).buffer(0) if reg.get('carpark_area') else None
    cp = cp.intersection(region).difference(drv) if cp is not None and not cp.is_empty else None
    blds = building_footprints(s['objects'])
    if cp is not None and blds:
        cp = cp.difference(unary_union(blds).buffer(0.3))
        cp = unary_union(polys(cp, 1.0)) if not cp.is_empty else None
    street = unary_union([drv] + ([cp] if cp is not None else [])).buffer(0)
    street = unary_union(polys(street, 0.5))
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

    X, lab, nghost = lidar_ground(a.key); log['lidar_ground_pts'] = len(X); log['ghost_dropped'] = nghost
    bx0, by0, bx1, by1 = region.bounds
    gx0, gy0 = math.floor(bx0) - 2, math.floor(by0) - 2
    nx, ny = int(math.ceil(bx1 - gx0)) + 3, int(math.ceil(by1 - gy0)) + 3
    gx, gy = np.meshgrid(gx0 + np.arange(nx) * RES, gy0 + np.arange(ny) * RES)
    nodes = np.c_[gx.ravel(), gy.ravel()]
    top = W.top_sampler(old_ground, res=1.0) if old_ground else (lambda xy: np.full(len(xy), np.nan))
    oldz = np.asarray(top(nodes), float)
    oz_r = oldz.reshape(gx.shape)
    oz_f = np.where(np.isfinite(oz_r), oz_r, np.nanmedian(oz_r) if np.isfinite(oz_r).any() else 0.0)
    oz_s = gaussian_filter(median_filter(oz_f, size=7, mode='nearest'), 1.5, mode='nearest')
    oldz = np.where(np.isfinite(oz_r), oz_s, np.nan).ravel()
    dmin, _ = cKDTree(X[:, :2]).query(nodes, distance_upper_bound=FB_D)
    far_fb = np.where(np.isinf(dmin), oldz, np.nan)
    v_all = node_median(X, nodes, TER_PCT)
    v_road = node_median(X[np.isin(lab, ['road', 'parking', 'lane_marking', 'crosswalk'])], nodes, ST_PCT)
    v_side = node_median(X[np.isin(lab, ['sidewalk', 'curb'])], nodes, ST_PCT)
    F = {}
    F['terrain'] = build_field(v_all, gx.shape, far_fb)
    in_st = shapely.contains_xy(street.buffer(1.0), nodes[:, 0], nodes[:, 1])
    in_sd = shapely.contains_xy(side.buffer(1.0), nodes[:, 0], nodes[:, 1]) if not side.is_empty else np.zeros(len(nodes), bool)
    F['road'] = build_field(np.where(np.isfinite(v_road), v_road, np.where(in_st, v_all, np.nan)), gx.shape, far_fb)
    F['sidewalk'] = build_field(np.where(np.isfinite(v_side), v_side, np.where(in_sd, v_all, np.nan)), gx.shape, far_fb)

    dseam = np.asarray(shapely.distance(shapely.points(nodes), region.exterior)).reshape(gx.shape)
    w = np.clip(dseam / BLEND, 0, 1); oz = oldz.reshape(gx.shape); has = np.isfinite(oz)
    for k in F:
        F[k] = np.where(has, w * F[k] + (1 - w) * np.where(has, oz, 0), F[k])
        F[k] = limit_slope(F[k], SLOPE[k])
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

    new = []; cnt = {}
    def emit(cat, rings, prov, group=None):
        for r in rings:
            n = cnt.get(cat, 0); cnt[cat] = n + 1
            o = dict(id=f"gr1_{cat}_{n:05d}", category=cat, kind='stuff', poly=r, thickness=THICK[cat], provenance=dict(module='m_ground_rebuild', note=prov))
            if group:
                o['surface_group'] = group
            new.append(o)
    road_poly = unary_union([street, curb]).buffer(EPS + GRID, join_style='mitre')
    if blds:
        road_poly = road_poly.difference(unary_union(blds).buffer(0.05))
    emit('road', tile(road_poly, fr),
          'GT drivable (+carpark) outline; height = smooth LiDAR road field')
    emit('sidewalk', tile(side.buffer(2 * GRID, join_style='mitre') if not side.is_empty else side, fs), 'GT walkway minus road/curb; height = smooth LiDAR sidewalk field, >= road + 6 cm near road')
    emit('terrain', tile(terr, ft), 'region minus street/curb/sidewalk; height = smooth LiDAR ground field (old surface where no LiDAR)')
    for k, run in enumerate(polys(curb, 0.02)):
        emit('curb', tile(run.buffer(2 * GRID, join_style='mitre'), fc, cell=8.0, convex=False), f'curb strip {CURB_W} m along the drivable boundary; top = adjacent surface clamped to road + [{CURB_MIN}, {CURB_MAX}]', group=f'gr1_curb_run{k:03d}')
    log['pieces'] = dict(cnt); log['pieces_lost'] = LOST[0]

    shapely.prepare(street)
    sidep = side if not side.is_empty else None

    def surf(xy):
        xy = np.atleast_2d(xy); z = ft(xy)
        if sidep is not None:
            m = shapely.contains_xy(sidep.buffer(0.05), xy[:, 0], xy[:, 1]); z = np.where(m, fs(xy), z)
        m = shapely.contains_xy(curb.buffer(0.05), xy[:, 0], xy[:, 1]); z = np.where(m, fc(xy), z)
        m = shapely.contains_xy(street.buffer(0.05), xy[:, 0], xy[:, 1]); z = np.where(m, fr(xy), z)
        return z
    nd = 0; out_objs = []
    for o in keep:
        cat = str(o.get('category', '')).lower()
        if o.get('kind') == 'stuff' and o.get('poly') and cat in DRAPE and not o.get('height'):
            P = poly3(o)
            if P.ndim == 2 and len(P) >= 3 and Polygon(P[:, :2]).buffer(0).intersects(region):
                z = surf(P[:, :2]) + MARK_UP
                q = dict(o); q['poly'] = [[float(x), float(y), round(float(zz), 4)] for (x, y), zz in zip(P[:, :2], z)]
                out_objs.append(q); nd += 1; continue
        out_objs.append(o)
    log['markings_redraped'] = nd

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
        known = np.where(inreg, ft(fn), zo)
        known[~inreg & ~np.isfinite(zo)] = np.nan
        Zf = build_field(known, fgx.shape)
        Zf = _limit_coarse(Zf)
        ffar = lambda xy: W.bilinear(Zf, fgx[0, 0], fgy[0, 0], FAR_RES, np.atleast_2d(np.asarray(xy, float)))
        emit('terrain', tile(far.buffer(EPS + GRID, join_style='mitre'), ffar, cell=FAR_CELL), 'far apron beyond the working region (orbit view): harmonic fill between the new terrain and the kept old ground')
        log['far_apron_m2'] = round(far.area)
    log['pieces'] = dict(cnt)
    s['objects'] = out_objs + new
    log['secs'] = round(time.time() - t0, 1)
    return s, log

