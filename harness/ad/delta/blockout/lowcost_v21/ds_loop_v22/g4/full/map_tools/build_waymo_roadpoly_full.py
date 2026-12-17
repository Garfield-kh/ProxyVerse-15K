#!/usr/bin/env python
"""GR2: build drivable (and optional walkway) polygons for a Waymo key from map polylines.

Usage: build_waymo_roadpoly.py KEY [--out DIR]
Output: <out>/<key>.json, same schema as nuScenes gt_footprints (regions.drivable_area MultiPolygon,
regions.ped_crossing, regions.walkway optional), scene XY coordinates.

Method (generic, no scene ids):
  1. Lane centrelines (surface/freeway/bike) resampled at STEP m.
  2. At each sample cast perpendicular rays both sides. Extent = distance to first road_edge hit
     if within DMAX, else default half width (lane-only coverage). Rays never cross a road_edge.
  3. Quads between consecutive samples, unioned; small closing; fill small holes; drop specks.
  4. Union with official crosswalk polygons clipped to a small buffer of the lane surface.
  5. Walkway (optional, heuristic): band outside BOUNDARY road edges, width from LiDAR
     sidewalk-class points near that edge, only where those points exist.
"""
import argparse, json, math, os, sys
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, MultiPolygon, Point, mapping, shape
from shapely.ops import unary_union

R = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2')
MAPDIR = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/map/gt_footprints_nullfixed')   # VAL64 copy: official map export of the new keys
STAGING = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')

STEP = 0.75          # lane resample step (m)
DMAX = 7.5           # max lane->road_edge distance treated as same paved surface (m)
HALF_W = 1.85        # default half lane width when no edge within DMAX (m)
MIN_EXT = 0.25       # min extent when edge very close
CLOSE = 0.6          # morphological closing radius (m)
HOLE_FILL = 25.0     # fill interior holes smaller than this (m^2)
SPECK = 4.0          # drop parts smaller than this (m^2)
SIMPLIFY = 0.05
EXT_MAX = 3.0        # max LiDAR-road extension beyond HALF_W when no road_edge is hit (m)
GAP_CLOSE = 2.5      # closing radius for gaps between lane strips (painted medians, TWLTL) (m)
GRID = 0.5           # LiDAR road occupancy grid (m)
FALLBACK_R = 30.0    # LiDAR fallback only within this distance of uncovered camera path (m)


def resample(pts, step):
    pts = np.asarray(pts, float)[:, :2]
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.r_[True, seg > 1e-6]
    pts = pts[keep]
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    n = max(2, int(math.ceil(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])]


def normals(p):
    d = np.zeros_like(p)
    d[1:-1] = p[2:] - p[:-2]
    d[0] = p[1] - p[0]
    d[-1] = p[-1] - p[-2]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.c_[-d[:, 1], d[:, 0]]


def ray_extent(P, N, edges_geom, dmax, default):
    """distance along +N from P to first hit of edges_geom (<= dmax) else default"""
    A = P + N * 0.02
    B = P + N * dmax
    rays = shapely.linestrings(np.stack([A, B], axis=1))
    hit = shapely.intersection(rays, edges_geom)
    out = np.full(len(P), default, float)
    hashit = np.zeros(len(P), bool)
    origins = shapely.points(P)
    for i, h in enumerate(hit):
        if h.is_empty:
            continue
        d = shapely.distance(origins[i], h)  # nearest point of intersection set
        out[i] = max(d, MIN_EXT)
        hashit[i] = True
    return out, hashit


class RoadGrid:
    """occupancy of near-ground LiDAR points labelled road (static semantic cloud)."""
    def __init__(self, key, cams):
        self.ok = False
        f = f'{STAGING}/{key}/materials/points_static_sem.npz'
        if not os.path.exists(f) or cams is None:
            return
        from scipy.spatial import cKDTree
        z = np.load(f)
        cls = list(z['seg_classes'])
        xyz = z['xyz'].astype(float)
        sem = z['sem'].astype(int)
        _, ci = cKDTree(cams[:, :2]).query(xyz[:, :2])
        low = xyz[:, 2] < cams[ci, 2] - 1.4
        road = low & (sem == cls.index('road')) if 'road' in cls else np.zeros(len(xyz), bool)
        nonroad_names = [c for c in ('sidewalk', 'terrain', 'vegetation', 'building', 'wall', 'fence') if c in cls]
        nonroad = low & np.isin(sem, [cls.index(c) for c in nonroad_names])
        if road.sum() < 100:
            return
        self.lo = xyz[:, :2].min(0) - 5
        hi = xyz[:, :2].max(0) + 5
        self.shape = tuple(((hi - self.lo) / GRID).astype(int) + 1)
        def occ(m):
            g = np.zeros(self.shape, np.int32)
            ij = ((xyz[m, :2] - self.lo) / GRID).astype(int)
            np.add.at(g, (ij[:, 0], ij[:, 1]), 1)
            return g
        r, n = occ(road), occ(nonroad)
        self.road = r > np.maximum(n, 0)          # majority road
        from scipy.ndimage import binary_closing
        self.road = binary_closing(self.road, iterations=1)
        self.ok = True

    def at(self, xy):
        ij = ((xy - self.lo) / GRID).astype(int)
        inb = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < self.shape[0]) & (ij[:, 1] < self.shape[1])
        out = np.zeros(len(xy), bool)
        out[inb] = self.road[ij[inb, 0], ij[inb, 1]]
        return out

    def extend(self, P, N, start, maxadd):
        """walk outward from start along N while LiDAR says road; return extra distance."""
        add = np.zeros(len(P))
        if not self.ok:
            return add
        steps = np.arange(GRID / 2, maxadd + 1e-6, GRID / 2)
        alive = np.ones(len(P), bool)
        miss = np.zeros(len(P), int)
        for d in steps:
            q = P + N * (start + d)[:, None] if np.ndim(start) else P + N * (start + d)
            r = self.at(q)
            miss = np.where(r, 0, miss + 1)
            alive &= miss < 2
            add = np.where(alive & r, d, add)
        return add

    def polygon(self):
        from scipy.ndimage import binary_opening, binary_fill_holes
        m = binary_opening(self.road, iterations=1)
        polys = []
        for i, j in zip(*np.nonzero(m)):
            x, y = self.lo + np.array([i, j]) * GRID
            polys.append(shapely.box(x, y, x + GRID, y + GRID))
        if not polys:
            return Polygon()
        g = unary_union(polys)
        return g.buffer(1.0).buffer(-1.5).buffer(0.5).simplify(0.15)


def clean(g):
    g = shapely.make_valid(g)
    g = g.buffer(CLOSE, join_style='round').buffer(-CLOSE, join_style='round')
    polys = [p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and p.area >= SPECK]
    out = []
    for p in polys:
        holes = [h for h in p.interiors if Polygon(h).area >= HOLE_FILL]
        out.append(Polygon(p.exterior, holes))
    g = unary_union(out).simplify(SIMPLIFY, preserve_topology=True)
    return g


def as_multi(g):
    if g.is_empty:
        return MultiPolygon([])
    if g.geom_type == 'Polygon':
        return MultiPolygon([g])
    return MultiPolygon([p for p in getattr(g, 'geoms', []) if p.geom_type == 'Polygon'])


def cams_of(key):
    try:
        sp = json.load(open(os.environ['G40_GATE_INPUTS']))['new']   # GOLD40 copy
        fr = json.load(open(sp))['frames']
        return np.array([np.array(json.loads(f['c2w']) if isinstance(f['c2w'], str) else f['c2w'])[:3, 3] for f in fr])
    except Exception:
        return None


def edge_side_filter(added, drv, lanes_geom, edge_geom):
    """keep pieces of `added` that are on the lane side of every road_edge (segment from piece
    to nearest lane centreline point must not cross a road_edge)."""
    if added.is_empty:
        return Polygon()
    if not edge_geom.is_empty:
        added = added.difference(edge_geom.buffer(0.05))
    keep = []
    for p in getattr(added, 'geoms', [added]):
        if p.geom_type != 'Polygon' or p.area < 0.5:
            continue
        c = p.representative_point()
        q = shapely.ops.nearest_points(c, lanes_geom)[1]
        seg = LineString([c, q])
        if edge_geom.is_empty or not seg.crosses(edge_geom) and not seg.intersects(edge_geom):
            keep.append(p)
    return unary_union(keep) if keep else Polygon()


def build(key, with_walkway=True):
    import shapely.ops
    gt = json.load(open(f'{MAPDIR}/{key}.json'))
    cams = cams_of(key)
    rg = RoadGrid(key, cams)
    off = np.array(gt['world_origin_offset'][:2])
    raw = json.load(open(gt['source']))
    T = lambda pts: (np.asarray(pts, float)[:, :2] - off)

    edges = [(e.get('type', ''), T(e['pts'])) for e in raw.get('road_edge', []) if len(e['pts']) >= 2]
    lanes = [(l.get('type', 0), T(l['pts'])) for l in raw.get('lane', []) if len(l['pts']) >= 2]
    edge_geom = shapely.MultiLineString([e[1] for e in edges]) if edges else shapely.from_wkt('LINESTRING EMPTY')

    quads = []
    n_hit = n_tot = n_ext = 0
    for ltype, pts in lanes:
        p = resample(pts, STEP)
        if len(p) < 2:
            continue
        nrm = normals(p)
        eL, hL = ray_extent(p, nrm, edge_geom, DMAX, HALF_W)
        eR, hR = ray_extent(p, -nrm, edge_geom, DMAX, HALF_W)
        n_hit += hL.sum() + hR.sum(); n_tot += 2 * len(p)
        if rg.ok:
            # no edge within DMAX: extend over contiguous LiDAR road, but never past an edge
            aL = rg.extend(p, nrm, HALF_W, EXT_MAX)
            aR = rg.extend(p, -nrm, HALF_W, EXT_MAX)
            # do not let the extension cross an edge further than DMAX either
            dL, _ = ray_extent(p, nrm, edge_geom, HALF_W + EXT_MAX, 1e9)
            dR, _ = ray_extent(p, -nrm, edge_geom, HALF_W + EXT_MAX, 1e9)
            eL = np.where(hL, eL, np.minimum(HALF_W + aL, dL))
            eR = np.where(hR, eR, np.minimum(HALF_W + aR, dR))
            n_ext += int(((~hL) & (aL > 0)).sum() + ((~hR) & (aR > 0)).sum())
        L = p + nrm * eL[:, None]
        Rr = p - nrm * eR[:, None]
        for i in range(len(p) - 1):
            q = Polygon([L[i], L[i + 1], Rr[i + 1], Rr[i]])
            if not q.is_valid:
                q = shapely.make_valid(q)
            quads.append(q)
    drv = clean(unary_union(quads)) if quads else Polygon()
    lanes_geom = shapely.MultiLineString([l[1] for l in lanes]) if lanes else None
    gap_m2 = 0.0
    if lanes_geom is not None and not drv.is_empty:
        closed = drv.buffer(GAP_CLOSE).buffer(-GAP_CLOSE)
        add = edge_side_filter(closed.difference(drv), drv, lanes_geom, edge_geom)
        gap_m2 = float(add.area)
        drv = clean(unary_union([drv, add]))
    lane_surface = drv
    # LiDAR fallback where the map does not cover the camera path (e.g. private roads / lots)
    fb_m2 = 0.0
    path_m2 = 0.0
    unc_frac = 0.0
    if cams is not None:
        inside = shapely.contains_xy(drv, cams[:, 0], cams[:, 1]) if not drv.is_empty else np.zeros(len(cams), bool)
        unc_frac = float(1 - inside.mean())
        if (~inside).sum() >= 3 and rg.ok:
            unc = shapely.MultiPoint(cams[~inside, :2]).buffer(FALLBACK_R)
            lp = rg.polygon().intersection(unc)
            # keep only lidar components that contain uncovered camera points
            comps = [c for c in getattr(lp, 'geoms', [lp]) if c.geom_type == 'Polygon'
                     and shapely.contains_xy(c.buffer(1.0), cams[~inside, 0], cams[~inside, 1]).any()]
            if comps:
                fb = unary_union(comps).difference(drv.buffer(0.01))
                if not edge_geom.is_empty:
                    fb = fb.difference(edge_geom.buffer(0.05))
                fb_m2 = float(fb.area)
                drv = clean(unary_union([drv, fb]))
        # the ego vehicle drove there: uncovered camera path buffered by half a car width
        inside = shapely.contains_xy(drv, cams[:, 0], cams[:, 1]) if not drv.is_empty else np.zeros(len(cams), bool)
        if (~inside).sum() >= 1:
            pb = shapely.LineString(cams[:, :2]).buffer(1.2, cap_style='flat') if len(cams) > 1 else Polygon()
            pb = pb.intersection(shapely.MultiPoint(cams[~inside, :2]).buffer(3.0))
            if not edge_geom.is_empty:
                pb = pb.difference(edge_geom.buffer(0.05))
            path_m2 = float(pb.difference(drv).area)
            drv = clean(unary_union([drv, pb]))

    cw = [Polygon(T(c['poly'])) for c in raw.get('crosswalk', []) if len(c['poly']) >= 3]
    cw = [shapely.make_valid(c) for c in cw]
    if cw:
        cwu = unary_union(cw)
        # crosswalk polygons run onto the sidewalk; only keep the parts on the lane side of
        # road edges and close to the lane surface
        add = edge_side_filter(cwu.intersection(lane_surface.buffer(1.0)).difference(lane_surface),
                               lane_surface, lanes_geom, edge_geom) if lanes_geom is not None else Polygon()
        drv = clean(unary_union([drv, add]))
    dw = [shapely.make_valid(Polygon(T(c['poly']))) for c in raw.get('driveway', []) if len(c['poly']) >= 3]

    walk = None
    walk_meta = {}
    if with_walkway:
        walk, walk_meta = build_walkway(key, edges, drv)

    regions = {
        'drivable_area': mapping(as_multi(drv)),
        'ped_crossing': mapping(as_multi(unary_union(cw) if cw else Polygon())),
        'driveway': mapping(as_multi(unary_union(dw) if dw else Polygon())),
    }
    aux = {}
    if walk is not None:
        # LiDAR-class sidewalk band is low confidence (sem 'sidewalk' bleeds onto planting strips);
        # kept out of regions so consumers do not treat it as GT walkway.
        aux['walkway_lidar_lowconf'] = mapping(as_multi(walk))
    out = {k: gt[k] for k in ('key', 'world_origin_offset', 'roi', 'lines', 'source', 'alignment') if k in gt}
    out['source_kind'] = 'derived_GR2_lane_ray_to_road_edge'
    out['regions'] = regions
    out['regions_aux'] = aux
    out['gr2_meta'] = {
        'version': 'gr2_v2_v26', 'params': dict(STEP=STEP, DMAX=DMAX, HALF_W=HALF_W, CLOSE=CLOSE, EXT_MAX=EXT_MAX, GAP_CLOSE=GAP_CLOSE,
                                                 HOLE_FILL=HOLE_FILL, SPECK=SPECK),
        'n_lanes': len(lanes), 'n_edges': len(edges), 'ray_hit_frac': float(n_hit / max(n_tot, 1)),
        'drivable_m2': float(drv.area), 'walkway': walk_meta,
        'lidar_ext_samples': n_ext, 'gap_fill_m2': gap_m2, 'cam_uncovered_by_map': unc_frac,
        'lidar_fallback_m2': fb_m2, 'path_fill_m2': path_m2, 'lidar_ok': bool(rg.ok),
        'walkway_is_heuristic': True,
    }
    return out, drv, walk


def build_walkway(key, edges, drv):
    """Band outside BOUNDARY road edges; width per edge sample from LiDAR sidewalk points."""
    f = f'{STAGING}/{key}/materials/points_static_sem.npz'
    if not os.path.exists(f):
        return None, {'status': 'no_lidar'}
    z = np.load(f)
    cls = list(z['seg_classes'])
    if 'sidewalk' not in cls:
        return None, {'status': 'no_sidewalk_class'}
    sw = z['xyz'][z['sem'] == cls.index('sidewalk')][:, :2].astype(float)
    if len(sw) < 50:
        return None, {'status': 'few_sidewalk_pts', 'n': int(len(sw))}
    from scipy.spatial import cKDTree
    tree = cKDTree(sw)
    bands = []
    used = 0
    for et, pts in edges:
        if et != 'BOUNDARY':
            continue
        p = resample(pts, 1.0)
        if len(p) < 2:
            continue
        nrm = normals(p)
        # outward side = side whose probe point is NOT in drivable
        probe = p + nrm * 1.0
        inside = shapely.contains_xy(drv, probe[:, 0], probe[:, 1])
        sgn = np.where(inside, -1.0, 1.0)
        out_n = nrm * sgn[:, None]
        W = np.zeros(len(p))
        for i in range(len(p)):
            # sidewalk points in a 1.5 m-long strip outward 0..6 m
            c = p[i] + out_n[i] * 3.0
            idx = tree.query_ball_point(c, 3.4)
            if len(idx) < 4:
                continue
            q = sw[idx] - p[i]
            along = q @ np.array([out_n[i, 1], -out_n[i, 0]])
            dist = q @ out_n[i]
            m = (np.abs(along) < 1.0) & (dist > 0) & (dist < 6.0)
            if m.sum() < 4:
                continue
            W[i] = np.clip(np.percentile(dist[m], 90), 1.2, 5.0)
        if (W > 0).sum() < 3:
            continue
        # smooth widths, keep runs where supported
        Ws = np.convolve(W, np.ones(5) / 5, mode='same')
        for i in range(len(p) - 1):
            if W[i] <= 0 or W[i + 1] <= 0:
                continue
            q = Polygon([p[i], p[i + 1], p[i + 1] + out_n[i + 1] * Ws[i + 1], p[i] + out_n[i] * Ws[i]])
            if q.is_valid:
                bands.append(q)
        used += 1
    if not bands:
        return None, {'status': 'no_supported_edges', 'n_sw_pts': int(len(sw))}
    w = clean(unary_union(bands)).difference(drv)
    w = clean(w) if not w.is_empty else w
    return w, {'status': 'ok', 'edges_used': used, 'area_m2': float(w.area), 'n_sw_pts': int(len(sw))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('key')
    ap.add_argument('--out', default=R + '/GM/GR2/poly')
    ap.add_argument('--no_walkway', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out, drv, walk = build(a.key, not a.no_walkway)
    fp = f'{a.out}/{a.key}.json'
    if os.path.exists(fp):
        import shutil, time
        shutil.copy2(fp, fp + '.bak_' + time.strftime('%H%M%S'))
    json.dump(out, open(fp, 'w'))
    print(a.key, json.dumps(out['gr2_meta']))


if __name__ == '__main__':
    main()
