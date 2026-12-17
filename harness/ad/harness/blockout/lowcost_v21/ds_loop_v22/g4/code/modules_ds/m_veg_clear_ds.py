
"""m_veg_clear_ds.py (release copy; see the README)"""

if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import sys as _g13_sys, os as _g13_os
for _p in ((__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'), (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g13/mods')):
    if _p not in _g13_sys.path:
        _g13_sys.path.insert(1, _p)

import argparse
import copy
import glob
import json
import math
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeWarning, linprog, lsq_linear
from scipy.spatial import ConvexHull, cKDTree
from shapely import affinity
from shapely.geometry import MultiPoint, Point, Polygon, box
from shapely.ops import triangulate, unary_union
from shapely.prepared import prep

from _ds_input_policy import default_ds_staging
NAME = 'm_veg_clear'
VEG = {'tree', 'palm tree', 'palm', 'shrub', 'hedge', 'bush', 'vegetation'}
GROUND = {'road', 'sidewalk', 'terrain', 'ground', 'parking', 'other_ground',
          'lane_marking', 'crosswalk', 'curb'}
ROAD = {'road', 'drivable area', 'drivable_area', 'lane', 'driveway'}

GROUND_STUFF = {'terrain', 'road', 'sidewalk', 'crosswalk', 'marking', 'grass',
    'parking', 'ground', 'drivable area', 'lane', 'carpark', 'ped crossing',
    'plaza', 'path', 'footpath', 'driveway', 'median', 'island', 'gravel',
    'dirt', 'sand', 'lawn', 'other ground'}
ANGLES = np.arange(48) * (2 * np.pi / 48)
CIRCLE = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
SIGNS = np.array([[x, y, z] for x in (-.5, .5)
                  for y in (-.5, .5) for z in (-.5, .5)])
QUAD_X, QUAD_W = np.polynomial.legendre.leggauss(12)
EPS = 1e-7

def category(o):
    return str(o.get('category', '')).strip().lower().replace('_', ' ')

def is_veg(o):
    return category(o) in VEG and o.get('kind', 'static') in ('static', 'stuff')

def polygon(xy):
    if len(xy) < 3:
        return Polygon()
    g = Polygon(np.asarray(xy)[:, :2])
    return g if g.is_valid else g.buffer(0)

def polys(g):
    if g.is_empty:
        return []
    if g.geom_type == 'Polygon':
        return [g]
    return [p for c in getattr(g, 'geoms', []) for p in polys(c)]

class Primitive:
    def __init__(self, part):
        self.part = part
        self.c = np.asarray(part['center'], float)
        self.s = np.abs(np.asarray(part['size'], float))
        self.R = np.asarray(part.get('R', np.eye(3)), float)
        self.shape = part.get('shape', 'box')
        self.upright = np.max(np.abs(self.R[2, :2])) < 1e-7 and self.R[2, 2] > .999999
        self.vertices = self.c + (SIGNS * self.s) @ self.R.T
        self.lo, self.hi = self.vertices.min(0), self.vertices.max(0)
        self._hull = None
        if self.shape == 'ell':
            cov = self.R @ np.diag((self.s / 2) ** 2) @ self.R.T
            span = np.sqrt(np.diag(cov))
            self.lo, self.hi = self.c - span, self.c + span
            ev, vec = np.linalg.eigh(cov[:2, :2])
            self.foot = polygon(self.c[:2] + (CIRCLE * np.sqrt(np.maximum(ev, 0))) @ vec.T)
            self.Q = self.R @ np.diag(4 / np.maximum(self.s, 1e-9) ** 2) @ self.R.T
            self.invxy = np.linalg.inv(self.Q[:2, :2])
        elif self.shape in ('cyl', 'cone'):
            ring = CIRCLE * (self.s[:2] / 2)
            lower = np.column_stack((ring, np.full(len(ring), -self.s[2] / 2)))
            upper = (np.array([[0, 0, self.s[2] / 2]]) if self.shape == 'cone'
                     else np.column_stack((ring, np.full(len(ring), self.s[2] / 2))))
            self.vertices = self.c + np.vstack((lower, upper)) @ self.R.T
            self.lo, self.hi = self.vertices.min(0), self.vertices.max(0)
            self.foot = MultiPoint(self.vertices[:, :2]).convex_hull
        else:
            self.foot = MultiPoint(self.vertices[:, :2]).convex_hull
        self.radius = float(np.linalg.norm(np.maximum(self.c[:2] - self.lo[:2],
                                                        self.hi[:2] - self.c[:2])))

    def contains(self, xyz):
        q = (np.asarray(xyz) - self.c) @ self.R / np.maximum(self.s / 2, 1e-9)
        if self.shape == 'ell':
            return (q ** 2).sum(1) <= 1 + EPS
        if self.shape == 'cyl':
            return (q[:, :2] ** 2).sum(1) <= 1 + EPS
        if self.shape == 'cone':
            return ((q[:, :2] ** 2).sum(1) <= ((1 - q[:, 2]) / 2) ** 2 + EPS)
        return np.max(np.abs(q), axis=1) <= 1 + EPS

    def inside(self, xyz):
        q = (np.asarray(xyz) - self.c) @ self.R
        return self.contains(xyz) & (np.abs(q[:, 2]) <= self.s[2] / 2 + EPS)

    def section(self, z):
        if not self.lo[2] - EPS <= z <= self.hi[2] + EPS:
            return Polygon()
        if self.shape == 'ell':
            dz = z - self.c[2]
            shift = -self.invxy @ self.Q[:2, 2] * dz
            k = 1 - dz * dz * (self.Q[2, 2] - self.Q[2, :2] @ self.invxy @ self.Q[:2, 2])
            if k <= EPS:
                return Polygon()
            ev, vec = np.linalg.eigh(self.invxy * k)
            return polygon(self.c[:2] + shift + (CIRCLE * np.sqrt(np.maximum(ev, 0))) @ vec.T)
        if self.upright:
            if self.shape == 'cone':
                f = (self.hi[2] - z) / max(self.s[2], EPS)
                return affinity.scale(self.foot, f, f, origin=tuple(self.c[:2]))
            return self.foot

        if self._hull is None:
            h = ConvexHull(self.vertices)
            self._hull = np.unique(np.sort(np.vstack((h.simplices[:, [0, 1]],
                                                      h.simplices[:, [1, 2]],
                                                      h.simplices[:, [0, 2]])), axis=1), axis=0)
        a = self.vertices[self._hull[:, 0]]
        b = self.vertices[self._hull[:, 1]]
        dz = b[:, 2] - a[:, 2]
        valid = (np.abs(dz) > EPS) & ((a[:, 2] - z) * (b[:, 2] - z) <= EPS)
        q = a[valid] + ((z - a[valid, 2]) / dz[valid])[:, None] * (b[valid] - a[valid])
        return MultiPoint(q[:, :2]).convex_hull if len(q) >= 3 else Polygon()

def object_parts(o):
    parts = o.get('parts') or []
    if parts:
        return [(i, p) for i, p in enumerate(parts) if all(k in p for k in ('center', 'size'))]
    if o.get('poly'):
        return []
    return [('box:' + str(i), dict(b, shape='box')) for i, b in enumerate(o.get('boxes') or [])
            if b.get('frame', -1) == -1]

def crown(o, p):
    if not o.get('parts'):
        return False
    role = str(p.get('role', p.get('sub', ''))).lower()
    if role in ('trunk', 'body', 'stem'):
        return False
    has_trunk = bool(trunks(o))
    return role in ('crown', 'canopy', 'branch', 'twig', 'foliage') or (
        (category(o) in ('tree', 'palm tree', 'palm') or has_trunk) and
        (p.get('shape') in ('ell', 'cone', 'box') or
         (p.get('shape') == 'cyl' and max(p['size'][:2]) >= p['size'][2])))

def box_overlap(a, b):
    if np.any(a.hi <= b.lo + EPS) or np.any(b.hi <= a.lo + EPS):
        return False
    axes = [*a.R.T, *b.R.T]
    axes += [np.cross(x, y) for x in a.R.T for y in b.R.T]
    d = b.c - a.c
    for axis in axes:
        if np.linalg.norm(axis) < 1e-8:
            continue
        ra = np.abs(a.R.T @ axis) @ (a.s / 2)
        rb = np.abs(b.R.T @ axis) @ (b.s / 2)
        if abs(d @ axis) >= ra + rb - 1e-8:
            return False
    return True

def vehicle_overlap(p, b):
    if not box_overlap(p, b):
        return False
    if not p.foot.intersects(b.foot):
        return False
    if p.shape == 'ell':
        scale = np.diag(2 / np.maximum(p.s, 1e-9)) @ p.R.T
        sol = lsq_linear(scale @ b.R, scale @ (p.c - b.c),
                         bounds=(-b.s / 2, b.s / 2), tol=1e-9)
        return float(sol.fun @ sol.fun) < 1 - 1e-7
    if p.shape == 'box':
        return True

    ring = CIRCLE / math.cos(math.pi / len(CIRCLE)) * p.s[:2] / 2
    low = np.column_stack((ring, np.full(len(ring), -p.s[2] / 2)))
    high = (np.array([[0, 0, p.s[2] / 2]]) if p.shape == 'cone' else
            np.column_stack((ring, np.full(len(ring), p.s[2] / 2))))
    eq = ConvexHull(np.vstack((low, high)) @ p.R.T).equations
    A = np.vstack((eq[:, :3], b.R.T, -b.R.T))
    rhs = np.concatenate((-eq[:, 3], b.s / 2 + b.R.T @ (b.c - p.c),
                           b.s / 2 - b.R.T @ (b.c - p.c)))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=OptimizeWarning, message='Unrecognized options detected.*')
        sol = linprog([0, 0, 0, -1], A_ub=np.column_stack((A, np.ones(len(A)))),
                      b_ub=rhs, bounds=[(None, None)] * 3 + [(0, None)], method='highs',
                      options={'threads': 1})
    return bool(sol.success and sol.x[3] > 1e-6)

class Evidence:

    def __init__(self, scene, lidar, gt):
        self.xyz = np.asarray(lidar['xyz'], float)
        labels = [x.decode() if isinstance(x, bytes) else str(x) for x in lidar['seg_classes']]
        sem = np.asarray(lidar['sem']).reshape(-1)
        self.ground = self.xyz[np.isin(sem, [i for i, x in enumerate(labels) if x in GROUND])]
        self.gtree = cKDTree(self.ground[:, :2]) if len(self.ground) else None
        self.vegetation = self.xyz[np.isin(sem, [i for i, x in enumerate(labels) if x == 'vegetation'])]
        self.vtree = cKDTree(self.vegetation[:, :2]) if len(self.vegetation) else None
        self.vehicles = []
        items = gt if isinstance(gt, list) else gt.get('objects', [])
        seen = set()
        for o in items:
            cls = str(o.get('cls', o.get('category', ''))).lower()
            if not (cls == 'vehicle' or cls.startswith('vehicle.') or cls in
                    ('car', 'truck', 'bus', 'trailer', 'van', 'motorcycle', 'bicycle', 'cyclist')):
                continue
            for b in o.get('track', o.get('boxes', [])):
                if not all(k in b for k in ('center', 'size')) or min(b['size']) <= 0:
                    continue

                token = json.dumps([o.get('id'), b.get('f', b.get('frame')), b['center'], b['size'], b.get('R')])
                if token in seen:
                    continue
                seen.add(token)
                pb = Primitive(dict(b, shape='box'))
                self.vehicles.append((pb, o.get('id'), b.get('f', b.get('frame', -1)), cls))
        self.btree = cKDTree([b.c[:2] for b, *_ in self.vehicles]) if self.vehicles else None
        self.max_brad = max((b.radius for b, *_ in self.vehicles), default=0)
        from shapely.geometry import shape
        region = lidar.get('drivable_area')
        mapped = shape(region).buffer(0) if region else Polygon()
        self.path = unary_union([b.foot for b, *_ in self.vehicles]).buffer(.5) if self.vehicles else Polygon()
        self.road = unary_union([mapped, self.path])
        self.road_source = 'official drivable_area + GT buffered footprints' if not mapped.is_empty else 'GT vehicle footprints buffered 0.5m'
        self.n_road_polys = len(polys(mapped))
        self.n_road_cells = 0
        self.preproad = prep(self.road)
        self._ground_cache = {}
        self.deferred_fixes = {}

    def ground_z(self, xy):
        key = tuple(np.round(np.asarray(xy)[:2], 4))
        if key in self._ground_cache:
            return self._ground_cache[key]
        if self.gtree is None:
            return None
        ids = self.gtree.query_ball_point(xy, 2.)
        if len(ids) < 5:
            dist, ids0 = self.gtree.query(xy, k=min(12, len(self.ground)))
            ids = np.atleast_1d(ids0)[np.atleast_1d(dist) <= 8.].tolist()
        z = float(np.percentile(self.ground[ids, 2], 10)) if ids else None
        self._ground_cache[key] = z
        return z

    def ground_range(self, footprint):
        if footprint.is_empty:
            return None
        samples = [footprint.representative_point(), footprint.centroid]
        for g in polys(footprint):
            coords = list(g.exterior.coords)
            samples += [Point(x) for x in coords[::max(1, len(coords) // 8)][:9]]
        zz = [self.ground_z((p.x, p.y)) for p in samples]
        zz = [z for z in zz if z is not None]
        return (min(zz), max(zz)) if zz else None

    def collisions(self, p):
        if self.btree is None:
            return []
        ids = self.btree.query_ball_point(p.c[:2], p.radius + self.max_brad)
        result = []
        for i in sorted(ids):
            b, track, frame, cls = self.vehicles[i]
            if vehicle_overlap(p, b):
                result.append(dict(track_id=track, frame=frame, cls=cls, top=float(b.hi[2]), index=i))
        return result

def measure_road(p, ev):
    if not ev.preproad.intersects(p.foot):
        return dict(volume_m3=0., footprint_m2=0., ground=None, clearance=None)
    overlap = p.foot.intersection(ev.road)
    gr = ev.ground_range(overlap)
    if gr is None:
        return dict(volume_m3=0., footprint_m2=0., ground=None, clearance=None,
                    missing_ground=True)

    low, high = max(p.lo[2], gr[0]), min(p.hi[2], gr[1] + 2.5)
    if high <= low + EPS:
        return dict(volume_m3=0., footprint_m2=0., ground=list(gr), clearance=gr[1] + 2.5)
    zs = (QUAD_X + 1) * (high - low) / 2 + low
    sections = [p.section(float(z)).intersection(ev.road) for z in zs]
    areas = np.array([s.area for s in sections])
    mid = p.section(float(np.clip(p.c[2], low + 1e-8, high - 1e-8))).intersection(ev.road)
    footprint = unary_union(sections + [mid]).area
    return dict(volume_m3=float(areas @ QUAD_W * (high - low) / 2),
                footprint_m2=float(footprint), ground=list(gr), clearance=gr[1] + 2.5)

def poly_measure(o, ev):
    g = polygon(o['poly'])
    z = np.asarray(o['poly'], float)[:, 2]
    lo, hi = float(z.min()), float(z.max() + o.get('height', o.get('thickness', .05)))
    area = g.intersection(ev.road).area if ev.preproad.intersects(g) else 0.
    gr = ev.ground_range(g.intersection(ev.road)) if area > EPS else None
    h = max(0., min(hi, gr[1] + 2.5) - max(lo, gr[0])) if gr else 0.
    hits = []
    for i, (b, track, frame, cls) in enumerate(ev.vehicles):
        if hi > b.lo[2] + EPS and lo < b.hi[2] - EPS and g.intersection(b.foot).area > EPS:
            hits.append(dict(track_id=track, frame=frame, cls=cls, top=float(b.hi[2]), index=i))
    return dict(volume_m3=area * h, footprint_m2=area if h > EPS else 0.,
                ground=list(gr) if gr else None, clearance=gr[1] + 2.5 if gr else None), hits

def _detect(scene, ev):
    hits = []
    for oi, o in enumerate(scene['objects']):
        if not is_veg(o):
            continue
        ph = []
        if o.get('poly') and not o.get('parts'):
            measures = [('poly', poly_measure(o, ev))]
        else:
            measures = []
            for pi, part in object_parts(o):
                if min(part['size']) <= EPS:
                    continue
                p = Primitive(part)
                measures.append((pi, (measure_road(p, ev), ev.collisions(p))))
        for pi, (m, collisions) in measures:
            road_hit = m['volume_m3'] > 1e-6
            if road_hit or collisions:
                ph.append(dict(part=pi, reasons=(['low_road'] if road_hit else []) +
                               (['gt_vehicle'] if collisions else []), **m,
                               gt_count=len(collisions), gt_intersections=collisions))
        if ph:
            xy = (np.mean(np.asarray(o['poly'])[:, :2], axis=0).tolist() if o.get('poly')
                  else list((o.get('boxes') or [dict(center=[0, 0, 0])])[0]['center'][:2]))
            hits.append(dict(id=o.get('id'), object_index=oi, xy=xy, category=category(o),
                             n_parts=len(ph), parts=ph))
    return hits

def detect(scene, lidar, gt_boxes):

    return _detect(scene, Evidence(scene, lidar, gt_boxes))

def trunks(o):
    if not o.get('parts') and category(o) in ('tree', 'palm tree', 'palm'):

        return [p for _, p in object_parts(o)]
    result = []
    for _, p in object_parts(o):
        role = str(p.get('role', p.get('sub', ''))).lower()

        if role == 'trunk' or (not role and p.get('shape') == 'cyl' and
                p['size'][2] > 1.5 * max(p['size'][:2]) and
                abs(np.asarray(p.get('R', np.eye(3)))[2, 2]) > .95):
            result.append(p)
    return result

def trunk_base_footprint(t):
    p = Primitive(t)
    if p.upright:
        return p.foot
    ring = np.column_stack((CIRCLE * p.s[:2] / 2, np.full(len(CIRCLE), -p.s[2] / 2)))
    return MultiPoint((p.c + ring @ p.R.T)[:, :2]).convex_hull

def trunk_base_point(t):
    p = Primitive(t)
    return Point((p.c - p.R[:, 2] * p.s[2] / 2)[:2])

def offroad_rooted(o, ev):

    ts = trunks(o)
    return bool(ts) and all(not ev.road.covers(trunk_base_point(t)) for t in ts)

def base_clearance(o, ev):
    parts = [Primitive(p) for _, p in object_parts(o) if min(p['size']) > EPS]
    if not parts:
        return None
    p = min(parts, key=lambda p: p.lo[2])
    ground = ev.ground_z(p.c[:2])
    if ground is None:
        measured = ev.ground_range(p.foot)
        ground = measured[1] if measured else None
    return float(p.lo[2] - ground) if ground is not None else None

def crown_support_gap(o):
    ts = trunks(o)
    foliage = [p for _, p in object_parts(o) if crown(o, p) and
               str(p.get('role', p.get('sub', ''))).lower() not in ('branch', 'twig')]
    if not ts or not foliage:
        return None
    return float(min(Primitive(p).lo[2] for p in foliage) -
                 max(Primitive(p).hi[2] for p in ts))

def trim_crown(part, cutoff):
    p = Primitive(part)
    if not p.upright or p.hi[2] - cutoff < .5:
        return None
    if cutoff <= p.lo[2] + EPS:
        return copy.deepcopy(part)
    q = copy.deepcopy(part)
    height = float(p.hi[2] - cutoff)
    fraction = height / p.s[2]
    s = p.s.copy()
    s[2] = height

    if p.shape == 'ell':
        s[:2] *= math.sqrt(fraction)
    elif p.shape == 'cone':
        s[:2] *= fraction
    q['size'] = s.tolist()
    q['center'] = [*p.c[:2].tolist(), float((p.hi[2] + cutoff) / 2)]
    return q

def refit_box(o):

    if not o.get('parts'):
        return
    corners = np.vstack([Primitive(p).c + (SIGNS * np.abs(p['size'])) @
                          np.asarray(p.get('R', np.eye(3))).T for p in o['parts']])
    for b in o.get('boxes') or []:
        if b.get('frame', -1) != -1:
            continue
        r = np.asarray(b.get('R', np.eye(3)), float)
        local = corners @ r
        low, high = local.min(0), local.max(0)
        b['center'] = (r @ ((low + high) / 2)).tolist()
        b['size'] = (high - low).tolist()

def part_hit(p, ev):
    m = measure_road(p, ev)
    return m['volume_m3'] > 1e-6 or bool(ev.collisions(p))

def support_points(p, ev, trunk=False):
    if ev.vtree is None:
        return np.empty((0, 3))
    ids = ev.vtree.query_ball_point(p.c[:2], p.radius + .05)
    pts = ev.vegetation[ids]
    pts = pts[p.inside(pts)]
    if trunk:

        gz = ev.ground_z(p.c[:2])
        if gz is not None:
            pts = pts[(pts[:, 2] > gz + .25) & (pts[:, 2] < min(p.hi[2], gz + 2.5))]
    return pts

def trunk_supported(p, ev):
    pts = support_points(p, ev, True)
    return len(pts) > 0

def crown_candidate(o, part, ev, others):
    p = Primitive(part)
    if not p.upright:
        return None
    candidates = []

    m = measure_road(p, ev)
    cutoff = max(m['clearance'] or -math.inf,
                 max((c['top'] for c in ev.collisions(p)), default=-math.inf)) + .04
    q = trim_crown(part, cutoff)
    if q is not None and not part_hit(Primitive(q), ev):
        candidates.append(q)
    for axes in ((0,), (1,), (0, 1)):
        def scaled(f):
            q = copy.deepcopy(part)
            for axis in axes:
                q['size'][axis] = float(p.s[axis] * f)
            return q
        smallest = max(min(.5, p.s[a]) / p.s[a] for a in axes)
        if smallest >= 1 or part_hit(Primitive(scaled(smallest)), ev):
            continue
        lo, hi = smallest, 1.
        for _ in range(18):
            mid = (lo + hi) / 2
            if part_hit(Primitive(scaled(mid)), ev):
                hi = mid
            else:
                lo = mid
        candidates.append(scaled(max(smallest, lo - .002)))

    if p.shape == 'ell':
        for axis in (0, 1):
            for direction in (-1., 1.):
                def side_scaled(f):
                    q = copy.deepcopy(part)
                    sizes = p.s.copy()
                    sizes[axis] *= f
                    sizes[1-axis] *= math.sqrt(f)
                    center = p.c + p.R[:,axis] * direction * (1-f)*p.s[axis]/2
                    q['size'] = sizes.tolist()
                    q['center'] = center.tolist()
                    return q
                smallest = max(min(.5,p.s[axis])/p.s[axis],
                               (min(.5,p.s[1-axis])/p.s[1-axis])**2)
                if smallest >= 1 or part_hit(Primitive(side_scaled(smallest)), ev):
                    continue
                lo,hi=smallest,1.
                for _ in range(18):
                    mid=(lo+hi)/2
                    if part_hit(Primitive(side_scaled(mid)),ev):hi=mid
                    else:lo=mid
                candidates.append(side_scaled(max(smallest,lo-.002)))
    candidates.sort(key=lambda q: -float(np.prod(q['size'])))
    for q in candidates:
        trial = copy.deepcopy(o)
        pi = next((i for i,pp in enumerate(trial.get('parts', [])) if pp == part), None)
        if pi is None:
            continue
        trial['parts'][pi] = q
        gb, ga = crown_support_gap(o), crown_support_gap(trial)
        cb, ca = base_clearance(o, ev), base_clearance(trial, ev)
        if gb is not None and ga is not None and ga > max(.5, gb) + EPS:
            continue
        if cb is not None and ca is not None and ca > max(.25, cb) + EPS:
            continue

        qp = Primitive(q)
        if any(overlap_volume(p, Primitive(t)) > 1e-5 and
               overlap_volume(qp, Primitive(t)) < 1e-6 for t in trunks(o)):
            continue
        if not static_clear(q, others, original=p):
            continue
        return q
    return None

def load_evidence(staging, key):
    root = Path(staging) / key / 'materials'
    with np.load(root / 'points_static_sem.npz', allow_pickle=False) as data:
        lidar = {k: data[k] for k in ('xyz', 'sem', 'seg_classes')}
    gt = []
    paths = sorted((root / 'labels').glob('*_seq/objects_gt.json'))
    if not paths:
        raise FileNotFoundError('GT labels missing: ' + str(root))
    for p in paths:
        d = json.loads(p.read_text())
        gt.extend(d if isinstance(d, list) else d['objects'])
    candidates = [Path((__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs/map')) / (key + '.json')]
    mp = next((p for p in candidates if p.exists()), None)
    if mp is None:
        raise FileNotFoundError('official footprint map missing for ' + key)
    lidar['drivable_area'] = json.loads(mp.read_text()).get('regions', {}).get('drivable_area')
    labels = [str(x) for x in lidar['seg_classes']]
    mask = np.isin(lidar['sem'], [i for i, x in enumerate(labels) if x in ('sidewalk', 'terrain')])
    lidar['relocation_ground'] = lidar['xyz'][mask]
    return lidar, gt

def largest_rectangle(free, p):

    if free.is_empty:
        return None
    r = p.R[:2, :2]
    local = affinity.affine_transform(free, [r[0, 0], r[1, 0], r[0, 1], r[1, 1],
                                            -p.c[:2] @ r[:, 0], -p.c[:2] @ r[:, 1]])
    low = np.array(local.bounds[:2]); high = np.array(local.bounds[2:])
    ns = np.minimum(64, np.maximum(4, np.ceil((high - low) / .15))).astype(int)
    step = (high - low) / ns
    if min(step) <= EPS:
        return None
    covered = prep(local)
    heights = np.zeros(ns[0], int)
    best_area = 0
    best = None
    for iy in range(ns[1]):
        y0 = low[1] + iy * step[1]
        for ix in range(ns[0]):
            x0 = low[0] + ix * step[0]
            inside = covered.covers(box(x0, y0, x0 + step[0], y0 + step[1]))
            heights[ix] = heights[ix] + 1 if inside else 0
        stack = []
        for ix in range(ns[0] + 1):
            height = int(heights[ix]) if ix < ns[0] else 0
            start = ix
            while stack and stack[-1][1] > height:
                left, hh = stack.pop()
                area = (ix - left) * hh
                if area > best_area:
                    best_area = area
                    best = (low[0] + left * step[0], low[1] + (iy + 1 - hh) * step[1],
                            low[0] + ix * step[0], low[1] + (iy + 1) * step[1])
                start = left
            if not stack or stack[-1][1] < height:
                stack.append((start, height))
    if best is None:
        return None
    low, high = np.asarray(best[:2]) + .005, np.asarray(best[2:]) - .005
    if min(high - low) < .2 or np.prod(high - low) < .04:
        return None
    return p.c[:2] + r @ ((low + high) / 2), high - low

def obstacles(scene, exclude=None):
    result = []
    for oi, o in enumerate(scene['objects']):
        if oi == exclude or o.get('kind') in ('dynamic', 'human'):
            continue
        if o.get('parts') or o.get('boxes'):
            result += [(oi, Primitive(p)) for _, p in object_parts(o) if min(p['size']) > EPS]
        elif o.get('poly') and category(o) not in GROUND_STUFF:
            poly = np.asarray(o['poly'], float)
            thickness = max(0., float(o.get('thickness', .05) or 0.))
            height = max(0., float(o.get('height', 0.) or 0.))
            z0 = float(poly[:, 2].min() - thickness)
            z1 = float(poly[:, 2].max() + max(height, thickness, .05))
            g = polygon(poly)

            if g.is_empty or g.area < 1e-8:
                g = MultiPoint(poly[:, :2]).convex_hull.buffer(max(thickness, .05) / 2)
            result.append((oi, (g, z0, z1)))
    return result

def overlap_volume(p, other):
    if isinstance(other, tuple):
        foot, z0, z1 = other
        section = lambda z: foot
    else:
        foot, z0, z1 = other.foot, other.lo[2], other.hi[2]
        section = other.section
    low, high = max(p.lo[2], z0), min(p.hi[2], z1)
    if high <= low or not p.foot.intersects(foot):
        return 0.
    zs = (QUAD_X+1)*(high-low)/2+low
    areas = np.array([p.section(float(z)).intersection(section(float(z))).area for z in zs])
    return float(areas @ QUAD_W * (high-low)/2)

def static_clear(q, others, original=None):
    p = Primitive(q)
    for other in others:
        if isinstance(other, tuple):
            g, z0, z1 = other
        else:
            g, z0, z1 = other.foot, other.lo[2], other.hi[2]
        if p.hi[2] > z0 + EPS and p.lo[2] < z1 - EPS and p.foot.intersection(g).area > EPS:
            vol = overlap_volume(p, other)
            if vol > 1e-7 and (original is None or vol > overlap_volume(original, other) + 1e-7):
                return False
    return True

def clear_candidate(q, ev, others, original=None):
    p = Primitive(q)
    if p.foot.intersection(ev.road).area > EPS or ev.collisions(p):
        return False
    return static_clear(q, others, original)

def grounded_candidate(part, ev, others, relocation_ground, allow_move):
    p = Primitive(part)
    if not p.upright:
        return None, 'non-upright grounded template retained', {}
    pts = support_points(p, ev)
    evidence = dict(original_vegetation_returns=len(pts))

    if allow_move and len(relocation_ground) and ev.vtree is not None:
        ids = ev.vtree.query_ball_point(p.c[:2], max(5., p.radius))
        vp = ev.vegetation[ids]
        if len(vp):
            ground_tree = cKDTree(relocation_ground[:, :2])
            dist, gi = ground_tree.query(vp[:, :2])
            vp = vp[dist < .6]
            if len(vp):
                cells = np.unique(np.round(vp[:, :2] / .35).astype(int), axis=0) * .35
                cells = sorted(cells.tolist(), key=lambda xy: (np.linalg.norm(np.asarray(xy)-p.c[:2]), xy))
                for xy in cells[:80]:
                    if ev.road.distance(Point(xy)) < .15:
                        continue
                    gz = ev.ground_z(xy)
                    if gz is None:
                        continue
                    for scale in (1., .75, .5, .3):
                        q = copy.deepcopy(part)
                        q['size'][:2] = (p.s[:2] * scale).tolist()
                        q['center'] = [*xy, float(gz + p.s[2] / 2)]
                        qp = Primitive(q)
                        if min(qp.s) < .12:
                            continue
                        if not clear_candidate(q, ev, others):
                            continue
                        supported = support_points(qp, ev)
                        if len(supported) >= 5:
                            evidence.update(destination_vegetation_returns=len(supported), ground_z=gz,
                                            displacement_m=float(np.linalg.norm(qp.c[:2]-p.c[:2])))
                            return q, 'move whole template to nearest tested LiDAR-supported sidewalk/terrain location', evidence

    blocked = [ev.road.buffer(.04)]
    for c in ev.collisions(p):
        blocked.append(ev.vehicles[c['index']][0].foot.buffer(.04))
    free = p.foot.difference(unary_union(blocked))
    fit = largest_rectangle(free, p)
    if fit is None:
        return None, 'no safe complete template footprint remains', evidence
    xy, size = fit
    q = copy.deepcopy(part)
    q['size'][:2] = size.tolist()
    gz = ev.ground_z(xy)
    if gz is None or p.hi[2] - gz < .2:
        return None, 'insufficient local ground evidence', evidence
    q['center'] = [*xy.tolist(), float((p.hi[2]+gz)/2)]
    q['size'][2] = float(p.hi[2]-gz)
    if clear_candidate(q, ev, others, original=p):
        evidence.update(ground_z=gz, retained_vegetation_returns=len(support_points(Primitive(q), ev)),
                        collision_rule='no new pair and no increased intersection volume')
        return q, 'shrink single template away from road/GT, original top retained, base on LiDAR ground', evidence
    return None, 'candidate conflicts with road/GT/static solid', evidence

def relocate_unsupported_trunk(o, part, ev, others):
    p = Primitive(part)
    crowns = [Primitive(q) for _, q in object_parts(o) if crown(o, q)]
    support = sum(len(support_points(c, ev)) for c in crowns)
    evidence = dict(original_trunk_returns=len(support_points(p, ev, True)), canopy_returns=support)
    if not p.upright or not crowns:
        return None, 'unsupported trunk retained: no canopy template to constrain relocation', evidence

    radius = min(4., max(c.radius for c in crowns))
    offsets = [(dx,dy) for dx in np.arange(-radius,radius+.1,.2)
                        for dy in np.arange(-radius,radius+.1,.2)]
    offsets.sort(key=lambda d:(d[0]*d[0]+d[1]*d[1],d))
    for dx,dy in offsets:
        xy = p.c[:2]+[dx,dy]
        if ev.road.distance(Point(xy)) < .08:
            continue
        gz = ev.ground_z(xy)
        if gz is None or p.hi[2]-gz < .5:
            continue
        top = np.array([*xy, p.hi[2]-.03])
        if not any(c.inside(top[None,:])[0] for c in crowns):
            continue
        for scale in (1., .75, .5):
            q=copy.deepcopy(part)
            q['size']=[*(p.s[:2]*scale).tolist(),float(p.hi[2]-gz)]
            if min(q['size'][:2])<.12:
                continue
            q['center']=[*xy.tolist(),float((p.hi[2]+gz)/2)]
            if clear_candidate(q,ev,others):
                evidence.update(ground_z=gz, displacement_m=float(np.linalg.norm(xy-p.c[:2])))
                return q,'move unmeasured trunk proxy to nearest tested clear LiDAR ground beneath unchanged original canopy',evidence
    return None,'no clear grounded root beneath supported canopy',evidence

def _fix(scene, ev, hits, lidar):
    out = dict(scene)
    out['objects'] = list(scene['objects'])
    changes, deferred = [], []
    obstacle_cache = None
    accepted = []
    for hit in hits:
        oi = hit['object_index']
        original = scene['objects'][oi]
        o = copy.deepcopy(original)
        parts = dict(object_parts(o))
        actions = []
        for ph in hit['parts']:
            pi = ph['part']
            part = parts.get(pi)
            if part is None:
                deferred.append(dict(id=o.get('id'), part=pi, reason='polygon vegetation has no solid template; retained'))
                continue
            p = Primitive(part)
            is_crown = crown(o, part)
            is_trunk = any(part == t for t in trunks(o))
            evidence = dict(vegetation_returns=len(support_points(p, ev)))
            q = None
            why = ''
            if is_crown:
                if obstacle_cache is None:
                    obstacle_cache = obstacles(scene)
                others = [pp for owner, pp in obstacle_cache if owner != oi] + accepted
                q = crown_candidate(o, part, ev, others)
                why = ('largest tested crown template clear of road/GT; preserve top, root and trunk connection'
                       if q is not None else 'no crown template clears road/GT while preserving support and minimum width')
            elif is_trunk and trunk_supported(p, ev):
                why = 'measured trunk protected: at least one low semantic vegetation return'
                evidence = dict(trunk_returns=len(support_points(p, ev, True)))
            else:
                if obstacle_cache is None:
                    obstacle_cache = obstacles(scene)
                others = [pp for owner, pp in obstacle_cache if owner != oi] + accepted
                if is_trunk:
                    q, why, evidence = relocate_unsupported_trunk(o, part, ev, others)
                else:
                    q, why, evidence = grounded_candidate(part, ev, others,
                        lidar.get('relocation_ground', np.empty((0, 3))), allow_move=not trunks(o))
            if q is not None:
                trial = copy.deepcopy(o)
                if isinstance(pi, int):
                    trial['parts'][pi] = q
                else:
                    bi = int(pi.split(':')[1])
                    for k in ('center', 'size', 'R'):
                        if k in q:
                            trial['boxes'][bi][k] = q[k]

                gb, ga = crown_support_gap(o), crown_support_gap(trial)
                cb, ca = base_clearance(o, ev), base_clearance(trial, ev)
                if gb is not None and ga is not None and ga > max(.5, gb) + EPS:
                    q = None; why = 'clearance would detach crown from trunk'
                elif cb is not None and ca is not None and ca > max(.25, cb) + EPS:
                    q = None; why = 'clearance would float the whole entity'
                elif part_hit(Primitive(q), ev):
                    q = None; why = 'candidate retains a road/GT collision'
                else:
                    o = trial
                    parts[pi] = q
                    accepted.append(Primitive(q))
                    actions.append(dict(part=pi, action='resize_crown' if is_crown else 'refit_template',
                                        why=why, evidence=evidence, before=part, after=q))
            if q is None:
                deferred.append(dict(id=o.get('id'), part=pi, reason=why or 'no safe template clears the road/GT', evidence=evidence))
        if actions:
            refit_box(o)
            out['objects'][oi] = o
            changes.append(dict(id=o.get('id'), action='refit_vegetation', why='low-road or GT volume overlap', evidence=hit, parts=actions))
    return out, changes, deferred

def fix(scene, lidar, gt):
    ev = Evidence(scene, lidar, gt)
    out, changes, _ = _fix(scene, ev, _detect(scene, ev), lidar)
    return out, changes

def run(inp, key, staging, outdir, frozen=False, detect_only=False):
    outdir = Path(outdir)
    target = outdir / 'scene.json'
    logpath = outdir / (NAME + '_log.json')
    if target.exists() or logpath.exists():
        raise FileExistsError('refuse to overwrite existing scene or log: ' + str(outdir))
    scene = json.loads(Path(inp).read_text())
    lidar, gt = load_evidence(staging, key)
    ev = Evidence(scene, lidar, gt)
    before = _detect(scene, ev)
    result, changes, deferred = (scene, [], []) if detect_only else _fix(scene, ev, before, lidar)
    after = before if detect_only else _detect(result, ev)
    assert [o for o in scene['objects'] if not is_veg(o)] == [o for o in result['objects'] if not is_veg(o)]
    assert [o.get('id') for o in scene['objects']] == [o.get('id') for o in result['objects']]
    log = dict(module=NAME, key=key, frozen=frozen, detect_only=detect_only,
               detect_before=len(before), detect_after=len(after), hits_before=before, hits_after=after,
               changes=changes, deferred=deferred,
               evidence=dict(road_source=ev.road_source, map_polygons=ev.n_road_polys,
                             gt_vehicle_frames=len(ev.vehicles), road_area_m2=ev.road.area),
               limitations=['48-sided curved sections and 12-point volume quadrature',
                            'Measured trunks and unsupported relocation remain unchanged; no tree deletion'])
    outdir.mkdir(parents=True, exist_ok=True)
    with target.open('x') as f:
        json.dump(result, f, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    with logpath.open('x') as f:
        json.dump(log, f, ensure_ascii=False, indent=2, allow_nan=False)
    return log

LOST_MAX = 20; NARROW_W = 1.5; NARROW_FRAC = 0.35

def _crown_filter(old, new, lidar):

    labels = [str(x) for x in lidar['seg_classes']]; xyz = np.asarray(lidar['xyz'], float); sem = np.asarray(lidar['sem'])
    veg = xyz[sem == labels.index('vegetation')] if 'vegetation' in labels else np.zeros((0, 3))
    gm = np.isin(sem, [labels.index(c) for c in ('road', 'sidewalk', 'terrain') if c in labels]); gp = xyz[gm]
    gt = cKDTree(gp[:, :2]) if len(gp) else None
    oo = {o.get('id'): o for o in old['objects']}; rows = []; out = copy.deepcopy(new)
    for oi, o in enumerate(new['objects']):
        b = oo.get(o.get('id'))
        if b is None or json.dumps(b, sort_keys=True) == json.dumps(o, sort_keys=True):
            continue
        pb = [Primitive(p) for _, p in object_parts(b)]; pa = [Primitive(p) for _, p in object_parts(o)]
        if not pb or not pa:
            continue
        lo = np.min([p.lo for p in pb], 0) - .1; hi = np.max([p.hi for p in pb], 0) + .1
        v = veg[np.all((veg >= lo) & (veg <= hi), 1)] if len(veg) else veg
        inb = np.zeros(len(v), bool); ina = np.zeros(len(v), bool)
        for p in pb: inb |= p.contains(v) if p.shape != 'cyl' else p.inside(v)
        for p in pa: ina |= p.contains(v) if p.shape != 'cyl' else p.inside(v)
        lost = v[inb & ~ina]; c = np.mean([p.c for p in pb], 0); g = None
        if gt is not None:
            idx = gt.query_ball_point(c[:2], 3.0); g = float(np.percentile(gp[idx, 2], 10)) if idx else None
        la = int(((lost[:, 2] - g) > 2.5).sum()) if (g is not None and len(lost)) else 0
        wb = float(np.max(np.max([p.hi for p in pb], 0)[:2] - np.min([p.lo for p in pb], 0)[:2]))
        wa = float(np.max(np.max([p.hi for p in pa], 0)[:2] - np.min([p.lo for p in pa], 0)[:2]))
        bad = []
        if la >= LOST_MAX:
            bad.append(f'lidar_canopy_cut {la}')
        if wa < NARROW_W and wa < NARROW_FRAC * wb:
            bad.append(f'narrow_crown {wb:.2f}->{wa:.2f}')
        rows.append(dict(id=o.get('id'), lost_above_2p5=la, w_before=round(wb, 2), w_after=round(wa, 2), reverted=bad))
        if bad:
            out['objects'][oi] = copy.deepcopy(b)
    return out, rows

def run_filtered(inp, key, staging, outdir, frozen=False, detect_only=False):

    staging = staging or default_ds_staging()
    raw = Path(outdir) / 'raw'
    log = run(inp, key, staging, raw, frozen, detect_only)
    old = json.loads(Path(inp).read_text()); new = json.loads((raw / 'scene.json').read_text())
    lidar, _gt = load_evidence(staging, key)
    out, rows = _crown_filter(old, new, lidar)
    Path(outdir, 'scene.json').write_text(json.dumps(out, separators=(',', ':')))
    Path(outdir, 'm_veg_clear_filter_log.json').write_text(json.dumps(dict(rows=rows, reverted=sum(1 for r in rows if r['reverted']),
                                                                            kept=sum(1 for r in rows if not r['reverted'])), indent=1))
    log['filter_reverted'] = sum(1 for r in rows if r['reverted']); log['filter_kept'] = sum(1 for r in rows if not r['reverted'])
    return log

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--staging', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--frozen', action='store_true')
    ap.add_argument('--detect-only', action='store_true')
    a, _unk = ap.parse_known_args()
    log = run_filtered(a.inp, a.key, a.staging, a.out, a.frozen, a.detect_only)
    print(json.dumps({k: log[k] for k in ('key', 'detect_before', 'detect_after', 'filter_reverted', 'filter_kept')}))

if __name__ == '__main__':
    main()
