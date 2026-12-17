

if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import sys as _g13_sys, os as _g13_os
for _p in ((__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'), (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g13/mods')):
    if _p not in _g13_sys.path:
        _g13_sys.path.insert(1, _p)

import argparse, copy, json, math, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import shape, Point, Polygon, MultiPoint
from shapely.ops import nearest_points, unary_union
from shapely.prepared import prep

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _gs_vendor_veg_clear_ds as V

from _ds_input_policy import default_ds_staging
ST = default_ds_staging()
EDGE_MIN = 0.5
SEARCH = 4.0
DEEP_KEEP = 1.5
TEMPLATE_TRUNK_R = 0.2
MAX_TRUNK_R = 0.6
TREES = ('tree', 'palm tree', 'palm')
GROUND = {'road', 'sidewalk', 'terrain', 'curb', 'crosswalk', 'marking', 'ground', 'parking'}

def drivable_of(key):

    p = Path((__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs/gr2/') + key + '.json')
    if not p.exists():
        p = Path((__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs/map/') + key + '.json')
    mp = json.load(open(p))
    g = mp.get('regions', {}).get('drivable_area')
    if not g:
        return None, str(p)
    return shape(g).buffer(0), str(p)

def jpoly(o):
    v = o.get('poly')
    if isinstance(v, str):
        v = json.loads(v)
    return np.asarray(v, float) if v is not None else None

class SceneGround:

    def __init__(self, scene):
        self.P = []; self.C = []
        for o in scene['objects']:
            if o.get('kind') == 'stuff' and str(o.get('category')).lower() in GROUND and o.get('poly') is not None:
                v = jpoly(o)
                if v is not None and v.ndim == 2 and v.shape[1] >= 3 and len(v) >= 3:
                    self.P.append(v); self.C.append(str(o.get('category')).lower())
        self.cen = np.array([v[:, :2].mean(0) for v in self.P]); self.rad = np.array([np.linalg.norm(v[:, :2] - c, axis=1).max() for v, c in zip(self.P, self.cen)])
        self.kd = cKDTree(self.cen); self.rmax = float(min(self.rad.max(), 150))

    def z(self, x, y):
        return self.zc(x, y)[0]

    def zc(self, x, y):
        best = None; bc = None
        for i in self.kd.query_ball_point([x, y], self.rmax):
            if np.hypot(*(self.cen[i] - (x, y))) > self.rad[i] + 1e-6:
                continue
            v = self.P[i]
            if not Polygon(v[:, :2]).buffer(1e-6).covers(Point(x, y)):
                continue
            A = np.c_[v[:, 0], v[:, 1], np.ones(len(v))]
            co, *_ = np.linalg.lstsq(A, v[:, 2], rcond=None)
            z = float(np.clip(co[0] * x + co[1] * y + co[2], v[:, 2].min() - .05, v[:, 2].max() + .05))
            if best is None or z > best:
                best, bc = z, self.C[i]
        return best, bc

def lidar(key):
    d = np.load(f'{ST}/{key}/materials/points_static_sem.npz')
    xyz, sem = d['xyz'], d['sem']; lab = [str(x) for x in d['seg_classes']]
    gm = np.isin(sem, [lab.index(c) for c in ('road', 'sidewalk', 'terrain')])
    gp = xyz[gm]
    stem = xyz[sem == lab.index('vegetation')]
    return gp, cKDTree(gp[:, :2]), stem

def trunk_columns(stem, gp, gt, c, r):

    if not len(stem):
        return []
    m = (np.abs(stem[:, 0] - c[0]) < r) & (np.abs(stem[:, 1] - c[1]) < r)
    q = stem[m]
    if len(q) < 4:
        return []
    _, ii = gt.query(q[:, :2], k=12)
    h = q[:, 2] - np.percentile(gp[ii, 2], 10, axis=1)
    q = q[(h > .4) & (h < 2.2)]; h = h[(h > .4) & (h < 2.2)] if len(q) else h[:0]
    if len(q) < 4:
        return []

    cell = np.floor(q[:, :2] / .3).astype(int)
    keys, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.ravel()
    lut = {tuple(k): i for i, k in enumerate(keys)}
    par = list(range(len(keys)))
    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for i, k in enumerate(keys):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                j = lut.get((k[0] + dx, k[1] + dy))
                if j is not None:
                    par[f(i)] = f(j)
    lab = np.array([f(i) for i in inv])
    out = []
    for L in np.unique(lab):
        pts = q[lab == L]; hh = h[lab == L]
        ext = np.ptp(pts[:, :2], axis=0).max() if len(pts) > 1 else 0
        if len(pts) >= 4 and ext <= 1.2 and np.ptp(hh) >= .7:
            out.append(dict(xy=np.median(pts[:, :2], 0), n=int(len(pts)), ext=float(ext), hspan=float(np.ptp(hh))))
    return out

def move_obj(o, d):
    d = np.asarray(d, float)
    for b in o.get('boxes') or []:
        if b.get('frame', -1) == -1:
            b['center'] = (np.asarray(b['center'], float) + d).tolist()
    for p in o.get('parts') or []:
        p['center'] = (np.asarray(p['center'], float) + d).tolist()

def run(sp, key, outp, detect_only=False, trunk_only=False):
    s = json.load(open(sp))
    drv, src = drivable_of(key)
    rep = dict(key=key, scene=sp, drivable_src=src, hits=[], moved=0, skipped=0)
    if drv is None:
        rep['note'] = 'no drivable polygon'
        json.dump(rep, open(outp + '.report.json', 'w'), indent=1)
        if not detect_only:
            json.dump(s, open(outp, 'w'))
        return rep
    pd = prep(drv); edge = drv.boundary
    bld = [V.Primitive(p).foot for o in s['objects'] if 'building' in str(o.get('category')).lower() or 'wall' in str(o.get('category')).lower()
           for _, p in V.object_parts(o)]
    bldu = prep(unary_union(bld)) if bld else None
    trees = [o for o in s['objects'] if V.category(o) in TREES]
    tbase = {}
    for o in trees:
        ts = V.trunks(o)
        if ts:

            rad = max(V.Primitive(ts[0]).s[:2]) / 2 if o.get('parts') else TEMPLATE_TRUNK_R
            tbase[o['id']] = (V.trunk_base_point(ts[0]), min(rad, MAX_TRUNK_R))
    gp = gt = stem = None
    sg = None
    for o in trees:
        if o['id'] not in tbase:
            continue
        bp, rad = tbase[o['id']]
        inside = pd.covers(bp); dist = bp.distance(edge)
        if not (inside or dist < EDGE_MIN):
            continue
        if gp is None:
            gp, gt, stem = lidar(key)
        hit = dict(ncols=0, id=o['id'], inside=bool(inside), dist_edge=round(dist, 2), signed=round(-dist if inside else dist, 2), r=round(rad, 2))
        cols = trunk_columns(stem, gp, gt, (bp.x, bp.y), SEARCH)
        hit['ncols'] = len(cols)
        here = [c for c in cols if np.hypot(*(c['xy'] - (bp.x, bp.y))) < .6]
        if inside and dist > DEEP_KEEP:

            hit['action'] = 'report: deep inside drivable (%s)' % ('LiDAR trunk here' if here else 'no LiDAR trunk here')
            rep['hits'].append(hit); rep['deep'] = rep.get('deep', 0) + 1; continue
        need = EDGE_MIN + rad
        others = [tbase[k][0] for k in tbase if k != o['id']]
        def ok(pt):
            if pd.covers(pt) or pt.distance(edge) < need - 1e-6:
                return False
            if bldu is not None and bldu.intersects(pt.buffer(rad + .1)):
                return False
            return all(pt.distance(q) > 2 * rad + .3 for q in others)
        tgt = None; how = None

        cfoot = None
        cr = [p for p in (o.get('parts') or []) if p not in V.trunks(o)]
        if cr:
            cfoot = unary_union([V.Primitive(p).foot for p in cr])
        else:
            bb = (o.get('boxes') or [{}])[0]
            if bb.get('size'):
                cfoot = Point(bb['center'][0], bb['center'][1]).buffer(min(bb['size'][:2]) / 2)
        good = [c for c in cols if ok(Point(*c['xy'])) and cfoot is not None and cfoot.buffer(-0.2).covers(Point(*c['xy']))]
        if good:
            c = min(good, key=lambda c: np.hypot(*(c['xy'] - (bp.x, bp.y))))
            tgt = Point(*c['xy']); how = f"lidar_column n={c['n']} hspan={c['hspan']:.1f}"
        else:
            buf = drv.buffer(need + .02, join_style=1)

            p0 = nearest_points(buf.exterior if buf.geom_type == 'Polygon' else buf.boundary, bp)[0] if not buf.covers(bp) else None
            cand = []
            bb = buf.boundary
            pa = bb.interpolate(bb.project(bp))
            v = np.array([pa.x - bp.x, pa.y - bp.y]); n = np.linalg.norm(v)
            if n > 1e-6:
                u = v / n
                for extra in np.arange(0, 4.01, .25):
                    cand.append(Point(pa.x + u[0] * extra, pa.y + u[1] * extra))

            free = [pt for pt in cand if ok(pt)]
            if free:
                tgt = free[0]; how = 'pushed_behind_curb'
        if tgt is None:
            hit['action'] = 'skip: no free spot behind curb'
            rep['hits'].append(hit); rep['skipped'] += 1; continue
        dxy = np.array([tgt.x - bp.x, tgt.y - bp.y])
        hit.update(action='move', how=how, dxy=[round(float(dxy[0]), 3), round(float(dxy[1]), 3)], move_m=round(float(np.linalg.norm(dxy)), 2),
                   new_dist_edge=round(tgt.distance(edge), 2))
        if not detect_only:
            if sg is None:
                sg = SceneGround(s)
            z0 = sg.z(bp.x, bp.y); z1 = sg.z(tgt.x, tgt.y)
            dz = float(np.clip(z1 - z0, -1.0, 1.0)) if (z0 is not None and z1 is not None) else 0.0
            col_move = how.startswith('lidar_column')
            tparts = [p for p in (o.get('parts') or []) if p in V.trunks(o)] if ((trunk_only or col_move) and cr) else []
            if tparts:

                for p in tparts:
                    p['center'] = (np.asarray(p['center'], float) + [dxy[0], dxy[1], dz]).tolist()
                how = how + ' trunk_only'
            else:
                move_obj(o, [dxy[0], dxy[1], dz])
            o.setdefault('gs_fix', []).append(dict(module='m_trunk_setback', dxy=hit['dxy'], dz=round(dz, 3), how=how))
            hit['dz'] = round(dz, 3); hit['how'] = how
        rep['hits'].append(hit); rep['moved'] += 1
    rep['n_hits'] = len(rep['hits'])
    json.dump(rep, open(outp + '.report.json', 'w'), indent=1)
    if not detect_only:
        json.dump(s, open(outp, 'w'))
    return rep

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp'); ap.add_argument('--key'); ap.add_argument('--out'); ap.add_argument('--detect', action='store_true'); ap.add_argument('--trunk_only', action='store_true')
    a, _unk = ap.parse_known_args(); import os; os.makedirs(a.out, exist_ok=True)
    r = run(a.inp, a.key, a.out + "/scene.json", a.detect, a.trunk_only)
    print(json.dumps({k: v for k, v in r.items() if k != 'hits'}))
