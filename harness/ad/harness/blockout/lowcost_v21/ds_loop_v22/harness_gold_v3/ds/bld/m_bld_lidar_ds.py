

if __name__ == '__main__':
    import sys as _ds_boundary_sys
    _ds_boundary_sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import json, os, sys, ast, argparse, math, copy, glob
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, MultiPoint, Point, LineString, box as sbox
from shapely.ops import unary_union
from shapely import affinity

STG = (__import__("os").environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
GROUND_CLS = ('road', 'sidewalk', 'terrain')
STRUCT_CLS = ('building', 'wall')
STRUCT_H, CLOSE_M, MIN_PTS, MIN_LEN = 2.0, 1.5, 60, 6.0
DTOP_ABS, DTOP_REL = 3.0, 0.2
SUP_MIN, FREE_MIN, NEAR_M = 10, 0.5, 60.0
IOU_LOW, DZ_FIX, H_NMIN, H_BUF = 0.3, 2.0, 200, 0.5
DEPTH_K, DEPTH_MIN, DEPTH_MAX, THIN_W = 0.6, 8.0, 20.0, 4.0
MIN_AREA, MIN_HALFW = 15.0, 1.0
ROAD_CATS = ('road', 'drivable_area', 'crosswalk', 'lane', 'parking', 'carpark')
CORRIDOR_M = 3.0
ROLL_M = 15.0
EDGE_MOD = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/final121_v2/modules')
FOV_UP = dict(nuscenes=10.0, waymo=2.0)

def L(x):
    if isinstance(x, (list, dict)):
        return x
    if not x:
        return []
    try:
        return json.loads(x)
    except Exception:
        return ast.literal_eval(x)

def rect(b):
    c = np.asarray(b['center'], float); s = np.asarray(b['size'], float); R = np.asarray(b.get('R', np.eye(3)), float)
    pts = [c + R @ (np.array([dx, dy, 0.0]) * s) for dx, dy in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]

    zs = [(c + R @ (np.array([dx, dy, dz]) * s))[2] for dx in (-.5, .5) for dy in (-.5, .5) for dz in (-.5, .5)]
    return Polygon([p[:2] for p in pts]).buffer(0), min(zs), max(zs)

def geom(o):

    try:
        if o.get('poly') and o.get('height') not in (None, ''):
            P = np.asarray(L(o['poly']), float)
            fp = Polygon(P[:, :2]).buffer(0)
            z0 = float(P[:, 2].min()) if P.shape[1] > 2 else 0.0
            if fp.is_empty:
                return None
            return fp, z0, z0 + float(o['height'])
        ps = [p for p in L(o.get('parts')) if isinstance(p, dict) and 'center' in p]
        bs = [b for b in L(o.get('boxes')) if isinstance(b, dict) and 'center' in b]
        use = ps or bs[:1]
        if not use:
            return None
        rs = [rect(b) for b in use]
        fp = unary_union([r[0] for r in rs]).buffer(0)
        if fp.is_empty:
            return None
        return fp, min(r[1] for r in rs), max(r[2] for r in rs)
    except Exception:
        return None

class Lidar:
    def __init__(self, key, cams):
        f = f'{STG}/{key}/materials/points_static_sem.npz'
        d = np.load(f); cls = [str(x) for x in d['seg_classes']]; sem = d['sem']; X = d['xyz'].astype(np.float64)
        gi = np.isin(sem, [cls.index(c) for c in GROUND_CLS if c in cls]); si = np.isin(sem, [cls.index(c) for c in STRUCT_CLS if c in cls])
        sky = cls.index('sky') if 'sky' in cls else -1
        self.Xg = X[gi]; Xs = X[si]
        self.Xobs = X[(sem != sky)]

        lo = X[:, :2].min(0) - 4; hi = X[:, :2].max(0) + 4; self.lo = lo; self.c = 2.0
        nx, ny = (np.ceil((hi - lo) / self.c)).astype(int) + 1; self.n = (nx, ny)
        g = np.full((nx, ny), np.nan)
        if len(self.Xg):
            ij = ((self.Xg[:, :2] - lo) / self.c).astype(int)
            order = np.lexsort((self.Xg[:, 2], ij[:, 1], ij[:, 0]))
            ijo = ij[order]; z = self.Xg[order, 2]
            keys = ijo[:, 0] * ny + ijo[:, 1]
            u, st, cnt = np.unique(keys, return_index=True, return_counts=True)
            for kk, s0, cn in zip(u, st, cnt):
                g[kk // ny, kk % ny] = z[s0 + int(0.1 * (cn - 1))]
            m = np.isnan(g)
            if m.any() and (~m).any():
                _, (ii, jj) = ndimage.distance_transform_edt(m, return_indices=True)
                g = g[ii, jj]
        else:
            g[:] = 0.0
        self.G = g
        hs = Xs[:, 2] - self.gz(Xs[:, :2])
        keep = hs > STRUCT_H
        self.Xs, self.hs = Xs[keep], hs[keep]
        self.ks = cKDTree(self.Xs[:, :2]) if len(self.Xs) else None

        self.cams = cams
        if len(self.Xs) and len(cams):
            kc = cKDTree(cams[:, :2]); dd, ii = kc.query(self.Xs[:, :2])
            self.elev = np.degrees(np.arctan2(self.Xs[:, 2] - cams[ii, 2], np.maximum(dd, 1.0)))
            self.elev_max = float(np.percentile(self.elev, 99.5))
        else:
            self.elev = np.zeros(len(self.Xs)); self.elev_max = 90.0

        self.c1 = 1.0; n1 = (np.ceil((hi - lo) / self.c1)).astype(int) + 1; self.n1 = tuple(n1)
        self.gnd1 = self._occ(self.Xg, 2)
        self.st1 = self._occ(self.Xs, 1)
        self.free1 = (self.gnd1 >= 2) & (ndimage.binary_dilation(self.st1 > 0, iterations=1) == 0)

    def _occ(self, P, _):
        o = np.zeros(self.n1, np.int32)
        if len(P):
            ij = ((P[:, :2] - self.lo) / self.c1).astype(int)
            ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < self.n1[0]) & (ij[:, 1] < self.n1[1])
            np.add.at(o, (ij[ok, 0], ij[ok, 1]), 1)
        return o

    def gz(self, xy):
        xy = np.atleast_2d(xy)
        ij = np.clip(((xy - self.lo) / self.c).astype(int), 0, np.array(self.n) - 1)
        return self.G[ij[:, 0], ij[:, 1]]

    def cells_in(self, poly):

        if poly.is_empty:
            return np.zeros((0, 2), int)
        x0, y0, x1, y1 = poly.bounds
        i0, j0 = np.floor((np.array([x0, y0]) - self.lo) / self.c1).astype(int)
        i1, j1 = np.ceil((np.array([x1, y1]) - self.lo) / self.c1).astype(int)
        i0, j0 = max(i0, 0), max(j0, 0); i1, j1 = min(i1, self.n1[0] - 1), min(j1, self.n1[1] - 1)
        if i1 < i0 or j1 < j0:
            return np.zeros((0, 2), int)
        I, J = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing='ij')
        I, J = I.ravel(), J.ravel()
        C = np.stack([self.lo[0] + (I + .5) * self.c1, self.lo[1] + (J + .5) * self.c1], 1)
        from shapely import contains_xy
        m = contains_xy(poly, C[:, 0], C[:, 1])
        return np.stack([I[m], J[m]], 1)

    def free_poly(self):

        I, J = np.nonzero(self.free1)
        if not len(I):
            return Polygon()
        return unary_union([sbox(self.lo[0] + i * self.c1, self.lo[1] + j * self.c1, self.lo[0] + (i + 1) * self.c1, self.lo[1] + (j + 1) * self.c1) for i, j in zip(I, J)]).buffer(0)

    def clusters(self):

        if not len(self.Xs):
            return []
        c = 1.0
        ij = ((self.Xs[:, :2] - self.lo) / c).astype(int)
        key = ij[:, 0] * 100000 + ij[:, 1]
        u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        top = np.full(len(u), -1e9)
        np.maximum.at(top, inv, self.Xs[:, 2])
        ok = cnt >= 2
        ci, cj = u // 100000, u % 100000
        ctr = np.stack([self.lo[0] + (ci + .5) * c, self.lo[1] + (cj + .5) * c], 1)
        side = np.zeros(len(u))
        if len(self.cams) > 1:
            kc = cKDTree(self.cams[:, :2]); _, ii = kc.query(ctr)
            ii2 = np.clip(ii + 1, 0, len(self.cams) - 1); ii1 = np.clip(ii2 - 1, 0, len(self.cams) - 2); ii2 = ii1 + 1
            t = self.cams[ii2, :2] - self.cams[ii1, :2]; dv = ctr - self.cams[ii1, :2]
            side = np.sign(t[:, 0] * dv[:, 1] - t[:, 1] * dv[:, 0])
        idx = np.nonzero(ok)[0]
        kd = cKDTree(ctr[idx]); pairs = kd.query_pairs(CLOSE_M * 1.42 + 0.01, output_type='ndarray')
        if len(pairs):
            a_, b_ = idx[pairs[:, 0]], idx[pairs[:, 1]]
            ta, tb = top[a_], top[b_]
            good = (np.abs(ta - tb) < np.maximum(DTOP_ABS, DTOP_REL * np.maximum(ta, tb) - DTOP_REL * self.gz(ctr[a_]))) & (side[a_] == side[b_])
            a_, b_ = a_[good], b_[good]
        else:
            a_ = b_ = np.zeros(0, int)
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        A = coo_matrix((np.ones(len(a_)), (a_, b_)), shape=(len(u), len(u)))
        _, lab = connected_components(A, directed=False)
        lab = np.where(ok, lab, -1)
        pl = lab[inv]
        out = []
        for l in np.unique(lab[lab >= 0]):
            idxp = np.nonzero(pl == l)[0]
            if len(idxp) < MIN_PTS:
                continue
            P = self.Xs[idxp]
            mr = MultiPoint([tuple(p) for p in P[::max(1, len(P) // 4000), :2]]).minimum_rotated_rectangle
            if mr.geom_type != 'Polygon':
                continue
            xs, ys = mr.exterior.coords.xy
            e = [math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(2)]
            if max(e) < MIN_LEN:
                continue
            out.append(dict(idx=idxp, rect=mr, len=max(e), wid=min(e)))
        return out

def extrude(rectp, cams, depth):

    xs, ys = rectp.exterior.coords.xy
    P = np.array(list(zip(xs[:4], ys[:4])))
    e0, e1 = P[1] - P[0], P[2] - P[1]
    if np.linalg.norm(e0) >= np.linalg.norm(e1):
        u = e0 / np.linalg.norm(e0); v = e1 / max(np.linalg.norm(e1), 1e-6)
    else:
        u = e1 / np.linalg.norm(e1); v = e0 / max(np.linalg.norm(e0), 1e-6)
    v = np.array([-u[1], u[0]])
    ctr = P.mean(0)
    if len(cams):
        cc = cams[np.argmin(np.linalg.norm(cams[:, :2] - ctr, axis=1)), :2]
        if np.dot(cc - ctr, v) > 0:
            v = -v
    return MultiPoint([tuple(p) for p in P] + [tuple(p + v * depth) for p in P]).convex_hull

def halfwidth(poly):
    try:
        from shapely import maximum_inscribed_circle
        return float(maximum_inscribed_circle(poly, tolerance=0.1).length)
    except Exception:
        b = poly.buffer(-MIN_HALFW)
        return MIN_HALFW if not b.is_empty else 0.0

def largest(g):
    if g.is_empty:
        return g
    if g.geom_type == 'Polygon':
        return g
    ps = [p for p in getattr(g, 'geoms', []) if p.geom_type == 'Polygon']
    return max(ps, key=lambda p: p.area) if ps else Polygon()

def is_bld(o):
    return str(o.get('category', '')).lower() == 'building'

def is_wallslab(o, g):
    if str(o.get('category', '')).lower() != 'wall' or g is None:
        return False
    fp = g[0]
    return fp.area > 0 and (g[2] - g[1]) > STRUCT_H

def footprint_axes(fp):
    mr = fp.minimum_rotated_rectangle
    if mr.geom_type != 'Polygon':
        return None
    P = np.array(mr.exterior.coords)[:4, :2]
    e0, e1 = P[1] - P[0], P[2] - P[1]
    if np.linalg.norm(e0) < np.linalg.norm(e1):
        e0, e1 = e1, e0
    ln, wd = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    u = e0 / max(ln, 1e-9)
    return mr, P, u, ln, wd

def _ros(poly, ang_tol=5.0):

    edges = []
    for r in [poly.exterior] + list(poly.interiors):
        c = np.asarray(r.coords)[:, :2]
        d = np.diff(c, axis=0); Ln = np.hypot(d[:, 0], d[:, 1]); a = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90
        k = Ln > 0.2
        edges.append(np.c_[a[k], Ln[k]])
    E = np.concatenate(edges) if edges else np.zeros((0, 2))
    if not len(E) or E[:, 1].sum() <= 0:
        return None
    h = np.zeros(90); np.add.at(h, np.floor(E[:, 0]).astype(int) % 90, E[:, 1])
    hs = sum(np.roll(h, s) for s in range(-2, 3)); th = float(np.argmax(hs)) + 0.5
    ok = np.abs((E[:, 0] - th + 45) % 90 - 45) <= ang_tol
    return float(E[ok, 1].sum() / E[:, 1].sum())

def bld_flags(F, h):

    from shapely.ops import polylabel
    fl = set()
    comps = list(getattr(F, 'geoms', [F]))
    for C in comps:
        if C.area < 0.05:
            continue
        try:
            Win = 2 * C.boundary.distance(polylabel(C, tolerance=0.02))
        except Exception:
            Win = 0.0
        if Win < 1.5 and h > 4:
            fl.add('THIN')
        elif h > 6 and (Win < 3 or h / max(Win, 1e-3) > 4) and h / max(Win, 1e-3) > 4 and Win < 8:
            fl.add('SLAB')
    big = max(comps, key=lambda g: g.area)
    r = _ros(big.simplify(0.02))
    if r is not None and r < 0.6 and F.area > 4:
        fl.add('ROS')
    try:
        op = F.buffer(-0.5, join_style=2).buffer(0.5, join_style=2); cl = F.buffer(0.5, join_style=2).buffer(-0.5, join_style=2)
        n = sum(1 for g in (F.difference(op), cl.difference(F)) if not g.is_empty for x in getattr(g, 'geoms', [g]) if x.area >= 0.25)
        if n >= 6:
            fl.add('TEETH')
    except Exception:
        pass
    ax = footprint_axes(F)
    if ax is not None and ax[3] >= 80:
        fl.add('LONG')
    return fl

def no_new_flags(F0, h0, F1, h1):
    return bld_flags(F1, h1) <= bld_flags(F0, h0)

def roof_column_ok(Ld, fp, z0, top, i, G, drop):

    inner = fp.buffer(-0.5)
    if inner.is_empty:
        return False
    idx = struct_support(Ld, inner, 0.0)
    if len(idx) < 20:
        return False
    z = np.sort(Ld.Xs[idx, 2])
    if z[0] > z0 + STRUCT_H + 3.0 or z[-1] < top - 0.5:
        return False
    zz = z[(z >= z[0]) & (z <= top)]
    if len(zz) < 2 or float(np.max(np.diff(zz))) > 3.0:
        return False
    hi = idx[Ld.Xs[idx, 2] > G[i][2]]
    lo = idx[(Ld.Xs[idx, 2] > z0 + STRUCT_H) & (Ld.Xs[idx, 2] <= G[i][2])]
    if len(hi):

        if len(lo) < 10:
            return False
        dd, _ = cKDTree(Ld.Xs[lo, :2]).query(Ld.Xs[hi, :2])
        if float(np.mean(dd <= 2.0)) < 0.7:
            return False
        from shapely import contains_xy
        for j, g in G.items():
            if j == i or j in drop:
                continue
            if g[0].intersects(inner) and contains_xy(g[0], Ld.Xs[hi, 0], Ld.Xs[hi, 1]).mean() > 0.2:
                return False
    return True

def set_footprint(o, F, z0, top):

    ring = [[round(x, 4), round(y, 4), round(z0, 4)] for x, y in list(F.exterior.coords)[:-1]]
    o['poly'] = ring; o['height'] = float(round(top - z0, 4))
    for f in ('parts', 'boxes'):
        if f in o:
            o['bldL_prev_' + f + '_n'] = len(L(o[f])); del o[f]

def struct_support(Ld, fp, buf):
    if Ld.ks is None:
        return np.zeros(0, int)
    from shapely import contains_xy
    c0 = fp.buffer(buf); x0, y0, x1, y1 = c0.bounds
    idx = Ld.ks.query_ball_point([(x0 + x1) / 2, (y0 + y1) / 2], math.hypot(x1 - x0, y1 - y0) / 2 + 0.1)
    idx = np.asarray(idx, int)
    return idx[contains_xy(c0, Ld.Xs[idx, 0], Ld.Xs[idx, 1])] if len(idx) else idx

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--steps', default='thick,merge,height,remove')
    a = ap.parse_args()
    steps = set(a.steps.split(','))
    S = json.load(open(a.inp))
    cams = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S.get('frames', []) if 'c2w' in f])
    Ld = Lidar(a.key, cams)
    corridor = LineString(cams[:, :2]).buffer(CORRIDOR_M) if len(cams) > 1 else Polygon()
    road = []
    for o in S['objects']:
        if str(o.get('category', '')).lower() in ROAD_CATS and o.get('poly'):
            try:
                road.append(Polygon(np.asarray(L(o['poly']), float)[:, :2]).buffer(0))
            except Exception:
                pass
    forbid = unary_union(road + [corridor]).buffer(0.3)
    path = LineString(cams[:, :2]) if len(cams) > 1 else None
    free = Ld.free_poly()
    log = dict(key=a.key, pid=os.getpid(), steps=sorted(steps), elev_max=Ld.elev_max, n_struct=int(len(Ld.Xs)), thick=[], merged=[], height=[], removed=[], wall2bld=[])
    G = {}
    for i, o in enumerate(S['objects']):
        if is_bld(o):
            g = geom(o)
            if g is not None:
                G[i] = list(g)
    others_fp = {}
    for i, o in enumerate(S['objects']):
        if str(o.get('category', '')).lower() == 'wall':
            g = geom(o)
            if g is not None:
                others_fp[i] = g[0]

    obs = []
    for o in S['objects']:
        if is_bld(o) or o.get('kind') not in ('static', 'dynamic', 'human') or o.get('poly'):
            continue
        bs = [b for b in L(o.get('boxes')) if isinstance(b, dict) and 'center' in b]
        if not bs:
            bs = [p for p in L(o.get('parts')) if isinstance(p, dict) and 'center' in p]
        rs = []
        for b in bs:
            try:
                rs.append(rect(b)[0])
            except Exception:
                pass
        if rs:
            obs.append(unary_union(rs).buffer(0.8 if o.get('kind') in ('dynamic', 'human') else 0.3))

    for f in sorted(glob.glob(f'{STG}/{a.key}/materials/labels/*_seq/objects_gt.json')):
        try:
            for t in json.load(open(f)):
                rs = []
                for b in t.get('track', []):
                    try:
                        rs.append(rect(b)[0])
                    except Exception:
                        pass
                if rs:
                    obs.append(unary_union(rs).buffer(0.5))
        except Exception as e:
            log.setdefault('warn', []).append('objects_gt: ' + repr(e)[:80])
    obst = unary_union(obs).buffer(0) if obs else Polygon()
    forbid = unary_union([forbid, obst]).buffer(0)
    drop = set()
    S0 = copy.deepcopy(S)
    changed = {}

    def occupied(excl):
        return unary_union([g[0] for j, g in G.items() if j not in excl and j not in drop] + list(others_fp.values()))

    if 'thick' in steps:
        occ_all = None
        for i in sorted(G):
            fp, z0, z1 = G[i]
            ax = footprint_axes(fp)
            if ax is None:
                continue
            mr, P, u, ln, wd = ax
            if wd >= THIN_W or ln < MIN_LEN or (z1 - z0) < 3.0:
                continue
            v = np.array([-u[1], u[0]]); ctr = P.mean(0)
            if len(cams):
                cc = cams[np.argmin(np.linalg.norm(cams[:, :2] - ctr, axis=1)), :2]
                if np.dot(cc - ctr, v) > 0:
                    v = -v
            depth = min(max(DEPTH_K * ln, DEPTH_MIN), DEPTH_MAX)
            ext = MultiPoint([tuple(p) for p in P] + [tuple(p + v * depth) for p in P]).convex_hull
            if ext.difference(fp.buffer(0.3)).intersects(obst):
                log['thick'].append(dict(id=S['objects'][i].get('id'), skip=True, why='track/solid behind facade')); continue
            occ = occupied({i})
            F = ext.difference(free.difference(fp.buffer(1.5))).difference(forbid).difference(occ.buffer(0.2)).buffer(0)
            F = largest(unary_union([F, fp]).buffer(0))
            F = largest(F.buffer(-0.4).buffer(0.4)) if not F.is_empty else F
            if F.is_empty or F.area < max(1.5 * fp.area, MIN_AREA) or halfwidth(F) < MIN_HALFW or F.intersection(fp).area < 0.6 * fp.area:
                log['thick'].append(dict(id=S['objects'][i].get('id'), skip=True, len=round(ln, 1), wid=round(wd, 2))); continue
            if F.area / max(F.minimum_rotated_rectangle.area, 1e-6) > 0.9:
                R_ = F.minimum_rotated_rectangle
                if R_.difference(F).area < 0.1 * F.area and R_.intersection(forbid).area < 0.05 and R_.intersection(occ).area < 0.05:
                    F = R_
            F = largest(unary_union([F.simplify(0.05), fp]).buffer(0))
            if F.intersection(forbid).area > fp.intersection(forbid).area + 0.05:
                log['thick'].append(dict(id=S['objects'][i].get('id'), skip=True, why='forbidden overlap')); continue
            gzF = Ld.gz(np.array(F.exterior.coords)[:, :2]); z0 = min(z0, float(np.percentile(gzF, 5)) - 0.2)
            if not no_new_flags(fp, z1 - z0, F, z1 - z0):
                log['thick'].append(dict(id=S['objects'][i].get('id'), skip=True, why='self-gate ' + str(sorted(bld_flags(F, z1 - z0))))); continue
            set_footprint(S['objects'][i], F, z0, z1)
            S['objects'][i]['bldL_thick'] = dict(len=round(ln, 1), wid_before=round(wd, 2), depth=round(F.area / max(ln, 1), 1))
            log['thick'].append(dict(id=S['objects'][i].get('id'), len=round(ln, 1), wid=round(wd, 2), area_before=round(fp.area, 1), area_after=round(F.area, 1)))
            G[i] = [F, z0, z1]; changed.setdefault(i, set())

    if 'merge' in steps:
        ids = [i for i in sorted(G) if i not in drop]
        par = {i: i for i in ids}

        def fnd(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                i, j = ids[x], ids[y]
                fi, fj = G[i][0], G[j][0]
                if fi.distance(fj) > 0.5:
                    continue
                ti, tj = G[i][2], G[j][2]; hi, hj = G[i][2] - G[i][1], G[j][2] - G[j][1]
                if abs(ti - tj) > max(DTOP_ABS, DTOP_REL * max(hi, hj)):
                    continue
                Uu = unary_union([fi.buffer(0.3), fj.buffer(0.3)]).buffer(-0.3)
                mrr = Uu.minimum_rotated_rectangle
                if Uu.area / max(mrr.area, 1e-6) < 0.8:
                    continue
                par[fnd(i)] = fnd(j)
        groups = {}
        for i in ids:
            groups.setdefault(fnd(i), []).append(i)
        for r, mem in groups.items():
            if len(mem) < 2:
                continue
            Uu = unary_union([G[i][0].buffer(0.3) for i in mem]).buffer(-0.3)
            mrr = Uu.minimum_rotated_rectangle
            if Uu.area / max(mrr.area, 1e-6) < 0.8:
                continue
            F = mrr if mrr.difference(Uu).area < 0.2 * Uu.area else largest(Uu)
            F = largest(F.difference(forbid).difference(occupied(set(mem)).buffer(0.2)).buffer(0))
            if F.is_empty or F.area < 0.9 * Uu.area or halfwidth(F) < MIN_HALFW or Uu.difference(F).area > 0.02 * Uu.area:
                continue
            F = largest(unary_union([F.simplify(0.05), Uu]).buffer(0))
            if F.intersection(forbid).area > Uu.intersection(forbid).area + 0.05:
                continue
            ar = np.array([G[i][0].area for i in mem]); tops = np.array([G[i][2] for i in mem])
            order = np.argsort(tops); cw = np.cumsum(ar[order]); top = float(tops[order][np.searchsorted(cw, cw[-1] / 2)])
            z0 = min(G[i][1] for i in mem)
            fl0 = set().union(*[bld_flags(G[i][0], G[i][2] - G[i][1]) for i in mem])
            if not bld_flags(F, top - z0) <= fl0:
                continue
            keep = max(mem, key=lambda i: G[i][0].area)
            o = S['objects'][keep]
            set_footprint(o, F, z0, top)
            o['bldL_merge'] = dict(members=[S['objects'][i].get('id') for i in mem])
            for i in mem:
                if i != keep:
                    drop.add(i)
            log['merged'].append(dict(keep=o.get('id'), members=[S['objects'][i].get('id') for i in mem], n=len(mem), area=round(F.area, 1), top=round(top, 2)))
            G[keep] = [F, z0, top]
            changed.setdefault(keep, set()).update(i for i in mem if i != keep)
            for i in mem:
                if i != keep and i in changed:
                    changed[keep] |= changed.pop(i)

    if changed and 'noedge' not in steps:
        sys.path.insert(0, EDGE_MOD)
        import m_ground_edge as _E
        KD = ('GROUND_HOLE', 'GROUND_BAY')
        def _cur():
            return dict(S, objects=[o for i, o in enumerate(S['objects']) if i not in drop])
        h0 = [x for x in _E.detect(S0) if x['kind'] in KD]
        for _pass in range(3):
            h1 = [x for x in _E.detect(_cur()) if x['kind'] in KD]
            new_h = [x for x in h1 if not any(y['kind'] == x['kind'] and math.dist(y['xy'][:2], x['xy'][:2]) < 2.0 and abs(y.get('area', 0) - x.get('area', 0)) < 0.5 + 0.2 * y.get('area', 0) for y in h0)]
            from collections import Counter as _C
            c0, c1 = _C(x['kind'] for x in h0), _C(x['kind'] for x in h1)
            if all(c1[k] <= c0[k] for k in KD) or not new_h or not changed:
                break
            back = set()
            for x in new_h:
                pt = Point(x['xy'][:2])
                near = [i for i in changed if G[i][0].distance(pt) < ROLL_M]
                if not near:
                    near = [min(changed, key=lambda i: G[i][0].distance(pt))]
                back.update(near)
            for i in back:
                for j in {i} | changed[i]:
                    S['objects'][j] = copy.deepcopy(S0['objects'][j]); drop.discard(j)
                    g = geom(S['objects'][j])
                    if g is not None:
                        G[j] = list(g)
                changed.pop(i)
                log.setdefault('edge_rollback', []).append(dict(id=S['objects'][i].get('id'), hits=[x['kind'] for x in new_h][:6]))
        log['thick'] = [r for r in log['thick'] if r.get('skip') or any(S['objects'][i].get('id') == r['id'] and i in changed for i in changed)]
        log['merged'] = [r for r in log['merged'] if any(S['objects'][i].get('id') == r['keep'] for i in changed)]

    if 'height' in steps:
        for i in sorted(G):
            if i in drop:
                continue
            fp, z0, z1 = G[i]
            if 'hloose' not in steps and any(j != i and j not in drop and G[j][0].distance(fp) < 1.0 for j in G):
                continue
            if 2 * halfwidth(fp) < 3.0:
                continue
            idx = struct_support(Ld, fp, H_BUF)
            if len(idx) < H_NMIN:
                continue
            z = Ld.Xs[idx, 2]
            up, lo_ = float(np.percentile(z, 95)), float(np.percentile(z, 99))
            tol = max(DZ_FIX, 0.15 * (z1 - z0))
            if up > z1 + tol:
                if not roof_column_ok(Ld, fp, z0, up, i, G, drop):
                    log.setdefault('raise_blocked', []).append(dict(id=S['objects'][i].get('id'), before=round(z1, 2), lidar_p95=round(up, 2)))
                    continue
                new = up
            elif lo_ < z1 - tol:
                ctr = np.array(fp.representative_point().coords)[0]
                if len(cams):
                    dd = np.linalg.norm(cams[:, :2] - ctr, axis=1); j = int(np.argmin(np.maximum(dd - math.sqrt(fp.area) / 2, 0)))
                    dist = max(fp.exterior.distance(Point(cams[j, :2])), 1.0)
                    ang = math.degrees(math.atan2(z1 - cams[j, 2], dist))
                else:
                    ang = 90.0
                if ang > FOV_UP.get(str(S.get('dataset', '')).lower(), 0.0):
                    continue
                new = lo_
            else:
                continue
            trunc = False
            if new - z0 < 3.0:
                continue
            if not no_new_flags(fp, z1 - z0, fp, new - z0):
                continue
            o = S['objects'][i]
            if o.get('poly') and o.get('height') not in (None, '') and not L(o.get('parts')):
                o['height'] = float(round(new - z0, 4))
            else:
                scale_parts(o, z0, z1, new)
            o['bldL_roof'] = dict(before=round(z1, 2), after=round(new, 2), lidar_n=int(len(idx)), trunc=trunc)
            log['height'].append(dict(id=o.get('id'), before=round(z1, 2), after=round(new, 2), n=int(len(idx)), trunc=trunc))
            G[i][2] = new

    if 'remove' in steps:
        for i in sorted(G):
            if i in drop:
                continue
            fp, z0, z1 = G[i]; o = S['objects'][i]
            if path is None or fp.distance(path) > NEAR_M:
                continue
            sup = len(struct_support(Ld, fp, 1.0))
            if sup >= SUP_MIN:
                continue
            inner = fp.buffer(-1.0)
            inner = fp if inner.is_empty else inner
            cells = Ld.cells_in(inner)
            if len(cells) < 4:
                continue
            ffrac = float(Ld.free1[cells[:, 0], cells[:, 1]].mean())
            if ffrac >= FREE_MIN:
                drop.add(i)
                log['removed'].append(dict(id=o.get('id'), area=round(fp.area, 1), support=sup, free_frac=round(ffrac, 2), dist=round(fp.distance(path), 1)))
    S['objects'] = [o for i, o in enumerate(S['objects']) if i not in drop]
    os.makedirs(a.out, exist_ok=True)
    json.dump(S, open(os.path.join(a.out, 'scene.json'), 'w'))
    for f in ('thick', 'merged', 'height', 'removed'):
        log['n_' + f] = len([r for r in log[f] if not r.get('skip')])
    json.dump(log, open(os.path.join(a.out, 'bld_log.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k.startswith('n_')}))

def scale_parts(o, z0, z1, r):

    k = (r - z0) / max(z1 - z0, 1e-6)
    for f in ('parts', 'boxes'):
        if not o.get(f):
            continue
        raw = o[f]; arr = L(raw)
        for b in arr:
            if not isinstance(b, dict) or 'center' not in b:
                continue
            c = list(map(float, b['center'])); s = list(map(float, b['size']))
            R = np.asarray(b.get('R', np.eye(3)), float)
            if abs(R[2, 2]) < 0.99:
                c[2] = z0 + (c[2] - z0) * k
            else:
                lo_, hi_ = c[2] - s[2] / 2, c[2] + s[2] / 2
                lo_, hi_ = z0 + (lo_ - z0) * k, z0 + (hi_ - z0) * k
                c[2] = (lo_ + hi_) / 2; s[2] = hi_ - lo_
            b['center'] = c; b['size'] = s
        o[f] = arr if isinstance(raw, list) else str(arr)

if __name__ == '__main__':
    main()
