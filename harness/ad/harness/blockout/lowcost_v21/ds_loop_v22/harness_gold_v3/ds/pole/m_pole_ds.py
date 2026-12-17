

if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import argparse, copy, glob, json, math, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, Point, MultiPoint
from shapely.ops import unary_union, nearest_points
from shapely.strtree import STRtree

D = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, D + '/g4/code/modules_ds')
sys.path.insert(0, os.environ['PV_WORK'] + '/ext/pv_src/v2b_dsloop/code_seqrun_v20/lowcost/ds_loop/r5g5')
from _ds_input_policy import default_ds_staging
from astra_lib import pole as APL

NAME = 'm_pole_ds'
STG = default_ds_staging()
POLELIKE = ('pole', 'street lamp', 'street light', 'lamp', 'sign', 'traffic light', 'traffic_light', 'signal', 'utility pole', 'sign board', 'column')
LAMP_CATS = ('pole', 'street lamp', 'street light', 'lamp', 'utility pole')
NOT_LAMP = ('sign', 'board', 'signal', 'traffic')
TRUNKISH = ('tree', 'palm')
DRIVE = {'road', 'crosswalk', 'drivable_area', 'lane', 'ped_crossing'}
GROUNDC = {'road', 'sidewalk', 'terrain', 'crosswalk', 'curb', 'marking', 'parking', 'ground'}
BLD_STUFF = ('building', 'wall')
OTHER_CATS = ('other_object', 'other')

MATCH_R = 1.0
CELL, SL_LO, SL_HI, NSL, SL_MIN = 0.2, 1.0, 3.0, 10, 7
RING_IN, RING_OUT, RING_FRAC = 0.5, 1.2, 0.15
COL_MIN_TOP, COL_GAP, COL_R = 3.0, 1.5, 0.30
MAX_PATH = 50.0
VEG_R, VEG_N = 1.5, 15
SEM_R, SEM_N, SEM_FRAC = 0.5, 3, 0.3
ROAD_R, ROAD_ERODE = 15.0, 0.3
LAMP_H = 8.0
ARM_ZLO, ARM_ZHI, ARM_RMIN, ARM_RMAX, ARM_GAP, ARM_PTS, ARM_MIN, ARM_LAT, ARM_ZSP, ARM_MAXLEN = -1.5, 0.6, 0.6, 4.0, 1.0, 6, 1.0, 0.5, 0.8, 3.0
CLEAR = 2.5
ARM_MINH = 5.0
TL_R, TL_N = 2.0, 5
CANT_R, CANT_Z, CANT_N = 10.0, 3.0, 20
SIG_R = 10.0
PLATE_T, PLATE_MIN, PLATE_MAX, PLATE_UP = 0.30, 0.25, 4.0, 0.3

def cat(o):
    return str(o.get('category', '')).lower().strip()

def prim_list(o):
    ps = o.get('parts') or [b for b in (o.get('boxes') or []) if b.get('frame', -1) == -1][:1] or (o.get('boxes') or [])[:1]
    return [p for p in ps if 'center' in p and 'size' in p]

def corners(p):
    C = np.asarray(p['center'], float); R = np.asarray(p.get('R', np.eye(3)), float); S = np.asarray(p['size'], float)
    return np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)]) * S @ R.T + C

def shaft(o):

    best = None
    for i, p in enumerate(prim_list(o)):
        R = np.asarray(p.get('R', np.eye(3)), float); s = np.abs(np.asarray(p['size'], float)); h = np.abs(R) @ s; c = np.asarray(p['center'], float)
        if h[2] >= 1.0 and max(h[0], h[1]) <= 1.0 and (best is None or h[2] > best[3] - best[2]):
            best = (float(c[0]), float(c[1]), float(c[2] - h[2] / 2), float(c[2] + h[2] / 2), 0.5 * float(min(h[0], h[1])), i)
    return best

def footprint(o):
    P = []
    for p in prim_list(o):
        P += list(corners(p)[:, :2])
    if len(P) < 3:
        return None
    return MultiPoint([tuple(x) for x in P]).convex_hull

class Ctx:
    def __init__(self, S, key):
        self.S, self.key = S, key
        m = f'{STG}/{key}/materials'
        d = np.load(f'{m}/points_static_sem.npz'); self.X = d['xyz'].astype(float); self.sem = d['sem']; self.cls = [str(x) for x in d['seg_classes']]
        r = np.load(f'{m}/points.npz'); self.P = r['P'].astype(float); self.seg = r['lidar_seg'].astype(int)
        self.has_seg = bool((self.seg >= 0).any())
        self.ds = 'waymo' if 'waymo' in str(S.get('dataset', '')).lower() or key.startswith('waymo') else 'nuscenes'
        self.gt = []
        for f in glob.glob(f'{m}/labels/*_seq/objects_gt.json'):
            try:
                for e in json.load(open(f)):
                    tr = [t for t in e.get('track') or [] if t.get('f', 0) == -1] or (e.get('track') or [])[:1]
                    if tr:
                        self.gt.append((str(e.get('cls', '')).lower(), np.asarray(tr[0]['center'], float)))
            except Exception:
                pass
        self.ci = lambda names: [self.cls.index(c) for c in names if c in self.cls]
        self._ground_grid()
        self.Xveg = self.X[np.isin(self.sem, self.ci(['vegetation']))]
        self.kveg = cKDTree(self.Xveg[:, :2]) if len(self.Xveg) else None
        Xtl = self.X[np.isin(self.sem, self.ci(['traffic_light']))]
        if self.has_seg:
            Xtl = np.r_[Xtl, self.P[self.seg == 9]]
        self.X_tlsem = self.X[np.isin(self.sem, self.ci(['traffic_light']))]; self.k_tlsem = cKDTree(self.X_tlsem[:, :2]) if len(self.X_tlsem) else None
        self.Xtl = Xtl; self.ktl = cKDTree(Xtl[:, :2]) if len(Xtl) else None
        self.ksem = cKDTree(self.X); self.ksem2 = cKDTree(self.X[:, :2])
        cams = [np.asarray(f['c2w'], float)[:3, 3] for f in S.get('frames', []) if 'c2w' in f]
        self.kcam = cKDTree(np.array(cams)[:, :2]) if cams else None
        self.drive = self._drive(); self._kP = None
        self.drive_er = self.drive.buffer(-ROAD_ERODE) if self.drive is not None else None
        self.sg = SceneGround(S)

    def kP(self):
        if self._kP is None:
            self._kP = cKDTree(self.P[:, :2])
        return self._kP

    def _ground_grid(self):
        g = self.X[np.isin(self.sem, self.ci(list(GROUNDC)))]
        if len(g) < 50:
            g = self.P[self.P[:, 2] < np.percentile(self.P[:, 2], 20)]
        self.g_lo = g[:, :2].min(0) - 5; s = 2.0
        ij = np.floor((g[:, :2] - self.g_lo) / s).astype(int); W, Hh = ij.max(0) + 3
        Z = np.full((W, Hh), np.nan); order = np.lexsort((g[:, 2], ij[:, 1], ij[:, 0])); ij = ij[order]; z = g[order, 2]
        key = ij[:, 0] * Hh + ij[:, 1]; u, st, cnt = np.unique(key, return_index=True, return_counts=True)
        med = z[st + cnt // 2]; Z.flat[u] = med
        from scipy import ndimage
        idx = ndimage.distance_transform_edt(np.isnan(Z), return_distances=False, return_indices=True)
        self.gZ = Z[tuple(idx)]; self.g_s = s

    def ground(self, xy):
        xy = np.atleast_2d(xy); ij = np.floor((xy - self.g_lo) / self.g_s).astype(int)
        ij[:, 0] = np.clip(ij[:, 0], 0, self.gZ.shape[0] - 1); ij[:, 1] = np.clip(ij[:, 1], 0, self.gZ.shape[1] - 1)
        return self.gZ[ij[:, 0], ij[:, 1]]

    def _drive(self):
        g = []
        for o in self.S['objects']:
            if 'poly' in o and not o.get('height') and cat(o) in DRIVE:
                V = np.asarray(o['poly'], float)
                if len(V) >= 3:
                    pg = Polygon(V[:, :2])
                    pg = pg if pg.is_valid else pg.buffer(0)
                    if pg.area > 0:
                        g.append(pg)
        return unary_union(g) if g else None

    def tl_near(self, xy, z0, z1, r=TL_R):
        if self.ktl is None:
            return 0
        idx = self.ktl.query_ball_point(xy, r)
        return int(((self.Xtl[idx, 2] >= z0) & (self.Xtl[idx, 2] <= z1)).sum()) if idx else 0

    def tl_cantilever(self, xy, zfoot):

        if self.k_tlsem is None:
            return 0
        idx = self.k_tlsem.query_ball_point(xy, CANT_R)
        return int((self.X_tlsem[idx, 2] > zfoot + CANT_Z).sum()) if idx else 0

    def veg_above(self, xy, zg):
        if self.kveg is None:
            return 0
        idx = self.kveg.query_ball_point(xy, VEG_R)
        return int((self.Xveg[idx, 2] > zg + 2.5).sum()) if idx else 0

    def toward_road(self, xy):
        if self.drive is None:
            return None, 'no carriageway polygons'
        p = Point(float(xy[0]), float(xy[1]))
        if self.drive.contains(p):
            return None, 'pole stands on the carriageway'
        q = nearest_points(self.drive, p)[0]; v = np.array([q.x - xy[0], q.y - xy[1]]); dd = float(np.linalg.norm(v))
        if dd > ROAD_R:
            return None, f'no carriageway within {ROAD_R} m'
        return v / max(dd, 1e-9), f'toward nearest carriageway ({dd:.1f} m)'

def is_plate(o):

    ps = prim_list(o)
    if len(ps) != 1:
        return False
    p = ps[0]; R = np.asarray(p.get('R', np.eye(3)), float); s = np.abs(np.asarray(p['size'], float))
    ti = int(np.argmin(s)); rest = np.delete(s, ti)
    return bool(s[ti] <= PLATE_T and rest.min() >= PLATE_MIN and rest.max() <= PLATE_MAX and abs(R[2, ti]) <= 0.3)

class SceneGround:

    GC = {'road', 'ground', 'terrain', 'sidewalk', 'marking', 'curb', 'crosswalk', 'parking', 'path', 'grass', 'roadmarking'}

    def __init__(self, S):
        self.polys = []
        for o in S['objects']:
            if 'poly' in o and not o.get('height') and cat(o).replace(' ', '').replace('_', '') in self.GC:
                V = np.asarray(o['poly'], float)
                if V.ndim == 2 and V.shape[1] >= 3 and len(V) >= 3:
                    self.polys.append((V, Polygon(V[:, :2]).buffer(0)))
        self.ok = bool(self.polys)
        if self.ok:
            self.tree = STRtree([p for _, p in self.polys])
            allv = np.concatenate([V[:, :3] for V, _ in self.polys]); self.kv = cKDTree(allv[:, :2]); self.vz = allv[:, 2]

    def z(self, x, y):
        if not self.ok:
            return None
        pt = Point(float(x), float(y)); best = None
        for i in self.tree.query(pt):
            V, pg = self.polys[int(i)]
            if pg.contains(pt):
                A = np.c_[V[:, 0], V[:, 1], np.ones(len(V))]
                try:
                    co, *_ = np.linalg.lstsq(A, V[:, 2], rcond=None); z = float(np.clip(co[0] * x + co[1] * y + co[2], V[:, 2].min() - 0.05, V[:, 2].max() + 0.05))
                except Exception:
                    z = float(V[:, 2].mean())
                best = z if best is None else max(best, z)
        if best is not None:
            return best
        d, j = self.kv.query([x, y], k=6); w = 1.0 / np.maximum(d, 0.3)
        return float((self.vz[j] * w).sum() / w.sum())

def step_signs(S, C, log):
    n = 0
    for o in S['objects']:
        if cat(o) not in OTHER_CATS or 'poly' in o or str(o.get('kind', '')).lower() in ('dynamic', 'human'):
            continue
        ps = prim_list(o)
        if len(ps) != 1:
            continue
        p = ps[0]; R = np.asarray(p.get('R', np.eye(3)), float); s = np.abs(np.asarray(p['size'], float))
        ti = int(np.argmin(s)); rest = np.delete(s, ti)
        if not (s[ti] <= PLATE_T and rest.min() >= PLATE_MIN and rest.max() <= PLATE_MAX):
            continue
        if abs(R[2, ti]) > 0.3:
            continue
        cz = corners(p); zb = float(cz[:, 2].min()); c = np.asarray(p['center'], float)
        zg = float(C.ground(c[:2])[0]); up = zb - zg
        gtsign = any(cl in ('sign', 'traffic_sign') and np.linalg.norm(gc[:2] - c[:2]) < 0.3 for cl, gc in C.gt)
        if not (up >= PLATE_UP or gtsign):
            continue
        o['category'] = 'sign'
        if o.get('parts'):
            o['parts'][0]['role'] = 'face'
        else:
            q = dict(p); q['role'] = 'face'; q.pop('frame', None); q.setdefault('shape', 'box'); o['parts'] = [q]
        o.setdefault(NAME, []).append(dict(step='sign', from_cat='other_object', up=round(up, 2), gt_sign=gtsign, plate=[round(float(x), 2) for x in s]))
        log['signs'].append(dict(id=o.get('id'), up=round(up, 2), gt_sign=gtsign)); n += 1
    return n

def sem_support(C, xy, z0, idx_raw=None):

    i = C.ksem2.query_ball_point(xy, SEM_R)
    ss = C.sem[i][C.X[i, 2] > z0 + 0.5] if i else np.zeros(0, int)
    npl = int(np.isin(ss, C.ci(['pole', 'traffic_sign', 'traffic_light'])).sum()); nveg = int(np.isin(ss, C.ci(['vegetation'])).sum())
    nseg = nsv = 0
    if C.has_seg:
        if idx_raw is None:
            idx_raw = C.kP().query_ball_point(xy, COL_R)
        sg = C.seg[np.asarray(idx_raw, int)]; nseg = int(np.isin(sg, [8, 10]).sum()); nsv = int(np.isin(sg, [15, 16]).sum())
    return npl, nveg, nseg, nsv, int(len(ss))

def step_columns(S, C, log):

    n = 0
    for o in S['objects']:
        if cat(o) not in OTHER_CATS + ('other_structure',) or 'poly' in o or str(o.get('kind', '')).lower() in ('dynamic', 'human'):
            continue
        ps = prim_list(o)
        if len(ps) != 1:
            continue
        p = ps[0]; R = np.asarray(p.get('R', np.eye(3)), float); h = np.abs(R) @ np.abs(np.asarray(p['size'], float))
        if not (h[2] >= 2.5 and max(h[0], h[1]) <= 0.8 and h[2] >= 4 * max(h[0], h[1])):
            continue
        c = np.asarray(p['center'], float); z0 = float(c[2] - h[2] / 2)
        npl, nveg, nseg, nsv, ns = sem_support(C, c[:2], z0)
        rec = dict(id=o.get('id'), h=round(float(h[2]), 2), sem_pole=npl, sem_veg=nveg, seg_pole=nseg, seg_veg=nsv)
        if not ((npl >= SEM_N and nveg < npl) or (nseg >= SEM_N and nsv < nseg)):
            log['col_skip'].append(dict(rec, why='no pole-class LiDAR support (trunk / unknown)')); continue
        d = float(np.clip(min(h[0], h[1]), 0.12, 0.4)); z1 = float(c[2] + h[2] / 2)
        gz = C.sg.z(c[0], c[1])
        if gz is not None and -0.5 <= z0 - gz <= 1.5:
            z0 = gz - 0.05; rec['foot'] = round(z0, 2)
        cz = (z0 + z1) / 2; hh = z1 - z0
        o['category'] = 'pole'
        o['parts'] = [dict(shape='cyl', center=[float(c[0]), float(c[1]), cz], size=[d, d, hh], R=np.eye(3).tolist(), axis=2, role='pole', name='pole')]
        o['boxes'] = [dict(frame=-1, center=[float(c[0]), float(c[1]), cz], size=[d, d, hh], R=np.eye(3).tolist())]
        o.setdefault(NAME, []).append(dict(step='column', from_cat=rec, d=round(d, 3)))
        log['columns'].append(rec); n += 1
    return n

def existing_axes(S):
    ax = []
    for o in S['objects']:
        if 'poly' in o or str(o.get('kind', '')).lower() in ('dynamic', 'human'):
            continue
        c = cat(o)
        if any(w in c for w in POLELIKE) or any(w in c for w in TRUNKISH):
            sh = shaft(o)
            if sh:
                ax.append(sh[:2])
            elif any(w in c for w in TRUNKISH):
                b = prim_list(o)
                if b:
                    ax.append(tuple(np.asarray(b[0]['center'], float)[:2]))
    return ax

def blockers_2d(S):

    fps = []
    for o in S['objects']:
        c = cat(o)
        if 'poly' in o:
            if o.get('height') and any(w in c for w in BLD_STUFF):
                try:
                    V = np.asarray(o['poly'], float); pg = Polygon(V[:, :2]); fps.append(pg if pg.is_valid else pg.buffer(0))
                except Exception:
                    pass
            continue
        if any(w in c for w in POLELIKE) or any(w in c for w in TRUNKISH) or c in ('shrub', 'vegetation', 'bush', 'hedge'):
            continue
        if str(o.get('kind', '')).lower() == 'human' or is_plate(o):
            continue
        f = footprint(o)
        if f is not None and f.area > 0:
            fps.append(f.buffer(0.2))
    return fps

def detect_columns(S, C, log):
    P = C.P
    zg = C.ground(P[:, :2]); h = P[:, 2] - zg
    band = (h >= SL_LO) & (h < SL_HI)
    B = P[band]; hb = h[band]
    if not len(B):
        return []
    lo = B[:, :2].min(0) - 2
    ij = np.floor((B[:, :2] - lo) / CELL).astype(int); sl = np.clip(((hb - SL_LO) / ((SL_HI - SL_LO) / NSL)).astype(int), 0, NSL - 1)
    W, Hh = ij.max(0) + 3
    occ = np.zeros((W, Hh, NSL), bool); occ[ij[:, 0], ij[:, 1], sl] = True
    nocc = occ.sum(2)
    cand = nocc >= SL_MIN
    from scipy import ndimage
    lab, nl = ndimage.label(cand, structure=np.ones((3, 3)))
    filled = nocc >= 3
    out = []
    kP = None
    ax = existing_axes(S); kax = cKDTree(np.array(ax)) if ax else None
    fps = blockers_2d(S); tree = STRtree(fps) if fps else None
    objs = ndimage.find_objects(lab)
    for L, sls in enumerate(objs, 1):
        if sls is None:
            continue
        ex = (sls[0].stop - sls[0].start, sls[1].stop - sls[1].start)
        if max(ex) * CELL > 0.6 + 1e-6:
            continue
        cells = np.argwhere(lab == L) if False else np.argwhere(lab[sls] == L) + np.array([sls[0].start, sls[1].start])
        cxy = lo + (cells.mean(0) + 0.5) * CELL

        rr = int(math.ceil(RING_OUT / CELL)); i0, j0 = np.floor((cxy - lo) / CELL).astype(int)
        a0, a1 = max(0, i0 - rr), min(W, i0 + rr + 1); b0, b1 = max(0, j0 - rr), min(Hh, j0 + rr + 1)
        gi, gj = np.mgrid[a0:a1, b0:b1]; dd = np.hypot((gi + 0.5) * CELL + lo[0] - cxy[0], (gj + 0.5) * CELL + lo[1] - cxy[1])
        ring = (dd >= RING_IN) & (dd <= RING_OUT)
        rf = float(filled[a0:a1, b0:b1][ring].mean()) if ring.any() else 1.0
        rec = dict(xy=[round(float(cxy[0]), 2), round(float(cxy[1]), 2)], ring=round(rf, 2))
        if rf > RING_FRAC:
            continue
        if C.kcam is not None and C.kcam.query(cxy)[0] > MAX_PATH:
            continue
        if kax is not None and kax.query(cxy)[0] < MATCH_R:
            continue
        pt = Point(float(cxy[0]), float(cxy[1]))
        if tree is not None and any(fps[i].contains(pt) for i in tree.query(pt)):
            log['col_rej'].append(dict(rec, why='inside another entity / building')); continue
        if C.drive_er is not None and C.drive_er.contains(pt):
            log['col_rej'].append(dict(rec, why='on the carriageway')); continue
        g0 = float(C.ground(cxy)[0])
        if C.veg_above(cxy, g0) >= VEG_N:
            log['col_rej'].append(dict(rec, why='under a vegetation crown (tree trunk)')); continue
        kP = C.kP()
        idx = np.array(kP.query_ball_point(cxy, COL_R), int)
        Q = P[idx]; hq = Q[:, 2] - g0
        if C.has_seg:
            sg = C.seg[idx]; lab_ = sg[sg >= 0]
            if len(lab_) >= 5 and np.isin(lab_, [15, 16]).mean() > 0.5:
                log['col_rej'].append(dict(rec, why='LiDAR seg trunk/vegetation')); continue

        Xs_i = C.ksem2.query_ball_point(cxy, SEM_R)
        Xs = C.X[Xs_i]; ss = C.sem[Xs_i]; hs = Xs[:, 2] - g0; ss = ss[hs > 0.5]
        npl = int(np.isin(ss, C.ci(['pole', 'traffic_sign', 'traffic_light'])).sum()); nveg = int(np.isin(ss, C.ci(['vegetation'])).sum())
        nseg = 0
        if C.has_seg:
            sg = C.seg[idx]; nseg = int(np.isin(sg, [8, 10]).sum())
        rec.update(sem_pole=npl, sem_n=int(len(ss)), seg_pole=nseg)
        if not ((npl >= SEM_N and npl >= SEM_FRAC * max(1, len(ss)) and nveg < npl) or nseg >= SEM_N):
            log['col_rej'].append(dict(rec, why='no pole-class semantic support')); continue
        zs = np.sort(hq[hq >= SL_LO]); top = SL_LO
        for v in zs:
            if v - top > COL_GAP:
                break
            top = max(top, float(v))
        if top < COL_MIN_TOP:
            log['col_rej'].append(dict(rec, why=f'column top {top:.1f} m < {COL_MIN_TOP} (person / bollard)')); continue

        rq = np.hypot(Q[:, 0] - cxy[0], Q[:, 1] - cxy[1])
        bandq = Q[(hq >= SL_LO) & (hq < SL_HI)]
        rb = np.hypot(bandq[:, 0] - cxy[0], bandq[:, 1] - cxy[1])
        rad = float(np.clip(np.percentile(rb, 80) if len(rb) else 0.08, 0.06, 0.2))
        ntl = C.tl_near(cxy, g0 + top - 3.0, g0 + top + 1.0)
        out.append(dict(xy=cxy, g=g0, top=g0 + top, r=rad, ring=rf, ntl=ntl, npts=int(len(Q))))

    keep = []
    for c in sorted(out, key=lambda c: -c['npts']):
        if all(np.linalg.norm(c['xy'] - k['xy']) >= MATCH_R for k in keep):
            keep.append(c)
    return keep

def step_poles(S, C, log):
    cols = detect_columns(S, C, log); n = 0
    for i, c in enumerate(cols):
        x, y = float(c['xy'][0]), float(c['xy'][1]); gz = C.sg.z(x, y); z0 = (gz if gz is not None and abs(gz - c['g']) < 1.0 else c['g']) - 0.05
        z1 = c['top']; d = 2 * c['r']
        part = dict(shape='cyl', center=[x, y, (z0 + z1) / 2], size=[d, d, z1 - z0], R=np.eye(3).tolist(), axis=2, role='pole', name='pole')
        o = dict(id=f'pole_ds_{i:03d}', category='pole', kind='static', boxes=[dict(frame=-1, center=list(part['center']), size=list(part['size']), R=np.eye(3).tolist())],
                 parts=[part], provenance=f'observed: sensor LiDAR thin vertical column ({NAME}); ring fill {c["ring"]:.2f}, {c["npts"]} returns; foot on LiDAR ground')
        o[NAME] = [dict(step='pole', top_h=round(z1 - c['g'], 2), r=round(c['r'], 3), tl=c['ntl'])]
        S['objects'].append(o); log['poles'].append(dict(id=o['id'], xy=[round(x, 2), round(y, 2)], h=round(z1 - c['g'], 2), tl=c['ntl'])); n += 1
    return n

def has_arm(o):
    for p in o.get('parts') or []:
        if 'size' not in p:
            continue
        if 'arm' in str(p.get('role', '')) or 'arm' in str(p.get('name', '')):
            return True
        R = np.asarray(p.get('R', np.eye(3)), float); h = np.abs(R) @ np.abs(np.asarray(p['size'], float))
        if max(h[0], h[1]) >= 1.0 and h[2] < max(h[0], h[1]):
            return True
    return bool(o.get('arm_basis'))

def head_mounted(S, eid, xy, top):
    for o in S['objects']:
        if o.get('id') == eid or 'poly' in o:
            continue
        c = cat(o)
        ps = prim_list(o)
        compact = bool(ps) and c in OTHER_CATS + ('other_structure',) and all(max(np.abs(np.asarray(p['size'], float))) <= 1.5 for p in ps)\
            and min(corners(p)[:, 2].min() for p in ps) >= top - 2.5
        if not (compact or any(w in c for w in ('sign', 'board', 'traffic light', 'traffic_light', 'signal'))):
            continue
        for p in ps:
            V = corners(p)
            rr = 3.0 if (compact or any(w in c for w in ('traffic light', 'traffic_light', 'signal'))) else 1.0
            if float(np.min(np.linalg.norm(V[:, :2] - xy, axis=1))) <= rr and V[:, 2].max() >= top - 2.5 and V[:, 2].min() <= top + 0.5:
                return o.get('id')
    return None

def signal_near(S, eid, xy, top, r=SIG_R):

    for o in S['objects']:
        if o.get('id') == eid or 'poly' in o:
            continue
        c = cat(o)
        if not any(w in c for w in ('traffic light', 'traffic_light', 'signal')):
            continue
        for p in prim_list(o):
            V = corners(p)
            if float(np.min(np.linalg.norm(V[:, :2] - xy, axis=1))) <= r and V[:, 2].max() >= top - 4.0 and V[:, 2].min() <= top + 1.0:
                return o.get('id')
    return None

def solid_blockers(S, eid):
    out = []
    for o in S['objects']:
        if o.get('id') == eid:
            continue
        c = cat(o)
        if 'poly' in o:
            if o.get('height') and any(w in c for w in BLD_STUFF):
                try:
                    V = np.asarray(o['poly'], float); pg = Polygon(V[:, :2]); pg = pg if pg.is_valid else pg.buffer(0)
                    z0 = float(V[:, 2].min()) if V.shape[1] > 2 else -1e9; out.append(('poly', pg, z0, z0 + float(o['height'])))
                except Exception:
                    pass
            continue
        if any(w in c for w in ('building', 'house', 'wall', 'tree', 'vegetation', 'shrub', 'bush', 'palm', 'hedge')):
            for p in prim_list(o):
                out.append(('prim', p, f'{c} {o.get("id")} {p.get("role") or p.get("shape")}'))
    return out

def blocked(bl, pts):
    for b in bl:
        if b[0] == 'poly':
            _, pg, z0, z1 = b
            for q in pts:
                if z0 <= q[2] <= z1 and pg.contains(Point(q[0], q[1])):
                    return 'building/wall polygon'
        else:
            p = b[1]; Cc = np.asarray(p['center'], float); R = np.asarray(p.get('R', np.eye(3)), float); s = np.abs(np.asarray(p['size'], float)) / 2
            loc = (pts - Cc) @ R
            if p.get('shape') in ('ell', 'sph'):
                if (((loc / np.maximum(s, 1e-3)) ** 2).sum(1) <= 1).any():
                    return b[2]
            elif (np.abs(loc) <= s).all(1).any():
                return b[2]
    return None

def lidar_top(C, kP, xy, top, zg):
    idx = kP.query_ball_point(xy, 0.35)
    if not idx:
        return None
    Q = C.P[idx]; z = np.sort(Q[Q[:, 2] >= top - COL_GAP, 2])
    if len(z) < 8:
        return None
    run = top
    for v in z:
        if v - run > COL_GAP:
            break
        run = max(run, float(v))
    above = int(((z > top) & (z <= run)).sum())
    if above < 8 or run < top + 0.5 or run - zg > 16.0:
        return None

    up = Q[(Q[:, 2] > top) & (Q[:, 2] <= run)]
    dd, j = C.ksem.query(up, distance_upper_bound=0.5)
    ok = dd < np.inf
    if ok.sum() >= 3 and np.isin(C.sem[j[ok]], C.ci(['vegetation', 'building'])).mean() > 0.3:
        return None
    return float(np.percentile(np.r_[top, z[(z > top) & (z <= run)]], 98))

def lidar_arm(C, kP, xy, top, bl_pts_ok):
    idx = kP.query_ball_point(xy, ARM_RMAX)
    if not idx:
        return None, 'no returns'
    Q = C.P[idx]
    m = (Q[:, 2] >= top + ARM_ZLO) & (Q[:, 2] <= top + ARM_ZHI)
    d = np.hypot(Q[:, 0] - xy[0], Q[:, 1] - xy[1]); m &= (d > ARM_RMIN) & (d <= ARM_RMAX)
    Q = Q[m]
    if len(Q) < ARM_PTS:
        return None, f'{len(Q)} returns at head height'
    dd, j = C.ksem.query(Q, distance_upper_bound=0.5)
    bad = (dd < np.inf) & np.isin(C.sem[np.minimum(j, len(C.sem) - 1)], C.ci(['vegetation', 'building', 'wall', 'fence']))
    if C.has_seg:
        sg = C.seg[np.array(idx)[m]]; bad |= np.isin(sg, [14, 15, 16])
    Q = Q[~bad]
    if len(Q) < ARM_PTS:
        return None, 'head-height returns are vegetation / building'
    ang = np.degrees(np.arctan2(Q[:, 1] - xy[1], Q[:, 0] - xy[0])) % 360; nb = 36; b = (ang // 10).astype(int) % nb
    cnt = np.bincount(b, minlength=nb); bb = int(np.argmax(cnt + np.roll(cnt, 1) + np.roll(cnt, -1)))
    sel = np.isin(b, [(bb - 1) % nb, bb, (bb + 1) % nb]); Pp = Q[sel]
    a = math.atan2(np.mean(np.sin(np.radians(ang[sel]))), np.mean(np.cos(np.radians(ang[sel]))))
    u = np.array([math.cos(a), math.sin(a)]); n = np.array([-u[1], u[0]])
    t = (Pp[:, :2] - xy) @ u; o = np.argsort(t); t = t[o]; Pp = Pp[o]; reach = ARM_RMIN
    for tt in t[t > 0]:
        if tt - reach > ARM_GAP:
            break
        reach = max(reach, float(tt))
    Qa = Pp[(t > 0) & (t <= reach + 1e-6)]
    if len(Qa) < ARM_PTS or reach < ARM_MIN:
        return None, f'no arm line (pts {len(Qa)}, reach {reach:.1f})'
    lat = np.abs((Qa[:, :2] - xy) @ n); zsp = float(np.percentile(Qa[:, 2], 90) - np.percentile(Qa[:, 2], 10))
    if float(np.percentile(lat, 90)) > ARM_LAT or zsp > ARM_ZSP:
        return None, f'not line-like (lat {np.percentile(lat, 90):.2f}, zsp {zsp:.2f})'
    return dict(u=u, reach=min(reach, ARM_MAXLEN), pts=int(len(Qa)), z=float(np.median(Qa[:, 2]))), 'ok'

def step_lamps(S, C, log, use_height=True, use_lidar=True, do_top=True):
    kP = C.kP(); nl = nt = 0
    for i, o in enumerate(S['objects']):
        c = cat(o)
        if 'poly' in o or str(o.get('kind', '')).lower() in ('dynamic', 'human') or c not in LAMP_CATS or any(w in c for w in NOT_LAMP):
            continue
        if has_arm(o):
            continue
        sh = shaft(o)
        if sh is None:
            continue
        x, y, zl, zh, r, si = sh; xy = np.array([x, y])
        zg = min(zl, float(C.ground(xy)[0]) + 0.3) if zl > float(C.ground(xy)[0]) + 1.0 else zl
        rec = dict(id=o.get('id'), xy=[round(x, 2), round(y, 2)], h0=round(zh - zl, 2))
        o2 = copy.deepcopy(o)
        if not o2.get('parts'):
            b = prim_list(o2)[0]; o2['parts'] = [dict(shape='cyl', center=list(b['center']), size=list(b['size']), R=b.get('R', np.eye(3).tolist()), axis=2, role='pole', name='pole')]
            si = 0
        p = o2['parts'][si]
        Rm = np.asarray(p.get('R', np.eye(3)), float)
        if abs(abs(Rm[2, 2]) - 1) > 1e-3 or p.get('shape') != 'cyl':
            log['lamp_skip'].append(dict(rec, why='shaft not a vertical cylinder')); continue
        if si != 0:
            o2['parts'].insert(0, o2['parts'].pop(si)); p = o2['parts'][0]
        top = zh
        if do_top:
            nt_ = lidar_top(C, kP, xy, zh, zl)
            if nt_ is not None and nt_ > zh + 0.5:
                top = nt_; s = list(p['size']); s[2] = float(top - zl); p['size'] = s; p['center'] = [x, y, float((zl + top) / 2)]; rec['top'] = round(top, 2)
        if C.tl_near(xy, top - 3.0, top + 1.0) >= TL_N:
            log['lamp_skip'].append(dict(rec, why='traffic-light returns at the top (GS lane)')); continue
        ncant = C.tl_cantilever(xy, zl)
        if ncant >= CANT_N:
            log['lamp_skip'].append(dict(rec, why=f'cantilever: {ncant} traffic-light returns within {CANT_R:.0f} m above {CANT_Z:.0f} m (signal mast nearby; pole left as is)', cant=ncant)); continue
        arm, why = lidar_arm(C, kP, xy, top, None) if (use_lidar and top - zl >= ARM_MINH) else (None, 'LiDAR arm not used (variant / pole < %.0f m)' % ARM_MINH)
        hm = head_mounted(S, o.get('id'), xy, top)
        if not hm and arm is None:
            hm = signal_near(S, o.get('id'), xy, top)
        if hm:
            log['lamp_skip'].append(dict(rec, why=f'sign/signal {hm} mounted at the top')); continue
        if top - zl < CLEAR + 0.6:
            log['lamp_skip'].append(dict(rec, why='too short for an arm')); continue
        bl = solid_blockers(S, o.get('id'))
        built = None
        if arm is not None:
            d = arm['u']; reach = arm['reach']; basis = f'LiDAR head/arm line {arm["pts"]} returns, reach {reach:.1f} m ({NAME})'; kind_ = 'lidar'
        elif use_height and top - zl >= LAMP_H:
            d, b2 = C.toward_road(xy); reach = 2.0; basis = f'tall pole {top - zl:.1f} m, {b2} ({NAME})'; kind_ = 'height'
            if d is None:
                log['lamp_skip'].append(dict(rec, why=b2, arm=why)); continue
        else:
            log['lamp_skip'].append(dict(rec, why=f'no arm evidence ({why})')); continue
        smp = np.c_[xy + np.outer(np.linspace(0.6, reach, 10), d), np.full(10, top)]
        bk = blocked(bl, smp)
        if bk:
            log['lamp_skip'].append(dict(rec, why=f'arm would enter {bk}')); continue
        APL.add_lamp_arm(o2, d, basis, reach=reach)
        for q in o2['parts'][-2:]:
            q['role'] = 'lamp_arm (m_pole_ds)' if q is o2['parts'][-2] else 'lamp_head (m_pole_ds)'
        o2.setdefault(NAME, []).append(dict(step='lamp', kind=kind_, reach=round(reach, 2), deg=round(math.degrees(math.atan2(d[1], d[0])) % 360, 1), top=round(top, 2)))
        S['objects'][i] = o2; nl += 1; nt += 'top' in rec
        log['lamps'].append(dict(rec, kind=kind_, reach=round(reach, 2)))
    return nl, nt

def run(S0, C, steps, log):
    S = copy.deepcopy(S0)
    if 'S' in steps:
        log['n_signs'] = step_signs(S, C, log)
    if 'R' in steps:
        log['n_columns'] = step_columns(S, C, log)
    if 'P' in steps:
        log['n_poles'] = step_poles(S, C, log)
    if 'h' in steps or 'a' in steps:
        log['n_lamps'], log['n_top'] = step_lamps(S, C, log, use_height='h' in steps, use_lidar='a' in steps)
    return S

VARIANTS = {'main': 'SRh', 'arm': 'SRha', 'full': 'SRPha', 'nocol': 'Sh', 'signs': 'S'}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--outdir', required=True); ap.add_argument('--variants', default='main,arm,full,nocol,signs'); a = ap.parse_args()
    t0 = time.time(); S0 = json.load(open(a.inp)); C = Ctx(S0, a.key); tl = time.time() - t0
    summ = dict(module=NAME, key=a.key, inp=a.inp, load_secs=round(tl, 1), variants={})
    for v in a.variants.split(','):
        t1 = time.time(); log = dict(variant=v, steps=VARIANTS[v], signs=[], columns=[], col_skip=[], poles=[], col_rej=[], lamps=[], lamp_skip=[])
        S = run(S0, C, VARIANTS[v], log)
        od = os.path.join(a.outdir, v); os.makedirs(od, exist_ok=True)
        S.setdefault('converted_from', {})[NAME] = dict(src=a.inp, variant=v, n_signs=log.get('n_signs', 0), n_columns=log.get('n_columns', 0), n_poles=log.get('n_poles', 0), n_lamps=log.get('n_lamps', 0))
        changed = any(log.get(k, 0) for k in ('n_signs', 'n_columns', 'n_poles', 'n_lamps'))
        json.dump(S, open(od + '/scene.json.tmp', 'w')); os.replace(od + '/scene.json.tmp', od + '/scene.json')
        log['secs'] = round(time.time() - t1, 1); log['changed'] = bool(changed)
        json.dump(log, open(od + '/pole_log.json', 'w'), indent=1, default=float)
        summ['variants'][v] = dict(changed=bool(changed), n_signs=log.get('n_signs', 0), n_columns=log.get('n_columns', 0), n_poles=log.get('n_poles', 0), n_lamps=log.get('n_lamps', 0),
                                   n_top=log.get('n_top', 0), n_lamp_lidar=sum(1 for x in log['lamps'] if x['kind'] == 'lidar'), secs=log['secs'])
    summ['secs'] = round(time.time() - t0, 1)
    json.dump(summ, open(os.path.join(a.outdir, 'pole_summary.json'), 'w'), indent=1)
    print(json.dumps(summ))

if __name__ == '__main__':
    main()
