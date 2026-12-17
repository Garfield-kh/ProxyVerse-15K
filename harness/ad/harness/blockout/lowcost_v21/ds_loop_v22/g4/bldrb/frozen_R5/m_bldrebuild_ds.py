#!/usr/bin/env python
"""m_bldrebuild_ds (BLD-REBUILD): rebuild the DS building layer from sensors + public maps instead of patching DS buildings.
General rules only (no scene ids); gold scenes are never read (DS input boundary active); templates = gold v3.1b building types
(box / poly prism building, canopy roof-plane quads for pitched roofs).
  drop   : every DS building / house / facade entity and every wall > 6 m (not low garden walls, fences, rails, canopies).
  fp     : one poly-prism block per public footprint (Waymo Overture via waymo_geoloc, nuScenes OSM) within RFP of the camera path;
           road-facing edge snapped to the LiDAR/sensor facade (structure returns, shift <= 2.5 m); footprint minus forbidden zone
           (drivable + map lanes + Overture roads + sidewalk + ego corridor + tracks + other solids), opened by 2 m (no part < 4 m
           wide: no slivers); top = structure p97 (>= 30 returns) else Overture height else floors x 3.2 else 9 m (conf low).
  run    : no footprint but sensor facade (structure-class returns with camera-seg agreement sem_frac >= 0.6, vegetation share < 0.35,
           planar or volumetric): one block per facade run (>= 5 m long), >= 8 m deep away from the road, shrunk out of forb.
  far    : beyond the near rebuild (> FAR_D from the path): building-class camera-depth points (2 m cells) -> one box per cluster,
           >= 8 m deep, flat top at p90 (vista at the street end).
  roof   : residential blocks (<= 14 m) whose sensor roof returns rise toward the long-axis centre line (>= 1 m, monotone) get a
           gable: block top lowered to the eave, two canopy roof-plane quads (gold 'inferred roof planes' template).
  + orphan facade details removed, ground fill (BLD-R v18 gfill) where dropped buildings stood.
CLI: python m_bldrebuild_ds.py --in scene.json --out OUTDIR --key K [--steps fp,run,far,roof]"""
import os
if __name__ == '__main__':
    import sys as _s
    _s.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _b
    _b.activate()
import argparse, json, math, os, sys, copy
import numpy as np
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, f'{D}/g4/house'); sys.path.insert(0, f'{D}/g4/bldr')
import houselib as B2
from houselib import BV, G, L7, cat, W
import m_house_ds as MH
MH.H_LMIN = 4.6                       # registry thin3 = hull short side < 4 m
import shapely, shapely.affinity
from shapely.geometry import Polygon, MultiPolygon, LineString, Point
from shapely.ops import unary_union
from scipy import ndimage

FAR_WMAX, FAR_DEP = 45.0, 10.0
FAR_T, FAR_NMIN = 20.0, 60
FAR_DMAX = 150.0
CAM_NB, CAM_SHARE = 150, 0.5
FP_EVCAM = 100
FP_CAMD = float(os.environ.get('RB_FPCAMD', 50.0))   # T14: camera-only footprint evidence only beyond LiDAR reach (near footprints need sensor returns)
ARC_DMAX, ARC_D, ARC_HI, ARC_LO = 30.0, 4.5, 40, 0.15
ARC_LMAX = 25.0
RFP, FAR_D, RUN_DMAX = float(os.environ.get('RB_RFP', 130)), 45.0, 70.0
D_MIN, OPEN_R, SNAP_MAX = 8.0, 2.3, 2.5
PATH_CLEAR, ROAD_BUF = float(os.environ.get('RB_PCLEAR', 6.0)), 0.5    # gold v3.1b building-to-path p1 5.97 m / p5 9.5 m (31 keys): 6 m kept
CLIP_BUF = float(os.environ.get('RB_CLIPBUF', 0.6))  # T13 final clip: every block part kept >= 0.6 m off the drivable / lane mask (D02, hard over)
RF_CAMN = 40
THINW = os.environ.get('RB_THINW', '0') == '1'   # T22 thin-wall fallback for facade runs blocked by hard masks
SEMF, VEG_MAX = 0.6, 0.55
ROOF_HMAX, ROOF_RISE = 14.0, 1.0
FP_EV = int(os.environ.get('RB_FPEV', 20))
WGEO = f'{D}/g4/bldb/wgeo'


def load_fps(SC, key):
    out = []
    f = f'{WGEO}/{key}.json'
    if key.startswith('waymo'):
        if os.path.exists(f):
            j = json.load(open(f)); hs = j.get('heights') or []; fl = j.get('num_floors') or []
            for i, p in enumerate(j.get('polys') or []):
                if len(p) < 3: continue
                g = Polygon(p).buffer(0)
                if g.area > 4: out.append((g, hs[i] if i < len(hs) else None, fl[i] if i < len(fl) else None))
    else:
        try: out = [(g, None, None) for g in SC.load_osm()]
        except Exception: out = []
    return out


def pieces(g, amin=25.0):
    if g.is_empty: return []
    gs = list(g.geoms) if hasattr(g, 'geoms') else [g]
    return [p for p in gs if p.geom_type == 'Polygon' and p.area >= amin]


def opened(g):
    return g.buffer(-OPEN_R, join_style=2).buffer(OPEN_R, join_style=2).buffer(0)


class SemPts:
    """structure / vegetation returns with camera-seg agreement (points_static_sem: sensor + conf>=2 pseudo depth, sem votes)"""
    def __init__(self, key):
        d = np.load(f'{W.STG}/{key}/materials/points_static_sem.npz'); cls = [str(x) for x in d['seg_classes']]
        X = d['xyz'].astype(float); s = d['sem']; sf = d['sem_frac'] if 'sem_frac' in d.files else np.ones(len(s))
        bi = [cls.index(c) for c in ('building', 'wall') if c in cls]; vi = cls.index('vegetation') if 'vegetation' in cls else -1
        self.Xb = X[np.isin(s, bi) & (sf >= SEMF)]; self.Xv = X[s == vi]
        from scipy.spatial import cKDTree
        self.kb = cKDTree(self.Xb[:, :2]) if len(self.Xb) else None; self.kv = cKDTree(self.Xv[:, :2]) if len(self.Xv) else None

    def _in(self, X, kd, fp, z0, z1):
        if kd is None or fp.is_empty: return np.zeros((0, 3))
        c = fp.centroid; x0, y0, x1, y1 = fp.bounds
        idx = np.asarray(kd.query_ball_point([c.x, c.y], 0.5 * math.hypot(x1 - x0, y1 - y0) + 0.1), int)
        if not len(idx): return np.zeros((0, 3))
        Y = X[idx]; m = shapely.contains_xy(fp, Y[:, 0], Y[:, 1]) & (Y[:, 2] >= z0) & (Y[:, 2] <= z1)
        return Y[m]

    def b(self, fp, z0, z1): return self._in(self.Xb, self.kb, fp, z0, z1)
    def v(self, fp, z0, z1): return self._in(self.Xv, self.kv, fp, z0, z1)


def poly_entity(oid, poly, zb, top, src, extra):
    xy = np.asarray(poly.exterior.coords)[:-1]
    return dict(id=oid, category='building', kind='static', poly=[[round(float(x), 4), round(float(y), 4), round(float(zb), 4)] for x, y in xy],
                height=round(float(top - zb), 4), provenance=dict(src='m_bldrebuild_ds ' + src, geometry='inferred', **extra))


def roof_planes(oid, u, n, ur, nr, eave, ridge):
    """gable along the long axis u: two canopy roof-plane quads (gold template: category canopy, kind stuff, sloped 3D poly, thickness 0.1)"""
    nm = 0.5 * (nr[0] + nr[1]); out = []
    for k, (a, b) in enumerate(((nr[0], nm), (nm, nr[1]))):
        za = eave if a in (nr[0], nr[1]) else ridge; zb_ = eave if b in (nr[0], nr[1]) else ridge
        P = [(u * ur[0] + n * a, za), (u * ur[1] + n * a, za), (u * ur[1] + n * b, zb_), (u * ur[0] + n * b, zb_)]
        out.append(dict(id=f'{oid}_roof_{k}', category='canopy', kind='stuff', thickness=0.1, height=0.0,
                        poly=[[round(float(p[0]), 4), round(float(p[1]), 4), round(float(z), 4)] for p, z in P],
                        provenance=f'm_bldrebuild_ds roof: inferred roof planes (sensor roof returns rise to the ridge), host {oid}'))
    return out


def gable_test(SP, u, n, ur, nr, zb, top, why=None):
    """sensor roof returns across the short axis: centre bins higher than both edges by >= ROOF_RISE and monotone halves.
    SP: object with .b(poly, z0, z1) (camera-agreed building returns) or a callable (poly, z0, z1) -> points (T13: all LiDAR structure returns)"""
    R = L7.rect(u, n, ur, nr); get = SP if callable(SP) else SP.b; Y = get(R.buffer(-0.3), top - 5.0, top + 2.0)
    if why is not None: why['n'] = int(len(Y))
    if len(Y) < 40: return None
    pn = Y[:, :2] @ n; nb = 6; e = np.linspace(nr[0], nr[1], nb + 1); zt = []
    for a, b in zip(e[:-1], e[1:]):
        z = Y[(pn >= a) & (pn < b), 2]
        zt.append(float(np.percentile(z, 90)) if len(z) >= 5 else np.nan)
    zt = np.asarray(zt)
    if np.isnan(zt).sum() > 1: return None
    zt = np.where(np.isnan(zt), np.nanmean(zt), zt)
    eave = 0.5 * (zt[0] + zt[-1]); ridge = float(max(zt[2], zt[3]))
    mono = zt[0] <= zt[1] + 0.3 <= zt[2] + 0.6 and zt[-1] <= zt[-2] + 0.3 <= zt[-3] + 0.6
    if why is not None: why.update(rise=round(float(ridge - eave), 2), mono=bool(mono), eave=round(float(eave - zb), 2))
    if ridge - eave >= ROOF_RISE and mono and eave - zb >= 2.5:
        return float(eave), float(ridge)
    return None


def gable_half(SP, u, n, ur, nr, zb, top, near_lo, why=None):
    """T17: a vehicle LiDAR sees only the street-side slope. Road-side half (3 of 6 bins from the near eave) rises monotonically to the
    centre line by >= 0.8 m; far-half bins unobserved or not higher than the ridge + 0.4 m -> symmetric gable (ridge on the centre line)."""
    R = L7.rect(u, n, ur, nr); get = SP if callable(SP) else SP.b; Y = get(R.buffer(-0.3), top - 5.0, top + 2.0)
    if len(Y) < 40: return None
    pn = Y[:, :2] @ n; e = np.linspace(nr[0], nr[1], 7); zt = []
    for a, b in zip(e[:-1], e[1:]):
        z = Y[(pn >= a) & (pn < b), 2]; zt.append(float(np.percentile(z, 90)) if len(z) >= 5 else np.nan)
    zt = np.asarray(zt if near_lo else zt[::-1])
    if np.isnan(zt[:3]).any(): return None
    ridge = float(zt[2]); eave = float(zt[0]); far = zt[3:][~np.isnan(zt[3:])]
    mono = zt[0] <= zt[1] + 0.3 and zt[1] <= zt[2] + 0.3
    if why is not None: why.update(half=[round(float(v - zb), 1) if v == v else None for v in zt])
    if mono and ridge - eave >= 0.8 and (not len(far) or far.max() <= ridge + 0.4) and eave - zb >= 2.5:
        return eave, ridge
    return None


def poly_to_boxes(o, step=1.0, tol=1.5, cover=0.5):
    pc = Polygon(np.asarray(o['poly'])[:, :2]).buffer(0); zb = float(o['poly'][0][2]); top = zb + float(o['height'])
    u, n, ur, nr = L7.axes(pc); bins = []
    nb_ = max(1, int(math.ceil((ur[1] - ur[0]) / step)))
    for k in range(nb_):
        a = ur[0] + k * (ur[1] - ur[0]) / nb_; b = ur[0] + (k + 1) * (ur[1] - ur[0]) / nb_
        q = pc.intersection(L7.rect(u, n, (a, b), (nr[0] - 1, nr[1] + 1)))
        if q.is_empty or q.area < cover * (b - a): bins.append(None); continue
        xy = np.vstack([np.asarray(g.exterior.coords) for g in getattr(q, 'geoms', [q]) if g.geom_type == 'Polygon'])
        pn = xy @ n; bins.append((a, b, float(pn.min()), float(pn.max())))
    rects = []; cur = None
    for bn in bins:
        if bn is None:
            if cur: rects.append(cur); cur = None
            continue
        if cur and abs(bn[2] - cur[2]) <= tol and abs(bn[3] - cur[3]) <= tol:
            w = cur[4]; cur = (cur[0], bn[1], (cur[2] * w + bn[2]) / (w + 1), (cur[3] * w + bn[3]) / (w + 1), w + 1)
        else:
            if cur: rects.append(cur)
            cur = (bn[0], bn[1], bn[2], bn[3], 1)
    if cur: rects.append(cur)
    H = top - zb; Lmin = max(8.0, H / 4.0 + 0.5)
    rects = [list(r) for r in rects if r[3] - r[2] >= 4.5]
    ch = True
    while ch and len(rects) > 1:
        ch = False
        for k_, r in enumerate(rects):
            if r[1] - r[0] >= Lmin: continue
            nb = [j for j in (k_ - 1, k_ + 1) if 0 <= j < len(rects) and abs(rects[j][0] - r[1]) < 1e-6 or 0 <= j < len(rects) and abs(rects[j][1] - r[0]) < 1e-6]
            if not nb: continue
            j = max(nb, key=lambda q: min(rects[q][3], r[3]) - max(rects[q][2], r[2])); q = rects[j]
            lo_, hi_ = max(q[2], r[2]), min(q[3], r[3])
            if hi_ - lo_ < 4.5: continue
            rects[j] = [min(q[0], r[0]), max(q[1], r[1]), lo_, hi_, q[4] + r[4]]; del rects[k_]; ch = True; break
    rects = [r for r in rects if r[1] - r[0] >= min(Lmin, 4.6) and r[3] - r[2] >= 4.5]
    if not rects: return None
    ent = BV.block_entity(o['id'], [(u, (r[0], r[1]), (r[2], r[3]), zb, top) for r in rects], 'fp', {})
    ent['provenance'] = dict(o['provenance'], template='box parts (strip decomposition of the footprint prism)', n_parts=len(rects))
    return ent


def shrink_rect(u, n, ur, nr, forb, dmin=4.5, lmin=4.6):
    """fit_rect without the depth growth: shrink one side at a time (0.25 m) until the rect is out of forb (<= 0.3 m2)"""
    ur = list(ur); nr = list(nr)
    for _ in range(240):
        if L7.rect(u, n, ur, nr).intersection(forb).area <= 0.3: return tuple(ur), tuple(nr)
        best = None
        for arr, j, d in ((ur, 0, 0.25), (ur, 1, -0.25), (nr, 0, 0.25), (nr, 1, -0.25)):
            t = list(arr); t[j] += d
            b2 = L7.rect(u, n, t if arr is ur else ur, t if arr is nr else nr).intersection(forb).area
            if best is None or b2 < best[0]: best = (b2, arr, j, d)
        best[1][best[2]] += best[3]
        if ur[1] - ur[0] < lmin or nr[1] - nr[0] < dmin: return None
    return None


def clip_entity(o, M, log):
    """T13 final clip (D02 / hard over): every upright box part of a rebuilt block shrunk (fit_rect, 0.25 m steps) out of the drivable /
    lane mask M; a part that cannot keep >= 4.6 x 4.5 m is removed; entity removed when no part is left. Returns entity or None."""
    bx = []; ch = 0
    for p in o.get('parts') or []:
        if p.get('shape', 'box') != 'box': return o
        c = np.asarray(p['center'], float); sz = np.asarray(p['size'], float); Rm = np.asarray(p['R'], float)
        u = Rm[:2, 0] / max(np.linalg.norm(Rm[:2, 0]), 1e-9); n = np.array([-u[1], u[0]]); cu = c[:2] @ u; cn = c[:2] @ n
        ur = (cu - sz[0] / 2, cu + sz[0] / 2); nr = (cn - sz[1] / 2, cn + sz[1] / 2); z0 = c[2] - sz[2] / 2; z1 = c[2] + sz[2] / 2
        if L7.rect(u, n, ur, nr).intersection(M).area > 0.2:
            ch += 1; fit = shrink_rect(u, n, ur, nr, M)
            if fit is None: continue
            ur, nr = fit
        bx.append((u, ur, nr, z0, z1))
    if not ch: return o
    log.setdefault('clip', []).append(dict(id=o['id'], parts=len(o.get('parts') or []), changed=ch, kept=len(bx)))
    if not bx: return None
    u0 = bx[0][0]; bx = [(u0, (b[1][0], b[1][1]), b[2], b[3], b[4]) if np.allclose(b[0], u0) else b for b in bx]
    if not all(np.allclose(b[0], u0) for b in bx): return o if False else _multi_axis(o, bx)
    e = BV.block_entity(o['id'], bx, 'clip', {}); e['provenance'] = dict(o['provenance'] if isinstance(o.get('provenance'), dict) else dict(src=str(o.get('provenance'))), clipped_drivable=True)
    e['kind'] = o.get('kind', e['kind']); return e


def _multi_axis(o, bx):
    o = copy.deepcopy(o); parts = []
    for u, ur, nr, z0, z1 in bx:
        n = np.array([-u[1], u[0]]); c2 = u * (0.5 * (ur[0] + ur[1])) + n * (0.5 * (nr[0] + nr[1])); ya = math.atan2(u[1], u[0]); ca, sa = math.cos(ya), math.sin(ya)
        parts.append(dict(shape='box', role='body', center=[round(float(c2[0]), 4), round(float(c2[1]), 4), round(float(0.5 * (z0 + z1)), 4)],
                          size=[round(float(ur[1] - ur[0]), 4), round(float(nr[1] - nr[0]), 4), round(float(z1 - z0), 4)], R=[[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]]))
    o['parts'] = parts; return o


CAMC = f'{D}/g4/camcache'


def cam_bld_points(key, every=4, px=3, dmax=250.0):
    """camera building / vegetation points from the PRECOMP cache (Mask2Former Mapillary compact seg + DA3 metric depth, visible frames
    only): every 4th visible frame, every 3rd pixel of class building (7) / vegetation (1), depth 0.3..250 m, conf >= frame p30.
    Returns (Xb, Xv) world points (pseudo, photo-derived)."""
    import glob
    import cv2
    d0 = f'{CAMC}/{key}'
    if not os.path.isdir(f'{d0}/depth'): return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))
    fr = json.load(open(f'{W.STG}/{key}/referee/frames.json'))['frames']; fmap = {int(f['frame']): f for f in fr}
    fs = sorted(int(os.path.basename(x)[:-4]) for x in glob.glob(f'{d0}/depth/*.npz'))[::every]
    XB, XV, XR = [], [], []
    for f in fs:
        try:
            z = np.load(f'{d0}/depth/{f:05d}.npz'); dep = z['depth'].astype(np.float32); cf = z['conf'].astype(np.float32)
            cl = cv2.imread(f"{d0}/seg/{f:05d}_cls.png", cv2.IMREAD_UNCHANGED)
        except Exception:
            continue
        h, w = dep.shape; cl = cl[::max(1, cl.shape[0] // h), ::max(1, cl.shape[1] // w)][:h, :w]
        K = np.asarray(fmap[f]['K'], float) * 0.5; K[2, 2] = 1.0; c2w = np.asarray(fmap[f]['c2w'], float)
        vv, uu = np.mgrid[0:h:px, 0:w:px]; dd = dep[vv, uu]; cc = cl[vv, uu]; ff = cf[vv, uu]
        ok = (dd > 0.3) & (dd < dmax) & np.isfinite(dd)
        if ok.sum() == 0: continue
        thr = np.percentile(ff[ok], 30)
        for cls_, out in ((7, XB), (1, XV), (4, XR)):
            m = ok & (cc == cls_) & (ff >= thr)
            if not m.any(): continue
            x = (uu[m] - K[0, 2]) / K[0, 0] * dd[m]; y = (vv[m] - K[1, 2]) / K[1, 1] * dd[m]
            P = np.stack([x, y, dd[m], np.ones(m.sum())], 1) @ c2w.T
            out.append(P[:, :3])
    return tuple((np.vstack(X) if X else np.zeros((0, 3))) for X in (XB, XV, XR))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--key', required=True); ap.add_argument('--steps', default='fp,run,far,arcade,roof')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); key = a.key; steps = a.steps.split(',')
    S = json.load(open(a.inp)); S0 = json.load(open(a.inp)); log = dict(key=key, inp=a.inp, steps=steps)
    pre = B2.analyse(S, key); Ld, GR, SC, E = pre; P = B2.Pts(key); SP = SemPts(key)
    import m_bldr_ds_v18 as R18
    CB, CV, CR = cam_bld_points(key) if 'nocam' not in steps else (None, None, None)
    log['cam_pts'] = [int(len(CB)) if CB is not None else 0, int(len(CV)) if CV is not None else 0]
    GG = R18.GGrid(R18.load_evidence(key, Ld)[1])
    drop = {i for i, e in E.items() if e['cat'] in ('building', 'house', 'facade') or (e['cat'] == 'wall' and e['H'] > 6.0)}
    log['drop_ds'] = [E[i]['id'] for i in sorted(drop)]
    shrubs = {i for i, o in enumerate(S['objects']) if cat(o) in ('shrub', 'bush', 'hedge', 'vegetation', 'plant') and not G.is_flat_poly(o)}
    forb_house = MH.house_forb(S, key, SC, E, drop | shrubs)
    forb0 = forb_house      # shrubs / hedges do not stop a sensor-backed building; ones swallowed are dropped
    path = SC.path if SC.path is not None else Point(0, 0)
    # DS scene's own carriageway caps (road / crosswalk / drivable) + 0.5 m and the camera path + 6 m: never under a building
    rc = []
    for o in S['objects']:
        if G.is_flat_poly(o) and cat(o) in ('road', 'crosswalk', 'drivable_area', 'lane', 'drivable') and len(o.get('poly') or []) >= 3:
            try: rc.append(Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0))
            except Exception: pass
    extra = []; cam_road = Polygon(); crowns70 = []
    if CR is not None and len(CR) > 0:             # camera road / drivable (photo seg + depth), 1 m cells with >= 3 points, within 60 m of the path
        Q = CR[shapely.distance(shapely.points(CR[:, :2]), path) <= 60.0]
        if len(Q):
            ij = np.floor(Q[:, :2]).astype(int); u_, cnt = np.unique(ij, axis=0, return_counts=True); u_ = u_[cnt >= 3]
            if len(u_): extra.append(unary_union([shapely.box(a, b, a + 1, b + 1) for a, b in u_]).buffer(0.3)); cam_road = extra[-1]
    for o in S['objects']:                          # every GT / dynamic box over all frames (tracks, parked cars) + 0.3 m
        if str(o.get('kind', '')).lower() in ('dynamic', 'human'):
            for b in (o.get('boxes') or [])[::(1 if str(o.get('kind', '')).lower() == 'human' else 3)]:
                try:
                    c = np.asarray(b['center'], float); sz = np.abs(np.asarray(b['size'], float)); Rm = np.asarray(b.get('R', np.eye(3)), float)
                    h = sz / 2; cs = np.array([[x, y, 0] for x in (-h[0], h[0]) for y in (-h[1], h[1])]) @ Rm.T + c
                    extra.append(shapely.MultiPoint([tuple(q[:2]) for q in cs]).convex_hull.buffer(0.3))
                except Exception: pass
        elif cat(o) in ('tree', 'palm') and not G.is_flat_poly(o):   # tree crowns (70 %): a block must not swallow a crown (registry D20/D24)
            for q in (o.get('parts') or []):
                if q.get('shape') == 'ell' and 'size' in q:
                    c = np.asarray(q['center'], float); r = 0.35 * float(min(q['size'][0], q['size'][1])); extra.append(Point(c[0], c[1]).buffer(r)); crowns70.append(Point(c[0], c[1]).buffer(2 * r * 0.7))
    log['forb_extra'] = len(extra)
    rcu = unary_union(rc).buffer(ROAD_BUF) if rc else Polygon()
    _hs = dict(road_x=SC.road_x, camz=SC.camz, camx=SC.camx, scdyn=SC.dyn, lroad=SC.lroad, mapreg=B2.map_regions(key),
               lanes=unary_union([LineString(P_).buffer(hw) for P_, hw in B2._lines(key)] or [Polygon()]), walk=SC.walk.buffer(-0.3) if not SC.walk.is_empty else Polygon())
    _hs = {k_: (g_ if g_ is not None else Polygon()) for k_, g_ in _hs.items()}
    _hs['solids'] = forb_house.difference(unary_union([g_ for g_ in _hs.values() if not g_.is_empty]))
    COMPS = dict(**{'h_' + k_: g_ for k_, g_ in _hs.items()}, cam_road=cam_road, dyn_crown=unary_union([g for g in extra if g is not cam_road]) if extra else Polygon(),
                 ds_road=rcu, path=path.buffer(PATH_CLEAR) if SC.path is not None else Polygon())
    # drivable / lane mask for the final clip (DS road caps, scene road, official lanes + map road regions, camera road cells)
    _dv = [SC.road_x, SC.lroad, B2.map_regions(key), rcu, cam_road] + [LineString(P_).buffer(hw) for P_, hw in B2._lines(key)]
    DRV = unary_union([g for g in _dv if g is not None and not g.is_empty]).buffer(0)
    # T14: an observed LiDAR facade (camera-agreed building returns) overrides the soft masks (Overture-widened road_x, sidewalk,
    # camera road cells, small solids); never the official lanes / map road regions / scene lane road / DS road caps / tracks / camera path
    _hd = [_hs['lanes'], _hs['mapreg'], _hs['lroad'], _hs['scdyn'], _hs['solids'], unary_union(crowns70) if crowns70 else Polygon(), rcu, COMPS['dyn_crown'], COMPS['path']]   # T15: straight path extension (camx) is soft: an observed facade ends it
    FORB_HARD = unary_union([g for g in _hd if g is not None and not g.is_empty]).buffer(0)
    DRV_HARD = unary_union([g for g in (_hs['lanes'], _hs['mapreg'], _hs['lroad'], rcu) if not g.is_empty]).buffer(0)
    RF_SOFT = os.environ.get('RB_RFSOFT', '1') == '1'
    ZGS = os.environ.get('RB_ZONE', '') == 'gs'
    log['zone'] = 'gs' if ZGS else 'ds'
    if ZGS:
        # T19: the input is the GROUND-SYNC scene; its road / crosswalk zone (rc) replaces the DS road masks
        # (Overture-widened road_x, scene lane road, map road regions). Official lane bands, tracks, extended corridors, solids stay.
        rc_raw = unary_union(rc) if rc else Polygon()
        _gs = [_hs['camz'], _hs['camx'], _hs['scdyn'], _hs['lanes'], _hs['solids'], SC.walk.buffer(-1.0) if not SC.walk.is_empty else Polygon(), rcu]
        forb0 = unary_union([g for g in _gs + extra + [COMPS['path']] if g is not None and not g.is_empty]).buffer(0)
        DRV = unary_union([g for g in (rcu, _hs['lanes']) if not g.is_empty]).buffer(0)
        DRV_HARD = rc_raw.buffer(-1.0)                  # a tall camera-agreed LiDAR facade wins over the road label within 1 m of the zone edge
        FORB_HARD = unary_union([g for g in (rc_raw.buffer(-1.0), _hs['scdyn'], _hs['solids'], unary_union(crowns70) if crowns70 else Polygon(), COMPS['dyn_crown'], COMPS['path']) if not g.is_empty]).buffer(0)
        FORB_HARD_LOW = unary_union([FORB_HARD, rcu]).buffer(0)
    RF_OVR = os.environ.get('RB_RFOVR', '0') == '1'   # T16 trial: override into road masks -> D02/D54 regressions, off
    DRV_OVR = unary_union([_hs['lanes'], COMPS['path']]).buffer(0)
    forb0 = unary_union([forb0] + extra + ([unary_union(rc).buffer(ROAD_BUF)] if rc else []) + ([path.buffer(PATH_CLEAR)] if SC.path is not None else [])).buffer(0)

    def zbase(R):
        zb = BV.base_z(GR, Ld, R, None)
        cz = GG(np.asarray(R.exterior.coords)[:-1]); cz = float(np.min(cz)) - 0.1 if len(cz) else None
        zs = [z for z in (zb, cz) if z is not None]
        return min(zs) if zs else None

    new = []; placed = []; nb = 0

    def forb_now():
        return unary_union([forb0] + [b.buffer(0.3) for b in placed]) if placed else forb0

    # ---------------- fp: one block per public footprint
    if 'fp' in steps:
        fps = sorted(load_fps(SC, key), key=lambda t: t[0].distance(path))
        for j, (fp, oh, fl) in enumerate(fps):
            dpath = fp.distance(path)
            if dpath > RFP: continue
            nev = len(SP.b(fp.buffer(2.0), -1e9, 1e9))
            if CB is not None and len(CB) and nev < FP_EV and dpath > FP_CAMD:                       # camera building points (DA3 depth) beyond the sensor cut
                ncb_ = int(shapely.contains_xy(fp.buffer(3.0), CB[:, 0], CB[:, 1]).sum())
                if ncb_ >= FP_EVCAM: nev = FP_EV; log.setdefault('fp_cam_ev', []).append(dict(j=j, n=ncb_, d=round(dpath, 1)))
            if nev < FP_EV:                               # map building not seen by the sensors / camera seg (demolished, hidden, offset map)
                log.setdefault('fp_skip_noev', []).append(dict(j=j, d=round(dpath, 1), n=nev)); continue
            u, n, ur, nr = L7.axes(fp); side = L7.away_side(SC, fp, n)
            g0 = GR.z(*fp.representative_point().coords[0]); g0 = g0 if g0 is not None else GG(np.asarray([fp.representative_point().coords[0]]))
            g0 = float(np.min(g0)) if g0 is not None and np.size(g0) else 0.0
            # facade snap: road-facing edge to the sensor facade
            Y = P.X[P.inside(fp.buffer(3.0), g0 + 2.0, g0 + 40.0)]; snap = 0.0
            if len(Y):
                Y = Y[P.st[P.inside(fp.buffer(3.0), g0 + 2.0, g0 + 40.0)]]
            if len(Y) >= 30:
                pu = Y[:, :2] @ u; Y = Y[(pu >= ur[0]) & (pu <= ur[1])]
                if len(Y) >= 30:
                    pn = Y[:, :2] @ n; edge = nr[0] if side > 0 else nr[1]
                    fac = float(np.percentile(pn, 3 if side > 0 else 97)); d = fac - edge
                    if abs(d) <= SNAP_MAX: snap = d
            fps2 = shapely.affinity.translate(fp, *(n * snap)) if snap else fp
            g = opened(fps2.difference(forb_now()))
            for q, pc in enumerate(pieces(g)):
                pc = pc.simplify(0.3, preserve_topology=True)
                if pc.is_empty or pc.area < 25: continue
                zb = zbase(pc); zb = zb if zb is not None else g0 - 0.1
                Yb = SP.b(pc, zb + 1.5, zb + 120.0); Ys = P.X[P.inside(pc, zb + 1.5, zb + 120.0)]
                nst = int(P.st[P.inside(pc, zb + 1.5, zb + 120.0)].sum()) if len(Ys) else 0
                hsrc = None
                if len(Yb) >= 30: top = float(np.percentile(Yb[:, 2], 97)); hsrc = 'sensor_p97'
                elif oh: top = zb + float(oh) + 0.2; hsrc = 'overture_height'
                elif fl: top = zb + 3.2 * float(fl); hsrc = 'overture_floors'
                else: top = zb + 9.0; hsrc = 'default_9m'
                if oh and hsrc == 'sensor_p97' and float(oh) > top - zb + 3.0 and len(Yb) < 300: top = zb + float(oh) + 0.2; hsrc = 'overture_height(sensor sparse)'
                top = min(max(top, zb + 3.0), zb + 120.0)
                oid = f'bldrb_fp{j}_{q}'
                new.append(poly_entity(oid, pc, zb, top, 'fp', dict(footprint='overture' if key.startswith('waymo') else 'osm', snap_m=round(snap, 2),
                                                                    height=hsrc, n_sensor=int(len(Yb)), dist_path=round(dpath, 1))))
                placed.append(pc); nb += 1
        log['n_fp'] = nb

    # ---------------- run: sensor facade runs without footprint (vegetation-safe)
    def clusters(X, cell, nmin_cell, ncell_min, excl):
        if not len(X): return []
        x0, y0 = X[:, 0].min() - cell, X[:, 1].min() - cell
        ix = ((X[:, 0] - x0) / cell).astype(int); iy = ((X[:, 1] - y0) / cell).astype(int)
        M = np.zeros((ix.max() + 2, iy.max() + 2), int); np.add.at(M, (ix, iy), 1)
        occ = M >= nmin_cell
        if not excl.is_empty:
            cx, cy = np.nonzero(occ)
            inn = shapely.contains_xy(excl, x0 + (cx + 0.5) * cell, y0 + (cy + 0.5) * cell); occ[cx[inn], cy[inn]] = False
        lab, nl = ndimage.label(occ, structure=np.ones((3, 3)))
        out = []
        for l in range(1, nl + 1):
            if (lab == l).sum() < ncell_min: continue
            m = lab[ix, iy] == l
            out.append(X[m])
        return out

    def line_runs(C, tol=0.8, gapm=3.0, lmin=5.0, it=200):
        """facade traces: repeated RANSAC 2D lines (inliers <= tol), split at along-line gaps >= gapm; runs >= lmin m; thick leftovers
        (>= 60 pts, both extents >= 6 m) kept as one volumetric run"""
        rng = np.random.default_rng(0); out = []; R = C.copy()
        for _ in range(12):
            if len(R) < 25: break
            best = None
            for _ in range(it):
                i, j = rng.choice(len(R), 2, replace=False); d = R[j, :2] - R[i, :2]; L = np.linalg.norm(d)
                if L < 2.0: continue
                u = d / L; n = np.array([-u[1], u[0]]); m = np.abs((R[:, :2] - R[i, :2]) @ n) <= tol
                if best is None or m.sum() > best[0]: best = (m.sum(), m, u, i)
            if best is None or best[0] < 25: break
            m, u = best[1], best[2]; I = R[m]; pu = I[:, :2] @ u; o = np.argsort(pu); pu = pu[o]; I = I[o]
            cut = np.nonzero(np.diff(pu) >= gapm)[0]; seg = np.split(np.arange(len(I)), cut + 1); used = np.zeros(len(R), bool)
            for sg in seg:
                if len(sg) >= 25 and pu[sg[-1]] - pu[sg[0]] >= lmin: out.append(I[sg])
            R = R[~m]
        if len(R) >= 60:
            e = R[:, :2].max(0) - R[:, :2].min(0)
            if min(e) >= 6.0: out.append(R)
        return out

    if 'run' in steps or 'far' in steps:
        Xb = SP.Xb
        dd = shapely.distance(shapely.points(Xb[:, :2]), path) if len(Xb) else np.zeros(0)
    if 'run' in steps and len(SP.Xb):
        m = dd <= RUN_DMAX; Xr = SP.Xb[m]
        excl = unary_union([forb0] + [b.buffer(1.5) for b in placed]) if placed else forb0
        nr_ = 0
        allruns = []
        for C0 in clusters(Xr, 1.0, 3, 6, excl): allruns += line_runs(C0)
        for C in allruns:
            hull = shapely.MultiPoint([tuple(p) for p in C[:, :2]]).convex_hull
            if hull.geom_type != 'Polygon': hull = hull.buffer(0.5)
            g0 = GR.z(*hull.representative_point().coords[0]); g0 = g0 if g0 is not None else float(np.percentile(C[:, 2], 2)) - 3.0
            C = C[C[:, 2] >= g0 + 2.5]
            if len(C) < 25: continue
            nv = len(SP.v(hull.buffer(0.7), g0 + 2.5, C[:, 2].max() + 0.5)); vf = nv / max(nv + len(C), 1)
            ncb = len(shapely.points(CB[:, :2])[shapely.contains_xy(hull.buffer(1.5), CB[:, 0], CB[:, 1]) & (CB[:, 2] >= g0 + 2.5)]) if CB is not None and len(CB) else 0
            ncv = int((shapely.contains_xy(hull.buffer(1.5), CV[:, 0], CV[:, 1]) & (CV[:, 2] >= g0 + 2.5)).sum()) if CV is not None and len(CV) else 0
            cam_ok = ncb >= CAM_NB and ncb >= CAM_SHARE * (ncb + ncv)
            if vf >= VEG_MAX and not cam_ok:
                log.setdefault('run_skip_veg', []).append(dict(c=[round(float(v), 1) for v in hull.centroid.coords[0]], n=len(C), vf=round(vf, 2), cam_b=ncb, cam_v=ncv)); continue
            if vf >= VEG_MAX: log.setdefault('run_keep_cam', []).append(dict(c=[round(float(v), 1) for v in hull.centroid.coords[0]], vf=round(vf, 2), cam_b=ncb, cam_v=ncv))
            ctr = C[:, :2].mean(0); cv = np.cov((C[:, :2] - ctr).T); w, V = np.linalg.eigh(cv); u = V[:, 1]; n = np.array([-u[1], u[0]])
            pu = C[:, :2] @ u; pn = C[:, :2] @ n
            ur = (float(np.percentile(pu, 2)), float(np.percentile(pu, 98)))
            if ur[1] - ur[0] < 5.0: continue
            thin = np.std(pn) < 1.0
            side = L7.away_side(SC, hull, n)
            if thin:
                f = float(np.median(pn)); nr = (f, f + D_MIN) if side > 0 else (f - D_MIN, f)
            else:
                nr = (float(np.percentile(pn, 2)), float(np.percentile(pn, 98)))
            fit = None
            for ss in (side, -side):
                fit = MH.fit_rect(u, n, ur, nr, ss, forb_now(), 4.5)
                if fit is not None: break
            if fit is None: log.setdefault('run_noroom', []).append(round(float(ur[1] - ur[0]), 1)); continue
            R = L7.rect(u, n, *fit); zb = zbase(R); zb = zb if zb is not None else g0 - 0.1
            top = max(float(np.percentile(C[:, 2], 95)), zb + 3.0)
            oid = f'bldrb_run{nr_}'
            ent = poly_entity(oid, R, zb, top, 'run', dict(rule='sensor facade run, no footprint; depth >= 8 m away from road',
                                                            n=int(len(C)), veg_share=round(vf, 2), planar=bool(thin)))
            new.append(ent); placed.append(R); nr_ += 1
        log['n_run'] = nr_

    # ---------------- far: vista boxes from camera building points beyond the near rebuild
    if 'far' in steps and len(SP.Xb):
        m = (dd > FAR_D) & (dd <= FAR_DMAX); Xf = SP.Xb[m]
        if CB is not None and len(CB):
            dc = shapely.distance(shapely.points(CB[:, :2]), path); Xf = np.vstack([Xf, CB[(dc > FAR_D) & (dc <= FAR_DMAX)]]); log['far_cam_pts'] = int((dc > FAR_D).sum())
        # far vista: the straight extrapolated corridor is NOT forbidden here (the street end is a facade when the camera sees one);
        # forbidden = DS road caps + camera road cells (any range) + official map road regions + tracks + path + 6 m + placed blocks
        fz = [forb0]     # T12: the extrapolated straight corridor stays forbidden (eval corridor zone, hard 'over corr'); + camera road cells (any range)
        if CR is not None and len(CR):
            ij = np.floor(CR[:, :2] / 2.0).astype(int); u_, cnt = np.unique(ij, axis=0, return_counts=True); u_ = u_[cnt >= 3]
            if len(u_): fz.append(unary_union([shapely.box(2 * a, 2 * b, 2 * a + 2, 2 * b + 2) for a, b in u_]).buffer(0.5))
        ffar = unary_union([g for g in fz + extra if g is not None and not g.is_empty]).buffer(0)
        excl = unary_union([ffar] + [b.buffer(3.0) for b in placed]) if placed else ffar
        forb_far = lambda: unary_union([ffar] + [b.buffer(0.3) for b in placed]) if placed else ffar
        nf = 0
        # tiles (FAR_T m) on the street axes (camera path PCA); each tile's camera building points -> one box (extent p3..p97, >= 8 m deep)
        cv = np.cov((SC.cams[:, :2] - SC.cams[:, :2].mean(0)).T); w_, V_ = np.linalg.eigh(cv); U0 = V_[:, 1]; N0 = np.array([-U0[1], U0[0]])
        kin = ~shapely.contains_xy(excl, Xf[:, 0], Xf[:, 1]) if not excl.is_empty else np.ones(len(Xf), bool); Xf = Xf[kin]
        tu = np.floor((Xf[:, :2] @ U0) / FAR_T).astype(int); tn = np.floor((Xf[:, :2] @ N0) / FAR_T).astype(int)
        tiles = {}
        for i_, key_ in enumerate(zip(tu, tn)): tiles.setdefault(key_, []).append(i_)
        log['far_tiles'] = len(tiles)
        for key_, ii in sorted(tiles.items()):
            C = Xf[ii]
            if len(C) < FAR_NMIN: log.setdefault('far_skip', []).append('npts'); continue
            u, n = U0, N0; pu = C[:, :2] @ u; pn = C[:, :2] @ n
            ur = (float(np.percentile(pu, 3)), float(np.percentile(pu, 97))); nr = (float(np.percentile(pn, 3)), float(np.percentile(pn, 97)))
            if ur[1] - ur[0] < 6.0: m_ = 0.5 * (ur[0] + ur[1]); ur = (m_ - 3.0, m_ + 3.0)
            hull = L7.rect(u, n, ur, nr); side = L7.away_side(SC, hull, n)
            if nr[1] - nr[0] < D_MIN: nr = (nr[0], nr[0] + D_MIN) if side > 0 else (nr[1] - D_MIN, nr[1])
            fit = None
            for ss in (side, -side):
                fit = MH.fit_rect(u, n, ur, nr, ss, forb_far(), 4.5)
                if fit is not None: break
            if fit is None: log.setdefault('far_skip', []).append('noroom'); continue
            R = L7.rect(u, n, *fit)
            zb = zbase(R); zc = float(np.percentile(C[:, 2], 2)) - 0.5
            gnear = GG(np.asarray(R.exterior.coords)[:-1]); gn = float(np.min(gnear)) - 0.3 if gnear is not None and len(gnear) else None
            zb = min([z for z in (zb, zc, gn) if z is not None])               # far box never floats (registry D08)
            top = float(np.percentile(C[:, 2], 90))
            if top - zb < 3.0: log.setdefault('far_skip', []).append(f'low{top - zb:.1f}'); continue
            oid = f'bldrb_far{nf}'
            ent = BV.block_entity(oid, [(u, fit[0], fit[1], zb, top)], 'far', dict(rule='far vista: camera building-seg + depth points (2 m cells), one box per cluster',
                                                                                  n=int(len(C)), dist_path=round(float(hull.distance(path)), 1)))
            ent['provenance']['src'] = 'm_bldrebuild_ds far'; new.append(ent); placed.append(R); nf += 1
        log['n_far'] = nf

    # ---------------- resid (T13, spec item 2): every LiDAR facade run left unexplained -> one block from that run
    def resid_runs():
        if not len(SP.Xb): return []
        X = SP.Xb[dd <= RUN_DMAX]
        if placed:
            PB = unary_union([b.buffer(1.5) for b in placed]); X = X[~shapely.contains_xy(PB, X[:, 0], X[:, 1])]
        rr = []
        for C0 in clusters(X, 1.0, 3, 6, Polygon()): rr += line_runs(C0)
        out = []
        for C in rr:
            hull = shapely.MultiPoint([tuple(p) for p in C[:, :2]]).convex_hull
            if hull.geom_type != 'Polygon': hull = hull.buffer(0.5)
            g0 = GR.z(*hull.representative_point().coords[0]); g0 = g0 if g0 is not None else float(np.percentile(C[:, 2], 2)) - 3.0
            C = C[C[:, 2] >= g0 + 2.5]
            if len(C) < 25: continue
            out.append((C, hull, g0))
        return out
    if ('run' in steps or 'far' in steps) and 'resid' in steps:
        R0 = resid_runs(); log['resid_before'] = len(R0); log['resid_before_m'] = round(sum(float(np.ptp(c[:, :2] @ np.linalg.eigh(np.cov((c[:, :2] - c[:, :2].mean(0)).T))[1][:, 1])) for c, _, _ in R0), 1)
        nrf = 0
        for C, hull, g0 in R0:
            rec = dict(c=[round(float(v), 1) for v in hull.centroid.coords[0]], n=int(len(C)))
            nv = len(SP.v(hull.buffer(0.7), g0 + 2.5, C[:, 2].max() + 0.5)); vf = nv / max(nv + len(C), 1)
            ncb = int((shapely.contains_xy(hull.buffer(1.5), CB[:, 0], CB[:, 1]) & (CB[:, 2] >= g0 + 2.5)).sum()) if CB is not None and len(CB) else 0
            ncv = int((shapely.contains_xy(hull.buffer(1.5), CV[:, 0], CV[:, 1]) & (CV[:, 2] >= g0 + 2.5)).sum()) if CV is not None and len(CV) else 0
            rec.update(vf=round(vf, 2), cam_b=ncb, cam_v=ncv)
            cam_agree = ncb >= RF_CAMN and ncb >= CAM_SHARE * (ncb + ncv)
            if (vf >= VEG_MAX and not (ncb >= CAM_NB and cam_agree)) or not cam_agree:     # tree rows never become walls
                rec['why'] = 'veg' if vf >= VEG_MAX else 'cam'; log.setdefault('resid_skip', []).append(rec); continue
            ctr = C[:, :2].mean(0); w, V = np.linalg.eigh(np.cov((C[:, :2] - ctr).T)); u = V[:, 1]; n = np.array([-u[1], u[0]])
            pu = C[:, :2] @ u; pn = C[:, :2] @ n; ur = (float(np.percentile(pu, 2)), float(np.percentile(pu, 98)))
            if ur[1] - ur[0] < 5.0: rec['why'] = 'short'; log.setdefault('resid_skip', []).append(rec); continue
            side = L7.away_side(SC, hull, n)
            f = float(np.percentile(pn, 5 if side > 0 else 95)); b = float(np.percentile(pn, 95 if side > 0 else 5))
            nr = (f, max(b, f + D_MIN)) if side > 0 else (min(b, f - D_MIN), f)
            Rr = L7.rect(u, n, ur, nr); fl = LineString([tuple(u * ur[0] + n * f), tuple(u * ur[1] + n * f)])
            _FH = FORB_HARD_LOW if (ZGS and float(np.percentile(C[:, 2], 95) - np.percentile(C[:, 2], 5)) < 3.0) else FORB_HARD
            fn = (unary_union([_FH] + [b.buffer(0.3) for b in placed]) if placed else _FH) if RF_SOFT else forb_now(); pcs = [q for q in pieces(opened(Rr.difference(fn)), 25.0) if q.distance(fl) <= 2.0]
            ovr = False
            if not pcs and RF_OVR and len(C) >= 150 and ncb >= CAM_NB:
                # observed wall overrides the road masks: dense camera-agreed building returns that reach down to the ground floor
                # (a standing facade, not an overhang / gantry); still never in official lane bands, the camera path + PATH_CLEAR, or placed blocks
                nlow = len(SP.b(hull.buffer(0.5), g0 + 0.3, g0 + 3.0))
                if nlow >= 20:
                    fo = unary_union([_hs['lanes'], COMPS['path'], _hs['solids'], COMPS['dyn_crown']] + [b.buffer(0.3) for b in placed])
                    pcs = [q for q in pieces(opened(Rr.difference(fo)), 25.0) if q.distance(fl) <= 2.0]; ovr = bool(pcs)
                rec['nlow'] = nlow
            thin = False
            if not pcs and THINW and ncb >= RF_CAMN and float(np.percentile(C[:, 2], 95)) - g0 >= 3.0:
                # T22 thin-wall fallback (spec idea 2, gold has single road-facing wall blocks): a single slab right behind the observed
                # facade line, 4 / 2.5 / 1.5 m deep away from the road, off the hard masks; one run -> at most one slab (no staggered stacks)
                for dth in (4.0, 2.5, 1.5):
                    nr2 = (f, f + dth) if side > 0 else (f - dth, f)
                    R2 = L7.rect(u, n, ur, nr2)
                    q2 = [q for q in pieces(R2.difference(fn).buffer(0), 6.0) if q.distance(fl) <= 1.0]
                    q2 = [q for q in q2 if max(L7.axes(q)[2][1] - L7.axes(q)[2][0], L7.axes(q)[3][1] - L7.axes(q)[3][0]) >= 5.0]
                    if q2:
                        pcs = [max(q2, key=lambda g_: g_.area)]; thin = True; rec['thin'] = dth; break
            if not pcs:
                _all = pieces(opened(Rr.difference(fn)), 1.0); rec['pc'] = [round(float(q.area), 1) for q in _all][:4]; rec['pd'] = [round(float(q.distance(fl)), 1) for q in _all][:4]; rec['side'] = int(side); rec['nr'] = [round(nr[0], 1), round(nr[1], 1)]
                rec['why'] = 'forb'; rec['cover'] = {k_: round(fl.intersection(g_).length / max(fl.length, 1e-6), 2) for k_, g_ in COMPS.items() if not g_.is_empty and fl.intersects(g_)}
                log.setdefault('resid_skip', []).append(rec); continue
            top = float(np.percentile(C[:, 2], 95))
            _pc = []
            for q in pcs:
                _u, _n, _ur, _nr = L7.axes(q); wq = min(_ur[1] - _ur[0], _nr[1] - _nr[0])
                if thin or wq >= max(6.0, 0.3 * (top - g0)): _pc.append(q)
                else: log.setdefault('resid_thin', []).append(dict(c=rec['c'], w=round(float(wq), 1), h=round(float(top - g0), 1)))
            pcs = _pc
            for q in pcs:
                q = q.simplify(0.3, preserve_topology=True); zb = zbase(q); zb = zb if zb is not None else g0 - 0.1
                oid = f'bldrb_rf{nrf}' + ('o' if ovr else '') + ('t' if thin else '')
                new.append(poly_entity(oid, q, zb, max(top, zb + 3.0), 'resid', dict(rule='unexplained LiDAR facade run -> block (run plane + extent, >= 8 m deep away from road, top p95)',
                                                                                    n=int(len(C)), veg_share=round(vf, 2), cam_b=ncb, cam_v=ncv)))
                placed.append(q); nrf += 1
        log['n_resid'] = nrf
        R1 = resid_runs(); log['resid_after'] = len(R1)

    # ---------------- arcade / portico (gold 0016 far_corner_portico): ground floor open toward the street
    if 'arcade' in steps:
        add = []
        for o in new:
            if 'poly' not in o or not o['id'].startswith(('bldrb_fp', 'bldrb_run', 'bldrb_rf')): continue
            pc = Polygon(np.asarray(o['poly'])[:, :2]).buffer(0); zb = o['poly'][0][2]; top = zb + o['height']
            if pc.distance(path) > ARC_DMAX or top - zb < 10.0:
                if pc.distance(path) <= ARC_DMAX: log.setdefault('arcade_low', []).append(o['id'])
                continue      # multi-storey street buildings only
            xy = np.asarray(pc.exterior.coords); segs = [LineString([xy[i], xy[i + 1]]) for i in range(len(xy) - 1)]
            dmin = min(sg.distance(path) for sg in segs)
            # T14: every street-facing edge (>= 4 m, <= ARC_DMAX from the path; not only the nearest one: gold 0016 portico is on the far corner)
            fr = sorted([sg for sg in segs if sg.distance(path) <= ARC_DMAX and sg.length >= 4.0], key=lambda q: q.distance(path))[:6]
            best = None
            for sg in fr:
                a_, b_ = np.asarray(sg.coords); u = (b_ - a_) / sg.length; n = np.array([-u[1], u[0]])
                if (np.asarray(pc.centroid.coords[0]) - a_) @ n < 0: n = -n                       # n points into the building
                strip = pc.intersection(L7.rect(u, n, (a_ @ u, b_ @ u), (a_ @ n, a_ @ n + ARC_D)))
                if strip.area < 10: continue
                lo_i = P.inside(strip, zb + 0.5, zb + 3.0); lo_n = int(P.st[lo_i].sum()) if len(lo_i) else 0
                hi_i = P.inside(strip, zb + 4.5, zb + 12.0); hi_n = int(P.st[hi_i].sum()) if len(hi_i) else 0
                back = pc.intersection(L7.rect(u, n, (a_ @ u, b_ @ u), (a_ @ n + ARC_D, a_ @ n + ARC_D + 3.0)))
                bk_i = P.inside(back, zb + 0.5, zb + 3.0); bk_n = int(P.st[bk_i].sum()) if len(bk_i) else 0
                ok = hi_n >= ARC_HI and lo_n <= ARC_LO * hi_n and bk_n >= 10      # upper facade in the strip, open ground floor, wall behind
                log.setdefault('arcade_rej' if not ok else 'arcade_ok_edge', []).append(dict(id=o['id'], lo=lo_n, hi=hi_n, back=bk_n, d=round(sg.distance(path), 1), L=round(sg.length, 1)))
                if ok and (best is None or hi_n > best[0]): best = (hi_n, a_, b_, u, n, strip, hi_i, lo_n, bk_n)
            if best is None: continue
            hi_n, a_, b_, u, n, strip, hi_i, lo_n, bk_n = best
            # T19: the portico spans only the open stretch of the edge: 1 m bins along the edge, upper-facade returns present and ground-floor
            # returns sparse (lo <= ARC_LO * hi), gaps of 1 bin bridged; longest stretch 6 .. ARC_LMAX m (gold portico 11 m; no 48 m canopy slabs)
            su0 = (min(a_ @ u, b_ @ u), max(a_ @ u, b_ @ u)); nb_ = max(1, int((su0[1] - su0[0]) // 1.0)); eb = np.linspace(su0[0], su0[1], nb_ + 1)
            Xh = P.X[hi_i][P.st[hi_i]] @ np.r_[u, 0]; lo_i = P.inside(strip, zb + 0.5, zb + 3.0); Xl = P.X[lo_i][P.st[lo_i]] @ np.r_[u, 0] if lo_i.any() else np.zeros(0)
            hh = np.histogram(Xh, eb)[0]; ll = np.histogram(Xl, eb)[0]; op = (hh >= 3) & (ll <= ARC_LO * np.maximum(hh, 1))
            for i_ in range(1, len(op) - 1):
                if not op[i_] and op[i_ - 1] and op[i_ + 1]: op[i_] = True
            bestw = None; i_ = 0
            while i_ < len(op):
                if op[i_]:
                    j_ = i_
                    while j_ + 1 < len(op) and op[j_ + 1]: j_ += 1
                    if bestw is None or j_ - i_ > bestw[1] - bestw[0]: bestw = (i_, j_)
                    i_ = j_ + 1
                else: i_ += 1
            if bestw is None or eb[bestw[1] + 1] - eb[bestw[0]] < 6.0:
                log.setdefault('arcade_rej', []).append(dict(id=o['id'], why='no open stretch >= 6 m')); continue
            w0, w1 = eb[bestw[0]], eb[bestw[1] + 1]
            if w1 - w0 > ARC_LMAX: cm = 0.5 * (w0 + w1); w0, w1 = cm - ARC_LMAX / 2, cm + ARC_LMAX / 2
            strip = strip.intersection(L7.rect(u, n, (w0, w1), (a_ @ n - 1.0, a_ @ n + ARC_D + 1.0)))
            if strip.is_empty or strip.area < 10: continue
            a_ = u * w0 + n * (a_ @ n); b_ = u * w1 + n * (a_ @ n)
            rest = opened(pc.difference(strip.buffer(0.05)))
            pcs = pieces(rest)
            if not pcs: continue
            pc2 = max(pcs, key=lambda q: q.area)
            hz = P.X[hi_i][P.st[hi_i]][:, 2] - zb; ah = float(np.clip(np.percentile(hz, 3), 3.5, 5.0))
            o['poly'] = [[round(float(x), 4), round(float(y), 4), round(float(zb), 4)] for x, y in np.asarray(pc2.exterior.coords)[:-1]]
            o['provenance']['arcade'] = dict(setback_m=ARC_D, arcade_h=round(ah, 2), lo=lo_n, hi=hi_n, back=bk_n)
            su = [a_ @ u, b_ @ u]; c2 = u * (0.5 * (su[0] + su[1])) + n * (a_ @ n + ARC_D / 2); L_ = su[1] - su[0]
            ya = math.atan2(u[1], u[0]); ca, sa = math.cos(ya), math.sin(ya); R3 = [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]]
            parts = [dict(shape='box', center=[round(float(c2[0]), 4), round(float(c2[1]), 4), round(zb + ah + 0.075, 4)], size=[round(L_, 4), ARC_D, 0.15], R=R3)]
            npost = max(2, int(round(L_ / 3.5)) + 1)
            for t in np.linspace(su[0] + 0.3, su[1] - 0.3, npost):
                q = u * t + n * (a_ @ n + 0.3)
                parts.append(dict(shape='cyl', center=[round(float(q[0]), 4), round(float(q[1]), 4), round(zb + ah / 2, 4)], size=[0.22, 0.22, round(ah, 4)], R=[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]))
            ob = BV.block_entity_obb(u, n, tuple(su), (a_ @ n, a_ @ n + ARC_D), zb, zb + ah + 0.15)
            add.append(dict(id=o['id'] + '_portico', category='canopy', kind='static', boxes=[dict(frame=-1, **ob)], parts=parts,
                            provenance=dict(src='m_bldrebuild_ds arcade', rule='sensor facade only above the ground floor in the street strip, wall behind: setback + portico (gold portico template)')))
            log.setdefault('arcade', []).append(dict(id=o['id'], lo=lo_n, hi=hi_n, back=bk_n, h=round(ah, 2)))
        new += add

    # ---------------- roof: gable from sensor roof returns (residential)
    if 'roof' in steps:
        roofs = []
        for o in new:
            if o['id'].startswith('bldrb_far') or o['category'] != 'building': continue
            if 'poly' in o:
                pc = Polygon(np.asarray(o['poly'])[:, :2]); zb = o['poly'][0][2]; top = zb + o['height']
                u, n, ur, nr = L7.axes(pc)
                if pc.area < 0.85 * (ur[1] - ur[0]) * (nr[1] - nr[0]): continue
            else:
                p = o['parts'][0]; c = np.asarray(p['center']); s = np.asarray(p['size']); Rm = np.asarray(p['R'])
                u = Rm[:2, 0]; n = np.array([-u[1], u[0]]); cu = c[:2] @ u; cn = c[:2] @ n
                ur = (cu - s[0] / 2, cu + s[0] / 2); nr = (cn - s[1] / 2, cn + s[1] / 2); zb = c[2] - s[2] / 2; top = c[2] + s[2] / 2
            if top - zb > ROOF_HMAX or nr[1] - nr[0] < 5.0: continue
            w1 = {}; gt = gable_test(SP, u, n, ur, nr, zb, top, w1); w2 = {}
            if gt is None and nr[1] - nr[0] >= 5.0 and ur[1] - ur[0] >= 5.0:          # T14: ridge across the long axis (gable on the short side)
                u2, n2, ur2, nr2 = n, -u, nr, (-ur[1], -ur[0]); w3 = {}
                gt = gable_test(SP, u2, n2, ur2, nr2, zb, top, w3)
                if gt is not None: u, n, ur, nr = u2, n2, ur2, nr2; w1['swap'] = True
            if gt is None and os.environ.get('RB_ROOFST', '1') == '1':      # roof returns are often not camera-labelled building: all LiDAR structure returns
                gt = gable_test(lambda R_, z0_, z1_: P.X[P.inside(R_, z0_, z1_)][P.st[P.inside(R_, z0_, z1_)]] if P.inside(R_, z0_, z1_).any() else np.zeros((0, 3)), u, n, ur, nr, zb, top, w2)
            if gt is None and os.environ.get('RB_ROOFHALF', '1') == '1':
                for (uu, nn, uur, nnr) in ((u, n, ur, nr), (n, -u, nr, (-ur[1], -ur[0]))):
                    if nnr[1] - nnr[0] < 5.0: continue
                    e0 = LineString([tuple(uu * uur[0] + nn * nnr[0]), tuple(uu * uur[1] + nn * nnr[0])]); e1 = LineString([tuple(uu * uur[0] + nn * nnr[1]), tuple(uu * uur[1] + nn * nnr[1])])
                    gt = gable_half(SP, uu, nn, uur, nnr, zb, top, e0.distance(path) <= e1.distance(path), w2)
                    if gt is not None: u, n, ur, nr = uu, nn, uur, nnr; w1['half'] = True; break
            if gt is None: log.setdefault('roof_rej', []).append(dict(id=o['id'], sem=w1, st=w2)); continue
            eave, ridge = gt
            if 'poly' in o: o['height'] = round(eave - zb, 4)
            else:
                for p in o['parts'] + o['boxes']:
                    p['center'][2] = round(0.5 * (zb + eave), 4); p['size'][2] = round(eave - zb, 4)
            roofs += roof_planes(o['id'], u, n, ur, nr, eave, ridge)
            log.setdefault('roof', []).append(dict(id=o['id'], eave=round(eave - zb, 2), ridge=round(ridge - zb, 2)))
        new += roofs

    # ---------------- orphan raised facade details of dropped buildings
    nbf = []
    for o in new:
        for p in G.prims_of(o, static_only=False):
            try: nbf.append((G.footprint(p).buffer(0.1), G.prim_zrange(p)[1]))
            except Exception: pass
    if drop:
        oldfp = unary_union([E[i]['fp'] for i in drop]).buffer(1.0)
        for _ in range(3):
            n0 = len(drop)
            for j, o in enumerate(S['objects']):
                if j in drop or j in E or G.is_flat_poly(o) or str(o.get('kind', '')).lower() in ('dynamic', 'human'): continue
                c = cat(o); oid = str(o.get('id', ''))
                if not (c in ('other_object', 'panel', 'window', 'sign', 'facade detail', 'awning') or oid.startswith('panel')): continue
                ps = G.prims_of(o, static_only=False)
                if not ps: continue
                try: fo = unary_union([G.footprint(p) for p in ps]); zb = min(G.prim_zrange(p)[0] for p in ps)
                except Exception: continue
                gl = GR.z(fo.centroid.x, fo.centroid.y); gl = zb if gl is None else gl
                if fo.intersects(oldfp) and not any(fo.intersects(f) and zt >= zb for f, zt in nbf) and zb - gl > 0.5:
                    drop.add(j); log.setdefault('orphan_drop', []).append(oid); oldfp = oldfp.union(fo.buffer(0.3))
            if len(drop) == n0: break
    if placed:
        PU = unary_union([b.buffer(-0.2) for b in placed])
        for i in shrubs:
            try:
                fo = unary_union([G.footprint(p) for p in G.prims_of(S['objects'][i], static_only=False)])
                if fo.area > 0 and fo.intersection(PU).area >= 0.5 * fo.area: drop.add(i); log.setdefault('shrub_in_bld_drop', []).append(str(S['objects'][i].get('id')))
            except Exception: pass
    S['objects'] = [o for i, o in enumerate(S['objects']) if i not in drop] + new
    if drop and 'nogfill' not in steps:
        S = MH.gfill(S0, S, key, pre, unary_union([E[i]['fp'] for i in drop if i in E]), log)
    if drop and 'nogfill' not in steps:
        S, lg_sc = R18.ground_selfcheck(S, key, lambda i: str(i).startswith('bld2_gfill'))
        log['ground_selfcheck'] = lg_sc
    # poly prisms -> upright box parts (renderer draws window bands on poly buildings: registry D14 hband); strip decomposition
    # along the footprint's long axis, one entity, common base and flat common top (no stepped roof)
    objs = []
    for o in S['objects']:
        if str(o.get('id', '')).startswith('bldrb_') and o.get('category') == 'building' and 'poly' in o:
            e_ = poly_to_boxes(o)
            if e_ is not None: objs.append(e_)
            else: log.setdefault('box_drop', []).append(o['id'])
        else: objs.append(o)
    if 'noclip' not in steps:
        objs2 = []
        for o in objs:
            if str(o.get('id', '')).startswith('bldrb_') and o.get('category') == 'building' and o.get('parts'):
                _oid = str(o['id']); M_ = DRV_OVR if (_oid.startswith('bldrb_rf') and _oid.endswith('o')) else (DRV_HARD if (RF_SOFT and _oid.startswith('bldrb_rf')) else DRV)
                o = clip_entity(o, M_.buffer(CLIP_BUF), log)
                if o is None: continue
            objs2.append(o)
        objs = objs2
    S['objects'] = objs
    log['n_drop'] = len(drop); log['n_new'] = len(new); log['changed'] = True
    json.dump(S, open(f'{a.out}/scene.json', 'w'))
    json.dump(log, open(f'{a.out}/rb_log.json', 'w'), indent=1, default=float)
    print('m_bldrebuild_ds', key, 'drop', len(drop), 'new', len(new), {k: log.get(k) for k in ('n_fp', 'n_run', 'n_far')}, 'roofs', len(log.get('roof', [])))


if __name__ == '__main__':
    main()
