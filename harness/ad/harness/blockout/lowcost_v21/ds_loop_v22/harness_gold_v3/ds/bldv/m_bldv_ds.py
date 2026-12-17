#!/usr/bin/env python
"""m_bldv_ds (G17-bldv): building VOLUME lane, two user classes.  General rules only (no scene ids, never reads gold scenes;
DS input boundary active).  Reuses the gold W7 evidence helpers (w7lib: forbidden zone, OSM / Overture footprints, LiDAR depth,
neighbour depth, LiDAR free-space carving) as code.
  C6  facade-sheet buildings: building entities (and walls > 6 m) whose every footprint component is < 1.5 m wide and > 2 m tall.
      detector: sheet with no closed building volume behind it (2 m strip on the side away from the sensor path) / building or wall
      whose base is > 0.3 m above the scene ground (floating) / adjacent sheets of one street front (parallel < 15 deg, offset < 2 m,
      along-gap 0.05..6 m) that do not touch.
      fix: sheets grouped into street fronts (union-find, same rule as the detector); per front one axis (length-weighted, snapped to the
      LiDAR facade principal direction when within 10 deg); the front becomes ONE building entity of upright box parts on that axis (one part per member, its own top): along-axis
      intervals made disjoint and gaps <= 6 m closed at the midpoint (a member without room for a body stays as it was), depth from evidence (Overture / OSM footprint > LiDAR side faces /
      roof run > a DS building block right behind (extend to touch it) > neighbour median > fixed default 10 m, provenance conf=low),
      carved by LiDAR free space, shrunk out of the forbidden zone (drivable + 0.3 m, LiDAR road / crosswalk cells + 0.8 m, ego corridor, dynamic boxes and GT tracks,
      every other solid), at least max(3 m, H / 3.8) when room allows; flat base on the scene ground, top kept.
      floating building / sheet not rebuilt, lifted <= 3 m -> base dropped to the ground (lowest upright parts / poly base extended down).
  C6b broken / interpenetrating buildings: building entities overlapping (intersection > max(1 m2, 10 % of the smaller footprint)) /
      yaw > 10 deg off the LiDAR facade principal direction (>= 60 structure returns around it) / tilted or sloped parts.
      fix: per overlap cluster (or single flagged entity) one closed block on the LiDAR (else the largest member's) axis: the oriented
      bounding rectangle of the union when it fills >= 70 % of it, else <= 4 covering strips of the rasterised union (0.5 m, span tol 4 m); shrunk out of the
      forbidden zone, must still cover >= 97 % of the old union; highest member top, flat base on the ground.
  Self-check: rebuilt parts must not fail check_all THIN / SLABWALL; m_ground_edge GROUND_HOLE / BAY must not grow (nearest rebuilt
      entity restored, <= 6 passes).
  SHEET-lane railings ('railing', ids ending ~rail) and everything that is not a building / tall wall are never touched.
  CLI: python m_bldv_ds.py --in scene.json --out OUTDIR --key K --steps c6,c6b[,nodef]   |   --detect-only (counts json to stdout)"""
import os
if __name__ == '__main__':
    import sys as _s
    _s.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _b
    _b.activate()
import argparse, json, math, os, sys
import numpy as np
MOD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, MOD)
sys.path.insert(1, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'))
import w2lib as W
import w7lib as L7
from w2lib import G
import m_slab_thin as MS
import m_ground_rebuild_ds as RB
import shapely
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely.strtree import STRtree
from scipy.spatial import cKDTree

SHEET_W, SHEET_H, WALL_BLD_H = 1.5, 2.0, 6.0
ANG, OFF, GAP, TOUCH = 15.0, 2.0, 6.0, 0.05
FLOAT, SHORT = 0.3, 4.0
DEF_D, MIN_D, D_MAX, HW = 10.0, 3.0, 25.0, 3.8
OV_A, OV_R, YAW_T, YAW_N = 1.0, 0.10, 10.0, 60
FILL = 0.70
LAND_MAX = 3.0
ROAD_X = 1.5          # extra margin on the DS drivable polygons (+0.3 m in w7lib) for inferred volume
WALL_LIKE_H = 6.0     # sheets <= 6 m tall need measured depth evidence (no neighbour / default depth): they may be walls (D05 / D06 rule)


def cat(o): return str(o.get('category', '')).lower()
def is_rail(o): return cat(o) == 'railing' or str(o.get('id', '')).endswith('~rail')


def comps(o):
    try:
        cs, _ = L7.components(o)
        return cs
    except Exception:
        return []


def bld_like(o):
    if is_rail(o) or G.is_flat_poly(o) or str(o.get('kind', '')).lower() in ('dynamic', 'human'):
        return False
    return cat(o) in G.BLD_CATS or cat(o) == 'wall'


def zr(o):
    ps = G.prims_of(o, static_only=False)
    if not ps: return None
    z = [G.prim_zrange(p) for p in ps]
    return min(a for a, _ in z), max(b for _, b in z)


class Ground:
    """scene ground surface (renderer triangulation of the ground caps), LiDAR ground as fallback"""
    def __init__(self, S, Ld):
        GB = {'road', 'sidewalk', 'terrain', 'curb', 'parking', 'ground', 'walkway', 'crosswalk', 'grass', 'drivable_area', 'lane'}
        self.caps = [(np.asarray(o['poly'], float), Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0)) for o in S['objects']
                     if o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and cat(o) in GB and len(o['poly']) >= 3]
        self.caps = [c for c in self.caps if not c[1].is_empty]
        self.tree = STRtree([c[1] for c in self.caps]) if self.caps else None; self.zf = {}; self.Ld = Ld

    def z(self, x, y):
        best = -np.inf
        if self.tree is not None:
            p = Point(x, y)
            for j in self.tree.query(p):
                if self.caps[j][1].contains(p):
                    if j not in self.zf: self.zf[j] = RB.zfun_orig(self.caps[j][0])
                    v = float(self.zf[j](np.array([[x, y]]))[0])
                    if np.isfinite(v): best = max(best, v)
        if np.isfinite(best): return best
        return self.Ld.ground_z([x, y], r=3.0)

    def under(self, fp):
        pts = list(np.asarray(fp.exterior.coords)[:-1]) if fp.geom_type == 'Polygon' else []
        pts.append(np.asarray(fp.representative_point().coords[0]))
        zs = [self.z(*p[:2]) for p in pts]; zs = [v for v in zs if v is not None]
        return (min(zs), float(np.median(zs))) if zs else (None, None)


def lidar_dir(Ld, fp, buf=2.0):
    """facade principal direction (rad, mod 90 deg) of the structure returns around fp: local PCA lines, histogram mod 90"""
    if not Ld.ok or Ld.ks is None: return None, 0
    c = fp.centroid; x0, y0, x1, y1 = fp.bounds
    idx = Ld.ks.query_ball_point([c.x, c.y], 0.5 * math.hypot(x1 - x0, y1 - y0) + buf)
    if len(idx) < YAW_N: return None, len(idx)
    X = Ld.Xs[idx][:, :2]; reg = fp.buffer(buf)
    X = X[shapely.contains_xy(reg, X[:, 0], X[:, 1])]
    if len(X) < YAW_N: return None, len(X)
    if len(X) > 4000: X = X[np.random.default_rng(0).choice(len(X), 4000, replace=False)]
    kd = cKDTree(X); _, nb = kd.query(X, k=min(12, len(X)))
    ang = []
    for r in nb:
        Q = X[r] - X[r].mean(0); w, v = np.linalg.eigh(Q.T @ Q)
        if w[1] > 1e-6 and w[0] / w[1] < 0.05:
            ang.append(math.atan2(v[1, 1], v[0, 1]) % (math.pi / 2))
    if len(ang) < 30: return None, len(X)
    h, e = np.histogram(ang, bins=90, range=(0, math.pi / 2)); hs = h + np.roll(h, 1) + np.roll(h, -1)
    k = int(np.argmax(hs)); return float((e[k] + e[k + 1]) / 2), len(ang)


def adiff(a, b, per=math.pi / 2):
    d = abs(a - b) % per; return math.degrees(min(d, per - d))


def obb_yaw(fp):
    u, n, ur, nr = L7.axes(fp); return math.atan2(u[1], u[0]) % (math.pi / 2)


def tilted(o):
    for p in (o.get('parts') or []) + ([] if o.get('parts') else [b for b in (o.get('boxes') or []) if b.get('frame', -1) in (-1, None)]):
        if p.get('R') and abs(np.asarray(p['R'], float)[2, 2]) < 0.98 and max(p['size']) >= 2.0: return True
    if o.get('poly') and len(o['poly']) >= 3 and float(o.get('height') or 0) >= 0.3:
        P = np.asarray(o['poly'], float)
        if P.shape[1] > 2 and np.ptp(P[:, :2], 0).max() >= 2.0 and np.ptp(P[:, 2]) > max(0.5, math.tan(math.radians(5)) * np.ptp(P[:, :2], 0).max()): return True
    return False


# ------------------------------------------------------------------ analysis shared by detect / fix
def analyse(S, key):
    Ld = W.Lidar(key); GR = Ground(S, Ld); SC = L7.Scene(S, key); SC.lroad = lidar_road(key); SC.camx = ext_corridor(SC); SC.road_x = SC.road.buffer(ROAD_X)
    from shapely.geometry import LineString
    SC.path = LineString(SC.cams[:, :2]) if len(SC.cams) >= 2 else None
    SC.lveg = lidar_road(key, nmin=5, classes=('vegetation',))    # LiDAR crowns / hedges: no new building volume there
    wk = [Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0) for o in S['objects'] if G.is_flat_poly(o) and cat(o) in ('sidewalk', 'curb', 'walkway') and len(o['poly']) >= 3]
    SC.walk = unary_union([w for w in wk if not w.is_empty]) if wk else Polygon()
    vg = []
    for o in S['objects']:
        if any(t in cat(o) for t in L7.VEG) and not G.is_flat_poly(o):
            for p in G.prims_of(o, static_only=False):
                try: vg.append(G.footprint(p).buffer(0))
                except Exception: pass
    SC.veg = unary_union(vg) if vg else Polygon()
    E = {}
    for i, o in enumerate(S['objects']):
        if not bld_like(o): continue
        cs = comps(o); z = zr(o)
        if not cs or z is None: continue
        fp = unary_union([c['C'] for c in cs]).buffer(0)
        H = z[1] - z[0]
        if cat(o) == 'wall' and H <= WALL_BLD_H:
            wall_low = True
        else:
            wall_low = False
        sheet = all(c['W_in'] < SHEET_W for c in cs) and H > SHEET_H and not wall_low
        gmin, gmed = GR.under(fp)
        E[i] = dict(i=i, id=str(o.get('id')), fp=fp, z0=z[0], z1=z[1], H=H, sheet=sheet, wall_low=wall_low,
                    lift=None if gmed is None else z[0] - gmed, gmin=gmin, gmed=gmed)
    return Ld, GR, SC, E


def sheet_axes(fp):
    u, n, ur, nr = L7.axes(fp); return u, n, ur, nr


def fronts(SC, E):
    """union-find of sheets into street fronts; returns list of member index lists and the pairwise 'gap' hits"""
    sh = [i for i, e in E.items() if e['sheet']]
    ax = {i: sheet_axes(E[i]['fp']) for i in sh}
    par = {i: i for i in sh}
    def f(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    gaps = []
    side = {i: L7.away_side(SC, E[i]['fp'], ax[i][1]) * np.sign(1) for i in sh}
    for a_ in range(len(sh)):
        i = sh[a_]; ui, ni, uri, nri = ax[i]
        for j in sh[a_ + 1:]:
            uj, nj, urj, nrj = ax[j]
            if adiff(math.atan2(ui[1], ui[0]), math.atan2(uj[1], uj[0]), math.pi) > ANG: continue
            cj = np.asarray(E[j]['fp'].centroid.coords[0]); ci = np.asarray(E[i]['fp'].centroid.coords[0])
            off = abs((cj - ci) @ ni)
            if off > OFF: continue
            pj = np.asarray(E[j]['fp'].exterior.coords) @ ui if E[j]['fp'].geom_type == 'Polygon' else np.array([cj @ ui])
            gap = max(pj.min() - uri[1], uri[0] - pj.max(), 0.0)
            if gap > GAP: continue
            d = E[i]['fp'].distance(E[j]['fp'])
            if d > TOUCH: gaps.append((E[i]['id'], E[j]['id'], round(float(d), 2)))
            par[f(i)] = f(j)
    grp = {}
    for i in sh: grp.setdefault(f(i), []).append(i)
    return list(grp.values()), gaps


def behind_volume(SC, E, i):
    """a non-sheet building / tall wall footprint within 2 m behind the sheet (side away from the sensor path)"""
    e = E[i]; u, n, ur, nr = sheet_axes(e['fp']); s = L7.away_side(SC, e['fp'], n)
    strip = L7.rect(u, n, ur, (nr[1], nr[1] + 2.0)) if s > 0 else L7.rect(u, n, ur, (nr[0] - 2.0, nr[0]))
    for j, f in E.items():
        if j != i and not f['sheet'] and not f['wall_low'] and f['fp'].intersection(strip).area > 0.2: return j
    return None


def overlaps(E):
    ks = [i for i, e in E.items() if not e['wall_low']]
    T = STRtree([E[i]['fp'] for i in ks]) if ks else None; out = []
    for a_, i in enumerate(ks):
        for b_ in T.query(E[i]['fp']):
            j = ks[int(b_)]
            if j <= i: continue
            A = E[i]['fp'].intersection(E[j]['fp']).area
            if A > max(OV_A, OV_R * min(E[i]['fp'].area, E[j]['fp'].area)): out.append((i, j, round(A, 1)))
    return out


def detect(S, key, pre=None):
    Ld, GR, SC, E = pre or analyse(S, key)
    fr, gaps = fronts(SC, E)
    sheets_open = [E[i]['id'] for i, e in E.items() if e['sheet'] and behind_volume(SC, E, i) is None]
    flo = [E[i]['id'] for i, e in E.items() if e['lift'] is not None and e['lift'] > FLOAT]
    ov = overlaps(E)
    yaw = []; tl = []
    for i, e in E.items():
        if tilted(S['objects'][i]): tl.append(e['id'])
        if e['sheet'] or e['wall_low'] or e['fp'].area < 20: continue
        d, npt = lidar_dir(Ld, e['fp'])
        if d is not None and adiff(d, obb_yaw(e['fp'])) > YAW_T: yaw.append(e['id'])
    return dict(C6_sheet=len(sheets_open), C6_float=len(flo), C6_gap=len(gaps), C6=len(sheets_open) + len(flo) + len(gaps),
                C6b_overlap=len(ov), C6b_yaw=len(yaw), C6b_tilt=len(tl), C6b=len(ov) + len(yaw) + len(tl),
                n_bld=len(E), n_sheet=sum(e['sheet'] for e in E.values()), n_fronts=sum(1 for g in fr if len(g) > 1),
                ids=dict(sheet=sheets_open[:40], float=flo[:40], gap=gaps[:40], overlap=[(E[a]['id'], E[b]['id'], A) for a, b, A in ov][:40], yaw=yaw[:40], tilt=tl[:40]))


# ------------------------------------------------------------------ fix helpers
def block_entity(oid, boxes, src, extra):
    """one building entity of upright box parts (no 'bands': one closed block, the renderer draws no window stripes);
    boxes = [(u, ur, nr, z0, top)] in the entity's common axis frame"""
    parts = []; zb = min(b[3] for b in boxes)
    boxes = [(u_, ur_, nr_, zb, top_) for u_, ur_, nr_, _, top_ in boxes]     # one common flat base: every part grounded (SUP_PART)
    for u, ur, nr, z0, top in boxes:
        n = np.array([-u[1], u[0]]); c2 = u * (0.5 * (ur[0] + ur[1])) + n * (0.5 * (nr[0] + nr[1])); ya = math.atan2(u[1], u[0])
        ca, sa = math.cos(ya), math.sin(ya)
        parts.append(dict(shape='box', role='body', center=[round(float(c2[0]), 4), round(float(c2[1]), 4), round(float(0.5 * (z0 + top)), 4)],
                          size=[round(float(ur[1] - ur[0]), 4), round(float(nr[1] - nr[0]), 4), round(float(top - z0), 4)],
                          R=[[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]]))
    u = boxes[0][0]; n = np.array([-u[1], u[0]])
    U0 = min(b[1][0] for b in boxes); U1 = max(b[1][1] for b in boxes); N0 = min(b[2][0] for b in boxes); N1 = max(b[2][1] for b in boxes)
    Z0 = min(b[3] for b in boxes); Z1 = max(b[4] for b in boxes)
    ob = block_entity_obb(u, n, (U0, U1), (N0, N1), Z0, Z1)
    return dict(id=oid, category='building', kind='stuff', boxes=[dict(frame=-1, **ob)], parts=parts,
                provenance=dict(src='m_bldv_ds ' + src, geometry='inferred', **extra))


def block_entity_obb(u, n, ur, nr, z0, z1):
    c2 = u * (0.5 * (ur[0] + ur[1])) + n * (0.5 * (nr[0] + nr[1])); ya = math.atan2(u[1], u[0]); ca, sa = math.cos(ya), math.sin(ya)
    return dict(center=[round(float(c2[0]), 4), round(float(c2[1]), 4), round(float(0.5 * (z0 + z1)), 4)],
                size=[round(float(ur[1] - ur[0]), 4), round(float(nr[1] - nr[0]), 4), round(float(z1 - z0), 4)], R=[[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])


def base_z(GR, Ld, fp, fallback):
    """flat base just below every ground under the footprint: scene ground surface and LiDAR ground (p10 within 2 m), - 0.1 m"""
    zs = []
    gmin, _ = GR.under(fp)
    if gmin is not None: zs.append(gmin)
    pts = list(np.asarray(fp.exterior.coords)[:-1]) + [np.asarray(fp.centroid.coords[0])] if fp.geom_type == 'Polygon' else []
    for p in pts:
        v = Ld.ground_z(p[:2], r=2.0)
        if v is not None: zs.append(v)
    return (min(zs) - 0.1) if zs else None


def ext_corridor(SC, ext=250.0, hw=4.5):
    """the camera path extended 250 m beyond both ends (straight on the end headings) + 4.5 m: where a new block would sit 'in the road ahead'"""
    from shapely.geometry import LineString
    c = SC.cams[:, :2] if len(SC.cams) else np.zeros((0, 2))
    if len(c) < 2: return Polygon()
    segs = []
    for a, b in ((c[-2], c[-1]), (c[1], c[0])):
        d = b - a; L = np.linalg.norm(d)
        if L < 1e-3: continue
        segs.append(LineString([b, b + d / L * ext]).buffer(hw))
    return unary_union(segs) if segs else Polygon()


def lidar_road(key, cell=1.0, nmin=3, classes=('road', 'lane_marking', 'crosswalk')):
    """drivable surface seen by the static semantic LiDAR (road / lane-marking / crosswalk returns, 1 m cells >= 3 returns) + 0.3 m"""
    import cv2
    try:
        d = np.load(f'{W.STG}/{key}/materials/points_static_sem.npz'); cls = [str(x) for x in d['seg_classes']]
        m = np.isin(d['sem'], [i for i, c in enumerate(cls) if c in classes]); X = d['xyz'][m][:, :2].astype(float)
    except Exception:
        return Polygon()
    if len(X) < 10: return Polygon()
    lo = X.min(0) - 2; ij = ((X - lo) / cell).astype(int); n = ij.max(0) + 3
    g = np.zeros(n, np.int32); np.add.at(g, (ij[:, 0], ij[:, 1]), 1)
    M = (g >= nmin).astype(np.uint8)
    M = cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); out = []
    for c in cs:
        if len(c) < 3: continue
        rc = c.reshape(-1, 2).astype(float)
        gg = Polygon(np.c_[lo[0] + (rc[:, 1] + 0.5) * cell, lo[1] + (rc[:, 0] + 0.5) * cell]).buffer(0)
        if not gg.is_empty and gg.area >= 4: out.append(gg)
    return unary_union(out).buffer(0.5 * cell + 0.3) if out else Polygon()


def forb_of(SC, excl, env):
    parts = [SC.road_x.intersection(env), SC.camz.intersection(env), SC.dyn.intersection(env), SC.lroad.intersection(env), SC.walk.intersection(env), SC.camx.intersection(env), SC.veg.intersection(env), SC.lveg.intersection(env)]
    if SC._tree is not None:
        for j in SC._tree.query(env):
            i, g = SC._items[int(j)]
            if i not in excl: parts.append(g)
    parts = [p for p in parts if not p.is_empty]
    return unary_union(parts).buffer(0) if parts else Polygon()


def shrink_depth(u, n, ur, n0, side, d, forb, dmin=0.5, step=0.25):
    """largest depth <= d of the rectangle [ur] x [n0, n0 + side*d] (0.2 m end inset) outside forb"""
    def R(dd, ins=0.0):
        a, b = (n0, n0 + dd) if side > 0 else (n0 - dd, n0)
        return L7.rect(u, n, (ur[0] + ins, ur[1] - ins), (a, b))
    bad = lambda dd: forb is not None and not forb.is_empty and R(dd, 0.2).intersection(forb).area > 0.1
    if not bad(d): return d
    lo, hi = 0.0, d
    if bad(dmin): return 0.0
    while hi - lo > step:
        m = 0.5 * (lo + hi)
        (hi, lo) = (m, lo) if bad(m) else (hi, m)
    return lo


def side_sheet_depth(E, es_ids, u, n, ur, nfront, side, sheets):
    """DS perpendicular facade sheets (another front, 60..90 deg) starting within 1.5 m of this front near this interval: their reach
    along n behind the front = the building depth the DS itself saw from the side"""
    best = None
    for j in sheets:
        if j in es_ids: continue
        f = E[j]['fp']; uj, nj, urj, nrj = sheet_axes(f)
        if adiff(math.atan2(uj[1], uj[0]), math.atan2(u[1], u[0]), math.pi) < 60: continue
        P = np.asarray(f.exterior.coords)[:, :2] if f.geom_type == 'Polygon' else np.asarray(f.convex_hull.exterior.coords)[:, :2]
        pu, pn = P @ u, P @ n
        t = (pn - nfront) * side
        if t.min() > 1.5 or t.max() < 3.0: continue
        if pu.max() < ur[0] - 1.5 or pu.min() > ur[1] + 1.5: continue
        best = max(best or 0.0, float(t.max()))
    return best


def fix_c6(S, key, pre, log, use_def=True):
    Ld, GR, SC, E = pre
    fr, _ = fronts(SC, E)
    sheets = set(i for i, e in E.items() if e['sheet'])
    fr.sort(key=lambda g: -sum(sheet_axes(E[i]['fp'])[2][1] - sheet_axes(E[i]['fp'])[2][0] for i in g))
    new, drop, items, placed, absorbed = {}, set(), [], [], set()
    for g in fr:
        g = [i for i in g if i not in absorbed]
        if not g: continue
        es = [E[i] for i in g]
        U = []
        for e in es:
            u, n, ur, nr = sheet_axes(e['fp']); U.append((u, ur[1] - ur[0]))
        u0 = U[int(np.argmax([w for _, w in U]))][0]; us = sum((u if u @ u0 >= 0 else -u) * w for u, w in U); u = us / np.linalg.norm(us)
        Fu = unary_union([e['fp'] for e in es])
        ld, _ = lidar_dir(Ld, Fu)
        yu = math.atan2(u[1], u[0])
        if ld is not None and adiff(ld, yu) <= 10.0:
            k = round((yu - ld) / (math.pi / 2)); ya = ld + k * math.pi / 2; u = np.array([math.cos(ya), math.sin(ya)])
        n = np.array([-u[1], u[0]])
        side = int(np.sign(sum(L7.away_side(SC, e['fp'], n) * (sheet_axes(e['fp'])[2][1] - sheet_axes(e['fp'])[2][0]) for e in es)) or 1)
        rows = []
        for e in es:
            P = np.asarray(e['fp'].exterior.coords)[:, :2] if e['fp'].geom_type == 'Polygon' else np.asarray(e['fp'].convex_hull.exterior.coords)[:, :2]
            pu, pn = P @ u, P @ n
            rows.append([pu.min(), pu.max(), (pn.max() if side > 0 else pn.min()), (pn.min() if side > 0 else pn.max()), e])
        rows.sort(key=lambda r: r[0])
        for a, b in zip(rows[:-1], rows[1:]):
            m = 0.5 * (a[1] + b[0]); a[1] = max(m, a[0] + 0.5); b[0] = min(m, b[1] - 0.5)
        # common front line: the road-most member front when all members are within 1 m of it (no < 1 m steps = no TEETH notches)
        fr_v = [r[3] for r in rows]; common = (min(fr_v) if side > 0 else max(fr_v))
        if max(abs(v - common) for v in fr_v) > 1.0: common = None
        excl = set(sheets); boxes = []; done = []; ab_all = []; part_mem = []
        env0 = Fu.buffer(D_MAX + 5)
        forb0 = unary_union([forb_of(SC, excl, env0)] + [p for p in placed if p.intersects(env0)])
        for r in rows:
            e = r[4]
            if e['i'] in absorbed: continue
            ur = (r[0], r[1]); nr_ = (min(r[2], r[3]), max(r[2], r[3]))
            C = L7.rect(u, n, ur, nr_).buffer(0); Win = abs(r[2] - r[3])
            forb = forb0.difference(e['fp'].buffer(0.3)).difference(C)
            cands = []
            try:
                cands += [c for c in sorted(L7.ev_osm(SC, C, u, n, ur, nr_, Win), key=lambda x: -x['d']) if c['side'] == side]
            except Exception as ex:
                log.setdefault('ev_err', []).append(repr(ex)[:80])
            others = unary_union([f['fp'] for j, f in E.items() if j not in sheets and f['fp'].distance(C) < 62])
            cands += [c for c in sorted(L7.ev_lidar(Ld, C, u, n, ur, nr_, e['z0'], e['z1'], Win, others), key=lambda x: -x['d']) if c['side'] == side]
            bj = behind_volume(SC, E, e['i'])
            if bj is not None and E[bj]['fp'].geom_type == 'Polygon':
                q = np.asarray(E[bj]['fp'].exterior.coords)[:, :2] @ n
                dd = (q.min() - r[3]) if side > 0 else (r[3] - q.max())
                if 0 < dd + 0.05 < D_MAX: cands.insert(0, dict(src='ds_block_behind', d=float(dd + 0.05), conf='med', side=side))
            sd = side_sheet_depth(E, set(g), u, n, ur, r[3], side, sheets)
            if sd: cands.append(dict(src='ds_side_facade', d=sd, conf='med', side=side))
            if e['H'] > WALL_LIKE_H:
                nb = L7.ev_neighbours(SC, e['i'], C, u)
                if nb: cands.append(dict(nb, side=side))
                if use_def: cands.append(dict(src='default', d=max(DEF_D, e['H'] / HW), conf='low', side=side))
            gd = MS._ground_density(Ld, C)
            got = None
            for nf in ([common] if common is not None else []) + [r[3]]:
                for cd in cands:
                    d = min(float(cd['d']) + (abs(nf - r[3]) if cd['src'] != 'default' else 0.0), D_MAX)
                    dc, why = L7.free_space_depth(Ld, C, u, n, ur, nr_, side, d, 0.0, gd)
                    dfit = shrink_depth(u, n, ur, nf, side, min(d, dc), forb)
                    need = max(MIN_D, min(e['H'] / HW, 8.0))
                    if dfit >= need or (cd['src'] == 'ds_block_behind' and dfit >= 0.9 * min(d, dc)):
                        got = dict(src=cd['src'], conf=cd.get('conf'), d_ev=round(d, 2), d_free=round(dc, 2), carved=why, d=round(dfit, 2), front='common' if nf is common else 'own'); break
                if got: break
            if not got:
                items.append(dict(ids=[e['id']], action='kept', why='no_room')); continue
            a, b = (nf, nf + got['d']) if side > 0 else (nf - got['d'], nf)
            fp = L7.rect(u, n, ur, (a, b)).buffer(0)
            if e['fp'].difference(fp.buffer(0.05)).area > 0.05 * e['fp'].area + 0.2:
                items.append(dict(ids=[e['id']], action='kept', why='not_covering')); continue
            z0 = base_z(GR, Ld, fp, e['z0'])
            if z0 is None:
                items.append(dict(ids=[e['id']], action='kept', why='no_ground')); continue
            top = e['z1']
            ab = [j for j in sheets if j not in absorbed and j not in g and E[j]['fp'].area > 0 and
                  E[j]['fp'].intersection(fp.buffer(0.3)).area >= 0.7 * E[j]['fp'].area]
            for j in ab:
                absorbed.add(j); top = max(top, min(E[j]['z1'], e['z1'] + 3.0))
            if top - z0 < 2.0: top = z0 + 2.0
            boxes.append((u, ur, (min(a, b), max(a, b)), z0, top)); done.append(e['i']); ab_all += ab; part_mem.append([e['i']] + ab)
            placed.append(fp.buffer(-0.02)); forb0 = unary_union([forb0, fp.buffer(-0.02)])
            items.append(dict(ids=[e['id']], action='block', front_n=len(g), absorbed=len(ab), **got))
        if not boxes: continue
        lead = done[0]
        new[lead] = block_entity(f"{E[lead]['id']}~bv", boxes, 'C6 street-front block',
                                 dict(from_ids=[E[j]['id'] for j in done], absorbed=[E[j]['id'] for j in ab_all], n_parts=len(boxes),
                                      depth_src=sorted(set(x['src'] for x in items if x['ids'][0] in [E[j]['id'] for j in done] and x['action'] == 'block')),
                                      low_conf=any(x.get('conf') == 'low' for x in items if x['ids'][0] in [E[j]['id'] for j in done])))
        new[lead]['_part_mem'] = part_mem
        drop |= set(done) | set(ab_all)
    PU = unary_union(placed) if placed else Polygon()
    for j in sheets:
        if j in absorbed or j in new or j in drop or PU.is_empty: continue
        if E[j]['fp'].area > 0 and E[j]['fp'].intersection(PU).area >= 0.9 * E[j]['fp'].area:
            absorbed.add(j); drop.add(j); items.append(dict(ids=[E[j]['id']], action='absorbed_late'))
    log['c6'] = dict(n_fronts=len(fr), n_entities=len(new), n_parts=sum(len(v['parts']) for v in new.values()), n_dropped=len(drop), n_absorbed=len(absorbed), items=items)
    return new, drop


def strips(M, tol=8, nmax=4):
    """covering strips of a binary raster (rows = along-axis): consecutive occupied rows whose occupied span stays within tol cells
    of the strip's span form one rectangle (row range x span); covers every occupied cell; None if more than nmax strips"""
    out = []; cur = None
    for r in range(M.shape[0]):
        nz = np.nonzero(M[r])[0]
        if not len(nz):
            if cur: out.append(cur); cur = None
            continue
        a, b = int(nz.min()), int(nz.max()) + 1
        if cur and abs(a - cur[2]) <= tol and abs(b - cur[3]) <= tol:
            cur = [cur[0], r + 1, min(cur[2], a), max(cur[3], b)]
        else:
            if cur: out.append(cur)
            cur = [r, r + 1, a, b]
    if cur: out.append(cur)
    return [tuple(x) for x in out] if len(out) <= nmax else None


def max_rects(M, nmax=3, min_cells=40, cover=0.15):
    """greedy largest all-ones rectangles of a binary raster"""
    M = M.copy(); tot = M.sum(); out = []
    for _ in range(nmax):
        H, Wd = M.shape; h = np.zeros(Wd, int); best = (0, None)
        for r in range(H):
            h = np.where(M[r], h + 1, 0); st = []
            for c in range(Wd + 1):
                cur = h[c] if c < Wd else 0; s0 = c
                while st and st[-1][1] >= cur:
                    s0, hh = st.pop(); a = hh * (c - s0)
                    if a > best[0]: best = (a, (r - hh + 1, r + 1, s0, c))
                st.append((s0, cur))
        if best[1] is None or best[0] < min_cells or best[0] < cover * tot and out: break
        r0, r1, c0, c1 = best[1]; out.append(best[1]); M[r0:r1, c0:c1] = False
    return out


def fix_c6b(S, key, pre, log, skip):
    Ld, GR, SC, E = pre
    ks = [i for i, e in E.items() if not e['wall_low'] and not e['sheet'] and i not in skip]
    ov = [(a, b, A) for a, b, A in overlaps({i: E[i] for i in ks})]
    par = {i: i for i in ks}
    def f(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for a, b, _ in ov: par[f(a)] = f(b)
    cl = {}
    for i in ks: cl.setdefault(f(i), []).append(i)
    new, drop, items = {}, set(), []
    for mem in cl.values():
        o0 = [S['objects'][i] for i in mem]
        flag_ov = len(mem) > 1; flag_t = any(tilted(o) for o in o0)
        Uu = unary_union([E[i]['fp'] for i in mem]).buffer(0)
        if Uu.area < 20 and not flag_ov: continue
        ld, npt = lidar_dir(Ld, Uu)
        big = max(mem, key=lambda i: E[i]['fp'].area); yb = obb_yaw(E[big]['fp'])
        flag_y = ld is not None and any(adiff(ld, obb_yaw(E[i]['fp'])) > YAW_T for i in mem if E[i]['fp'].area >= 20)
        if not (flag_ov or flag_t or flag_y): continue
        ya = ld if ld is not None else yb
        u = np.array([math.cos(ya), math.sin(ya)]); n = np.array([-u[1], u[0]])
        Ug = Uu if Uu.geom_type == 'Polygon' else max(Uu.geoms, key=lambda g: g.area)
        P = np.asarray(Ug.exterior.coords)[:, :2]; pu, pn = P @ u, P @ n
        R0 = L7.rect(u, n, (pu.min(), pu.max()), (pn.min(), pn.max())).buffer(0)
        if Uu.area / max(R0.area, 1e-6) >= FILL:
            rects = [((pu.min(), pu.max()), (pn.min(), pn.max()))]
        else:
            res = 0.5; nu = int(math.ceil((pu.max() - pu.min()) / res)); nn = int(math.ceil((pn.max() - pn.min()) / res))
            if nu * nn > 400000: continue
            cu = pu.min() + (np.arange(nu) + .5) * res; cn = pn.min() + (np.arange(nn) + .5) * res
            CU, CN = np.meshgrid(cu, cn, indexing='ij'); XY = CU[..., None] * u + CN[..., None] * n
            M = shapely.contains_xy(Uu, XY[..., 0].ravel(), XY[..., 1].ravel()).reshape(nu, nn)
            st_ = strips(M)
            if st_ is None:
                items.append(dict(ids=[E[i]['id'] for i in mem], action='kept', why='too_many_strips')); continue
            rects = [((pu.min() + r0 * res, pu.min() + r1 * res), (pn.min() + c0 * res, pn.min() + c1 * res)) for r0, r1, c0, c1 in st_]
        excl = set(mem) | set(skip)
        forb = forb_of(SC, excl, Uu.buffer(30))
        # forbidden outside what the members already occupied is not taken; inside it the old footprint stays allowed (no worse)
        forb = forb.difference(Uu)
        out = []
        for ur, nr in rects:
            R = L7.rect(u, n, ur, nr).buffer(0)
            for _ in range(40):
                if R.intersection(forb).area <= 0.1: break
                # shrink the side with the most forbidden area by 0.25 m
                best = None
                for k_, (du0, du1, dn0, dn1) in enumerate(((0.25, 0, 0, 0), (0, -0.25, 0, 0), (0, 0, 0.25, 0), (0, 0, 0, -0.25))):
                    ur2 = (ur[0] + du0, ur[1] + du1); nr2 = (nr[0] + dn0, nr[1] + dn1)
                    a = L7.rect(u, n, ur2, nr2).buffer(0).intersection(forb).area
                    if best is None or a < best[0]: best = (a, ur2, nr2)
                ur, nr = best[1], best[2]; R = L7.rect(u, n, ur, nr).buffer(0)
            if R.intersection(forb).area > 0.1 or min(ur[1] - ur[0], nr[1] - nr[0]) < 3.0 or R.area < 10: continue
            out.append((ur, nr, R))
        cov = unary_union([x[2] for x in out]).buffer(0.05) if out else Polygon()
        if not out or Uu.difference(cov).area > 0.03 * Uu.area + 0.5:
            items.append(dict(ids=[E[i]['id'] for i in mem], action='kept', why='no_rect' if not out else 'not_covering',
                              lost=round(Uu.difference(cov).area, 1) if out else None)); continue
        top = max(E[i]['z1'] for i in mem)     # highest member top: nothing mounted on a member is left hanging (SUP_PART)
        bx = []
        for ur, nr, R in out:
            z0 = base_z(GR, Ld, R, None)
            if z0 is None: bx = None; break
            bx.append((u, ur, nr, z0, max(top, z0 + 2.0)))
        if bx is None:
            items.append(dict(ids=[E[i]['id'] for i in mem], action='kept', why='no_ground')); continue
        new[mem[0]] = block_entity(f"{E[mem[0]]['id']}~bvx", bx, 'C6b cluster block',
                                   dict(from_ids=[E[i]['id'] for i in mem], yaw_src='lidar' if ld is not None else 'largest_member_obb',
                                        flags=dict(overlap=flag_ov, tilt=flag_t, yaw=flag_y), n_parts=len(bx)))
        new[mem[0]]['_part_mem'] = [list(mem)] * len(bx); new[mem[0]]['_whole'] = True
        drop |= set(mem)
        items.append(dict(ids=[E[i]['id'] for i in mem], action='merged', n_rect=len(out), flags=dict(overlap=flag_ov, tilt=flag_t, yaw=flag_y),
                          area_old=round(Uu.area, 1), area_new=round(sum(x[2].area for x in out), 1)))
    log['c6b'] = dict(n_clusters=sum(1 for x in items if x['action'] == 'merged'), items=items)
    return new, drop


def land(S, pre, log, skip):
    """floating building / tall wall not rebuilt by c6 / c6b: lowest upright parts (or the poly base) extended down to the ground"""
    Ld, GR, SC, E = pre; out = {}; items = []
    for i, e in E.items():
        if i in skip or e['lift'] is None or e['lift'] <= FLOAT or e['lift'] > LAND_MAX or e['wall_low'] and e['H'] < SHEET_H: continue
        o = json.loads(json.dumps(S['objects'][i])); dz = e['z0'] - (e['gmin'] if e['gmin'] is not None else e['gmed']) + 0.1
        if o.get('poly') and o.get('height'):
            P = np.asarray(o['poly'], float); P[:, 2] = P[:, 2].min() - dz; o['poly'] = P.round(3).tolist(); o['height'] = round(float(o['height']) + dz, 3)
        else:
            ok = False
            for k in ('parts', 'boxes'):
                for b in o.get(k) or []:
                    if 'center' not in b or (b.get('R') and abs(np.asarray(b['R'], float)[2, 2]) < 0.98): continue
                    if b['center'][2] - b['size'][2] / 2 <= e['z0'] + 0.3:
                        b['size'][2] = round(b['size'][2] + dz, 4); b['center'][2] = round(b['center'][2] - dz / 2, 4); ok = True
            if not ok: continue
        o['bldv_landed_dz'] = round(dz, 3); out[i] = o; items.append(dict(id=e['id'], dz=round(dz, 2)))
    log['land'] = dict(n=len(out), items=items)
    return out


def assemble(S, new, drop):
    """rebuilt entity at its lead member's place; a member restored by the self-check (not in drop) is kept as it was;
    a landed entity replaces its original"""
    objs = []
    for i, o in enumerate(S['objects']):
        v = new.get(('c6', i)) or new.get(('c6b', i))
        if v is not None:
            objs.append(v)
            if 'bldv_landed_dz' in v: continue
        if i in drop or (v is not None and 'bldv_landed_dz' in v): continue
        objs.append(o)
    return dict(S, objects=objs)


def _members(v, k):
    pm = v.get('_part_mem')
    return set(j for m in pm for j in m) if pm else {k[1]}


def mass_thin(c, depth_max=3.0, hd_max=4.0, h_min=4.0, elong=2.0):
    """registry thin_bld rule on one rebuilt component: mean depth (area / long side) < 3 m or height / depth > 4, elongated"""
    F = c['C']; q = np.asarray(F.minimum_rotated_rectangle.exterior.coords)[:4]
    Lg = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])); dep = F.area / max(Lg, 1e-6); H = c['H']
    return H >= h_min and Lg >= elong * dep and (dep < depth_max or H / max(dep, 0.05) > hd_max)


def selfcheck(S, key, pre, new, drop, log, edge=True):
    """(a) every rebuilt entity: no check_all THIN / SLABWALL component (failing parts are taken out and their members restored; a C6b
    cluster is restored whole);  (b) m_ground_edge GROUND_HOLE / GROUND_BAY must not grow: the rebuilt entity nearest to each new hit
    (<= 12 m, the bay closing radius) is restored, <= 6 passes.  Restoring = the original members come back unchanged."""
    rb = dict(gate_parts=0, gate_whole=0, edge=0, edge_left=None)
    for k in list(new):
        v = new[k]
        if not v.get('parts') or k[0] == 'c6' and not v.get('_part_mem'): continue
        bad = set()
        for c in comps(v):
            if L7.gate_kind(c) or mass_thin(c): bad |= set(c['idx'])
        if not bad: continue
        if v.get('_whole') or len(bad) >= len(v['parts']):
            drop -= _members(v, k); new.pop(k); rb['gate_whole'] += 1; continue
        keep = [j for j in range(len(v['parts'])) if j not in bad]
        for j in bad: drop -= set(v['_part_mem'][j])
        v['parts'] = [v['parts'][j] for j in keep]; v['_part_mem'] = [v['_part_mem'][j] for j in keep]; rb['gate_parts'] += len(bad)
    Ld, GR, SC, E = pre
    drv = unary_union([SC.road, SC.lroad]).buffer(-0.3)
    for k in list(new):
        v = new[k]
        if not v.get('_part_mem'): continue
        mem = _members(v, k); old = unary_union([E[j]['fp'] for j in mem if j in E]); oz = min([E[j]['z0'] for j in mem if j in E] or [0.0])
        fpn = unary_union([G.footprint(p).buffer(0) for p in G.prims_of(v, static_only=False)])
        zb = min(p['center'][2] - p['size'][2] / 2 for p in v['parts'])
        why = None
        if zb > oz + 0.3: why = 'base_raised'
        elif SC.path is not None and fpn.distance(SC.path) < old.distance(SC.path) - 0.2: why = 'toward_path'
        elif fpn.difference(old).intersection(unary_union([SC.veg, SC.lveg])).area > 0.5: why = 'into_tree'
        elif fpn.difference(old.buffer(0.3)).intersection(drv).area > 1.0: why = 'into_drivable'
        if not why:
            for j, o in enumerate(S['objects']):
                if j in mem or bld_like(o) or G.is_flat_poly(o) or any(t in cat(o) for t in L7.VEG) or str(o.get('kind', '')).lower() in ('dynamic', 'human'): continue
                try: fo = unary_union([G.footprint(p).buffer(0) for p in G.prims_of(o, static_only=False)])
                except Exception: continue
                if fo.is_empty or fo.distance(old) > 0.1: continue
                if fo.distance(fpn) > 0.05 or min(G.prim_zrange(p)[0] for p in G.prims_of(o, static_only=False)) > max(p['center'][2] + p['size'][2] / 2 for p in v['parts']): why = 'support_lost'; break
        if why:
            drop -= mem; new.pop(k); rb[why] = rb.get(why, 0) + 1
    if edge:
        import m_ground_edge as GE
        def hits(sc): return [h for h in GE.detect(sc) if h['kind'] in ('GROUND_HOLE', 'GROUND_BAY')]
        h0 = hits(S)
        for _ in range(6):
            h1 = [h for h in hits(assemble(S, new, drop)) if not any(x['kind'] == h['kind'] and math.dist(x['xy'], h['xy']) < 3.0 for x in h0)]
            if len(h1) <= 0: rb['edge_left'] = 0; break
            fps = {k: unary_union([G.footprint(p).buffer(0) for p in G.prims_of(v, static_only=False)]) for k, v in new.items()}
            gone = set()
            for h in h1:
                pt = Point(h['xy']); c = sorted((fps[k].distance(pt), k) for k in fps if k not in gone)
                if c and c[0][0] <= 12.0: gone.add(c[0][1])
            if not gone: rb['edge_left'] = len(h1); break
            for k in gone:
                drop -= _members(new[k], k); new.pop(k); rb['edge'] += 1
            rb['edge_left'] = len(h1)
    log['selfcheck'] = rb


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', default='')
    ap.add_argument('--key', required=True); ap.add_argument('--steps', default='c6,c6b'); ap.add_argument('--detect-only', action='store_true')
    a = ap.parse_args(); S = json.load(open(a.inp)); st = a.steps.split(',')
    pre = analyse(S, a.key)
    if a.detect_only:
        print(json.dumps(dict(key=a.key, scene=a.inp, **detect(S, a.key, pre)))); return
    os.makedirs(a.out, exist_ok=True)
    log = dict(module='m_bldv_ds', steps=st, before={k: v for k, v in detect(S, a.key, pre).items() if k != 'ids'})
    new, drop = {}, set()
    if 'c6' in st:
        n6, d6 = fix_c6(S, a.key, pre, log, use_def='nodef' not in st); new.update({('c6', k): v for k, v in n6.items()}); drop |= d6 | set(n6)
    if 'land' in st:
        nl = land(S, pre, log, skip=set(k for (t, k) in new) | drop); new.update({('c6', k): v for k, v in nl.items()})
    if 'c6b' in st:
        nb, db = fix_c6b(S, a.key, pre, log, skip=set(k for (t, k) in new) | drop); new.update({('c6b', k): v for k, v in nb.items()}); drop |= db
    selfcheck(S, a.key, pre, new, drop, log, edge='noedge' not in st)
    S2 = assemble(S, new, drop)
    for v in new.values():
        v.pop('_part_mem', None); v.pop('_whole', None)
    S2['bldv_v26'] = dict(n_new=len(new), n_dropped=len(drop))
    log['after'] = {k: v for k, v in detect(S2, a.key).items() if k != 'ids'}
    log['n_new'] = len(new); log['n_dropped'] = len(drop)
    json.dump(S2, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/bldv_log.json', 'w'), indent=1, default=str)
    print(json.dumps(dict(key=a.key, steps=st, before=log['before'], after=log['after'], n_new=len(new), n_dropped=len(drop))))


if __name__ == '__main__':
    main()
