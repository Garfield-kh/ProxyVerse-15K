

import sys, os, json, math
import numpy as np
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/bldv'))
import m_bldv_ds as BV
from m_bldv_ds import W, L7, G, cat
import shapely
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union
from scipy.spatial import cKDTree

MAPD = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs/map')
WGEO = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/bldb/wgeo')
A_LEN, A_DEP, A_HMAX, A_FPA, A_FPR, A_SHR, A_DEP2 = 25.0, 4.0, 14.0, 10.0, 0.25, 0.5, 6.0
A_LONG, A_BREAK, A_HMAX2 = 30.0, 2, 30.0
B_FRAC = 0.2
B_AREA, B_LIFT, EV_MIN, EXT, EXT2, EDGE = 2.0, 1.0, 40, 250.0, 120.0, 15.0
C_VEG, C_NMIN, C_NPL, C_STD, C_DEP, C_HMIN = 0.6, 20, 30, 0.6, 1.5, 2.5
GROUND_CLS = ('road', 'sidewalk', 'terrain', 'sky')
STRUCT_CLS = ('building', 'wall', 'fence')
DYN_CLS = ('person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle')

def _lines(key):

    out = []
    f = f'{MAPD}/{key}.json'
    if os.path.exists(f):
        m = json.load(open(f))
        for ln in (m.get('lines') or {}).get('lane') or []:
            try:
                P = np.asarray(ln.get('pts', ln) if isinstance(ln, dict) else ln, float)
                if P.ndim == 2 and len(P) >= 2: out.append((P[:, :2], 2.2))
            except Exception: pass
    f = f'{WGEO}/{key}.json'
    if os.path.exists(f):
        for r in json.load(open(f)).get('roads') or []:
            if r.get('hw') and len(r['xy']) >= 2: out.append((np.asarray(r['xy'], float), float(r['hw'])))
    return out

def map_regions(key):
    from shapely.geometry import shape
    f = f'{MAPD}/{key}.json'; gs = []
    if os.path.exists(f):
        m = json.load(open(f))
        for nm in ('drivable_area', 'ped_crossing', 'road', 'crosswalk'):
            r = (m.get('regions') or {}).get(nm)
            if r:
                try: gs.append(shape(r).buffer(0))
                except Exception: pass
    return unary_union(gs) if gs else Polygon()

def corridor(SC, key, S):

    L = _lines(key); MR = map_regions(key); parts = [SC.road, MR, BV.ext_corridor(SC, ext=EXT, hw=4.5)]
    seen = unary_union([g for g in (SC.lroad, MR, SC.road) if g is not None and not g.is_empty]).buffer(1.0)
    for P, hw in L:
        g = LineString(P).buffer(hw)
        if hw != 2.2: g = g.intersection(seen)
        parts.append(g)
    S0 = np.array([P[0] for P, _ in L] + [P[-1] for P, _ in L]) if L else np.zeros((0, 2))
    kd = cKDTree(S0) if len(S0) else None
    lanes = [(P, hw) for P, hw in L if hw == 2.2]
    if lanes:
        allp = np.vstack([P for P, _ in lanes]); bx0, by0 = allp.min(0); bx1, by1 = allp.max(0)
    for P, hw in lanes:
        for Q in (P, P[::-1]):
            b = Q[-1]
            if kd is not None and len(kd.query_ball_point(b, 3.0)) > 1: continue
            if min(b[0] - bx0, bx1 - b[0], b[1] - by0, by1 - b[1]) > EDGE: continue
            cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q[::-1], axis=0), axis=1))]
            if cum[-1] < 10.0: continue
            R = Q[::-1]; a = R[min(np.searchsorted(cum, 10.0), len(R) - 1)]; m = R[min(np.searchsorted(cum, 5.0), len(R) - 1)]
            d1 = b - m; d2 = m - a
            if np.linalg.norm(d1) < 1e-3 or np.linalg.norm(d2) < 1e-3: continue
            if abs(math.degrees(math.atan2(d1[0] * d2[1] - d1[1] * d2[0], d1 @ d2))) > 10.0: continue
            d = b - a; d = d / np.linalg.norm(d)
            parts.append(LineString([b, b + d * EXT2]).buffer(hw))
    parts = [p for p in parts if p is not None and not p.is_empty]
    return unary_union(parts).buffer(0) if parts else Polygon()

class Pts:
    def __init__(self, key):
        d = np.load(f'{W.STG}/{key}/materials/points_static_sem.npz'); cls = [str(x) for x in d['seg_classes']]
        X = d['xyz'].astype(float); s = d['sem']
        gi = [i for i, c in enumerate(cls) if c in GROUND_CLS]; di = [i for i, c in enumerate(cls) if c in DYN_CLS]
        keep = ~np.isin(s, gi + di)
        self.X = X[keep]; self.s = s[keep]; self.cls = cls
        self.veg = self.s == cls.index('vegetation'); self.st = np.isin(self.s, [cls.index(c) for c in STRUCT_CLS])
        if key.startswith('waymo'):
            try:
                d2 = np.load(f'{W.STG}/{key}/materials/points.npz'); Pw = d2['P'].astype(float); sw = d2['lidar_seg']
                m = np.isin(sw, [14, 15, 16]); Pw = Pw[m]; sw = sw[m]
                kk = np.floor(Pw / 0.2).astype(np.int64); _, j = np.unique(kk, axis=0, return_index=True); Pw = Pw[j]; sw = sw[j]
                self.X = np.vstack([self.X, Pw]); self.s = np.r_[self.s, np.full(len(Pw), -1)]
                self.veg = np.r_[self.veg, sw != 14]; self.st = np.r_[self.st, sw == 14]
            except Exception:
                pass
        self.kd = cKDTree(self.X[:, :2]) if len(self.X) else None

    def inside(self, fp, z0, z1):
        if self.kd is None or fp.is_empty: return np.zeros(0, int)
        c = fp.centroid; x0, y0, x1, y1 = fp.bounds
        idx = np.asarray(self.kd.query_ball_point([c.x, c.y], 0.5 * math.hypot(x1 - x0, y1 - y0) + 0.1), int)
        if not len(idx): return idx
        X = self.X[idx]; m = shapely.contains_xy(fp, X[:, 0], X[:, 1]) & (X[:, 2] >= z0) & (X[:, 2] <= z1)
        return idx[m]

def map_fps(SC, key):

    if getattr(SC, '_bld2_fps', None) is not None: return SC._bld2_fps
    out = []
    f = f'{WGEO}/{key}.json'
    if key.startswith('waymo'):
        if os.path.exists(f):
            out = [g for g in (Polygon(p).buffer(0) for p in json.load(open(f)).get('polys') or [] if len(p) >= 3) if g.area > 4]
    else:
        try: out = list(SC.load_osm())
        except Exception: out = []
    SC._bld2_fps = out
    return out

def ent_axes(fp):
    u, n, ur, nr = L7.axes(fp); return u, n, ur, nr, ur[1] - ur[0], nr[1] - nr[0]

def analyse(S, key):
    pre = BV.analyse(S, key); Ld, GR, SC, E = pre
    for i, e in E.items():
        u, n, ur, nr, Lg, Dp = ent_axes(e['fp']); e.update(u=u, n=n, ur=ur, nr=nr, L=Lg, D=Dp, cat=cat(S['objects'][i]))
    return pre

def facade_runs(P, e, g0):

    u, ur = e['u'], e['ur']
    idx = P.inside(e['fp'].buffer(3.0), g0 + 1.5, g0 + 40.0); idx = idx[P.st[idx]] if len(idx) else idx
    if len(idx) < 20: return None
    pu = P.X[idx, :2] @ u; pu = pu[(pu >= ur[0]) & (pu <= ur[1])]
    if len(pu) < 20: return None
    nb = max(1, int(math.ceil((ur[1] - ur[0]) / 1.0))); h, _ = np.histogram(pu, bins=nb, range=ur); occ = h >= 3
    runs = []; s0 = None; gap = 0; last = 0
    for b in range(nb):
        if occ[b]:
            if s0 is None: s0 = b
            gap = 0; last = b
        elif s0 is not None:
            gap += 1
            if gap >= A_BREAK: runs.append((ur[0] + s0, ur[0] + last + 1)); s0 = None
    if s0 is not None: runs.append((ur[0] + s0, ur[0] + last + 1))
    return [r for r in runs if r[1] - r[0] >= 4.0]

def det_A(S, key, pre, P=None):
    Ld, GR, SC, E = pre; osm = map_fps(SC, key); out = []
    for i, e in E.items():
        if e['cat'] not in ('building', 'house', 'facade') and not (e['cat'] == 'wall' and e['H'] > 6.0): continue
        if e['H'] > A_HMAX2 or (e['lift'] is not None and e['lift'] > B_LIFT): continue
        res = e['H'] <= A_HMAX
        slab = res and e['L'] > A_LEN and e['D'] < A_DEP
        fpi = []; shallow = []
        for j, f in enumerate(osm):
            if f.area < 30 or not f.intersects(e['fp']): continue
            a = f.intersection(e['fp']).area
            if res and a >= max(A_FPA, A_FPR * f.area): fpi.append(j)
            if res and a >= A_FPA and a < A_SHR * f.area and e['D'] < A_DEP2: shallow.append(j)
        span = len(fpi); merged = 0
        if P is not None and e['L'] > A_LONG and span < 2:
            fr = facade_runs(P, e, e['gmed'] if e['gmed'] is not None else e['z0'])
            merged = len(fr) if fr and len(fr) >= 2 else 0
        if slab or span >= 2 or shallow or merged:
            out.append(dict(i=i, id=e['id'], cat=e['cat'], L=round(e['L'], 1), D=round(e['D'], 1), H=round(e['H'], 1), span=span,
                            fpi=sorted(set(fpi) | set(shallow)), slab=bool(slab), shallow=len(shallow), merged=merged))
    return out

def det_B(S, key, pre, P=None, C=None):
    Ld, GR, SC, E = pre
    C = corridor(SC, key, S) if C is None else C; Ci = C.buffer(-0.3)
    P = P or Pts(key); out = []
    for i, e in E.items():
        a = e['fp'].intersection(Ci).area if not Ci.is_empty else 0.0
        lift = e['lift'] if e['lift'] is not None else 0.0
        hit = a >= max(B_AREA, B_FRAC * e['fp'].area)
        if not hit and lift <= B_LIFT: continue
        part = e['fp'].intersection(Ci).buffer(1.0) if hit else e['fp'].buffer(1.0)
        g = e['gmed'] if e['gmed'] is not None else e['z0']
        idx = P.inside(part, g + 1.5, g + 80)
        nev = int(P.st[idx].sum()) if len(idx) else 0
        out.append(dict(i=i, id=e['id'], cat=e['cat'], road_m2=round(a, 1), hit=bool(hit), lift=round(lift, 2), ev=nev, supported=nev >= EV_MIN,
                        H=round(e['H'], 1), wall_low=e['wall_low']))
    return out, C

def det_C(S, key, pre, P=None):
    Ld, GR, SC, E = pre; P = P or Pts(key); out = []
    for i, e in E.items():
        if not (e['cat'] == 'wall' or e['sheet'] or e['D'] < C_DEP): continue
        if BV.is_rail(S['objects'][i]) or e['cat'] == 'fence' or e['H'] <= C_HMIN: continue
        idx = P.inside(e['fp'].buffer(0.7), e['z0'] + 0.3, e['z1'] + 0.5)
        n = len(idx); nv = int(P.veg[idx].sum()) if n else 0; ns = int(P.st[idx].sum()) if n else 0
        vf = nv / max(nv + ns, 1); std = 0.0
        if n >= C_NPL:
            dn = P.X[idx, :2] @ e['n']; std = float(np.std(dn))
        veg = (nv + ns) >= C_NMIN and vf >= C_VEG
        npl = n >= C_NPL and ns / max(n, 1) < 0.5 and std > C_STD
        if veg or npl:
            out.append(dict(i=i, id=e['id'], cat=e['cat'], L=round(e['L'], 1), D=round(e['D'], 1), H=round(e['H'], 1), n=n, veg=nv, st=ns,
                            vf=round(vf, 2), std=round(std, 2), why='veg' if veg else 'nonplanar'))
    return out

VB_MAX, VB_H = 4.0, 1.5
VEG_T = ('tree', 'bush', 'vegetation', 'hedge', 'shrub', 'plant', 'palm')

def det_VB(S, key):

    out = []
    for i, o in enumerate(S['objects']):
        c = cat(o)
        if not any(t in c for t in VEG_T) or G.is_flat_poly(o) or str(o.get('kind', '')).lower() == 'dynamic': continue
        ps = [p for p in (o.get('parts') or []) if 'size' in p and 'center' in p]
        if not ps or any(p.get('shape') != 'box' for p in ps): continue
        if str(o.get('id', '')).endswith('~hedge'): continue
        sz = np.max([np.abs(np.asarray(p['size'], float)) for p in ps], 0)
        if max(sz[0], sz[1]) >= VB_MAX and sz[2] >= VB_H:
            out.append(dict(i=i, id=str(o.get('id')), cat=c, size=[round(float(x), 1) for x in sz], n_parts=len(ps)))
    return out

VT_HMIN, VT_REL, VT_VEG, VT_N = 4.0, 0.6, 0.6, 40

def det_VT(S, key, pre, P):

    Ld, GR, SC, E = pre; out = []
    for i, e in E.items():
        if e['H'] <= VT_HMIN or BV.is_rail(S['objects'][i]): continue
        g = e['gmed'] if e['gmed'] is not None else e['z0']
        idx = P.inside(e['fp'].buffer(1.0), e['z0'] - 0.5, e['z1'] + 1.0)
        if not len(idx): continue
        hs = P.X[idx[P.st[idx]], 2] - g; hv = P.X[idx[P.veg[idx]], 2] - g
        if len(hs) < 20: continue
        top = float(np.percentile(hs, 95))
        if top >= VT_REL * e['H']: continue
        nv = int((hv > top).sum()); ns = int((hs > top).sum())
        if nv + ns >= VT_N and nv / (nv + ns) >= VT_VEG:
            out.append(dict(i=i, id=e['id'], cat=e['cat'], H=round(e['H'], 1), st_top=round(top, 2), veg_above=nv, st_above=ns))
    return out

def detect_all(S, key):
    pre = analyse(S, key); P = Pts(key)
    A = det_A(S, key, pre, P); B, C = det_B(S, key, pre, P); Cc = det_C(S, key, pre, P)
    return dict(A=A, B=B, C=Cc, VB=det_VB(S, key), VT=det_VT(S, key, pre, P)), pre, P, C
