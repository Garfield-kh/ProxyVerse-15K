

if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import argparse, collections, copy, json, math, os, re, sys, time
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage
from shapely.geometry import Point, Polygon, MultiPoint
from shapely.ops import unary_union
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/fill'))
import m_fill_ds as F
MV, MP, LV, L7 = F.MV, F.MP, F.LV, F.L7
NAME = 'm_tree_refit_ds'
FITS = {}
ROAD_CLR, WALK_CLR, VEH_PAD, MIN_CROWN_H, MATCH_DS, TRUNK_SINK, TRUNK_ER, WALL_PAD = 4.5, 2.5, 0.3, 1.5, 3.0, 0.6, 0.3, 1.0

PEAK_SEP_RF, SPLIT_L, SPLIT_STEP, DUP_R, HW_MIN, KERB_PAD = 4.5, 12.0, 8.0, 2.25, 0.6, 1.0

THICK_D, ZMIN_RF, MINPTS_RF, TRUNK_OUT, EGO_COR, SHIFT_TR, LOLLI_BASE, LOLLI_W = 0.6, 2.0, 25, 0.3, 2.0, 0.8, 5.0, 2.5

VALLEY_R, VALLEY_D, RES_PAD, RES_HMIN, SHRUB_HMIN, SHRUB_HMAX = 6.0, 1.0, 0.6, 0.5, 0.6, 4.0
LOBE_D, LOBE_MINH = 2.5, 1.0

RES_TOP, RES_NMIN, NEW_NMIN, THIN_H, THIN_W, THIN_R = 5.0, 100, 100, 7.0, 2.5, 0.3

CB_MIN, CB_TGT, SHRUB_TOL, SHRUB_BARE, SHRUB_P = -1.0, 2.2, 0.4, 1.5, 90
FURN_RE = re.compile(r'shelter|bus.?stop|rail|fence|barrier|guard|bench|kiosk|booth|sign|billboard|hydrant|bin\b|bollard', re.I)
HYBRID = os.environ.get('RF_HYBRID', '1') == '1'; RESIDUAL = os.environ.get('RF_RESIDUAL', '1') == '1'; OVERSIZE = 1.3
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/veg'))
import m_tree_height_ds as TH

WALK_RE = re.compile(r'side|walk|foot|pedestrian|crosswalk|ped_crossing|plaza', re.I)

def veh_boxes(S):
    out = []
    for o in S['objects']:
        if str(o.get('kind', '')).lower() != 'dynamic':
            continue
        c = F.cat(o)
        if not any(w in c for w in ('car', 'truck', 'bus', 'vehicle', 'van', 'trailer', 'motorcycle', 'bicycle', 'cyclist', 'construction')):
            continue
        for b in o.get('boxes') or []:
            if 'center' not in b or 'size' not in b:
                continue
            Cn = np.asarray(MP.corners(b), float)
            out.append((MultiPoint([tuple(x) for x in Cn[:, :2]]).convex_hull, float(Cn[:, 2].min()), float(Cn[:, 2].max())))
    return out

BZ_, WK_, VB_ = [None], [None], [[]]

def furn_boxes(S):

    out = []
    for o in S['objects']:
        if str(o.get('kind', '')).lower() == 'dynamic' or F.is_tree_ent(o) or MV.is_veg(o):
            continue
        if not FURN_RE.search(str(o.get('category', ''))) or re.search('building|wall|road|lane|marking|light|lamp', str(o.get('category', '')), re.I):
            continue
        for p in o.get('parts') or []:
            try:
                sz = np.abs(np.asarray(p.get('size', [0, 0, 0]), float))
                if p.get('shape') in ('cyl', 'box') and sz[2] >= 2.0 and max(sz[0], sz[1]) <= 0.6:
                    continue
                Cn = np.asarray(MP.corners(p), float)
                out.append((MultiPoint([tuple(x) for x in Cn[:, :2]]).convex_hull.buffer(0.2), float(Cn[:, 2].min()), float(Cn[:, 2].max())))
            except Exception:
                pass
    return out

KB_ = [None]

LOBE_MAX, LEAF_RGB, SHRUB_RGB = 6.0, [0.38, 0.56, 0.32], [0.33, 0.5, 0.28]

def env_guard(S, C, log):

    P = C.P; kd = cKDTree(P[:, :2]); drop = set(); fixed = 0
    for o in S['objects']:
        if str(o.get('kind', '')).lower() == 'dynamic' or not (F.is_tree_ent(o) or MV.is_veg(o)) or not o.get('parts'):
            continue
        for it in range(4):
            cr = [p for p in o['parts'] if p.get('shape') in ('ell', 'cone', 'sphere')]
            if not cr:
                break
            Cn = np.vstack([np.asarray(MP.corners(p)) for p in cr]); xy = Cn[:, :2].mean(0)
            crown = float(max(np.ptp(Cn[:, 0]), np.ptp(Cn[:, 1]))); top = float(Cn[:, 2].max())
            idx = kd.query_ball_point(xy, crown / 2 + 1.0)
            if len(idx) < 30:
                break
            z = P[idx, 2]; g = float(C.ground(xy[None])[0]); m = z > g + 2.0
            if m.sum() < 30:
                break
            e97 = float(np.percentile(z, 97)); Q = P[idx][m, :2]
            lw = float(max(np.percentile(Q[:, 0], 97) - np.percentile(Q[:, 0], 3), np.percentile(Q[:, 1], 97) - np.percentile(Q[:, 1], 3)))
            ot = top > e97 + max(3.0, 0.5 * max(e97 - g, 0.0)); ow = crown > 2 * max(lw, 0.5)
            if not (ot or ow):
                break
            if it == 3:
                drop.add(o['id']); break
            for p in cr:
                if ow:
                    p['size'][0] = float(p['size'][0]) * 0.8; p['size'][1] = float(p['size'][1]) * 0.8
                    p['center'][0] = float(xy[0] + (p['center'][0] - xy[0]) * 0.8); p['center'][1] = float(xy[1] + (p['center'][1] - xy[1]) * 0.8)
                if ot:
                    z0 = p['center'][2] - p['size'][2] / 2; z1 = min(p['center'][2] + p['size'][2] / 2, e97 + 1.0)
                    if z1 - z0 < 0.5:
                        z0 = z1 - 0.5
                    p['size'][2] = float(z1 - z0); p['center'][2] = float((z0 + z1) / 2)
            fixed += 1
        try:
            LV.refit_box(o)
        except Exception:
            pass
    S['objects'] = [o for o in S['objects'] if o.get('id') not in drop]
    log['env_guard'] = dict(fixed=fixed, drop=sorted(map(str, drop))[:20])

def veg_finish(S, log):
    nr = nt = 0
    for o in S['objects']:
        if str(o.get('kind', '')).lower() == 'dynamic' or not (MV.is_veg(o) or F.is_tree_ent(o)) or not o.get('parts'):
            continue
        tree = F.is_tree_ent(o); ref = next((p['rgb'] for p in o['parts'] if p.get('shape') in ('ell', 'cone', 'sphere') and p.get('rgb') is not None), None)
        for p in o['parts']:
            if p.get('shape') in ('ell', 'sphere', 'cone') and p.get('rgb') is None:
                p['rgb'] = list(ref or (LEAF_RGB if tree else SHRUB_RGB)); nr += 1
        if not o.get('obj_tmpl'):
            fam = 'tree' if tree else 'shrub'; tp = ('tree.palm' if F.is_palm(o) else 'tree.broadleaf') if tree else 'shrub.round'
            o['obj_tmpl'] = dict(version='object_tmpl_rev23d', family=fam, items=[dict(item=o.get('id'), template=tp, how='lidar_profile (v8l stamp)', confidence=0.5)]); nt += 1
    log['veg_finish'] = dict(rgb=nr, tmpl=nt)

def fix_ds_shrubs(S, C, log):

    if VEGC[0] is None:
        V, kv, _ = TH.veg_cloud(C, C.key); VEGC[0] = (V, kv)
    V, kv = VEGC[0]; drop = set(); st = collections.Counter(); DR = C.drive
    if KB_[0] is not None:
        DR = KB_[0] if DR is None else DR.union(KB_[0])
    if VB_[0]:
        DR = unary_union([DR] + [b for b, _, _ in VB_[0]]) if DR is not None else unary_union([b for b, _, _ in VB_[0]])
    for o in S['objects']:
        if F.is_tree_ent(o) or not MV.is_veg(o) or str(o.get('kind', '')).lower() == 'dynamic' or not o.get('parts'):
            continue
        ps = [p for p in o['parts'] if 'center' in p and 'size' in p]
        if not ps:
            continue
        fps = [F.ell_fp(p)[0] if p.get('shape') in ('ell', 'cone') else MultiPoint([tuple(x) for x in np.asarray(MP.corners(p))[:, :2]]).convex_hull for p in ps]
        fpu = unary_union(fps); cxy = np.asarray(fpu.centroid.coords[0]); g = float(C.ground(cxy[None])[0])
        z1 = max(float(np.asarray(MP.corners(p))[:, 2].max()) for p in ps); hh = z1 - g
        n = 0; p90 = None
        if kv is not None:
            r = float(np.sqrt(max(fpu.area, 0.01) / np.pi)) + 0.3
            idx = kv.query_ball_point(cxy, max(r, 0.5)); Q = V[np.asarray(idx, int)] if len(idx) else V[:0]
            if len(Q):
                from shapely import contains_xy
                Q = Q[contains_xy(fpu.buffer(0.3), Q[:, 0], Q[:, 1])]
                hq = Q[:, 2] - C.ground(Q[:, :2]); Q = Q[(hq > 0.1) & (hq < hh + 1.0)]; hq = hq[(hq > 0.1) & (hq < hh + 1.0)]
                n = len(Q); p90 = float(np.percentile(hq, SHRUB_P)) if n >= 8 else None
        insens = C.kcam is None or float(C.kcam.query(cxy)[0]) <= F.MAX_PATH
        if insens and n < 8 and hh > SHRUB_BARE:
            drop.add(o['id']); st['drop_noLiDAR'] += 1; continue
        if p90 is not None and hh > p90 + SHRUB_TOL:
            k = max(0.3, p90 + 0.1) / max(hh, 1e-3)
            for p in ps:
                c = p['center']; z0 = float(np.asarray(MP.corners(p))[:, 2].min())
                nz0 = g + (z0 - g) * k; p['size'][2] = float(p['size'][2]) * k; c[2] = float(nz0 + p['size'][2] / 2)
            st['capped_p90'] += 1
        if DR is not None:
            ok = True
            for _ in range(5):
                fpu = unary_union([F.ell_fp(p)[0] if p.get('shape') in ('ell', 'cone') else MultiPoint([tuple(x) for x in np.asarray(MP.corners(p))[:, :2]]).convex_hull for p in ps])
                if fpu.intersection(DR).area <= 0.3:
                    ok = True; break
                ok = False
                for p in ps:
                    p['size'][0] = float(p['size'][0]) * 0.85; p['size'][1] = float(p['size'][1]) * 0.85
                    cc = np.asarray(p['center'][:2], float); p['center'][0] = float(cxy[0] + (cc[0] - cxy[0]) * 0.85); p['center'][1] = float(cxy[1] + (cc[1] - cxy[1]) * 0.85)
            if not ok:
                drop.add(o['id']); st['drop_kerb'] += 1; continue
        try:
            LV.refit_box(o)
        except Exception:
            pass
    S['objects'] = [o for o in S['objects'] if o.get('id') not in drop]
    log['ds_shrub_fix'] = dict(st); log['ds_shrub_drop'] = sorted(map(str, drop))[:40]

def _rz_to(d):
    d = np.asarray(d, float); d = d / max(np.linalg.norm(d), 1e-9); z = np.array([0, 0, 1.0]); v = np.cross(z, d); c = float(z @ d)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)

def bare_low(C, o, BZ, foot):
    return False

def bare_sticks(o, C, BZ):

    trs = [p for p in o['parts'] if p.get('role') == 'trunk']; crs = [p for p in o['parts'] if p.get('role') == 'crown' or p.get('shape') in ('ell', 'cone')]
    if not trs or not crs:
        return False
    tr = trs[0]; cp = max(crs, key=lambda p: float(np.prod(np.abs(p['size'])))); c = np.asarray(cp['center'], float); sz = np.abs(np.asarray(cp['size'], float))
    foot = float(np.asarray(MP.corners(tr))[:, 2].min()); top = float(c[2] + sz[2] / 2); zb = float(c[2] - sz[2] / 2); H = top - foot
    if H < 2.5:
        return False
    txy = np.asarray(tr['center'][:2], float); dtr = float(max(abs(tr['size'][0]), 0.2)); ztr = foot + max(zb - foot, 0.0) + 0.35 * (top - zb)
    R0 = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
    parts = [dict(shape='cyl', role='trunk', center=[float(txy[0]), float(txy[1]), float((foot + ztr) / 2)], size=[dtr, dtr, float(ztr - foot)], R=R0)]
    rx, ry = sz[0] / 2 * 0.8, sz[1] / 2 * 0.8; Rc = np.asarray(cp.get('R', np.eye(3)), float)
    for k in range(4):
        a = np.pi / 4 + k * np.pi / 2; e = c + Rc @ np.array([rx * np.cos(a), ry * np.sin(a), 0.0]); e[2] = top - 0.25 * (top - zb)
        b0 = np.array([txy[0], txy[1], ztr - 0.3 * (ztr - foot) * (k % 2) * 0.3]); d = e - b0; L = float(np.linalg.norm(d))
        if L < 0.5:
            continue
        mid = (b0 + e) / 2; db = max(0.12, 0.45 * dtr)
        parts.append(dict(shape='cyl', role='branch', center=[float(x) for x in mid], size=[db, db, L], R=_rz_to(d).tolist()))
        d2 = np.array([d[0] * 0.3, d[1] * 0.3, abs(d[2]) + 0.5 * L]); L2 = 0.5 * L; m2 = e + d2 / np.linalg.norm(d2) * L2 / 2
        parts.append(dict(shape='cyl', role='twig', center=[float(x) for x in m2], size=[0.06, 0.06, float(L2)], R=_rz_to(d2).tolist()))
    o['parts'] = parts; LV.refit_box(o)
    for it in (o.get('obj_tmpl') or {}).get('items', []):
        it['how'] = str(it.get('how', '')) + ' + bare sticks (v8j)'
    return True

def walk_union(S):
    ps = []
    for o in S['objects']:
        if 'poly' in o and WALK_RE.search(str(o.get('category', ''))):
            try:
                q = Polygon([tuple(v[:2]) for v in o['poly']])
                if q.is_valid and q.area > 0.5:
                    ps.append(q)
            except Exception:
                pass
    return unary_union(ps) if ps else None

def crown_fp(f, scale=1.0):
    from shapely import affinity
    e = Point(0, 0).buffer(1.0, 32)
    e = affinity.scale(e, f['L'] / 2 * scale, f['W'] / 2 * scale)
    e = affinity.rotate(e, f['yaw'], use_radians=True)
    return affinity.translate(e, float(f['cxy'][0]), float(f['cxy'][1]))

def hw_keep(f):

    return f

def hw_keep_shrink(f):
    if f.get('sub') == 'palm':
        return f
    ch = f['top'] - f['zb']; w = max(f['L'], f['W'])
    if ch < HW_MIN * w:
        k = max(ch / (HW_MIN * w), F.CROWN_MIN / max(w, 1e-6))
        f = dict(f, L=f['L'] * k, W=f['W'] * k)
    return f

def thicken(f, BZ, WK, rec):

    if f.get('sub') == 'palm':
        return f
    ch = f['top'] - f['zb']; w = max(f['L'], f['W'])
    if ch >= HW_MIN * w:
        return f
    lo = max(f.get('cbL', f['zb']) - THICK_D, f['foot'] + 2.0)
    fp = crown_fp(f)
    if BZ is not None and fp.intersection(BZ).area > F.BLOCK_A:
        lo = max(lo, f['foot'] + ROAD_CLR)
    if WK is not None and fp.intersection(WK).area > F.BLOCK_A:
        lo = max(lo, f['foot'] + WALK_CLR)
    zb = max(lo, f['top'] - HW_MIN * w)
    if zb < f['zb'] - 0.05:
        rec.setdefault('enforced', []).append(dict(thicken=round(f['zb'] - zb, 2))); f = dict(f, zb=zb)
    return f

def tree_candidates_v8(S, C, Xs, sem, cls, log):

    import collections as _co
    vi = cls.index('vegetation') if 'vegetation' in cls else -1
    V = Xs[sem == vi]
    if C.has_seg:
        Vs = C.P[np.isin(C.seg, [15, 16])]
        log['n_seg_veg'] = int(len(Vs)); V = np.r_[V, Vs] if len(V) else Vs
    if not len(V):
        return []
    h = V[:, 2] - C.ground(V[:, :2]); V = V[h > ZMIN_RF]
    cov = []
    for o in S['objects']:
        if MV.is_veg(o) or F.is_tree_ent(o):
            for p in LV.crowns_of(o) or MP.prim_list(o):
                cov.append(F.ell_fp(p, F.COVER_PAD)[0])
    from shapely import contains_xy
    if cov and len(V):
        U = unary_union(cov); V = V[~contains_xy(U, V[:, 0], V[:, 1])]
    fps = F.solid_fps(S)
    if fps and len(V):
        bad = np.zeros(len(V), bool)
        for f in fps:
            b = f.bounds; m = (V[:, 0] >= b[0]) & (V[:, 0] <= b[2]) & (V[:, 1] >= b[1]) & (V[:, 1] <= b[3])
            if m.any():
                bad[np.where(m)[0][contains_xy(f, V[m, 0], V[m, 1])]] = True
        V = V[~bad]
    if C.kcam is not None and len(V):
        V = V[C.kcam.query(V[:, :2])[0] <= F.MAX_PATH]
    log['n_uncovered_veg'] = int(len(V))
    if len(V) < MINPTS_RF:
        return []
    lo = V[:, :2].min(0) - 1; ij = np.floor((V[:, :2] - lo) / F.CELL).astype(int)
    G = np.zeros(ij.max(0) + 2, bool); G[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(G, structure=np.ones((3, 3))); pl = lab[ij[:, 0], ij[:, 1]]
    TOPG = np.full(G.shape, -1e9); np.maximum.at(TOPG, (ij[:, 0], ij[:, 1]), V[:, 2])
    out = []; nval = 0
    for k in range(1, n + 1):
        m = pl == k
        if m.sum() < MINPTS_RF:
            continue
        P = V[m]; cij = ij[m]
        uc = np.unique(cij, axis=0); cells = sorted(((tuple(c), TOPG[c[0], c[1]]) for c in uc), key=lambda t: -t[1]); peaks = []; pz = []
        for (a, b), z in cells:
            xy = lo + (np.array([a, b]) + 0.5) * F.CELL; ok = True
            for q, zq in zip(peaks, pz):
                d = float(np.linalg.norm(xy - q))
                if d < PEAK_SEP_RF:
                    ok = False; break
                if d < VALLEY_R:
                    ts = np.linspace(0, 1, max(3, int(d / F.CELL) * 2))[1:-1]
                    seg = [TOPG[tuple(np.clip(np.floor(((xy + t * (q - xy)) - lo) / F.CELL).astype(int), 0, np.array(G.shape) - 1))] for t in ts]
                    if min(seg) > min(z, zq) - VALLEY_D:
                        ok = False; nval += 1; break
            if ok:
                peaks.append(xy); pz.append(z)
        asg = cKDTree(np.array(peaks)).query(P[:, :2])[1]
        for j in range(len(peaks)):
            Q = P[asg == j]
            if len(Q) >= MINPTS_RF:
                out.append(Q)
    log['n_valley_merge'] = nval
    return out

def residual_clusters(S2, C, Xs, sem, cls, BZ, log):

    vi = cls.index('vegetation') if 'vegetation' in cls else -1
    V = Xs[sem == vi]
    if C.has_seg:
        Vs = C.P[np.isin(C.seg, [15, 16])]; V = np.r_[V, Vs] if len(V) else Vs
    if not len(V):
        return []
    g = C.ground(V[:, :2]); h = V[:, 2] - g; m = h > RES_HMIN; V = V[m]
    if C.kcam is not None and len(V):
        V = V[C.kcam.query(V[:, :2])[0] <= F.MAX_PATH]
    from shapely import contains_xy
    expl = np.zeros(len(V), bool)
    for o in S2['objects']:
        if not (MV.is_veg(o) or F.is_tree_ent(o)):
            continue
        for p in o.get('parts') or []:
            fp = F.ell_fp(p, RES_PAD)[0]
            Cn = np.asarray(MP.corners(p)); z0, z1 = Cn[:, 2].min() - RES_PAD, Cn[:, 2].max() + RES_PAD
            b = fp.bounds; mm = (V[:, 0] >= b[0]) & (V[:, 0] <= b[2]) & (V[:, 1] >= b[1]) & (V[:, 1] <= b[3]) & (V[:, 2] >= z0) & (V[:, 2] <= z1)
            if mm.any():
                j = np.nonzero(mm)[0]; expl[j[contains_xy(fp, V[j, 0], V[j, 1])]] = True
    V = V[~expl]
    if BZ is not None and len(V):
        hv = V[:, 2] - C.ground(V[:, :2]); V = V[~contains_xy(BZ, V[:, 0], V[:, 1]) | (hv >= ROAD_CLR + 0.3)]
    if BU[0] is not None and len(V):
        V = V[~contains_xy(BU[0], V[:, 0], V[:, 1])]
    log['n_residual_veg'] = int(len(V))
    if len(V) < MINPTS_RF:
        return []
    lo = V[:, :2].min(0) - 1; ij = np.floor((V[:, :2] - lo) / F.CELL).astype(int)
    G = np.zeros(ij.max(0) + 2, bool); G[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(G, structure=np.ones((3, 3))); pl = lab[ij[:, 0], ij[:, 1]]
    out = [V[pl == k] for k in range(1, n + 1) if (pl == k).sum() >= MINPTS_RF]
    return [q2 for Q in out for q in split_long(Q) for q2 in split_big(q)]

PA = [None]

def part_blocked(p):
    fp = F.ell_fp(p)[0]
    if BU[0] is not None and fp.intersection(BU[0]).area > 0.3:
        return True
    if PA[0] is not None and len(PA[0]):
        from shapely import contains_xy
        if contains_xy(fp.buffer(0.3), PA[0][:, 0], PA[0][:, 1]).any():
            return True
    return False

ROAD_CLR_MIN = 2.5

def road_clr(C, fp, BZ):

    try:
        reg = fp.intersection(BZ)
        if reg.is_empty or VEGC[0] is None:
            return ROAD_CLR
        V, kv = VEGC[0]; b = reg.bounds
        m = (V[:, 0] >= b[0]) & (V[:, 0] <= b[2]) & (V[:, 1] >= b[1]) & (V[:, 1] <= b[3])
        if m.sum() < 20:
            return ROAD_CLR
        from shapely import contains_xy
        Q = V[m]; Q = Q[contains_xy(reg, Q[:, 0], Q[:, 1])]
        if len(Q) < 20:
            return ROAD_CLR
        h = Q[:, 2] - C.ground(Q[:, :2]); h = h[h > 0.5]
        if len(h) < 20:
            return ROAD_CLR
        return float(min(ROAD_CLR, max(ROAD_CLR_MIN, np.percentile(h, 5) - 0.2)))
    except Exception:
        return ROAD_CLR

def lid_g(C, xy):
    return float(C.ground(np.asarray(xy, float)[None])[0])

def foot_at(S, C, xy):

    zs = F.ground_slab(S, C, xy)
    return max(min(zs, lid_g(C, xy)), zs - 1.2)

def build_tree_lobed(sub, f, nid):

    o = F.build_tree(sub, f, nid)
    if sub == 'palm':
        return o
    h = f['top'] - f['zb']; wl = h / HW_MIN
    if h >= HW_MIN * max(f['L'], f['W']) - 1e-6:
        return o
    cr = [p for p in o['parts'] if p.get('role') == 'crown']
    if len(cr) != 1:
        return o
    cp = cr[0]; c = np.asarray(cp['center'], float); R = np.asarray(cp.get('R', np.eye(3)), float)
    nL = max(1, int(math.ceil(f['L'] / wl - 1e-6))); nW = max(1, int(math.ceil(f['W'] / wl - 1e-6)))
    lL, lW = f['L'] / nL, f['W'] / nW; lobes = []
    for i in range(nL):
        for j in range(nW):
            u = -f['L'] / 2 + (i + 0.5) * lL; v = -f['W'] / 2 + (j + 0.5) * lW
            if nL * nW > 2 and (u / (f['L'] / 2)) ** 2 + (v / (f['W'] / 2)) ** 2 > 1.0:
                continue
            xy = c + R @ np.array([u, v, 0.0])
            q = copy.deepcopy(cp); q['center'] = [float(xy[0]), float(xy[1]), float(c[2])]
            q['size'] = [float(min(lL * 1.1, wl)), float(min(lW * 1.1, wl)), float(cp['size'][2])]
            if part_blocked(q):
                continue
            lobes.append(q)
    if not lobes:
        return o
    o['parts'] = [p for p in o['parts'] if p is not cp] + lobes; LV.refit_box(o)
    o['obj_tmpl']['items'][0]['lobes'] = len(lobes)
    return o

def lobes_of(S, C, Q, BZ, WK, VB):

    c0 = np.median(Q[:, :2], 0); A = Q[:, :2] - c0
    ev, evec = np.linalg.eigh(np.cov(A.T)) if len(A) > 2 else (np.ones(2), np.eye(2))
    ax = evec[:, int(np.argmax(ev))]; yaw = float(np.arctan2(ax[1], ax[0]))
    Rz = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]); Lc = A @ Rz
    l0, l1 = np.percentile(Lc[:, 0], [3, 97]); w0, w1 = np.percentile(Lc[:, 1], [3, 97])
    L = float(l1 - l0) + 0.5; W = float(w1 - w0) + 0.5; cxy = c0 + Rz @ np.array([(l0 + l1) / 2, (w0 + w1) / 2])
    g = float(np.median(C.ground(Q[:, :2]))); zb = float(np.percentile(Q[:, 2], 5)); top = float(np.percentile(Q[:, 2], 98)) + 0.2
    f = dict(L=L, W=W, yaw=yaw, cxy=cxy); fp = crown_fp(f)
    if BZ is not None and fp.intersection(BZ).area > F.BLOCK_A:
        zb = max(zb, g + road_clr(C, fp, BZ))
    if WK is not None and fp.intersection(WK).area > F.BLOCK_A:
        zb = max(zb, g + WALK_CLR)
    for bp, z0, z1 in VB:
        if z1 > zb - 0.05 and z0 < top and fp.intersects(bp):
            zb = max(zb, z1 + VEH_PAD)
    h = top - zb
    if h < LOBE_MINH:
        return []
    wl = min(h / HW_MIN, LOBE_MAX); W = min(W, wl); n = max(1, int(math.ceil(L / wl - 0.15))); ll = min(L / n, wl)
    R3 = [[float(np.cos(yaw)), float(-np.sin(yaw)), 0.0], [float(np.sin(yaw)), float(np.cos(yaw)), 0.0], [0.0, 0.0, 1.0]]
    out = []
    for i in range(n):
        t = l0 + (i + 0.5) * (l1 - l0) / n; xy = c0 + Rz @ np.array([t, (w0 + w1) / 2])
        out.append(dict(shape='ell', role='crown', center=[float(xy[0]), float(xy[1]), float((zb + top) / 2)], size=[float(ll), float(W), float(h)], R=R3))
    return out

def build_shrub(S, C, Q, nid):

    c0 = np.median(Q[:, :2], 0); A = Q[:, :2] - c0
    ev, evec = np.linalg.eigh(np.cov(A.T)) if len(A) > 2 else (np.ones(2), np.eye(2))
    ax = evec[:, int(np.argmax(ev))]; yaw = float(np.arctan2(ax[1], ax[0]))
    Rz = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]); Lc = A @ Rz
    l0, l1 = np.percentile(Lc[:, 0], [3, 97]); w0, w1 = np.percentile(Lc[:, 1], [3, 97])
    L = float(l1 - l0) + 0.3; W = float(w1 - w0) + 0.3; cxy = c0 + Rz @ np.array([(l0 + l1) / 2, (w0 + w1) / 2])
    zg = F.ground_slab(S, C, cxy); top = float(np.percentile(Q[:, 2], SHRUB_P)); hh = max(top - zg, 0.3)
    R3 = [[float(np.cos(yaw)), float(-np.sin(yaw)), 0.0], [float(np.sin(yaw)), float(np.cos(yaw)), 0.0], [0.0, 0.0, 1.0]]
    p = dict(shape='ell', center=[float(cxy[0]), float(cxy[1]), float(zg + hh / 2)], size=[L, W, float(hh)], R=R3)
    o = dict(id=nid, category='shrub', kind='static', boxes=[dict(frame=-1, center=list(p['center']), size=list(p['size']), R=R3)], parts=[p],
             provenance=f'fitted: residual LiDAR vegetation not explained by any tree / shrub ({NAME} v8b residual cover)')
    return o, dict(L=L, W=W, h=hh, cxy=cxy, zg=zg)

def ds_tree_bad(S, C, o, BZ, WK, VB, DRV, envf):

    crs = [p for p in LV.crowns_of(o)] or [p for p in o.get('parts') or [] if p.get('shape') in ('ell', 'cone')]
    trs = LV.trunks_of(o)
    if not crs:
        return 'no crown part'
    if o.get('id') in envf:
        return 'env D12'
    if trs:
        txy = np.asarray(trs[0]['center'], float)[:2]
        if DRV is not None and DRV.contains(Point(*map(float, txy))):
            return 'trunk on carriageway / ego corridor'
        foot = float(np.asarray(MP.corners(trs[0]))[:, 2].min())
    else:
        txy = np.asarray(crs[0]['center'], float)[:2]; foot = float(C.ground(txy[None])[0])
    palm = F.is_palm(o)
    tm = [str(it.get('template', '')) for it in (o.get('obj_tmpl') or {}).get('items', [])]
    if any('bare' in t for t in tm) or re.search('bare|dead|brown', str(o.get('category', '')), re.I):
        return None if not trs else ('low over carriageway' if bare_low(C, o, BZ, foot) else None)
    for p in crs:
        fp, z0, z1 = F.ell_fp(p)
        if BU[0] is not None and fp.intersection(BU[0]).area > 0.5:
            return 'crown in building'
        if BZ is not None and fp.intersection(BZ).area > F.BLOCK_A and z0 < max(foot, lid_g(C, np.asarray(fp.centroid.coords[0]))) + road_clr(C, fp, BZ):
            return 'low over carriageway'
        if WK is not None and fp.intersection(WK).area > F.BLOCK_A and z0 < foot + WALK_CLR:
            return 'low over walk'
        if any(zz1 > z0 and zz0 < z1 and fp.intersects(bp) for bp, zz0, zz1 in VB):
            return 'hits GT vehicle'
    cp = max(crs, key=lambda p: float(np.prod(np.abs(p['size']))))
    sz = np.abs(np.asarray(cp['size'], float)); w = float(max(sz[0], sz[1])); th = float(sz[2])
    cb = float(cp['center'][2] - sz[2] / 2 - foot)
    if not palm:
        pass
        if (cb > LOLLI_BASE and w < LOLLI_W) or (th < 0.25 * w and cb > 4.0):
            return 'lollipop'
        if cb < CB_MIN and trs:
            return 'crown base low'
        Ht = float(cp['center'][2] + sz[2] / 2 - foot)
        pass
    if VEGC[0] is None:
        V, kv, _ = TH.veg_cloud(C, C.key); VEGC[0] = (V, kv)
    V, kv = VEGC[0]
    if trs:
        r = TH.profile(C, V, kv, o)
        if r and r.get('flag') == 'LOW':
            return 'C7 LOW'
    if kv is not None:
        c = np.asarray(cp['center'], float); idx = kv.query_ball_point(c[:2], w / 2 + 1.0)
        if len(idx) >= MINPTS_RF:
            Q = V[np.asarray(idx)]; Q = Q[(Q[:, 2] > c[2] - sz[2] / 2 - 1.0) & (Q[:, 2] < c[2] + sz[2] / 2 + 1.0)]
            if len(Q) >= MINPTS_RF:
                ext = np.percentile(Q[:, :2], 97, 0) - np.percentile(Q[:, :2], 3, 0)
                if w > OVERSIZE * float(max(ext)) + 0.5:
                    return 'oversize vs LiDAR'

        c = np.asarray(cp['center'], float); idx = kv.query_ball_point(c[:2], w / 2 + 0.5)
        Q = V[np.asarray(idx, int)] if len(idx) else V[:0]
        Q = Q[(Q[:, 2] > c[2] - sz[2] / 2 - 0.5) & (Q[:, 2] < c[2] + sz[2] / 2 + 0.5)] if len(Q) else Q
        insens = C.kcam is None or float(C.kcam.query(c[:2])[0]) <= F.MAX_PATH
        pass
    return None

def split_big(Q):

    if len(Q) < 2 * F.MIN_PTS:
        return [Q]
    lo, hi = np.percentile(Q[:, :2], [3, 97], axis=0); ext = hi - lo
    if min(ext) <= SPLIT_L:
        return [Q]
    from scipy.cluster.vq import kmeans2
    k = int(min(12, max(2, round(ext[0] * ext[1] / (SPLIT_STEP * SPLIT_STEP)))))
    _, lab = kmeans2(Q[:, :2].astype(float), k, minit='++', seed=7)
    return [Q[lab == j] for j in range(k) if (lab == j).sum() >= MINPTS_RF]

def split_long(Q):

    A = Q[:, :2] - Q[:, :2].mean(0)
    if len(A) < 3:
        return [Q]
    ev, evec = np.linalg.eigh(np.cov(A.T)); t = A @ evec[:, int(np.argmax(ev))]
    lo, hi = np.percentile(t, [3, 97]); ext = hi - lo
    if ext <= SPLIT_L:
        return [Q]
    k = int(math.ceil(ext / SPLIT_STEP)); edges = np.linspace(lo, hi, k + 1); edges[0], edges[-1] = -1e9, 1e9
    out = [Q[(t >= edges[j]) & (t < edges[j + 1])] for j in range(k)]
    return [q for q in out if len(q) >= MINPTS_RF]

VEGC = [None]

def crown_block(S, C, f, nid='probe'):

    if VEGC[0] is None:
        V, kv, _ = TH.veg_cloud(C, C.key); VEGC[0] = (V, kv)
    V, kv = VEGC[0]
    o = F.build_tree(f.get('sub', 'broadleaf'), f, nid)
    r = TH.profile(C, V, kv, o)
    if not r or 'cb_L' not in r:
        return None
    return r

def lift_base(S, C, f, rec):

    for _ in range(2):
        r = crown_block(S, C, f)
        if r and 'cb_L' in r:
            f = dict(f, cbL=r['g'] + r['cb_L'])
        if not r or r.get('flag') != 'LOW':
            return f
        cb = r['g'] + r['cb_L']
        if f['top'] - cb < MIN_CROWN_H:
            f = dict(f, top=max(f['top'], r['g'] + r['top_L'] + 0.2))
        if f['top'] - cb < MIN_CROWN_H:
            return f
        f = hw_keep(dict(f, zb=cb)); rec.setdefault('enforced', []).append(dict(lidar_base=round(r['cb_L'], 2)))
    return f

C_ = [None]
BU = [None]

def shift_off(f, BZ):
    fp = crown_fp(f); ov = fp.intersection(BZ)
    if ov.area <= F.BLOCK_A:
        return None
    u = np.array(fp.centroid.coords[0]) - np.array(ov.centroid.coords[0]); nu = float(np.linalg.norm(u))
    if nu < 1e-3:
        t = np.asarray(f['txy'], float) - np.asarray(f['cxy'], float); nu = float(np.linalg.norm(t))
        if nu < 1e-3:
            return None
        u = t
    u = u / nu; rmin = min(f['L'], f['W']) / 2; c0 = np.asarray(f['cxy'], float); tx = np.asarray(f['txy'], float)
    for d in np.arange(0.25, max(f['L'], f['W']) + 0.01, 0.25):
        c = c0 + u * d
        if np.linalg.norm(c - tx) > SHIFT_TR * rmin:
            return None
        f2 = dict(f, cxy=c); fp2 = crown_fp(f2)
        if BU[0] is not None and fp2.intersection(BU[0]).area > 0.5:
            return None
        if fp2.intersection(BZ).area <= F.BLOCK_A:
            return f2
    return None

def enforce(f, BZ, WK, VB, rec):

    for _ in range(12):
        fp = crown_fp(f)
        if BU[0] is not None and fp.intersection(BU[0]).area > 0.5:
            if max(f['L'], f['W']) * 0.85 < F.CROWN_MIN:
                rec['why'] = 'crown inside a building (tree_carve)'; return None
            h = f['top'] - f['zb']; f = dict(f, L=f['L'] * 0.85, W=f['W'] * 0.85, zb=f['top'] - max(MIN_CROWN_H, h * 0.85))
            rec.setdefault('enforced', []).append(dict(bld_shrink=0.85)); continue
        if PA[0] is not None and len(PA[0]):
            from shapely import contains_xy
            inp = contains_xy(fp.buffer(0.3), PA[0][:, 0], PA[0][:, 1])
            if inp.any():
                if max(f['L'], f['W']) * 0.85 < F.CROWN_MIN:
                    rec['why'] = 'crown encloses a pole shaft (D16)'; return None
                h = f['top'] - f['zb']; f = dict(f, L=f['L'] * 0.85, W=f['W'] * 0.85, zb=f['top'] - max(MIN_CROWN_H, h * 0.85))
                rec.setdefault('enforced', []).append(dict(pole_shrink=0.85)); continue
        need = f['zb']
        if BZ is not None and fp.intersection(BZ).area > F.BLOCK_A:

            need = max(need, max(f['foot'], lid_g(C_[0], f['cxy'])) + road_clr(C_[0], fp, BZ))
        if WK is not None and fp.intersection(WK).area > F.BLOCK_A:
            need = max(need, f['foot'] + WALK_CLR)
        for bp, z0, z1 in VB:
            if z1 > f['zb'] - 0.05 and z0 < f['top'] and fp.intersects(bp):
                need = max(need, z1 + VEH_PAD)
        if need <= f['zb'] + 1e-3:
            return f
        h0 = f['top'] - f['zb']; h1 = f['top'] - need
        if need > f['zb'] + 1e-3 and h1 < MIN_CROWN_H and not rec.get('shift_tried') and BZ is not None:

            rec['shift_tried'] = True; f2 = shift_off(f, BZ)
            if f2 is not None:
                rec.setdefault('enforced', []).append(dict(shift=round(float(np.linalg.norm(np.asarray(f2['cxy']) - np.asarray(f['cxy']))), 2)))
                f = f2; continue
        if h1 < MIN_CROWN_H:

            if not rec.get('offroad_tried') and BZ is not None and not BZ.contains(Point(*map(float, f['txy']))):
                rec['offroad_tried'] = True
                r = float(BZ.distance(Point(*map(float, f['txy'])))) - 0.2
                r0 = max(f['L'], f['W']) / 2
                if 2 * r >= F.CROWN_MIN and r < r0:
                    s = r / r0; hh = max(MIN_CROWN_H, h0 * s)
                    f = dict(f, cxy=np.asarray(f['txy'], float).copy(), L=f['L'] * s, W=f['W'] * s, zb=max(f['zb'], f['top'] - hh))
                    rec.setdefault('enforced', []).append(dict(offroad=round(r, 2), scale=round(s, 2)))
                    continue
            rec['why'] = f'clearance: crown {h1:.1f} m after raising the bottom to {need - f["foot"]:.1f} m'; return None
        f = dict(f, zb=need)
        rec.setdefault('enforced', []).append(dict(zb=round(need - f['foot'], 2), lobed=bool(h1 < HW_MIN * max(f['L'], f['W']))))
    rec['why'] = 'clearance not converged'; return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--outdir', required=True); a = ap.parse_args()
    t0 = time.time(); S0 = json.load(open(a.inp)); key = a.key
    ds_trees = [o for o in S0['objects'] if F.is_tree_ent(o)]
    S = copy.deepcopy(S0); S['objects'] = [o for o in S['objects'] if not F.is_tree_ent(o)]
    C = MP.Ctx(S, key); Xs, sem, cls = F.sem_cloud(key)
    log = dict(module=NAME, key=key, inp=a.inp, n_ds_trees=len(ds_trees), trees=[], tree_rej=[], before=F.counts(S0))

    BW = []
    for o in S['objects']:
        c = F.cat(o)
        if 'poly' in o and o.get('height') and any(w in c for w in ('building', 'wall')):
            try:
                pg = Polygon(np.asarray(o['poly'], float)[:, :2]); pg = pg if pg.is_valid else pg.buffer(0)
                z0 = float(np.min(np.asarray(o['poly'], float)[:, 2])) if np.asarray(o['poly']).shape[1] > 2 else 0.0
                if not pg.is_empty:
                    BW.append((pg.buffer(max(float(o.get('thickness') or 0), 0.2) / 2 + 0.1), z0 + float(o['height'])))
            except Exception:
                pass
    vi = cls.index('vegetation') if 'vegetation' in cls else -1
    if BW and vi >= 0:
        from shapely import contains_xy
        sem = sem.astype(np.int32); iv = np.nonzero(sem == vi)[0]
        for pg, top in BW:
            b = pg.bounds; X = Xs[iv]
            m = (X[:, 0] >= b[0]) & (X[:, 0] <= b[2]) & (X[:, 1] >= b[1]) & (X[:, 1] <= b[3]) & (X[:, 2] < top + WALL_PAD)
            if m.any():
                j = np.nonzero(m)[0]; j = j[contains_xy(pg, X[j, 0], X[j, 1])]; sem[iv[j]] = -1
    bps = []
    for o in S['objects']:
        if 'building' not in F.cat(o):
            continue
        try:
            if 'poly' in o:
                pg = Polygon(np.asarray(o['poly'], float)[:, :2]); pg = pg if pg.is_valid else pg.buffer(0)
            else:
                pg = MP.footprint(o)
            if pg is not None and not pg.is_empty and pg.area > 0:
                bps.append(pg)
        except Exception:
            pass

    BU[0] = unary_union([p.convex_hull.buffer(1.0) for p in bps]) if bps else None
    from shapely.strtree import STRtree as _ST
    BWT = _ST([p for p, _ in BW]) if BW else None
    ax = MP.existing_axes(S); kax = cKDTree(np.array(ax)) if ax else None
    BZ = None
    try:
        SC = L7.Scene(S, key); BZ = unary_union([g for g in (SC.road, SC.camz) if g is not None and not g.is_empty])
    except Exception as e:
        log['bz_err'] = str(e)[:200]
    if BZ is None or BZ.is_empty:
        BZ = C.drive
    C_[0] = C
    try:
        from shapely.geometry import LineString as _LS2
        _cm = [np.asarray(fr['c2w'], float)[:3, 3][:2] for fr in S.get('frames', []) if 'c2w' in fr]
        if len(_cm) >= 2:
            BZ = _LS2(_cm).buffer(3.5) if BZ is None else BZ.union(_LS2(_cm).buffer(3.5))
    except Exception as e:
        log['cor_err'] = str(e)[:200]
    WK = walk_union(S); VB = veh_boxes(S0); log['n_veh_boxes'] = len(VB)

    BZ_[0], WK_[0], VB_[0] = BZ, WK, VB; KB_[0] = BZ
    try:
        fix_ds_shrubs(S, C, log)
    except Exception as e:
        import traceback; log['ds_shrub_err'] = traceback.format_exc()[-400:]

    DRV = C.drive.buffer(TRUNK_OUT) if C.drive is not None else C.drive_er
    try:
        from shapely.geometry import LineString as _LS
        _cams = [np.asarray(fr['c2w'], float)[:3, 3][:2] for fr in S.get('frames', []) if 'c2w' in fr]
        if len(_cams) >= 2:
            _ego = _LS(_cams).buffer(EGO_COR); DRV = _ego if DRV is None else DRV.union(_ego)
    except Exception as e:
        log['ego_cor_err'] = str(e)[:200]

    if not HYBRID:
        log['hybrid'] = 'off'
    else:
        envf = {i for ids in F.env_flags(S0, C) for i in ids}; keep = []; tri = {}
        for o in ds_trees:
            why = ds_tree_bad(S, C, o, BZ, WK, VB, DRV, envf)
            tri[why or 'kept'] = tri.get(why or 'kept', 0) + 1
            if why is None:
                keep.append(o)
        log['ds_triage'] = tri
        if keep:
            gk0 = F.MV.gate_items(S0); gk1 = F.MV.gate_items(dict(S, objects=S['objects'] + keep))
            badk = {i for (i, c), n in gk1.items() if n > gk0.get((i, c), 0)}
            if badk:
                log['ds_kept_gate_drop'] = sorted(map(str, badk)); keep = [o for o in keep if o['id'] not in badk]
        kid = {o['id'] for o in keep}
        keep = [copy.deepcopy(o) for o in keep]; nb = 0
        for o in keep:
            if any('bare' in str(it.get('template', '')) for it in (o.get('obj_tmpl') or {}).get('items', [])):
                nb += bare_sticks(o, C, BZ)
        log['bare_sticks'] = nb
        S['objects'] = S['objects'] + keep
        ds_trees = [o for o in ds_trees if o['id'] not in kid]; log['n_ds_kept'] = len(keep)
        ax = MP.existing_axes(S); kax = cKDTree(np.array(ax)) if ax else None
    _sfp = F.solid_fps
    F.solid_fps = lambda S_, extra_pred=None: [f for f in _sfp(dict(S_, objects=[o for o in S_['objects'] if 'poly' not in o]), extra_pred)]
    _ps, _zm, _mp = F.PEAK_SEP, F.TREE_ZMIN, F.MIN_PTS; F.PEAK_SEP = PEAK_SEP_RF; F.TREE_ZMIN = ZMIN_RF; F.MIN_PTS = MINPTS_RF
    try:
        cands = tree_candidates_v8(S, C, Xs, sem, cls, log)
    finally:
        F.solid_fps = _sfp; F.PEAK_SEP = _ps; F.TREE_ZMIN = _zm; F.MIN_PTS = _mp
    n0 = len(cands); cands = [q2 for Q in cands for q in split_long(Q) for q2 in split_big(q)]; log['n_cand_raw'] = n0; log['n_cand_split'] = len(cands)
    pax = []
    for o in S['objects']:
        if re.search(r'pole|signal|traffic light|lamp|sign', F.cat(o)) and not F.is_tree_ent(o):
            for p in o.get('parts') or []:
                sz = np.abs(np.asarray(p.get('size', [0, 0, 0]), float))
                if p.get('shape') in ('cyl', 'box') and sz[2] >= 2.0 and max(sz[0], sz[1]) <= 0.6:
                    pax.append(np.asarray(p['center'], float)[:2])
    PA[0] = np.array(pax) if pax else None; log['n_pole_shafts'] = len(pax)
    new = []; placed = []; vpts = LV.load_pts(key); deferred = []
    def place(i, f, rec):
            f = hw_keep(thicken(lift_base(S, C, f, rec), BZ, WK, rec))
            f = enforce(f, BZ, WK, VB, rec)
            if f is None:
                log['tree_rej'].append(rec); return None
            if f['zb'] - f['foot'] < CB_MIN:
                if f['top'] - (f['foot'] + CB_TGT) < MIN_CROWN_H:
                    log['tree_rej'].append(dict(rec, why='crown base low: crown < MIN_CROWN_H after raising to CB_TGT')); return None
                rec.setdefault('enforced', []).append(dict(cb_raise=round(CB_TGT - (f['zb'] - f['foot']), 2))); f = dict(f, zb=f['foot'] + CB_TGT)
            H = f['top'] - f['foot']; sub = 'broadleaf'; zbr = (f['zb'] - f['foot']) / max(H, 1e-6)
            thin = F.palm_trunk_thin(C, f['txy'], f['foot'], f['zb'])
            if H >= F.PALM_H and zbr >= F.PALM_ZB and max(f['L'], f['W']) <= F.PALM_W and thin is not None and thin <= F.PALM_TRUNK_FRAC:
                sub = 'palm'
            if sub != 'palm':

                cb = f['zb'] - f['foot']; w = max(f['L'], f['W']); th = f['top'] - f['zb']
                if (cb > LOLLI_BASE and w < LOLLI_W) or (th < 0.25 * w and cb > 4.0):
                    log['tree_rej'].append(dict(rec, why=f'lollipop: base {cb:.1f} m crown {w:.1f}x{th:.1f} m')); return None
            f['why'] = f'H {H:.1f} zb/H {zbr:.2f} crown {max(f["L"], f["W"]):.1f}'
            f['sub'] = sub; FITS[f'rf_tree_{i:03d}'] = f
            o = build_tree_lobed(sub, f, f'rf_tree_{i:03d}')
            o['obj_tmpl']['items'][0]['how'] = 'refit_lidar_profile'
            for p in o['parts']:
                if p.get('role') == 'trunk':
                    p['center'][2] -= TRUNK_SINK / 2; p['size'][2] += TRUNK_SINK
            LV.refit_box(o)
            o['provenance']['position'] = f'observed: photo-sem / seg vegetation LiDAR cluster, full refit ({NAME})'
            pg = F.pregate_tree(S, C, o, vpts)
            if pg == 'slab vs LiDAR ground > 0.5 m':

                tr = [p for p in o['parts'] if p.get('role') == 'trunk']
                if tr:
                    xy = np.asarray(tr[0]['center'], float)[:2]; zt = float(np.asarray(MP.corners(tr[0]))[:, 2].min())
                    zs = MV.slab_z(MV.raster(S, C.key), xy)
                    if zs is not None and zt <= min(zs, lid_g(C, xy)) + 0.05:
                        pg = None; rec['spans_grounds'] = round(float(zs - lid_g(C, xy)), 2)
            if pg:
                log['tree_rej'].append(dict(rec, why=pg)); return None
            rec.update(id=o['id'], sub=sub, H=round(H, 1), L=round(f['L'], 1), W=round(f['W'], 1), zb=round(f['zb'] - f['foot'], 1))
            log['trees'].append(rec); return o

    def settle(Sb, new, base_f):
        nid = {o['id'] for o in new}; shr = {}
        for _ in range(6):
            S1 = dict(S, objects=Sb['objects'] + new)
            bad = {i for ids in F.env_flags(S1, C) if ids not in base_f for i in ids if i in nid}
            if not bad:
                break
            drop = set()
            for i in bad:
                shr[i] = shr.get(i, 0) + 1; f = FITS.get(i)
                if f is None or shr[i] > 3 or max(f['L'], f['W']) * 0.4 < F.CROWN_MIN:
                    drop.add(i); continue
                h = f['top'] - f['zb']; oo = next((o for o in new if o['id'] == i), None)
                why = F.env_over(C, oo) if oo is not None else None; log.setdefault('env_why', []).append(dict(id=i, why=why))
                m1 = re.match(r'top ([-\d.]+) over sensor p97 ([-\d.]+)', str(why or ''))
                m2 = re.match(r'crown ([-\d.]+) > 2 x sensor width ([-\d.]+)', str(why or ''))
                if m1:
                    nt = float(m1.group(2)) + 1.0; f = hw_keep(dict(f, top=nt, zb=min(f['zb'], nt - MIN_CROWN_H)))
                else:
                    k = 0.75
                    if m2:
                        k = min(0.9, max(0.4, 1.4 * float(m2.group(2)) / max(float(m2.group(1)), 1e-6)))
                    f = dict(f, L=f['L'] * k, W=f['W'] * k, zb=f['top'] - max(MIN_CROWN_H, h * k))
                rr = {}; f = enforce(f, BZ_[0], WK_[0], VB_[0], rr) if BZ_[0] is not None or VB_[0] else f
                if f is None:
                    drop.add(i); continue
                FITS[i] = f
                o2 = build_tree_lobed(f['sub'], f, i); o2['obj_tmpl']['items'][0]['how'] = 'refit_lidar_profile (env shrink)'
                for p in o2['parts']:
                    if p.get('role') == 'trunk':
                        p['center'][2] -= TRUNK_SINK / 2; p['size'][2] += TRUNK_SINK
                LV.refit_box(o2)
                new = [o2 if o['id'] == i else o for o in new]
            log['tree_rej'] += [dict(r, why='eval env (scene instance)') for r in log['trees'] if r.get('id') in drop]
            log['trees'] = [r for r in log['trees'] if r.get('id') not in drop]
            new = [o for o in new if o['id'] not in drop]; nid -= drop
        log.setdefault('env_shrunk', {}).update({k: v for k, v in shr.items() if k in nid})
        return new

    for i, Q in enumerate(sorted(cands, key=lambda q: -len(q))):
        f = F.fit_tree(S, C, Q); f['foot'] = foot_at(S, C, f['txy']); rec = dict(xy=[round(float(f['txy'][0]), 2), round(float(f['txy'][1]), 2)], n=f['n'])
        H = f['top'] - f['foot']; cd = f['top'] - f['zb']; why = None
        if f['n'] < NEW_NMIN:
            why = 'small cluster (residual pass)'
        elif max(f['L'], f['W']) < F.CROWN_MIN or max(f['L'], f['W']) > F.CROWN_MAX:
            why = 'crown size'
        elif H < F.H_MIN or cd < 1.0:
            why = 'too low / flat'
        elif abs(lid_g(C, f['txy']) - f['g']) > 1.5:
            why = 'ground disagreement'
        elif kax is not None and kax.query(f['txy'])[0] < F.MATCH_R:
            why = 'existing trunk / pole axis'
        elif BWT is not None and any(BW[j][0].contains(Point(*map(float, f['txy']))) for j in BWT.query(Point(*map(float, f['txy'])))):
            why = 'trunk inside a building / wall footprint'
        elif any(np.linalg.norm(f['txy'] - q) < DUP_R for q in placed):

            c2 = np.asarray(f['cxy'], float)
            inb = BWT is not None and any(BW[j][0].contains(Point(*map(float, c2))) for j in BWT.query(Point(*map(float, c2))))
            if not inb and not any(np.linalg.norm(c2 - q) < DUP_R for q in placed) and (DRV is None or not DRV.contains(Point(*map(float, c2))))\
                    and abs(lid_g(C, c2) - f['g']) <= 1.5:
                f['txy'] = c2.copy(); f['foot'] = foot_at(S, C, c2); rec['dup_recentred'] = True
            else:
                deferred.append((i, f, dict(rec))); why = 'duplicate of a new tree (deferred)'
        elif DRV is not None and DRV.contains(Point(*map(float, f['txy']))):

            from shapely.ops import nearest_points
            q = nearest_points(DRV.boundary, Point(*map(float, f['txy'])))[0]
            v = np.array([q.x, q.y]) - f['txy']; nv = float(np.linalg.norm(v)); t2 = np.array([q.x, q.y]) + (v / nv * 0.4 if nv > 1e-6 else 0)
            r0 = max(f['L'], f['W']) / 2; dc = float(np.linalg.norm(np.asarray(f['cxy'], float) - t2))
            if not DRV.contains(Point(*map(float, t2))) and not crown_fp(f, 1.0).buffer(KERB_PAD).contains(Point(*map(float, t2)))\
                    and dc - 0.7 * min(f['L'], f['W']) / 2 <= r0:

                k = 0.7 * min(f['L'], f['W']) / 2 / max(dc, 1e-6); c2 = t2 + (np.asarray(f['cxy'], float) - t2) * k
                f['cxy'] = c2; rec['crown_to_kerb'] = round(dc * (1 - k), 2)
            if crown_fp(f, 1.0).buffer(KERB_PAD).contains(Point(*map(float, t2))) and not DRV.contains(Point(*map(float, t2))):
                f['txy'] = t2; f['foot'] = foot_at(S, C, t2); rec['trunk_moved'] = round(nv + 0.4, 2)
                if abs(lid_g(C, t2) - f['g']) > 1.5:
                    why = 'ground disagreement after the kerb move'
            else:
                why = 'trunk on the carriageway'
        if why:
            log['tree_rej'].append(dict(rec, why=why)); continue
        o = place(i, f, rec)
        if o is not None:
            new.append(o); placed.append(FITS[o['id']]['txy'])
    base_f = set(F.env_flags(S, C))
    new = settle(S, new, base_f)

    for j, o in enumerate(list(new)):
        f = FITS.get(o['id']); rr = {}
        if f is None:
            continue
        f2 = lift_base(S, C, f, rr)
        if f2 is f:
            continue
        o2 = build_tree_lobed(f2['sub'], f2, o['id']); o2['obj_tmpl']['items'][0]['how'] = 'refit_lidar_profile (lidar base)'
        for p in o2['parts']:
            if p.get('role') == 'trunk':
                p['center'][2] -= TRUNK_SINK / 2; p['size'][2] += TRUNK_SINK
        LV.refit_box(o2); o2['provenance']['position'] = o['provenance']['position']
        if not F.pregate_tree(S, C, o2, vpts):
            FITS[o['id']] = f2; new[j] = o2; log.setdefault('final_lift', []).append(o['id'])
    S1 = copy.deepcopy(S); S1['objects'] = S1['objects'] + new
    S2 = F.gate_filter(S, S1, {o['id'] for o in new}, log) if new else S1
    kept = [o for o in S2['objects'] if str(o.get('id', '')).startswith('rf_tree_')]

    if deferred:
        kxy = [FITS[o['id']]['txy'] for o in kept if o['id'] in FITS]; adds = []
        for i, f, rec in deferred:
            if any(np.linalg.norm(f['txy'] - q) < DUP_R for q in kxy) or (DRV is not None and DRV.contains(Point(*map(float, f['txy'])))):
                continue
            log['tree_rej'] = [r for r in log['tree_rej'] if not (r.get('xy') == rec.get('xy') and 'deferred' in str(r.get('why')))]
            o = place(i, f, rec)
            if o is not None:
                adds.append(o); kxy.append(FITS[o['id']]['txy'])
        log['n_dup_retry'] = len(adds)
        if adds:
            bf2 = set(F.env_flags(S2, C)); adds = settle(S2, adds, bf2)
            if adds:
                S3 = copy.deepcopy(S2); S3['objects'] = S3['objects'] + adds
                lg2 = {}; S2 = F.gate_filter(S2, S3, {o['id'] for o in adds}, lg2); log['gate_drop_retry'] = lg2.get('gate_drop')
        kept = [o for o in S2['objects'] if str(o.get('id', '')).startswith('rf_tree_')]

    try:
        RC = residual_clusters(S2, C, Xs, sem, cls, BZ, log) if RESIDUAL else []; adds = []; LOB = {}; shr = []; log['n_residual_clusters'] = len(RC); rrej = []
        kxy = [FITS[o['id']]['txy'] for o in kept if o['id'] in FITS]
        for j, Q in enumerate(sorted(RC, key=lambda q: -len(q))):
            gq = float(np.median(C.ground(Q[:, :2]))); top = float(np.percentile(Q[:, 2], 98)) - gq
            if top >= max(F.H_MIN, RES_TOP) and len(Q) >= RES_NMIN:
                f = F.fit_tree(S, C, Q); f['foot'] = foot_at(S, C, f['txy']); rec = dict(xy=[round(float(f['txy'][0]), 2), round(float(f['txy'][1]), 2)], n=f['n'], residual=True)
                why = None
                if max(f['L'], f['W']) < F.CROWN_MIN or max(f['L'], f['W']) > F.CROWN_MAX or f['top'] - f['zb'] < 1.0:
                    why = 'crown size / flat'
                elif abs(lid_g(C, f['txy']) - f['g']) > 1.5:
                    why = 'ground disagreement'
                if why is None and (DRV is not None and DRV.contains(Point(*map(float, f['txy'])))):
                    c2 = np.asarray(f['cxy'], float)
                    if not DRV.contains(Point(*map(float, c2))):
                        f['txy'] = c2.copy(); f['foot'] = foot_at(S, C, c2)
                    else:
                        why = 'trunk on the carriageway'
                if why is None and any(np.linalg.norm(f['txy'] - q) < 1.0 for q in kxy):
                    why = 'trunk on a kept trunk'
                if why is None:
                    o = place(5000 + j, f, rec)
                    if o is not None:
                        adds.append(o); kxy.append(FITS[o['id']]['txy']); continue
                    rrej.append(log['tree_rej'][-1].get('why') if log['tree_rej'] else '?')
                else:
                    rrej.append(why); log['tree_rej'].append(dict(rec, why='residual: ' + why))
            if top < SHRUB_HMIN:
                continue
            bq = float(np.percentile(Q[:, 2], 5)) - gq
            if bq >= 1.5:
                lb = [p for p in lobes_of(S, C, Q, BZ, WK, VB) if not part_blocked(p)]
                if lb:
                    cq = np.median(Q[:, :2], 0); best = None
                    for o in S2['objects'] + adds:
                        if not F.is_tree_ent(o):
                            continue
                        for p in LV.crowns_of(o):
                            dd = float(np.linalg.norm(np.asarray(p['center'][:2], float) - cq)) - max(abs(p['size'][0]), abs(p['size'][1])) / 2
                            if dd <= LOBE_D and (best is None or dd < best[0]):
                                best = (dd, o)
                    if best is not None:
                        LOB.setdefault(best[1]['id'], []).extend(lb); continue
                continue
            o, sf = build_shrub(S, C, Q, f'rf_shrub_{j:03d}')
            if sf['h'] > SHRUB_HMAX:
                p = o['parts'][0]; p['size'][2] = SHRUB_HMAX; p['center'][2] = sf['zg'] + SHRUB_HMAX / 2; o['boxes'][0] = dict(o['boxes'][0], center=list(p['center']), size=list(p['size']))
            fp = crown_fp(dict(L=sf['L'], W=sf['W'], yaw=float(np.arctan2(o['parts'][0]['R'][1][0], o['parts'][0]['R'][0][0])), cxy=sf['cxy']))
            if C.drive is not None and fp.intersection(C.drive).area > 0.3:
                for _k in range(4):
                    sf = dict(sf, L=sf['L'] * 0.85, W=sf['W'] * 0.85); fp = crown_fp(dict(L=sf['L'], W=sf['W'], yaw=float(np.arctan2(o['parts'][0]['R'][1][0], o['parts'][0]['R'][0][0])), cxy=sf['cxy']))
                    if fp.intersection(C.drive).area <= 0.3:
                        break
                p = o['parts'][0]; p['size'][0] = sf['L']; p['size'][1] = sf['W']; o['boxes'][0] = dict(o['boxes'][0], size=list(p['size']))
            z0 = sf['zg']; z1 = sf['zg'] + o['parts'][0]['size'][2]
            if max(sf['L'], sf['W']) < 0.6 or (DRV is not None and fp.intersection(DRV).area > 0.3) or F.ego_hit(S, C, o) > 0 or (BZ is not None and fp.intersection(BZ).area > 0.3)\
                    or any(zz1 > z0 and zz0 < z1 and fp.intersects(bp) for bp, zz0, zz1 in VB):
                continue
            zl = float(C.ground(np.asarray(sf['cxy'], float)[None])[0])
            if abs(sf['zg'] - zl) > 0.5:
                continue
            shr.append(o)
        log['residual_rej'] = dict(collections.Counter(re.sub(r'[-\d.]+', '#', str(x))[:40] for x in rrej))
        if adds:
            bf3 = set(F.env_flags(S2, C)); adds = settle(S2, adds, bf3)
        if LOB:
            g0l = F.MV.gate_items(dict(S2, objects=S2['objects'] + adds)); e0l = set(F.env_flags(dict(S2, objects=S2['objects'] + adds), C))
            back = {}
            for o in S2['objects'] + adds:
                if o.get('id') in LOB:
                    back[o['id']] = copy.deepcopy(o['parts']); o['parts'] = o['parts'] + LOB[o['id']]; LV.refit_box(o)
            S2x = dict(S2, objects=S2['objects'] + adds)
            g1l = F.MV.gate_items(S2x); e1l = {i for ids in F.env_flags(S2x, C) if ids not in e0l for i in ids}
            bad = {i for (i, c), n in g1l.items() if n > g0l.get((i, c), 0)} | e1l; rev = []
            for o in S2['objects'] + adds:
                if o.get('id') in back and o['id'] in bad:
                    o['parts'] = back[o['id']]; LV.refit_box(o); rev.append(o['id'])
            log['lobes_attached'] = {k: len(v) for k, v in LOB.items() if k not in rev}; log['lobes_reverted'] = rev
        allad = adds + shr
        if allad:
            S3 = copy.deepcopy(S2); S3['objects'] = S3['objects'] + allad
            lg3 = {}; S2 = F.gate_filter(S2, S3, {o['id'] for o in allad}, lg3); log['gate_drop_residual'] = lg3.get('gate_drop')
        ids2 = {o['id'] for o in S2['objects']}
        log['n_residual_trees'] = sum(1 for o in adds if o['id'] in ids2); log['n_residual_shrubs'] = sum(1 for o in shr if o['id'] in ids2)
        kept = [o for o in S2['objects'] if str(o.get('id', '')).startswith('rf_tree_')]
    except Exception as e:
        import traceback; log['residual_err'] = traceback.format_exc()[-600:]

    try:
        g0 = F.MV.gate_items(S0); g2 = F.MV.gate_items(S2); fix = []
        for (i, c), n in g2.items():
            if n > g0.get((i, c), 0) and 'FLOAT' in c and not str(i).startswith('rf_'):
                o = next((x for x in S2['objects'] if x.get('id') == i), None)
                if o is None or not re.search(r'pole|sign|lamp|light|post|bollard', str(o.get('category', '')) + str(i), re.I) or not o.get('parts'):
                    log.setdefault('sup_float_left', []).append([i, c]); continue
                p = min(o['parts'], key=lambda q: float(np.asarray(MP.corners(q))[:, 2].min()))
                z0 = float(np.asarray(MP.corners(p))[:, 2].min()); zs = F.ground_slab(S, C, np.asarray(p['center'], float)[:2]) - 0.1
                if zs < z0:
                    top = z0 + float(p['size'][2]); p['size'][2] = float(top - zs); p['center'][2] = float((top + zs) / 2); LV.refit_box(o); fix.append(i)
        log['sup_float_fixed'] = fix
    except Exception as e:
        log['sup_float_err'] = str(e)[:300]

    kt = cKDTree(np.array([[p['center'][0], p['center'][1]] for o in kept for p in o['parts'] if p.get('role') == 'trunk'])) if kept else None
    for o in ds_trees:
        tr = [p for p in o.get('parts') or [] if p.get('role') == 'trunk']
        xy = tr[0]['center'][:2] if tr else (o.get('boxes') or [{'center': [0, 0]}])[0]['center'][:2]
        d = kt.query(xy)[0] if kt is not None else 1e9
        log.setdefault('ds_trees', []).append(dict(id=o.get('id'), matched=bool(d <= MATCH_DS), d=round(float(min(d, 999)), 2)))
    log['n_refit'] = len(kept); log['n_ds_matched'] = sum(1 for r in log.get('ds_trees', []) if r['matched'])
    log['after'] = F.counts(S2); log['secs'] = round(time.time() - t0, 1)
    veg_finish(S2, log)
    try:
        env_guard(S2, C, log)
    except Exception as e:
        import traceback; log['env_guard_err'] = traceback.format_exc()[-400:]
    od = os.path.join(a.outdir, 'rf'); os.makedirs(od, exist_ok=True)
    S2.setdefault('converted_from', {})[NAME] = dict(src=a.inp, n_ds_trees=len(ds_trees), n_refit=len(kept))
    json.dump(S2, open(od + '/scene.json.tmp', 'w')); os.replace(od + '/scene.json.tmp', od + '/scene.json')
    json.dump(log, open(od + '/refit_log.json', 'w'), indent=1, default=float)
    print(json.dumps(dict(key=key, n_ds_trees=len(ds_trees), n_refit=len(kept), matched=log['n_ds_matched'], n_rej=len(log['tree_rej']),
                          drop=log.get('gate_drop'), secs=log['secs'])))

if __name__ == '__main__':
    main()
