#!/usr/bin/env python
"""m_fill_ds (G17-fill, DS line): harness lanes TREE_FILL / RAIL_FILL = add street trees / palms and pedestrian railings /
fences that the DS scene is missing, where DS-side LiDAR evidence says they exist.  Zero-token, generic (no scene ids, no gold read:
runs under the DS generator boundary).

Evidence (DS-allowed only): static photo-semantic LiDAR (points_static_sem.npz via mat360.sem_path, classes 'vegetation' / 'fence'),
sensor LiDAR (materials/points.npz; lidar_seg where the dataset has it), the DS scene itself (ground slab, carriageway polygons,
existing entities, camera path).  Templates: object_tmpl obj_templates.tree_parts (trunk + crown / palm) for trees; railing = the
gold railing form (top rail + mid rail + posts every <= 2.5 m) as one entity per straight run.

TREE (--mode tree)
  vegetation returns > TREE_ZMIN above the ground, not under an existing vegetation crown (plan ellipse + COVER_PAD), not inside a
  building / wall / vehicle footprint, <= MAX_PATH from the camera path -> 1 m cells, 8-connected; components with >= MIN_PTS returns
  are split into crowns at height peaks >= PEAK_SEP apart (points to the nearest peak).  A crown is kept when it has >= MIN_PTS
  returns, plan extent CROWN_MIN..CROWN_MAX, top >= H_MIN above the ground and a measured crown depth >= 1 m.
  subtype from the LiDAR profile: palm = tall (H >= PALM_H) + crown base high (zb >= PALM_ZB x H) + narrow crown (<= PALM_W) and the
  sensor LiDAR under the crown (1 m .. zb - 0.5) is a thin column (<= PALM_TRUNK_FRAC of the crown-column returns farther than 0.6 m
  from the axis); else broadleaf.  Trunk under the densest part of the crown; trunk foot = the scene ground slab.
  rejected: trunk on the (eroded) carriageway; crown bottom < CLEAR above the ground while its plan ellipse overlaps the carriageway /
  ego corridor by > 1 m2 (VEG_BLOCK rule of m_veg_ds); trunk within MATCH_R of an existing trunk / pole axis; any check_all gate item
  (SUP_FLOAT / SUP_PART / OOB_ROAD / TRAJ_HIT) on the new entity.
RAIL (--mode rail)
  'fence' returns 0.15 .. RAIL_ZMAX above the ground, not inside building / wall / vehicle footprints or existing fence / railing
  entities, not on the eroded carriageway, <= MAX_PATH from the camera path -> sequential RANSAC lines (inlier 0.2 m) -> along each
  line runs split at gaps > RUN_GAP; a run is kept when length >= RUN_MIN, lateral spread p90 <= LAT_MAX, top (p95 height) in
  RAIL_HMIN..RAIL_HMAX, and the sensor LiDAR confirms it (>= SENS_FRAC of its 0.5 m bins have returns within 0.25 m of the line
  between 0.3 m and the top).  Each run becomes one 'railing' entity (top rail at the measured top, mid rail at 0.45 x, posts every
  <= 2.5 m from the scene ground to the top rail; rails follow the ground slope per <= 2.5 m bay).
CLI: python m_fill_ds.py --mode tree|rail --key K --in IN/scene.json --outdir OUT"""
import os
if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import argparse, collections, copy, json, math, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage
from shapely.geometry import Polygon, Point, LineString
from shapely.ops import unary_union
from shapely import affinity
from shapely.strtree import STRtree

D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, D + '/g4/code/modules_ds')
sys.path.insert(0, D + '/harness_gold_v3/ds/pole')
import m_veg_ds as MV          # loaders / templates / gate items (imports w2lib, m_lampveg, obj_templates, check_all)
import m_pole_ds as MP         # Ctx: sensor LiDAR, photo-sem, ground grid, carriageway, camera path, scene ground slab
LV, OT, VS, W, L7 = MV.LV, MV.OT, MV.VS, MV.W, MV.L7

NAME = 'm_fill_ds'
TREE_ZMIN, COVER_PAD, MAX_PATH, MIN_PTS = 2.5, 0.5, 50.0, 40
CELL, PEAK_SEP, CROWN_MIN, CROWN_MAX, H_MIN = 1.0, 4.0, 1.5, 12.0, 4.0
PALM_H, PALM_ZB, PALM_W, PALM_TRUNK_FRAC = 6.0, 0.55, 6.0, 0.25
MATCH_R, CLEAR, BLOCK_A = 1.5, 2.5, 1.0
RAIL_ZMAX, RUN_GAP, RUN_MIN, LAT_MAX, RAIL_HMIN, RAIL_HMAX, SENS_FRAC = 2.3, 1.5, 3.0, 0.30, 0.6, 2.1, 0.5
RAIL_LOW = 1.3          # m: top <= this -> 'railing', taller (<= RAIL_HMAX) -> 'fence'
KEEP_OFF = 1.0          # m: no new railing within this of an existing railing / fence / wall
RANSAC_IN, RANSAC_IT, BAY = 0.2, 300, 2.5
RAIL_RGB = [0.45, 0.47, 0.48]


def cat(o):
    return str(o.get('category', '')).lower()


def is_tree_ent(o):
    c = cat(o)
    return ('tree' in c and 'street' not in c) or 'palm' in c


def is_palm(o):
    if 'palm' in cat(o):
        return True
    t = o.get('obj_tmpl')
    return isinstance(t, dict) and any(str(it.get('template', '')) == 'tree.palm' for it in t.get('items') or [])


def is_rail(o):
    c = cat(o)
    return any(w in c for w in ('railing', 'fence', 'guardrail', 'guard rail', 'barrier'))


def counts(S):
    tr = [o for o in S['objects'] if is_tree_ent(o) and 'poly' not in o]
    return dict(tree=sum(1 for o in tr if not is_palm(o)), palm=sum(1 for o in tr if is_palm(o)),
                railing=sum(1 for o in S['objects'] if is_rail(o)))


def sem_cloud(key):
    sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/gm_360'))
    import mat360
    f = mat360.sem_path(key, f'{MP.STG}/{key}/materials/points_static_sem.npz')
    d = np.load(f); cls = [str(x) for x in d['seg_classes']]
    return d['xyz'].astype(float), d['sem'], cls


def ell_fp(p, pad=0.0):
    c = np.asarray(p['center'], float); sz = np.abs(np.asarray(p['size'], float)); R = np.asarray(p.get('R', np.eye(3)), float)
    h = np.abs(R) @ sz
    fp = affinity.scale(Point(0, 0).buffer(1.0, 16), sz[0] / 2 + pad, sz[1] / 2 + pad)
    yaw = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    return affinity.translate(affinity.rotate(fp, yaw, origin=(0, 0)), c[0], c[1]), float(c[2] - h[2] / 2), float(c[2] + h[2] / 2)


def solid_fps(S, extra_pred=None):
    """building / wall stuff polygons + footprints of every non-veg, non-pole, non-flat entity (vehicles, shelters, cabinets ...)"""
    fps = []
    for o in S['objects']:
        c = cat(o)
        if 'poly' in o:
            if o.get('height') and any(w in c for w in ('building', 'wall')):
                try:
                    pg = Polygon(np.asarray(o['poly'], float)[:, :2]); pg = pg if pg.is_valid else pg.buffer(0)
                    if not pg.is_empty:
                        fps.append(pg.buffer(max(float(o.get('thickness') or 0), 0.2) / 2 + 0.1))
                except Exception:
                    pass
            continue
        if str(o.get('kind', '')).lower() in ('human',) or MV.VEG_RE.search(c) or any(w in c for w in MP.POLELIKE):
            continue
        if extra_pred is not None and not extra_pred(o):
            continue
        f = MP.footprint(o)
        if f is not None and f.area > 0:
            fps.append(f.buffer(0.2))
    return fps


def in_any(fps, tree, x, y):
    pt = Point(float(x), float(y))
    return tree is not None and any(fps[i].contains(pt) for i in tree.query(pt))


def ground_slab(S, C, xy):
    z = MV.slab_z(MV.raster(S, C.key), xy)
    if z is not None:
        return z
    z = C.sg.z(float(xy[0]), float(xy[1]))
    return z if z is not None else float(C.ground(np.asarray(xy, float))[0])


# ------------------------------------------------------------------ TREE
def tree_candidates(S, C, Xs, sem, cls, log):
    vi = cls.index('vegetation') if 'vegetation' in cls else -1
    V = Xs[sem == vi]
    if C.has_seg:                                 # dataset LiDAR seg vegetation / trunk (Waymo 15 / 16) on the sensor LiDAR
        Vs = C.P[np.isin(C.seg, [15, 16])]
        log['n_seg_veg'] = int(len(Vs)); V = np.r_[V, Vs] if len(V) else Vs
    if not len(V):
        return []
    h = V[:, 2] - C.ground(V[:, :2]); V = V[h > TREE_ZMIN]
    # not under an existing vegetation crown
    cov = []
    for o in S['objects']:
        if MV.is_veg(o) or is_tree_ent(o):
            for p in LV.crowns_of(o) or MP.prim_list(o):
                cov.append(ell_fp(p, COVER_PAD)[0])
    if cov:
        U = unary_union(cov); from shapely import contains_xy
        V = V[~contains_xy(U, V[:, 0], V[:, 1])]
    fps = solid_fps(S); st = STRtree(fps) if fps else None
    if st is not None and len(V):
        from shapely import contains_xy
        bad = np.zeros(len(V), bool)
        for f in fps:
            b = f.bounds; m = (V[:, 0] >= b[0]) & (V[:, 0] <= b[2]) & (V[:, 1] >= b[1]) & (V[:, 1] <= b[3])
            if m.any():
                bad[np.where(m)[0][contains_xy(f, V[m, 0], V[m, 1])]] = True
        V = V[~bad]
    if C.kcam is not None and len(V):
        V = V[C.kcam.query(V[:, :2])[0] <= MAX_PATH]
    log['n_uncovered_veg'] = int(len(V))
    if len(V) < MIN_PTS:
        return []
    lo = V[:, :2].min(0) - 1; ij = np.floor((V[:, :2] - lo) / CELL).astype(int)
    G = np.zeros(ij.max(0) + 2, bool); G[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(G, structure=np.ones((3, 3))); pl = lab[ij[:, 0], ij[:, 1]]
    out = []
    for k in range(1, n + 1):
        m = pl == k
        if m.sum() < MIN_PTS:
            continue
        P = V[m]; cij = ij[m]
        # height grid -> peaks >= PEAK_SEP apart
        top = collections.defaultdict(lambda: -1e9)
        for (a, b), z in zip(map(tuple, cij), P[:, 2]):
            top[(a, b)] = max(top[(a, b)], z)
        cells = sorted(top.items(), key=lambda t: -t[1]); peaks = []
        for (a, b), z in cells:
            xy = lo + (np.array([a, b]) + 0.5) * CELL
            if all(np.linalg.norm(xy - q) >= PEAK_SEP for q in peaks):
                peaks.append(xy)
        peaks = np.array(peaks)
        asg = cKDTree(peaks).query(P[:, :2])[1]
        for j in range(len(peaks)):
            Q = P[asg == j]
            if len(Q) >= MIN_PTS:
                out.append(Q)
    return out


def palm_trunk_thin(C, xy, zg, zb):
    """sensor LiDAR between 1 m and zb - 0.5 within 1.5 m of the axis: share farther than 0.6 m from it (low = a bare stem)"""
    if zb - 0.5 <= zg + 1.0:
        return None
    idx = C.kP().query_ball_point(xy, 1.5)
    if not idx:
        return None
    Q = C.P[np.asarray(idx)]; m = (Q[:, 2] > zg + 1.0) & (Q[:, 2] < zb - 0.5); Q = Q[m]
    if len(Q) < 10:
        return None
    r = np.hypot(Q[:, 0] - xy[0], Q[:, 1] - xy[1])
    return float((r > 0.6).mean())


def fit_tree(S, C, Q):
    g = float(np.median(C.ground(Q[:, :2])))
    top = float(np.percentile(Q[:, 2], 99)); zb = float(np.percentile(Q[:, 2], 5))
    c0 = np.median(Q[:, :2], 0); A = Q[:, :2] - c0
    ev, evec = np.linalg.eigh(np.cov(A.T)) if len(A) > 2 else (np.ones(2), np.eye(2))
    ax = evec[:, int(np.argmax(ev))]; yaw = float(np.arctan2(ax[1], ax[0]))
    Rz = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]); Lc = A @ Rz
    l0, l1 = np.percentile(Lc[:, 0], [3, 97]); w0, w1 = np.percentile(Lc[:, 1], [3, 97])
    L = float(l1 - l0) + 0.5; Wd = float(w1 - w0) + 0.5
    cxy = c0 + Rz @ np.array([(l0 + l1) / 2, (w0 + w1) / 2])
    # trunk under the densest 1 m cell of the lower crown half
    lowh = Q[Q[:, 2] <= np.percentile(Q[:, 2], 50)]
    ij = np.floor(lowh[:, :2]).astype(int); u, cnt = np.unique(ij, axis=0, return_counts=True)
    txy = (u[cnt.argmax()] + 0.5).astype(float)
    off = txy - cxy; e = math.hypot(*(Rz.T @ off) / np.maximum([L / 2, Wd / 2], 1e-6))
    if e > 0.5:
        txy = cxy + off * 0.5 / e
    if C.has_seg:                                 # dataset LiDAR seg tree-trunk returns (Waymo 16) under the crown -> trunk xy
        ii = C.kP().query_ball_point(cxy, max(L, Wd) / 2)
        if ii:
            ii = np.asarray(ii); tt = C.P[ii[C.seg[ii] == 16]]
            if len(tt) >= 5:
                t2 = np.median(tt[:, :2], 0); off = t2 - cxy; e = math.hypot(*(Rz.T @ off) / np.maximum([L / 2, Wd / 2], 1e-6))
                if e <= 0.9:
                    txy = t2.astype(float)
    foot = ground_slab(S, C, txy)
    return dict(g=g, foot=foot, top=top + 0.2, zb=zb, L=L, W=Wd, yaw=yaw, cxy=cxy, txy=txy, n=int(len(Q)))


def build_tree(sub, f, nid):
    H = f['top'] - f['foot']; zb = float(np.clip(f['zb'] - f['foot'], 0.0, H - 0.5))
    d = 0.35 if sub == 'palm' else float(np.clip(0.05 * min(f['L'], f['W']) * 2, 0.24, 0.6))
    yaw = f['yaw']; Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    off = (Rz.T @ np.r_[f['cxy'] - f['txy'], 0.0])[:2]
    m = dict(H=H, zb=zb, L=f['L'], W=f['W'], d=d, off=off.tolist(), bare_mode='skeleton')
    if sub == 'palm':
        m['keep_crown'] = True
    parts = VS.world(OT.tree_parts(sub, m, nid), [float(f['txy'][0]), float(f['txy'][1]), float(f['foot'])], Rz)
    o = dict(id=nid, category='palm tree' if sub == 'palm' else 'tree', kind='static',
             boxes=[dict(frame=-1, center=[0, 0, 0], size=[1, 1, 1], R=np.eye(3).tolist())], parts=parts)
    LV.refit_box(o)
    o['obj_tmpl'] = dict(version=NAME, family='tree', items=[dict(item=nid, template=f'tree.{sub}', how='fill_lidar_profile', confidence=0.5, n_pts=f['n'])])
    o['provenance'] = dict(position=f'observed: uncovered photo-sem vegetation LiDAR crown ({NAME})',
                           crown=f'fitted: LiDAR crown p3-p97 {f["L"]:.1f}x{f["W"]:.1f} m, base {zb:.1f} m, top {H:.1f} m (n={f["n"]})',
                           subtype=f'{sub} via LiDAR profile ({f.get("why", "")})', foot='scene ground slab under the trunk')
    return o


F16D = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')


def f16():
    if F16D not in sys.path:
        sys.path.insert(0, F16D)
    import f16_post as FP
    return FP


def env_over(C, o):
    """eval_v2.0.1 veg 'env' test (registry D12 veg_blob env) on the sensor LiDAR: crown top > p97 + max(3 m, 50 %) of the returns
    within crown/2 + 1 m, or crown > 2 x the LiDAR width of the returns > 2 m above the ground; None = not measurable"""
    P_ = np.vstack([np.asarray(MP.corners(p)) for p in o['parts']]); lo, hi = P_.min(0), P_.max(0)
    tr = [p for p in o['parts'] if p.get('role') == 'trunk']; xy = np.asarray((tr or o['parts'])[0]['center'], float)[:2]
    crown = float(max(hi[:2] - lo[:2])); idx = C.kP().query_ball_point(xy, crown / 2 + 1.0)
    if len(idx) < 30:
        return 'no sensor LiDAR'
    z = C.P[np.asarray(idx), 2]; g = float(C.ground(xy)[0])
    if (z > g + 2.0).sum() < 30:
        return 'no sensor LiDAR above 2 m'
    e97 = float(np.percentile(z, 97)); pts = C.P[np.asarray(idx)][z > g + 2.0, :2]
    lw = float(max(np.percentile(pts[:, 0], 97) - np.percentile(pts[:, 0], 3), np.percentile(pts[:, 1], 97) - np.percentile(pts[:, 1], 3)))
    if hi[2] > e97 + max(3.0, 0.5 * max(e97 - g, 0.0)):
        return f'top {hi[2]:.1f} over sensor p97 {e97:.1f}'
    if crown > 2 * max(lw, 0.5):
        return f'crown {crown:.1f} > 2 x sensor width {lw:.1f}'
    return None


def trees_noskip(OC, items):
    """= ev201_veg.trees_noskip (copied: that module imports torch via ev2_raw)"""
    parts = [it for it in items if OC.TREE_RE.search(it['cat']) and not OC.NOT_TREE.search(it['cat']) and it['hi'][2] >= 1.0]
    n = len(parts); par = list(range(n))
    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    Cc = np.array([(p['lo'][:2] + p['hi'][:2]) / 2 for p in parts]) if n else np.zeros((0, 2))
    for i in range(n):
        for j in np.nonzero(np.linalg.norm(Cc - Cc[i], axis=1) <= 1.5)[0]:
            par[f(i)] = f(int(j))
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(parts[i])
    inst = []
    for g in groups.values():
        lo = np.min([p['lo'] for p in g], 0); hi = np.max([p['hi'] for p in g], 0)
        if hi[2] < 3.0:
            continue
        low = min(g, key=lambda p: p['lo'][2])
        inst.append(dict(xy=(low['lo'][:2] + low['hi'][:2]) / 2, top=float(hi[2]), crown=float(max(hi[:2] - lo[:2])), ids=[p['id'] for p in g][:6]))
    return inst


def env_flags(S, C):
    """scene-level eval_v2.0.1 'env' items (ev201_veg.measure env branch: tree instances = boxes grouped within 1.5 m, OC.near the
    camera path) measured on the DS sensor LiDAR + LiDAR ground grid -> list of id tuples of the flagged instances"""
    if D + '/code' not in sys.path:
        sys.path.insert(0, D + '/code')
    import obj_cmp as OC
    items = []
    for o in S['objects']:
        c = str(o.get('category', ''))
        if o.get('kind') == 'dynamic' or OC.SKIP_RE.search(c):
            continue
        pp = OC.obj_pts(o)
        if pp is not None:
            items.append(dict(id=o.get('id'), cat=c, lo=pp.min(0), hi=pp.max(0)))
    cams = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S.get('frames', []) if 'c2w' in f])
    out = []
    for t in OC.near(trees_noskip(OC, items), cams):
        idx = C.kP().query_ball_point(t['xy'], t['crown'] / 2 + 1.0)
        if len(idx) < 30:
            continue
        idx = np.asarray(idx); z = C.P[idx, 2]; g = float(C.ground(np.asarray(t['xy'], float))[0])
        if (z > g + 2.0).sum() < 30:
            continue
        e97 = float(np.percentile(z, 97)); pts = C.P[idx][z > g + 2.0, :2]
        lw = float(max(np.percentile(pts[:, 0], 97) - np.percentile(pts[:, 0], 3), np.percentile(pts[:, 1], 97) - np.percentile(pts[:, 1], 3)))
        # margin (not a gate change): the eval measures on its own LiDAR copy / ground map, so ours keeps 1 m / 20 % in hand
        if t['top'] > e97 + max(3.0, 0.5 * max(e97 - g, 0.0)) - 1.0 or t['crown'] > 1.6 * max(lw, 0.5):
            out.append(tuple(t['ids']))
    return out


EGO_R, EGO_CLR, EGO_A = 1.5, 5.0, 0.3      # eval: 1.2 m, 4.5 m, 0.5 m2 (ours keeps a margin for its other ground map)


def ego_hit(S, C, o):
    """registry D02 road_intrusion 'on_ego_path' rule: a part >= 1 m tall whose bottom is < 4.5 m above the ground and whose footprint
    covers >= 0.5 m2 of the camera path +-1.2 m (ours: >= 0.3 m2) -> area, else 0"""
    k = ('ego', id(S))
    if k not in C.__dict__:
        cams = [np.asarray(f['c2w'], float)[:3, 3][:2] for f in S.get('frames', []) if 'c2w' in f]
        C.__dict__[k] = LineString(cams).buffer(EGO_R) if len(cams) >= 2 else None
    cor = C.__dict__[k]
    if cor is None:
        return 0.0
    a = 0.0
    for p in o.get('parts') or []:
        Cn = np.asarray(MP.corners(p)); z0, z1 = float(Cn[:, 2].min()), float(Cn[:, 2].max())
        if z1 - z0 < 1.0 or z0 > float(C.ground(Cn[:, :2].mean(0))[0]) + EGO_CLR:
            continue
        from shapely.geometry import MultiPoint
        a = max(a, MultiPoint([tuple(x) for x in Cn[:, :2]]).convex_hull.intersection(cor).area)
    return a


def pregate_tree(S, C, o, vpts):
    """the registry vegetation gates applied to one new tree: f16 crown_cap (D38 CROWN_OVER) is applied as the gold fix and must then
    be idempotent; eval env test (D12) on the sensor LiDAR; trunk foot on the scene slab and within 0.5 m of the LiDAR ground (D15 float)
    -> None (ok) or the reason"""
    FP = f16(); lg = []; FP.crown_cap(o, vpts, lg)
    if any(r['action'] == 'not_vegetation_removed' for r in lg):
        return 'f16 not vegetation'
    LV.refit_box(o); lg2 = []; FP.crown_cap(copy.deepcopy(o), vpts, lg2)
    if any(r['action'] != 'crown_kept_no_lidar_evidence' for r in lg2):
        return 'f16 crown_cap not idempotent ' + ','.join(r['action'] for r in lg2)
    ea = ego_hit(S, C, o)
    if ea >= EGO_A:
        return f'on the ego path ({ea:.2f} m2 below 4.5 m)'
    tr = [p for p in o['parts'] if p.get('role') == 'trunk']
    if tr:
        xy = np.asarray(tr[0]['center'], float)[:2]; z = MV.slab_z(MV.raster(S, C.key), xy)
        if z is None:
            return 'no scene ground slab under the trunk'
        if abs(z - float(C.ground(xy)[0])) > 0.5:
            return 'slab vs LiDAR ground > 0.5 m'
    o['f16_crown_cap_pre'] = lg
    return None


def step_trees(S, C, Xs, sem, cls, log):
    cands = tree_candidates(S, C, Xs, sem, cls, log)
    ax = MP.existing_axes(S); kax = cKDTree(np.array(ax)) if ax else None
    BZ = None
    try:
        SC = L7.Scene(S, C.key); BZ = unary_union([g for g in (SC.road, SC.camz) if g is not None and not g.is_empty])
    except Exception as e:
        log['bz_err'] = str(e)[:200]
    if BZ is None or BZ.is_empty:
        BZ = C.drive
    new = []; placed = []; vpts = LV.load_pts(C.key)
    for i, Q in enumerate(sorted(cands, key=lambda q: -len(q))):
        f = fit_tree(S, C, Q); H = f['top'] - f['foot']; cd = f['top'] - f['zb']
        rec = dict(xy=[round(float(f['txy'][0]), 2), round(float(f['txy'][1]), 2)], n=f['n'], H=round(H, 1), L=round(f['L'], 1), W=round(f['W'], 1),
                   zb=round(f['zb'] - f['foot'], 1))
        why = None
        if max(f['L'], f['W']) < CROWN_MIN or max(f['L'], f['W']) > CROWN_MAX:
            why = 'crown size'
        elif H < H_MIN or cd < 1.0:
            why = 'too low / flat'
        elif abs(f['foot'] - f['g']) > 1.5:
            why = 'ground disagreement'
        elif kax is not None and kax.query(f['txy'])[0] < MATCH_R:
            why = 'existing trunk / pole axis'
        elif any(np.linalg.norm(f['txy'] - q) < PEAK_SEP * 0.75 for q in placed):
            why = 'duplicate of a new tree'
        elif C.drive_er is not None and C.drive_er.contains(Point(*map(float, f['txy']))):
            why = 'trunk on the carriageway'
        if why:
            log['tree_rej'].append(dict(rec, why=why)); continue
        # subtype
        sub = 'broadleaf'; zbr = (f['zb'] - f['foot']) / max(H, 1e-6)
        thin = palm_trunk_thin(C, f['txy'], f['foot'], f['zb'])
        if H >= PALM_H and zbr >= PALM_ZB and max(f['L'], f['W']) <= PALM_W and thin is not None and thin <= PALM_TRUNK_FRAC:
            sub = 'palm'
        f['why'] = f'H {H:.1f} zb/H {zbr:.2f} crown {max(f["L"], f["W"]):.1f} stem-spread {thin if thin is None else round(thin, 2)}'
        o = build_tree(sub, f, f'fill_tree_{i:03d}')
        # carriageway block rule (m_veg_ds VEG_BLOCK)
        blk = False
        for p in LV.crowns_of(o):
            fp, z0, _ = ell_fp(p)
            if z0 - f['foot'] < CLEAR and BZ is not None and fp.intersection(BZ).area > BLOCK_A:
                blk = True
        if blk:
            log['tree_rej'].append(dict(rec, why='crown blocks the carriageway / ego corridor')); continue
        pg = pregate_tree(S, C, o, vpts)
        if pg:
            log['tree_rej'].append(dict(rec, why=pg)); continue
        rec.update(id=o['id'], sub=sub, why_sub=f['why']); log['trees'].append(rec)
        new.append(o); placed.append(f['txy'])
    # scene-level eval env test (instances merge with neighbouring crowns): drop new trees in a newly flagged instance, up to 4 rounds
    base_f = set(env_flags(S, C)); nid = {o['id'] for o in new}
    for _ in range(4):
        S1 = dict(S, objects=S['objects'] + new)
        bad = {i for ids in env_flags(S1, C) if ids not in base_f for i in ids if i in nid}
        if not bad:
            break
        for r in log['trees']:
            if r.get('id') in bad:
                r['dropped'] = 'eval env (scene instance)'
        log['tree_rej'] += [dict(r, why='eval env (scene instance)') for r in log['trees'] if r.get('id') in bad]
        log['trees'] = [r for r in log['trees'] if r.get('id') not in bad]
        new = [o for o in new if o['id'] not in bad]; nid -= bad
    return new


# ------------------------------------------------------------------ RAIL
def ransac_lines(P, rng):
    """sequential RANSAC 2D lines -> list of inlier index arrays"""
    idx = np.arange(len(P)); out = []
    while len(idx) >= 20:
        X = P[idx]; best = None
        for _ in range(RANSAC_IT):
            a, b = rng.choice(len(X), 2, replace=False); d = X[b] - X[a]; nd = np.linalg.norm(d)
            if nd < 0.5:
                continue
            nrm = np.array([-d[1], d[0]]) / nd; r = np.abs((X - X[a]) @ nrm); m = r <= RANSAC_IN
            if best is None or m.sum() > best.sum():
                best = m
        if best is None or best.sum() < 20:
            break
        out.append(idx[best]); idx = idx[~best]
    return out


def step_rails(S, C, Xs, sem, cls, log):
    fi = cls.index('fence') if 'fence' in cls else -1
    F = Xs[sem == fi]
    if not len(F):
        return []
    h = F[:, 2] - C.ground(F[:, :2]); m = (h >= 0.15) & (h <= RAIL_ZMAX); F, h = F[m], h[m]
    fps = solid_fps(S)
    for o in S['objects']:                        # existing railing / fence / wall (incl. wall sheets): keep KEEP_OFF away
        if is_rail(o) or 'wall' in cat(o):
            if 'poly' in o:
                try:
                    pg = Polygon(np.asarray(o['poly'], float)[:, :2]); pg = pg if pg.is_valid else pg.buffer(0)
                    fps.append(pg.buffer(KEEP_OFF - 0.3))
                except Exception:
                    pass
            else:
                f = MP.footprint(o)
                if f is not None:
                    fps.append(f.buffer(KEEP_OFF - 0.3))
    from shapely import contains_xy
    bad = np.zeros(len(F), bool)
    for f in fps:
        f = f.buffer(0.3); b = f.bounds; mm = (F[:, 0] >= b[0]) & (F[:, 0] <= b[2]) & (F[:, 1] >= b[1]) & (F[:, 1] <= b[3])
        if mm.any():
            bad[np.where(mm)[0][contains_xy(f, F[mm, 0], F[mm, 1])]] = True
    if C.drive_er is not None:
        bad |= contains_xy(C.drive_er, F[:, 0], F[:, 1])
    if C.kcam is not None:
        bad |= C.kcam.query(F[:, :2])[0] > MAX_PATH
    F, h = F[~bad], h[~bad]; log['n_fence_pts'] = int(len(F))
    if len(F) < 20:
        return []
    rng = np.random.default_rng(0)
    # connected groups (0.5 m cells, 1-cell gap bridging) first, then lines inside each group
    lo = F[:, :2].min(0) - 1; ij = np.floor((F[:, :2] - lo) / 0.5).astype(int)
    G = np.zeros(ij.max(0) + 2, bool); G[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(ndimage.binary_dilation(G, iterations=1), structure=np.ones((3, 3))); pl = lab[ij[:, 0], ij[:, 1]]
    runs = []
    for k in range(1, n + 1):
        gi = np.where(pl == k)[0]
        if len(gi) < 20:
            continue
        for li in ransac_lines(F[gi, :2], rng):
            I = gi[li]; X = F[I, :2]; c0 = X.mean(0)
            ev, evec = np.linalg.eigh(np.cov((X - c0).T)); u = evec[:, int(np.argmax(ev))]; nrm = np.array([-u[1], u[0]])
            t = (X - c0) @ u; o_ = np.argsort(t); t = t[o_]; I = I[o_]
            cut = np.where(np.diff(t) > RUN_GAP)[0]
            for seg in np.split(np.arange(len(t)), cut + 1):
                if len(seg) < 15:
                    continue
                ts = t[seg]; Lr = float(ts[-1] - ts[0])
                lat = np.abs((F[I[seg], :2] - c0) @ nrm); lat = lat - np.median(lat)
                runs.append(dict(c0=c0, u=u, nrm=nrm, t0=float(ts[0]), t1=float(ts[-1]), L=Lr, I=I[seg],
                                 lat=float(np.percentile(np.abs((F[I[seg], :2] - c0) @ nrm - np.median((F[I[seg], :2] - c0) @ nrm)), 90)),
                                 off=float(np.median((F[I[seg], :2] - c0) @ nrm)), top=float(np.percentile(h[I[seg]], 95))))
    new = []
    kP = C.kP()
    for r in sorted(runs, key=lambda r: -r['L']):
        a = r['c0'] + r['u'] * r['t0'] + r['nrm'] * r['off']; b = r['c0'] + r['u'] * r['t1'] + r['nrm'] * r['off']
        rec = dict(a=[round(float(x), 2) for x in a], b=[round(float(x), 2) for x in b], L=round(r['L'], 1), lat=round(r['lat'], 2), top=round(r['top'], 2), n=int(len(r['I'])))
        why = None
        if r['L'] < RUN_MIN:
            why = 'short'
        elif r['lat'] > LAT_MAX:
            why = 'not thin'
        elif not (RAIL_HMIN <= r['top'] <= RAIL_HMAX):
            why = 'height'
        elif len(r['I']) / max(r['L'], 0.1) < 3:
            why = 'sparse'
        if why is None:
            # sensor LiDAR confirmation along the run
            nb = max(int(r['L'] / 0.5), 1); ok = 0
            for j in range(nb):
                q = a + (b - a) * (j + 0.5) / nb; gz = float(C.ground(q)[0])
                ii = kP.query_ball_point(q, 0.25)
                if ii:
                    zz = C.P[np.asarray(ii), 2] - gz
                    ok += bool(((zz > 0.3) & (zz < r['top'] + 0.2)).any())
            rec['sens'] = round(ok / nb, 2)
            if ok / nb < SENS_FRAC:
                why = 'no sensor LiDAR support'
        if why is None:
            ln = LineString([tuple(a), tuple(b)]).buffer(0.3)
            if any(ln.intersects(LineString([tuple(x['a']), tuple(x['b'])]).buffer(0.3)) for x in log['rails']):
                why = 'overlaps a new railing'
        if why:
            log['rail_rej'].append(dict(rec, why=why)); continue
        o = build_rail(S, C, a, b, r['top'], f'fill_rail_{len(new):03d}', rec)
        ea = ego_hit(S, C, o)
        if ea >= EGO_A:
            log['rail_rej'].append(dict(rec, why=f'on the ego path ({ea:.2f} m2)')); continue
        rec['id'] = o['id']; log['rails'].append(rec); new.append(o)
    return new


# G18-rail: gold railing template (gold v3.1b guardrail form: round posts 0.075 m every <= 1.6 m, 0.07 m rails), 3 rails
# (top / mid / bottom), white; pedestrian railing height clamped to 1.0 .. 1.2 m (taller measured runs stay 'fence' at the measured
# height); post foot = the lower of the scene ground slab and the sensor-LiDAR ground (posts reach the real ground: no floating run
# where the scene terrain sits above the LiDAR ground; the part below the slab is hidden by it).  Rail mode only (TREE unchanged).
RAIL_POST_BAY, RAIL_POST_D, RAIL_BAR = 1.6, 0.075, 0.07
RAIL_FR = (1.0, 0.55, 0.12)
RAIL_TMPL_RGB = [0.92, 0.92, 0.90]
RAIL_H_LO, RAIL_H_HI = 1.0, 1.2


def build_rail(S, C, a, b, top, nid, rec):
    L = float(np.linalg.norm(b - a)); nb = max(int(math.ceil(L / RAIL_POST_BAY)), 1); u = (b - a) / max(L, 1e-6)
    yaw = math.atan2(u[1], u[0]); posts = [a + (b - a) * j / nb for j in range(nb + 1)]
    cat_ = 'railing' if top <= RAIL_LOW else 'fence'
    H = min(max(top, RAIL_H_LO), RAIL_H_HI) if cat_ == 'railing' else top
    gz = [ground_slab(S, C, p) for p in posts]
    foot = []
    for p, z in zip(posts, gz):
        try:
            zl = float(C.ground(np.asarray([p], float))[0])
        except Exception:
            zl = z
        foot.append(min(z, zl) if np.isfinite(zl) and z - zl < 1.5 else z)
    Rz = [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]; parts = []
    for p, z, f in zip(posts, gz, foot):
        hp = z + H - f
        parts.append(dict(shape='cyl', center=[float(p[0]), float(p[1]), f + hp / 2], size=[RAIL_POST_D, RAIL_POST_D, hp], R=Rz,
                          rgb=RAIL_TMPL_RGB, role='post'))
    for j in range(nb):
        p0, p1 = posts[j], posts[j + 1]; z0, z1 = gz[j], gz[j + 1]; seg = float(np.linalg.norm(p1 - p0))
        pitch = math.atan2(z1 - z0, seg); cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        Rm = (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])).tolist()
        Ls = math.hypot(seg, z1 - z0) + RAIL_POST_D
        for fr, role in zip(RAIL_FR, ('top_rail', 'mid_rail', 'bottom_rail')):
            zc = (z0 + z1) / 2 + fr * H - (RAIL_BAR / 2 if fr == 1.0 else 0)
            parts.append(dict(shape='box', center=[float((p0[0] + p1[0]) / 2), float((p0[1] + p1[1]) / 2), zc], size=[Ls, RAIL_BAR, RAIL_BAR], R=Rm,
                              rgb=RAIL_TMPL_RGB, role=role))
    rec['H'] = round(H, 2); rec['foot_drop'] = round(float(max(z - f for z, f in zip(gz, foot))), 2)
    o = dict(id=nid, category=cat_, kind='static', boxes=[dict(frame=-1, center=[0, 0, 0], size=[1, 1, 1], R=Rz)],
             parts=parts, provenance=dict(position=f'observed: photo-sem fence LiDAR run {L:.1f} m, lateral p90 {rec["lat"]} m, sensor support {rec.get("sens")} ({NAME})',
                                          height=f'fitted: fence returns p95 {top:.2f} m above ground' + (f' -> railing template {H:.2f} m' if cat_ == 'railing' else ''),
                                          foot='lower of scene ground slab / sensor-LiDAR ground at each post', template='gold guardrail form (G18-rail)'))
    LV.refit_box(o)
    return o


# ------------------------------------------------------------------ gate
def gate_filter(S0, S1, new_ids, log):
    g0 = MV.gate_items(S0); g1 = MV.gate_items(S1)
    badnew = {i for (i, c), n in g1.items() if i in new_ids and n > 0}
    others = [(i, c) for (i, c), n in g1.items() if i not in new_ids and n > g0.get((i, c), 0)]
    log['gate_drop'] = sorted(badnew); log['gate_others_new'] = [list(x) for x in others]
    S2 = dict(S1, objects=[o for o in S1['objects'] if str(o.get('id')) not in badnew])
    if others:                                    # an existing entity gained a gate item -> drop new objects touching it, recheck once
        g2 = MV.gate_items(S2); still = [(i, c) for (i, c), n in g2.items() if i not in new_ids and n > g0.get((i, c), 0)]
        if still:
            log['gate_others_after'] = [list(x) for x in still]
    return S2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', required=True, choices=['tree', 'rail']); ap.add_argument('--key', required=True)
    ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--outdir', required=True); a = ap.parse_args()
    t0 = time.time(); S0 = json.load(open(a.inp)); C = MP.Ctx(S0, a.key); Xs, sem, cls = sem_cloud(a.key)
    log = dict(module=NAME, mode=a.mode, key=a.key, inp=a.inp, trees=[], tree_rej=[], rails=[], rail_rej=[], before=counts(S0))
    new = step_trees(S0, C, Xs, sem, cls, log) if a.mode == 'tree' else step_rails(S0, C, Xs, sem, cls, log)
    S1 = copy.deepcopy(S0); S1['objects'] = S1['objects'] + new
    S2 = gate_filter(S0, S1, {o['id'] for o in new}, log) if new else S1
    kept = {str(o.get('id')) for o in S2['objects']}
    log['n_added'] = sum(1 for o in new if o['id'] in kept); log['after'] = counts(S2); log['secs'] = round(time.time() - t0, 1)
    v = 'tree' if a.mode == 'tree' else 'rail'
    od = os.path.join(a.outdir, v); os.makedirs(od, exist_ok=True)
    S2.setdefault('converted_from', {})[f'{NAME}_{v}'] = dict(src=a.inp, n_added=log['n_added'])
    json.dump(S2, open(od + '/scene.json.tmp', 'w')); os.replace(od + '/scene.json.tmp', od + '/scene.json')
    json.dump(log, open(od + '/fill_log.json', 'w'), indent=1, default=float)
    print(json.dumps(dict(mode=a.mode, key=a.key, before=log['before'], after=log['after'], n_added=log['n_added'], drop=log.get('gate_drop'),
                          others=log.get('gate_others_new'), secs=log['secs'])))


if __name__ == '__main__':
    main()
