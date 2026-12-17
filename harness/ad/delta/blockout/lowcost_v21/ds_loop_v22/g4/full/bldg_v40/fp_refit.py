#!/usr/bin/env python3
"""fp_refit.py SCENE_IN SCENE_OUT KEY [--dry] [--log LOG.json]
(bldg_v40 building worker, version 6)
On the map-footprint buildings (provenance src='m_bldrebuild_ds fp'): (1) align the footprint to the sensors, (2) per-cell height / split into buildings, both in one pass;
(3) add buildings where LiDAR facade points are dense but the model has no building. The production path uses only rules + sensors / pseudo-labels (photo segmentation labels/seg, fused depth labels/depth,
real LiDAR points.npz, pseudo-depth semantic points points_static_sem.npz); no large model is called.

Per footprint building:
 1 outline sampled every 1 m x vertical 0.5 m layers = facade sample points; each part is split along its long axis into cells of <= 8 m.
 2 <= 24 frames with depth; facade points projected to 512x288, line-of-sight occlusion uses a 0.5 m top-height map of all buildings;
    SUP photo building/wall with consistent depth (|q-d|<0.2d+2); THRU sky, or photo clearly farther (non-building q>1.3d+3; building q>1.35d+4 and conf>=2);
    OCC photo clearly nearer (not counted); FRONT photo building surface clearly nearer (conf>=2, only used for translation scoring); OTH other at the same depth.
    Per cell per layer v = SUP - 1.2*THRU - 0.3*OTH, cell top = argmax of the prefix sum (ties -> highest, minimum 3 m, only lowers, never raises);
    SUP+THRU < 30 in a cell = insufficient evidence -> the cell keeps its original height (a low neighbour top must not replace evidence).
 3 translation is a 1-D search along "nearest footprint point -> nearest trajectory point" (-6...+10 m, 0.5 m step, coarse score with in-place occlusion); the top 5 candidates whose coarse score beats in-place by max(120,20%)
    + in-place each get the full height / split pass, then are rescored on the final geometry (occlusion recomputed per candidate, self-occlusion from the final geometry).
 4 LiDAR lower bound: >= 20 LiDAR points within +-1 m of a cell facade -> cell top >= p90+0.3 (Waymo uses only lidar_seg=14), and not above the original top.
 5 split: adjacent cells of the same part merge into a run only if they differ by < 4 m from both the run max and min (prevents 10->13->16->19 chaining); runs < 4.5 m merge into a neighbour (take the higher);
    touching runs with top difference < 4 m form one building; each building is a new object (id = original id + _sN).
 6 acceptance (re-verified on final geometry): a translated version needs final score >= original + max(120, 20%) and >= in-place height version + 60; a lower-only version needs score without FRONT >= original + 30;
    final footprint: road points (sidewalk points only counted 1.5 m inside) at most 5 more, distance to the trajectory polyline not below min(original distance, 3 m), overlap with other buildings at most 5 m^2 more.
    Any condition fails -> the whole building is left unchanged.
 7 add buildings (find_missing): LiDAR facade points (nus requires a pseudo-depth "building" point within 0.5 m and not within 0.5 m of a vehicle box; Waymo uses only lidar_seg=14, otherwise nothing is added)
    4-35 m from the trajectory, 2.5-20 m above ground, > 2 m from existing buildings -> 1 m cells with vertical span >= 2.5 m -> >= 8 connected cells -> PCA facade line (length >= 8 m, thickness <= 3 m) ->
    a box of 10/8/6 m depth placed away from the trajectory; initial top p98+10 m (<= 30 m) -> trimmed by the same photo pass, and the top not above the highest layer with SUP in at least 2 frames +0.5 m;
    acceptance: >= half the cells have evidence, final-geometry SUP/(SUP+THRU) >= 0.6, SUP >= 200, height >= 3 m, score without FRONT > 0.
 8 final set check: all changed / added buildings are put together; any building whose overlap with other final buildings grows by > 5 m^2 is reverted.
 9 night scenes (median brightness of the upper half of the photo < 70, or photo unreadable): the whole segment is skipped, output = input unchanged.
 10 version 7 (re-review): hard top cap for added buildings, no LiDAR lower bound for added buildings, "building" class >= 60% of photo support for added buildings (retaining walls are mostly the wall class), every output run >= 3 m, final set check iterated until conflict-free, statistics recomputed on the final output.
 Writes .new then mv; rejects NaN; rejects output == input and log == input; buildings already tagged refit_v40 are not processed again (re-runnable)."""
import json, sys, os, copy, glob, re
import numpy as np, cv2
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37'))
import det_v37 as D
import shapely
from shapely.geometry import Polygon, LineString, MultiPoint
from shapely.geometry.polygon import orient
from shapely.ops import unary_union, nearest_points
from scipy.spatial import cKDTree

ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging/')
SKY, BLD, WAL = 10, 2, 3
DZ = 0.5; CELL = 8.0; HMIN = 3.0
W_THRU, W_OTH, W_FRONT = 1.2, 0.3, 1.0
STEP_MIN = 4.0; RUN_MIN = 4.5
S_BACK, S_FWD, STEP = 6.0, 10.0, 0.5
NCAND = 5
ADD = os.environ.get('FP_ADD', '1') == '1'
VEH = re.compile(r'car|truck|bus|trailer|van|vehicle', re.I)

def depth_scale(st):
    fs = sorted(glob.glob(f"{st}/sensor_depth/*.png")); r = []
    for p in fs[:: max(1, len(fs) // 4)][:4]:
        q = f"{st}/labels/depth/{os.path.basename(p)}"
        if not os.path.exists(q): continue
        s = cv2.imread(p, -1); d = cv2.imread(q, -1)
        if s is None or d is None: continue
        s = cv2.resize(s, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST); m = (s > 0) & (d > 0) & (s < 65000)
        if m.sum() > 50: r.append(np.median(s[m].astype(float) / d[m]))
    return float(np.median(r)) * 0.001 if r else 0.004

def Rm(p): return np.asarray(p.get('R') if p.get('R') is not None else np.eye(3), float)

def rect(p, d=(0, 0)):
    c = np.asarray(p['center'], float)[:2] + d; hs = np.asarray(p['size'], float)[:2] / 2; R = Rm(p)[:2, :2]
    return Polygon([c + R @ np.array([sx * hs[0], sy * hs[1]]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

def ztop(p): return float(p['center'][2] + p['size'][2] / 2)
def zbot(p): return float(p['center'][2] - p['size'][2] / 2)

class Frames:
    def __init__(s, S, key, nf=24):
        st = ST + key + '/materials'; s.dsc = depth_scale(st)
        ids = [i for i in range(len(S['frames'])) if os.path.exists(f"{st}/labels/depth/{i:05d}.png") and os.path.exists(f"{st}/labels/seg/{i:05d}.png")]
        ids = [ids[j] for j in sorted(set(np.linspace(0, len(ids) - 1, min(nf, len(ids))).round().astype(int).tolist()))] if ids else []
        s.F = []
        for f in ids:
            Fr = S['frames'][f]; dep = cv2.imread(f"{st}/labels/depth/{f:05d}.png", -1); H, W = dep.shape
            seg = cv2.resize(cv2.imread(f"{st}/labels/seg/{f:05d}.png", -1), (W, H), interpolation=cv2.INTER_NEAREST)
            cf = cv2.imread(f"{st}/labels/depth_conf/{f:05d}.png", -1)
            cf = cv2.resize(cf, (W, H), interpolation=cv2.INTER_NEAREST) if cf is not None else np.full((H, W), 1, np.uint8)
            K = np.asarray(Fr['K'], float).copy(); K[0] *= W / S['width']; K[1] *= H / S['height']
            c2w = np.asarray(Fr['c2w'], float); w2c = np.linalg.inv(c2w)
            q = dep.astype(np.float32) * s.dsc; valid = (dep > 0) & (dep < 0.95 * 65535)
            s.F.append(dict(f=f, K=K, w2c=w2c, cam=c2w[:3, 3], seg=seg, q=q, valid=valid, conf=cf, H=H, W=W))

    def visibility(s, X, hms):
        """(n, nF) bool: the line of sight from the camera to the facade point (before the last 0.8 m) is not blocked by any building in the height map hms."""
        V = np.zeros((len(X), len(s.F)), bool)
        for fi, F in enumerate(s.F):
            C = F['cam']; dv = X - C; L = np.linalg.norm(dv[:, :2], axis=1)
            tt = np.linspace(0.02, 1.0, 96)[None, :] * np.maximum(L - 0.8, 0.1)[:, None] / np.maximum(L, 1e-3)[:, None]
            Q = C[None, None, :] + tt[..., None] * dv[:, None, :]
            occ = np.zeros(Q.shape[:2], bool)
            for hm in hms: occ |= hm.occluded(Q)
            V[:, fi] = ~occ.any(1)
        return V

    def classify(s, X, N, VIS=None):
        n = len(X); sup = np.zeros(n, np.int32); thru = np.zeros(n, np.int32); oth = np.zeros(n, np.int32); frt = np.zeros(n, np.int32)
        nfs = np.zeros(n, np.int32)   # frames with SUP (the added-building top cap uses "at least 2 frames")
        s.last_supB = np.zeros(n, np.int32)   # SUP from the "building" class only (walls excluded), used for added-building acceptance
        for fi, F in enumerate(s.F):
            Y = X @ F['w2c'][:3, :3].T + F['w2c'][:3, 3]; d = Y[:, 2]
            face = ((F['cam'][:2] - X[:, :2]) * N).sum(1) > 0
            m = face & (d > 1) & (d < 80)
            if VIS is not None: m &= VIS[:, fi]
            if not m.any(): continue
            idx = np.flatnonzero(m); dd = d[idx]
            u = np.floor(F['K'][0, 0] * Y[idx, 0] / dd + F['K'][0, 2]).astype(int); v = np.floor(F['K'][1, 1] * Y[idx, 1] / dd + F['K'][1, 2]).astype(int)
            ok = (u >= 0) & (u < F['W']) & (v >= 0) & (v < F['H'])
            idx, dd, u, v = idx[ok], dd[ok], u[ok], v[ok]
            sg = F['seg'][v, u]; q = F['q'][v, u]; va = F['valid'][v, u]; cf = F['conf'][v, u]
            bld = (sg == BLD) | (sg == WAL); sky = sg == SKY
            occ = ~sky & va & (q < 0.75 * dd - 1)
            th = sky | (~occ & va & ~bld & (q > 1.3 * dd + 3)) | (va & bld & (cf >= 2) & (q > 1.35 * dd + 4))
            sp = bld & va & ~occ & ~th & (np.abs(q - dd) < 0.2 * dd + 2)
            ot = va & ~(sky | th | occ | sp)
            fr = occ & bld & (cf >= 2)
            np.add.at(sup, idx[sp], 1); np.add.at(thru, idx[th], 1); np.add.at(oth, idx[ot], 1); np.add.at(frt, idx[fr], 1)
            nfs[np.unique(idx[sp])] += 1
            np.add.at(s.last_supB, idx[sp & (sg == BLD)], 1)
        return sup, thru, oth, frt, nfs

class HeightMap:
    """0.5 m top-height map of building-class objects (for line-of-sight occlusion). items = [(shapely Polygon, top z)]."""
    def __init__(s, items, res=0.5):
        s.res = res
        items = [(g, t) for g, t in items if g is not None and not g.is_empty and np.all(np.isfinite(g.bounds)) and np.isfinite(t)]
        if not items: s.H = None; return
        b = np.array([g.bounds for g, _ in items]); s.lo = b[:, :2].min(0) - 1; hi = b[:, 2:].max(0) + 1
        n = np.minimum(np.ceil((hi - s.lo) / res).astype(int) + 1, 4000); s.n = n
        s.H = np.full((n[1], n[0]), -1e9, np.float32)
        for g, top in items:
            x0, y0, x1, y1 = g.bounds
            i0, j0 = np.floor((np.array([x0, y0]) - s.lo) / res).astype(int); i1, j1 = np.ceil((np.array([x1, y1]) - s.lo) / res).astype(int)
            i0, j0 = max(i0, 0), max(j0, 0); i1, j1 = min(i1, n[0] - 1), min(j1, n[1] - 1)
            if i1 < i0 or j1 < j0: continue
            xs = s.lo[0] + (np.arange(i0, i1 + 1) + 0.5) * res; ys = s.lo[1] + (np.arange(j0, j1 + 1) + 0.5) * res
            XX, YY = np.meshgrid(xs, ys); m = shapely.contains_xy(g, XX, YY)
            sub = s.H[j0:j1 + 1, i0:i1 + 1]; sub[m] = np.maximum(sub[m], top)
    def occluded(s, Q):
        if s.H is None: return np.zeros(Q.shape[:-1], bool)
        i = np.floor((Q[..., 0] - s.lo[0]) / s.res).astype(int); j = np.floor((Q[..., 1] - s.lo[1]) / s.res).astype(int)
        ok = (i >= 0) & (i < s.n[0]) & (j >= 0) & (j < s.n[1])
        h = np.full(Q.shape[:-1], -1e9, np.float32); h[ok] = s.H[j[ok], i[ok]]
        return h > Q[..., 2] + 0.2

def is_bcat(o): return str(o.get('category', '')).lower() in ('building', 'house', 'wall')

def items_of_obj(o):
    if o.get('poly') and len(o['poly']) >= 3:
        q = np.asarray(o['poly'], float)
        return [(Polygon(q[:, :2]).buffer(0), float(q[:, 2].max() + float(o.get('height') or 0)))] if q.ndim == 2 and q.shape[1] >= 3 else []
    return [(rect(p), ztop(p)) for p in (o.get('parts') or []) if p.get('shape') == 'box' and p.get('center') is not None and abs(Rm(p)[2, 2]) > 0.99]

def fp_of_obj(o):
    it = items_of_obj(o)
    return unary_union([g for g, _ in it]).buffer(0) if it else None

def boundary_samples(U, step=1.0):
    P, N = [], []
    for g in (list(U.geoms) if hasattr(U, 'geoms') else [U]):
        g = orient(g, 1.0)
        for ring in [g.exterior] + list(g.interiors):
            C = np.asarray(ring.coords)[:, :2]
            for a, b in zip(C[:-1], C[1:]):
                L = np.linalg.norm(b - a)
                if L < 1e-6: continue
                t = (b - a) / L; nrm = np.array([t[1], -t[0]]); k = max(1, int(round(L / step)))
                for j in range(k): P.append(a + (j + 0.5) / k * (b - a)); N.append(nrm)
    return np.array(P).reshape(-1, 2), np.array(N).reshape(-1, 2)

def face_samples(parts, step=1.0):
    """Facade sampling of the final geometry: four sides of each part at 1 m x 0.5 m, dropping inner faces that fall inside another part of the same group (at that height)."""
    X, N = [], []
    for j, p in enumerate(parts):
        g = orient(rect(p), 1.0); C = np.asarray(g.exterior.coords)[:, :2]; zb, zt = zbot(p), ztop(p)
        zs = np.arange(zb + DZ / 2, zt, DZ)
        if not len(zs): continue
        for a, b in zip(C[:-1], C[1:]):
            L = np.linalg.norm(b - a)
            if L < 1e-6: continue
            t = (b - a) / L; nrm = np.array([t[1], -t[0]]); k = max(1, int(round(L / step)))
            pts = a + ((np.arange(k) + 0.5) / k)[:, None] * (b - a)
            for z in zs:
                X.append(np.c_[pts, np.full(k, z)]); N.append(np.tile(nrm, (k, 1)))
    if not X: return np.zeros((0, 3)), np.zeros((0, 2))
    X = np.vstack(X); N = np.vstack(N); keep = np.ones(len(X), bool)
    probe = X[:, :2] + 0.3 * N
    for p in parts:
        inn = shapely.contains_xy(rect(p), probe[:, 0], probe[:, 1]) & (X[:, 2] <= ztop(p)) & (X[:, 2] >= zbot(p))
        keep &= ~inn
    return X[keep], N[keep]

def geom_eval(FR, parts, hm_others):
    X, N = face_samples(parts)
    if not len(X): return dict(score=0.0, score_nf=0.0, sup=0, supB=0, thru=0, oth=0, frt=0, n=0)
    hs = HeightMap([(rect(p), ztop(p)) for p in parts])
    VIS = FR.visibility(X + np.c_[N * 0.05, np.zeros(len(N))], [hm_others, hs])
    sup, thru, oth, frt, _ = FR.classify(X, N, VIS); supB = int(FR.last_supB.sum())
    snf = float(sup.sum() - W_THRU * thru.sum() - W_OTH * oth.sum())
    return dict(score=round(snf - W_FRONT * float(frt.sum()), 1), score_nf=round(snf, 1), sup=int(sup.sum()), supB=supB, thru=int(thru.sum()), oth=int(oth.sum()), frt=int(frt.sum()), n=int(len(X)))

def veh_boxes(S):
    out = []
    for o in S['objects']:
        if not VEH.search(str(o.get('category', ''))): continue
        bs = [b for b in (o.get('boxes') or []) if isinstance(b, dict) and b.get('center') is not None and b.get('size') is not None]
        for b in bs[:: max(1, len(bs) // 20)]:
            out.append((rect(b).buffer(0.5), zbot(b) - 0.5, ztop(b) + 0.5))
    return out

def find_missing(c, S, key, LX, HM, dsem, RT, Rd, Rsem, has_seg):
    from scipy import ndimage
    out = []
    if not len(LX) or (key.startswith('waymo') and not has_seg): return out
    T = c.X; TT = c.TK
    step = max(1, len(T) // 20); gs = [(T[i, 2], c.sz(T[i, 0], T[i, 1])) for i in range(0, len(T), step)]
    hcs = [a - g for a, g in gs if g is not None]; hc = float(np.median(hcs)) if hcs else 1.6
    X = LX; dt, it = TT.query(X[:, :2]); zg = T[it, 2] - hc
    m = (dt > 4) & (dt < 35) & (X[:, 2] > zg + 2.5) & (X[:, 2] < zg + 20)
    if not key.startswith('waymo'):
        Bs = dsem['xyz'][dsem['sem'] == 2].astype(float)      # only "building" votes, not "wall" (long boundary / noise walls are the easiest to turn into fake buildings)
        if not len(Bs): return out
        BT = cKDTree(Bs); idx = np.flatnonzero(m); dd, _ = BT.query(X[idx], distance_upper_bound=0.5); m[idx[~np.isfinite(dd)]] = False
    for g, z0, z1 in veh_boxes(S):                               # parked cars / trucks
        idx = np.flatnonzero(m)
        if not len(idx): break
        inb = shapely.contains_xy(g, X[idx, 0], X[idx, 1]) & (X[idx, 2] >= z0) & (X[idx, 2] <= z1); m[idx[inb]] = False
    X = X[m]; zg = zg[m]
    if len(X) < 50: return out
    occ = np.zeros(len(X), bool)
    for ox, oy in [(0, 0)] + [(2 * np.cos(a), 2 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]:
        occ |= HM.occluded(np.c_[X[:, 0] + ox, X[:, 1] + oy, np.full(len(X), -1e8)])
    X = X[~occ]; zg = zg[~occ]
    if len(X) < 50: return out
    lo = X[:, :2].min(0); ij = np.floor((X[:, :2] - lo) / 1.0).astype(int); n = ij.max(0) + 1
    cnt = np.zeros((n[1], n[0]), int); zmn = np.full((n[1], n[0]), 1e9); zmx = np.full((n[1], n[0]), -1e9)
    np.add.at(cnt, (ij[:, 1], ij[:, 0]), 1); np.minimum.at(zmn, (ij[:, 1], ij[:, 0]), X[:, 2]); np.maximum.at(zmx, (ij[:, 1], ij[:, 0]), X[:, 2])
    lab, nl = ndimage.label((cnt >= 6) & (zmx - zmn >= 2.5), structure=np.ones((3, 3)))
    ids = {o.get('id') for o in S['objects']}; k = 0
    for li in range(1, nl + 1):
        cm = lab == li
        if cm.sum() < 8: continue
        pm = cm[ij[:, 1], ij[:, 0]]; Pp = X[pm]; zgp = zg[pm]
        cen = Pp[:, :2].mean(0); Q = Pp[:, :2] - cen; w, V = np.linalg.eigh(Q.T @ Q); u = V[:, 1]; nn = np.array([-u[1], u[0]])
        a = Q @ u; b = Q @ nn
        L0, L1 = np.percentile(a, [2, 98]); th = np.percentile(b, 90) - np.percentile(b, 10)
        if L1 - L0 < 8 or th > 3.0: continue
        _, ti = TT.query(cen); tv = T[ti, :2]
        if np.dot(nn, cen - tv) < 0: nn = -nn; b = -b
        if u[0] * nn[1] - u[1] * nn[0] < 0: u = -u; a = -a; L0, L1 = -L1, -L0
        front = float(np.percentile(b, 20))
        base = c.sz(*cen); base = float(np.median(zgp)) if base is None else float(base)
        top0 = min(base + 30.0, float(np.percentile(Pp[:, 2], 98)) + 10.0)
        R = np.array([[u[0], nn[0], 0], [u[1], nn[1], 0], [0, 0, 1.0]])
        for Dp in (10.0, 8.0, 6.0):
            cc = cen + u * (L0 + L1) / 2 + nn * (front + Dp / 2)
            part = dict(shape='box', role='body', center=[float(cc[0]), float(cc[1]), float((base + top0) / 2)], size=[float(L1 - L0), Dp, float(top0 - base)], R=R.tolist())
            g = rect(part)
            if HM.H is not None:
                gx = np.linspace(g.bounds[0], g.bounds[2], 12); gy = np.linspace(g.bounds[1], g.bounds[3], 12)
                GX, GY = np.meshgrid(gx, gy); inn = shapely.contains_xy(g, GX, GY)
                if HM.occluded(np.c_[GX[inn], GY[inn], np.full(inn.sum(), -1e8)]).sum() > 2: continue
            cand = RT.query_ball_point(cc, np.hypot(L1 - L0, Dp) / 2 + 1) if RT is not None else []
            if cand:
                cand = np.array(cand); r0m = Rsem[cand] == 0
                if shapely.contains_xy(g, Rd[cand[r0m], 0], Rd[cand[r0m], 1]).sum() > 5: continue
            if g.distance(c.TL) < 3.0: continue
            while f'bldadd_v40_{k}' in ids: k += 1
            ids.add(f'bldadd_v40_{k}')
            out.append(dict(id=f'bldadd_v40_{k}', category='building', kind='stuff', parts=[part],
                            boxes=[dict(frame=-1, center=part['center'], size=part['size'], R=part['R'])],
                            provenance=dict(src='bldg_v40 lidar facade add', geometry='fitted', footprint='LiDAR facade line (PCA) + template depth %.0f m' % Dp,
                                            height='photo seg+depth cut (start p98+10 m, capped at highest level seen as building in >=2 frames +0.5 m), lidar p90 floor',
                                            template='box', n_lidar=int(len(Pp)), facade_len=round(float(L1 - L0), 1), facade_thick=round(float(th), 2))))
            break
    return out

def obj_bbox(ps):
    """Overall bounding box of multiple parts: corners of every part projected into the first part's frame, then bounded (parts with different orientations cannot use size directly)."""
    R = Rm(ps[0]); C = []
    for q in ps:
        c = np.asarray(q['center'], float); s = np.asarray(q['size'], float) / 2; Rq = Rm(q)
        C.append(c + (np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s) @ Rq.T)
    L = np.vstack(C) @ R; lo = L.min(0); hi = L.max(0); cw = R @ ((lo + hi) / 2)
    return dict(frame=-1, center=[float(x) for x in cw], size=[float(x) for x in hi - lo], R=R.tolist())

def write_unchanged(sin, sout):
    """Skipped segments also write output (= input unchanged) so the caller never reads a stale result."""
    os.makedirs(os.path.dirname(os.path.abspath(sout)), exist_ok=True)
    S = json.load(open(sin)); json.dump(S, open(sout + '.new', 'w'), allow_nan=False); os.replace(sout + '.new', sout)

def main(sin, sout, key, dry=False, logp=None):
    if os.path.realpath(sout) == os.path.realpath(sin): raise SystemExit('refuse: output == input')
    if logp and os.path.realpath(logp) == os.path.realpath(sin): raise SystemExit('refuse: log == input')
    c = D.Ctx(sin, key); S = c.S
    # Night scenes skipped: when the median brightness of the upper half of the photo is < 70 (nus night 16-56, day 100+) segmentation / depth are unreliable (a night scene in gold automation cell 1048 had fake buildings moved)
    fl = S['frames'][:: max(1, len(S['frames']) // 8)]
    br = [float(cv2.imread(f['image'], 0)[: int(cv2.imread(f['image'], 0).shape[0] / 2)].mean()) for f in fl if os.path.exists(f['image'])]
    if not br or float(np.median(br)) < 70:
        print(key, 'skip: night (upper-half brightness %.0f)' % float(np.median(br)))
        if logp: json.dump(dict(key=key, stat=dict(skip='night', brightness=round(float(np.median(br)), 1)), log=[]), open(logp, 'w'), indent=1)
        if not dry: write_unchanged(sin, sout)
        return
    c.TL = LineString(c.X[:, :2]) if len(c.X) > 1 else LineString([c.X[0, :2], c.X[0, :2] + 0.01])
    st = ST + key + '/materials'; pf = st + '/points_static_sem.npz'
    if not os.path.exists(pf):
        print(key, 'skip: no static sem')
        if not dry: write_unchanged(sin, sout)
        return
    d = np.load(pf); rm_ = np.isin(d['sem'], (0, 1)); Rd = d['xyz'][rm_].astype(float)[:, :2]; Rsem = d['sem'][rm_]
    RT = cKDTree(Rd) if len(Rd) else None
    LP = np.load(st + '/points.npz'); LX = LP['P'].astype(float); has_seg = 'lidar_seg' in LP.files
    if key.startswith('waymo'): LX = LX[LP['lidar_seg'] == 14] if has_seg else LX[:0]
    LT = cKDTree(LX[:, :2]) if len(LX) else None
    FR = Frames(S, key)
    if not FR.F:
        print(key, 'skip: no frames')
        if not dry: write_unchanged(sin, sout)
        return
    BOBJ = [(i, o) for i, o in enumerate(S['objects']) if is_bcat(o)]
    HM = HeightMap([it for _, o in BOBJ for it in items_of_obj(o)])
    FPS = {i: fp_of_obj(o) for i, o in BOBJ}
    log = []; newobjs = {}; stat = dict(fp=0, moved=0, lowered=0, split=0, untouched=0, reverted_final=0)

    def road_pts(U):
        if RT is None: return 0
        bb = U.bounds; cand = RT.query_ball_point([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2], np.hypot(bb[2] - bb[0], bb[3] - bb[1]) / 2 + 1)
        if not cand: return 0
        cand = np.array(cand); r0m = Rsem[cand] == 0; Ui = U.buffer(-1.5)
        return int(shapely.contains_xy(U, Rd[cand[r0m], 0], Rd[cand[r0m], 1]).sum()) + (int(shapely.contains_xy(Ui, Rd[cand[~r0m], 0], Rd[cand[~r0m], 1]).sum()) if not Ui.is_empty else 0)
    def overlap(U, oi):
        return float(sum(U.intersection(g).area for i2, g in FPS.items() if i2 != oi and g is not None and g.intersects(U)))
    def constraints(U, oi): return road_pts(U), float(U.distance(c.TL)), overlap(U, oi)

    def prep(oi, o, synth=False):
        pv = o.get('provenance')
        if not synth:
            if not (isinstance(pv, dict) and pv.get('src') == 'm_bldrebuild_ds fp') or not o.get('parts'): return None
            if 'refit_v40' in pv: return None
        parts = [p for p in o['parts'] if p.get('shape') == 'box' and p.get('center') is not None]
        if not parts or len(parts) != len(o['parts']) or any(abs(Rm(p)[2, 2]) < 0.999 for p in parts): return None
        cells = []
        for j, p in enumerate(parts):
            sz = np.asarray(p['size'], float); ax = 0 if sz[0] >= sz[1] else 1; L = sz[ax]; k = max(1, int(np.ceil(L / CELL)))
            for i in range(k): cells.append((j, ax, -L / 2 + i * L / k, -L / 2 + (i + 1) * L / k))
        zb = np.array([zbot(p) for p in parts]); zt = np.array([ztop(p) for p in parts])
        U0 = unary_union([rect(p) for p in parts]).buffer(0)
        B2, BN = boundary_samples(U0)
        if len(B2) < 4: return None
        ci = np.full(len(B2), -1); Qp = B2 - 0.3 * BN
        for k, (j, ax, s0, s1) in enumerate(cells):
            p = parts[j]; L = (Qp - np.asarray(p['center'], float)[:2]) @ Rm(p)[:2, :2]; hs = np.asarray(p['size'], float)[:2] / 2
            mm = (np.abs(L[:, 0]) <= hs[0] + 1e-3) & (np.abs(L[:, 1]) <= hs[1] + 1e-3) & (L[:, ax] >= s0 - 1e-3) & (L[:, ax] <= s1 + 1e-3) & (ci < 0)
            ci[mm] = k
        keep = ci >= 0; B2, BN, bc = B2[keep], BN[keep], ci[keep]
        cj = np.array([cl[0] for cl in cells]); nc = len(cells)
        nlev = int(np.ceil((zt - zb).max() / DZ))
        zz = zb[cj[bc]][:, None] + (np.arange(nlev)[None, :] + 0.5) * DZ
        bi, li = np.nonzero(zz < zt[cj[bc]][:, None])
        Xs0 = np.c_[B2[bi], zz[bi, li]]; Ns = BN[bi]; cs = bc[bi]
        VIS = FR.visibility(Xs0 + np.c_[Ns * 0.05, np.zeros(len(Ns))], [HM])
        Lmax = np.array([int(np.floor((zt[cl[0]] - zb[cl[0]]) / DZ + 1e-6)) for cl in cells]); hmin_l = int(np.ceil(HMIN / DZ))
        def evaluate(dx, dy):
            sup, thru, oth, frt, nfs = FR.classify(Xs0 + [dx, dy, 0], Ns, VIS)
            V = np.zeros((nc, nlev)); SU = np.zeros((nc, nlev)); TH = np.zeros((nc, nlev)); FT = np.zeros((nc, nlev)); NF = np.zeros((nc, nlev))
            np.add.at(V, (cs, li), sup - W_THRU * thru - W_OTH * oth); np.add.at(SU, (cs, li), sup); np.add.at(TH, (cs, li), thru)
            np.add.at(FT, (cs, li), frt); np.maximum.at(NF, (cs, li), nfs)
            tops = Lmax.copy(); tot = 0.0; info = SU.sum(1) + TH.sum(1)
            for k in range(nc):
                C = np.concatenate([[0], np.cumsum(V[k, :Lmax[k]])])
                if info[k] < 30: tot += C[-1] - W_FRONT * FT[k, :Lmax[k]].sum(); continue
                cand = np.arange(len(C)) >= min(hmin_l, Lmax[k]); Cm = np.where(cand, C, -1e18)
                best = int(np.flatnonzero(Cm >= Cm.max() - 1e-9)[-1]); tops[k] = best; tot += C[best] - W_FRONT * FT[k, :best].sum()
            return tot, tops, SU, TH, NF, info
        s0 = evaluate(0, 0)[0]
        TR = MultiPoint([tuple(x) for x in c.X[::3, :2]])
        pa, pb = nearest_points(U0, TR); nv = np.array([pb.x - pa.x, pb.y - pa.y]); nn = np.linalg.norm(nv)
        nv = nv / nn if nn > 1e-6 else np.array([1.0, 0.0])
        allsc = {}
        if not synth:
            for sv in np.arange(-S_BACK, S_FWD + 1e-6, STEP):
                if abs(sv) < 1e-9: continue
                t = (round(float(sv * nv[0]), 3), round(float(sv * nv[1]), 3)); allsc[t] = (evaluate(*t)[0], float(sv))
        return dict(o=o, oi=oi, parts=parts, cells=cells, zb=zb, zt=zt, U0=U0, B2=B2, bc=bc, nc=nc, evaluate=evaluate, s0=s0, allsc=allsc, synth=synth)

    def build_final(P, t):
        """After translation t: per-cell top from photos -> keep original height where evidence is insufficient -> LiDAR lower bound -> merge runs -> new parts (with dz ground correction)."""
        parts, cells, zb, zt, B2, bc, nc = (P[k] for k in ('parts', 'cells', 'zb', 'zt', 'B2', 'bc', 'nc'))
        dx, dy = t
        _, tops, SU, TH, NF, info = P['evaluate'](dx, dy)
        tops = tops.copy()
        capz = None
        if P['synth']:   # hard top cap for added buildings: top not above the highest layer seen as "building" in >= 2 frames +0.5 m; cells with no such layer count as having no evidence
            caps = np.full(nc, -1)
            for k in range(nc):
                hit = np.flatnonzero(NF[k] >= 2)
                if len(hit): caps[k] = int(hit.max()) + 1; tops[k] = min(tops[k], caps[k])
                else: info = info.copy(); info[k] = 0
            capz = np.array([zb[cl[0]] + max(caps.max(), 0) * DZ for cl in cells])
        topz = np.array([zb[cl[0]] + tops[k] * DZ for k, cl in enumerate(cells)])
        for k, cl in enumerate(cells):
            if info[k] < 30: topz[k] = zt[cl[0]]
        if P['synth']:   # added buildings have no "original height": cells without evidence take the highest top of the cells with evidence
            ev = [k for k in range(nc) if info[k] >= 30]
            if ev:
                hm = max(topz[k] for k in ev)
                for k in range(nc):
                    if info[k] < 30: topz[k] = hm
        lb_used = []
        for k, cl in enumerate(cells):
            m = bc == k
            if not m.any() or LT is None or P['synth']: lb_used.append(None); continue
            ii = set()
            for r in LT.query_ball_point(B2[m] + [dx, dy], 1.0): ii.update(r)
            z = LX[np.array(sorted(ii), int), 2] if ii else np.zeros(0); z = z[z > zb[cl[0]] + 1.0]
            if len(z) < 20: lb_used.append(None); continue
            lb = float(np.percentile(z, 90)) + 0.3; lb_used.append(round(lb, 1)); topz[k] = max(topz[k], lb)
        topz = np.minimum(topz, zt[[cl[0] for cl in cells]])
        if capz is not None: topz = np.minimum(topz, capz)
        runs = []
        for j in range(len(parts)):
            ks = [k for k, cl in enumerate(cells) if cl[0] == j]; seg = []
            for k in ks:
                a_, b_ = cells[k][2], cells[k][3]; h = topz[k]
                if seg and abs(seg[-1][2] - h) < STEP_MIN and abs(seg[-1][3] - h) < STEP_MIN:
                    seg[-1] = [seg[-1][0], b_, max(seg[-1][2], h), min(seg[-1][3], h)]
                else: seg.append([a_, b_, h, h])
            changed = True
            while changed and len(seg) > 1:
                changed = False
                for i, sgm in enumerate(seg):
                    if sgm[1] - sgm[0] < RUN_MIN:
                        nb = [x for x in (i - 1, i + 1) if 0 <= x < len(seg)]; jn = min(nb, key=lambda x: abs(seg[x][2] - sgm[2]))
                        a, b = sorted((i, jn)); seg[a] = [seg[a][0], seg[b][1], max(seg[a][2], seg[b][2]), min(seg[a][3], seg[b][3])]; del seg[b]; changed = True; break
            for sgm in seg: runs.append((j, sgm[0], sgm[1], sgm[2]))
        c0 = np.array(P['U0'].centroid.coords)[0]; g0 = c.sz(*c0); g1 = c.sz(*(c0 + [dx, dy]))
        dz = (g1 - g0) if (g0 is not None and g1 is not None and abs(g1 - g0) < 1.0) else 0.0
        newp = []
        for (j, a, b, top) in runs:
            p = parts[j]; R = Rm(p); sz = np.asarray(p['size'], float); ax = 0 if sz[0] >= sz[1] else 1
            loc = np.zeros(3); loc[ax] = (a + b) / 2
            cc = np.asarray(p['center'], float) + R @ loc + [dx, dy, 0]
            ns = sz.copy(); ns[ax] = b - a; base = zb[j] + dz; tz = top + dz; ns[2] = tz - base; cc[2] = (base + tz) / 2
            q = copy.deepcopy(p); q['center'] = [float(x) for x in cc]; q['size'] = [float(x) for x in ns]
            newp.append((q, float(top)))
        lowered = any(r[3] < zt[r[0]] - 0.5 for r in runs)
        short = any((top - zb[j]) < min(HMIN, zt[j] - zb[j]) - 0.01 for (j, a, b, top) in runs)   # every output run must be >= 3 m (runs that were already lower stay at least at the original height)
        return dict(short=short, t=t, newp=newp, runs=runs, lowered=lowered, dz=dz, lb=lb_used, info=info,
                    cells=[(cl[0], round(cl[2], 1), round(float(topz[k]), 1), int(info[k]), int(SU[k].sum()), int(TH[k].sum())) for k, cl in enumerate(cells)])

    preps = []
    for oi, o in enumerate(S['objects']):
        P = prep(oi, o)
        if P is not None: preps.append(P); stat['fp'] += 1
    if ADD:
        for ao in find_missing(c, S, key, LX, HM, d, RT, Rd, Rsem, has_seg):
            P = prep(None, ao, synth=True)
            if P is not None: preps.append(P); stat['add_cand'] = stat.get('add_cand', 0) + 1
    finals = {}   # key -> (o, newparts list, ent)
    for P in preps:
        o, oi = P['o'], P['oi']
        hmo = HeightMap([it for i2, o2 in BOBJ if i2 != oi for it in items_of_obj(o2)])
        U0 = P['U0']; c0 = constraints(U0, oi)
        orig = geom_eval(FR, P['parts'], hmo) if not P['synth'] else None
        cands = [(0.0, 0.0)]
        if not P['synth']:
            th0 = P['s0'] + max(120, 0.2 * abs(P['s0']))
            for t in sorted(P['allsc'], key=lambda t: -P['allsc'][t][0]):
                sc, sv = P['allsc'][t]
                if sc < th0: break
                if sv <= -S_BACK + 1e-6 or sv >= S_FWD - 1e-6 or abs(sv) < 1.0: continue
                cands.append(t)
                if len(cands) > NCAND: break
        res = []
        for t in cands:
            bf = build_final(P, t); ps = [q for q, _ in bf['newp']]
            U = unary_union([rect(q) for q in ps]).buffer(0); cc_ = constraints(U, oi)
            okc = (cc_[0] <= c0[0] + 5) and (cc_[1] >= min(c0[1], 3.0) - 1e-6) and (cc_[2] <= c0[2] + 5) and not bf['short']
            ev = geom_eval(FR, ps, hmo)
            res.append(dict(t=t, bf=bf, ev=ev, cons=[cc_[0], round(cc_[1], 1), round(cc_[2], 1)], okc=okc))
        r0 = res[0]; choice = None; why = 'no_change'
        if P['synth']:
            bf, ev = r0['bf'], r0['ev']
            hgt = max(r[3] for r in bf['runs']) - P['zb'][0]; evf = float((bf['info'] >= 30).mean()); sf = ev['sup'] / max(1, ev['sup'] + ev['thru'])
            sB = ev['supB'] / max(1, ev['sup'])   # "building" must be the majority of the photo support (retaining / boundary walls are mostly the wall class, lesson from 0362)
            ok = r0['okc'] and evf >= 0.5 and sf >= 0.6 and sB >= 0.6 and ev['sup'] >= 200 and hgt >= 3.0 and ev['score_nf'] > 0
            why = 'add_ok' if ok else 'add_reject'; choice = r0 if ok else None
        else:
            base_sc = orig['score']; best_t0 = r0['ev']['score'] if r0['okc'] else -1e18
            for r in res[1:]:
                if not r['okc']: continue
                if r['ev']['score'] >= base_sc + max(120, 0.2 * abs(base_sc)) and r['ev']['score'] >= best_t0 + 60 and (choice is None or r['ev']['score'] > choice['ev']['score']):
                    choice = r; why = 'move_ok'
            if choice is None and r0['bf']['lowered'] and r0['okc'] and r0['ev']['score_nf'] >= orig['score_nf'] + 30:
                choice = r0; why = 'lower_ok'
            if choice is None and r0['bf']['lowered']: why = 'lower_reject'
        ent = dict(id=o['id'], synth=P['synth'], why=why, orig=orig, cons0=[c0[0], round(c0[1], 1), round(c0[2], 1)], zt_orig=[round(float(x), 1) for x in P['zt']],
                   cands=[dict(t=r['t'], ev=r['ev'], cons=r['cons'], okc=r['okc'], runs=[(x[0], round(x[1], 1), round(x[2], 1), round(float(x[3]), 1)) for x in r['bf']['runs']]) for r in res],
                   chosen=None if choice is None else dict(t=choice['t'], runs=[(x[0], round(x[1], 1), round(x[2], 1), round(float(x[3]), 1)) for x in choice['bf']['runs']], cells=choice['bf']['cells'], lidar_lb=choice['bf']['lb']))
        log.append(ent)
        if choice is None:
            if not P['synth']: stat['untouched'] += 1
            continue
        bf = choice['bf']; dx, dy = choice['t']
        if not P['synth']:
            if (dx, dy) != (0.0, 0.0): stat['moved'] += 1
            if bf['lowered']: stat['lowered'] += 1
        else: stat['added'] = stat.get('added', 0) + 1
        newp = bf['newp']; n = len(newp); par = list(range(n))
        def fd(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        rp = [rect(q).buffer(0.05) for q, _ in newp]
        for i in range(n):
            for k in range(i + 1, n):
                if abs(newp[i][1] - newp[k][1]) < STEP_MIN and rp[i].intersects(rp[k]): par[fd(i)] = fd(k)
        groups = {}
        for i in range(n): groups.setdefault(fd(i), []).append(newp[i][0])
        if len(groups) > 1 and not P['synth']: stat['split'] += 1
        outs = []
        for gi, (_, ps) in enumerate(sorted(groups.items())):
            no = copy.deepcopy(o); no['parts'] = ps
            if len(groups) > 1: no['id'] = f"{o['id']}_s{gi}"
            no['boxes'] = [obj_bbox(ps)]
            npv = no['provenance']; npv['n_parts'] = len(ps)
            if not P['synth']:
                npv['snap_m'] = round(float(np.hypot(dx, dy)), 2)
                if bf['lowered']: npv['height'] = 'photo_cut+sensor_p97'
            npv['refit_v40'] = dict(tool='bldg_v40/fp_refit.py v6', dx=dx, dy=dy, dz=round(bf['dz'], 2), why=why,
                                     height='photo seg+depth per 8 m cell (only lower), lidar p90 floor', split_of=o['id'] if len(groups) > 1 else None,
                                     score_orig=None if orig is None else orig['score'], score_new=choice['ev']['score'])
            outs.append(no)
        finals[oi if oi is not None else ('add', o['id'])] = (o, outs, ent, oi)
    # final set check: overlap of changed / added buildings with the other final buildings must not grow by more than 5 m^2
    for _ in range(200):
        cur = dict(FPS)
        for kk, (o, outs, ent, oi) in finals.items(): cur[kk] = unary_union([fp_of_obj(x) for x in outs]).buffer(0)
        bad = []
        for kk, (o, outs, ent, oi) in finals.items():
            U = cur[kk]; ov1 = float(sum(U.intersection(g).area for k2, g in cur.items() if k2 != kk and g is not None and g.intersects(U)))
            ov0 = overlap(FPS[oi], oi) if oi is not None else 0.0
            if ov1 > ov0 + 5: bad.append(kk)
        if not bad: break
        adds = [kk for kk in bad if isinstance(kk, tuple)]
        for kk in (adds if adds else bad):   # on conflict revert added buildings first (moving footprint buildings onto real facades has priority); footprint buildings are reverted only when no added building is involved
            finals[kk][2]['why'] += '|reverted_final_overlap'; del finals[kk]; stat['reverted_final'] += 1
    else:
        raise SystemExit('final overlap check did not converge')
    # statistics recomputed on the final output (reverted buildings are not counted)
    stat.update(moved=0, lowered=0, split=0, added=0)
    for kk, (o, outs, ent, oi) in finals.items():
        r = outs[0]['provenance']['refit_v40']
        if isinstance(kk, tuple): stat['added'] += 1; continue
        if (r['dx'], r['dy']) != (0.0, 0.0): stat['moved'] += 1
        if outs[0]['provenance'].get('height') == 'photo_cut+sensor_p97': stat['lowered'] += 1
        if len(outs) > 1: stat['split'] += 1
    print(key, stat)
    if logp: json.dump(dict(key=key, stat=stat, log=log), open(logp, 'w'), indent=1)
    if dry: return
    objs = []
    for i, o in enumerate(S['objects']): objs.extend(finals[i][1] if i in finals else [o])
    for kk, v in finals.items():
        if isinstance(kk, tuple): objs.extend(v[1])
    old_ids = [o.get('id') for i, o in enumerate(S['objects']) if i not in finals]
    new_ids = [x.get('id') for v in finals.values() for x in v[1]]
    assert len(new_ids) == len(set(new_ids)) and not (set(new_ids) & set(old_ids)), 'dup id'
    S['objects'] = objs
    os.makedirs(os.path.dirname(os.path.abspath(sout)), exist_ok=True)
    json.dump(S, open(sout + '.new', 'w'), allow_nan=False); os.replace(sout + '.new', sout)

if __name__ == '__main__':
    a = sys.argv[1:]; dry = '--dry' in a; a = [x for x in a if x != '--dry']
    lg = None
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; del a[i:i + 2]
    main(a[0], a[1], a[2], dry, lg)
