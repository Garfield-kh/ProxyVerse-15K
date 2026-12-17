#!/usr/bin/env python3
"""wall_cut.py SCENE_IN SCENE_OUT KEY [--dry] [--log LOG.json]
(wall_v40, driving "fake tall wall / wall too tall" fix, v5 = r4 + 12 further fixes)
Objects: all buildings/walls with category in {wall, building, house} that are **not handled by the building worker (bldg_v40)** (map footprint buildings src='m_bldrebuild_ds fp',
bldg_v40 infill buildings bldadd_v40_*, skip those already carrying refit_v40): poly facade walls / facade-line buildings (nus RANSAC wall lines, LiDAR stop-plane walls,
Waymo structure facade-line buildings...) and upright box building blocks (run/resid/far/keep/no source). Lower only, never raise; prefer no change.
Production path uses only rules + sensors/pseudo-labels (photo segmentation labels/seg, fused depth labels/depth(+conf), real LiDAR points.npz, pseudo-depth semantic points); no large model calls.

Per object:
 1 Split into "blocks": poly = one footprint polygon + bottom/top; box part = one rectangle + bottom/top. Blocks are cut along the long axis into cells <= CELL (wall 4 m, building 6 m).
 2 Sample the block outer surface at 1 m x 0.5 m, project into <=24 frames (line-of-sight occlusion = top-height map of other buildings/walls + this object), judge per point per frame:
    SUP the photo is building/wall (for wall objects "fence" also counts; fences are see-through so depth is not checked) and depth agrees;
    THRU sky / photo clearly farther (non-building q>1.3d+3; building q>1.35d+4 and conf>=2 - the case where a building behind a wall is counted as wall);
    OTH other categories at the same depth (shrub, utility box, vehicle...); photo clearly nearer = occluded, not counted.
    per cell per level v = SUP - 1.2*THRU - 0.3*OTH; cell top = argmax of the prefix sum (ties take the highest); lower only, never raise;
    minimum: wall 0.8 m, building 2.5 m (anything already shorter is left alone); SUP+THRU < 30 in a cell = insufficient evidence -> keep the original height.
 3 LiDAR lower bound: "structure" LiDAR points within the cell and <=1 m of the block footprint (Waymo lidar_seg=14; unlabeled points inherit the class of the nearest labeled point within 0.5 m / pseudo-depth semantic
    points; for nus the nearest pseudo-depth semantic point within 0.5 m in {building, wall, fence}) >=15 -> cell top >= p90+0.2 m (and not above the original top).
 4 Merge segments: adjacent cell tops in the same block with a difference < STEP (wall 1.5 m, building 3 m) are merged; a segment < 3 m is merged into the neighbouring segment (take the higher).
 5 Final geometry re-check: resample the new outer surface, recompute occlusion; the score excluding FRONT must be >= original score + max(30, 5%|original score|), otherwise the whole object is left unchanged.
 6 Output: box objects = split into parts per segment within the same object (boxes recomputed from part corners); poly objects = change height directly when there is only one segment, otherwise
    cut into multiple poly objects per segment (id + _wN). Add a wall_v40 record to provenance (a bare string is wrapped as {'src': original string, ...}).
 7 Night scenes (median brightness of the upper half of the photo <70, or the photo cannot be read): skip the whole segment, output = input.
 Write .new then mv; reject NaN; reject output=input and log=input; objects already carrying wall_v40 are skipped (rerunnable).
Suggested chain order: v6 -> bldg_v40/fp_refit.py (footprint buildings) -> this script (remaining buildings/walls; skips footprint/infill buildings) -> frag_v40/frag_fix.py (pull thin building skins into boxes / merge thin slabs, using the lowered heights)."""
import json, sys, os, copy, re
import numpy as np, cv2
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpr_base as B          # frozen copy of bldg_v40/fp_refit.py v7 (Frames / HeightMap / depth_scale)
D = B.D
import shapely
IN_NAN = [False]   # the input itself contains NaN (e.g. marking in an automated gold cell), passed through unchanged; new objects are checked separately
from shapely.geometry import Polygon, LineString, box as sbox
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely import affinity
from scipy.spatial import cKDTree

ST = B.ST
SKY, BLD, WAL, FEN, VEG = 10, 2, 3, 4, 8
DZ = 0.5
W_THRU, W_OTH = 1.2, 0.3
CAT_OK = ('wall', 'building', 'house')
P = dict(wall=dict(cell=4.0, hmin=0.8, step=1.5, run=8.0), building=dict(cell=6.0, hmin=3.0, step=3.0, run=6.0))   # run = minimum segment length (guard against jaggies / crenellations)
RUN_MIN = 3.0; INFO_MIN = 30; LB_N = 15; DMAX_WALL = 30.0
BLD_HMAX = float(os.environ.get('BLD_HMAX', '8'))   # for buildings process only original height <=8 m (r3 gold check: buildings >8 m had 34 wrong lowerings vs 16 correct; photos are unreliable for the upper part of tall buildings)
BLD_TH_RATIO = 1.5   # buildings: only lower if in the cut-away part THRU >= 1.5x SUP and >=10 (must not lower a building from OTH = tree/vehicle alone)
WALL_TOL = tuple(float(x) for x in os.environ.get('WALL_TOL', '0.08,0.8').split(','))   # wall SUP depth tolerance |q-d| < a*d + b; building behind a wall THRU: q > (1+1.5a)d + 2b

def kind_of(o): return 'wall' if str(o.get('category', '')).lower() == 'wall' else 'building'

def src_of(o):
    pv = o.get('provenance'); return str(pv.get('src') if isinstance(pv, dict) else pv)

def skip_reason(o):
    if str(o.get('category', '')).lower() not in CAT_OK: return 'cat'
    pv = o.get('provenance')
    if isinstance(pv, dict) and ('wall_v40' in pv or 'refit_v40' in pv): return 'done'
    if 'm_bldrebuild_ds fp' in src_of(o) or str(o.get('id', '')).startswith('bldadd_v40'): return 'bldg_agent'
    return None

def pieces_of(o):
    """[(Polygon, zb, zt, part_index or None)]; any non-upright box / invalid geometry -> None (not processed)."""
    if o.get('poly'):
        q = np.asarray(o['poly'], float); h = float(o.get('height') or 0)
        if q.ndim != 2 or q.shape[1] < 3 or len(q) < 3 or not np.isfinite(q).all() or not (h > 0): return None
        g0 = Polygon(q[:, :2])
        if not g0.is_valid or len(g0.interiors) or g0.area < 0.05 or np.ptp(q[:, 2]) > 0.05: return None   # only accept valid polys with no holes and a consistent bottom z
        g = g0
        zb = float(q[:, 2].min()); return [(g, zb, zb + h, None)]
    ps = o.get('parts') or []
    if not ps: return None
    out = []
    for j, p in enumerate(ps):
        if p.get('shape') != 'box' or p.get('center') is None or p.get('size') is None: return None
        R_ = B.Rm(p)
        if not np.isfinite(R_).all() or np.abs(R_[2, :2]).max() > 0.003 or np.abs(R_[:2, 2]).max() > 0.003: return None   # strictly upright (even a 2 degree tilt is rejected)
        out.append((B.rect(p), B.zbot(p), B.ztop(p), j))
    return out

def long_axis(g):
    r = g.minimum_rotated_rectangle; C = np.asarray(r.exterior.coords)[:4, :2]
    e1, e2 = C[1] - C[0], C[2] - C[1]
    u = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2; u = u / max(np.linalg.norm(u), 1e-9)
    return u

def face_samples(pcs, step=1.0):
    """pcs = [(Polygon, zb, zt)]: sample the outer surface at 1 m x 0.5 m, drop faces inside other blocks. Return X, N, piece index."""
    X, N, I = [], [], []
    for pi, (g, zb, zt) in enumerate(pcs):
        g = orient(g, 1.0); C = np.asarray(g.exterior.coords)[:, :2]
        zs = np.arange(zb + DZ / 2, zt, DZ)
        if not len(zs): continue
        for a, b in zip(C[:-1], C[1:]):
            L = np.linalg.norm(b - a)
            if L < 1e-6: continue
            t = (b - a) / L; nrm = np.array([t[1], -t[0]]); k = max(1, int(round(L / step)))
            pts = a + ((np.arange(k) + 0.5) / k)[:, None] * (b - a)
            for z in zs:
                X.append(np.c_[pts, np.full(k, z)]); N.append(np.tile(nrm, (k, 1))); I.append(np.full(k, pi))
    if not X: return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0, int)
    X = np.vstack(X); N = np.vstack(N); I = np.concatenate(I); keep = np.ones(len(X), bool)
    probe = X[:, :2] + 0.3 * N
    for pi, (g, zb, zt) in enumerate(pcs):
        inn = shapely.contains_xy(g, probe[:, 0], probe[:, 1]) & (X[:, 2] <= zt) & (X[:, 2] >= zb) & (I != pi)
        keep &= ~inn
    return X[keep], N[keep], I[keep]

def classify(FR, X, N, VIS, wallobj):
    """Return per-point sup, thru, oth, frt (accumulated over frames). Wall objects: fence pixels count as SUP and depth is not checked (fences are see-through)."""
    n = len(X); sup = np.zeros(n, np.int32); thru = np.zeros(n, np.int32); oth = np.zeros(n, np.int32); frt = np.zeros(n, np.int32)
    for fi, F in enumerate(FR.F):
        Y = X @ F['w2c'][:3, :3].T + F['w2c'][:3, 3]; d = Y[:, 2]; rng = np.linalg.norm(Y, axis=1)
        face = ((F['cam'][:2] - X[:, :2]) * N).sum(1) > 0
        m = face & (d > 1) & (rng < (DMAX_WALL if wallobj else 80)) & VIS[:, fi]   # distance uses the true distance; walls use only observations within 30 m (segmentation boundaries are blurry at distance, the layers above/below the wall top cannot be separated)
        if not m.any(): continue
        idx = np.flatnonzero(m); dd = d[idx]
        u = np.floor(F['K'][0, 0] * Y[idx, 0] / dd + F['K'][0, 2]).astype(int); v = np.floor(F['K'][1, 1] * Y[idx, 1] / dd + F['K'][1, 2]).astype(int)
        ok = (u >= 0) & (u < F['W']) & (v >= 0) & (v < F['H'])
        idx, dd, u, v = idx[ok], dd[ok], u[ok], v[ok]
        sg = F['seg'][v, u]; q = F['q'][v, u]; va = F['valid'][v, u]; cf = F['conf'][v, u]
        bld = (sg == BLD) | (sg == WAL); sky = sg == SKY; fen = sg == FEN
        occ = ~sky & va & (q < 0.75 * dd - 1)
        if wallobj:
            # walls: tighter depth tolerance (WALL_TOL), a building a few metres behind a wall no longer counts as wall support (lesson from 0531/1024360: buildings 3-8 m behind the wall were all SUP under the old 0.2d+2 tolerance)
            fsup = fen & ~occ
            a_, b_ = WALL_TOL
            th = sky | (~occ & va & ~bld & ~fen & (q > 1.3 * dd + 3)) | (va & bld & (cf >= 2) & (q > (1 + a_ * 1.5) * dd + b_ * 2))
            sp = (bld & va & ~occ & ~th & (np.abs(q - dd) < a_ * dd + b_)) | fsup
        else:
            th = sky | (~occ & va & ~bld & (q > 1.3 * dd + 3)) | (va & bld & (cf >= 2) & (q > 1.35 * dd + 4))
            sp = bld & va & ~occ & ~th & (np.abs(q - dd) < 0.2 * dd + 2)
        tol = (WALL_TOL[0] * dd + WALL_TOL[1]) if wallobj else (0.2 * dd + 2)
        skyconf = sky & va & (cf >= 3) & (q < 1.5 * dd + 3)   # segmentation says sky but reliable depth says something is here -> unknown
        th = th & ~skyconf; sp = sp & ~skyconf
        ot = va & ~(sky | th | occ | sp) & (np.abs(q - dd) < tol)   # OTH only takes points depth-compatible with the candidate face; clearly in front = occlusion/unknown
        fr = occ & bld & (cf >= 2)
        np.add.at(sup, idx[sp], 1); np.add.at(thru, idx[th], 1); np.add.at(oth, idx[ot], 1); np.add.at(frt, idx[fr], 1)
    return sup, thru, oth, frt

def struct_lidar(key, st):
    """Structure LiDAR points (building/wall/fence). Waymo: lidar_seg=14; unlabeled points inherit the class of the nearest labeled point within 0.5 m; if there is no labeled neighbour, look at pseudo-depth semantic points.
    nus: nearest pseudo-depth semantic point within 0.5 m in {building, wall, fence}."""
    LP = np.load(st + '/points.npz'); X = LP['P'].astype(np.float64)
    ds = np.load(st + '/points_static_sem.npz'); SX = ds['xyz'].astype(np.float64); SS = ds['sem']
    ST_ = cKDTree(SX) if len(SX) else None
    def by_sem(Y):
        if ST_ is None or not len(Y): return np.zeros(len(Y), bool)
        dd, ii = ST_.query(Y, distance_upper_bound=0.5); ok = np.isfinite(dd); r = np.zeros(len(Y), bool)
        r[ok] = np.isin(SS[ii[ok]], (BLD, WAL, FEN)); return r
    if key.startswith('waymo') and 'lidar_seg' in LP.files:
        s = LP['lidar_seg']; lab = s >= 0; keep = s == 14
        un = np.flatnonzero(~lab)
        if lab.any() and len(un):
            LT = cKDTree(X[lab]); dd, ii = LT.query(X[un], distance_upper_bound=0.5); ok = np.isfinite(dd)
            keep[un[ok]] = s[lab][ii[ok]] == 14
            rest = un[~ok]
        else: rest = un
        keep[rest] = by_sem(X[rest])
        return X[keep]
    return X[by_sem(X)]

def scale_ok(st):
    import glob as _g
    fs = sorted(_g.glob(f"{st}/sensor_depth/*.png")); n = 0
    for p in fs[:: max(1, len(fs) // 4)][:4]:
        q = f"{st}/labels/depth/{os.path.basename(p)}"
        if not os.path.exists(q): continue
        a = cv2.imread(p, -1); b = cv2.imread(q, -1)
        if a is None or b is None: continue
        a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_NEAREST)
        n += int(((a > 0) & (b > 0) & (a < 65000)).sum() > 50)
    return n >= 2

def main(sin, sout, key, dry=False, logp=None):
    def same(a, b): return os.path.realpath(a) == os.path.realpath(b) or (os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b))
    for p_ in [sout, sout + '.new'] + ([logp, logp + '.new'] if logp else []):   # outputs/temp/logs must not alias the input (including symlinks and hard links)
        if same(p_, sin): raise SystemExit('refuse: %s aliases input' % p_)
    c = D.Ctx(sin, key); S = c.S
    IN_NAN[0] = 'NaN' in open(sin).read()
    def unchanged(stat):
        print(key, stat)
        if logp: json.dump(dict(key=key, stat=stat, log=[]), open(logp + '.new', 'w'), indent=1); os.replace(logp + '.new', logp)
        if not dry:
            os.makedirs(os.path.dirname(os.path.abspath(sout)), exist_ok=True)
            json.dump(S, open(sout + '.new', 'w'), allow_nan=IN_NAN[0]); os.replace(sout + '.new', sout)
    fl = S['frames'][:: max(1, len(S['frames']) // 8)]; br = []
    for f in fl:
        im = cv2.imread(f['image'], 0) if os.path.exists(f.get('image', '')) else None
        if im is not None: br.append(float(im[: im.shape[0] // 2].mean()))
    if not br or float(np.median(br)) < 70: return unchanged(dict(skip='night_or_noimg', brightness=round(float(np.median(br)), 1) if br else None))
    st = ST + key + '/materials'
    if not os.path.exists(st + '/points_static_sem.npz') or not os.path.exists(st + '/points.npz'): return unchanged(dict(skip='no_sensor'))
    if not scale_ok(st): return unchanged(dict(skip='depth_scale_uncalibrated'))   # if depth scale cannot be calibrated, skip the whole segment
    FR = B.Frames(S, key)
    if not FR.F: return unchanged(dict(skip='no_frames'))
    LX = struct_lidar(key, st); LT = cKDTree(LX[:, :2]) if len(LX) else None
    BOBJ = [(i, o) for i, o in enumerate(S['objects']) if B.is_bcat(o)]
    ITEMS = {i: B.items_of_obj(o) for i, o in BOBJ}
    log = []; finals = {}; stat = dict(cand=0, lowered=0, split=0, untouched=0, reject_final=0, skip_geom=0)
    for oi, o in BOBJ:
        if skip_reason(o): continue
        pcs = pieces_of(o)
        if pcs is None: stat['skip_geom'] += 1; continue
        kd = kind_of(o); pr = P[kd]; wallobj = kd == 'wall'
        if not wallobj and max(zt - zb for _, zb, zt, _ in pcs) > BLD_HMAX: stat['skip_tall'] = stat.get('skip_tall', 0) + 1; continue
        stat['cand'] += 1
        hmo = B.HeightMap([it for i2, _ in BOBJ if i2 != oi for it in ITEMS[i2]])
        # cell
        cells = []          # (piece idx, u, a0, a1, origin)
        for pi, (g, zb, zt, _) in enumerate(pcs):
            u = long_axis(g); C = np.asarray(g.exterior.coords)[:, :2]; o0 = C.mean(0); a = (C - o0) @ u
            lo, hi = float(a.min()), float(a.max()); k = max(1, int(np.ceil((hi - lo) / pr['cell'] - 1e-6)))
            for i in range(k): cells.append((pi, u, lo + i * (hi - lo) / k, lo + (i + 1) * (hi - lo) / k, o0))
        X, N, I = face_samples([(g, zb, zt) for g, zb, zt, _ in pcs])
        if not len(X): continue
        ci = np.full(len(X), -1)
        for k, (pi, u, a0, a1, o0) in enumerate(cells):
            a = (X[:, :2] - o0) @ u; m = (I == pi) & (a >= a0 - 1e-3) & (a <= a1 + 1e-3) & (ci < 0); ci[m] = k
        keep = ci >= 0; X, N, I, ci = X[keep], N[keep], I[keep], ci[keep]
        hs = B.HeightMap([(g, zt) for g, zb, zt, _ in pcs])
        VIS = FR.visibility(X + np.c_[N * 0.05, np.zeros(len(N))], [hmo, hs])
        sup, thru, oth, frt = classify(FR, X, N, VIS, wallobj)
        zbs = np.array([pcs[cl[0]][1] for cl in cells]); zts = np.array([pcs[cl[0]][2] for cl in cells])
        lev = np.floor((X[:, 2] - zbs[ci]) / DZ).astype(int)
        nlev = int(max(1, max(len(np.arange(zbs[k] + DZ / 2, zts[k], DZ)) for k in range(len(cells)))))
        lev = np.clip(lev, 0, nlev - 1); nc = len(cells)
        V = np.zeros((nc, nlev)); SU = np.zeros((nc, nlev)); TH = np.zeros((nc, nlev)); OT = np.zeros((nc, nlev))
        np.add.at(OT, (ci, lev), oth)
        np.add.at(V, (ci, lev), sup - W_THRU * thru - W_OTH * oth); np.add.at(SU, (ci, lev), sup); np.add.at(TH, (ci, lev), thru)
        info = SU.sum(1) + TH.sum(1)
        topz = zts.copy(); why_c = []
        for k in range(nc):
            Lk = len(np.arange(zbs[k] + DZ / 2, zts[k], DZ))   # matches the sampling layer count (including the top residual layer)
            if info[k] < INFO_MIN or Lk < 1: why_c.append('noinfo'); continue
            Cs = np.concatenate([[0], np.cumsum(V[k, :Lk])])
            hmin_l = min(int(np.ceil(pr['hmin'] / DZ)), Lk)
            cand = np.arange(len(Cs)) >= hmin_l; Cm = np.where(cand, Cs, -1e18)
            best = int(np.flatnonzero(Cm >= Cm.max() - 1e-9)[-1])
            if best < Lk:   # local gate on the trimmed part (do not let whole-object total scores cancel each other out)
                sr, tr, orr = SU[k, best:Lk].sum(), TH[k, best:Lk].sum(), OT[k, best:Lk].sum()
                if not wallobj and not (tr >= BLD_TH_RATIO * sr and tr >= 10): why_c.append('weak_thru'); continue
                if wallobj and not (sr <= 0.5 * (tr + orr) and tr + orr >= 10): why_c.append('weak_thru'); continue
            topz[k] = min(zts[k], zbs[k] + best * DZ) if best < Lk else zts[k]; why_c.append('photo')
        # LiDAR lower bound
        lb = [None] * nc
        if LT is not None:
            for k, (pi, u, a0, a1, o0) in enumerate(cells):
                g = pcs[pi][0]; gb = g.buffer(1.0); bb = gb.bounds
                ii = LT.query_ball_point([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2], np.hypot(bb[2] - bb[0], bb[3] - bb[1]) / 2 + 0.5)
                if not ii: continue
                Q = LX[np.asarray(ii, int)]; a = (Q[:, :2] - o0) @ u
                m = (a >= a0) & (a <= a1) & (Q[:, 2] > zbs[k] + 0.5) & (Q[:, 2] < zts[k] + 3.0)
                if m.sum() < LB_N: continue
                m &= shapely.contains_xy(gb, Q[:, 0], Q[:, 1])
                if m.sum() < LB_N: continue
                v = float(np.percentile(Q[m, 2], 90)) + 0.2; lb[k] = round(v, 2); topz[k] = max(topz[k], min(v, zts[k]))
        # fill low-evidence cells: this cell has a structural LiDAR lower bound, and adjacent cells in the same piece (end cells check one side only) were lowered by photo -> top = max(adjacent top, LiDAR lower bound)
        # example: middle cell 13 votes = insufficient evidence, leaving 7.8 m between 2.5/1.9 m sides as a tall column; this cell LiDAR p90 = 1.9 m
        filled = []
        for k in range(nc):
            if why_c[k] != 'noinfo' or lb[k] is None: continue
            if not wallobj: continue   # for building objects, insufficient evidence always keeps original height
            nb = [j for j in (k - 1, k + 1) if 0 <= j < nc and cells[j][0] == cells[k][0]]
            if len(nb) == 2 and all(why_c[j] == 'photo' and topz[j] < zts[j] - 0.4 for j in nb):   # both sides lowered (do not extrapolate end cells)
                newt = min(zts[k], max(max(topz[j] for j in nb), lb[k]))
                hi = (X[:, 2] >= newt) & (ci == k)
                if sup[hi].sum() > max(5, thru[hi].sum()): continue   # do not fill if the trimmed part has more SUP than THRU
                topz[k] = newt; filled.append(k); why_c[k] = 'fill_lidar'
        # merge runs (cell order within the same piece)
        runs = []
        for pi in range(len(pcs)):
            ks = [k for k, cl in enumerate(cells) if cl[0] == pi]; seg = []
            for k in ks:
                h = topz[k]
                if seg and abs(seg[-1][2] - h) < pr['step'] and abs(seg[-1][3] - h) < pr['step']:
                    seg[-1] = [seg[-1][0], k, max(seg[-1][2], h), min(seg[-1][3], h)]
                else: seg.append([k, k, h, h])
            ch = True
            while ch and len(seg) > 1:
                ch = False
                for i, sg_ in enumerate(seg):
                    if cells[sg_[1]][3] - cells[sg_[0]][2] < min(pr['run'], 0.999 * (cells[ks[-1]][3] - cells[ks[0]][2])):
                        nb = [x for x in (i - 1, i + 1) if 0 <= x < len(seg)]; jn = min(nb, key=lambda x: abs(seg[x][2] - sg_[2]))
                        a_, b_ = sorted((i, jn)); seg[a_] = [seg[a_][0], seg[b_][1], max(seg[a_][2], seg[b_][2]), min(seg[a_][3], seg[b_][3])]; del seg[b_]; ch = True; break
            for sg_ in seg: runs.append((pi, sg_[0], sg_[1], float(sg_[2])))
        lowered = any(r[3] < pcs[r[0]][2] - 0.4 for r in runs)
        ent = dict(id=o['id'], cat=o.get('category'), src=src_of(o)[:80], rep='poly' if o.get('poly') else 'parts', zt=[round(p[2] - p[1], 2) for p in pcs],
                   cells=[(cl[0], round(cl[2], 1), round(float(topz[k] - zbs[k]), 1), int(info[k]), int(SU[k].sum()), int(TH[k].sum()), lb[k] if lb[k] is None else round(lb[k] - zbs[k], 1), why_c[k]) for k, cl in enumerate(cells)])
        if not lowered: ent['why'] = 'no_change'; log.append(ent); stat['untouched'] += 1; continue
        # new geometry
        newp = []     # (piece idx, Polygon, zb, zt)
        for (pi, k0, k1, top) in runs:
            g, zb, zt, _ = pcs[pi]; _, u, _, _, o0 = cells[k0]; a0 = cells[k0][2]; a1 = cells[k1][3]
            nrm = np.array([-u[1], u[0]]); Lb = 1e4
            strip = Polygon([o0 + u * a0 - nrm * Lb, o0 + u * a1 - nrm * Lb, o0 + u * a1 + nrm * Lb, o0 + u * a0 + nrm * Lb])
            sub = g.intersection(strip).buffer(0)
            subs = [s for s in (sub.geoms if hasattr(sub, 'geoms') else [sub]) if s.geom_type == 'Polygon' and s.area > 0.02]
            for s in subs: newp.append((pi, s, zb, min(top, zt), a0, a1, u, o0))
        if not newp: ent['why'] = 'geom_fail'; log.append(ent); continue
        # each cut piece area >=1 m2 and union = original footprint (difference <1%), otherwise unchanged
        if any(s.area < 1.0 for _, s, *_r in newp) or abs(unary_union([s for _, s, *_r in newp]).area - unary_union([g for g, *_r in pcs]).area) > 0.01 * unary_union([g for g, *_r in pcs]).area:
            ent['why'] = 'geom_frag'; log.append(ent); stat['geom_frag'] = stat.get('geom_frag', 0) + 1; continue
        # lower/not-lower alternates across parts of a multi-part object (crenellations across parts) -> unchanged
        if len(pcs) > 1:
            lowp = [any(r[3] < pcs[pi][2] - 0.4 for r in runs if r[0] == pi) for pi in range(len(pcs))]
            if any(lowp) and not all(lowp) and sum(lowp[i] != lowp[i + 1] for i in range(len(lowp) - 1)) > 1:
                ent['why'] = 'crenel'; log.append(ent); stat['crenel'] = stat.get('crenel', 0) + 1; continue
        def geval(pl):
            Xg, Ng, _ = face_samples(pl)
            if not len(Xg): return dict(snf=0.0, sup=0, thru=0, oth=0)
            hsg = B.HeightMap([(g, zt) for g, zb, zt in pl])
            Vg = FR.visibility(Xg + np.c_[Ng * 0.05, np.zeros(len(Ng))], [hmo, hsg])
            s_, t_, o_, f_ = classify(FR, Xg, Ng, Vg, wallobj)
            return dict(snf=round(float(s_.sum() - W_THRU * t_.sum() - W_OTH * o_.sum()), 1), sup=int(s_.sum()), thru=int(t_.sum()), oth=int(o_.sum()))
        e0 = geval([(g, zb, zt) for g, zb, zt, _ in pcs]); e1 = geval([(s, zb, zt) for _, s, zb, zt, *_ in newp])
        ent.update(orig=e0, new=e1, runs=[(r[0], r[1], r[2], round(r[3] - pcs[r[0]][1], 2)) for r in runs])
        if not (e1['snf'] >= e0['snf'] + max(30.0, 0.05 * abs(e0['snf']))):
            ent['why'] = 'reject_final'; log.append(ent); stat['reject_final'] += 1; continue
        # output objects
        outs = []
        tag = dict(tool='wall_v40/wall_cut.py v5', why='photo seg+depth per cell (only lower), struct-LiDAR p90 floor',
                   h_orig=[round(p[2] - p[1], 2) for p in pcs], h_new=[round(r[3] - pcs[r[0]][1], 2) for r in runs], score_orig=e0['snf'], score_new=e1['snf'])
        def with_tag(no, extra=None):
            pv = no.get('provenance'); pv = copy.deepcopy(pv) if isinstance(pv, dict) else {'src': pv}
            t = dict(tag); t.update(extra or {}); pv['wall_v40'] = t; no['provenance'] = pv; return no
        if o.get('poly'):
            q = np.asarray(o['poly'], float); zb0 = float(q[:, 2].min())
            if len(newp) == 1 and newp[0][1].equals_exact(pcs[0][0], 1e-6) or (len(runs) == 1):
                no = copy.deepcopy(o); no['height'] = float(runs[0][3] - pcs[0][1]); outs.append(with_tag(no))
            else:
                ids = {x.get('id') for x in S['objects']}
                for wi, (pi, s, zb, top, *_r) in enumerate(newp):
                    no = copy.deepcopy(o); C = np.asarray(orient(s, 1.0).exterior.coords)[:-1, :2]
                    no['poly'] = [[float(x), float(y), zb0] for x, y in C]; no['height'] = float(top - zb)
                    nid = f"{o['id']}_w{wi}"
                    while nid in ids: nid += 'x'
                    ids.add(nid); no['id'] = nid; outs.append(with_tag(no, dict(split_of=o['id'])))
        else:
            nps = []
            for (pi, s, zb, top, a0, a1, u, o0) in newp:
                p = copy.deepcopy(o['parts'][pcs[pi][3]]); R = B.Rm(p); sz = np.asarray(p['size'], float)
                ax = 0 if abs(R[:2, 0] @ u) >= abs(R[:2, 1] @ u) else 1
                cc = np.asarray(p['center'], float); ca = float((cc[:2] - o0) @ u)
                sgn = 1.0 if (R[:2, ax] @ u) >= 0 else -1.0
                lo_ = max(a0, ca - sz[ax] / 2); hi_ = min(a1, ca + sz[ax] / 2)
                if hi_ - lo_ < 0.05: continue
                shift = ((lo_ + hi_) / 2 - ca) * sgn
                ncen = cc + R[:, ax] * shift; ns = sz.copy(); ns[ax] = hi_ - lo_; ns[2] = top - zb; ncen[2] = (zb + top) / 2
                p['center'] = [float(x) for x in ncen]; p['size'] = [float(x) for x in ns]; nps.append(p)
            if not nps: ent['why'] = 'geom_fail'; log.append(ent); continue
            no = copy.deepcopy(o); no['parts'] = nps; no['boxes'] = [B.obj_bbox(nps)]; outs.append(with_tag(no))
        def finite(x):
            if isinstance(x, dict): return all(finite(v) for v in x.values())
            if isinstance(x, (list, tuple)): return all(finite(v) for v in x)
            if isinstance(x, float): return bool(np.isfinite(x))
            return True
        if not all(finite(no) and all(min(p['size']) > 0 for p in no.get('parts') or []) for no in outs):
            ent['why'] = 'nan_reject'; log.append(ent); stat['nan_reject'] = stat.get('nan_reject', 0) + 1; continue
        ent['why'] = 'lower_ok'; log.append(ent); stat['lowered'] += 1
        if len(outs) > 1: stat['split'] += 1
        finals[oi] = outs
    print(key, stat)
    if logp: json.dump(dict(key=key, stat=stat, log=log), open(logp + '.new', 'w'), indent=1); os.replace(logp + '.new', logp)
    if dry: return
    objs = []
    for i, o in enumerate(S['objects']): objs.extend(finals[i] if i in finals else [o])
    old_ids = [o.get('id') for i, o in enumerate(S['objects']) if i not in finals]
    new_ids = [x.get('id') for v in finals.values() for x in v]
    assert len(new_ids) == len(set(new_ids)) and not (set(new_ids) & set(old_ids)), 'dup id'   # input already has duplicate ids (terrain blocks); check new objects only
    S['objects'] = objs
    os.makedirs(os.path.dirname(os.path.abspath(sout)), exist_ok=True)
    json.dump(S, open(sout + '.new', 'w'), allow_nan=IN_NAN[0]); os.replace(sout + '.new', sout)

if __name__ == '__main__':
    a = sys.argv[1:]; dry = '--dry' in a; a = [x for x in a if x != '--dry']
    lg = None
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; del a[i:i + 2]
    main(a[0], a[1], a[2], dry, lg)
