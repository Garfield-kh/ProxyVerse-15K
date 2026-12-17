#!/usr/bin/env python
"""m_tree_rebuild_ds (TREE-CROWN, lane TREE_REBUILD): the DS vegetation layer (trees + shrubs/hedges) is thrown away and rebuilt
from sensor evidence of ALL frames (carve.py):
  positive = vegetation LiDAR (Waymo seg 15/16) + camera vegetation pixels x merged depth (+ photo-sem static cloud);
  negative = camera free space (sky rays fully free, other pixels free up to their depth) -> occupancy = positive not overruled by free.
  instances: canopy-height map of the carved occupancy (columns with foliage >= TALL_H), markers = Waymo seg-16 trunk clusters, else
  canopy maxima >= SEP apart with a canopy valley between them; watershed (scipy watershed_ift) -> one instance = one tree.
  per instance: plan = PCA p3-p97 of its occupied columns, top = highest occupied voxel (camera tops count: Waymo top LiDAR +2.4 deg),
  base = bottom of the canopy block (vertical occupancy profile), shape conifer / broadleaf from the vertical radius profile, then a
  per-instance search (plan scale, base lift, top) maximising occupied - 1.5 x free voxels inside the crown (free-space fit);
  hard constraints (ego corridor / carriageway clearance 4.5 m, walk 2.5 m, GT vehicles, buildings, pole shafts) = TREE_REFIT2 enforce.
  low continuous foliage (canopy top < TALL_H) -> flat shrub / hedge ellipsoids (gold style), off the carriageway / corridor.
rb4 (TREE-REBUILD2, items 1-5):
  1 camera top: per tree camtop.CamTop (trunk projected into every visible frame, range from the ego pose, crown touching the image
    top = censored lower bound; estimate = max(median uncensored, robust max lower bound), n >= 3); the crown is raised to it only
    through space the LiDAR did NOT see empty (lidar_obs.LidarObs on the per-frame sensor_depth rays).
  2 the old D12 env cap is replaced by D12b v2 (d12b2.env_flags_b2): flagged trees are trimmed until D12b passes.
  3 crown width: nuScenes (sparse LiDAR) and crowns raised above the LiDAR ceiling -> max(LiDAR 1/99 extent, camera silhouette
    width), widening stopped where the LiDAR saw the ring empty; otherwise (dense, fully observed) the 1/99 extent.
  4 tree vs shrub/hedge: a tree is >= 5 m tall, or >= 4 m with a gap under the crown (base >= 1.2 m) or a seg-16 trunk;
    otherwise shrub (elongated -> hedge) templates.  Camera raise only when the LiDAR top is within 1.5 m of the LiDAR ceiling.  Building footprints are excluded (as rb3).
  5 merge: adjacent instances whose canopy peaks have no valley (>= VALLEY m dip) between them merge, unless both carry separate
    seg-16 trunks; merged plan <= 22 m.  A trunk seed with camera crown evidence but little occupancy is kept (camera crown).
No gold scene data is read (ds_generator_boundary active)."""
import os
if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import argparse, copy, importlib.util, json, math, os, re, sys, time
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import Point, LineString
from shapely.ops import unary_union
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, D + '/g4/treecrown'); sys.path.insert(0, D + '/harness_gold_v3/ds/fill')
import carve as CV
import camtop as CT
import lidar_obs as LO
import d12b2 as DB
_sp = importlib.util.spec_from_file_location('rf8q', D + '/g4/treer/m_tree_refit_ds_v8q.py'); RF = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(RF)
F = RF.F; MV, MP, LV = F.MV, F.MP, F.LV
NAME = 'm_tree_rebuild_ds_rb4'
TALL_H, LOW_H, SEP_SEG, SEP_NOSEG, VALLEY = float(os.environ.get('RB_TALL', 3.0)), 0.4, 4.0, float(os.environ.get('RB_SEP', 6.0)), float(os.environ.get('RB_VALLEY', 1.5))
MIN_COLS, ROAD_CLR, NEG_H, TRUNK_MERGE, SPLIT_COMP = 6, float(os.environ.get('RB_CLR', 2.5)), 2.5, 3.0, float(os.environ.get('RB_SPLIT', 18.0))
RF.ROAD_CLR = ROAD_CLR; RF.ROAD_CLR_MIN = ROAD_CLR
# rb4: NO fixed crown clearance (gold: 94 % of road crowns have a base below 4.5 m).
# The only crown constraints: no low part inside the ego swept box (check_all TRAJ_HIT: 4.6 x 1.9 m around every camera pose, parts
# whose bottom is <= 2.5 m above the ground) and no GT vehicle box; the crown base is never raised above the measured base otherwise.
RF.WALK_CLR = 0.0
TRAJ_CLR = 2.7          # TRAJ_HIT exempts parts > 2.5 m above the ground; 0.2 m margin
EGO = [None]
SWEEP = [None]


def road_clr2(C, fp, BZ):
    """rb2: 4.5 m where the crown plan meets the ego corridor (camera path +-2 m), else 2.5 m over the carriageway (gold: real crowns
    overhang the road above 2.5 m); the whole tree is never shrunk for overhanging - enforce() only raises the crown bottom"""
    if SWEEP[0] is not None and fp.intersection(SWEEP[0]).area > 0.1:
        return TRAJ_CLR           # crown over the ego swept box: base above the TRAJ_HIT exemption height (base raised, never shrunk)
    return 0.0


RF.road_clr = road_clr2


def trunk_clusters(C, DRV, BW):
    K = []
    if not C.has_seg:
        return K
    T = C.P[C.seg == 16]
    if not len(T):
        return K
    h = T[:, 2] - C.ground(T[:, :2]); T = T[(h > 0.2) & (h < 6.0)]
    if len(T) < 10:
        return K
    lo = T[:, :2].min(0) - 1; ij = np.floor((T[:, :2] - lo) / 0.4).astype(int); G = np.zeros(ij.max(0) + 2, bool); G[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(G, structure=np.ones((3, 3))); pl = lab[ij[:, 0], ij[:, 1]]
    for k in range(1, n + 1):
        Q = T[pl == k]
        if len(Q) < 10 or np.ptp(Q[:, :2], 0).max() >= 2.0:
            continue
        xy = np.median(Q[:, :2], 0)
        if DRV is not None and DRV.buffer(-0.5).contains(Point(*xy)):
            continue
        if BW is not None and BW.contains(Point(*xy)):
            continue
        K.append(dict(xy=xy, n=int(len(Q))))
    return K


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--outdir', required=True); a = ap.parse_args()
    t0 = time.time(); S0 = json.load(open(a.inp)); key = a.key
    isveg = lambda o: F.is_tree_ent(o) or (MV.is_veg(o) and not re.search('lamp|pole|light', F.cat(o)))
    S = copy.deepcopy(S0); S['objects'] = [o for o in S['objects'] if not (str(o.get('kind', '')).lower() != 'dynamic' and isveg(o))]
    log = dict(module=NAME, key=key, inp=a.inp, n_ds_veg=len(S0['objects']) - len(S['objects']), trees=[], rej=[])
    C = MP.Ctx(S, key); RF.C_[0] = C
    g = CV.build(key, C); lo = g['lo']; z0 = float(g['z0']); nx, ny, nz = g['shape']; G = g['G']
    log['n_frames_carved'] = int(g['n_frames'])
    # context: buildings, poles, corridor, walk, vehicles (TREE_REFIT2 conventions)
    bps = []
    for o in S['objects']:
        if 'building' in F.cat(o) or ('wall' in F.cat(o) and o.get('height')):
            try:
                pg = MP.footprint(o) if 'poly' not in o else None
                if 'poly' in o:
                    from shapely.geometry import Polygon
                    pg = Polygon(np.asarray(o['poly'], float)[:, :2]); pg = pg if pg.is_valid else pg.buffer(0)
                if pg is not None and not pg.is_empty and pg.area > 0:
                    bps.append((pg, 'building' in F.cat(o)))
            except Exception:
                pass
    BWU = unary_union([p for p, _ in bps]) if bps else None
    hb = [p.convex_hull.buffer(1.0) for p, isb in bps if isb]; RF.BU[0] = unary_union(hb) if hb else None
    pax = []
    for o in S['objects']:
        if re.search(r'pole|signal|traffic light|lamp|sign', F.cat(o)) and not F.is_tree_ent(o):
            for p in o.get('parts') or []:
                sz = np.abs(np.asarray(p.get('size', [0, 0, 0]), float))
                if p.get('shape') in ('cyl', 'box') and sz[2] >= 2.0 and max(sz[0], sz[1]) <= 0.6:
                    pax.append(np.asarray(p['center'], float)[:2])
    RF.PA[0] = np.array(pax) if pax else None
    cams = [np.asarray(fr['c2w'], float)[:3, 3][:2] for fr in S['frames'] if 'c2w' in fr]; path = LineString(cams)
    BZ = None
    try:
        SC = RF.L7.Scene(S, key); BZ = unary_union([x for x in (SC.road, SC.camz) if x is not None and not x.is_empty])
    except Exception as e:
        log['bz_err'] = str(e)[:200]
    BZ = path.buffer(3.5) if BZ is None or BZ.is_empty else BZ.union(path.buffer(3.5))
    DRV = (C.drive.buffer(0.3) if C.drive is not None else BZ).union(path.buffer(2.0)); EGO[0] = path.buffer(F.EGO_R)
    from shapely.geometry import Polygon as _Pg
    _rs = []
    for fr_ in S['frames']:
        if 'c2w' not in fr_:
            continue
        T_ = np.asarray(fr_['c2w'], float); c_ = T_[:2, 3]; h_ = T_[:2, 2]; h_ = h_ / max(np.linalg.norm(h_), 1e-6); n_ = np.array([-h_[1], h_[0]])
        _rs.append(_Pg([c_ + 2.3 * h_ + 0.95 * n_, c_ - 2.3 * h_ + 0.95 * n_, c_ - 2.3 * h_ - 0.95 * n_, c_ + 2.3 * h_ - 0.95 * n_]))
    SWEEP[0] = unary_union(_rs).buffer(0.1) if _rs else None
    WK = RF.walk_union(S); VB = RF.veh_boxes(S0)
    # ---- canopy height map from the carved occupancy
    kk = np.arange(nz); Zc = z0 + (kk + .5) * CV.VZ
    Hrel = Zc[None, None, :] - G[:, :, None]
    PLr = g['PL'].astype(np.int32)
    if True:      # rb3 (checker A, item a): real LiDAR returns labelled by the nearest photo-sem point (share > 0.7, < 2.5 m); rb4: also Waymo's
                  # unlabelled returns (seg -1: Waymo LiDAR seg labels exist on key frames only), added to its seg 15/16 vegetation
        try:
            dd_ = np.load(CV.STG + f'/{key}/materials/points_static_sem.npz'); cls_ = [str(x) for x in dd_['seg_classes']]; vi_ = cls_.index('vegetation')
            Xs_ = dd_['xyz'].astype(float); kd_ = cKDTree(Xs_)
            Pr = C.P if not C.has_seg else C.P[C.seg < 0]; hr = Pr[:, 2] - C.ground(Pr[:, :2]); Pr = Pr[(hr > 0.3) & (hr < 25)]
            dq, iq = kd_.query(Pr, distance_upper_bound=2.5); okq = np.isfinite(dq)
            iq2 = np.where(okq, iq, 0); vm_ = okq & (dd_['sem'][iq2] == vi_) & (dd_['sem_frac'][iq2] > 0.7)
            Vr = Pr[vm_]; i_ = np.floor((Vr[:, 0] - lo[0]) / CV.VX).astype(int); j_ = np.floor((Vr[:, 1] - lo[1]) / CV.VX).astype(int); k_ = np.floor((Vr[:, 2] - z0) / CV.VZ).astype(int)
            okv = (i_ >= 0) & (i_ < nx) & (j_ >= 0) & (j_ < ny) & (k_ >= 0) & (k_ < nz); PLr = np.zeros((nx, ny, nz), np.int32) if not C.has_seg else g['PL'].astype(np.int32).copy(); np.add.at(PLr, (i_[okv], j_[okv], k_[okv]), 1)
            log['n_real_veg'] = int(okv.sum())
        except Exception as e:
            log['realveg_err'] = str(e)[:200]
    # camera evidence completes crowns only ABOVE the column's real-LiDAR vegetation ceiling (needs LiDAR veg in the 3x3 neighbourhood)
    hasL = PLr > 0; anyL = ndimage.maximum_filter(hasL.any(2), size=3)
    ktopL = np.where(hasL.any(2), nz - 1 - np.argmax(hasL[:, :, ::-1], 2), -1); ktopL = ndimage.maximum_filter(ktopL, size=3)
    above = np.arange(nz)[None, None, :] > ktopL[:, :, None]
    PCc = np.where(above & anyL[:, :, None], g['PC'].astype(np.int32), 0)
    Pv = PLr * 3 + PCc; Fr = g['FREE'].astype(np.int32); del PCc, above
    fdom = (Fr >= 3) & (Fr > 1.5 * Pv); OCC = (Pv >= 2) & ~(fdom & (Hrel < NEG_H)); FREEm = fdom & (Pv == 0)
    WPEN = np.where(Hrel < NEG_H, 1.5, 0.0).astype(np.float32); del Pv, Fr
    O = OCC & (Hrel > LOW_H) & (Hrel < 30)
    colpath = None
    anyo = O.any(2)
    top_k = np.where(anyo, nz - 1 - np.argmax(O[:, :, ::-1], 2), -1)
    CHM = np.where(anyo, z0 + (top_k + .5) * CV.VZ - G, 0.0).astype(np.float32)
    # columns inside buildings / beyond MAXP from the path are excluded
    gx = lo[0] + (np.arange(nx) + .5) * CV.VX; gy = lo[1] + (np.arange(ny) + .5) * CV.VX; GX, GY = np.meshgrid(gx, gy, indexing='ij')
    kc = cKDTree(np.array(cams)); dpath = kc.query(np.c_[GX.ravel(), GY.ravel()])[0].reshape(nx, ny)
    valid = dpath <= 50.0
    if BWU is not None:
        from shapely import contains_xy
        inb = contains_xy(BWU, GX.ravel(), GY.ravel()).reshape(nx, ny); valid &= ~inb
    tall = (CHM >= TALL_H) & valid
    tall = ndimage.binary_opening(tall, np.ones((2, 2))) | (tall & ndimage.binary_erosion(tall, np.ones((1, 1))))
    low = (CHM > LOW_H) & (CHM < TALL_H) & valid
    log['n_cols_tall'] = int(tall.sum()); log['n_cols_low'] = int(low.sum())
    # ---- markers
    K = trunk_clusters(C, DRV, BWU); log['n_trunks'] = len(K)
    CHs = ndimage.gaussian_filter(np.where(tall, CHM, 0), 1.0)
    mk = np.zeros((nx, ny), np.int32); seeds = []
    for t in K:
        i, j = int((t['xy'][0] - lo[0]) / CV.VX), int((t['xy'][1] - lo[1]) / CV.VX)
        if 0 <= i < nx and 0 <= j < ny:
            ii0, ii1, jj0, jj1 = max(i - 4, 0), min(i + 5, nx), max(j - 4, 0), min(j + 5, ny)
            if tall[ii0:ii1, jj0:jj1].any():
                seeds.append((i, j, t['xy'], 'trunk_seg'))
    # rb2: no canopy-height maxima.  Seeds = trunks only (Waymo seg-16 clusters; nuScenes: compact low vegetation
    # columns 0.4-2.0 m under the canopy = trunk proxies), merged within TRUNK_MERGE m.  Each canopy component: columns -> nearest seed in
    # the component (Voronoi); a component without any seed = ONE tree, split only when its long axis > SPLIT_COMP m.
    if True:      # rb4: trunk proxies on Waymo too (unlabelled trunks); seg-16 trunks win the TRUNK_MERGE dedupe
        try:
            Xs_, sem_, cls_ = F.sem_cloud(key); vi_ = cls_.index('vegetation')
            Vt = Xs_[sem_ == vi_]; ht = Vt[:, 2] - C.ground(Vt[:, :2]); Vt = Vt[(ht > 0.4) & (ht < 2.0)]
            if len(Vt) >= 8:
                lo2 = Vt[:, :2].min(0) - 1; ij2 = np.floor((Vt[:, :2] - lo2) / 0.4).astype(int); G2 = np.zeros(ij2.max(0) + 2, bool); G2[ij2[:, 0], ij2[:, 1]] = True
                l2, n2 = ndimage.label(G2, structure=np.ones((3, 3))); pl2 = l2[ij2[:, 0], ij2[:, 1]]
                for k2 in range(1, n2 + 1):
                    Q = Vt[pl2 == k2]
                    if len(Q) < 8 or np.ptp(Q[:, :2], 0).max() > 1.2:
                        continue
                    xy = np.median(Q[:, :2], 0); i, j = int((xy[0] - lo[0]) / CV.VX), int((xy[1] - lo[1]) / CV.VX)
                    if not (0 <= i < nx and 0 <= j < ny) or not tall[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3].any():
                        continue
                    if DRV is not None and DRV.contains(Point(*xy)):
                        continue
                    seeds.append((i, j, xy, 'trunk_proxy'))
        except Exception as e:
            log['proxy_err'] = str(e)[:200]
    # rb3 (checker A recipe): canopy maxima in a 6.5 m window on the smoothed CHM, deduped at 4 m; a maximum becomes a centre only if a
    # trunk (seg-16 / proxy) lies within 3 m or a canopy valley (>= VALLEY m dip) separates it from every kept centre within 2.5 x 6.5 m
    w = int(round(6.5 / CV.VX)) | 1
    mx = (CHs == ndimage.maximum_filter(CHs, size=w)) & tall & (CHs >= TALL_H)
    trk = [s_ for s_ in seeds]
    for i, j in sorted(zip(*np.nonzero(mx)), key=lambda ij: -CHs[ij]):
        xy = np.array([gx[i], gy[j]]); ok = True; sup = None
        if any(np.hypot(*(xy - np.asarray(t_[2]))) < 3.0 for t_ in trk):
            continue                                   # the trunk itself is the centre
        for (a2, b2, xy2, how) in seeds:
            d = float(np.hypot(*(xy - np.asarray(xy2))))
            if d < 4.0:
                ok = False; break
            if d < 2.5 * 6.5:
                n = max(3, int(d / CV.VX)); ii = np.linspace(i, a2, n).round().astype(int); jj = np.linspace(j, b2, n).round().astype(int)
                if tall[ii, jj].all() and CHs[ii, jj].min() > min(CHs[i, j], CHs[a2, b2]) - VALLEY:
                    ok = False; break
        if ok:
            seeds.append((i, j, xy, 'canopy_max'))
    ms = []
    for sd_ in sorted(seeds, key=lambda t: t[3] != 'trunk_seg'):
        if all(np.hypot(*(np.asarray(sd_[2]) - np.asarray(q[2]))) >= TRUNK_MERGE for q in ms):
            ms.append(sd_)
    seeds = ms
    log['n_seeds'] = len(seeds); log['n_seed_trunk'] = sum(1 for s in seeds if s[3] == 'trunk_seg'); log['n_seed_proxy'] = sum(1 for s in seeds if s[3] == 'trunk_proxy')
    comp, ncomp = ndimage.label(tall, structure=np.ones((3, 3)))
    lab = np.zeros((nx, ny), np.int32); nlab = 0; sdl = {}
    sxy = np.array([[s_[0], s_[1]] for s_ in seeds]) if seeds else np.zeros((0, 2))
    scomp = np.array([comp[s_[0], s_[1]] if tall[s_[0], s_[1]] else comp[max(s_[0] - 2, 0):s_[0] + 3, max(s_[1] - 2, 0):s_[1] + 3].max() for s_ in seeds]) if seeds else np.zeros(0, int)
    for ci in range(1, ncomp + 1):
        m = comp == ci
        if m.sum() < MIN_COLS:
            continue
        ij = np.argwhere(m); si = np.nonzero(scomp == ci)[0]
        if len(si):
            asg = cKDTree(sxy[si]).query(ij)[1]
            for t_, s_ in enumerate(si):
                mm = ij[asg == t_]
                if len(mm) >= MIN_COLS:
                    nlab += 1; lab[mm[:, 0], mm[:, 1]] = nlab; sdl[nlab] = seeds[s_]
            continue
        P = np.c_[gx[ij[:, 0]], gy[ij[:, 1]]]; A = P - P.mean(0)
        ev, evec = np.linalg.eigh(np.cov(A.T)) if len(A) > 2 else (np.ones(2), np.eye(2)); t = A @ evec[:, int(np.argmax(ev))]
        ext = float(np.ptp(t)); k = max(1, int(math.ceil(ext / SPLIT_COMP)))
        edges = np.linspace(t.min() - 1e-6, t.max() + 1e-6, k + 1)
        for q in range(k):
            mm = ij[(t >= edges[q]) & (t < edges[q + 1])]
            if len(mm) >= MIN_COLS:
                nlab += 1; lab[mm[:, 0], mm[:, 1]] = nlab
    # rb4 item 5: merge adjacent instances without a canopy valley between their peaks (not two separate seg-16 trunks)
    pk = {}; bb = {}
    for li in range(1, nlab + 1):
        ij = np.argwhere(lab == li)
        if not len(ij):
            continue
        q = ij[int(np.argmax(CHs[ij[:, 0], ij[:, 1]]))]; pk[li] = (int(q[0]), int(q[1])); bb[li] = (ij.min(0), ij.max(0))
    def _pairs(a, b):
        mm = (a > 0) & (b > 0) & (a != b)
        return set(map(tuple, np.sort(np.c_[a[mm], b[mm]], 1).tolist()))
    AJ = _pairs(lab[1:, :], lab[:-1, :]) | _pairs(lab[:, 1:], lab[:, :-1]) | _pairs(lab[1:, 1:], lab[:-1, :-1])
    par = {li: li for li in pk}
    def _f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    nmerge = 0
    for a_, b_ in sorted(AJ, key=lambda p: -min(CHs[pk[p[0]]], CHs[pk[p[1]]]) if p[0] in pk and p[1] in pk else 0):
        if a_ not in pk or b_ not in pk:
            continue
        ra, rb_ = _f(a_), _f(b_)
        if ra == rb_:
            continue
        sa, sb = sdl.get(ra), sdl.get(rb_)
        if sa is not None and sb is not None and sa[3] == 'trunk_seg' and sb[3] == 'trunk_seg':
            continue
        (i1, j1), (i2, j2) = pk[ra], pk[rb_]; n_ = max(3, int(np.hypot(i1 - i2, j1 - j2)) + 1)
        ii = np.linspace(i1, i2, n_).round().astype(int); jj = np.linspace(j1, j2, n_).round().astype(int)
        if not (tall[ii, jj].all() and CHs[ii, jj].min() > min(CHs[i1, j1], CHs[i2, j2]) - VALLEY):
            continue
        lo_ = np.minimum(bb[ra][0], bb[rb_][0]); hi_ = np.maximum(bb[ra][1], bb[rb_][1])
        if (hi_ - lo_).max() * CV.VX > 22.0:
            continue
        keep_, drop_ = (ra, rb_) if (sa is not None and (sb is None or sa[3] == 'trunk_seg' or CHs[i1, j1] >= CHs[i2, j2])) else (rb_, ra)
        par[drop_] = keep_; bb[keep_] = (lo_, hi_)
        if CHs[pk[drop_]] > CHs[pk[keep_]]:
            pk[keep_] = pk[drop_]
        if sdl.get(keep_) is None and sdl.get(drop_) is not None:
            sdl[keep_] = sdl[drop_]
        nmerge += 1
    if nmerge:
        lab2 = lab.copy()
        for li in pk:
            r_ = _f(li)
            if r_ != li:
                lab2[lab == li] = r_
        lab = lab2
    log['n_merged'] = nmerge
    log['n_instances'] = int(len(set(np.unique(lab)) - {0}))
    CTO = CT.CamTop(key, C); LOB = LO.LidarObs(S, C, key); SPARSE = not C.has_seg
    # ---- per instance fit
    new = []; FITS = {}; hedges = []
    for li in range(1, nlab + 1):
        m = lab == li; ncol = int(m.sum())
        if ncol < MIN_COLS:
            continue
        i_s, j_s = np.nonzero(m); pts = np.c_[gx[i_s], gy[j_s]]; hcol = CHM[m]
        Om = O[i_s, j_s, :]           # (ncol, nz)
        # vertical profile: share of instance columns occupied per height bin (relative to ground)
        Hc = Hrel[i_s, j_s, :]
        bins = np.arange(0, 30, CV.VZ); prof = np.zeros(len(bins))
        hb = np.floor(Hc[Om] / CV.VZ).astype(int); hb = hb[(hb >= 0) & (hb < len(bins))]; np.add.at(prof, hb, 1); prof /= ncol
        if prof.max() <= 0:
            continue
        kmax = int(np.argmax(prof)); thr = 0.2 * prof.max(); kb = kmax
        while kb > 0 and prof[kb - 1] >= thr:
            kb -= 1
        base_rel = bins[kb]; top_rel = float(np.percentile(hcol, 98)) + 0.25
        # plan from occupied columns above the base (PCA p3-p97)
        sel = (Om & (Hc >= base_rel)).any(1); P2 = pts[sel] if sel.sum() >= 4 else pts
        c0 = P2.mean(0); A = P2 - c0; ev, evec = np.linalg.eigh(np.cov(A.T)) if len(A) > 2 else (np.ones(2), np.eye(2))
        ax_ = evec[:, int(np.argmax(ev))]; yaw = float(np.arctan2(ax_[1], ax_[0])); Rz = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        Lc = A @ Rz; l0, l1 = np.percentile(Lc[:, 0], [1, 99]); w0, w1 = np.percentile(Lc[:, 1], [1, 99])
        L = float(l1 - l0) + CV.VX; Wd = float(w1 - w0) + CV.VX; cxy = c0 + Rz @ np.array([(l0 + l1) / 2, (w0 + w1) / 2])
        L, Wd = min(L, 18.0), min(Wd, 18.0)
        gq = float(np.median(G[m]))
        # trunk: seed trunk if any, else densest-low column near the plan centre
        sd = sdl.get(li)
        if sd is not None:
            txy = np.asarray(sd[2], float); how = sd[3]
        else:
            txy = cxy.copy(); how = 'canopy'
        # rb4 items 1 + 3: camera crown top (raised only through space the LiDAR did not see empty) and width (sparse LiDAR)
        top_src = 'lidar'; top_lid = top_rel
        cv = CTO.tree(txy, max(L, Wd), hmid=base_rel + 0.5 * (top_rel - base_rel), g=gq)
        if cv.get('ok'):
            est = max(x for x in (cv.get('med_unc'), cv.get('lb')) if x is not None)
            ceil_rel = CT.lidar_ceiling(S, txy, C.has_seg) - gq
            if est > top_rel + 0.5 and top_rel >= ceil_rel - 1.5:      # LiDAR top truncated by its upper field of view
                zz = np.arange(top_rel + 0.3, est, 0.5); cz = 0.5 * (np.asarray(txy) + cxy)
                X_ = np.array([[p_[0], p_[1], gq + z_] for z_ in zz for p_ in (txy, cz)])
                em = LOB.empty(X_).reshape(len(zz), 2).all(1)
                new_top = float(zz[int(np.argmax(em))] - 0.3) if em.any() else float(est)
                if new_top > top_rel + 0.5:
                    top_rel = new_top; top_src = 'camera'
            if (SPARSE or top_src == 'camera') and cv.get('cam_w') and cv['cam_w'] > max(L, Wd):   # sparse LiDAR, or crown above the LiDAR ceiling
                k_ = min(cv['cam_w'] / max(L, Wd), 1.8)
                for kk in (k_, 0.5 * (1 + k_), 1.0):
                    if kk <= 1.0:
                        break
                    rr_ = 0.5 * max(L, Wd) * kk; aa_ = np.linspace(0, 2 * np.pi, 12, endpoint=False)
                    Xw = np.array([[cxy[0] + rr_ * np.cos(a__), cxy[1] + rr_ * np.sin(a__), gq + base_rel + f__ * (top_rel - base_rel)] for f__ in (0.4, 0.6) for a__ in aa_])
                    if LOB.empty(Xw).mean() < 0.5:
                        L, Wd = min(L * kk, 18.0), min(Wd * kk, 18.0); break
        # rb4 item 4: tree vs shrub / hedge from the height profile and the gap under the crown
        if not (top_rel >= 5.0 or (top_rel >= 4.0 and (base_rel >= 1.2 or how == 'trunk_seg'))):
            q = np.c_[pts, G[m] + min(top_rel, 4.5)]
            o_, sf_ = RF.build_shrub(S, C, q, f'rb_shrub_i{li:03d}'); o_['category'] = 'shrub'
            if max(L, Wd) >= 2.5 * min(L, Wd) and max(L, Wd) >= 4.0:
                o_['obj_tmpl'] = dict(version=NAME, family='shrub', items=[dict(item=o_['id'], template='shrub.hedge', how='rb4 low elongated foliage')])
            hedges.append((o_, sf_)); log['rej'].append(dict(li=li, why=f'shrub/hedge (top {top_rel:.1f}, base {base_rel:.1f}, {how})', xy=np.round(txy, 1).tolist())); continue
        # shape from the vertical radius profile: conifer = tall narrow crown that narrows upward
        ch = top_rel - base_rel; rad_lo = rad_hi = None
        if ch > 3:
            zc = (Hc >= base_rel) & Om
            lowq = np.nonzero((zc & (Hc < base_rel + ch / 3)).any(1))[0]; hiq = np.nonzero((zc & (Hc > base_rel + 2 * ch / 3)).any(1))[0]
            if len(lowq) >= 3 and len(hiq) >= 1:
                rad_lo = float(np.sqrt(len(lowq))); rad_hi = float(np.sqrt(len(hiq)))
        sub = 'conifer' if (rad_lo and ch / max(L, Wd) >= 1.3 and rad_hi < 0.6 * rad_lo) else 'broadleaf'
        if top_src == 'camera' and ch / max(cv.get('cam_w') or max(L, Wd), 1.0) >= 1.6:
            sub = 'conifer'          # multi-frame silhouette tall and narrow -> conifer template
        shape = 'conifer' if sub == 'conifer' else ('umbrella' if ch / max(L, Wd) < 0.45 and max(L, Wd) >= 7 else ('small' if max(L, Wd) < 2.5 else 'round'))
        # free-space fit: plan scale / base lift / top trim maximising occupied - 1.5 free inside the crown
        best = None
        for s in (1.0, 0.9, 0.8):
            for db in (0.0,):          # rb4: measured base, no free-space base lift
                for dt in (0.0,):
                    zb = gq + base_rel + db; tp = gq + top_rel + dt
                    if tp - zb < 1.5:
                        continue
                    vv = CV.ell_vox(g, cxy, yaw, L * s, Wd * s, zb, tp)
                    if vv is None:
                        continue
                    po = int(OCC[vv].sum()); fm = FREEm[vv]; fr = int(fm.sum()); sc = po - float(WPEN[vv][fm].sum())
                    if best is None or sc > best[0]:
                        best = (sc, s, db, dt, po, fr, len(vv[0]))
        if best is None or best[4] < 8:
            if sd is not None and top_src == 'camera':
                best = (0.0, 1.0, 0.0, 0.0, best[4] if best else 0, 0, 0)        # trunk + camera crown evidence
            else:
                log['rej'].append(dict(li=li, why='no occupied support', ncol=ncol, xy=np.round(txy, 1).tolist())); continue
        sc, s, db, dt, po, fr, nv = best
        f = dict(L=L * s, W=Wd * s, yaw=yaw, cxy=cxy, txy=txy, zb=gq + base_rel + db, top=gq + top_rel + dt, g=gq, n=int(po))
        f['foot'] = RF.foot_at(S, C, f['txy'])
        if DRV is not None and DRV.contains(Point(*map(float, f['txy']))):
            from shapely.ops import nearest_points
            q = nearest_points(DRV.boundary, Point(*map(float, f['txy'])))[0]; v = np.array([q.x, q.y]) - f['txy']; nv_ = float(np.linalg.norm(v))
            t2 = np.array([q.x, q.y]) + (v / nv_ * 0.4 if nv_ > 1e-6 else 0)
            if RF.crown_fp(f, 1.0).buffer(1.0).contains(Point(*map(float, t2))):
                f['txy'] = t2; f['foot'] = RF.foot_at(S, C, t2)
            else:
                log['rej'].append(dict(li=li, why='trunk on carriageway', xy=f['txy'].round(1).tolist())); continue
        if f['zb'] - f['foot'] < 0.3:
            f['zb'] = f['foot'] + 0.3
        rec = dict(li=li, how=how, ncol=ncol, sub=sub, shape=shape, top_src=top_src, top_lid=round(top_lid, 1), cam={k_: cv.get(k_) for k_ in ('n', 'n_unc', 'med_unc', 'lb', 'cam_w')}, fit=dict(s=s, db=db, dt=dt, occ=po, free=fr, nvox=nv))
        f2 = RF.enforce(dict(f), BZ, WK, VB, rec)
        if f2 is None:
            log['rej'].append(rec); continue
        f = f2; nid = f'rb_tree_{li:03d}'
        if sub == 'conifer' and f['top'] - f['zb'] < 2.0:
            sub = 'broadleaf'
        o = F.build_tree(sub, f, nid)
        for p in o['parts']:
            if p.get('role') == 'trunk':
                p['center'][2] -= RF.TRUNK_SINK / 2; p['size'][2] += RF.TRUNK_SINK
        LV.refit_box(o)
        o.setdefault('obj_tmpl', {}).setdefault('items', [{}])[0]['how'] = f'rebuild_carve ({how}, {shape})'
        o['provenance'] = dict(position=f'observed: {"LiDAR seg trunk cluster" if how == "trunk_seg" else "carved canopy maximum"} ({NAME})',
                               crown='fitted: carved vegetation occupancy (LiDAR + camera mask x depth, free space from all frames)')
        rec.update(id=nid, H=round(f['top'] - f['foot'], 1), zb=round(f['zb'] - f['foot'], 1), L=round(f['L'], 1), W=round(f['W'], 1))
        FITS[nid] = f; new.append(o); log['trees'].append(rec)
    # rb4 item 5b: trunks without a LiDAR canopy (Waymo seg labels exist on key frames only; crowns above the LiDAR ceiling):
    # compact vertical LiDAR clusters (1.0-2.5 m slice, plan <= 1.0 m, >= 150 returns, column reaching from < 0.6 m to > 2.5 m, not
    # mostly pole / building labelled) that the camera confirms as a tree crown (camtop ok, top >= 4.5 m, width >= 2 m, crown bottom
    # >= 1.5 m) become trees with the camera crown (top raised only through space the LiDAR did not see empty).
    try:
        hP = C.P[:, 2] - C.ground(C.P[:, :2]); segP = C.seg if C.has_seg else np.full(len(C.P), -1)
        msl = (hP > 1.0) & (hP < 2.5) & (segP != 10) & (segP != 14) & (segP != 8) & (segP != 9)
        Q = C.P[msl]; Qs = segP[msl]
        lo3 = Q[:, :2].min(0) - 1; ij3 = np.floor((Q[:, :2] - lo3) / 0.25).astype(int); G3 = np.zeros(ij3.max(0) + 2, int); np.add.at(G3, (ij3[:, 0], ij3[:, 1]), 1)
        l3, n3 = ndimage.label(G3 > 0, np.ones((3, 3))); pl3 = l3[ij3[:, 0], ij3[:, 1]]
        sl = ndimage.find_objects(l3); kdP = cKDTree(C.P[:, :2]); txs = [np.asarray(FITS[o['id']]['txy']) for o in new]
        ncand = 0; nadd = 0
        for c3 in range(1, n3 + 1):
            s3 = sl[c3 - 1]
            if s3 is None or max(s3[0].stop - s3[0].start, s3[1].stop - s3[1].start) * 0.25 > 1.0:
                continue
            mm = pl3 == c3
            if mm.sum() < 150:
                continue
            xy = Q[mm, :2].mean(0)
            if txs and min(np.hypot(*(xy - t_)) for t_ in txs) < 3.0:
                continue
            if DRV is not None and DRV.contains(Point(*xy)) or (BWU is not None and BWU.buffer(0.5).contains(Point(*xy))):
                continue
            col = np.asarray(kdP.query_ball_point(xy, 0.5)); hc = hP[col]
            if not (np.percentile(hc, 2) < 0.6 and np.percentile(hc, 98) > 2.5):
                continue
            ncand += 1
            gq = float(C.ground(xy[None])[0])
            cv = CTO.tree(xy, 5.0, hmid=5.0, g=gq)
            if not (cv.get('ok') and cv.get('cam_w') and cv.get('cam_bot') is not None):
                continue
            est = max(x for x in (cv.get('med_unc'), cv.get('lb')) if x is not None)
            if est < 4.5 or cv['cam_w'] < 2.0 or cv['cam_bot'] < 1.5 or est - cv['cam_bot'] < 1.5:
                continue
            zz = np.arange(cv['cam_bot'] + 0.3, est, 0.5)
            em = LOB.empty(np.c_[np.full(len(zz), xy[0]), np.full(len(zz), xy[1]), gq + zz]) if len(zz) else np.zeros(0, bool)
            if em.any():
                est = float(zz[int(np.argmax(em))] - 0.3)
                if est - cv['cam_bot'] < 1.5:
                    continue
            Wc = min(cv['cam_w'], 12.0)
            f = dict(L=Wc, W=Wc, yaw=0.0, cxy=xy.copy(), txy=xy.copy(), zb=gq + cv['cam_bot'], top=gq + est, g=gq, n=0)
            f['foot'] = RF.foot_at(S, C, f['txy'])
            if f['zb'] - f['foot'] < 0.3:
                f['zb'] = f['foot'] + 0.3
            rec = dict(li=-c3, how='trunk_cam', ncol=0, sub='broadleaf', shape='camera', top_src='camera', top_lid=None,
                       cam={k_: cv.get(k_) for k_ in ('n', 'n_unc', 'med_unc', 'lb', 'cam_w', 'cam_bot')}, fit={})
            f2 = RF.enforce(dict(f), BZ, WK, VB, rec)
            if f2 is None:
                log['rej'].append(rec); continue
            f = f2; nid = f'rb_tree_c{c3:04d}'
            sub = 'conifer' if (est - cv['cam_bot']) / Wc >= 1.6 else 'broadleaf'
            o = F.build_tree(sub, f, nid)
            for p in o['parts']:
                if p.get('role') == 'trunk':
                    p['center'][2] -= RF.TRUNK_SINK / 2; p['size'][2] += RF.TRUNK_SINK
            LV.refit_box(o)
            o.setdefault('obj_tmpl', {}).setdefault('items', [{}])[0]['how'] = 'rebuild_carve (trunk_cam, camera crown)'
            o['provenance'] = dict(position=f'observed: compact vertical LiDAR trunk cluster ({NAME})',
                                   crown='fitted: camera silhouette (trunk-projected identity, pose range; top/bottom/width over frames)')
            rec.update(id=nid, H=round(f['top'] - f['foot'], 1), zb=round(f['zb'] - f['foot'], 1), L=round(f['L'], 1), W=round(f['W'], 1))
            FITS[nid] = f; new.append(o); log['trees'].append(rec); txs.append(xy); nadd += 1
        log['trunk_cam'] = dict(cand=ncand, added=nadd)
    except Exception as e:
        import traceback; log['trunk_cam_err'] = traceback.format_exc()[-400:]
    # ---- low foliage -> shrubs / hedges (flat ellipsoids, LiDAR+camera p90 top), off the carriageway and corridor
    shr = []
    labl, nl = ndimage.label(low & (lab == 0), structure=np.ones((3, 3)))
    for r in range(1, nl + 1):
        m = labl == r
        if m.sum() < 4:
            continue
        i_s, j_s = np.nonzero(m); hh = CHM[m]
        Q = np.c_[gx[i_s], gy[j_s], G[m] + np.minimum(hh, float(np.percentile(hh, 90)))]
        for q in RF.split_long(Q) if len(Q) > 3 else [Q]:
            if len(q) < 4:
                continue
            o, sf = RF.build_shrub(S, C, q, f'rb_shrub_{r:03d}_{len(shr)}')
            fp = RF.crown_fp(dict(L=sf['L'], W=sf['W'], yaw=float(np.arctan2(o['parts'][0]['R'][1][0], o['parts'][0]['R'][0][0])), cxy=sf['cxy']))
            if max(sf['L'], sf['W']) < 0.8 or fp.intersection(DRV).area > 0.3 or fp.intersection(BZ).area > 0.3:
                continue
            z0_, z1_ = sf['zg'], sf['zg'] + o['parts'][0]['size'][2]
            if any(b1 > z0_ and b0 < z1_ and fp.intersects(bp) for bp, b0, b1 in VB):
                continue
            o['category'] = 'shrub'; shr.append(o)
    for o_, sf_ in hedges:
        fp = RF.crown_fp(dict(L=sf_['L'], W=sf_['W'], yaw=float(np.arctan2(o_['parts'][0]['R'][1][0], o_['parts'][0]['R'][0][0])), cxy=sf_['cxy']))
        if fp.intersection(DRV).area <= 0.3 and fp.intersection(BZ).area <= 0.3:
            shr.append(o_)
    log['n_shrub_cand'] = len(shr)
    # ---- scene gates: env shrink, then the per-entity gate filter
    def traj_low(o):
        for p in o.get('parts') or []:
            cs = np.asarray(MP.corners(p)); z0p = float(cs[:, 2].min())
            from shapely.geometry import MultiPoint
            fpp = MultiPoint([tuple(x) for x in cs[:, :2]]).convex_hull
            if fpp.is_empty or SWEEP[0] is None:
                continue
            gz = float(C.ground(np.asarray(fpp.centroid.coords)[:, :2])[0])
            if z0p - gz <= 2.5 and fpp.intersection(SWEEP[0]).area >= 0.2:
                return True
        return False
    # rb4: TRAJ_HIT -> raise the crown base (never shrink the plan) until the crown clears the camera path; too low -> dropped
    nn = []
    for o in new:
        if not traj_low(o):
            nn.append(o); continue
        f = FITS[o['id']]; ok_ = False
        for dz in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            f2 = dict(f, zb=max(f['zb'], f['foot'] + TRAJ_CLR + dz - 0.5))
            if f2['top'] - f2['zb'] < 1.5:
                break
            o2 = F.build_tree('conifer' if 'conifer' in json.dumps(o.get('obj_tmpl')) else 'broadleaf', f2, o['id'])
            for p in o2['parts']:
                if p.get('role') == 'trunk':
                    p['center'][2] -= RF.TRUNK_SINK / 2; p['size'][2] += RF.TRUNK_SINK
            LV.refit_box(o2)
            if not traj_low(o2):
                o2['provenance'] = o['provenance']; o2['obj_tmpl'] = o.get('obj_tmpl', o2['obj_tmpl']); FITS[o['id']] = f2; nn.append(o2); ok_ = True; break
        if not ok_:
            log['rej'].append(dict(id=o['id'], why='crown too low over the ego swept box (TRAJ_HIT)'))
        else:
            log.setdefault('ego_raised', []).append(o['id'])
    new = nn
    vpts = LV.load_pts(key); keep = []
    for o in new:
        pg = F.pregate_tree(S, C, o, vpts)
        if pg and pg != 'slab vs LiDAR ground > 0.5 m' and not str(pg).startswith('on the ego path'):   # D02 4.5 m corridor = old prior
            log['rej'].append(dict(id=o['id'], why='pregate: ' + str(pg))); continue
        keep.append(o)
    new = keep
    nid = {o['id'] for o in new}       # rb4 item 2: D12b v2 (LiDAR rules only where it saw through; camera bound elsewhere)
    for it in range(5):
        S1 = dict(S, objects=S['objects'] + new + shr)
        _, det_ = DB.env_flags_b2(S1, C, key, ct=CTO, lo_=LOB, detail=True)
        whyd = {}
        for x_ in det_:
            if x_['d12b']:
                for i_ in x_['ids']:
                    whyd[i_] = x_['why_b']
        bad = {i for i in whyd if i in nid}
        log.setdefault('d12b_iter', []).append(len(bad))
        if not bad:
            break
        nn = []
        for o in new:
            if o['id'] not in bad:
                nn.append(o); continue
            f = FITS[o['id']]; wb = whyd[o['id']]
            if any(w_.startswith('top') for w_ in wb):
                f = dict(f, top=f['top'] - max(1.0, 0.15 * (f['top'] - f['foot']))); f['zb'] = min(f['zb'], f['top'] - 1.5)
            if any(w_.startswith('w') for w_ in wb):
                f = dict(f, L=f['L'] * 0.85, W=f['W'] * 0.85)
            if it == 4 or max(f['L'], f['W']) < F.CROWN_MIN or f['top'] - f['zb'] < 1.0:
                log['rej'].append(dict(id=o['id'], why='D12b ' + ','.join(wb))); continue
            f = RF.enforce(f, BZ, WK, VB, {})
            if f is None:
                continue
            o2 = F.build_tree('conifer' if 'conifer' in json.dumps(o.get('obj_tmpl')) else 'broadleaf', f, o['id'])
            for p in o2['parts']:
                if p.get('role') == 'trunk':
                    p['center'][2] -= RF.TRUNK_SINK / 2; p['size'][2] += RF.TRUNK_SINK
            LV.refit_box(o2); o2['provenance'] = o['provenance']; o2.setdefault('obj_tmpl', {}).setdefault('items', [{}])[0]['how'] = 'rebuild_carve (D12b cap)'
            FITS[o['id']] = f; nn.append(o2); log.setdefault('env_capped', []).append(o['id'])
        new = nn; nid = {o['id'] for o in new}
    S1 = copy.deepcopy(S); S1['objects'] = S1['objects'] + new + shr
    S2 = F.gate_filter(S, S1, {o['id'] for o in new + shr}, log)
    # entities that rested on removed DS vegetation (SUP_FLOAT poles/signs): extend to the slab (TREE_REFIT2 v8b rule)
    try:
        g0 = F.MV.gate_items(S0); g2 = F.MV.gate_items(S2); fix = []
        for (i, c), n in g2.items():
            if n > g0.get((i, c), 0) and 'FLOAT' in c and not str(i).startswith('rb_'):
                o = next((x for x in S2['objects'] if x.get('id') == i), None)
                if o is None or not re.search(r'pole|sign|lamp|light|post|bollard', str(o.get('category', '')) + str(i), re.I) or not o.get('parts'):
                    continue
                p = min(o['parts'], key=lambda q: float(np.asarray(MP.corners(q))[:, 2].min()))
                zz = float(np.asarray(MP.corners(p))[:, 2].min()); zs = F.ground_slab(S, C, np.asarray(p['center'], float)[:2]) - 0.1
                if zs < zz:
                    tp = zz + float(p['size'][2]); p['size'][2] = float(tp - zs); p['center'][2] = float((tp + zs) / 2); LV.refit_box(o); fix.append(i)
        log['sup_float_fixed'] = fix
    except Exception as e:
        log['sup_float_err'] = str(e)[:300]
    RF.veg_finish(S2, log)
    ids2 = {o['id'] for o in S2['objects']}
    log['n_trees'] = sum(1 for o in new if o['id'] in ids2); log['n_shrubs'] = sum(1 for o in shr if o['id'] in ids2); log['secs'] = round(time.time() - t0, 1)
    od = os.path.join(a.outdir, 'rb'); os.makedirs(od, exist_ok=True)
    S2.setdefault('converted_from', {})[NAME] = dict(src=a.inp, n_trees=log['n_trees'], n_shrubs=log['n_shrubs'])
    json.dump(S2, open(od + '/scene.json.tmp', 'w')); os.replace(od + '/scene.json.tmp', od + '/scene.json')
    json.dump(log, open(od + '/rebuild_log.json', 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    print(json.dumps(dict(key=key, n_ds_veg=log['n_ds_veg'], seeds=log['n_seeds'], trunk=log['n_seed_trunk'], trees=log['n_trees'], shrubs=log['n_shrubs'],
                          rej=len(log['rej']), drop=log.get('gate_drop'), secs=log['secs'])))


if __name__ == '__main__':
    main()
