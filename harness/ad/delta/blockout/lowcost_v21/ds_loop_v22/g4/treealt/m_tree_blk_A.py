#!/usr/bin/env python
"""m_tree_blk_A (TREE-ALT-A): teacher's per-scene tree recipe (1003 vegetation_analysis/round2/round6) as ONE generic script.
1 real LiDAR returns labelled by the nearest points_static_sem point (sem_frac > 0.7, d < 2.5 m) -> vegetation (+ Waymo seg 15/16).
2 h = z - LiDAR ground; keep 2 < h < 22.
3 canopy height map 0.5 m (max h), gaussian 1, 13x13 local max, h > 3, NMS 4 m -> candidate centres.
4 (automated manual table) keep a centre only if a trunk supports it: Waymo seg-16 trunk cluster, or a camera trunk-base ray cluster
  (SAM3 'tree' instance bottom-edge pixel ray x LiDAR ground, clustered over frames, >= 3 frames) within TR_SUP m.
5 vegetation points -> nearest kept centre (<= R_ASSIGN), drop < ground + 1.2, < NMIN points -> no tree.
6 crown = 1/99 percentile box of its own points (PCA yaw) -> vertical ellipsoid, base = measured p1, never enlarged; truncated top
  (LiDAR top within 1.5 m of the LiDAR ceiling) completed from camera far frames (camtop censored lower bounds), raised only through
  space the LiDAR did not see empty.
7 trunk at the support trunk (inside the crown) else the centre, foot on the LiDAR ground.
No fixed clearance, no raise-and-shrink: only the ego swept box and GT vehicle boxes are avoided.  All DS vegetation force-cleared.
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
from shapely.geometry import Point, LineString, Polygon
from shapely.ops import unary_union
import cv2
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, D + '/g4/treecrown'); sys.path.insert(0, D + '/harness_gold_v3/ds/fill')
_sp = importlib.util.spec_from_file_location('rb4', D + '/g4/treecrown/m_tree_rebuild_ds_rb4.py'); R = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(R)
RF, F, MP, LV, CT, LO, CV = R.RF, R.F, R.MP, R.LV, R.CT, R.LO, R.CV
NAME = 'm_tree_blk_A'
CC = D + '/g4/camcache'
CELL, WIN, HMIN, NMS, TR_SUP = 0.5, 13, 3.0, 4.0, float(os.environ.get('TA_SUP', 4.0))
TR_SUP_N = float(os.environ.get('TA_SUPN', 6.5))
R_ASSIGN = float(os.environ.get('TA_R', 10.0))


def cam_trunk_bases(key, C):
    """SAM3 tree instances: bottom-edge pixel ray intersected with the LiDAR ground; clustered over frames (>= 3 frames)."""
    fr = json.load(open(f'{CV.STG}/{key}/materials/cameras.json'))['frames']
    meta = json.load(open(f'{CC}/{key}/meta.json')); held = set(meta.get('heldout', []))
    inst = {}
    for ln in open(f'{CC}/{key}/treeinst.jsonl'):
        try:
            r = json.loads(ln)
        except Exception:
            continue
        if r.get('heldout') or r['frame'] in held:
            continue
        for x in r.get('inst', []):
            if str(x.get('prompt')) == 'tree' and x.get('frac_in_m2f_veg', 0) >= 0.3 and x.get('score', 0) >= 0.4:
                inst.setdefault(int(r['frame']), []).append(int(x['id']))
    pts = []
    for fi, ids in inst.items():
        if fi >= len(fr):
            continue
        im = cv2.imread(f'{CC}/{key}/seg/{fi:05d}_treeinst.png', cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        H = im.shape[0]; K = np.asarray(fr[fi]['K'], float); T = np.asarray(fr[fi]['c2w'], float); Ki = np.linalg.inv(K)
        for iid in ids:
            vv, uu = np.nonzero(im == iid)
            if len(vv) < 30:
                continue
            vb = vv.max()
            if vb >= H - 3:          # bottom cut by the image border -> no base
                continue
            sel = vv >= vb - 2; u = float(np.median(uu[sel])); v = float(vb)
            d = T[:3, :3] @ (Ki @ np.array([u, v, 1.0])); o = T[:3, 3]
            if d[2] >= -1e-3:
                continue
            # march along the ray until it meets the ground
            t = np.arange(1.0, 60.0, 0.25); X = o[None] + t[:, None] * d[None] / np.linalg.norm(d)
            gz = C.ground(X[:, :2]); hit = np.nonzero(X[:, 2] <= gz)[0]
            if not len(hit):
                continue
            xy = X[hit[0], :2]; rr = float(np.linalg.norm(xy - o[:2]))
            if 3.0 < rr < 40.0:
                pts.append((xy[0], xy[1], fi))
    if len(pts) < 3:
        return []
    P = np.array(pts); kd = cKDTree(P[:, :2]); pr = kd.query_pairs(1.5, output_type='ndarray')
    par = np.arange(len(P))
    def fd(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for a, b in pr:
        ra, rb = fd(a), fd(b)
        if ra != rb:
            par[ra] = rb
    lab = np.array([fd(i) for i in range(len(P))]); out = []
    for l in np.unique(lab):
        Q = P[lab == l]
        if len(set(Q[:, 2].astype(int))) >= 3:
            out.append(dict(xy=np.median(Q[:, :2], 0), n=int(len(set(Q[:, 2].astype(int)))), src='cam_ray'))
    return out


def lidar_trunks(P, hP, lab, ok, cls_, DRV, BWU, poles, dense):
    """LiDAR trunk proxy: compact vertical clusters of real returns 0.4-2.2 m above the ground (camera class vegetation / pole /
    terrain / unlabelled; never car / building / person ...), plan <= 1.2 m, vertical span >= 1.0 m, away from DS poles."""
    okc = {cls_.index(c) for c in ('vegetation', 'pole', 'terrain')}
    m = (hP > 0.3) & (hP < 2.5) & (~ok | np.isin(lab, list(okc)))
    T = P[m]; hT = hP[m]
    if len(T) < 10:
        return []
    lo = T[:, :2].min(0) - 1; ij = np.floor((T[:, :2] - lo) / 0.3).astype(int); G = np.zeros(ij.max(0) + 2, bool); G[ij[:, 0], ij[:, 1]] = True
    L_, n = ndimage.label(G, structure=np.ones((3, 3))); pl = L_[ij[:, 0], ij[:, 1]]
    order = np.argsort(pl); pls = pl[order]; cuts = np.searchsorted(pls, np.arange(1, n + 2))
    kp = cKDTree(poles) if poles is not None and len(poles) else None
    nmin = 40 if dense else 6; out = []
    for k in range(n):
        idx = order[cuts[k]:cuts[k + 1]]
        if len(idx) < nmin:
            continue
        Q = T[idx]; hq = hT[idx]
        if np.ptp(Q[:, :2], 0).max() > 1.2 or np.ptp(hq) < (1.0 if dense else 0.6):
            continue
        xy = np.median(Q[:, :2], 0)
        if DRV is not None and DRV.buffer(-0.5).contains(Point(*xy)):
            continue
        if BWU is not None and BWU.buffer(0.5).contains(Point(*xy)):
            continue
        if kp is not None and kp.query(xy)[0] < 0.8:
            continue
        out.append(dict(xy=xy, n=int(len(idx)), src='lidar_trunk'))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--outdir', required=True); a = ap.parse_args()
    t0 = time.time(); S0 = json.load(open(a.inp)); key = a.key
    isveg = lambda o: F.is_tree_ent(o) or (MP and F.MV.is_veg(o) and not re.search('lamp|pole|light', F.cat(o)))
    S = copy.deepcopy(S0); S['objects'] = [o for o in S['objects'] if not (str(o.get('kind', '')).lower() != 'dynamic' and isveg(o))]
    log = dict(module=NAME, key=key, inp=a.inp, n_ds_veg=len(S0['objects']) - len(S['objects']), trees=[], rej=[])
    C = MP.Ctx(S, key); RF.C_[0] = C
    # context (as rb4): buildings, ego sweep, carriageway
    bps = []
    for o in S['objects']:
        if 'building' in F.cat(o):
            try:
                pg = Polygon(np.asarray(o['poly'], float)[:, :2]) if 'poly' in o else MP.footprint(o)
                pg = pg if pg.is_valid else pg.buffer(0)
                if pg is not None and not pg.is_empty and pg.area > 0:
                    bps.append(pg)
            except Exception:
                pass
    BWU = unary_union(bps) if bps else None
    hb = [p.convex_hull.buffer(1.0) for p in bps]; RF.BU[0] = unary_union(hb) if hb else None
    RF.PA[0] = None
    cams = [np.asarray(fr['c2w'], float)[:3, 3][:2] for fr in S['frames'] if 'c2w' in fr]; path = LineString(cams)
    BZ = None
    try:
        SC = RF.L7.Scene(S, key); BZ = unary_union([x for x in (SC.road, SC.camz) if x is not None and not x.is_empty])
    except Exception as e:
        log['bz_err'] = str(e)[:200]
    BZ = path.buffer(3.5) if BZ is None or BZ.is_empty else BZ.union(path.buffer(3.5))
    DRV = (C.drive.buffer(0.3) if C.drive is not None else BZ).union(path.buffer(2.0)); R.EGO[0] = path.buffer(F.EGO_R)
    _rs = []
    for fr_ in S['frames']:
        if 'c2w' not in fr_:
            continue
        T_ = np.asarray(fr_['c2w'], float); c_ = T_[:2, 3]; h_ = T_[:2, 2]; h_ = h_ / max(np.linalg.norm(h_), 1e-6); n_ = np.array([-h_[1], h_[0]])
        _rs.append(Polygon([c_ + 2.3 * h_ + 0.95 * n_, c_ - 2.3 * h_ + 0.95 * n_, c_ - 2.3 * h_ - 0.95 * n_, c_ + 2.3 * h_ - 0.95 * n_]))
    R.SWEEP[0] = unary_union(_rs).buffer(0.1) if _rs else None
    WK = RF.walk_union(S); VB = RF.veh_boxes(S0)
    # ---- 1 + 2: real LiDAR vegetation (camera class by nearest static-sem point)
    P = C.P; hP = P[:, 2] - C.ground(P[:, :2]); m0 = (hP > 0.3) & (hP < 25.0); P = P[m0]; hP = hP[m0]
    segP = C.seg[m0] if C.has_seg else None
    dd = np.load(CV.STG + f'/{key}/materials/points_static_sem.npz'); cls_ = [str(x) for x in dd['seg_classes']]; vi = cls_.index('vegetation')
    kd = cKDTree(dd['xyz'].astype(float)); dq, iq = kd.query(P, distance_upper_bound=2.5); ok = np.isfinite(dq); iq = np.where(ok, iq, 0)
    isv = ok & (dd['sem'][iq] == vi) & (dd['sem_frac'][iq] > 0.7)
    if segP is not None:
        isv = (isv & (segP < 0)) | (segP == 15) | (segP == 16)
    V = P[isv]; hV = hP[isv]
    kc = cKDTree(np.array(cams)); dpath = kc.query(V[:, :2])[0]; keepv = dpath <= 50.0
    if BWU is not None:
        from shapely import contains_xy
        keepv &= ~contains_xy(BWU, V[:, 0], V[:, 1])
    V = V[keepv]; hV = hV[keepv]; log['n_veg_pts'] = int(len(V))
    Vc = V[(hV > 2.0) & (hV < 22.0)]; hVc = hV[(hV > 2.0) & (hV < 22.0)]
    # ---- 3: canopy height map
    lo = Vc[:, :2].min(0) - 2; ij = np.floor((Vc[:, :2] - lo) / CELL).astype(int); nx, ny = ij.max(0) + 3
    CH = np.zeros((nx, ny), np.float32); np.maximum.at(CH, (ij[:, 0], ij[:, 1]), hVc.astype(np.float32))
    CHs = ndimage.gaussian_filter(CH, 1.0); pk = (CHs == ndimage.maximum_filter(CHs, size=WIN)) & (CHs > HMIN)
    pi, pj = np.nonzero(pk); order = np.argsort(-CHs[pi, pj]); cen = []
    for t in order:
        xy = lo + (np.array([pi[t], pj[t]]) + .5) * CELL
        if all(np.linalg.norm(xy - c) >= NMS for c in cen):
            cen.append(xy)
    log['n_peaks'] = len(cen)
    # ---- 4: trunk support
    TK = [dict(xy=t['xy'], n=t['n'], src='seg16') for t in R.trunk_clusters(C, DRV, BWU)]
    try:
        TK += cam_trunk_bases(key, C)
    except Exception as e:
        log['camray_err'] = str(e)[:200]
    pax = []
    for o in S['objects']:
        if re.search(r'pole|signal|traffic light|lamp|sign|hydrant|bollard', F.cat(o)) and not F.is_tree_ent(o):
            for p in o.get('parts') or []:
                pax.append(np.asarray(p['center'], float)[:2])
    try:
        TK += lidar_trunks(P, hP, dd['sem'][iq], ok & (dd['sem_frac'][iq] > 0.5), cls_, DRV, BWU, np.array(pax) if pax else None, C.has_seg)
    except Exception as e:
        log['ltrunk_err'] = str(e)[:200]
    log['n_trunk_lidar'] = sum(t['src'] == 'lidar_trunk' for t in TK)
    log['n_trunk_seg16'] = sum(t['src'] == 'seg16' for t in TK); log['n_trunk_cam'] = sum(t['src'] == 'cam_ray' for t in TK)
    kept = []
    if TK:
        TX = np.array([t['xy'] for t in TK]); kt = cKDTree(TX)
        for c in cen:
            d, i = kt.query(c)
            if d <= (TR_SUP if C.has_seg else TR_SUP_N):
                kept.append((c, TK[i]))
            else:
                log['rej'].append(dict(xy=np.round(c, 1).tolist(), why=f'no trunk support ({d:.1f} m)'))
    log['n_kept'] = len(kept)
    # ---- 5: assignment
    Va = V[hV > 1.2]
    new = []; FITS = {}
    if kept:
        CX = np.array([c for c, _ in kept]); dA, iA = cKDTree(CX).query(Va[:, :2], distance_upper_bound=R_ASSIGN)
    CTO = CT.CamTop(key, C); LOB = LO.LidarObs(S, C, key)
    NMIN = 60 if C.has_seg else 40
    for k, (c, tk) in enumerate(kept):
        Q = Va[np.isfinite(dA) & (iA == k)]
        if len(Q) < NMIN:
            log['rej'].append(dict(xy=np.round(c, 1).tolist(), why=f'{len(Q)} pts')); continue
        A_ = Q[:, :2] - Q[:, :2].mean(0); ev, evec = np.linalg.eigh(np.cov(A_.T)); ax_ = evec[:, int(np.argmax(ev))]
        yaw = float(np.arctan2(ax_[1], ax_[0])); Rz = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        Lc = A_ @ Rz; l0, l1 = np.percentile(Lc[:, 0], [1, 99]); w0, w1 = np.percentile(Lc[:, 1], [1, 99])
        L = min(float(l1 - l0) + 0.3, 18.0); Wd = min(float(w1 - w0) + 0.3, 18.0); cxy = Q[:, :2].mean(0) + Rz @ np.array([(l0 + l1) / 2, (w0 + w1) / 2])
        txy = np.asarray(tk['xy'], float)
        if np.linalg.norm(txy - cxy) > 0.8 * 0.5 * min(L, Wd):     # trunk within 0.8 of the crown semi-axis (teacher round6)
            txy = cxy + (txy - cxy) / max(np.linalg.norm(txy - cxy), 1e-6) * 0.8 * 0.5 * min(L, Wd)
        gq = float(C.ground(txy[None])[0]); zq = Q[:, 2]
        top = float(np.percentile(zq, 99)); top_lid = top - gq; top_src = 'lidar'
        # measured crown base: walk down the tree's own vertical point profile from its densest bin until the density falls below
        # 20 % of the peak (stray low returns / mislabelled under-crown points do not set the base; the 1 % point is the floor)
        hq = zq - gq; hb_ = np.arange(1.2, max(hq.max(), 1.7) + 0.5, 0.5); hist, _ = np.histogram(hq, hb_)
        kb = int(np.argmax(hist)); thr = 0.2 * hist.max()
        while kb > 0 and hist[kb - 1] >= thr:
            kb -= 1
        base = max(float(np.percentile(zq, 1)), gq + float(hb_[kb]))
        # ---- 6: truncated crown top from camera far frames
        try:
            ceil_rel = CT.lidar_ceiling(S, txy, C.has_seg) - gq
            if top_lid >= ceil_rel - 1.5:
                cv_ = CTO.tree(txy, max(L, Wd), hmid=0.5 * (base + top) - gq, g=gq)
                if cv_.get('ok'):
                    est = max(x for x in (cv_.get('med_unc'), cv_.get('lb')) if x is not None)
                    if est > top_lid + 0.5:
                        zz = np.arange(top_lid + 0.3, est, 0.5)
                        X_ = np.array([[p_[0], p_[1], gq + z_] for z_ in zz for p_ in (txy, cxy)])
                        em = LOB.empty(X_).reshape(len(zz), 2).all(1)
                        nt = float(zz[int(np.argmax(em))] - 0.3) if em.any() else float(est)
                        if nt > top_lid + 0.5:
                            top = gq + nt; top_src = 'camera'
        except Exception as e:
            log.setdefault('camtop_err', str(e)[:200])
        sub = 'conifer' if (top - base) / max(L, Wd) >= 1.8 else 'broadleaf'
        f = dict(L=L, W=Wd, yaw=yaw, cxy=cxy, txy=txy, zb=base, top=top, g=gq, n=int(len(Q)))
        f['foot'] = RF.foot_at(S, C, txy)
        if f['zb'] - f['foot'] < 0.3:
            f['zb'] = f['foot'] + 0.3
        if f['top'] - f['zb'] < 1.0:
            log['rej'].append(dict(xy=np.round(c, 1).tolist(), why='flat crown')); continue
        rec = dict(k=k, trunk=tk['src'], top_src=top_src, top_lid=round(top_lid, 1), n=int(len(Q)))
        f2 = RF.enforce(dict(f), BZ, WK, VB, rec)
        if f2 is None:
            log['rej'].append(rec); continue
        f = f2; nid = f'ta_tree_{k:03d}'
        o = F.build_tree(sub, f, nid)
        for p in o['parts']:
            if p.get('role') == 'trunk':
                p['center'][2] -= RF.TRUNK_SINK / 2; p['size'][2] += RF.TRUNK_SINK
        LV.refit_box(o)
        o.setdefault('obj_tmpl', {}).setdefault('items', [{}])[0]['how'] = f'expert_A ({tk["src"]} trunk)'
        o['provenance'] = dict(position=f'observed: canopy peak supported by {tk["src"]} trunk ({NAME})',
                               crown='measured LiDAR crown 1/99 percentiles, per-tree assignment' + ('; top from camera far frames (inferred)' if top_src == 'camera' else ''))
        rec.update(id=nid, H=round(f['top'] - f['foot'], 1), zb=round(f['zb'] - f['foot'], 1), L=round(f['L'], 1), W=round(f['W'], 1))
        FITS[nid] = f; new.append(o); log['trees'].append(rec)
    # ego swept box only: raise base over it (never shrink plan)
    def traj_low(o):
        from shapely.geometry import MultiPoint
        for p in o['parts']:
            if p.get('role') == 'trunk':
                continue
            cs = np.asarray(MP.corners(p)); z0p = float(cs[:, 2].min()); fpp = MultiPoint([tuple(x) for x in cs[:, :2]]).convex_hull
            if fpp.is_empty or R.SWEEP[0] is None:
                continue
            gz = float(C.ground(np.asarray(fpp.centroid.coords)[:, :2])[0])
            if z0p - gz <= 2.5 and fpp.intersection(R.SWEEP[0]).area >= 0.2:
                return True
        return False
    nn = []
    for o in new:
        if not traj_low(o):
            nn.append(o); continue
        f = FITS[o['id']]; ok_ = False
        for dz in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            f2 = dict(f, zb=max(f['zb'], f['foot'] + R.TRAJ_CLR + dz - 0.5))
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
            log['rej'].append(dict(id=o['id'], why='TRAJ_HIT'))
    new = nn
    vpts = LV.load_pts(key); keep = []
    for o in new:
        pg = F.pregate_tree(S, C, o, vpts)
        if pg and pg != 'slab vs LiDAR ground > 0.5 m' and not str(pg).startswith('on the ego path'):
            log['rej'].append(dict(id=o['id'], why='pregate: ' + str(pg))); continue
        keep.append(o)
    new = keep
    S1 = copy.deepcopy(S); S1['objects'] = S1['objects'] + new
    S2 = F.gate_filter(S, S1, {o['id'] for o in new}, log)
    RF.veg_finish(S2, log)
    ids2 = {o['id'] for o in S2['objects']}
    log['n_trees'] = sum(1 for o in new if o['id'] in ids2); log['secs'] = round(time.time() - t0, 1)
    od = a.outdir; os.makedirs(od, exist_ok=True)
    S2.setdefault('converted_from', {})[NAME] = dict(src=a.inp, n_trees=log['n_trees'])
    json.dump(S2, open(od + '/scene.json.tmp', 'w')); os.replace(od + '/scene.json.tmp', od + '/scene.json')
    json.dump(log, open(od + '/expertA_log.json', 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    print(json.dumps(dict(key=key, n_ds_veg=log['n_ds_veg'], peaks=log['n_peaks'], seg16=log['n_trunk_seg16'], cam=log['n_trunk_cam'], ltr=log['n_trunk_lidar'],
                          kept=log['n_kept'], trees=log['n_trees'], rej=len(log['rej']), drop=log.get('gate_drop'), secs=log['secs'])))


if __name__ == '__main__':
    main()
