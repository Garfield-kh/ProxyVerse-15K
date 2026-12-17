#!/usr/bin/env python
"""treealt_B.py (TREE-ALT-B): camera-first tree identities + template fitting.
Instances: camcache SAM3 tree/bush instances per visible frame -> trunk-base pixel -> ray to LiDAR ground (DA3 consistency check,
fallback: DA3 depth of the instance's bottom band) -> ground hits clustered across frames (DBSCAN eps 1.5 m, >= 3 frames) = identities.
Size: camtop.CamTop (trunk projected into all frames, far-frame silhouette width x range, top elevation x range, censored LB),
refined by dense photo-sem/LiDAR veg points near the identity (base, extent). Template: conifer / umbrella / round / small / shrub|hedge;
only position, yaw, scale fitted. Constraints: ego swept box + GT vehicle boxes only. All DS vegetation cleared. No gold input."""
import os
if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import argparse, copy, importlib.util, json, os, re, sys, time
import numpy as np, cv2
from scipy.spatial import cKDTree
from shapely.geometry import Point, LineString, Polygon
from shapely.ops import unary_union
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, D + '/g4/treecrown'); sys.path.insert(0, D + '/harness_gold_v3/ds/fill')
import camtop as CT
import lidar_obs as LO
FIT = os.environ.get('TB_FIT', '0') == '1'
CAP = os.environ.get('TB_CAP', '0') == '1'
_sp = importlib.util.spec_from_file_location('rf8q', D + '/g4/treer/m_tree_refit_ds_v8q.py'); RF = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(RF)
F = RF.F; MV, MP, LV = F.MV, F.MP, F.LV
CC = D + '/g4/camcache'; STG = CT.STG
EPS, MINF, RMAX_HIT = 1.5, 3, 60.0


def ground_ray(C, o, d):
    if d[2] >= -1e-3:
        return None
    zg = float(C.ground(o[None, :2])[0]) if False else o[2] - 1.8
    t = None
    for _ in range(6):
        t = (zg - o[2]) / d[2]
        if t <= 0 or t > 200:
            return None
        p = o + t * d; zg = float(C.ground(p[None, :2])[0])
    return o + t * d, t


def hits_for_key(key, C, log):
    fr = json.load(open(f'{STG}/{key}/materials/cameras.json'))['frames']
    meta = json.load(open(f'{CC}/{key}/meta.json')); held = set(meta.get('heldout', []))
    W, H = meta['width'], meta['height']
    info = {}
    for ln in open(f'{CC}/{key}/treeinst.jsonl'):
        r = json.loads(ln)
        if not r.get('heldout') and r['frame'] not in held:
            info[r['frame']] = r['inst']
    out = []; nfb = 0
    for fi, insts in info.items():
        p = f'{CC}/{key}/seg/{fi:05d}_treeinst.png'
        if not os.path.exists(p) or not insts:
            continue
        M = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        try:
            dz = np.load(f'{CC}/{key}/depth/{fi:05d}.npz'); dep = dz['depth'].astype(np.float32)
        except Exception:
            dep = None
        K = np.asarray(fr[fi]['K'], float); T = np.asarray(fr[fi]['c2w'], float); o = T[:3, 3]
        for it in insts:
            if it['prompt'] == 'tree' and it.get('frac_in_m2f_veg', 1) < 0.5:
                continue
            m = M == it['id']
            if m.sum() < 60:
                continue
            vs, us = np.nonzero(m); vb = int(vs.max()); hgt = vb - int(vs.min()) + 1
            if vb >= H - 3:        # base below the image edge: no trunk base in this frame
                continue
            sel = vs >= vb - max(2, int(0.05 * hgt)); ub = float(np.median(us[sel]))
            d = T[:3, :3] @ np.array([(ub - K[0, 2]) / K[0, 0], (vb + 0.5 - K[1, 2]) / K[1, 1], 1.0])
            gr = ground_ray(C, o, d)
            ok = gr is not None
            dpx = None
            if dep is not None:
                s = W / dep.shape[1]; band = sel
                dd = dep[np.clip((vs[band] / s).astype(int), 0, dep.shape[0] - 1), np.clip((us[band] / s).astype(int), 0, dep.shape[1] - 1)]
                dd = dd[dd > 0.3]
                if len(dd):
                    dpx = float(np.median(dd))
            if ok:
                zc = float((np.linalg.inv(T)[:3, :3] @ (gr[0] - o))[2])
                if dpx is not None and not (0.7 < dpx / max(zc, 0.1) < 1.4):
                    ok = False
            if ok:
                P = gr[0]; rng = zc
            elif dpx is not None:
                ray = np.array([(ub - K[0, 2]) / K[0, 0], (vb + 0.5 - K[1, 2]) / K[1, 1], 1.0])
                P = T[:3, :3] @ (ray * dpx) + o; rng = dpx; nfb += 1
            else:
                continue
            if not (2.0 < rng < RMAX_HIT):
                continue
            out.append((P[0], P[1], fi, 0 if it['prompt'] == 'tree' else 1, it['score'], rng))
    log['n_hits'] = len(out); log['n_hits_fallback'] = nfb
    return np.array(out, float) if out else np.zeros((0, 6))


def dbscan(X, eps, minpts):
    kd = cKDTree(X); nb = kd.query_ball_point(X, eps); core = np.array([len(n) >= minpts for n in nb])
    lab = -np.ones(len(X), int); c = 0
    for i in range(len(X)):
        if lab[i] >= 0 or not core[i]:
            continue
        st = [i]; lab[i] = c
        while st:
            j = st.pop()
            if not core[j]:
                continue
            for k in nb[j]:
                if lab[k] < 0:
                    lab[k] = c; st.append(k)
        c += 1
    return lab


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--out', required=True); a = ap.parse_args()
    t0 = time.time(); S0 = json.load(open(a.inp)); key = a.key
    isveg = lambda o: F.is_tree_ent(o) or (MV.is_veg(o) and not re.search('lamp|pole|light', F.cat(o)))
    S = copy.deepcopy(S0); S['objects'] = [o for o in S['objects'] if not (str(o.get('kind', '')).lower() != 'dynamic' and isveg(o))]
    log = dict(module='treealt_B', key=key, inp=a.inp, n_ds_veg=len(S0['objects']) - len(S['objects']), trees=[], rej=[])
    C = MP.Ctx(S, key); RF.C_[0] = C
    # context: buildings, ego sweep, vehicles
    bps = []
    for o in S['objects']:
        if 'building' in F.cat(o):
            try:
                pg = Polygon(np.asarray(o['poly'], float)[:, :2]) if 'poly' in o else MP.footprint(o)
                pg = pg if pg.is_valid else pg.buffer(0)
                if pg is not None and not pg.is_empty:
                    bps.append(pg)
            except Exception:
                pass
    BWU = unary_union(bps) if bps else None
    rs = []
    for fr_ in S['frames']:
        if 'c2w' not in fr_:
            continue
        T_ = np.asarray(fr_['c2w'], float); c_ = T_[:2, 3]; h_ = T_[:2, 2]; h_ = h_ / max(np.linalg.norm(h_), 1e-6); n_ = np.array([-h_[1], h_[0]])
        rs.append(Polygon([c_ + 2.3 * h_ + 0.95 * n_, c_ - 2.3 * h_ + 0.95 * n_, c_ - 2.3 * h_ - 0.95 * n_, c_ + 2.3 * h_ - 0.95 * n_]))
    SWEEP = unary_union(rs).buffer(0.1); VB = RF.veh_boxes(S0)
    # veg points (photo-sem static cloud vegetation + Waymo LiDAR seg veg) for refinement
    VP = np.zeros((0, 3))
    try:
        dd = np.load(STG + f'/{key}/materials/points_static_sem.npz'); cls_ = [str(x) for x in dd['seg_classes']]; vi = cls_.index('vegetation')
        VP = dd['xyz'].astype(float)[(dd['sem'] == vi) & (dd['sem_frac'] > 0.7)]
    except Exception as e:
        log['vp_err'] = str(e)[:200]
    if C.has_seg:
        VP = np.r_[VP, C.P[np.isin(C.seg, [15, 16])]]
    hV = VP[:, 2] - C.ground(VP[:, :2]) if len(VP) else np.zeros(0)
    kdV = cKDTree(VP[:, :2]) if len(VP) else None
    # 1) camera instances -> ground hits -> identities
    X = hits_for_key(key, C, log)
    ids = []
    for kind in (0, 1):
        Xk = X[X[:, 3] == kind]
        if not len(Xk):
            continue
        lab = dbscan(Xk[:, :2], EPS, MINF)
        for c in range(lab.max() + 1):
            m = lab == c
            if len(set(Xk[m, 2].astype(int))) < MINF:
                continue
            w = Xk[m, 4]; xy = (Xk[m, :2] * w[:, None]).sum(0) / w.sum()
            ids.append(dict(xy=xy, kind=kind, nfr=len(set(Xk[m, 2].astype(int))), nhit=int(m.sum())))
    # bushes within 2 m of a tree identity are the same plant's understory -> dropped
    txy = np.array([i['xy'] for i in ids if i['kind'] == 0]) if any(i['kind'] == 0 for i in ids) else np.zeros((0, 2))
    if len(txy):
        kt = cKDTree(txy); ids = [i for i in ids if i['kind'] == 0 or kt.query(i['xy'])[0] > 2.0]
    log['n_ident'] = len(ids)
    # 2) size per identity
    CTO = CT.CamTop(key, C, fstep=1)
    LOB = LO.LidarObs(S, C, key) if FIT else None
    new = []
    for n_, idn in enumerate(ids):
        xy = idn['xy']
        if BWU is not None and BWU.contains(Point(*xy)):
            log['rej'].append(dict(xy=xy.round(1).tolist(), why='inside building')); continue
        g = float(C.ground(xy[None])[0]); foot = RF.foot_at(S, C, xy)
        cv = CTO.tree(xy, 5.0, hmid=4.0, g=g)
        if cv.get('ok') and cv.get('cam_w'):
            hm = 0.5 * ((cv.get('cam_bot') or 1.5) + cv['cam_top'])
            cv2_ = CTO.tree(xy, float(np.clip(cv['cam_w'], 2, 14)), hmid=hm, g=g)
            if cv2_.get('ok'):
                cv = cv2_
        # LiDAR / photo-sem veg near the identity
        lid = None
        if kdV is not None:
            rr = max(2.0, 0.5 * (cv.get('cam_w') or 4.0) + 1.0)
            ii = np.asarray(kdV.query_ball_point(xy, rr), int)
            if len(ii):
                ii = ii[(hV[ii] > 0.5) & (hV[ii] < 35)]
            if len(ii) >= 60:
                Q = VP[ii]; hq = hV[ii]; A = Q[:, :2] - xy
                ev, evec = np.linalg.eigh(np.cov(A.T)); ax = evec[:, int(np.argmax(ev))]; yaw = float(np.arctan2(ax[1], ax[0]))
                Rz = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]); Lc = A @ Rz
                l0, l1 = np.percentile(Lc[:, 0], [2, 98]); w0, w1 = np.percentile(Lc[:, 1], [2, 98])
                lid = dict(n=len(ii), yaw=yaw, L=l1 - l0, W=w1 - w0, cxy=xy + Rz @ np.array([(l0 + l1) / 2, (w0 + w1) / 2]),
                           top=float(np.percentile(hq, 99)), base=float(np.percentile(hq[hq > 0.8], 5)) if (hq > 0.8).sum() > 10 else 0.5)
        dense = lid is not None and lid['n'] >= 200
        top = None
        if cv.get('ok'):
            top = cv['cam_top']
        if lid is not None:
            top = max(top or 0, lid['top'])
        if top is None:
            log['rej'].append(dict(xy=xy.round(1).tolist(), why='no size evidence', cam_n=cv.get('n'))); continue
        if dense:
            L, Wd, yaw, cxy = lid['L'], lid['W'], lid['yaw'], lid['cxy']
            if cv.get('cam_w'):
                L = max(L, 0.8 * cv['cam_w']); Wd = max(Wd, 0.8 * cv['cam_w'])
            base = lid['base']
        else:
            cw = cv.get('cam_w') or (lid and max(lid['L'], lid['W'])) or max(1.5, 0.45 * top)
            L = Wd = float(cw); yaw = 0.0; cxy = xy.copy()
            base = cv.get('cam_bot') if cv.get('cam_bot') is not None else (lid['base'] if lid else 0.35 * top)
        if CAP and cv.get('ok'):     # B3: the camera top bound (uncensored p75 / censored LB) caps the LiDAR p99 top
            cb_ = max([x for x in (cv.get('p75_unc'), cv.get('lb')) if x is not None]) + 0.8
            top = min(top, cb_)
        top = top + (g - foot) if CAP else top     # heights are relative to the LiDAR ground g; f['top'] = foot + top
        L, Wd = float(np.clip(L, 0.8, 18)), float(np.clip(Wd, 0.8, 18)); top = float(np.clip(top, 0.8, 30))
        if np.hypot(*(cxy - xy)) > 0.4 * max(L, Wd):
            cxy = xy + (cxy - xy) * 0.4 * max(L, Wd) / np.hypot(*(cxy - xy))
        base = float(np.clip(base, 0.0, top - 0.8)); cd = top - base; Wm = 0.5 * (L + Wd)
        # template class
        if idn['kind'] == 1 or top < 2.8:
            sub = 'hedge' if max(L, Wd) / max(min(L, Wd), 0.1) > 2.5 and max(L, Wd) > 3 else 'shrub'; base = 0.0
            top = min(top, 2.8)
        elif cd / Wm >= 1.6 and top >= 5:
            sub = 'conifer'
        elif cd / Wm < 0.55 and base > 2.5:
            sub = 'broadleaf'; tcls = 'umbrella'
        elif top < 5.5 and Wm < 3.5:
            sub = 'broadleaf'; tcls = 'small'
        else:
            sub = 'broadleaf'; tcls = 'round'
        tcls = sub if sub in ('hedge', 'shrub', 'conifer') else tcls
        f = dict(L=L, W=Wd, yaw=yaw, cxy=np.asarray(cxy, float), txy=np.asarray(xy, float), zb=foot + base, top=foot + top, g=g, foot=foot, n=int(lid['n'] if lid else 0))
        rec = dict(id=f'tb_{n_:03d}', cls=tcls, kind=idn['kind'], nfr=idn['nfr'], H=round(top, 1), base=round(base, 1), L=round(L, 1), W=round(Wd, 1), dense=bool(dense),
                   cam={k: cv.get(k) for k in ('n', 'n_unc', 'n_cens', 'cam_top', 'cam_w', 'cam_bot')})
        if FIT and sub not in ('shrub', 'hedge'):     # B2: LiDAR free-space fit of base and plan scale (evidence only, no fixed clearance)
            th = np.linspace(0, 2 * np.pi, 16, endpoint=False); Rz_ = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            for _ in range(4):
                Hc = f['top'] - f['zb']; zm = f['zb'] + 0.45 * Hc
                ring = []
                for fr_ in (0.6, 0.85):
                    e = np.c_[0.5 * f['L'] * fr_ * np.cos(th), 0.5 * f['W'] * fr_ * np.sin(th)] @ Rz_.T + f['cxy']
                    ring.append(np.c_[e, np.full(len(e), zm)])
                em = LOB.empty(np.vstack(ring)).mean()
                if em < 0.5 or max(f['L'], f['W']) < 2.0:
                    break
                f['L'] *= 0.85; f['W'] *= 0.85; rec['scaled'] = rec.get('scaled', 1.0) * 0.85
            gx_ = np.linspace(-0.35, 0.35, 3)
            pts = np.array([[a_, b_] for a_ in gx_ for b_ in gx_]) * [f['L'], f['W']] @ Rz_.T + f['cxy']
            zb0 = f['zb']
            while f['top'] - f['zb'] > 2.0:
                X_ = np.c_[pts, np.full(len(pts), f['zb'] + 0.25)]
                if LOB.empty(X_).mean() < 0.6:
                    break
                f['zb'] += 0.5
            if f['zb'] > zb0:
                rec['base_fit'] = round(f['zb'] - zb0, 1)
        new.append((f, sub, rec))

    def build(f, sub, nid):
        o = F.build_tree(sub, f, nid)
        for p in o['parts']:
            if p.get('role') == 'trunk':
                p['center'][2] -= RF.TRUNK_SINK / 2; p['size'][2] += RF.TRUNK_SINK
        LV.refit_box(o)
        if sub in ('shrub', 'hedge'):
            o['category'] = 'shrub'
        return o

    def bad(o):
        from shapely.geometry import MultiPoint
        for p in o.get('parts') or []:
            cs = np.asarray(MP.corners(p)); z0p, z1p = float(cs[:, 2].min()), float(cs[:, 2].max())
            fpp = MultiPoint([tuple(x) for x in cs[:, :2]]).convex_hull
            if fpp.is_empty:
                continue
            gz = float(C.ground(np.asarray(fpp.centroid.coords)[:, :2])[0])
            if z0p - gz <= 2.5 and fpp.intersection(SWEEP).area >= 0.2:
                return 'sweep'
            for bp, b0, b1 in VB:
                if b1 > z0p and b0 < z1p and fpp.intersection(bp).area > 0.05:
                    return 'veh'
        return None
    out = []
    pathL = LineString([np.asarray(fr['c2w'], float)[:2, 3] for fr in S['frames'] if 'c2w' in fr])
    for f, sub, rec in new:
        o = build(f, sub, rec['id']); why = bad(o)
        if why:     # fit position only: nudge away from the ego path, then base above the box (hard constraint only)
            pp = pathL.interpolate(pathL.project(Point(*f['txy']))); v = f['txy'] - np.array(pp.coords[0]); v = v / max(np.linalg.norm(v), 1e-3)
            for dm in (0.5, 1.0, 1.5, 2.0):
                f2 = dict(f, txy=f['txy'] + v * dm, cxy=f['cxy'] + v * dm); o2 = build(f2, sub, rec['id'])
                if not bad(o2):
                    o, f, why = o2, f2, None; rec['moved'] = dm; break
        if why and sub not in ('shrub', 'hedge'):
            for zb in (2.7, 3.2, 3.7, 4.2):
                f2 = dict(f, zb=max(f['zb'], f['foot'] + zb))
                if f2['top'] - f2['zb'] < 1.0:
                    break
                o2 = build(f2, sub, rec['id'])
                if not bad(o2):
                    o, f, why = o2, f2, None; rec['base_hard'] = zb; break
        if why:
            rec['why'] = why; log['rej'].append(rec); continue
        o['obj_tmpl']['items'][0]['how'] = f'treealt_B camera-first ({rec["cls"]})'
        o['provenance'] = dict(position='observed: SAM3 trunk-base rays to LiDAR ground, clustered over frames (treealt_B)',
                               crown='fitted: camera silhouette width/top (far frames, censored LB) + dense veg points', subtype=rec['cls'])
        out.append(o); log['trees'].append(rec)
    S1 = copy.deepcopy(S); S1['objects'] = S1['objects'] + out
    S2 = F.gate_filter(S, S1, {o['id'] for o in out}, log)
    RF.veg_finish(S2, log)
    ids2 = {o['id'] for o in S2['objects']}
    log['n_trees'] = sum(1 for o in out if o['id'] in ids2 and o.get('category') != 'shrub'); log['n_shrubs'] = sum(1 for o in out if o['id'] in ids2 and o.get('category') == 'shrub')
    log['secs'] = round(time.time() - t0, 1)
    os.makedirs(a.out, exist_ok=True)
    S2.setdefault('converted_from', {})['treealt_B'] = dict(src=a.inp, n_trees=log['n_trees'], n_shrubs=log['n_shrubs'])
    json.dump(S2, open(a.out + '/scene.json.tmp', 'w')); os.replace(a.out + '/scene.json.tmp', a.out + '/scene.json')
    json.dump(log, open(a.out + '/log.json', 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    print(json.dumps(dict(key=key, n_ds_veg=log['n_ds_veg'], hits=log['n_hits'], ident=log['n_ident'], trees=log['n_trees'], shrubs=log['n_shrubs'],
                          rej=len(log['rej']), secs=log['secs'])))


if __name__ == '__main__':
    main()
