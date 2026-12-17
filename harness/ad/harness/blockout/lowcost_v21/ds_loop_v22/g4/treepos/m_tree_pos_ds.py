

if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import argparse, copy, json, math, os, re, sys, time
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon, Point, LineString, box as sbox
from shapely.ops import unary_union
from shapely import affinity, contains_xy
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/fill'))
import m_fill_ds as F
MV, MP, LV = F.MV, F.MP, F.LV
NAME = 'm_tree_pos_ds'
TRUNK_MIN, TRUNK_EXT, CELL_T, MAX_PATH = 10, 2.0, 0.4, 50.0
VEG_MIN, TALL_MIN, NV_FRAC, NV_MAXV, DUP_R = 20, 50, 0.3, 200, 2.0
ADD_R, ADD_CR, ADD_MINV, EGO_COR = 2.5, 3.0, 25, 2.0
FOV_UP, FOV_RANGE, FOV_TRUNK, FOV_CH, FOV_CW = 2.4, 75.0, 30, 4.0, 4.0
FURN_A, FURN_PAD, SLIDE_MAX, MIN_CROWN_H = 0.2, 0.3, 1.0, 1.5
FURN_RE = re.compile(r'shelter|bus.?stop|rail|fence|sign|board|cabinet|bench|barrier|kiosk|booth|canopy|bollard|bin', re.I)
VEGMASS_RE = re.compile(r'veg|shrub|hedge|bush|plant', re.I)

def part_fp(p):
    c = np.asarray(p['center'], float); s = np.abs(np.asarray(p['size'], float)); R = np.asarray(p.get('R', np.eye(3)), float)
    if p.get('shape') in ('ell', 'sphere', 'cyl', 'cone'):
        return F.ell_fp(p)[0]
    g = affinity.rotate(sbox(-s[0] / 2, -s[1] / 2, s[0] / 2, s[1] / 2), float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), origin=(0, 0))
    return affinity.translate(g, c[0], c[1])

def part_z(p):
    c = np.asarray(p['center'], float); s = np.abs(np.asarray(p['size'], float)); R = np.asarray(p.get('R', np.eye(3)), float)
    h = (np.abs(R) @ s)[2]
    return float(c[2] - h / 2), float(c[2] + h / 2)

def cc_labels(P, cell):
    lo = P.min(0) - 1; ij = np.floor((P - lo) / cell).astype(int); G = np.zeros(ij.max(0) + 2, bool); G[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(G, structure=np.ones((3, 3))); return lab[ij[:, 0], ij[:, 1]] - 1, n

def tree_geom(o):
    ells = [p for p in o.get('parts') or [] if p.get('shape') in ('ell', 'sphere', 'cone')]
    cyl = [p for p in o.get('parts') or [] if p.get('shape') == 'cyl']
    if ells:
        e = max(ells, key=lambda p: float(np.prod(np.abs(p['size']))))
        c = np.asarray(e['center'][:2], float); r = float(max(np.abs(e['size'][:2]))) / 2; rmin = float(min(np.abs(e['size'][:2]))) / 2
        zb = min(part_z(p)[0] for p in ells); zt = max(part_z(p)[1] for p in ells)
    else:
        b = o['boxes'][0]; c = np.asarray(b['center'][:2], float); s = np.abs(b['size']); r = rmin = float(max(s[0], s[1])) / 2
        zb, zt = float(b['center'][2] - s[2] / 2), float(b['center'][2] + s[2] / 2)
    t = np.asarray(cyl[0]['center'][:2], float) if cyl else c.copy()
    return dict(c=c, t=t, r=r, rmin=rmin, zb=zb, zt=zt, ells=ells)

def translate(o, d):
    for p in o.get('parts') or []:
        p['center'] = (np.asarray(p['center'], float) + d).tolist()
    for b in o.get('boxes') or []:
        b['center'] = (np.asarray(b['center'], float) + d).tolist()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--outdir', required=True); ap.add_argument('--no_add', action='store_true'); ap.add_argument('--no_remove', action='store_true')
    ap.add_argument('--no_furn', action='store_true'); a = ap.parse_args()
    t0 = time.time(); S0 = json.load(open(a.inp)); key = a.key; S = copy.deepcopy(S0)
    C = MP.Ctx(S, key); Xs, sem, cls = F.sem_cloud(key)
    log = dict(module=NAME, key=key, inp=a.inp, has_seg=bool(C.has_seg), snapped=[], removed=[], added=[], furn=[], add_rej=[])
    vi = cls.index('vegetation') if 'vegetation' in cls else -1
    V = Xs[sem == vi]
    if C.has_seg:
        V = np.r_[V, C.P[C.seg == 15]]
    NV = Xs[(sem != vi) & np.isin(sem, [cls.index(c) for c in ('building', 'wall', 'fence', 'pole', 'traffic_light', 'traffic_sign') if c in cls])]
    gV = C.ground(V[:, :2]) if len(V) else np.zeros(0)
    kv = cKDTree(V[:, :2]) if len(V) else None; knv = cKDTree(NV[:, :2]) if len(NV) else None
    cams = np.array([np.asarray(f['c2w'], float)[:3, 3][:2] for f in S.get('frames', []) if 'c2w' in f])
    kc = cKDTree(cams)

    bw = []
    for o in S['objects']:
        c = F.cat(o)
        if 'poly' in o and o.get('height') and any(w in c for w in ('building', 'wall')):
            try:
                pg = Polygon(np.asarray(o['poly'], float)[:, :2]); pg = pg if pg.is_valid else pg.buffer(0)
                if not pg.is_empty:
                    bw.append(pg.buffer(max(float(o.get('thickness') or 0), 0.2) / 2 + 0.1))
            except Exception:
                pass
    BW = unary_union(bw) if bw else None
    DRV = C.drive if C.drive is not None else None
    ego = LineString(cams).buffer(EGO_COR) if len(cams) >= 2 else None
    DRV_EGO = ego if DRV is None else (DRV if ego is None else DRV.union(ego))
    pax = []
    for o in S['objects']:
        if re.search(r'pole|signal|traffic light|lamp|sign', F.cat(o)) and not F.is_tree_ent(o):
            for p in o.get('parts') or []:
                sz = np.abs(np.asarray(p.get('size', [0, 0, 0]), float))
                if p.get('shape') in ('cyl', 'box') and sz[2] >= 2.0 and max(sz[0], sz[1]) <= 0.6:
                    pax.append(np.asarray(p['center'], float)[:2])
    kpa = cKDTree(np.array(pax)) if pax else None
    vmass = [part_fp(p) for o in S['objects'] if not F.is_tree_ent(o) and VEGMASS_RE.search(F.cat(o)) for p in (o.get('parts') or [])]
    VM = unary_union(vmass) if vmass else None

    K = []
    if C.has_seg:
        T = C.P[C.seg == 16]
        if len(T):
            h = T[:, 2] - C.ground(T[:, :2]); T = T[(h > 0.2) & (h < 6.0)]
        if len(T):
            lab, n = cc_labels(T[:, :2], CELL_T)
            for k in range(n):
                Q = T[lab == k]
                if len(Q) < TRUNK_MIN or np.ptp(Q[:, :2], 0).max() >= TRUNK_EXT:
                    continue
                xy = np.median(Q[:, :2], 0)
                if kc.query(xy)[0] > MAX_PATH:
                    continue
                if BW is not None and BW.contains(Point(*xy)):
                    continue
                if kpa is not None and kpa.query(xy)[0] < 0.5:
                    continue
                onroad = DRV is not None and DRV.buffer(-0.5).contains(Point(*xy))
                K.append(dict(xy=xy, n=int(len(Q)), zhi=float(Q[:, 2].max()), onroad=bool(onroad)))
    log['n_trunk_clusters'] = len(K)

    idx = [i for i, o in enumerate(S['objects']) if F.is_tree_ent(o) and o.get('parts')]
    geo = {i: tree_geom(S['objects'][i]) for i in idx}
    log['n_ds_trees'] = len(idx)

    assign = {}
    if K and idx:
        KX = np.array([k['xy'] for k in K])
        Cm = np.full((len(idx), len(K)), 1e6)
        for a_, i in enumerate(idx):
            g = geo[i]; lim = min(max(g['r'], 2.0) + 0.5, 4.5)
            d = np.minimum(np.linalg.norm(KX - g['t'], axis=1), np.linalg.norm(KX - g['c'], axis=1))
            ok = d <= lim; Cm[a_, ok] = d[ok]
        r_, c_ = linear_sum_assignment(Cm)
        for a_, b_ in zip(r_, c_):
            if Cm[a_, b_] < 1e5:
                assign[idx[a_]] = b_
    for i, b_ in assign.items():
        o = S['objects'][i]; g = geo[i]; d = K[b_]['xy'] - g['t']
        if np.linalg.norm(d) > 0.25:
            dz = float(C.ground(K[b_]['xy'][None])[0] - C.ground(g['t'][None])[0])
            dz = float(np.clip(dz, -1.0, 1.0))
            translate(o, np.array([d[0], d[1], dz])); LV.refit_box(o)
            log['snapped'].append(dict(id=o['id'], d=round(float(np.linalg.norm(d)), 2), n_trunk=K[b_]['n']))
        pv = o.get('provenance') if isinstance(o.get('provenance'), dict) else {'prev': o.get('provenance')}
        pv['position'] = f'observed: LiDAR seg tree-trunk cluster (n={K[b_]["n"]}, {NAME} trunk_seg)'; o['provenance'] = pv
        geo[i] = tree_geom(o)

    drop = set()

    def support(g):
        xy = g['c']; rad = max(g['rmin'], 0.8)
        nveg = ntall = nnv = 0
        if kv is not None:
            j = np.array(kv.query_ball_point(xy, rad), int)
            if len(j):
                zz = V[j, 2]; nveg = int(((zz >= g['zb'] - 0.3) & (zz <= g['zt'] + 0.3)).sum()); ntall = int(((zz - gV[j]) > 3.0).sum())
        if knv is not None:
            j = np.array(knv.query_ball_point(xy, rad), int)
            if len(j):
                zz = NV[j, 2]; nnv = int(((zz >= g['zb'] - 0.3) & (zz <= g['zt'] + 0.3)).sum())
        return nveg, ntall, nnv
    if not a.no_remove:
        snapped_t = np.array([geo[i]['t'] for i in assign]) if assign else np.zeros((0, 2))
        ks = cKDTree(snapped_t) if len(snapped_t) else None
        for i in idx:
            if i in assign:
                continue
            g = geo[i]
            if kc.query(g['c'])[0] > MAX_PATH:
                continue
            nveg, ntall, nnv = support(g); why = None
            if nveg < VEG_MIN and ntall < TALL_MIN:
                why = f'no vegetation LiDAR at crown height (veg {nveg}, tall {ntall})'
            elif nveg < NV_MAXV and nveg / max(nveg + nnv, 1) < NV_FRAC:
                why = f'crown on non-vegetation returns (veg {nveg}, non-veg {nnv})'
            elif ks is not None and min(ks.query(g['t'])[0], ks.query(g['c'])[0]) < DUP_R:
                why = 'duplicate of a trunk-snapped tree'
            if why:
                drop.add(i); log['removed'].append(dict(id=S['objects'][i]['id'], why=why, xy=g['c'].round(1).tolist()))

    new_ids = set(o_['id'] for o_ in [] )
    if not a.no_add and K:
        claimed = set(assign.values())
        anchors = [geo[i]['t'] for i in idx if i not in drop] + [geo[i]['c'] for i in idx if i not in drop]
        KX = np.array([k['xy'] for k in K]); kk = cKDTree(KX)
        added_objs = []
        for b_, k in enumerate(K):
            if b_ in claimed:
                continue
            xy = k['xy']; P_ = Point(*xy); why = None
            if anchors and cKDTree(np.array(anchors)).query(xy)[0] < ADD_R:
                why = 'near an existing tree'
            elif DRV_EGO is not None and DRV_EGO.contains(P_):
                why = 'trunk on carriageway / ego corridor'
            elif VM is not None and VM.contains(P_):
                why = 'inside a vegetation mass entity'
            if why is None and kv is not None:
                j = np.array(kv.query_ball_point(xy, ADD_CR), int)
                Q = V[j] if len(j) else np.zeros((0, 3))
                if len(Q):
                    Q = Q[(Q[:, 2] - gV[j]) > 1.5]
                if len(Q):
                    nb = kk.query(Q[:, :2])[1]; Q = Q[nb == b_]
                if len(Q) < ADD_MINV and not (key.startswith('waymo') and k['n'] >= FOV_TRUNK):
                    why = f'crown returns {len(Q)} < {ADD_MINV}'
            if why:
                log['add_rej'].append(dict(xy=xy.round(1).tolist(), n=k['n'], why=why)); continue
            if len(Q) >= ADD_MINV:
                f = F.fit_tree(S, C, Q); f['txy'] = xy.astype(float); f['foot'] = F.ground_slab(S, C, f['txy']); how = 'trunk_seg_lidar_profile'
            else:

                foot = F.ground_slab(S, C, xy.astype(float)); g0 = float(C.ground(xy[None])[0])
                cz = np.array([np.asarray(fr['c2w'], float)[2, 3] for fr in S['frames'] if 'c2w' in fr])
                dd = np.linalg.norm(cams - xy, axis=1); m = dd <= FOV_RANGE
                cap = float(np.max(cz[m] + dd[m] * math.tan(math.radians(FOV_UP)))) - g0 if m.any() else 3.0
                zb = max(cap, k['zhi'] - g0 + 0.3, 2.5)
                f = dict(g=g0, foot=foot, zb=foot + zb, top=foot + zb + FOV_CH, L=FOV_CW, W=FOV_CW, yaw=0.0, cxy=xy.astype(float),
                         txy=xy.astype(float), n=0)
                how = 'trunk_seg_above_lidar_fov'
            if f['top'] - f['foot'] < 2.5:
                log['add_rej'].append(dict(xy=xy.round(1).tolist(), n=k['n'], why='crown top < 2.5 m')); continue
            sub = 'broadleaf'; H = f['top'] - f['foot']; zbr = (f['zb'] - f['foot']) / max(H, 1e-6)
            thin = F.palm_trunk_thin(C, f['txy'], f['foot'], f['zb'])
            if H >= F.PALM_H and zbr >= F.PALM_ZB and max(f['L'], f['W']) <= F.PALM_W and thin is not None and thin <= F.PALM_TRUNK_FRAC:
                sub = 'palm'
            f['why'] = f'H {H:.1f} zb/H {zbr:.2f} trunk seg n={k["n"]}'
            nid = f'tp_tree_{b_:03d}'
            o = F.build_tree(sub, f, nid)
            o['provenance']['position'] = f'observed: LiDAR seg tree-trunk cluster (n={k["n"]}, {NAME} trunk_seg)'
            o['obj_tmpl']['items'][0]['how'] = how
            added_objs.append(o); anchors.append(xy); new_ids.add(nid)
            log['added'].append(dict(id=nid, xy=xy.round(1).tolist(), n_trunk=k['n'], H=round(H, 1), n_crown=int(len(Q))))
    else:
        added_objs = []
    objs = [o for i, o in enumerate(S['objects']) if i not in drop] + added_objs
    S['objects'] = objs

    if not a.no_furn:
        furn = []
        for o in S['objects']:
            if F.is_tree_ent(o) or not FURN_RE.search(F.cat(o)) or str(o.get('kind', '')).lower() in ('dynamic', 'human'):
                continue
            for p in o.get('parts') or o.get('boxes') or []:
                sz = np.abs(np.asarray(p.get('size', [0, 0, 0]), float))
                if max(sz[0], sz[1]) < 0.4 and p.get('shape') in ('cyl',):
                    continue
                furn.append((o['id'], F.cat(o), part_fp(p), part_z(p)[1]))
        trunked = {o['id'] for o in S['objects'] if 'trunk_seg' in json.dumps(o.get('provenance', ''))}
        rm2 = set()
        for o in S['objects']:
            if not F.is_tree_ent(o) or not o.get('parts'):
                continue
            g = tree_geom(o)
            if not g['ells']:
                continue
            hits = []
            for fid, fc, ffp, ftop in furn:
                for p in g['ells']:
                    z0 = part_z(p)[0]
                    if ftop > z0 - 0.3 and part_fp(p).intersection(ffp).area > FURN_A:
                        hits.append((fid, fc, ffp, ftop)); break
            if not hits:
                continue
            rec = dict(id=o['id'], furn=sorted({h[0] for h in hits})[:5])

            U = unary_union([h[2] for h in hits]); dvec = g['c'] - np.array(U.centroid.coords[0]); nd = np.linalg.norm(dvec)
            done = False
            if nd > 1e-3:
                u = dvec / nd
                for s_ in (0.25, 0.5, 0.75, 1.0):
                    if s_ > SLIDE_MAX:
                        break
                    ok = all(affinity.translate(part_fp(p), u[0] * s_, u[1] * s_).intersection(h[2]).area <= FURN_A or h[3] <= part_z(p)[0] - 0.3
                             for p in g['ells'] for h in hits)
                    if ok and np.linalg.norm(g['c'] + u * s_ - g['t']) <= max(g['rmin'], 0.8):
                        for p in g['ells']:
                            p['center'] = (np.asarray(p['center'], float) + np.r_[u * s_, 0.0]).tolist()
                        rec['fix'] = f'slide {s_:.2f} m'; done = True; break
            if not done:
                need = max(h[3] for h in hits) + FURN_PAD
                newzb = need; zt = max(g['zt'], newzb + MIN_CROWN_H)
                if g['zt'] - newzb < MIN_CROWN_H and o['id'] not in trunked:
                    rm2.add(o['id']); rec['fix'] = f'removed: crown would be {g["zt"] - newzb:.1f} m over {need - FURN_PAD:.1f} m furniture'
                else:
                    for p in g['ells']:
                        z0, z1 = part_z(p); n0 = max(z0, newzb); n1 = max(z1, n0 + MIN_CROWN_H) if z1 < zt else zt
                        if n1 - n0 < 0.3:
                            n1 = n0 + 0.3
                        sc = (n1 - n0) / max(z1 - z0, 1e-6); s = list(np.abs(p['size'])); s[2] = s[2] * sc
                        p['size'] = s; c = list(p['center']); c[2] = (n0 + n1) / 2; p['center'] = c
                    for p in o['parts']:
                        if p.get('shape') == 'cyl':
                            z0, z1 = part_z(p)
                            if z1 < newzb:
                                s = list(np.abs(p['size'])); c = list(p['center']); s[2] = newzb + 0.2 - z0; c[2] = z0 + s[2] / 2
                                p['size'] = s; p['center'] = c
                    LV.refit_box(o); rec['fix'] = f'crown bottom raised to {newzb:.1f} m'
            log['furn'].append(rec)
        if rm2:
            S['objects'] = [o for o in S['objects'] if o['id'] not in rm2]

    if new_ids:
        S = F.gate_filter(S0, S, new_ids, log)
    log['n_out_trees'] = sum(F.is_tree_ent(o) for o in S['objects']); log['secs'] = round(time.time() - t0, 1)
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(S, open(os.path.join(a.outdir, 'scene.json'), 'w'))
    json.dump(log, open(os.path.join(a.outdir, 'pos_log.json'), 'w'), indent=1)
    print(NAME, key, 'trunks', len(K), 'snap', len(log['snapped']), 'rm', len(log['removed']), 'add', len(log['added']), 'furn', len(log['furn']),
          'trees', log['n_ds_trees'], '->', log['n_out_trees'])

if __name__ == '__main__':
    main()
