

if __name__ == '__main__' and '--eval' not in __import__('sys').argv:
    import sys as _bs
    _bs.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import argparse, copy, json, math, os, sys, time
import numpy as np

sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/fill'))
import m_fill_ds as F
MV, MP, LV = F.MV, F.MP, F.LV

NAME = 'm_tree_height_ds'
SHRINK, BIN, GAP, SPARSE, BLOCK_FRAC, MIN_PTS = 0.8, 0.5, 1.0, 0.03, 0.6, 40
LOW_D, TOP_D, MIN_TOP = 1.5, 1.5, 4.0
BAND_MAX = 0.35

def upright(p):
    R = np.asarray(p.get('R', np.eye(3)), float)
    return abs(R[2, 2]) > 0.98

STRUCT = [None]
STRUCT_CLS = ('building', 'wall', 'fence', 'pole', 'traffic_sign', 'traffic_light', 'car', 'truck', 'bus', 'trailer', 'bicycle',
              'motorcycle', 'person', 'vehicle', 'construction_vehicle', 'barrier', 'traffic_cone', 'other_structure')

def veg_cloud(C, key):
    from scipy.spatial import cKDTree as _K
    Xs, sem, cls = F.sem_cloud(key)
    si = [i for i, c in enumerate(cls) if c in STRUCT_CLS]
    St = Xs[np.isin(sem, si)] if si else np.zeros((0, 3))
    STRUCT[0] = _K(St) if len(St) else None
    P = LV.load_pts(key)
    V = P['X'][P['veg']] if P is not None else np.zeros((0, 3))
    if C.has_seg:
        Vs = C.P[np.isin(C.seg, [15, 16])]
        V = np.r_[V, Vs] if len(V) else Vs
    from scipy.spatial import cKDTree
    return V, (cKDTree(V[:, :2]) if len(V) else None), P

def profile(C, V, kv, o):
    cr = [p for p in LV.crowns_of(o) if upright(p)]; tr = LV.trunks_of(o)
    if not cr or not tr or kv is None:
        return None
    cp = max(cr, key=lambda p: float(np.prod(p['size'])))
    c = np.asarray(cp['center'], float); s = np.abs(np.asarray(cp['size'], float)); R = np.asarray(cp.get('R', np.eye(3)), float)
    a, b = max(s[0] / 2 * SHRINK, 0.6), max(s[1] / 2 * SHRINK, 0.6)
    txy = np.asarray(tr[0]['center'], float)[:2]
    g = float(C.ground(txy[None])[0])
    idx = kv.query_ball_point(c[:2], max(a, b))
    rec = dict(id=o.get('id'), xy=[round(float(c[0]), 1), round(float(c[1]), 1)], cb_ds=round(float(c[2] - s[2] / 2 - g), 2),
               top_ds=round(float(c[2] + s[2] / 2 - g), 2),
               trunk_top=round(float(max(np.asarray(t['center'])[2] + t['size'][2] / 2 for t in tr) - g), 2), g=round(g, 2))
    if not idx:
        rec['n'] = 0; return rec
    Q = V[np.asarray(idx)]; Lc = (Q[:, :2] - c[:2]) @ R[:2, :2]
    Q = Q[(Lc[:, 0] / a) ** 2 + (Lc[:, 1] / b) ** 2 <= 1.0]
    h = Q[:, 2] - g; h = h[(h > 0.3) & (h < 40)]
    rec['n'] = int(len(h))
    if len(h) < MIN_PTS:
        return rec
    nb = int(math.ceil(h.max() / BIN)) + 1; cnt = np.bincount((h / BIN).astype(int), minlength=nb)
    thr = max(2, SPARSE * cnt.max()); occ = cnt >= thr
    top_bin = int(np.nonzero(occ)[0].max()); lo = top_bin; gap = 0
    for j in range(top_bin - 1, -1, -1):
        if occ[j]:
            lo = j; gap = 0
        else:
            gap += 1
            if gap * BIN > GAP:
                break
    blk = h[(h >= lo * BIN) & (h < (top_bin + 1) * BIN)]
    rec['blk_frac'] = round(len(blk) / len(h), 2)
    if len(blk) < MIN_PTS or len(blk) < BLOCK_FRAC * len(h):
        return rec
    rec['cb_L'] = round(float(np.percentile(blk, 3)), 2); rec['top_L'] = round(float(np.percentile(blk, 98)), 2)
    if rec['top_L'] < MIN_TOP:
        rec['flag'] = None; return rec
    d = rec['cb_L'] - rec['cb_ds']
    rec['flag'] = 'LOW' if d >= LOW_D else ('HIGH' if -d >= LOW_D else None)
    if rec['flag'] == 'LOW':

        jj = C.kP().query_ball_point(c[:2], max(a, b))
        if jj:
            Z = C.P[np.asarray(jj)]; Lz = (Z[:, :2] - c[:2]) @ R[:2, :2]; Z = Z[(Lz[:, 0] / a) ** 2 + (Lz[:, 1] / b) ** 2 <= 1.0]
            if STRUCT[0] is not None and len(Z):
                Z = Z[STRUCT[0].query(Z, distance_upper_bound=0.3)[0] > 0.3]
            hz = Z[:, 2] - g
            dblk = ((hz >= rec['cb_L']) & (hz <= rec['top_L'])).sum() / max(rec['top_L'] - rec['cb_L'], 0.5)
            rec['sens_blk'] = round(float(dblk), 1)

            z = rec['cb_L']; miss = 0; zlow = z
            while z - BIN >= max(rec['cb_ds'], 0.0):
                dn = ((hz >= z - BIN) & (hz < z)).sum() / BIN
                if dn >= BAND_MAX * dblk and dblk > 0:
                    zlow = z - BIN; miss = 0
                else:
                    miss += 1
                    if miss > 1:
                        break
                z -= BIN
            rec['cb_S'] = round(float(zlow), 2)
            if zlow < 2.5:
                rec['flag'] = 'LOW_UNSURE'
            elif zlow < rec['cb_L']:
                rec['cb_L'] = round(float(zlow), 2)
                if rec['cb_L'] - rec['cb_ds'] < LOW_D:
                    rec['flag'] = None
    return rec

def detect(S, C, key):
    V, kv, P = veg_cloud(C, key)
    out = []
    for o in S['objects']:
        if F.is_tree_ent(o) and 'poly' not in o:
            r = profile(C, V, kv, o)
            if r is not None:
                out.append(r)
    return out, P

def lift(o, r):

    g = r['g']; cb = g + r['cb_L']; tp_l = g + r['top_L'] + 0.2
    cr = [p for p in LV.crowns_of(o) if upright(p)]; tr = LV.trunks_of(o)
    cp = max(cr, key=lambda p: float(np.prod(p['size'])))
    top = float(np.asarray(cp['center'])[2] + cp['size'][2] / 2)
    if abs(top - tp_l) > TOP_D:
        top = tp_l
    top = max(top, cb + 1.5); ch = top - cb
    for p in cr:
        c = list(map(float, p['center'])); s = list(map(float, p['size']))
        c[2] = (cb + top) / 2; s[2] = ch; p['center'] = c; p['size'] = s
    if not F.is_palm(o):
        w = max(max(float(p[size][0]), float(p[size][1])) for p in cr)
        if ch < 0.6 * w:
            f = ch / (0.6 * w)
            for p in cr:
                s = list(map(float, p[size])); s[0] *= f; s[1] *= f; p[size] = s
    zt = cb + (0.35 if F.is_palm(o) else 0.3) * ch
    for t in tr:
        c = list(map(float, t['center'])); s = list(map(float, t['size'])); z0 = c[2] - s[2] / 2
        h = max(zt - z0, 1.6 * max(s[0], s[1])); c[2] = z0 + h / 2; s[2] = h; t['center'] = c; t['size'] = s
    LV.refit_box(o)
    o['m_tree_height_ds'] = dict(cb_before=r['cb_ds'], cb_after=round(cb - g, 2), top_before=r['top_ds'], top_after=round(top - g, 2),
                                 lidar=dict(n=r['n'], cb=r['cb_L'], top=r['top_L'], blk_frac=r['blk_frac']))
    prov = o.get('provenance') if isinstance(o.get('provenance'), dict) else {'orig': o.get('provenance')}
    o['provenance'] = dict(prov, crown_height=f'fitted: LiDAR vegetation canopy block p3 {r["cb_L"]:.1f} m .. p98 {r["top_L"]:.1f} m above '
                                               f'ground (n={r["n"]}) ({NAME})')

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--outdir', required=True); ap.add_argument('--detect_only', action='store_true'); ap.add_argument('--eval', action='store_true')
    a = ap.parse_args(); t0 = time.time()
    S0 = json.load(open(a.inp)); C = MP.Ctx(S0, a.key)
    det, P = detect(S0, C, a.key)
    low = [r for r in det if r.get('flag') == 'LOW']
    log = dict(module=NAME, key=a.key, inp=a.inp, n_trees=len(det), n_meas=sum('cb_L' in r for r in det), n_low=len(low),
               n_high=sum(r.get('flag') == 'HIGH' for r in det), n_unsure=sum(r.get('flag') == 'LOW_UNSURE' for r in det), det=det, changed=[], reverted=[])
    os.makedirs(a.outdir, exist_ok=True)
    if a.detect_only:
        json.dump(log, open(os.path.join(a.outdir, 'c7_detect.json'), 'w'), indent=1, default=float)
        print(json.dumps(dict(key=a.key, n_trees=log['n_trees'], n_meas=log['n_meas'], low=log['n_low'], unsure=log['n_unsure'], high=log['n_high'])))
        return
    S1 = copy.deepcopy(S0); byid = {str(o.get('id')): o for o in S1['objects']}; orig = {}
    for r in low:
        o = byid[str(r['id'])]; orig[str(r['id'])] = copy.deepcopy(o); lift(o, r)

        lg = []; F.f16().crown_cap(copy.deepcopy(o), P, lg)
        bad = [x['action'] for x in lg if x['action'] != 'crown_kept_no_lidar_evidence']
        if bad:
            log['reverted'].append(dict(id=r['id'], why='f16 crown_cap not idempotent ' + ','.join(bad)))
            byid[str(r['id'])].clear(); byid[str(r['id'])].update(orig.pop(str(r['id'])))
    def restore(ids, why):
        for i in ids:
            if i in orig:
                byid[i].clear(); byid[i].update(orig.pop(i)); log['reverted'].append(dict(id=i, why=why))

    e0 = {i for t in F.env_flags(S0, C) for i in t}; e1 = {i for t in F.env_flags(S1, C) for i in t}
    restore([i for i in list(orig) if i in e1 and i not in e0], 'eval env test (D12)')

    g0 = MV.gate_items(S0); g1 = MV.gate_items(S1)
    restore([i for (i, c), n in g1.items() if str(i) in orig and n > g0.get((i, c), 0)], 'check_all gate item')
    g2 = MV.gate_items(S1); oth = [(i, c) for (i, c), n in g2.items() if n > g0.get((i, c), 0)]
    if oth:
        log['gate_others'] = [list(x) for x in oth]; restore(list(orig), 'other entity gained a gate item')
    for i in orig:
        log['changed'].append(dict(id=i, **byid[i]['m_tree_height_ds']))
    log['n_changed'] = len(orig)
    S1.setdefault('converted_from', {})[NAME] = dict(src=a.inp, n_changed=len(orig))
    od = os.path.join(a.outdir, 'th'); os.makedirs(od, exist_ok=True)
    det1, _ = detect(S1, C, a.key); log['n_low_after'] = sum(r.get('flag') == 'LOW' for r in det1); log['secs'] = round(time.time() - t0, 1)
    json.dump(S1, open(od + '/scene.json.tmp', 'w')); os.replace(od + '/scene.json.tmp', od + '/scene.json')
    json.dump(log, open(od + '/th_log.json', 'w'), indent=1, default=float)
    print(json.dumps(dict(key=a.key, low_before=log['n_low'], low_after=log['n_low_after'], changed=len(orig), reverted=len(log['reverted']),
                          secs=log['secs'])))

if __name__ == '__main__':
    main()
