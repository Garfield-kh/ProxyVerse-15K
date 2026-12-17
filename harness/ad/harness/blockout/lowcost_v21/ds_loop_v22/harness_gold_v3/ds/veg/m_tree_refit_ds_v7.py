

if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import argparse, copy, json, math, os, re, sys, time
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon, MultiPoint
from shapely.ops import unary_union
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/fill'))
import m_fill_ds as F
MV, MP, LV, L7 = F.MV, F.MP, F.LV, F.L7
NAME = 'm_tree_refit_ds'
FITS = {}
ROAD_CLR, WALK_CLR, VEH_PAD, MIN_CROWN_H, MATCH_DS, TRUNK_SINK, TRUNK_ER, WALL_PAD = 4.5, 2.5, 0.3, 1.5, 3.0, 0.6, 0.3, 1.0

PEAK_SEP_RF, SPLIT_L, SPLIT_STEP, DUP_R, HW_MIN, KERB_PAD = 3.0, 9.0, 6.0, 2.25, 0.6, 1.0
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

    if f.get('sub') == 'palm':
        return f
    ch = f['top'] - f['zb']; w = max(f['L'], f['W'])
    if ch < HW_MIN * w:
        k = max(ch / (HW_MIN * w), F.CROWN_MIN / max(w, 1e-6))
        f = dict(f, L=f['L'] * k, W=f['W'] * k)
    return f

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
    return [q for q in out if len(q) >= F.MIN_PTS]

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
        if not r or r.get('flag') != 'LOW':
            return f
        cb = r['g'] + r['cb_L']
        if f['top'] - cb < MIN_CROWN_H:
            f = dict(f, top=max(f['top'], r['g'] + r['top_L'] + 0.2))
        if f['top'] - cb < MIN_CROWN_H:
            return f
        f = hw_keep(dict(f, zb=cb)); rec.setdefault('enforced', []).append(dict(lidar_base=round(r['cb_L'], 2)))
    return f

BU = [None]

def enforce(f, BZ, WK, VB, rec):

    for _ in range(6):
        fp = crown_fp(f)
        if BU[0] is not None and fp.intersection(BU[0]).area > 0.5:
            if max(f['L'], f['W']) * 0.85 < F.CROWN_MIN:
                rec['why'] = 'crown inside a building (tree_carve)'; return None
            h = f['top'] - f['zb']; f = dict(f, L=f['L'] * 0.85, W=f['W'] * 0.85, zb=f['top'] - max(MIN_CROWN_H, h * 0.85))
            rec.setdefault('enforced', []).append(dict(bld_shrink=0.85)); continue
        need = f['zb']
        if BZ is not None and fp.intersection(BZ).area > F.BLOCK_A:
            need = max(need, f['foot'] + ROAD_CLR)
        if WK is not None and fp.intersection(WK).area > F.BLOCK_A:
            need = max(need, f['foot'] + WALK_CLR)
        for bp, z0, z1 in VB:
            if z1 > f['zb'] - 0.05 and z0 < f['top'] and fp.intersects(bp):
                need = max(need, z1 + VEH_PAD)
        if need <= f['zb'] + 1e-3:
            return f
        h0 = f['top'] - f['zb']; h1 = f['top'] - need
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
        s = h1 / h0; f = dict(f, zb=need, L=max(F.CROWN_MIN, f['L'] * s), W=max(F.CROWN_MIN, f['W'] * s))
        rec.setdefault('enforced', []).append(dict(zb=round(need - f['foot'], 2), scale=round(s, 2)))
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
    _sfp = F.solid_fps
    F.solid_fps = lambda S_, extra_pred=None: [f for f in _sfp(dict(S_, objects=[o for o in S_['objects'] if 'poly' not in o]), extra_pred)]
    _ps = F.PEAK_SEP; F.PEAK_SEP = PEAK_SEP_RF
    try:
        cands = F.tree_candidates(S, C, Xs, sem, cls, log)
    finally:
        F.solid_fps = _sfp; F.PEAK_SEP = _ps
    n0 = len(cands); cands = [q for Q in cands for q in split_long(Q)]; log['n_cand_raw'] = n0; log['n_cand_split'] = len(cands)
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
    BU[0] = unary_union(bps) if bps else None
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
    WK = walk_union(S); VB = veh_boxes(S0); log['n_veh_boxes'] = len(VB)

    DRV = C.drive.buffer(-TRUNK_ER) if C.drive is not None else C.drive_er
    new = []; placed = []; vpts = LV.load_pts(key); deferred = []
    def place(i, f, rec):
            f = hw_keep(lift_base(S, C, f, rec))
            f = enforce(f, BZ, WK, VB, rec)
            if f is None:
                log['tree_rej'].append(rec); return None
            H = f['top'] - f['foot']; sub = 'broadleaf'; zbr = (f['zb'] - f['foot']) / max(H, 1e-6)
            thin = F.palm_trunk_thin(C, f['txy'], f['foot'], f['zb'])
            if H >= F.PALM_H and zbr >= F.PALM_ZB and max(f['L'], f['W']) <= F.PALM_W and thin is not None and thin <= F.PALM_TRUNK_FRAC:
                sub = 'palm'
            f['why'] = f'H {H:.1f} zb/H {zbr:.2f} crown {max(f["L"], f["W"]):.1f}'
            f['sub'] = sub; FITS[f'rf_tree_{i:03d}'] = f
            o = F.build_tree(sub, f, f'rf_tree_{i:03d}')
            o['obj_tmpl']['items'][0]['how'] = 'refit_lidar_profile'
            for p in o['parts']:
                if p.get('role') == 'trunk':
                    p['center'][2] -= TRUNK_SINK / 2; p['size'][2] += TRUNK_SINK
            LV.refit_box(o)
            o['provenance']['position'] = f'observed: photo-sem / seg vegetation LiDAR cluster, full refit ({NAME})'
            pg = F.pregate_tree(S, C, o, vpts)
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
                FITS[i] = f
                o2 = F.build_tree(f['sub'], f, i); o2['obj_tmpl']['items'][0]['how'] = 'refit_lidar_profile (env shrink)'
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
        f = F.fit_tree(S, C, Q); rec = dict(xy=[round(float(f['txy'][0]), 2), round(float(f['txy'][1]), 2)], n=f['n'])
        H = f['top'] - f['foot']; cd = f['top'] - f['zb']; why = None
        if max(f['L'], f['W']) < F.CROWN_MIN or max(f['L'], f['W']) > F.CROWN_MAX:
            why = 'crown size'
        elif H < F.H_MIN or cd < 1.0:
            why = 'too low / flat'
        elif abs(f['foot'] - f['g']) > 1.5:
            why = 'ground disagreement'
        elif kax is not None and kax.query(f['txy'])[0] < F.MATCH_R:
            why = 'existing trunk / pole axis'
        elif BWT is not None and any(BW[j][0].contains(Point(*map(float, f['txy']))) for j in BWT.query(Point(*map(float, f['txy'])))):
            why = 'trunk inside a building / wall footprint'
        elif any(np.linalg.norm(f['txy'] - q) < DUP_R for q in placed):

            c2 = np.asarray(f['cxy'], float)
            inb = BWT is not None and any(BW[j][0].contains(Point(*map(float, c2))) for j in BWT.query(Point(*map(float, c2))))
            if not inb and not any(np.linalg.norm(c2 - q) < DUP_R for q in placed) and (DRV is None or not DRV.contains(Point(*map(float, c2))))\
                    and abs(F.ground_slab(S, C, c2) - f['g']) <= 1.5:
                f['txy'] = c2.copy(); f['foot'] = F.ground_slab(S, C, c2); rec['dup_recentred'] = True
            else:
                deferred.append((i, f, dict(rec))); why = 'duplicate of a new tree (deferred)'
        elif DRV is not None and DRV.contains(Point(*map(float, f['txy']))):

            from shapely.ops import nearest_points
            q = nearest_points(DRV.boundary, Point(*map(float, f['txy'])))[0]
            v = np.array([q.x, q.y]) - f['txy']; nv = float(np.linalg.norm(v)); t2 = np.array([q.x, q.y]) + (v / nv * 0.4 if nv > 1e-6 else 0)
            if crown_fp(f, 1.0).buffer(KERB_PAD).contains(Point(*map(float, t2))) and not DRV.contains(Point(*map(float, t2))):
                f['txy'] = t2; f['foot'] = F.ground_slab(S, C, t2); rec['trunk_moved'] = round(nv + 0.4, 2)
                if abs(f['foot'] - f['g']) > 1.5:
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
        o2 = F.build_tree(f2['sub'], f2, o['id']); o2['obj_tmpl']['items'][0]['how'] = 'refit_lidar_profile (lidar base)'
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

    kt = cKDTree(np.array([[p['center'][0], p['center'][1]] for o in kept for p in o['parts'] if p.get('role') == 'trunk'])) if kept else None
    for o in ds_trees:
        tr = [p for p in o.get('parts') or [] if p.get('role') == 'trunk']
        xy = tr[0]['center'][:2] if tr else (o.get('boxes') or [{'center': [0, 0]}])[0]['center'][:2]
        d = kt.query(xy)[0] if kt is not None else 1e9
        log.setdefault('ds_trees', []).append(dict(id=o.get('id'), matched=bool(d <= MATCH_DS), d=round(float(min(d, 999)), 2)))
    log['n_refit'] = len(kept); log['n_ds_matched'] = sum(1 for r in log.get('ds_trees', []) if r['matched'])
    log['after'] = F.counts(S2); log['secs'] = round(time.time() - t0, 1)
    od = os.path.join(a.outdir, 'rf'); os.makedirs(od, exist_ok=True)
    S2.setdefault('converted_from', {})[NAME] = dict(src=a.inp, n_ds_trees=len(ds_trees), n_refit=len(kept))
    json.dump(S2, open(od + '/scene.json.tmp', 'w')); os.replace(od + '/scene.json.tmp', od + '/scene.json')
    json.dump(log, open(od + '/refit_log.json', 'w'), indent=1, default=float)
    print(json.dumps(dict(key=key, n_ds_trees=len(ds_trees), n_refit=len(kept), matched=log['n_ds_matched'], n_rej=len(log['tree_rej']),
                          drop=log.get('gate_drop'), secs=log['secs'])))

if __name__ == '__main__':
    main()
