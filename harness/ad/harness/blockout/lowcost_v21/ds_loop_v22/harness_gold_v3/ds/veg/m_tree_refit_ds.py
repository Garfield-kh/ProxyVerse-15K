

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
ROAD_CLR, WALK_CLR, VEH_PAD, MIN_CROWN_H, MATCH_DS, TRUNK_SINK, TRUNK_ER = 4.5, 2.5, 0.3, 1.5, 3.0, 0.6, 0.3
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

def enforce(f, BZ, WK, VB, rec):

    for _ in range(4):
        fp = crown_fp(f); need = f['zb']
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
    cands = F.tree_candidates(S, C, Xs, sem, cls, log)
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
    new = []; placed = []; vpts = LV.load_pts(key)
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
        elif any(np.linalg.norm(f['txy'] - q) < F.PEAK_SEP * 0.75 for q in placed):
            why = 'duplicate of a new tree'
        elif DRV is not None and DRV.contains(Point(*map(float, f['txy']))):

            from shapely.ops import nearest_points
            q = nearest_points(DRV.boundary, Point(*map(float, f['txy'])))[0]
            v = np.array([q.x, q.y]) - f['txy']; nv = float(np.linalg.norm(v)); t2 = np.array([q.x, q.y]) + (v / nv * 0.4 if nv > 1e-6 else 0)
            if crown_fp(f, 0.9).contains(Point(*map(float, t2))) and not DRV.contains(Point(*map(float, t2))):
                f['txy'] = t2; f['foot'] = F.ground_slab(S, C, t2); rec['trunk_moved'] = round(nv + 0.4, 2)
                if abs(f['foot'] - f['g']) > 1.5:
                    why = 'ground disagreement after the kerb move'
            else:
                why = 'trunk on the carriageway'
        if why:
            log['tree_rej'].append(dict(rec, why=why)); continue
        f = enforce(f, BZ, WK, VB, rec)
        if f is None:
            log['tree_rej'].append(rec); continue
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
            log['tree_rej'].append(dict(rec, why=pg)); continue
        rec.update(id=o['id'], sub=sub, H=round(H, 1), L=round(f['L'], 1), W=round(f['W'], 1), zb=round(f['zb'] - f['foot'], 1))
        log['trees'].append(rec); new.append(o); placed.append(f['txy'])
    base_f = set(F.env_flags(S, C)); nid = {o['id'] for o in new}; shr = {}
    for _ in range(6):
        S1 = dict(S, objects=S['objects'] + new)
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
                nt = float(m1.group(2)) + 1.0; f = dict(f, top=nt, zb=min(f['zb'], nt - MIN_CROWN_H))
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
    log['env_shrunk'] = {k: v for k, v in shr.items() if k in nid}
    S1 = copy.deepcopy(S); S1['objects'] = S1['objects'] + new
    S2 = F.gate_filter(S, S1, {o['id'] for o in new}, log) if new else S1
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
