

import argparse, json, os, re, sys, copy
import numpy as np
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/registry_eval3'))
import reglib as RL
import detectors as DT
E2 = RL.E2
VEG_RE = re.compile(r'tree|palm|shrub|bush|hedge|veg|plant', re.I)
SINK = 0.6
HANG = 0.3

LIFT = float(os.environ.get('REFIT_FLOAT_LIFT', '0.3'))

def own_float(ctx):

    P, comp, Z, grid, objs = ctx.P, ctx.comp, ctx.Z, ctx.grid, ctx.objs; fl = []
    if not len(P):
        return fl
    C = np.array([p['c'] for p in P]); Hh = np.array([RL.half_ext(p) for p in P])
    zmin = C[:, 2] - Hh[:, 2]; vol = np.array([8 * np.prod(p['e']) for p in P])
    for r in np.unique(comp):
        ks = np.nonzero(comp == r)[0]
        if float(grid.d(C[ks, :2]).min()) > 100:
            continue
        cats = {str(objs[P[k]['oid']].get('category', '')) for k in ks}
        if all(E2.WHITE_RE.search(c) for c in cats):
            continue
        k0 = ks[np.argmin(zmin[ks])]; cx, cy = C[k0, :2]; hx, hy = Hh[k0, :2]
        g = float(np.max(E2.gh_at(Z, grid, np.array([[cx, cy], [cx - hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy], [cx + hx, cy - hy]]))))
        lift = float(zmin[k0] - g); v = float(vol[ks].sum())
        if lift > LIFT and v > 0.05:
            fl.append(dict(lift=round(lift, 2), vol=round(v, 3), ids=sorted({str(objs[P[k]['oid']].get('id')) for k in ks})))
    return fl

def floats(sc, key, path):
    ctx = RL.Ctx(path, key=key, sc=sc)
    fl = own_float(ctx)
    try:
        sf = [x['id'] for x in DT.f16_classes(ctx).get('items', []) if x.get('cls') == 'STATIC_FLOAT']
    except Exception:
        sf = []
    return ctx, fl, sf

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--base', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); sc = json.load(open(a.inp)); base = json.load(open(a.base))
    _, fb, sfb = floats(base, a.key, a.base)
    base_ids = {i for x in fb for i in x['ids']} | set(sfb)
    log = dict(module='m_refit_float_ds', base_float=len(fb), rounds=[])
    log['_tmp'] = os.path.join(a.out, '_tmp_scene.json'); log['_key'] = a.key
    restore_support(sc, base, log)
    log.pop('_tmp', None); log.pop('_key', None)
    tmp = os.path.join(a.out, '_tmp_scene.json')
    for it in range(3):
        json.dump(sc, open(tmp, 'w'))
        ctx, fl, sf = floats(sc, a.key, tmp)
        new = [x for x in fl if not (set(x['ids']) & base_ids)]
        newsf = [i for i in sf if i not in base_ids]
        rec = dict(it=it, n_float=len(fl), new=[x['ids'] for x in new], new_static_float=newsf, extended=[], removed=[])
        if not new and not newsf:
            log['rounds'].append(rec); break
        byid = {str(o.get('id')): o for o in sc['objects']}; drop = set()
        for x in new:
            rf = [i for i in x['ids'] if i.startswith('rf_tree_')]
            if rf:
                for i in rf:
                    o = byid.get(i)
                    tr = [p for p in (o or {}).get('parts') or [] if p.get('role') == 'trunk']
                    if not tr:
                        continue
                    p = tr[0]; c = np.asarray(p['center'], float); s = np.asarray(p['size'], float); hx = max(s[0], s[1]) / 2
                    pts = np.array([[c[0], c[1]], [c[0] - hx, c[1] - hx], [c[0] + hx, c[1] + hx], [c[0] - hx, c[1] + hx], [c[0] + hx, c[1] - hx]])
                    g = float(np.max(E2.gh_at(ctx.Z, ctx.grid, pts)))
                    lo, hi = c[2] - s[2] / 2, c[2] + s[2] / 2
                    if not np.isfinite(g) or g - SINK >= lo or hi - (g - SINK) > 40:
                        continue
                    nlo = g - SINK; s[2] = hi - nlo; c[2] = (hi + nlo) / 2; p['size'] = s.tolist(); p['center'] = c.tolist()
                    RL_refit(o); rec['extended'].append(dict(id=i, dz=round(lo - nlo, 2)))
            else:
                ids = [i for i in x['ids'] if VEG_RE.search(i + ' ' + str(byid.get(i, {}).get('category', '')))]
                if ids and len(ids) == len(x['ids']):
                    drop |= set(ids)
        for i in newsf:
            o = byid.get(i)
            if o is not None and not i.startswith('rf_tree_') and VEG_RE.search(i + ' ' + str(o.get('category', ''))):
                drop.add(i)
        rec['removed'] = sorted(drop)
        sc['objects'] = [o for o in sc['objects'] if str(o.get('id')) not in drop]
        log['rounds'].append(rec)
        if not rec['extended'] and not drop:
            break
    if os.path.exists(tmp):
        os.replace(tmp, os.path.join(a.out, '_last_check_scene.json.bak'))
    json.dump(sc, open(os.path.join(a.out, 'scene.json'), 'w')); json.dump(log, open(os.path.join(a.out, 'float_log.json'), 'w'), indent=1)
    print(json.dumps(dict(key=a.key, restored=len(log.get('restored', [])), rounds=[(r['n_float'], len(r['new']), len(r['extended']), len(r['removed'])) for r in log['rounds']])))

SKIP_CAT = re.compile(r'road|terrain|sidewalk|curb|ground|grass|lawn|parking|marking|crosswalk|building|wall|house|fence|railing|bridge|overpass', re.I)

def aabb(o):
    V = []
    for p in (o.get('parts') or []) + [b for b in (o.get('boxes') or []) if b.get('frame', -1) == -1]:
        if 'center' not in p or 'size' not in p:
            continue
        c = np.asarray(p['center'], float); s = np.asarray(p['size'], float) / 2; R = np.asarray(p.get('R', np.eye(3)), float)
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    V.append(c + R @ (s * [sx, sy, sz]))
    if not V:
        return None
    V = np.array(V); return V.min(0), V.max(0)

def restore_support(sc, base, log, pad=0.15, clear=3.0):

    have = {str(o.get('id')) for o in sc['objects']}
    rem = [o for o in base['objects'] if re.search('tree|palm', str(o.get('category', '')), re.I) and str(o.get('id')) not in have]
    E = [o for o in sc['objects'] if str(o.get('kind', '')).lower() == 'static' and not o.get('poly') and not VEG_RE.search(str(o.get('category', '')) + ' ' + str(o.get('id')))
         and not SKIP_CAT.search(str(o.get('category', '')))]
    EB = [(o, aabb(o)) for o in E]; EB = [(o, b) for o, b in EB if b is not None]

    tmp = log.get('_tmp')
    if tmp:
        json.dump(sc, open(tmp, 'w')); ctx = RL.Ctx(tmp, key=log['_key'], sc=sc)
        def hanging(o, b):
            if re.search(r'head|lamp|light|signal', str(o.get('category', '')) + ' ' + str(o.get('id')), re.I):
                return True
            g = float(np.max(E2.gh_at(ctx.Z, ctx.grid, np.array([[(b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2]]))))
            return np.isfinite(g) and b[0][2] - g > HANG
        EB = [(o, b) for o, b in EB if hanging(o, b)]
    back = []
    for t in rem:
        tb = aabb(t)
        if tb is None:
            continue
        hit = [str(o.get('id')) for o, (lo, hi) in EB if np.all(lo - pad <= tb[1]) and np.all(tb[0] <= hi + pad)]
        if hit:
            back.append((t, hit))
    if not back:
        log['restored'] = []; return
    tx = []
    for t, _ in back:
        tr = [p for p in t.get('parts') or [] if p.get('role') == 'trunk']
        tx.append(np.asarray(tr[0]['center'][:2] if tr else aabb(t)[0][:2] / 2 + aabb(t)[1][:2] / 2, float))
    drop = set()
    for o in sc['objects']:
        if str(o.get('id', '')).startswith('rf_tree_'):
            tr = [p for p in o.get('parts') or [] if p.get('role') == 'trunk']
            if tr and min(np.linalg.norm(np.asarray(tr[0]['center'][:2]) - x) for x in tx) < clear:
                drop.add(str(o.get('id')))
    sc['objects'] = [o for o in sc['objects'] if str(o.get('id')) not in drop] + [t for t, _ in back]
    log['restored'] = [dict(id=t.get('id'), supports=h[:6]) for t, h in back]; log['rf_dropped_for_restore'] = sorted(drop)

def RL_refit(o):

    V = []
    for p in o.get('parts') or []:
        c = np.asarray(p['center'], float); s = np.asarray(p['size'], float) / 2; R = np.asarray(p.get('R', np.eye(3)), float)
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    V.append(c + R @ (s * [sx, sy, sz]))
    if not V:
        return
    V = np.array(V); lo, hi = V.min(0), V.max(0)
    for b in o.get('boxes') or []:
        if b.get('frame', -1) == -1:
            b['center'] = ((lo + hi) / 2).tolist(); b['size'] = (hi - lo).tolist(); b['R'] = np.eye(3).tolist()

if __name__ == '__main__':
    main()
