

import sys, json, copy
import numpy as np, cv2
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks'))
import gclib as G
IN, OUT, REP = sys.argv[1:4]
sc = json.load(open(IN)); out = copy.deepcopy(sc)
R = G.Raster(sc, res=0.25)
core = (cv2.distanceTransform(R.drv.astype(np.uint8), cv2.DIST_L2, 5) * R.res) > 0.3
A = R.res * R.res
FARP = ('far', 'skyline', 'backdrop')

def prim(p):
    return dict(shape='box', c=np.asarray(p['center'], float), s=np.abs(np.asarray(p['size'], float)), R=np.asarray(p.get('R', np.eye(3)), float))

def bad(p):
    q = prim(p); z0, z1 = G.prim_zrange(q); fp = G.footprint(q)
    if fp.is_empty:
        return 0.0
    gz = R.ground_z(np.array(fp.centroid.coords)[:, :2])[0]
    if np.isfinite(gz) and z0 - gz > 2.5:
        return 0.0
    return float((R.rasterize_poly(fp) & core).sum() * A)

def poly_bad(q):
    fp = G.footprint(q)
    if fp.is_empty:
        return 0.0
    z0, z1 = G.prim_zrange(q)
    gz = R.ground_z(np.array(fp.centroid.coords)[:, :2])[0]
    if np.isfinite(gz) and z0 - gz > 2.5:
        return 0.0
    return float((R.rasterize_poly(fp) & core).sum() * A)

def poly_retreat(q):
    from shapely.geometry import Polygon
    fp = G.footprint(q)
    if fp.geom_type != 'Polygon':
        return None
    rr = np.asarray(fp.minimum_rotated_rectangle.exterior.coords)[:4]
    best = None
    for i in (0, 1):
        u = rr[i + 1] - rr[i]; L = float(np.linalg.norm(u))
        if L < 1e-6:
            continue
        u = u / L; w = rr[(i + 2) % 4] - rr[i + 1]; W_ = float(np.linalg.norm(w))
        for sg in (1, -1):
            for d in np.arange(0.25, L - 2.0 + 1e-6, 0.25):

                a0 = rr[i] + (u * d if sg == -1 else 0); a1 = a0 + u * (L - d)
                keep = Polygon([a0, a1, a1 + w, a0 + w]).buffer(1e-6)
                g = fp.intersection(keep)
                if g.is_empty or g.geom_type != 'Polygon':
                    break
                q2 = dict(q); q2['poly'] = np.c_[np.asarray(g.exterior.coords)[:-1], np.full(len(g.exterior.coords) - 1, q['poly'][0, 2])]
                if poly_bad(q2) < 1e-9:
                    cost = fp.area - g.area
                    if best is None or cost < best[0]:
                        best = (cost, [tuple(p) for p in np.asarray(g.exterior.coords)[:-1]], dict(axis=i, side=sg, d=round(float(d), 2), poly=True))
                    break
    return None if best is None else (best[1], best[2])

rep = dict(rule=__doc__, changed=[], removed=[], observed_hits=[], poly_hits=[], boxonly_cut_needed=[], dropped_entities=[])

def _width(o):
    w = []
    for q in G.prims_of(o, static_only=False):
        fp = G.footprint(q)
        if fp.is_empty:
            continue
        r = np.asarray(fp.minimum_rotated_rectangle.exterior.coords)
        w.append(min(np.linalg.norm(r[1] - r[0]), np.linalg.norm(r[2] - r[1])))
    return max(w) if w else None
rep['thin_facade_dropped'] = []
for o in out['objects']:
    if str(o.get('id', '')).startswith('facade_building') and G.cat(o) not in ('wall', 'fence'):
        _w = _width(o)
        if _w is not None and _w < 0.3:
            o['_drop'] = True; rep['thin_facade_dropped'].append(dict(id=o.get('id'), cat=G.cat(o), width=round(float(_w), 3)))
for o in out['objects']:
    if o.get('_drop'):
        continue
    if G.cat(o) not in G.BLD_CATS:
        continue
    oid = str(o.get('id', ''))
    prov = o.get('provenance') if isinstance(o.get('provenance'), dict) else {}
    mem = [str(m) for m in (((prov or {}).get('fp1') or {}).get('members') or [])]
    farish = oid.startswith(FARP) or any(m.startswith(FARP) for m in mem)
    if not o.get('parts') and 'poly' not in o:

        pv = o.get('provenance'); cut_ok = farish or (isinstance(pv, str) and 'inferred' in pv.lower())
        qs = G.prims_of(o); hit = [poly_bad(q) for q in qs]
        if cut_ok and qs and max(hit) > 1e-9:

            o['parts'] = [dict(name=f'{oid}_box', shape='box', center=q['c'].tolist(), size=q['s'].tolist(), R=q['R'].tolist(), provenance='inferred', role='body') for q in qs]
            rep['boxonly_cut_needed'].append(dict(id=oid, part='box', m2=round(max(hit), 1)))
        else:
            for q, a in zip(qs, hit):
                if a >= 0.25:
                    rep['observed_hits'].append(dict(id=oid, part='box', m2=round(a, 1)))
            continue
    if not o.get('parts'):
        if 'poly' in o:

            pv = o.get('provenance'); cut_ok = farish or (isinstance(pv, str) and 'inferred' in pv.lower())
            for q in G.prims_of(o):
                a = poly_bad(q)
                if a < (1e-9 if cut_ok else 0.25):
                    continue
                if not cut_ok:
                    if a >= 0.5:
                        rep['poly_hits'].append(dict(id=oid, m2=round(a, 1), prov=(pv if isinstance(pv, str) else None)))
                    continue
                res = poly_retreat(q)
                if res is None:
                    o['_drop'] = True; rep['removed'].append(dict(id=oid, part='poly', m2=round(a, 1), farish=farish))
                else:
                    z = float(np.asarray(o['poly'], float)[0][2]) if len(o['poly'][0]) > 2 else None
                    o['poly'] = [[float(x), float(y)] + ([z] if z is not None else []) for x, y in res[0]]
                    if isinstance(o.get('evidence'), dict) or not o.get('evidence'):
                        o['evidence'] = dict(o.get('evidence') or {}, road_clip_all=res[1])
                    else:
                        o['road_clip_all'] = res[1]
                    rep['changed'].append(dict(id=oid, part='poly', m2=round(a, 1), farish=farish, **res[1]))
        continue
    new = []; ch = False
    for p in o['parts']:
        if p.get('shape', 'box') != 'box' or 'center' not in p:
            new.append(p); continue
        b0 = bad(p)
        cut_ok = farish or p.get('provenance') == 'inferred'
        thr = 1e-9 if cut_ok else 0.25
        if b0 < thr:
            new.append(p); continue
        if not cut_ok:
            rep['observed_hits'].append(dict(id=oid, part=p.get('name'), m2=round(b0, 1))); new.append(p); continue
        Rm = np.asarray(p['R'], float); s = [abs(x) for x in p['size']]; best = None
        for ax in (0, 1):
            for sg in (1, -1):
                ext = s[ax]
                for d in np.arange(0.25, ext - 2.0 + 1e-6, 0.25):
                    p2 = dict(p); s2 = list(s); s2[ax] = ext - d
                    p2['center'] = (np.asarray(p['center'], float) - sg * Rm[:, ax] * d / 2).tolist(); p2['size'] = s2
                    if bad(p2) < thr:
                        cost = d * s[1 - ax]
                        if best is None or cost < best[0]:
                            best = (cost, p2, dict(axis=ax, side=sg, d=round(float(d), 2)))
                        break
        ch = True
        if best is None:
            rep['removed'].append(dict(id=oid, part=p.get('name'), m2=round(b0, 1), farish=farish)); continue
        p2 = best[1]; p2['evidence'] = dict(p2.get('evidence') or {}, road_clip_all=best[2]); p2['name'] = f"{p.get('name', 'p')}_rca"
        new.append(p2); rep['changed'].append(dict(id=oid, part=p.get('name'), m2=round(b0, 1), farish=farish, **best[2]))
    if ch:
        if [x for x in new if 'center' in x]:
            o['parts'] = new
            if o.get('boxes'):
                pts = []
                for x in new:
                    if 'center' in x:
                        pts += list(G.prim_vertices(prim(x)))
                P = np.array(pts); Rb = np.asarray(o['boxes'][0].get('R', np.eye(3)), float); L = P @ Rb; lo, hi = L.min(0), L.max(0)
                o['boxes'] = [dict(frame=-1, center=(Rb @ ((lo + hi) / 2)).tolist(), size=(hi - lo).tolist(), R=Rb.tolist())]
        else:
            o['_drop'] = True
rep['dropped_entities'] = [o['id'] for o in out['objects'] if o.get('_drop')]
out['objects'] = [o for o in out['objects'] if not o.get('_drop')]
json.dump(out, open(OUT, 'w')); json.dump(rep, open(REP, 'w'), indent=1)
print('RCA', len(rep['changed']), len(rep['removed']), len(rep['observed_hits']), len(rep['poly_hits']))
