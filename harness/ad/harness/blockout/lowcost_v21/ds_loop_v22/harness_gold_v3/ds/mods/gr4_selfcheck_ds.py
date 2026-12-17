

import json, sys, math

if __name__ == '__main__':
    sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import numpy as np
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/final121_v2/modules'))
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/C7'))
import m_ground_tri as T, m_ground_z as Z, m_edge_poke as P, m_slab_thin as S, terrain_inside_drivable as D77, m_ground_edge as E
ATTR = 6.0
key, bp, np_, lp = sys.argv[1:5]
_L = json.load(open(lp)); built = _L.get('built', []) + _L.get('repaved', [])
cent = [(r['at'][0], r['at'][1], r.get('area', 0)) for r in built]

def objxy(sc):
    out = {}
    for o in sc['objects']:
        if o.get('poly'):
            p = o['poly']; p = json.loads(p) if isinstance(p, str) else p
            a = np.asarray(p, float)
            if a.ndim == 2 and len(a):
                out[o.get('id')] = a[:, :2].mean(0)
    return out

PB = {}

def hits(path):
    sc = json.load(open(path)); H = []
    for h in P.detect(sc, keep=0)['hits']:
        H.append(('poke', h['a'], tuple(h['at']))); PB.setdefault(h['a'], set()).add(h['b'])
    try:
        d = D77.run(path, key, gt_path=(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs/map/') + key + '.json', source_path=bp)
    except PermissionError:
        d = dict(items=[])
    for i in d['items']:
        H.append(('D77', i['id'], tuple(i['at'])))
    for h in E.detect(sc, dict(key=key)):
        if h['kind'] in ('GROUND_HOLE', 'GROUND_BAY', 'ISO_CELL'):
            H.append((h['kind'], tuple(h.get('xy', (0, 0))), tuple(h.get('xy', (0, 0)))))
        elif h['kind'] == 'EDGE_STAIR':
            H.append(('EDGE_STAIR', h.get('area'), (math.nan, math.nan)))
    xy = objxy(sc)
    for h in Z.detect(sc, dict(key=key)):
        H.append(('D45', h['id'], tuple(h.get('xy') or xy.get(h['id'], (math.nan, math.nan)))))
    for h in T.detect(sc):
        H.append(('D42_74', h['id'], tuple(xy.get(h['id'], (math.nan, math.nan)))))
    st = S.steep_plates(sc, S.lidar(key)) if hasattr(S, 'steep_plates') else S.steep_ground_grouped(sc, S.lidar(key))
    for h in st:
        H.append(('D46', h.get('id'), tuple(h.get('xy') or xy.get(h.get('id'), (math.nan, math.nan)))))
    return H

hb, hn = hits(bp), hits(np_)
from collections import Counter
cb = Counter((k, i if k not in ('GROUND_HOLE', 'GROUND_BAY', 'ISO_CELL') else None) for k, i, _ in hb)

base_ids = {(k, i) for k, i, _ in hb}
base_pos = {k: [x for kk, _, x in hb if kk == k] for k in ('GROUND_HOLE', 'GROUND_BAY', 'ISO_CELL', 'EDGE_STAIR')}
new = []
for k, i, x in hn:
    if k in base_pos:
        if not any(math.hypot(x[0] - y[0], x[1] - y[1]) < 2.0 for y in base_pos[k] if not math.isnan(y[0])) and not (k == 'EDGE_STAIR' and len([1 for kk, *_ in hn if kk == k]) <= len(base_pos[k])):
            new.append((k, str(i), x))
    else:
        base_i = i.split('~i')[0] if isinstance(i, str) else i
        if (k, i) not in base_ids and (k, base_i) not in base_ids:
            new.append((k, str(i), x))
        elif (k, i) not in base_ids and k == 'D77':

            sib = sorted(str(ii) for kk, ii, _ in hn if kk == 'D77' and isinstance(ii, str) and ii.split('~i')[0] == base_i)
            if sib and str(i) != sib[0]:
                new.append((k, str(i), x))
NS = json.load(open(np_))
from shapely.geometry import Polygon as _P
from shapely.ops import unary_union as _U
def cut_geom(ids):
    gs = []
    for o in NS['objects']:
        oid = str(o.get('id', ''))
        if '~i' in oid and oid.split('~i')[0] in ids and o.get('poly'):
            p = o['poly']; p = json.loads(p) if isinstance(p, str) else p
            gs.append(_P([q[:2] for q in p]).buffer(0))
    return _U(gs) if gs else None

_grp = {}
for o in NS["objects"]:
    if str(o.get("id", "")).startswith("gr4_") and o.get("kind") == "stuff" and o.get("poly"):
        p = o["poly"]; p = json.loads(p) if isinstance(p, str) else p
        _grp.setdefault(str(o.get("surface_group", o["id"])).replace("_top", ""), []).append(_P([q[:2] for q in p]).buffer(0))
_GEO = [None] * len(cent)
for gname, gs in _grp.items():
    u = _U(gs); c_ = u.centroid
    if cent:
        jj = int(np.argmin([math.hypot(c_.x - c[0], c_.y - c[1]) for c in cent]))
        _GEO[jj] = u if _GEO[jj] is None else _U([_GEO[jj], u])
excl, unattr = set(), []
for k, i, x in new:
    ids = {str(i).split('~i')[0]} | ({str(b).split('~i')[0] for b in PB.get(i, ())} if k == 'poke' else set())
    cg = cut_geom(ids)
    if cg is not None and cent:
        from shapely.geometry import Point as _Pt
        d = [cg.distance(_GEO[jj]) if _GEO[jj] is not None else cg.distance(_Pt(c[0], c[1])) for jj, c in enumerate(cent)]; j = int(np.argmin(d))
        if d[j] <= 1.0 or d[j] <= ATTR + math.sqrt(cent[j][2] / math.pi):
            excl.add(f'{cent[j][0]}:{cent[j][1]}'); continue
    if not cent or math.isnan(x[0]):
        unattr.append((k, i, x)); continue
    d = [math.hypot(x[0] - c[0], x[1] - c[1]) for c in cent]
    j = int(np.argmin(d))
    if d[j] <= (12.0 if k == 'GROUND_BAY' else ATTR) + math.sqrt(cent[j][2] / math.pi):
        excl.add(f'{cent[j][0]}:{cent[j][1]}')
    elif d[j] <= 40.0:
        excl.add(f'{cent[j][0]}:{cent[j][1]}')
    else:
        unattr.append((k, i, x))
print(json.dumps(dict(key=key, new_hits=len(new), new=[(k, i, [round(v, 1) for v in x]) for k, i, x in new][:30], exclude=','.join(sorted(excl)),
                      unattributed=[(k, i) for k, i, _ in unattr][:20])))
