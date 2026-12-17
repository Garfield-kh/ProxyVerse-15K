

import argparse, json, os, sys
import numpy as np
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix'))
import f16_ground as FG
import f16_post as FP
G = FG.G
ap = argparse.ArgumentParser(); ap.add_argument('--key'); ap.add_argument('--scene', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--fl', type=float, default=2.0); ap.add_argument('--skip', default=''); a = ap.parse_args()
S = json.load(open(a.scene)); L = dict(thin=[], emptied=[], needle=[], float=[])
BT = ('building', 'house', 'facade', 'wall')
def bldlike(o): return any(t in FG.cat(o) for t in BT) and not G.is_flat_poly(o) and 'poly' not in o
R = G.Raster(S, res=0.5); SUP = FG.Support(S)
def part_gap(p):
    Sm, z0 = FP.bottom_samples(p); gz = R.ground_z(Sm[:, :2])
    if np.isfinite(gz).any(): return z0 - float(np.nanmax(gz))
    gn = FP.nearest_ground(R, G.footprint(p)); return None if gn is None else z0 - gn
def floating(p):
    g = part_gap(p); return g is None or g > a.fl
had = {o['id'] for o in S['objects'] if o.get('parts')}
from shapely.geometry import LineString as _LS7c, Point as _PT7c
_cm7c = np.array([np.asarray(f_['c2w'], float)[:3, 3] for f_ in S.get('frames', []) if 'c2w' in f_])
_CL7c = _LS7c(_cm7c[:, :2]) if len(_cm7c) >= 2 else (_PT7c(_cm7c[0, :2]) if len(_cm7c) else None)
K_RANGE = 50.0; L['k_far_kept'] = []; L['needle_far_kept'] = []
def _far7c(prims):
    if _CL7c is None: return False
    from shapely.ops import unary_union as _u7c
    return _u7c([G.footprint(q).buffer(0) for q in prims]).distance(_CL7c) > K_RANGE
n_thin = 0
if 'K' not in a.skip:
    sub = []; back = {}
    for o in S['objects']:
        if not bldlike(o) or not o.get('parts') or FP.measured_entity(o): continue
        pp = [p for p in o['parts'] if 'center' in p and 'size' in p]; gp = [G.prims_of(dict(parts=[p]), static_only=False)[0] for p in pp]
        n = len(pp); par = list(range(n))
        def f(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        if 1 < n <= 300:
            BB = np.array([np.r_[G.prim_vertices(q, 8).min(0), G.prim_vertices(q, 8).max(0)] for q in gp])
            for i in range(n):
                for j in range(i + 1, n):
                    if f(i) != f(j) and np.all((BB[j, :3] <= BB[i, 3:] + 0.05) & (BB[j, 3:] >= BB[i, :3] - 0.05)) and G.contact(gp[i], gp[j], 0.05): par[f(i)] = f(j)
        cm = {}
        for i in range(n): cm.setdefault(f(i), []).append(i)
        fp = []
        for c in cm.values():
            gs = [part_gap(gp[i]) for i in c]
            if not all(g is None or g > a.fl for g in gs): continue
            others = [gp[j] for j in range(n) if j not in c]; held = False
            for i in c:
                Sm, z0 = FP.bottom_samples(gp[i]); X = Sm[:, :2]
                st = SUP.solid_top(X, z0, {o['id']})
                if np.isfinite(st).any() and z0 - np.nanmax(st) <= a.fl: held = True; break
                for q in others:
                    lo_, hi_ = G.prim_zrange(q)
                    if hi_ > z0 + 0.05 or hi_ < z0 - a.fl: continue
                    if G.inside(q, np.c_[X, np.full(len(X), hi_ - 0.02)], 0.0).any(): held = True; break
                if held: break
            if not held:
                if _far7c([gp[i] for i in c]): L['k_far_kept'].append(dict(id=o['id'], parts=len(c)))
                else: fp += [pp[i] for i in c]
        if not fp: continue
        q = {k: v for k, v in o.items() if k != 'parts'}; q['parts'] = list(fp); sub.append(q); back[o['id']] = (o, fp)
    T = dict(objects=sub); n_thin = FG.thin_sheets(T, L['thin'])
    keep = {q['id']: q for q in T['objects']}
    for oid, (o, fp) in back.items():
        kept = keep[oid]['parts'] if oid in keep else []
        gone = [p for p in fp if not any(p is k for k in kept)]
        if gone: o['parts'] = [p for p in o['parts'] if not any(p is g for g in gone)]
emp = [o['id'] for o in S['objects'] if o['id'] in had and not o.get('parts') and 'poly' not in o]
S['objects'] = [o for o in S['objects'] if o['id'] not in set(emp)]; L['emptied'] = emp
from shapely.ops import unary_union
nd = []
for o in S['objects']:
    if not bldlike(o) or FP.measured_entity(o): continue
    ps = G.prims_of(o, static_only=False)
    if not ps: continue
    U = unary_union([G.footprint(p).buffer(0) for p in ps]); H = max(G.prim_zrange(p)[1] for p in ps) - min(G.prim_zrange(p)[0] for p in ps)
    if U.area < 1.0 and H > 4.0 and all(floating(p) for p in ps):
        if _CL7c is not None and U.distance(_CL7c) > K_RANGE: L['needle_far_kept'].append(o['id'])
        else: nd.append(o['id'])
S['objects'] = [o for o in S['objects'] if o['id'] not in set(nd)]; L['needle'] = nd
STG = (__import__("os").environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
try:
    _d = np.load(f'{STG}/{a.key}/materials/points_static_sem.npz'); _cl = [str(c) for c in _d['seg_classes']]
    SP = _d['xyz'][np.isin(_d['sem'], [i for i, c in enumerate(_cl) if c in ('building', 'wall', 'fence')])].astype(float)
    _ALL = _d['xyz'][::4, :2].astype(float)
except Exception as e:
    SP = None; L['lidar_err'] = str(e)
from shapely import contains_xy
L['nolidar_removed'] = []; L['nolidar_far_kept'] = []; E_RANGE = 50.0; _ETREE = None; _ECL = None
if SP is not None and 'E' not in a.skip:
    SUP = FG.Support(S); R = G.Raster(S, res=0.5)
    for o in S['objects']:
        if not bldlike(o) or not o.get('parts') or FP.measured_entity(o): continue
        pp = [p for p in o['parts'] if 'center' in p and 'size' in p]; gp = [G.prims_of(dict(parts=[p]), static_only=False)[0] for p in pp]
        n = len(pp); par = list(range(n))
        def f(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        if 1 < n <= 300:
            BB = np.array([np.r_[G.prim_vertices(q, 8).min(0), G.prim_vertices(q, 8).max(0)] for q in gp])
            for i in range(n):
                for j in range(i + 1, n):
                    if f(i) != f(j) and np.all((BB[j, :3] <= BB[i, 3:] + 0.05) & (BB[j, 3:] >= BB[i, :3] - 0.05)) and G.contact(gp[i], gp[j], 0.05): par[f(i)] = f(j)
        cm = {}
        for i in range(n): cm.setdefault(f(i), []).append(i)
        drop = []
        for c in cm.values():
            gs = [part_gap(gp[i]) for i in c]
            if not all(g is None or g > a.fl for g in gs): continue
            others = [gp[j] for j in range(n) if j not in c]; held = False
            for i in c:
                Sm, z0 = FP.bottom_samples(gp[i]); X = Sm[:, :2]
                st = SUP.solid_top(X, z0, {o['id']})
                if np.isfinite(st).any() and z0 - np.nanmax(st) <= a.fl: held = True; break
                for q in others:
                    lo_, hi_ = G.prim_zrange(q)
                    if hi_ > z0 + 0.05 or hi_ < z0 - a.fl: continue
                    if G.inside(q, np.c_[X, np.full(len(X), hi_ - 0.02)], 0.0).any(): held = True; break
                if held: break
            if held: continue
            from shapely.ops import unary_union as _uu
            fpu = _uu([G.footprint(gp[i]).buffer(0) for i in c]).buffer(0.5)
            zb = min(G.prim_zrange(gp[i])[0] for i in c); gl = [g for g in gs if g is not None]
            zg = zb - (max(gl) if gl else 0.0)
            bx = fpu.bounds; m = (SP[:, 0] >= bx[0]) & (SP[:, 0] <= bx[2]) & (SP[:, 1] >= bx[1]) & (SP[:, 1] <= bx[3]) & (SP[:, 2] > zg + 0.5) & (SP[:, 2] < zb - 0.5)
            nin = int(contains_xy(fpu, SP[m, 0], SP[m, 1]).sum()) if m.any() else 0
            if nin < 15:
                if _ETREE is None:
                    from scipy.spatial import cKDTree as _KD
                    from shapely.geometry import LineString as _LS7b, Point as _PT7b
                    _ETREE = _KD(_ALL); _cm = np.array([np.asarray(f_['c2w'], float)[:3, 3] for f_ in S.get('frames', []) if 'c2w' in f_])
                    _ECL = _LS7b(_cm[:, :2]) if len(_cm) >= 2 else (_PT7b(_cm[0, :2]) if len(_cm) else None)
                fp0 = _uu([G.footprint(gp[i]).buffer(0) for i in c]); dcam = fp0.distance(_ECL) if _ECL is not None else 1e9
                cx_, cy_ = fp0.representative_point().coords[0]
                near_ = len(_ETREE.query_ball_point([cx_, cy_], 5.0 + (fp0.area ** 0.5) / 2)) > 0
                if dcam <= E_RANGE and near_: drop += c
                else: L['nolidar_far_kept'].append(dict(id=o['id'], parts=len(c), dist=round(float(dcam), 1), near=bool(near_), xy=[round(cx_, 1), round(cy_, 1)]))
        if drop:
            L['nolidar_removed'].append(dict(id=o['id'], parts=len(drop), of=n))
            dd = {id(pp[i]) for i in drop}; o['parts'] = [p for p in o['parts'] if id(p) not in dd]
    S['objects'] = [o for o in S['objects'] if not (o['id'] in had and not o.get('parts') and 'poly' not in o)]
from shapely.geometry import Polygon as _Pg, LineString as _Ls, Point as _Pt
from shapely.ops import unary_union as _uu7
_drv = []
for o in S['objects']:
    if G.is_flat_poly(o) and FG.cat(o) in G.DRIVE_CATS:
        _P = np.asarray(o['poly'], float)
        if _P.ndim == 2 and len(_P) >= 3:
            _g = _Pg(_P[:, :2]).buffer(0)
            if not _g.is_empty: _drv.append(_g)
_road = _uu7(_drv).buffer(0.3) if _drv else _Pg()
_cams = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S.get('frames', []) if 'c2w' in f])
_camz = _Ls(_cams[:, :2]).buffer(2.5) if len(_cams) >= 2 else (_Pt(_cams[0, :2]).buffer(2.5) if len(_cams) == 1 else _Pg())
L['v7'] = []; L['v7_info'] = dict(n_cams=len(_cams), road_m2=round(_road.area), camz_m2=round(_camz.area))
_orig_land = FP.land_comp
def _land_v7(o, comp, ps, gmin, gmax, rec):
    if 'poly' in o:
        _P = np.asarray(o['poly'], float); fp = _Pg(_P[:, :2]).buffer(0)
    else:
        parts = o.get('parts')
        tg = [parts[i] for i in comp] if parts else (o.get('boxes') or [])[:1]
        fp = _uu7([G.footprint(G.prims_of(dict(parts=[p]), static_only=False)[0] if parts else dict(shape='box', c=np.asarray(p['center'], float), s=np.abs(np.asarray(p['size'], float)), R=np.asarray(p.get('R', np.eye(3)), float))).buffer(0) for p in tg])
    ar = fp.intersection(_road).area; ac = fp.intersection(_camz).area
    if ar <= 0.01 and ac <= 0.01:
        return _orig_land(o, comp, ps, gmin, gmax, rec)
    rec['v7_from'] = rec.get('action'); rec['action'] = 'v7_removed'; rec['v7_road_m2'] = round(ar, 2); rec['v7_cam_m2'] = round(ac, 2)
    if 'poly' in o or not o.get('parts'):
        o['_f16_rm'] = True; how = 'entity'
    else:
        o.setdefault('_f16_drop', []).extend(comp); how = 'parts'
    L['v7'].append(dict(id=o['id'], category=FG.cat(o), parts=len(comp), how=how, road_m2=round(ar, 2), cam_m2=round(ac, 2), fp_m2=round(fp.area, 1), xy=rec.get('xy'), z=rec.get('bottom_z'), from_action=rec['v7_from']))
FP.land_comp = _land_v7
rm_e, rm_p, landed = FP.float_fix(S, L['float']) if 'C' not in a.skip else (set(), [], [])
FP.land_comp = _orig_land
_v7ids = {r['id'] for r in L['v7']}
_emp7 = [o['id'] for o in S['objects'] if o['id'] in _v7ids and not o.get('parts') and 'poly' not in o]
S['objects'] = [o for o in S['objects'] if o['id'] not in set(_emp7)]; L['v7_emptied'] = _emp7
from collections import Counter
summ = dict(nolidar_removed_comps=sum(1 for _ in L['nolidar_removed']), thin=n_thin, emptied_removed=len(emp), needle_removed=len(nd), float_actions=dict(Counter(x['action'] for x in L['float'])),
            landed=len(set(landed) - {r['id'] for r in L['v7']}), removed_parts=sum(len(p) for _, p in rm_p), v7_removed=len(L['v7']), v7_emptied=len(_emp7), nolidar_far_kept=len(L['nolidar_far_kept']), k_far_kept=len(L['k_far_kept']), needle_far_kept=len(L['needle_far_kept']))
os.makedirs(a.out, exist_ok=True); json.dump(S, open(f'{a.out}/scene.json.tmp', 'w')); os.replace(f'{a.out}/scene.json.tmp', f'{a.out}/scene.json')
json.dump(dict(key=a.key, summary=summ, log=L), open(f'{a.out}/tbf_report.json', 'w'), default=str)
print(a.key, json.dumps(summ), flush=True)
