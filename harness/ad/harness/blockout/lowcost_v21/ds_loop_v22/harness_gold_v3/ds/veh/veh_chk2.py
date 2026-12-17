#!/usr/bin/env python
"""FURN veh_chk2.py LABEL KEY SCENE (class 'vehicles wrong / stacked', 3919 f000) -> one JSON line.  Static AND per-frame (dynamic) vehicles.
  VV_PEN    vehicle pairs whose boxes interpenetrate in some frame (gold FINAL121_v2 m_veh_interpen.detect, volume fraction > 0.05; articulated
            tractor+trailer / bendy-bus allowances as gold) -- counted per pair
  VV_TIPPED gold m_veh_interpen tipped boxes (> 15 deg from the scene's median vehicle up axis)
  VV_STACK  pairs whose footprints overlap > 0.3 m2 in some frame and the upper box bottom >= lower bottom + 0.8 * lower height (one car on another)
  GENERIC   vehicles drawn with no parametric subtype template (gold sv_vehtmpl.is_generic: vehicle_tmpl missing / 'vehicle' / 'box' / no parts)
            = the 'flat box with a grey box on top' glyph
  NOT_V4    vehicles not drawn with gold's v4 template (vehicle_tmpl.version != vehicle_tmpl_v4_v23c, or no vehicle_tmpl at all) = old box /
            older template versions (e.g. 3461 f000 'ancient cars'); target 0
  COLOR_BAD vehicles whose body colour is not explicit / is white-grey (REV-2f 14964 / 3919 / 5614: white bodies with the colour on the roof):
            the v4 'body' part (else the largest part that is not cargo / glass / wheel ...) has no rgb, or an unsaturated light rgb (max-min < 0.15 and min > 0.6), or a smaller
            part above it carries a saturated colour while the body does not
  TMPL_DIM  vehicles whose template's size window (gold replace_vehicles_v4.SIZE_WIN, Waymo +WAYMO_TOL) does not contain the GT box (L, W, H)
            e.g. a 5.5 x 2.2 x 2.1 m pickup drawn as a car; vehicles with no template are counted in GENERIC only
  RIDER_GLYPH rider entities (rider_vehicle / cyclist / motorcyclist) drawn with the person-only glyph (no wheel part) = 'pedestrian
            walking in the bike lane' (e.g. 4292 f059); gold f16_more.rider_fix target
  RIDER_MISS two-wheelers whose GT says ridden (Waymo cyclist / nuScenes cycle.with_rider) but drawn without a rider (gold C5 det_rider.scan)
Riders / two-wheelers excluded from STACK/PEN pairs as in gold."""
import os
import json, sys, re, collections
import numpy as np
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules'))
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/sv_v25'))
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/vehicle_tmpl'))
import m_veh_interpen as VI
import replace_vehicles_v4 as RV
try:
    import sv_vehtmpl as SVT
except Exception:
    SVT = None
from shapely.geometry import Polygon
lab, key, path = sys.argv[1:4]; S = json.load(open(path))
VEH = re.compile(r'^(car|truck|bus|van|trailer|vehicle|pickup|suv|construction_vehicle|emergency_vehicle|other_vehicle)$', re.I)
way = key.startswith('waymo')
vi = VI.detect(S)
pen = [h for h in vi if h['kind'] == 'veh_interpen']; tip = [h for h in vi if h['kind'] == 'veh_tipped']
def fp(b):
    c = np.asarray(b['center'], float); s = np.abs(np.asarray(b['size'], float)); R = np.asarray(b.get('R', np.eye(3)), float)
    C = np.array([[a, d, z] for a, d in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)) for z in (-.5, .5)]) * s @ R.T + c
    return Polygon(C[:4, :2]).convex_hull, float(C[:, 2].min()), float(C[:, 2].max())
V = [o for o in S['objects'] if VEH.match(str(o.get('category', '')).strip()) and o.get('boxes')]
byf = collections.defaultdict(list)
for o in V:
    for b in o['boxes']:
        byf[b.get('frame', -1)].append((o['id'], b))
stat = byf.pop(-1, [])
stack = {}
for f, L in list(byf.items()) + [(-1, [])]:
    L = L + stat
    G = [(i, *fp(b)) for i, b in L]
    for x in range(len(G)):
        for y in range(x + 1, len(G)):
            a, b = G[x], G[y]
            if a[0] == b[0] or not a[1].intersects(b[1]):
                continue
            A = a[1].intersection(b[1]).area
            lo, hi = (a, b) if a[2] <= b[2] else (b, a)
            if A > 0.3 and hi[2] >= lo[2] + 0.8 * (lo[3] - lo[2]):
                stack.setdefault(tuple(sorted((a[0], b[0]))), (f, round(A, 2)))
gen = []; dim = []; nv4 = []; colb = []; vers = collections.Counter()
for o in V:
    t = (o.get('vehicle_tmpl') or {}).get('template'); ver = (o.get('vehicle_tmpl') or {}).get('version'); vers[ver] += 1
    if ver != 'vehicle_tmpl_v4_v23c':
        nv4.append([o['id'], o.get('category'), ver])
    P_ = o.get('lparts') or o.get('parts') or []
    if P_:
        vol = lambda p: float(np.prod(np.abs(np.asarray(p['size'], float))))
        NB = ('cargo', 'glass', 'tyre', 'wheel', 'tray', 'window', 'rail', 'light', 'tank', 'deck')
        body = [p for p in P_ if str(p.get('role', '')) == 'body'] or [max([p for p in P_ if not any(w in str(p.get('role', '')) for w in NB)] or P_, key=vol)]
        b0 = body[0]; rgb = b0.get('rgb')
        sat = lambda c: c is not None and (max(c) - min(c)) >= 0.15
        bad = rgb is None or (not sat(rgb) and min(rgb) > 0.6)
        if not bad and not sat(rgb):
            zb = float(b0['center'][2]); bad = any(sat(p.get('rgb')) and float(p['center'][2]) > zb and vol(p) < vol(b0) for p in P_)
        if bad:
            colb.append([o['id'], b0.get('role'), rgb])
    is_gen = SVT.is_generic(o) if SVT is not None else (t in (None, 'vehicle', 'box'))
    if is_gen:
        gen.append([o['id'], o.get('category'), t]); continue
    sz = np.median(np.abs(np.asarray([b['size'] for b in o['boxes']], float)), 0)
    if t in RV.SIZE_WIN and not (RV.size_ok_tol(t, sz, RV.WAYMO_TOL) if way else RV.size_ok(t, sz)):
        dim.append([o['id'], t, [round(float(v), 2) for v in sz]])
RG = [o['id'] for o in S['objects'] if str(o.get('category', '')).lower() in ('rider_vehicle', 'cyclist', 'motorcyclist') and o.get('lparts')
      and not any(str(p.get('role', '')) == 'wheel' for p in o['lparts'])]
try:
    sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/code/C5'))
    import det_rider as DR
    rm = DR.scan(key, path)['n_miss']
except Exception as e:
    rm = None
tm = collections.Counter((o.get('vehicle_tmpl') or {}).get('template') for o in V)
print(json.dumps(dict(label=lab, key=key, n_veh=len(V), VV_PEN=len(pen), VV_TIPPED=len(tip), VV_STACK=len(stack), GENERIC=len(gen), NOT_V4=len(nv4), COLOR_BAD=len(colb), RIDER_GLYPH=len(RG), RIDER_MISS=rm, rg=RG[:6], colb=colb[:6], TMPL_DIM=len(dim), versions=dict(vers), nv4=nv4[:8],
                      templates=dict(tm), pen=[[h['a'], h['b'], h['maxfrac']] for h in pen][:8], stack=[list(k) + list(v) for k, v in stack.items()][:8],
                      gen=gen[:8], dim=dim[:8])))
