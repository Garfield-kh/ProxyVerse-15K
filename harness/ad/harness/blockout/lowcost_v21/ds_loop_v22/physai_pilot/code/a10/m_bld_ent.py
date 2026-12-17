#!/usr/bin/env python
"""m_bld_ent (physai; rule: no fragments in the blockout, every element is a templated entity). Replaces m_bld_block whose closing made one-height amoebas (n59388 err_c 0.139->0.258: gaps between houses filled, p50 height 7->12.5).
Every building atom (part / poly) -> merged agglomeratively into rotated-rectangle entities:
  merge a,b when footprints within GAP (1.5 m = BLD_BLOCK2's gap), tops differ <= max(DH_M, DH_R*top), and union area / min rotated rect area >= FILL (gold entity p25, printed in fill_gold.json), rect hits no forbidden area (road+0.5, ego corridor 2.5, vehicle/person boxes = same set as m_bld_block).
  No closing: nothing grows beyond the rectangle of measured atoms.  Height = area-weighted median top, z = lowest foot.
  Left-over atoms < SMALL (25 m2, scene_metrics) with < NPTS (30) non-ground LiDAR points within 0.5 m are dropped (nothing was measured there); with evidence kept as a small rect.
  Rect hits forbidden -> the atom keeps its own polygon, never clipped (n59388 diag: BLD_BLOCK / clip deleted thin near-road atoms: err_c 0.139->0.25; no clip 0.1399).  All thresholds fixed before the test.
m_bld_ent.py --key K --in S --out DIR"""
import argparse, json, os, sys
import numpy as np
from shapely.geometry import Polygon, LineString, box, MultiPoint
from shapely.ops import unary_union
from shapely import contains_xy
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); sys.path.insert(0, PP + '/code/gate9b'); import scene_metrics as SM
ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--gap', type=float, default=1.5); ap.add_argument('--fill', type=float, default=0.9); ap.add_argument('--no_drop', action='store_true'); ap.add_argument('--clip', action='store_true'); ap.add_argument('--minh', type=float, default=2.0); ap.add_argument('--dh_m', type=float, default=1.5); ap.add_argument('--dh_r', type=float, default=0.15); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
DH_M, DH_R, NPTS = a.dh_m, a.dh_r, 30
S = json.load(open(a.inp)); O = S['objects']
def part_z(p):
    c = np.array(p['center'], float); h = np.abs(np.array(p['size'], float)) / 2; R = np.array(p.get('R', np.eye(3)), float)
    zs = [(c + R @ (h * np.array([x, y, z])))[2] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]; return min(zs), max(zs)
A = []; src = set()
for i, o in enumerate(O):
    if str(o.get('category')) not in SM.BLD: continue
    if len(o.get('poly') or []) >= 3:
        z0 = float(np.min(np.array(o['poly'], float)[:, 2])); g = SM._poly(o)
        for q in getattr(g, 'geoms', [g]):
            if q.area > 0: A.append(dict(g=q, z0=z0, z1=z0 + float(o.get('height') or 0), ids=[str(o.get('id'))]))
        src.add(i); continue
    ok = False
    for p in o.get('parts') or o.get('boxes') or []:
        if 'center' not in p or 'size' not in p: continue
        g = SM._prim_fp(p, o)
        if g is None or g.area <= 0: continue
        z0, z1 = part_z(p); A.append(dict(g=g, z0=z0, z1=z1, ids=[str(o.get('id'))])); ok = True
    if ok: src.add(i)
road = SM.road_poly(S).buffer(0.5)
cams = np.array([np.array(c['c2w'])[:3, 3] for c in (S.get('cameras') or S.get('frames') or []) if 'c2w' in c], float); corr = LineString(cams[:, :2]).buffer(2.5)
dyn = []
for o in O:
    c = str(o.get('category') or '')
    if c in SM.BLD or o.get('kind') == 'stuff': continue
    if any(x in c for x in ('car', 'truck', 'bus', 'vehicle', 'person', 'pedestrian', 'rider', 'van')):
        for b in (o.get('boxes') or [])[:50]:
            if 'center' in b and 'size' in b: dyn.append(box(b['center'][0] - b['size'][0] / 2, b['center'][1] - b['size'][1] / 2, b['center'][0] + b['size'][0] / 2, b['center'][1] + b['size'][1] / 2))
forb = unary_union([road, corr] + dyn)
def rect(g): return g.minimum_rotated_rectangle
def top(c): 
    w = np.array([x['a'] for x in c['m']]); t = np.array([x['t'] for x in c['m']]); o_ = np.argsort(t); return float(t[o_][np.searchsorted(np.cumsum(w[o_]), w.sum() / 2)])
C = [dict(g=x['g'], m=[dict(a=x['g'].area, t=x['z1'])], z0=x['z0'], ids=x['ids']) for x in A]
rep = dict(atoms=len(C), merges=0, dropped_small=0, kept_small=0, kept_forb=0)
changed = True
while changed:
    changed = False; C.sort(key=lambda c: c['g'].area); i = 0
    while i < len(C):
        ci = C[i]; best = None; ti = top(ci)
        for j, cj in enumerate(C):
            if j == i or ci['g'].distance(cj['g']) > a.gap: continue
            tj = top(cj)
            if abs(ti - tj) > max(DH_M, DH_R * max(ti - ci['z0'], tj - cj['z0'])): continue
            U = ci['g'].union(cj['g']); r = rect(U)
            if r.area <= 0 or U.area / r.area < a.fill or r.intersects(forb): continue
            f = U.area / r.area
            if best is None or f > best[0]: best = (f, j, U)
        if best:
            f, j, U = best; cj = C[j]; n = dict(g=U, m=ci['m'] + cj['m'], z0=min(ci['z0'], cj['z0']), ids=ci['ids'] + cj['ids']); C = [c for k, c in enumerate(C) if k not in (i, j)] + [n]; rep['merges'] += 1; changed = True; break
        i += 1
z = np.load(f'{PP}/a6/pts/{a.key}.npz'); XB = z['X'][~np.isin(z['L'], (0, 1, 9, 10))].astype(np.float64)
new = []
for k, c in enumerate(C):
    g = c['g']; r = rect(g); t1 = top(c)
    if r.area < SM.SMALL:
        n = int(contains_xy(r.buffer(0.5), XB[:, 0], XB[:, 1]).sum()) if len(XB) else 0
        if n < NPTS and not a.no_drop: rep['dropped_small'] += 1; continue
        rep['kept_small'] += 1
    if r.intersects(forb):
        rep['kept_forb'] += 1; pg = g.difference(forb) if a.clip else g; pg = max(getattr(pg, 'geoms', [pg]), key=lambda x: x.area)
        if pg.is_empty or (pg.area < 1 and a.clip): rep['tiny_forb'] = rep.get('tiny_forb', 0) + 1; continue
        ext = Polygon(pg.exterior)
    else:
        ext = r
    if ext.geom_type != 'Polygon' or ext.is_empty or (t1 - c['z0'] < a.minh and r.area < SM.SMALL): rep['low'] = rep.get('low', 0) + 1; continue
    new.append(dict(id=f'bld_ent_{k:03d}', category='building', kind='stuff', poly=[[float(x), float(y), c['z0']] for x, y in list(ext.exterior.coords)[:-1]], height=t1 - c['z0'], thickness=0.1,
                    provenance=dict(geometry='m_bld_ent rotated rect of measured atoms', members=sorted(set(c['ids'])), n_atoms=len(c['m']))))
# entities sharing a source object stay one object (thin panels of a building keep belonging to it; w7/entity count must not rise): parts = one box per rect
par = list(range(len(new)))
def fnd(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
own = {}
for i_, e in enumerate(new):
    for m in e['provenance']['members']:
        if m in own: par[fnd(i_)] = fnd(own[m])
        else: own[m] = i_
grp = {}
for i_ in range(len(new)): grp.setdefault(fnd(i_), []).append(new[i_])
def _bx(ps):
    C_ = []
    for p in ps:
        c = np.array(p['center']); h = np.array(p['size']) / 2; R = np.array(p['R'])
        C_ += [c + R @ (h * np.array([x, y, z])) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    C_ = np.array(C_); lo, hi = C_.min(0), C_.max(0); return dict(frame=-1, center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), R=np.eye(3).tolist())
out = []
for k_, es in enumerate(grp.values()):
    if len(es) == 1: out.append(es[0]); continue
    parts = []
    for e in es:
        pg = Polygon(np.array(e['poly'])[:, :2]); r = pg.minimum_rotated_rectangle; xy = np.array(r.exterior.coords)[:4]; u = xy[1] - xy[0]; v = xy[2] - xy[1]; lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        if lu < 1e-6 or lv < 1e-6: continue
        ux = u / lu; R = [[float(ux[0]), float(-ux[1]), 0.0], [float(ux[1]), float(ux[0]), 0.0], [0.0, 0.0, 1.0]]; c_ = xy.mean(0); z0 = e['poly'][0][2]
        parts.append(dict(shape='box', center=[float(c_[0]), float(c_[1]), z0 + e['height'] / 2], size=[float(lu), float(lv), float(e['height'])], R=R, role='body'))
    if not parts: continue
    Z = [p['center'][2] for p in parts]; out.append(dict(id=f'bld_ent_g{k_:03d}', category='building', kind='stuff', parts=parts, boxes=[_bx(parts)], provenance=dict(geometry='m_bld_ent', members=sorted({m for e in es for m in e['provenance']['members']})[:40], n_rect=len(parts))))
rep['entities'] = len(out)
S['objects'] = [o for i, o in enumerate(O) if i not in src] + out
json.dump(S, open(a.out + '/scene.json', 'w')); B0, _ = SM.metrics(json.load(open(a.inp))); B1, _ = SM.metrics(S); print(dict(module='m_bld_ent', **rep, before=B0, after=B1))
