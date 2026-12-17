#!/usr/bin/env python
"""m_road_clear (GR3; generic, no scene ids).  Class OOB_ROAD: a standing non-road object (fence / guardrail / railing / wall /
building corner / rack ...) whose low part lies inside the drivable surface.  The official map drivable often runs under thin roadside
objects (guardrails on the verge, median railings, construction fences), so the rebuilt road covers their feet.

Fix (geometry, not a check change): the drivable ground caps (road / parking / crosswalk / marking ...) are cut around the plan footprint
of every standing low primitive of such objects, with a small clearance CLEAR; the cut-out is refilled by a kerb plinth ('curb' cap, the
road surface + PLINTH_UP) so there is no hole.  What counts as "standing low primitive" is the OOB_ROAD rule of check_all
(non ROAD_OK, non mobile, non vegetation; bottom < 2.5 m above ground), restricted further to primitives whose bottom is within STAND of
the ground (an overhang -- canopy roof, beam, crane tie -- is not standing on the road, the road under it is kept).
  python m_road_clear.py --in scene.json --out OUTDIR
"""
import os
# G13-ports: DS port of gold GR3 m_road_clear.py (scene geometry only; no data inputs)
# ---- G13-ports DS header: generator boundary (audit hook, empty PATCH_DIR, gold zone raster off) + DS helper paths
if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import sys as _g13_sys, os as _g13_os
for _p in ((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'), (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g13/mods')):
    if _p not in _g13_sys.path:
        _g13_sys.path.insert(1, _p)

import argparse, json, math, os, sys, time
import numpy as np
import shapely
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union

GC_DIR = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks')
sys.path.insert(0, GC_DIR)
import gclib as G
import m_ground_rebuild_ds as RB   # G13: DS port of the same GR1 v14 helpers (tile / zfun_orig / polys)      # tile / zfun_orig / convex_pieces / polys (same triangulation rules as the rebuild)

OVERHEAD = ('canopy', 'roof', 'awning', 'beam', 'crane', 'bridge', 'overpass', 'gantry', 'skyway')   # spans over the road, does not stand on it
VEG = {"tree", "palm tree", "palm", "vegetation", "shrub", "hedge", "bush"}
CLEAR = float(os.environ.get('RC_CLEAR', '0.15')); STAND = 2.5; LOW = 2.5; PLINTH_UP = 0.05; AMIN = 0.02; CELL = 8.0; ISLAND = 4.0; GAP = 0.3; GRID = 1e-3


def poly3(o):
    p = o.get('poly')
    return np.asarray(json.loads(p) if isinstance(p, str) else p, float)


def standing_footprints(s, R):
    out = []; ids = []
    for o in s['objects']:
        if G.is_flat_poly(o):
            continue
        c = G.cat(o)
        if c in G.MOBILE or c in G.ROAD_OK or c in VEG or any(t in c for t in OVERHEAD):
            continue
        pr = G.prims_of(o)
        fps = []
        for p in pr:
            z0, z1 = G.prim_zrange(p)
            fp = G.footprint(p)
            if fp.is_empty or fp.area < 1e-4:
                continue
            gz = R.ground_z(np.array(fp.centroid.coords)[:, :2])[0]
            if not np.isfinite(gz):
                gz = np.nanmedian(R.ground_z(np.asarray(fp.exterior.coords)[:, :2])) if hasattr(fp, 'exterior') else np.nan
            if not np.isfinite(gz) or z0 - gz > LOW or z0 - gz > STAND:
                continue
            fps.append(fp.buffer(0))
        if fps:
            out.append(unary_union(fps)); ids.append(o.get('id'))
    return out, ids


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
    a, _unk = ap.parse_known_args(); t0 = time.time()
    s = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True)
    log = dict(module='m_road_clear', clear=CLEAR, stand=STAND)
    R = G.Raster(s)
    drive = [i for i, o in enumerate(s['objects']) if o.get('kind') == 'stuff' and o.get('poly') and not o.get('height')
             and G.cat(o) in G.DRIVE_CATS]
    dpolys = {}
    for i in drive:
        P = poly3(s['objects'][i])
        if P.ndim == 2 and len(P) >= 3:
            dpolys[i] = Polygon(P[:, :2]).buffer(0)
    dunion = unary_union(list(dpolys.values())) if dpolys else Polygon()
    fps, ids = standing_footprints(s, R)
    sel = [(f, i) for f, i in zip(fps, ids) if f.buffer(CLEAR + 0.3).intersects(dunion)]
    log['objects_cut'] = [i for _, i in sel][:200]; log['n_objects_cut'] = len(sel)
    if not sel:
        json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_road_clear_log.json', 'w'), indent=1)
        print(json.dumps(log)); return
    U = unary_union([f for f, _ in sel]).buffer(CLEAR, quad_segs=4)
    # drivable slivers the cut would leave (between posts, behind a rail; < ISLAND m2, touching the cut) become plinth too: no road islands
    rest_all = dunion.difference(U)
    isl = [p for p in RB.polys(rest_all, 0) if p.area < ISLAND and p.intersects(U.buffer(0.02))]
    if isl:
        U = unary_union([U] + [p.buffer(0.01) for p in isl]); log["islands_absorbed"] = len(isl)
    shapely.prepare(U)
    rem_road = []; replace = {}; n_cut = 0
    for i, g in dpolys.items():
        if not g.intersects(U):
            continue
        o = s['objects'][i]; P = poly3(o); cat = G.cat(o)
        rest = g.difference(U)
        removed = g.intersection(U)
        if removed.area < 1e-5:
            continue
        zf = RB.zfun_orig(P); n_cut += 1
        if cat in ('road', 'drivable_area', 'lane', 'parking', 'carpark'):
            rem_road.append((removed, zf))
        rings = RB.tile(unary_union(RB.polys(rest, AMIN)), zf, cell=CELL) if not rest.is_empty else []
        reps = []
        for j, r in enumerate(rings):
            q = dict(o); q['id'] = f"{o['id']}~rc{j}"; q['poly'] = r; reps.append(q)
        replace[i] = reps
    # kerb plinth under the cut-outs: top = the road surface it replaces + PLINTH_UP
    fill = unary_union([r for r, _ in rem_road]) if rem_road else Polygon()
    if rem_road:   # + the uncovered gap the rebuild left between the road and a building / wall it was cut around (D44 ring hole)
        keepg = [Polygon(poly3(o)[:, :2]).buffer(0) for i, o in enumerate(s['objects']) if i not in replace and o.get('kind') == 'stuff'
                 and o.get('poly') and not o.get('height') and len(poly3(o)) >= 3]
        keepg += [Polygon(np.asarray(q['poly'])[:, :2]).buffer(0) for reps in replace.values() for q in reps]
        gap = U.intersection(dunion.buffer(GAP)).difference(unary_union(keepg + [fill]))
        gap = unary_union(RB.polys(gap, AMIN)) if not gap.is_empty else gap
        if not gap.is_empty:
            log['gap_fill_m2'] = round(gap.area, 2); fill = unary_union([fill, gap.buffer(GRID)])
    fill = unary_union(RB.polys(fill, AMIN)) if not fill.is_empty else fill
    def zfill(xy):
        xy = np.atleast_2d(xy); z = np.full(len(xy), -np.inf)
        for r, zf in rem_road:
            m = shapely.contains_xy(r.buffer(0.02), xy[:, 0], xy[:, 1])
            if m.any():
                z[m] = np.maximum(z[m], zf(xy[m]))
        bad = ~np.isfinite(z)
        if bad.any():   # vertex just outside every removed part (rounding): nearest removed part's surface
            for k in np.flatnonzero(bad):
                d = [r.distance(Point(xy[k])) for r, _ in rem_road]; j = int(np.argmin(d))
                z[k] = rem_road[j][1](xy[k:k + 1])[0]
        return z + PLINTH_UP
    newo = []
    for j, r in enumerate(RB.tile(fill, zfill, cell=CELL) if not fill.is_empty else []):
        newo.append(dict(id=f'gr3_rcfill_{j:05d}', category='curb', kind='stuff', poly=r, thickness=0.3,
                         provenance=dict(module='m_road_clear', note=f'kerb plinth under a standing object inside the map drivable (cut {CLEAR} m clearance)')))
    objs = []
    for i, o in enumerate(s['objects']):
        if i in replace:
            objs += replace[i]
        else:
            objs.append(o)
    s['objects'] = objs + newo
    log.update(drive_caps_cut=n_cut, plinth_pieces=len(newo), plinth_m2=round(fill.area, 2) if not fill.is_empty else 0.0, secs=round(time.time() - t0, 1))
    json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_road_clear_log.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k != 'objects_cut'}))


if __name__ == '__main__':
    main()
