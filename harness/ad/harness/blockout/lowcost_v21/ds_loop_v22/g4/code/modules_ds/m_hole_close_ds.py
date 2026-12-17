#!/usr/bin/env python
"""m_hole_close (GR3; generic, no scene ids).  Class D44 GROUND_HOLE on the rebuilt ground: an enclosed pocket of the ground
union (ground + building footprints + overlays, the D44 rule's own union) that nothing covers -- e.g. the rebuild cut the road under an
entity it took for a wall / building that the hole rule does not count (overhead parapet, garage), or a thin gap left between a cut road
and a footprint.

Fix: every such pocket (>= AMIN m2) that touches a rebuilt piece is filled with one cap per pocket, cut into convex pieces: category
road when the pocket is surrounded mostly by drivable caps (the road continues under it), else curb (kerb plinth; never terrain, D77).
Vertex z = the surface of the nearest surrounding cap (renderer triangulation) at the nearest point, + UP for curb.
  python m_hole_close.py --in scene.json --out OUTDIR
"""
import os
# G13-ports: DS port of gold GR3 m_hole_close.py (scene geometry only; no data inputs)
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

import argparse, json, os, sys, time
import numpy as np
import shapely
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union, nearest_points
M = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, M)
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks'))
import m_ground_edge as E
import m_ground_rebuild_ds as RB   # G13: DS port of the same GR1 v14 helpers (tile / zfun_orig / polys)

AMIN = 0.05; UP = 0.03; NB = 0.3; FLAT_RISE = 0.5
DRIVE = {"road", "crosswalk", "marking", "drivable_area", "lane", "parking", "carpark", "ped_crossing"}


def poly3(o):
    p = o.get('poly')
    return np.asarray(json.loads(p) if isinstance(p, str) else p, float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
    a, _unk = ap.parse_known_args(); t0 = time.time()
    s = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True); log = dict(module='m_hole_close', holes=[])
    U = E.ground_union(s); B = E.bld_union(s); GB = E.ground_bld(U, B); OV = E.overlay_union(s)
    flat = [(i, o) for i, o in enumerate(s['objects']) if o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and len(poly3(o)) >= 3]
    geo = [Polygon(poly3(o)[:, :2]).buffer(0) for _, o in flat]
    tree = shapely.STRtree(geo)
    pockets = []
    for g in E._polys(GB):
        for r in g.interiors:
            h = Polygon(r)
            un = h.difference(B) if B is not None else h
            if OV is not None:
                un = un.difference(OV)
            pockets += [p for p in RB.polys(un, AMIN)]
    new = []; n = 0
    for p in pockets:
        nb = [j for j in tree.query(p.buffer(NB)) if geo[j].distance(p) < NB]
        if not nb or not any(str(flat[j][1].get('id', '')).startswith(('gr1_', 'gr3_')) or '~' in str(flat[j][1].get('id', '')) for j in nb):
            continue                                                  # untouched old ground: not this module's business
        ring = p.buffer(NB)
        wd = sum(geo[j].intersection(ring).area for j in nb if str(flat[j][1].get('category', '')).lower() in DRIVE)
        wa = sum(geo[j].intersection(ring).area for j in nb)
        cat = 'road' if wa > 0 and wd / wa >= 0.5 else 'curb'
        cand = [j for j in nb if cat != 'road' or str(flat[j][1].get('category', '')).lower() in DRIVE]
        zfs = {j: RB.zfun_orig(poly3(flat[j][1])) for j in cand}

        def zf(xy):
            xy = np.atleast_2d(xy); out = np.zeros(len(xy))
            for k, (x, y) in enumerate(xy):
                q = Point(x, y); j = min(cand, key=lambda j: geo[j].distance(q))
                pn = nearest_points(geo[j], q)[0]
                out[k] = float(zfs[j](np.array([[pn.x, pn.y]]))[0])
            return out + (UP if cat == 'curb' else 0.0)
        rings = RB.tile(p.buffer(RB.GRID, join_style='mitre'), zf, cell=8.0)
        allz = np.array([v[2] for r in rings for v in r]) if rings else np.zeros(0)
        if len(allz) and np.ptp(allz) > FLAT_RISE:                   # neighbours at very different levels (step / wall foot): one level
            zc = float(np.median(allz))                               # (no steep plate, D46)
            rings = [[[v[0], v[1], zc] for v in r] for r in rings]
        for r in rings:
            new.append(dict(id=f'gr3_hole_{n:05d}', category=cat, kind='stuff', poly=r, thickness=0.15 if cat == 'road' else 0.3,
                            provenance=dict(module='m_hole_close', note='enclosed uncovered pocket of the rebuilt ground closed')))
            n += 1
        log['holes'].append(dict(area=round(p.area, 2), cat=cat, at=[round(v, 1) for v in p.representative_point().coords[0]]))
    s['objects'] += new; log['pieces'] = n; log['secs'] = round(time.time() - t0, 1)
    json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_hole_close_log.json', 'w'), indent=1)
    print(json.dumps(log)[:600])


if __name__ == '__main__':
    main()
