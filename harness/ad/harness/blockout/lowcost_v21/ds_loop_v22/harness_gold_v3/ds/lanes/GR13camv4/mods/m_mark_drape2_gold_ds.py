#!/usr/bin/env python
"""m_mark_drape2 (GR3; generic, no scene ids).  Class: road paint broken / missing / buried after the ground rebuild (REL paint
census).  The rebuild re-draped every paint cap at its corner vertices only, so between corners the paint plane cuts under the new
street surface (whose pieces / curb strips have other planes) and disappears, or hovers.

Fix (exact drape): every paint cap that touches a rebuilt ground piece is split along the outlines of the ground caps under it; each
part takes the plane of the cap it lies on (renderer triangulation of that cap) + MARK_UP.  Where caps overlap (road running under a
curb strip) the topmost one wins (caps taken from the highest mean top down, each claims what is still unclaimed).  Parts are convex
pieces; slivers < AMIN m2 are dropped; a part steeper than the D46 plate rule is levelled.  A paint cap over no ground at all is left
as it was; the part of a cap that lies over no ground is dropped (counted in log "kept").
  python m_mark_drape2.py --in scene.json --out OUTDIR
"""
import os
# G14-gr13: DS port of gold GR3 m_mark_drape2.py (scene geometry only; no data inputs)
# ---- G14-gr13 DS header: generator boundary (audit hook, empty PATCH_DIR, gold zone raster off) + DS helper paths
if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import sys as _gr13_sys
for _p in ((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g13/mods'), (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'), (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/GR13camv4/mods')):
    if _p not in _gr13_sys.path:
        _gr13_sys.path.insert(1, _p)

import argparse, json, os, sys, time
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely import STRtree
import m_ground_rebuild_ds as RB   # G14-gr13: DS port of the same GR1 v14 helpers (polys / convex_pieces / ring_z / GRID)
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules'))

PAINT = {"crosswalk", "ped_crossing", "marking", "lane_marking"}
BASE = {"road", "sidewalk", "terrain", "curb", "parking", "carpark", "drivable_area", "lane", "ground", "grass", "walkway", "path"}
MARK_UP = 0.02; AMIN = 0.005; STEEP = 30.0; RISE = 0.5


def poly3(o):
    p = o.get('poly')
    return np.asarray(json.loads(p) if isinstance(p, str) else p, float)


def plane_z(T, x, y):
    (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = T
    d = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    if abs(d) < 1e-12:
        return float(np.mean(T[:, 2]))
    l1 = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / d; l2 = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / d
    return float(l1 * z1 + l2 * z2 + (1 - l1 - l2) * z3)


def flat(o):
    return o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and len(poly3(o)) >= 3


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
    a, _unk = ap.parse_known_args(); t0 = time.time()
    s = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True); log = dict(module='m_mark_drape2', redraped=0, pieces=0, kept=0, levelled=0)
    base = [o for o in s['objects'] if flat(o) and str(o.get('category', '')).lower() in BASE]
    # every ground cap is taken as the renderer draws it: its ear-clip triangles, each an exact plane
    import _w1_ground as W
    BP, BG, reb = [], [], []
    for o in base:
        P = poly3(o)
        try:
            tris, _ = W.earclip(P[:, :2])
        except Exception:
            continue
        for t in tris:
            T = P[list(t)]
            g_ = Polygon(T[:, :2])
            if g_.area > 1e-8:
                BP.append(T); BG.append(g_); reb.append(str(o.get('id', '')).startswith(('gr1_', 'gr3_')))
    tree = STRtree(BG); reb = np.array(reb)
    BZ = np.array([float(np.mean(P[:, 2])) for P in BP])
    ALL = os.environ.get('DP_ALL', '0') == '1'                       # also paint lying on old (not rebuilt) ground
    zfs = {}
    out = []
    for o in s['objects']:
        if not (flat(o) and str(o.get('category', '')).lower() in PAINT):
            out.append(o); continue
        g = Polygon(poly3(o)[:, :2]).buffer(0)
        js = [j for j in tree.query(g) if BG[j].intersects(g) and BG[j].intersection(g).area > 1e-6]
        if not js or not (ALL or reb[js].any()):
            out.append(o); continue
        # arrangement of the paint outline and the triangles under it; each face lies on the triangle that is highest at the face
        from shapely.ops import polygonize, unary_union
        lines = unary_union([g.boundary] + [BG[j].boundary.intersection(g.buffer(1e-6)) for j in js])
        parts = []; rem = g
        for f in polygonize(lines):
            if f.area < 1e-7 or not g.buffer(1e-6).contains(f.representative_point()):
                continue
            pt = f.representative_point(); best = None
            for j in js:
                if BG[j].buffer(1e-7).contains(pt):
                    T = BP[j]; zz = plane_z(T, pt.x, pt.y)
                    if best is None or zz > best[0]:
                        best = (zz, j)
            if best is not None:
                parts.append((f, best[1])); rem = rem.difference(f)
        rings = []
        for q, j in parts:
            T = BP[j]
            zf = lambda xy, T=T: np.array([plane_z(T, x, y) for x, y in np.atleast_2d(xy)])
            for p in RB.polys(shapely.set_precision(q, RB.GRID), AMIN):
                for c in RB.convex_pieces(p):
                    r = RB.ring_z(c, lambda xy: zf(xy) + MARK_UP)
                    if r is None:
                        continue
                    A = np.asarray(r, float)
                    co, *_ = np.linalg.lstsq(np.c_[A[:, :2], np.ones(len(A))], A[:, 2], rcond=None)
                    if np.degrees(np.arctan(np.hypot(co[0], co[1]))) > STEEP and np.ptp(A[:, 2]) > RISE:
                        zm = float(np.median(A[:, 2])); r = [[v[0], v[1], zm] for v in r]; log['levelled'] += 1
                    rings.append(r)
        if not rings:
            out.append(o); log['kept'] += 1; continue
        if not rem.is_empty and rem.area > AMIN:                    # part over no ground: keep the original cap clipped to it
            log['kept'] += 1
        for k, r in enumerate(rings):
            q = dict(o); q['id'] = f"{o['id']}~dp{k}"; q['poly'] = [[float(v[0]), float(v[1]), round(float(v[2]), 4)] for v in r]; out.append(q)
        log['redraped'] += 1; log['pieces'] += len(rings)
    s['objects'] = out; log['secs'] = round(time.time() - t0, 1)
    json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_mark_drape2_log.json', 'w'), indent=1)
    print(json.dumps(log))


if __name__ == '__main__':
    main()
