#!/usr/bin/env python
# m_mark_drape4_ds (GROUNDFIX-2) = m_mark_drape3_ds + fine-lattice retile before any guard revert
"""m_mark_drape3 = G17 copy of m_mark_drape2 + all-ground street (see v3 note). m_mark_drape (GR3; generic, no scene ids).  Class: long paint (lane line / stop line / crosswalk stripe) re-draped onto the
rebuilt road only at its few corner vertices -> between the corners it hangs above or sinks under the new surface; seen from the
ground render as a separate thin ground fragment (D13 gfrag, aspect >> 10) or as buried paint.

Fix: every paint cap (crosswalk / marking / lane_marking / ped_crossing) longer than LONG m that lies on the rebuilt street is cut on a
CELL m lattice into convex pieces whose vertices sit exactly on the street surface under them (renderer triangulation of the
underlying caps, max over overlapping caps) + MARK_UP, so the paint follows the surface everywhere.  Short paint is left as is.
  python m_mark_drape.py --in scene.json --out OUTDIR
"""
import os
# G13-ports v2: + short paint re-draped in place (rebuild leaves dashes <= 3 m buried up to 3 m). DS port of gold GR3 m_mark_drape.py (scene geometry only; no data inputs)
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
from shapely.geometry import Polygon
from shapely import STRtree
import m_ground_rebuild_ds as RB   # G13: DS port of the same GR1 v14 helpers (tile / zfun_orig / polys)

DRAPE = {"crosswalk", "ped_crossing", "marking", "lane_marking"}
BASE = {"road", "sidewalk", "terrain", "curb", "parking", "carpark", "drivable_area", "lane", "ground", "grass", "walkway", "path"}
SHORT_TOL = 0.03; LONG = 3.0; CELL = 2.0; MARK_UP = 0.02; STEEP = 35.0; RISE = 1.0
ROADC = {"road", "parking", "carpark", "drivable_area", "lane"}


def poly3(o):
    p = o.get('poly')
    return np.asarray(json.loads(p) if isinstance(p, str) else p, float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
    a, _unk = ap.parse_known_args(); t0 = time.time()
    s = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True); log = dict(module='m_mark_drape3', redraped=0, pieces=0)
    flat = lambda o: o.get('kind') == 'stuff' and o.get('poly') and not o.get('height')
    base = [o for o in s['objects'] if flat(o) and str(o.get('category', '')).lower() in BASE]
    rebuilt = [Polygon(poly3(o)[:, :2]).buffer(0) for o in base if str(o.get('id', '')).startswith(('gr1_', 'gr3_'))]
    # G17 v3 (C4 class 'paint floats/sinks off the street, renders as upright line webs'): when no ground lane rebuilt the street,
    # the street the paint lies on is every ground cap (fitted base ground); same drape rule, no scene ids.
    if not rebuilt or os.environ.get('MD3_ALL_GROUND', '1') == '1':
        rebuilt = [Polygon(poly3(o)[:, :2]).buffer(0) for o in base]
    if not rebuilt:
        json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_mark_drape4_log.json', 'w')); print(json.dumps(log)); return
    RU = shapely.union_all(rebuilt); shapely.prepare(RU)
    BP = [poly3(o) for o in base]; BG = [Polygon(P[:, :2]).buffer(0) for P in BP]; tree = STRtree(BG); zfs = {}
    isroad = [str(o.get('category', '')).lower() in ROADC for o in base]

    def surf(xy):
        # paint lies on the carriageway: the road caps under the vertex first (a curb strip / kept old slab overlapping the road edge
        # must not lift a paint corner -> steep paint plate, D46); other ground only where there is no road cap
        xy = np.atleast_2d(xy); z = np.full(len(xy), -np.inf)
        for n, (x, y) in enumerate(xy):
            zr, zo = -np.inf, -np.inf
            for j in tree.query(shapely.Point(x, y).buffer(0.01)):
                if not BG[j].buffer(0.01).contains(shapely.Point(x, y)):
                    continue
                if j not in zfs:
                    zfs[j] = RB.zfun_orig(BP[j])
                v = float(zfs[j](np.array([[x, y]]))[0])
                if isroad[j]:
                    zr = max(zr, v)
                else:
                    zo = max(zo, v)
            z[n] = zr if np.isfinite(zr) else zo
        return z
    # G17 C5 class 'white tile fragments on the sidewalk next to the crosswalk': paint (crosswalk stripes / their ground-mesh pieces)
    # lying mostly OFF the carriageway on a sidewalk / curb cap is removed (paint belongs on the street; the pieces render as tiles).
    if os.environ.get('MD3_CLIP', '1') == '1':
        RDU = shapely.union_all([BG[j] for j in range(len(BG)) if isroad[j]]) if any(isroad) else Polygon()
        SWU = shapely.union_all([BG[j] for j, o in enumerate(base) if str(o.get('category', '')).lower() in ('sidewalk', 'curb', 'walkway')])
        keep = []; log['clip_off_street'] = 0
        for o in s['objects']:
            c = str(o.get('category', '')).lower()
            if flat(o) and c in DRAPE:
                P = poly3(o)
                if P.ndim == 2 and len(P) >= 3:
                    g = Polygon(P[:, :2]).buffer(0)
                    if g.area > 0 and g.difference(RDU).intersection(SWU).area > 0.5 * g.area:
                        log['clip_off_street'] += 1; continue
            keep.append(o)
        s['objects'] = keep
    BUR, FLT, MAXSLOPE = 0.01, 0.15, 15.0      # G17 guard = g13 paint_check thresholds; a piece steeper than MAXSLOPE is never written (D46)
    def off(P):
        P = np.asarray(P, float); g = Polygon(P[:, :2]).buffer(0)
        if g.area < 0.05: return False
        x0, y0, x1, y1 = g.bounds; gx, gy = np.meshgrid(np.arange(x0, x1, 0.5), np.arange(y0, y1, 0.5))
        xy = np.c_[gx.ravel(), gy.ravel()]; xy = xy[shapely.contains_xy(g.buffer(-0.05), xy[:, 0], xy[:, 1])] if len(xy) else xy
        if not len(xy): xy = np.array(g.representative_point().coords)
        zp = RB.zfun_orig(P)(xy); zs = surf(xy); f = np.isfinite(zs)
        if not f.any(): return False
        d = zp[f] - zs[f]
        return bool((d < -BUR).mean() > 0.2 or (d > FLT).mean() > 0.2)
    def steep(P):
        A = np.asarray(P, float)
        if len(A) < 3: return False
        co, *_ = np.linalg.lstsq(np.c_[A[:, :2], np.ones(len(A))], A[:, 2], rcond=None)
        return bool(np.degrees(np.arctan(np.hypot(co[0], co[1]))) > MAXSLOPE)
    log['kept_on_surface'] = 0; log['guard_reverted'] = 0
    RETILE_CELL = float(os.environ.get('MD4_CELL', '0.5')); log['retiled'] = 0; log['retile_pieces'] = 0
    def retile(o, g):                                    # GROUNDFIX-2 drape4: fine lattice, every vertex on the street surface (+MARK_UP)
        try:
            rings = RB.tile(g, lambda q: surf(q) + MARK_UP, cell=RETILE_CELL)
        except Exception:
            return None
        if not rings or any(not np.isfinite(np.asarray(r)[:, 2]).all() for r in rings) or any(off(r) or steep(r) for r in rings):
            return None
        log['retiled'] += 1; log['retile_pieces'] += len(rings)
        return [dict(o, id=f"{o['id']}~mr{j}", poly=[[float(v[0]), float(v[1]), round(float(v[2]), 4)] for v in r]) for j, r in enumerate(rings)]
    out = []
    for o in s['objects']:
        c = str(o.get('category', '')).lower()
        if not (flat(o) and c in DRAPE):
            out.append(o); continue
        P = poly3(o)
        if P.ndim != 2 or len(P) < 3:
            out.append(o); continue
        if not off(P):                                   # G17 guard: paint already on the street surface is left untouched
            out.append(o); log['kept_on_surface'] += 1; continue
        g = Polygon(P[:, :2]).buffer(0)
        mr = g.minimum_rotated_rectangle; xy = np.asarray(mr.exterior.coords)[:4]
        L = max(np.linalg.norm(xy[1] - xy[0]), np.linalg.norm(xy[2] - xy[1]))
        if L <= LONG and g.intersects(RU):             # G13 v2: short paint (dashes, arrows <= LONG) on the rebuilt street: vertices re-draped
            zs = surf(P[:, :2]) + MARK_UP                # in place when they are off the street surface (> SHORT_TOL), no tiling
            if np.isfinite(zs).all() and np.abs(P[:, 2] - zs).max() > SHORT_TOL:
                q = dict(o); q['poly'] = [[float(v[0]), float(v[1]), round(float(z), 4)] for v, z in zip(P, zs)]
                if off(q['poly']) or steep(q['poly']):
                    rr = retile(o, g)
                    if rr: out.extend(rr); continue
                    out.append(o); log['guard_reverted'] += 1; continue
                out.append(q)
                log['short_redraped'] = log.get('short_redraped', 0) + 1
            else:
                out.append(o)
            continue
        if L <= LONG or not g.intersects(RU):
            out.append(o); continue
        rings = RB.tile(g, lambda q: surf(q) + MARK_UP, cell=CELL)
        if not rings or any(not np.isfinite(np.asarray(r)[:, 2]).all() for r in rings):
            out.append(o); continue                                 # off the ground somewhere: leave the original
        for r in rings:                                              # a paint piece never a steep plate: level it at its median
            A = np.asarray(r, float); co, *_ = np.linalg.lstsq(np.c_[A[:, :2], np.ones(len(A))], A[:, 2], rcond=None)
            if np.degrees(np.arctan(np.hypot(co[0], co[1]))) > STEEP - 5 and np.ptp(A[:, 2]) > RISE * 0.5:
                zm = float(np.median(A[:, 2]))
                for v in r:
                    v[2] = zm
                log['levelled'] = log.get('levelled', 0) + 1
        if any(off(r) or steep(r) for r in rings):
            rr = retile(o, g)
            if rr: out.extend(rr); continue
            out.append(o); log['guard_reverted'] += 1; continue
        for j, r in enumerate(rings):
            q = dict(o); q['id'] = f"{o['id']}~md{j}"; q['poly'] = [[float(v[0]), float(v[1]), round(float(v[2]), 4)] for v in r]; out.append(q)
        log['redraped'] += 1; log['pieces'] += len(rings)
    s['objects'] = out; log['secs'] = round(time.time() - t0, 1)
    json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_mark_drape4_log.json', 'w'), indent=1)
    print(json.dumps(log))


if __name__ == '__main__':
    main()
