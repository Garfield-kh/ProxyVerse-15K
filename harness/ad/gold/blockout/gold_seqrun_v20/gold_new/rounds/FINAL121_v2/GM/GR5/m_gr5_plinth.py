#!/usr/bin/env python
"""m_gr5_plinth (GR5; generic, no scene ids).  Two ground classes left by the rebuild where the map drivable polygon meets solid
non-road things:
 (1) OOB_ROAD: a non-road solid entity (wall, fence, railing, building edge, sign board ...; check_all's rule: not ROAD_OK / mobile /
     vegetation, low part < 2.5 m above ground) stands on rebuilt road.  Fix: the rebuilt drivable pieces are cut around the entity's low
     footprint with CLEAR m clearance; the cut is filled by a plinth (category curb = kerb / footing, an overlay: not drivable, not
     terrain / sidewalk) PLINTH m above the road surface.  Paint-like entities (crosswalk / marking) are not obstacles.
 (2) GROUND_HOLE / GROUND_BAY (D44): enclosed uncovered gaps of the ground union that did not exist in the page-current scene (e.g. the
     thin ring left between rebuilt road and a building footprint) -> filled by the same plinth at the surrounding ground height.
Only rebuilt pieces (gr1_* / clipped ~t) are changed.  Heights inside a cut piece = the piece's own rendered surface (renderer ear clip).
  python m_gr5_plinth.py --in SCENE --base BASE --out OUTDIR
"""
import argparse, json, os, sys
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
GR1 = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2/GM/GR1')
GCD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks')
MOD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, GR1); sys.path.insert(0, GCD); sys.path.insert(0, MOD)
import gclib as G
import check_all as CA
import _w1_ground as W
import m_ground_edge as E
import m_ground_rebuild_w as RB
CLEAR = 0.30; PLINTH = 0.06; LOW = 2.5; AMIN = 0.02
DRIVE = set(G.DRIVE_CATS)
mine = lambda o: (str(o.get('id', '')).startswith('gr1_') or '~t' in str(o.get('id', ''))) and o.get('kind') == 'stuff' and o.get('poly') is not None and not o.get('height')


def obstacles(S, R):
    fps = []
    for o, pr in CA.entity_list(S):
        c = G.cat(o)
        if c in G.ROAD_OK or c in DRIVE or c in CA.VEG or c in G.MOBILE:
            continue
        for p in pr:
            z0, _ = G.prim_zrange(p); fp = G.footprint(p)
            if fp.is_empty:
                continue
            gz = R.ground_z(np.array(fp.centroid.coords)[:, :2])[0]
            if np.isfinite(gz) and z0 - gz > LOW:
                continue
            fps.append(fp if fp.is_valid else fp.buffer(0))
    return unary_union(fps) if fps else Polygon()


def pieces(geom, zf, up=0.0):
    out = []
    for p in RB.polys(shapely.set_precision(geom, RB.GRID), AMIN):
        for c in RB.convex_pieces(p):
            r = RB.ring_z(c, lambda xy: zf(xy) + up)
            if r is not None:
                out.append(r)
    return out


def holes(S):
    U = E.ground_union(S); B = E.bld_union(S); OV = E.overlay_union(S); GB = E.ground_bld(U, B); out = []
    if GB is None:
        return out
    bay = E.closed(GB).difference(GB)
    for x in (B, OV):
        if x is not None:
            bay = bay.difference(x)
    out += [q for q in E._polys(bay) if q.area >= E.BAY_MIN]
    for g in E._polys(GB):
        for r in g.interiors:
            h = Polygon(r)
            for x in (B, OV):
                if x is not None:
                    h = h.difference(x)
            if h.area >= E.HOLE_MIN:
                out += [q for q in E._polys(h) if q.area >= 0.05]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--base', required=True)
    ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.inp)); B = json.load(open(a.base)); log = dict(road_pieces_cut=0, plinth_pieces=0, holes_new=0, hole_pieces=0)
    R = G.Raster(S, res=0.25)
    obs = obstacles(S, R)
    cut = obs.buffer(CLEAR, quad_segs=4) if not obs.is_empty else obs
    out = []; npl = 0
    if not cut.is_empty:
        shapely.prepare(cut)
    for o in S['objects']:
        if cut.is_empty or not (mine(o) and str(o.get('category', '')).lower() in DRIVE):
            out.append(o); continue
        P = RB.poly3(o); g = Polygon(P[:, :2]).buffer(0)
        if not g.intersects(cut) or g.intersection(cut).area < AMIN:
            out.append(o); continue
        zf = RB.zfun_orig(P); log['road_pieces_cut'] += 1
        for j, r in enumerate(pieces(g.difference(cut), zf)):
            q = dict(o); q['id'] = f"{o['id']}~c{j}"; q['poly'] = r; out.append(q)
        for r in pieces(g.intersection(cut), zf, PLINTH):
            out.append(dict(id=f'gr1_plinth_{npl:05d}', category='curb', kind='stuff', poly=r, thickness=0.3,
                            provenance=dict(module='m_gr5_plinth', note=f'kerb / footing under a non-road solid in the map drivable ({CLEAR} m clearance, +{PLINTH} m)')))
            npl += 1
    S['objects'] = out; log['plinth_pieces'] = npl
    # (2) new enclosed gaps
    hb = holes(B); hb_u = unary_union(hb) if hb else Polygon()
    top = W.top_sampler([o for o in S['objects'] if W.is_ground(o)], res=0.25)
    nh = 0
    for h in holes(S):
        if not hb_u.is_empty and h.intersection(hb_u).area > 0.5 * h.area:
            continue
        log['holes_new'] += 1
        hb3 = h.buffer(0.3); ring = np.vstack([np.asarray(q.exterior.coords)[:, :2] for q in E._polys(hb3)])
        zr = np.asarray(top(ring), float); zr = zr[np.isfinite(zr)]
        if not len(zr):
            continue
        z0 = float(np.median(zr)) + PLINTH
        for r in pieces(h.buffer(0.02, join_style='mitre'), lambda xy: np.full(len(np.atleast_2d(xy)), z0)):
            S['objects'].append(dict(id=f'gr1_plinth_h{nh:05d}', category='curb', kind='stuff', poly=r, thickness=0.3,
                                     provenance=dict(module='m_gr5_plinth', note='fill of a new enclosed ground gap (D44)')))
            nh += 1
    log['hole_pieces'] = nh
    json.dump(S, open(f'{a.out}/scene.json', 'w'))
    json.dump(log, open(f'{a.out}/m_gr5_plinth_log.json', 'w'), indent=1)
    print(json.dumps(log))


if __name__ == '__main__':
    main()
