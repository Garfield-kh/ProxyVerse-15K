#!/usr/bin/env python
"""m_ground_clip_ds.py (GATE-RELAND, DS ground post-pass; generic): the GROUND-SYNC rebuild region (ROI 150 m / far apron) adds new
ground far from the path where the input scene had none; far DS buildings that were already hanging there (no ground under them) then
show as floating (check_all SUP_FLOAT 7-13 m, 0247) and the far apron edge makes ground bays (D44).  Rebuilt ground pieces whose centroid is
outside the keep region = (camera path buffered DMAX m) U (input scene's ground buffered BUF m), smoothed (closing 4 m, simplify 1 m), are
dropped; pieces crossing its boundary are cut to it (new vertices on the piece's least-squares plane) so the ground edge is smooth (D43).
CLI: python m_ground_clip_ds.py --in IN/scene.json --ref PRE_GROUND/scene.json --out OUTDIR"""
import argparse, json, os, sys
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union
MOD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, MOD)
import _w1_ground as W
DMAX, BUF = float(os.environ.get('GCLIP_DMAX', '120')), 5.0


def polys(S):
    out = []
    for o in S['objects']:
        if W.is_ground(o) and o.get('poly'):
            g = Polygon(np.asarray(o['poly'], float)[:, :2]); g = g if g.is_valid else g.buffer(0)
            if not g.is_empty: out.append((o, g))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--ref', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S, REF = json.load(open(a.inp)), json.load(open(a.ref))
    old = unary_union([g for _, g in polys(REF)]).buffer(BUF)
    refids = {str(o.get('id')) for o in REF['objects']}
    from shapely.geometry import LineString, MultiPoint
    cxy = np.array([[f['c2w'][0][3], f['c2w'][1][3]] for f in S['frames']])
    path = LineString(cxy) if len(cxy) > 1 else MultiPoint(cxy)
    keep = unary_union([path.buffer(DMAX, quad_segs=32), old]).buffer(4.0).buffer(-4.0).simplify(1.0)   # smooth keep region (no raster stair)
    drop = set(); cut = 0; area = 0.0
    for o, g in polys(S):
        if str(o.get('id')) in refids or keep.contains(g):
            continue
        if not g.intersects(keep):
            drop.add(id(o)); area += g.area; continue
        P = np.asarray(o['poly'], float); A = np.c_[P[:, :2], np.ones(len(P))]
        coef = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]                     # piece plane: z of the new boundary vertices
        q = g.intersection(keep)
        q = max(getattr(q, 'geoms', [q]), key=lambda x: x.area) if not q.is_empty else q
        if q.is_empty or q.geom_type != 'Polygon' or q.area < 0.05:
            drop.add(id(o)); area += g.area; continue
        xy = np.asarray(q.exterior.coords)[:-1]
        o['poly'] = np.c_[xy, xy @ coef[:2] + coef[2]].tolist(); cut += 1; area += g.area - q.area
    S['objects'] = [o for o in S['objects'] if id(o) not in drop]
    log = dict(dropped=len(drop), cut=cut, area_m2=round(area, 1), dmax=DMAX, n_fix=len(drop) + cut)
    json.dump(S, open(os.path.join(a.out, 'scene.json'), 'w')); json.dump(log, open(os.path.join(a.out, 'm_ground_clip_log.json'), 'w'))
    print('GCLIP', log)


if __name__ == '__main__':
    main()
