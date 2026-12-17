#!/usr/bin/env python
"""GATENET bldlost.py: per-house retention on DS evidence (gate_ds mat_fp bld_pts = DS LiDAR building points; never gold as input).
  A BASE building instance is LiDAR-supported when >= NMIN building LiDAR points fall inside its footprint (+0.5 m).  It is LOST in CAND when
  the union of CAND building footprints (buffered 0.5 m) covers < KEEP of its footprint area.  python bldlost.py KEY BASE CAND [CAND ...]
  -> json {cand: {lost, n_supported, lost_ids}}"""
import os
import sys, json, numpy as np
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_ds'))
import fpcov as F
from shapely.ops import unary_union
from shapely.geometry import Polygon
from shapely import prepared
from shapely.geometry import Point
NMIN, KEEP = 30, 0.3


def inst(scene):
    out = []
    for o in scene['objects']:
        if o.get('category') != 'building': continue
        ps = F.bld_polys(dict(objects=[o]))
        if ps: out.append((str(o.get('id')), unary_union(ps)))
    return out


if __name__ == '__main__':
    K, base = sys.argv[1], sys.argv[2]
    P = np.load(f"{F.G}/mat_fp/{K}/mat/data/bld_pts.npy")[:, :2].astype(float)
    B = inst(json.load(open(base))); sup = []
    for i, g in B:
        if g.is_empty or g.area < 4: continue
        lo, hi = np.array(g.bounds[:2]) - .5, np.array(g.bounds[2:]) + .5
        m = (P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1])
        if m.sum() < NMIN: continue
        pg = prepared.prep(g.buffer(0.5)); Q = P[m]
        if len(Q) > 3000: Q = Q[np.random.default_rng(0).choice(len(Q), 3000, replace=False)]
        if sum(1 for x in Q if pg.contains(Point(x))) >= NMIN: sup.append((i, g))
    res = {}
    for c in sys.argv[3:]:
        C = inst(json.load(open(c))); U = unary_union([g.buffer(0.5) for _, g in C]) if C else Polygon()
        lost = [i for i, g in sup if g.intersection(U).area / g.area < KEEP]
        res[c] = dict(lost=len(lost), n_supported=len(sup), n_base=len(B), lost_ids=lost[:30])
    print(json.dumps(res))
