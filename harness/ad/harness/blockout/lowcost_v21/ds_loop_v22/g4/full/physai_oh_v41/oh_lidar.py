#!/usr/bin/env python3
"""oh_lidar.py (physai_oh_v41): LiDAR "real bridge" signature of overhead parts (P), to keep real bridge decks from being removed.
lin = real LiDAR points inside the candidate volume (footprint dilated 0.3 m, bottom -0.3 to top +0.3 m); lbelow = points inside the footprint 0.5-3 m below (points in the clearance under the bridge).
real bridge/overpass: returns in the volume and the space below mostly empty -> bridge_like = lin >= 300 and lbelow <= 0.05*lin.
(fake slab drawn above a tree crown: tree points everywhere below; fake slab drawn in the sky: no returns in the volume.)"""
import os
import numpy as np, json, sys
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/physai_wall_v40'))
import pwall_fix_final as PW
from shapely.geometry import MultiPoint
from shapely import vectorized
_P = {}
def pts(key):
    if key not in _P: _P[key] = np.load(f"{PW.ST}/{key}/materials/points.npz")["P"]
    return _P[key]
def stats(S, key, c):
    import oh_probe as OP
    o = S["objects"][c["oi"]]
    C = OP.corners(o, [o["parts"][c["part"]]]) if c.get("part") is not None else OP.corners(o)
    P = pts(key); h = MultiPoint([tuple(q) for q in C[:, :2]]).convex_hull
    hb = h.buffer(0.3); z0, z1 = float(C[:, 2].min()), float(C[:, 2].max())
    b = hb.bounds; sel = (P[:, 0] >= b[0]) & (P[:, 0] <= b[2]) & (P[:, 1] >= b[1]) & (P[:, 1] <= b[3]); Q = P[sel]
    inn = vectorized.contains(hb, Q[:, 0], Q[:, 1]); inh = vectorized.contains(h, Q[:, 0], Q[:, 1])
    lin = int((inn & (Q[:, 2] >= z0 - 0.3) & (Q[:, 2] <= z1 + 0.3)).sum())
    lbelow = int((inh & (Q[:, 2] < z0 - 0.5) & (Q[:, 2] > z0 - 3.0)).sum())
    return dict(lin=lin, lbelow=lbelow, bridge_like=bool(lin >= 300 and lbelow <= 0.05 * lin))
