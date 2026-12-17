#!/usr/bin/env python
"""m_ground_newhole_fill: holes a ground-rebuilding lane opens in the ground layer are closed.
ROAD_CARR4/5 on n38be / n2c5: reg.ground_holes +1 (noinc): the carriageway layer swap leaves a closed gap between the new road tiles and
the clipped old terrain.  Rule: union of the flat ground polygons (gold G.is_flat_poly + ground category) before (lane input) and after;
every interior ring of the AFTER union that is not covered by the BEFORE union's holes (i.e. the input had ground there) and is >= 0.05 m2
is filled with one terrain polygon whose vertex z = nearest ground vertex of the after scene (same z rule as road45 / carriage gap tiles).
Nothing else moves.
m_ground_newhole_fill.py --base IN_SCENE --in LANE_SCENE --out DIR"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules'))
import w2lib as W  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
B = json.load(open(a.base)); S = json.load(open(a.inp))


def gpolys(sc):
    return [o for o in sc["objects"] if W.is_ground_poly(o) and len(o.get("poly") or []) >= 3 and np.asarray(o["poly"]).shape[1] >= 3]


def union(sc):
    return unary_union([Polygon(np.asarray(o["poly"])[:, :2]).buffer(0) for o in gpolys(sc)]).buffer(0.01, join_style=2).buffer(-0.01, join_style=2)


UB, UA = union(B), union(S)
V = np.array([v for o in gpolys(S) for v in o["poly"]], float); t = cKDTree(V[:, :2])
fill, k = [], 0
for g in getattr(UA, "geoms", [UA]):
    if g.geom_type != "Polygon":
        continue
    for r in g.interiors:
        h = Polygon(r).buffer(0)
        new = h.intersection(UB)            # where the input had ground
        for p in getattr(new, "geoms", [new]):
            if p.geom_type != "Polygon" or p.area < 0.05:
                continue
            xy = np.asarray(p.buffer(0.02, join_style=2).exterior.coords)[:-1]
            fill.append(dict(id=f"nhf_{k:04d}", kind="stuff", category="terrain", thickness=0.3, poly=np.c_[xy, V[t.query(xy)[1], 2]].tolist(),
                             provenance=dict(module="m_ground_newhole_fill", area=round(p.area, 2)))); k += 1
S["objects"] += fill
json.dump(S, open(f"{a.out}/scene.json", "w"))
log = dict(module="m_ground_newhole_fill", filled=len(fill), area=[f["provenance"]["area"] for f in fill][:50])
json.dump(log, open(f"{a.out}/newhole.json", "w"), indent=1); print(log)
