#!/usr/bin/env python
"""m_ground_skirt_physai (physai A5): close the see-through slots between neighbouring ground pieces (A4 side effect 'far white').
A4 (m_road45_v3 + m_ground_z) leaves adjacent ground polygons (road / terrain / sidewalk / curb) at different heights; where the step is
taller than the upper piece's own thickness, a grazing camera ray passes under the upper piece and between the two -> sky below the
horizon (sky_below_horizon 4 -> 20 frames).  Plan view has no hole, so filling is not the fix; the side of the upper piece must reach down.
Rule (no new numbers): every flat ground polygon (gold G.is_flat_poly) gets thickness = max(own thickness, largest step down to a touching
ground polygon, measured ON their shared boundary: both tops are evaluated there as the z of each polygon's nearest own vertex
(long road strips are not planar)), so its side face (the 'skirt') covers the step to its lower neighbour exactly where they meet.  Surfaces (top z), outlines and every other object are unchanged.
python m_ground_skirt_physai.py --key K --in IN --out DIR -> DIR/scene.json + DIR/m_ground_skirt_log.json"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules'))
from w2lib import G
from shapely.geometry import Polygon
from shapely.strtree import STRtree
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", "--scene", dest="inp", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
S = json.load(open(a.inp)); items = []
for o in S["objects"]:
    if "poly" in o and G.is_flat_poly(o):
        P = np.asarray(o["poly"], float)
        if P.ndim != 2 or len(P) < 3 or P.shape[1] < 3: continue
        g = Polygon(P[:, :2]).buffer(0)
        if g.is_empty: continue
        items.append((o, g, P, float(P[:, 2].min())))
T = STRtree([g for _, g, _, _ in items]); steps = []
new_t = {}
for i, (o, g, zlo, _) in enumerate(items):
    nb = [int(j) for j in T.query(g, predicate="intersects") if int(j) != i]
    if not nb: continue
    th = float(o.get("thickness", 0) or 0); need = 0.0
    for j in nb:
        X = g.boundary.intersection(items[j][1].boundary)
        if X.is_empty: X = g.intersection(items[j][1]).boundary
        pts = np.asarray([c for gg in getattr(X, "geoms", [X]) for c in getattr(gg, "coords", [])], float)
        if len(pts) == 0: continue
        zf = lambda V, Q: V[np.argmin(((V[None, :, :2] - Q[:, None, :2]) ** 2).sum(-1), 1), 2]
        zs = zf(zlo, pts); zj = zf(items[j][2], pts)
        need = max(need, float((zs - zj).max()))
    if need > th: new_t[i] = need; steps.append(need - th)
for i, t in new_t.items():
    o = items[i][0]; o["skirt_a5"] = dict(thickness_before=o.get("thickness"), thickness_after=round(t, 3)); o["thickness"] = round(t, 3)
json.dump(S, open(f"{a.out}/scene.json", "w"))
log = dict(module="m_ground_skirt_physai", key=a.key, ground_polys=len(items), deepened=len(new_t),
           added_m=dict(p50=round(float(np.median(steps)), 3), p95=round(float(np.percentile(steps, 95)), 3), max=round(float(max(steps)), 3)) if steps else None)
json.dump(log, open(f"{a.out}/m_ground_skirt_log.json", "w"), indent=1); print(json.dumps(log))
