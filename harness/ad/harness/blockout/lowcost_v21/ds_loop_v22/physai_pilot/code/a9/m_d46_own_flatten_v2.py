#!/usr/bin/env python
"""m_d46_own_flatten_v2 (+ --gz_always, --no_reflatten, --revert_local, --split [split did not help: cliffs]) = m_d46_own_flatten: generic post-step for any ground-rebuilding lane.  A ground tile the lane wrote or changed
(id+polygon not present in the lane input) that the D46 rule flags (gold m_slab_thin.steep_ground: best-fit plane > 35 deg over a z rise
> 1 m, and NOT confirmed by LiDAR ground) is flattened: every vertex z = LiDAR ground z at that vertex where the LiDAR has ground,
else the tile median z (if the LiDAR z still makes it steep, median z).  Tiles that were in the input are never touched.
Same rule ROAD_CARR3 / XSEC6 apply inside their own modules, here as one module for any lane (ROAD45_v7: D46 +1..10 on 19/21 FAIL keys).
m_d46_own_flatten.py --key K --base IN_SCENE --in LANE_SCENE --out DIR"""
import argparse, json, os, sys
import numpy as np
MOD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, MOD)
import m_slab_thin as ST  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--base", required=True); ap.add_argument("--in", dest="inp", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--no_lidar_z", action="store_true"); ap.add_argument("--gz", action="store_true"); ap.add_argument("--gz_always", action="store_true"); ap.add_argument("--no_reflatten", action="store_true"); ap.add_argument("--split", type=float, default=0.0); ap.add_argument("--revert_local", action="store_true"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
B = json.load(open(a.base)); S = json.load(open(a.inp)); L = ST.lidar(a.key)
sig = lambda o: (str(o.get("id")), json.dumps(o.get("poly")))
old = {sig(o) for o in B["objects"] if o.get("poly")}
log = dict(module="m_d46_own_flatten", rounds=[], flattened=[], kept_input=0, nan_fixed=[])
# 0) a new flat polygon with non-finite z (road45 v7 paint beyond the road field, n264c: D46 counts a NaN plane as steep) gets the z of
#    the nearest finite ground vertex of the scene (+0.01 m for markings so they stay on top)
from scipy.spatial import cKDTree
GV = np.array([v for o in S["objects"] if ST.W.is_ground_poly(o) for v in (o.get("poly") or []) if len(v) >= 3 and np.isfinite(v[2])], float)
gt = cKDTree(GV[:, :2]) if len(GV) else None
for o in S["objects"]:
    P = o.get("poly")
    if not P or sig(o) in old or gt is None:
        continue
    P = np.array(P, float)
    if P.ndim != 2 or P.shape[1] < 3 or np.isfinite(P[:, 2]).all():
        continue
    bad = ~np.isfinite(P[:, 2]); P[bad, 2] = GV[gt.query(P[bad, :2])[1], 2] + (0.01 if o.get("category") == "marking" else 0.0)
    o["poly"] = P.tolist(); log["nan_fixed"].append(o["id"])
for r in range(3):
    hs = ST.steep_ground(S, L); n = 0; ki = 0
    for h in hs:
        o = S["objects"][h["i"]]
        if sig(o) in old:
            ki += 1; continue
        P = np.array(o["poly"], float); zm = float(np.median(P[:, 2]))
        if not a.no_lidar_z:
            lg = [L.ground_z(v[:2]) for v in P]
            P[:, 2] = [g if g is not None else zm for g in lg]
            sl, zr = ST.plane(P)
            if sl > ST.SLOPE_DEG and zr > ST.RISE:
                P[:, 2] = zm
        else:
            P[:, 2] = zm
        o["poly"] = P.tolist(); n += 1; log["flattened"].append(dict(id=o["id"], slope=h["slope"], rise=h["rise"], round=r))
    if r == 0:
        log["kept_input"] = ki
    log["rounds"].append(dict(hits=len(hs), flattened=n))
    if not n:
        break
if (a.gz and log["flattened"]) or a.gz_always:
    # --gz: then the gold m_ground_z fix (vertices > 0.5 m off the LiDAR ground snapped, overlays draped; = quick D45 rule), as XSEC v5
    #       (flatten first, then GZ); a new tile GZ makes steep again is flattened to its median once more
    import m_ground_z as GZ
    S, zl = GZ.fix(S, dict(key=a.key)); log["gz"] = {k: v for k, v in zl.items() if k != "items"} if isinstance(zl, dict) else str(zl)
    n2 = 0
    for h in ([] if a.no_reflatten else ST.steep_ground(S, L)):
        o = S["objects"][h["i"]]
        if sig(o) in old:
            continue
        P = np.array(o["poly"], float); P[:, 2] = float(np.median(P[:, 2])); o["poly"] = P.tolist(); n2 += 1
    log["flattened_after_gz"] = n2
if a.split > 0:
    # --split C: a new tile that is still steep after GZ straddles a real LiDAR level change inside one 4 m tile (median z -> D45, LiDAR z ->
    #            D46).  It is cut into C x C m cells; every cell vertex takes the LiDAR ground z (else the nearest vertex of the tile), so each
    #            cell follows the measured ground with a rise < 1 m.  Cell ids end in _sd<i> (not a ~t tile suffix: D46 judges them one by one).
    from shapely.geometry import Polygon, box
    keep, add, nsp = [], [], 0
    steep_i = {h["i"] for h in ST.steep_ground(S, L) if sig(S["objects"][h["i"]]) not in old}
    for k, o in enumerate(S["objects"]):
        if k not in steep_i:
            keep.append(o); continue
        P = np.array(o["poly"], float); pg = Polygon(P[:, :2]).buffer(0); x0, y0, x1, y1 = pg.bounds; t = cKDTree(P[:, :2]); j = 0
        for gx in np.arange(x0, x1, a.split):
            for gy in np.arange(y0, y1, a.split):
                c = pg.intersection(box(gx, gy, gx + a.split, gy + a.split))
                for g in getattr(c, "geoms", [c]):
                    if g.geom_type != "Polygon" or g.area < 0.01:
                        continue
                    xy = np.asarray(g.exterior.coords)[:-1]
                    z = [L.ground_z(v) for v in xy]; z = [zz if zz is not None else P[t.query(v)[1], 2] for zz, v in zip(z, xy)]
                    add.append(dict(o, id=f"{o['id']}_sd{j}", poly=np.c_[xy, z].tolist())); j += 1
        nsp += 1
    S["objects"] = keep + add; log["split_tiles"] = nsp; log["split_cells"] = len(add)
if a.revert_local:
    # --revert_local: a new tile still steep after GZ straddles a measured level change the new layer cannot follow (median z -> D45,
    #   LiDAR z -> D46, 1 m cells still steep: a cliff).  There the new layer is rejected locally: the tile is removed and the INPUT ground
    #   pieces under its footprint are put back (clipped to the footprint, z = nearest vertex of the input piece), so the input surface,
    #   which already passed D45 / D46, stays where the new layer fails.
    from shapely.geometry import Polygon
    bg = [(o, Polygon(np.asarray(o["poly"])[:, :2]).buffer(0), np.asarray(o["poly"], float)) for o in B["objects"]
          if ST.W.is_ground_poly(o) and len(o.get("poly") or []) >= 3 and np.asarray(o["poly"]).shape[1] >= 3]
    steep_i = {h["i"] for h in ST.steep_ground(S, L) if sig(S["objects"][h["i"]]) not in old}
    keep, add = [], []
    for k, o in enumerate(S["objects"]):
        if k not in steep_i:
            keep.append(o); continue
        if o.get("category") == "marking":          # lane paint over a cliff: dropped (it is an overlay, the ground under it stays)
            log.setdefault("reverted_local", []).append(dict(id=o["id"], pieces=0, dropped_marking=True)); continue
        T = Polygon(np.asarray(o["poly"])[:, :2]).buffer(0); j = 0
        for bo, bp, BP in bg:
            if not bp.intersects(T):
                continue
            c = bp.intersection(T); tz = cKDTree(BP[:, :2])
            for g in getattr(c, "geoms", [c]):
                if g.geom_type != "Polygon" or g.area < 0.01:
                    continue
                xy = np.asarray(g.exterior.coords)[:-1]
                add.append(dict(bo, id=f"{o['id']}_rv{j}", poly=np.c_[xy, BP[tz.query(xy)[1], 2]].tolist())); j += 1
        log.setdefault("reverted_local", []).append(dict(id=o["id"], pieces=j))
    S["objects"] = keep + add
json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/d46_flatten.json", "w"), indent=1)
print(log["rounds"], "kept_input", log["kept_input"])
