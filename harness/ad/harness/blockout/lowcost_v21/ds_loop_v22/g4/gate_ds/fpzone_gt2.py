#!/usr/bin/env python
"""fpzone_gt2.py KEY MATDIR (GATE-DS GT2): recompute MATDIR/data/zone.npz (+ forbid.json) with the corridor / sidewalk truncated at the
PUBLIC building footprints that BLD_RB itself uses (houselib.map_fps: Waymo Overture via g4/bldb/wgeo, nuScenes OSM) instead of the start
scene's buildings.  Old files kept as *.dsS.  Never gold."""
import sys, os, json, shutil
import numpy as np
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3')); sys.path.insert(0, f"{D}/g4/house")
os.environ.setdefault("E_SWBEHIND", "1")
import e_zone_e2 as EZ
K, M = sys.argv[1:3]
S = json.load(open(f"{M}/start/scene.json"))
if K.startswith("waymo"):
    from shapely.geometry import Polygon
    f = f"{D}/g4/bldb/wgeo/{K}.json"
    fps = [g for g in (Polygon(p).buffer(0) for p in (json.load(open(f)).get("polys") or []) if len(p) >= 3) if g.area > 4] if os.path.exists(f) else []
else:
    import houselib as B2
    Ld, GR, SC, E = B2.analyse(S, K)
    fps = B2.map_fps(SC, K)
polys = []
for g in fps:
    for q in (getattr(g, "geoms", None) or [g]):
        polys.append(np.asarray(q.exterior.coords, float)[:, :2])
nfp = len(polys)
# + LiDAR facade evidence (building LiDAR of the mat, >= 2 m above LiDAR ground, 0.5 m cells, closed 1 m): observed building surface
import cv2
from scipy import ndimage
B = np.load(f"{M}/data/bld_pts.npy").astype(float); Gp = np.load(f"{M}/data/ground_pts.npy").astype(float)
if len(B) and len(Gp):
    from scipy.spatial import cKDTree
    _, gi = cKDTree(Gp[:, :2]).query(B[:, :2]); B = B[B[:, 2] > Gp[gi, 2] + 2.0]
if len(B):
    r = 0.5; lo = B[:, :2].min(0) - 2; ij = np.floor((B[:, :2] - lo) / r).astype(int)
    occ = np.zeros(ij.max(0) + 3, np.uint8); np.add.at(occ, (ij[:, 0], ij[:, 1]), 1)
    occ = ndimage.binary_closing(occ >= 3, iterations=2).astype(np.uint8)
    cs, _ = cv2.findContours(occ.T.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)     # .T -> (row=y, col=x)
    for c in cs:
        if cv2.contourArea(c) * r * r >= 2.0:
            polys.append(lo + (c[:, 0, :].astype(float) + 0.5) * r)
for fn in ("zone.npz", "forbid.json"):
    if not os.path.exists(f"{M}/data/{fn}.dsS"):
        shutil.copy2(f"{M}/data/{fn}", f"{M}/data/{fn}.dsS")
Z = EZ.Zone(K, bld_polys=polys)
np.savez_compressed(f"{M}/data/zone.npz", road=Z.road, sidewalk=Z.sw, corridor=Z.corr, forb_inf=Z.forb_inf, lo=Z.lo, res=np.float64(Z.res))
fj = json.load(open(f"{M}/data/forbid.json.dsS"))
fj.update(road=[r.tolist() for r in Z.roads], sidewalk=[r.tolist() for r in Z.side], camera_path_xy=Z.cp.tolist(), corridor_half_width=Z.road_hw,
          corridor_forward_extension_m=Z.ext, zone_res=Z.res, zone_lo=Z.lo.tolist(), gt2_footprints="public (Overture/OSM) n=%d + LiDAR facade n=%d" % (nfp, len(polys) - nfp))
json.dump(fj, open(f"{M}/data/forbid.json", "w"))
open(f"{M}/start/ZONE_FOOTPRINTS.txt", "w").write("public footprints n=%d (fpzone_gt2.py)\n" % len(polys))
print("ok", K, "public", nfp, "lidar", len(polys) - nfp)
