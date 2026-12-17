

import argparse, json, os
import numpy as np
from shapely.geometry import Polygon
VEH = ("car", "truck", "bus", "vehicle", "van", "trailer")
NF, FR = 3, 0.2
ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out"); a = ap.parse_args()
S = json.load(open(a.inp))
def isveh(o): c = str(o.get("category", "")).lower(); return any(t in c for t in VEH) and "poly" not in o
def fp(b):
    c = np.asarray(b["center"], float); s = np.asarray(b["size"], float); R = np.asarray(b.get("R", np.eye(3)), float)
    P = np.array([c + R @ (s * np.array([x, y, z])) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    return Polygon(P[:, :2]).convex_hull, P[:, 2].min(), P[:, 2].max()
stat, dyn = [], []
for o in S["objects"]:
    if not isveh(o): continue
    bs = [b for b in o.get("boxes") or [] if "center" in b and "size" in b]
    fr = [int(b.get("frame", -1)) for b in bs]
    if bs and all(f < 0 for f in fr): stat.append((o, fp(bs[0])))
    elif len(bs) > 3: dyn.append((o, [fp(b) for b in bs if int(b.get("frame", -1)) >= 0]))
ghosts = []
for o, (ps, z0, z1) in stat:
    for d, F in dyn:
        n = sum(1 for (pd, w0, w1) in F if min(z1, w1) > max(z0, w0) and pd.intersects(ps) and pd.intersection(ps).area >= FR * ps.area)
        if n >= NF:
            ghosts.append(dict(id=o["id"], cat=o.get("category"), by=d["id"], frames=n, xy=[round(x, 1) for x in ps.centroid.coords[0]])); break
print(json.dumps(dict(n_static=len(stat), n_dyn=len(dyn), n_ghost=len(ghosts), ghosts=ghosts[:10])))
if a.out:
    gid = {g["id"] for g in ghosts}; S["objects"] = [o for o in S["objects"] if o.get("id") not in gid]
    os.makedirs(a.out, exist_ok=True); json.dump(S, open(os.path.join(a.out, "scene.json"), "w"))
    json.dump(dict(module="ghost_veh", NF=NF, FR=FR, removed=ghosts), open(os.path.join(a.out, "ghost_veh_log.json"), "w"), indent=1)
