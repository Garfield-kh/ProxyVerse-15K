

import argparse, collections, json, os
import numpy as np
from shapely.geometry import Polygon
from shapely import STRtree

ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
S = json.load(open(a.inp)); O = S["objects"]
mi = [i for i, o in enumerate(O) if o.get("category") == "marking" and len(o.get("poly") or []) >= 3]
G = [Polygon(np.array(O[i]["poly"], float)[:, :2]).buffer(0) for i in mi]; drop = set()
if G:
    tr = STRtree(G)
    for k, g in enumerate(G):
        for j in tr.query(g, predicate="intersects"):
            j = int(j)
            if j > k and g.area > 0 and g.intersection(G[j]).area > 0.3 * g.area:
                drop.add(mi[k]); break
O = [o for i, o in enumerate(O) if i not in drop]
seen = collections.Counter(); ren = 0
for o in O:
    oid = str(o.get("id")); seen[oid] += 1
    if seen[oid] > 1:
        o["id"] = f"{oid}_d{seen[oid] - 1:02d}"; ren += 1
S["objects"] = O; json.dump(S, open(f"{a.out}/scene.json", "w"))
log = dict(module="m_marking_dedup", markings=len(mi), dropped=len(drop), ids_renamed=ren); json.dump(log, open(f"{a.out}/marking_dedup.json", "w")); print(log)
