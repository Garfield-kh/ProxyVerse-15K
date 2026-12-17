

import argparse, json, os
import numpy as np
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--regr", required=True)
a = ap.parse_args()
S = json.load(open(a.inp)); byid = {str(o.get("id")): o for o in S["objects"]}
R2 = json.load(open(a.regr))["checks"].get("R02", {})
pairs = {}
for v in R2.get("violators") or []:
    for ex in v.get("examples") or []:
        for b in ex[2]:
            pairs.setdefault(b, set()).add(v["id"])

def box_fp(b):
    c = np.asarray(b["center"], float); s = np.asarray(b["size"], float); R = np.asarray(b.get("R", np.eye(3)), float)
    pts = np.array([c + R @ (s * np.array([x, y, 0.0])) for x, y in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))])
    return Polygon(pts[:, :2])

log = dict(module="m_person_clear", changed=[], skipped=[])
for bid, persons in pairs.items():
    o = byid.get(bid)
    if o is None or "building" not in str(o.get("category", "")).lower() or "poly" not in o:
        log["skipped"].append(dict(id=bid, why="not a building stuff polygon")); continue
    fp = unary_union([box_fp(b) for p in persons if p in byid for b in byid[p].get("boxes") or [] if "center" in b])
    P = np.asarray(o["poly"], float); poly = Polygon(P[:, :2]).buffer(0)
    new = poly.difference(fp)
    if isinstance(new, MultiPolygon):
        new = max(new.geoms, key=lambda g: g.area)
    if new.is_empty or new.area < 0.5 * poly.area:
        log["skipped"].append(dict(id=bid, why="less than half the footprint would remain", a0=round(poly.area, 1), a1=round(new.area, 1))); continue
    z = float(P[:, 2].mean())
    o["poly"] = [[float(x), float(y), z] for x, y in list(new.exterior.coords)[:-1]]
    prov = o.get("provenance") if isinstance(o.get("provenance"), dict) else ({"src": o["provenance"]} if o.get("provenance") else {})
    prov["m_person_clear"] = f"footprint minus the GT walking area of {len(persons)} persons (R02), area {poly.area:.1f} -> {new.area:.1f} m2"
    o["provenance"] = prov
    log["changed"].append(dict(id=bid, persons=sorted(persons), a0=round(poly.area, 1), a1=round(new.area, 1)))
os.makedirs(a.out, exist_ok=True)
json.dump(S, open(os.path.join(a.out, "scene.json"), "w"))
json.dump(log, open(os.path.join(a.out, "m_person_clear_log.json"), "w"), indent=1)
print("PERSON_CLEAR changed", len(log["changed"]), "skipped", len(log["skipped"]))
