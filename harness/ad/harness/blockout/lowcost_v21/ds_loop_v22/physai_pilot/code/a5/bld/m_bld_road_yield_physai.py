

import argparse, json, math, os, sys
import numpy as np
MOD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, MOD); sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix"))
from w2lib import G
import f16_post as FP
from shapely.geometry import Polygon
from shapely.ops import unary_union
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", "--scene", dest="inp", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
BT = ("building", "house", "facade", "wall"); STEP, KEEP = 0.1, 0.5
S = json.load(open(a.inp)); log = dict(module="m_bld_road_yield_physai", key=a.key, cut=[], skipped=[])
drv = []
for o in S["objects"]:
    if G.is_flat_poly(o) and str(o.get("category", "")).lower() in G.DRIVE_CATS and "poly" in o:
        P = np.asarray(o["poly"], float)
        if P.ndim == 2 and len(P) >= 3:
            g = Polygon(P[:, :2]).buffer(0)
            if not g.is_empty: drv.append(g)
F = unary_union(drv).buffer(0.3) if drv else Polygon()

def rect(c, R, s):
    u, v = R[:2, 0], R[:2, 1]
    return Polygon([c[:2] + u * sx * s[0] / 2 + v * sy * s[1] / 2 for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]).buffer(0)

for o in S["objects"]:
    if not any(t in str(o.get("category", "")).lower() for t in BT) or FP.measured_entity(o) or G.is_flat_poly(o):
        continue
    if "poly" in o:
        P = np.asarray(o["poly"], float); g = Polygon(P[:, :2]).buffer(0)
        if g.is_empty or g.intersection(F).area <= 0.01: continue
        d = g.difference(F); pcs = sorted(getattr(d, "geoms", [d]), key=lambda x: -x.area)
        if not pcs or pcs[0].area < KEEP * g.area or pcs[0].geom_type != "Polygon":
            log["skipped"].append(dict(id=o.get("id"), kind="poly", keep=round(pcs[0].area / g.area, 2) if pcs else 0)); continue
        z = float(np.median(P[:, 2])); o["poly"] = [[float(x), float(y), z] for x, y in list(pcs[0].exterior.coords)[:-1]]
        log["cut"].append(dict(id=o.get("id"), kind="poly", area_before=round(g.area, 1), area_after=round(pcs[0].area, 1))); continue
    for p in o.get("parts") or []:
        if "center" not in p or "size" not in p or p.get("shape", "box") != "box": continue
        R = np.asarray(p.get("R", np.eye(3)), float); s = np.abs(np.asarray(p["size"], float)); c = np.asarray(p["center"], float)
        if abs(R[2, 2]) < 0.9: continue
        g = rect(c, R, s)
        if g.is_empty or g.intersection(F).area <= 0.01: continue
        best = None
        for ax in (0, 1):
            for sg in (1, -1):
                for k in range(1, int(s[ax] / STEP)):
                    s2 = s.copy(); s2[ax] -= k * STEP; c2 = c.copy(); c2[:2] -= sg * R[:2, ax] * k * STEP / 2
                    g2 = rect(c2, R, s2)
                    if g2.intersection(F).area <= 0.01:
                        if best is None or g2.area > best[0]: best = (g2.area, c2, s2)
                        break
        if best is None or best[0] < KEEP * g.area:
            log["skipped"].append(dict(id=o.get("id"), kind="box", keep=round(best[0] / g.area, 2) if best else 0)); continue
        p["center"] = best[1].tolist(); p["size"] = [float(x) * (1 if y >= 0 else -1) for x, y in zip(best[2], p["size"])]
        log["cut"].append(dict(id=o.get("id"), kind="box", area_before=round(g.area, 1), area_after=round(best[0], 1)))
json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/m_bld_road_yield_log.json", "w"), indent=1)
print(json.dumps(dict(key=a.key, cut=len(log["cut"]), skipped=len(log["skipped"]))))
