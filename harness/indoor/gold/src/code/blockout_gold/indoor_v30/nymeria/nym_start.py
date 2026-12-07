

import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nymlib import WK, P
key, src = sys.argv[1], sys.argv[2]; S = f"{WK}/segs/{key}"; OUT = f"{P}/data/indoor_v30/gold/starts/{key}"
sc = json.load(open(src)); rep = dict(dropped_small=[], thickened=[], humans=0)

def corners(c, R, s):
    c = np.asarray(c, float); R = np.asarray(R, float); h = np.asarray(s, float) / 2
    return np.array([c + R @ (h * [a, b, d]) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)])

keep = []
for o in sc["objects"]:
    if o.get("kind") in ("dynamic", "human") or not o.get("parts"):
        keep.append(o); continue
    pts = np.concatenate([corners(p["center"], p.get("R", np.eye(3)), p["size"]) for p in o["parts"]])
    e = np.sort(pts.max(0) - pts.min(0))
    if np.prod(e) < 0.001:
        rep["dropped_small"].append(dict(id=o.get("id"), cat=o.get("category"), env_m=np.round(e, 3).tolist())); continue
    if e[0] < 0.05:
        for p in o["parts"]:
            p["size"] = [max(float(x), 0.05) for x in p["size"]]
        rep["thickened"].append(dict(id=o.get("id"), cat=o.get("category"), env_m=np.round(e, 3).tolist()))
    keep.append(o)
sc["objects"] = keep
if os.path.exists(f"{S}/humans.json"):
    hs = json.load(open(f"{S}/humans.json"))["humans"]
    sc["objects"] += hs; rep["humans"] = len(hs)
os.makedirs(OUT, exist_ok=True)
json.dump(sc, open(f"{OUT}/init_scene.json", "w"))
json.dump(rep, open(f"{OUT}/start_fix_report.json", "w"), indent=1)
print(key, "objects", len(sc["objects"]), "dropped<1L", len(rep["dropped_small"]), "thickened", len(rep["thickened"]), "humans", rep["humans"], flush=True)
