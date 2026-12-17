

import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--thr", required=True)
a = ap.parse_args()
T = json.load(open(a.thr))
S = json.load(open(a.inp))
n_low = n_high = 0
for o in S["objects"]:
    if o.get("category") not in ("wall", "building"):
        continue
    for q in o.get("parts") or []:
        if q.get("shape") != "box":
            continue
        sz = np.array(q["size"], float); i = int(np.argmin(sz))
        if sz[i] >= T["t_min"]:
            continue
        zext = float((np.abs(np.array(q["R"], float)) @ sz)[2])
        if zext <= T["fence_zext_p90"]:
            sz[i] = T["fence_t_p50"]; n_low += 1
        else:
            sz[i] = T["bld_t_p10"]; n_high += 1
        q["size"] = sz.tolist()
        q.setdefault("provenance_a7", {})["thick_gold"] = "min edge -> gold"
os.makedirs(a.out, exist_ok=True)
json.dump(S, open(os.path.join(a.out, "scene.json"), "w"))
json.dump(dict(n_low=n_low, n_high=n_high), open(os.path.join(a.out, "thick_gold.json"), "w"))
print("THICK_GOLD low", n_low, "high", n_high)
