

import argparse, json, os
import numpy as np
a = argparse.ArgumentParser(); a.add_argument("--key", required=True); a.add_argument("--in", dest="i", required=True); a.add_argument("--out", default=""); a.add_argument("--scan", action="store_true"); x = a.parse_args()
S = json.load(open(x.i)); C = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S["frames"]]); keep = []; dele = []; rec = 0
for o in S["objects"]:
    cat = str(o.get("category")).lower()
    if cat == "vegetation":
        hit = False
        for p in o.get("parts") or []:
            s = p.get("size"); c = p.get("center")
            if not s or c is None: continue
            R = np.asarray(p.get("R", np.eye(3)), float); c = np.asarray(c, float); s = np.asarray(s, float)
            for dz in (-1.3, -.3, .7, 1.8):
                q = (C + np.array([0, 0, dz]) - c) @ R
                if np.all(np.abs(q) <= s / 2 + np.array([.8, .8, 0]), axis=1).any(): hit = True
        if hit: dele.append(o.get("id")); continue
        if cat == "vegetation": o["category"] = "shrub"; rec += 1
    keep.append(o)
print("VEG_FIX", x.key, "del", len(dele), dele[:6], "recat", rec)
if x.scan: raise SystemExit
os.makedirs(x.out, exist_ok=True); json.dump(dict(dele=dele, recat=rec), open(x.out + "/veg_fix_log.json", "w"))
if dele or rec:
    S["objects"] = keep; json.dump(S, open(x.out + "/scene.json", "w"))
