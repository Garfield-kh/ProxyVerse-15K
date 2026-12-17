

import argparse, json, os
import numpy as np
a = argparse.ArgumentParser(); a.add_argument("--key", required=True); a.add_argument("--in", dest="i", required=True); a.add_argument("--out", default=""); a.add_argument("--scan", action="store_true"); x = a.parse_args()
S = json.load(open(x.i)); C = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S["frames"]]); keep = []; dele = []
for o in S["objects"]:
    hit = False
    if str(o.get("category")).lower() == "pole":
        for p in o.get("parts") or []:
            s = p.get("size"); c = p.get("center")
            if not s or c is None or s[2] < 2: continue
            c = np.asarray(c, float); d = np.linalg.norm(C[:, :2] - c[:2], axis=1); f = int(d.argmin()); g = C[f, 2] - 1.6
            if d[f] <= .8 + max(s[:2]) / 2 and c[2] - s[2] / 2 < g + 3.4 and c[2] + s[2] / 2 > g + .3: hit = True
    if hit: dele.append(o.get("id")); continue
    keep.append(o)
print("POLE_EGO", x.key, len(dele), dele[:8])
if x.scan: raise SystemExit
os.makedirs(x.out, exist_ok=True); json.dump(dele, open(x.out + "/pole_ego_log.json", "w"))
if dele:
    S["objects"] = keep; json.dump(S, open(x.out + "/scene.json", "w"))
