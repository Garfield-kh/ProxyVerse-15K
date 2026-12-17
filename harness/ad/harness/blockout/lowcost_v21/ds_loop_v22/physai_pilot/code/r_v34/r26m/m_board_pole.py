

import argparse, json, os
import numpy as np
a = argparse.ArgumentParser(); a.add_argument("--key", required=True); a.add_argument("--in", dest="i", required=True); a.add_argument("--out", required=True); x = a.parse_args()
S = json.load(open(x.i)); pv = []
for o in S["objects"]:
    cat = str(o.get("category")).lower()
    if any(t in cat for t in ("pole", "lamp", "traffic light")):
        for p in o.get("parts") or []:
            s = p.get("size"); c = p.get("center")
            if s and c is not None and s[2] >= 2 and s[2] >= 3 * max(s[:2]): pv.append(c)
pv = np.array(pv, float).reshape(-1, 3); drop = []
if len(pv):
    for o in S["objects"]:
        P = o.get("parts") or []
        if str(o.get("category")).lower() in ("building", "wall") and len(P) == 1:
            s = P[0].get("size"); c = P[0].get("center")
            if s and c is not None and min(s[:2]) <= 1 and max(s[:2]) <= 6 and s[2] >= 4 and np.linalg.norm(pv[:, :2] - np.array(c[:2]), axis=1).min() <= max(s[:2]) / 2 + .8: drop.append(o.get("id"))
os.makedirs(x.out, exist_ok=True); json.dump(drop, open(x.out + "/board_pole_log.json", "w"))
if drop: S["objects"] = [o for o in S["objects"] if o.get("id") not in set(drop)]; json.dump(S, open(x.out + "/scene.json", "w"))
print("BOARD_POLE", drop)
