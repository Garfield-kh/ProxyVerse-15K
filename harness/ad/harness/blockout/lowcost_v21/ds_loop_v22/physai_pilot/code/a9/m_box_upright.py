

import argparse, json, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--cats", default="building")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cats = set(a.cats.split(","))
S = json.load(open(a.inp)); n = 0; seen = 0
for o in S["objects"]:
    if o.get("category") not in cats: continue
    for q in o.get("parts") or []:
        if q.get("shape") != "box" or "size" not in q or "R" not in q: continue
        R = np.array(q["R"], float); s = np.array(q["size"], float); seen += 1
        k = int(np.argmax(np.abs(R[2, :])))
        if k == 2 or abs(R[2, k]) < 0.99: continue
        order = [i for i in range(3) if i != k] + [k]; R2 = R[:, order].copy(); s2 = s[order]
        if R2[2, 2] < 0: R2[:, 2] *= -1
        if np.linalg.det(R2) < 0: R2[:, 0] *= -1
        q["R"] = R2.tolist(); q["size"] = s2.tolist(); n += 1
json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(dict(module="m_box_upright", boxes=seen, reexpressed=n), open(f"{a.out}/box_upright.json", "w")); print(dict(boxes=seen, reexpressed=n))
