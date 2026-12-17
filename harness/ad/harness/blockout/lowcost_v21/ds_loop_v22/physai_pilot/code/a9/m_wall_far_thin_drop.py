

import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); S = json.load(open(a.inp)); out = []; dp = do = 0
for o in S["objects"]:
    if o.get("category") == "building" and "wall_far" in str(o.get("provenance_a9", "")) and o.get("parts"):
        keep = []
        for q in o["parts"]:
            if q.get("shape") == "box" and "size" in q:
                R = np.abs(np.array(q.get("R", np.eye(3)), float)); e = R @ np.array(q["size"], float)
                if e[2] > 4.0 and min(e[0], e[1]) < 1.5 and "facade_mass" not in str(q.get("provenance_a9", "")):
                    dp += 1; continue
            keep.append(q)
        if not keep:
            do += 1; continue
        o = dict(o, parts=keep)
    out.append(o)
S["objects"] = out; json.dump(S, open(f"{a.out}/scene.json", "w"))
json.dump(dict(module="m_wall_far_thin_drop", parts_dropped=dp, objects_dropped=do), open(f"{a.out}/thin_drop.json", "w"))
print(dict(parts_dropped=dp, objects_dropped=do))
