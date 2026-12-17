

import argparse, json, math, os, sys
import numpy as np
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/lanes"))
sys.argv_bak = sys.argv; sys.argv = [sys.argv[0]]
import m_facade_solid_v1 as FS
sys.argv = sys.argv_bak
ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
S = json.load(open(a.inp)); n = 0; ids = []
for o in S["objects"]:
    if not FS.is_bldlike(o):
        continue
    for p in o.get("parts") or []:
        if p.get("shape") != "box" or "R" not in p:
            continue
        R = np.asarray(p["R"], float); s = np.asarray(p["size"], float)
        vz = int(np.argmax(np.abs(R[2]))); tl = math.degrees(math.acos(min(1.0, abs(R[2, vz]))))
        if tl > FS.TILT_DEG and float(s.max()) >= FS.TILT_EXT:
            p["R"] = FS._vertical_R(R).tolist(); n += 1; ids.append(str(o.get("id")))
    if o.get("boxes") and len(o.get("parts") or []) == 1 and o["parts"][0].get("shape") == "box":
        o["boxes"] = [dict(frame=-1, center=list(o["parts"][0]["center"]), size=list(o["parts"][0]["size"]), R=o["parts"][0]["R"])]
os.makedirs(a.out, exist_ok=True)
json.dump(S, open(os.path.join(a.out, "scene.json"), "w"))
json.dump(dict(n_parts=n, ids=sorted(set(ids))), open(os.path.join(a.out, "m_tilt_vertical_log.json"), "w"), indent=1)
print("TILT_VERTICAL parts", n, "objects", len(set(ids)))
