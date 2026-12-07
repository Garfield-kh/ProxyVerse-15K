

import json, sys, argparse
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--fix"); ap.add_argument("--json"); a = ap.parse_args()
s = json.load(open(a.scene)); mpu = float((s.get("scale_ref") or {}).get("metres_per_unit") or 1.0)
bad = []
for o in s["objects"]:
    if o.get("category") != "person" or not o.get("poses"): continue
    u = o.get("pose_units_to_m")
    if u is None or (mpu != 1.0 and abs(float(u) / mpu - 1) > 0.05 and abs(float(u) - 1) < 1e-6):
        bad.append(o["id"])
        if a.fix: o["pose_units_to_m"] = mpu; o["w119_fix"] = f"pose_units_to_m {u} -> {mpu:.4f} (W118 stitch merged poses without units)"
rep = dict(scene=a.scene, mpu=mpu, W119_bad=len(bad), ids=bad)
if a.fix: json.dump(s, open(a.fix, "w"))
if a.json: json.dump(rep, open(a.json, "w"), indent=1)
print(json.dumps(rep)[:300])
