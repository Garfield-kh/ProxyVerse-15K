

import argparse, json, os
a = argparse.ArgumentParser(); a.add_argument("--key", required=True); a.add_argument("--in", dest="i", required=True); a.add_argument("--out", required=True); x = a.parse_args()
S = json.load(open(x.i)); ids = []
for o in S["objects"]:
    if str(o.get("category")).lower() == "shrub" and o.get("kind") == "stuff" and "poly" not in o:
        o["kind"] = "static"; ids.append(o.get("id"))
        for p in o.get("parts") or []:
            if p.get("rgb") is None: p["rgb"] = [.36, .54, .31]; p["role"] = "crown"
os.makedirs(x.out, exist_ok=True); json.dump(ids, open(x.out + "/veg_fix2_log.json", "w"))
if ids: json.dump(S, open(x.out + "/scene.json", "w"))
print("VEG_FIX2", len(ids), ids[:8])
