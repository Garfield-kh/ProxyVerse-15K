

import sys, json
P = (__import__('os').environ['V2B_PROJ']); OUT = f"{P}/data/indoor_v30/gold"
key, sfp, outp = sys.argv[1:4]
sc = json.load(open(f"{OUT}/starts/{key}/init_scene.json")); sf = json.load(open(sfp))
keep = [o for o in sc["objects"] if o.get("category") not in ("wall", "floor", "ceiling")]
sc["objects"] = keep + sf["objects"]; json.dump(sc, open(outp, "w"))
print(key, "kept", len(keep), "structure", len(sf["objects"]))
