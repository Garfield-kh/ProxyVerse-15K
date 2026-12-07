

import sys, json, os
P = (__import__('os').environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/blockout_gold/blk_v02"); sys.path.insert(0, f"{P}/code_sim/sim2blockout")
sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
import v02_lib as L
import tmpl_ext_v03 as X
X.register()
import conv_v03_old as C
sid, src, dst = sys.argv[1:4]
GV = f"{P}/data/indoor_v30/gold"; st = f"{GV}/_staging/{sid}"
sc = json.load(open(src)); F = json.load(open(f"{st}/referee/frames.json"))
sc.pop("validation", None)
out, stats = C.convert(sc, F, f"{st}/materials/frames_all", 0)
out["dataset"] = "nymeria"; out["seq"] = sid; out["units"] = "m"; out["scale_mode"] = "metric"; out["scale_ref"] = {"metres_per_unit": 1.0}
out["converted_from"]["file"] = src
os.makedirs(os.path.dirname(dst), exist_ok=True)
json.dump(out, open(dst, "w"))
print(json.dumps(dict(objects=len(out["objects"]), **stats)))
