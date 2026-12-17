"""wallfrag_self.py STRUCTURE_FIX.json : W257 wall-fragment self-fix of an L2 shell in place (same as the tail of local_p1/p1_l2.sh)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import json, sys, subprocess, os
SNAP = os.environ.get("DSH_SNAP") or (V2B_PROJ + "/code/blockout_gold/indoor_v30/dsh_in/p1snap/lib")
f = sys.argv[1]; sf = json.load(open(f)); json.dump(dict(objects=sf["objects"]), open(f + ".tmp", "w"))
r = subprocess.run([sys.executable, "det_wallfrag.py", f + ".tmp", "--fix", f + ".fix"], cwd=SNAP, capture_output=True, text=True).stdout
sf["objects"] = json.load(open(f + ".fix"))["objects"]; json.dump(sf, open(f, "w"), indent=1); print("wallfrag self-fix", r[:300])
