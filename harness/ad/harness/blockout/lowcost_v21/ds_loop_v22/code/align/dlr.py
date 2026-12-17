#!/usr/bin/env python
"""align_post copy of fix_all_v2_v21/dlr_v22/reland_dl.py: reland_tri.py (unchanged) on the given scene, poses sidecar found
with gpu_render.find_poses exactly as reland_dl.py; same verify (only person z may change).
  python dlr.py --key KEY --scene SCENE --out DIR"""
import argparse, json, os, subprocess, sys
P = os.environ["V2B_PROJ"]
sys.path.insert(0, f"{P}/code/common/scripts"); import gpu_render as GR
RL = f"{P}/code/blockout_gold/fix_all_v2_v21/dlr_v22/reland_tri.py"
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
src = a.scene; D = a.out; os.makedirs(D, exist_ok=True)
sc0 = json.load(open(src)); pj = GR.find_poses(sc0, os.path.dirname(src))
cmd = [sys.executable, RL, "--in", src, "--out", f"{D}/scene.json", "--report", f"{D}/reland.json"] + (["--poses-in", os.path.dirname(pj)] if pj else [])
r = subprocess.run(cmd, capture_output=True, text=True); print(r.stdout.strip()[-500:], r.stderr.strip()[-400:])
if r.returncode:
    sys.exit(r.returncode)
sc1 = json.load(open(f"{D}/scene.json"))
isp = lambda o: ("person" in str(o.get("category", "")).lower() or "pedestrian" in str(o.get("category", "")).lower()) and "boxes" in o
o0 = {str(o["id"]): o for o in sc0["objects"]}; o1 = {str(o["id"]): o for o in sc1["objects"]}
bad = [i for i in o0 if i not in o1] + [i for i in o1 if i not in o0]
nonp = [i for i in o0 if i in o1 and not isp(o0[i]) and json.dumps(o0[i], sort_keys=True) != json.dumps(o1[i], sort_keys=True)]
json.dump(dict(key=a.key, src=src, poses_in=pj, missing_or_extra_ids=bad, nonperson_changed=nonp, ok=not bad and not nonp), open(f"{D}/verify.json", "w"), indent=1)
print("verify ok", not bad and not nonp)
