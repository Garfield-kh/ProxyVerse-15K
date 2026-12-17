

import argparse, json, os
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
a = argparse.ArgumentParser(); a.add_argument("--key", required=True); a.add_argument("--in", dest="i", required=True); a.add_argument("--out", required=True); x = a.parse_args()
S = json.load(open(x.i)); f = os.environ.get("ASKROOT", PP + "/r_v34/r26/ask") + f"/signv/{x.key}.json"; R = json.load(open(f)) if os.path.exists(f) else {}; drop = []
for o in S["objects"]:
    if str(o.get("id")).startswith("r23_sign_"):
        c = o["parts"][0]["center"]
        if R.get(f"{round(c[0])}_{round(c[1])}") == "C": drop.append(o["id"])
os.makedirs(x.out, exist_ok=True); json.dump(drop, open(x.out + "/sign_ver_log.json", "w"))
if drop: S["objects"] = [o for o in S["objects"] if o.get("id") not in set(drop)]; json.dump(S, open(x.out + "/scene.json", "w"))
print("SIGN_VER", drop)
