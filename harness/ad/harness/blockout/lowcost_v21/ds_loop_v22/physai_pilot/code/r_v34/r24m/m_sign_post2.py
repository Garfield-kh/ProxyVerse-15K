

import argparse, json, os, sys
import numpy as np
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules"))
import w2lib as W
a = argparse.ArgumentParser(); a.add_argument("--key", required=True); a.add_argument("--in", dest="i", required=True); a.add_argument("--out", required=True); x = a.parse_args()
S = json.load(open(x.i)); C = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S["frames"]]); Ld = W.Lidar(x.key); I3 = np.eye(3).tolist(); beams = []; log = []; drop = set()
for o in S["objects"]:
    if str(o.get("id")).startswith("r23_sign_"): continue
    cat = str(o.get("category")).lower()
    if not any(t in cat for t in ("pole", "lamp", "traffic light", "sign", "gantry", "bridge")): continue
    for p in o.get("parts") or []:
        s = p.get("size"); c = p.get("center")
        if s and c is not None and max(s[:2]) >= 2 and s[2] < 1.5:
            R = np.asarray(p.get("R") or np.eye(3), float); beams.append((np.asarray(c, float), R[:, 0 if s[0] >= s[1] else 1], max(s[:2]) / 2))
def near(c):
    for b, v, h in beams:
        q = b + v * float(np.clip((c - b) @ v, -h, h))
        if np.linalg.norm((q - c)[:2]) < 1.5 and abs(q[2] - c[2]) < 2.: return True
    return False
for o in S["objects"]:
    if not str(o.get("id")).startswith("r23_sign_"): continue
    pl = o["parts"][0]; c = np.asarray(pl["center"], float)
    if near(c):
        if len(o["parts"]) > 1: o["parts"] = [pl]; log.append(dict(id=o["id"], act="unpost"))
        continue
    if len(o["parts"]) > 1: continue
    d = np.linalg.norm(C[:, :2] - c[:2], axis=1); f = int(d.argmin())
    if d[f] < 1.5: drop.add(o["id"]); log.append(dict(id=o["id"], act="drop")); continue
    g = Ld.ground_z(c[:2]) if Ld.ok else None; g = float(C[f, 2] - 1.6) if g is None else float(g); zt = c[2] - pl["size"][2] / 2
    if zt - g > .2: o["parts"].append(dict(shape="box", center=[float(c[0]), float(c[1]), (zt + g) / 2], size=[.08, .08, zt - g], R=I3, color=[.55, .56, .58])); log.append(dict(id=o["id"], act="post", h=round(zt - g, 1)))
S["objects"] = [o for o in S["objects"] if o.get("id") not in drop]
os.makedirs(x.out, exist_ok=True); json.dump(log, open(x.out + "/sign_post_log.json", "w"))
if log: json.dump(S, open(x.out + "/scene.json", "w"))
print("SIGN_POST", len(log))
