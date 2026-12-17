

import argparse, json, math, os
import numpy as np
a = argparse.ArgumentParser(); a.add_argument("--key", required=True); a.add_argument("--in", dest="i", required=True); a.add_argument("--out", required=True); x = a.parse_args()
S = json.load(open(x.i)); C = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S["frames"]]); log = []; ch = False; drop = set()
beams = []
for o in S["objects"]:
    if str(o.get("id")).startswith("r23_sign_"): continue
    cat = str(o.get("category")).lower()
    if not any(t in cat for t in ("pole", "lamp", "traffic light", "sign", "gantry", "bridge")): continue
    for p in o.get("parts") or []:
        s = p.get("size"); c = p.get("center")
        if s and c is not None and max(s[:2]) >= 2 and s[2] < 1.5:
            R = np.asarray(p.get("R") or np.eye(3), float); ax = R[:, 0 if s[0] >= s[1] else 1]
            beams.append((np.asarray(c, float), ax, max(s[:2]) / 2))
def near_beam(c):
    for b, v, h in beams:
        t = float(np.clip((c - b) @ v, -h, h)); q = b + v * t
        if np.linalg.norm((q - c)[:2]) < 1.5 and abs(q[2] - c[2]) < 2.: return True
    return False
for o in S["objects"]:
    if not str(o.get("id")).startswith("r23_sign_"): continue
    P = o["parts"]; pl = P[0]; s = pl["size"]; c = np.asarray(pl["center"], float); e = dict(id=o["id"], w0=round(s[0], 1), h0=round(s[2], 1)); area = s[0] * s[2]
    if s[2] >= 1.4 and s[0] >= 1.2:
        e["drop"] = 1; drop.add(o["id"]); ch = True; log.append(e); continue
    if area > 1.5:
        k = math.sqrt(1.5 / area); pl["size"] = [s[0] * k, s[1], s[2] * k]; e["shrunk"] = 1; ch = True
        for b in o.get("boxes") or []: b["size"] = list(pl["size"])
    if len(P) > 1:
        po = P[1]; g = po["center"][2] - po["size"][2] / 2; d = float(np.linalg.norm(C[:, :2] - c[:2], axis=1).min()); bot = c[2] - pl["size"][2] / 2
        if d < 1.5 or near_beam(c) or bot - g > 3.2:
            o["parts"] = [pl]; e["post_off"] = round(d, 1); ch = True
        elif abs(bot - (po["center"][2] + po["size"][2] / 2)) > .01:
            po["center"][2] = (bot + g) / 2; po["size"][2] = bot - g; ch = True
    log.append(e)
os.makedirs(x.out, exist_ok=True); json.dump(log, open(x.out + "/sign_fit_log.json", "w"), indent=0)
S["objects"] = [o for o in S["objects"] if o.get("id") not in drop]
if ch: json.dump(S, open(x.out + "/scene.json", "w"))
print("SIGN_FIT", len(log), sum("shrunk" in e for e in log), sum("post_off" in e for e in log))
