

import argparse, json, os, sys
import numpy as np
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
NPTS, PAD = 30, 0.5
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
S = json.load(open(a.scene)); z = np.load(f"{PP}/a6/pts/{a.key}.npz"); V = z["X"][z["L"] == 8].astype(np.float64)
sys.path.insert(0, PP + "/code/road45"); import r45_common as RC; EGO = RC.cams(RC.seq_of(a.key))[1][:, :2, 3]
log = dict(key=a.key, flat=0, refit=0, noev=0, still_flat=0, items=[])
for o in S["objects"]:
    if o.get("category") not in ("tree", "palm tree", "palm"): continue
    P = o.get("parts") or []; cr = [p for p in P if p.get("role") == "crown" or p.get("shape") in ("ell", "sphere", "cone")]; tr = [p for p in P if p.get("role") == "trunk"]
    if len(cr) != 1: continue
    p = cr[0]; s = np.abs(np.array(p["size"], float)); w = float(s[:2].max()); h = float(s[2])
    if w / max(h, 1e-3) <= 2: continue
    log["flat"] += 1; c = np.array(p["center"], float); foot = min([float(q["center"][2]) - abs(float(q["size"][2])) / 2 for q in tr] or [c[2] - h / 2])
    d = V[:, :2] - c[:2]; m = (d ** 2).sum(1) < (w / 2 + PAD) ** 2; m &= V[:, 2] > foot + 0.3; m &= V[:, 2] < c[2] + h / 2 + max(h, 6.0)
    Q = V[m]
    if len(Q) < NPTS: log["noev"] += 1; continue
    ct = np.median(Q[:, :2], axis=0); r = np.linalg.norm(Q[:, :2] - ct, axis=1); hw = float(np.percentile(r, 85)); z1 = float(np.percentile(Q[:, 2], 97))
    nw = min(w, 2 * hw); f = nw / w; z0 = c[2] - h / 2; H = max(min(z1 - z0, 1.5 * nw), h)
    sh = ct - c[:2]; ms = 0.25 * nw; sh = sh * min(1.0, ms / max(float(np.linalg.norm(sh)), 1e-6)); ct = c[:2] + sh
    if np.linalg.norm(EGO - ct, axis=1).min() < np.linalg.norm(EGO - c[:2], axis=1).min(): ct = c[:2]
    p["center"] = [float(ct[0]), float(ct[1]), z0 + H / 2]; p["size"] = [float(s[0] * f), float(s[1] * f), H]
    pts = [(np.array(q["center"], float), np.abs(np.array(q["size"], float))) for q in P]
    lo = np.min([c_ - s_ / 2 for c_, s_ in pts], axis=0); hi = np.max([c_ + s_ / 2 for c_, s_ in pts], axis=0)
    for b in o.get("boxes") or []:
        if b.get("frame", -1) == -1: b["center"] = ((lo + hi) / 2).tolist(); b["size"] = (hi - lo).tolist()
    o["provenance_crown_shape"] = f"refit from {len(Q)} veg returns: {w:.1f}x{h:.1f} -> {nw:.1f}x{H:.1f}"
    log["refit"] += 1; log["still_flat"] += int(nw / H > 2); log["items"].append((o.get("id"), round(w, 1), round(h, 1), round(float(nw), 1), round(float(H), 1)))
json.dump(log, open(a.out + "/crown_shape.json", "w"))
if log["refit"]: json.dump(S, open(a.out + "/scene.json", "w"))
print({k: v for k, v in log.items() if k != "items"})
