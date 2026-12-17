#!/usr/bin/env python3
"""m_sign_plate.py --key --in --out: add signs to LiDAR sign clusters classified A by flash (overhead/sign_ask.py, r_v34/r23/sign/K.json); do not add if a sign already exists within 1.5 m. Only add new objects.
Calibration (8 gold segments, 73 clusters): 18/19 sign clusters answer A; 30/54 no-sign clusters answer A; the 4 inspected are all real signs (gold misses them), so no-sign gold is not a false positive; the other 2 inspected are indeed trees.
Sign: if horizontal PCA principal/secondary ratio >=2.5 use the secondary axis as normal, otherwise use trajectory tangent; face the direction cars come from; width/height from 3-97 percentiles (width .4-2.5, height .3-2), thickness .06. If no existing pole within 1 m, add a .08 m post to the ground (ground from LiDAR, else camera height minus 1.6). category sign. Write sign_plate_log.json."""
import argparse, json, os, sys
import numpy as np
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules'))
import w2lib as W
a = argparse.ArgumentParser(); a.add_argument("--key", required=True); a.add_argument("--in", dest="i", required=True); a.add_argument("--out", required=True); x = a.parse_args()
S = json.load(open(x.i)); K = x.key; O = S["objects"]
C = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S["frames"]]); Ld = W.Lidar(K)
f_ = os.environ.get("ASKROOT",PP+"/r_v34/r26/ask")+f"/sign/{K}.json"
J = [c for c in (json.load(open(f_)) if os.path.exists(f_) else []) if c.get("a") == "A"]
d = np.load(f"{PP}/a6/pts/{K}.npz"); P = d["X"].astype(float)[d["L"] == 7]
pv = []; sg = []
for o in O:
    cat = str(o.get("category")).lower()
    for p in o.get("parts") or []:
        s = p.get("size"); c = p.get("center")
        if not s or c is None: continue
        if cat == "sign": sg.append(c)
        if any(t in cat for t in ("pole", "lamp", "traffic light")) and s[2] >= 2 and s[2] >= 3 * max(s[:2]): pv.append(c)
pv = np.array(pv, float).reshape(-1, 3); sg = np.array(sg, float).reshape(-1, 3); add = []; log = []
I3 = np.eye(3).tolist()
for j in J:
    c = np.asarray(j["c"], float); f = int(j["f"])
    if len(sg) and np.linalg.norm(sg[:, :2] - c[:2], axis=1).min() < 1.5: continue
    p = P[np.linalg.norm(P - c, axis=1) < 2.5]
    if len(p) < 20: continue
    t = C[min(f + 3, len(C) - 1), :2] - C[max(f - 3, 0), :2]; t = t / (np.linalg.norm(t) + 1e-6)
    xy = p[:, :2] - p[:, :2].mean(0); ev, V = np.linalg.eigh(np.cov(xy.T))
    nr = V[:, 0] if ev[1] >= 2.5 ** 2 * max(ev[0], 1e-6) else t
    if nr @ t > 0: nr = -nr
    tn = np.array([-nr[1], nr[0]]); lat = xy @ tn
    w = float(np.clip(np.percentile(lat, 97) - np.percentile(lat, 3), .4, 2.5))
    h = float(np.clip(np.percentile(p[:, 2], 97) - np.percentile(p[:, 2], 3), .3, 2))
    R = [[float(tn[0]), float(nr[0]), 0.], [float(tn[1]), float(nr[1]), 0.], [0., 0., 1.]]
    parts = [dict(shape="box", center=c.tolist(), size=[w, .06, h], R=R, color=[.72, .74, .76])]; post = False
    if not len(pv) or np.linalg.norm(pv[:, :2] - c[:2], axis=1).min() > 1.:
        g = Ld.ground_z(c[:2]) if Ld.ok else None
        g = float(C[f, 2] - 1.6) if g is None else float(g); zt = float(c[2] - h / 2)
        if zt - g > .2:
            parts.append(dict(shape="box", center=[float(c[0]), float(c[1]), (zt + g) / 2], size=[.08, .08, zt - g], R=I3, color=[.55, .56, .58])); post = True
    add.append(dict(id=f"r23_sign_{len(add)}", category="sign", kind="static", parts=parts, boxes=[dict(frame=-1, center=c.tolist(), size=[w, .06, h], R=R)], provenance=dict(r23_sign_plate=1, n=j["n"])))
    sg = np.vstack([sg, c]); log.append(dict(sec=round(f / 10, 1), n=j["n"], w=round(w, 1), h=round(h, 1), post=post))
os.makedirs(x.out, exist_ok=True); json.dump(log, open(x.out + "/sign_plate_log.json", "w"), indent=0)
if add:
    S["objects"] = O + add; json.dump(S, open(x.out + "/scene.json", "w"))
print("SIGN_PLATE", len(add), log)
