

import json, sys, math, argparse, copy
import numpy as np
VEH = {"car", "van", "truck", "bus", "motorcycle", "bicycle", "tram", "bike"}
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--log"); ap.add_argument("--gmax", type=int, default=8)
a = ap.parse_args()
S = json.load(open(a.inp)); MPU = float(S["scale_ref"]["metres_per_unit"]); T = {f["frame"]: f["t"] for f in S["frames"]}
def yaw(R): return math.atan2(R[1][0], R[0][0])
def Rz(y): c, s = math.cos(y), math.sin(y); return [[round(c, 6), round(-s, 6), 0.0], [round(s, 6), round(c, 6), 0.0], [0.0, 0.0, 1.0]]
def kind(o):
    if str(o["id"]).startswith("gt_") or not o.get("boxes"): return None
    if o.get("kind") == "human" and o.get("category") == "person": return "p"
    if o.get("kind") == "dynamic" and o.get("category") in VEH: return "v"
    return None
def seated(o):
    if o.get("posture") == "sitting" or o.get("sit_evidence"): return True
    h = o.get("person_h_m")
    return bool(h) and np.median([b["size"][2] for b in o["boxes"]]) * MPU < 0.8 * h
def bsort(o): o["boxes"].sort(key=lambda b: b["frame"])
log = dict(links=[], filled={}, sized=[])
objs = S["objects"]; tr = [o for o in objs if kind(o)]
for o in tr: bsort(o)
def sz(o): return np.median(np.array([b["size"] for b in o["boxes"]]), 0) * MPU

cands = []
for A in tr:
    ka = kind(A); fa = A["boxes"][-1]["frame"]; pa = np.array(A["boxes"][-1]["center"])
    for B in tr:
        if B is A or kind(B) != ka or B.get("category") != A.get("category"): continue
        fb = B["boxes"][0]["frame"]; g = fb - fa
        if not (1 <= g <= a.gmax): continue
        dt = max(1e-3, T.get(fb, fb) - T.get(fa, fa)); d = float(np.linalg.norm((np.array(B["boxes"][0]["center"]) - pa)[:2]) * MPU)
        vmax = 2.0 if ka == "p" else 12.0; lim = vmax * dt + 0.5
        if d > lim: continue
        if ka == "p":
            ha, hb = A.get("person_h_m") or sz(A)[2], B.get("person_h_m") or sz(B)[2]
            if abs(ha - hb) / max(ha, hb) > 0.12 or seated(A) != seated(B): continue
        else:
            sa, sb = sz(A), sz(B)
            if np.any(np.abs(sa - sb) / np.maximum(sa, sb) > 0.2): continue
        cands.append((d / lim, A["id"], B["id"], g, round(d, 2)))
cands.sort(); succ, pred = {}, {}
for c, ia, ib, g, d in cands:
    if ia in succ or ib in pred: continue

    x = ia; ok = True
    while x in pred:
        x = pred[x]
        if x == ib: ok = False; break
    if not ok: continue
    succ[ia] = ib; pred[ib] = ia; log["links"].append(dict(a=ia, b=ib, gap=g, dist_m=d, score=round(c, 3)))
byid = {o["id"]: o for o in objs}; dead = set()
for ia in [i for i in succ if i not in pred]:
    A = byid[ia]; x = ia; mf = []
    while x in succ:
        B = byid[succ[x]]; A["boxes"] += B["boxes"]
        if isinstance(B.get("poses"), dict):
            A.setdefault("poses", {}).update(B["poses"])
            if B.get("pose_units_to_m") is not None and A.get("pose_units_to_m") is None: A["pose_units_to_m"] = B["pose_units_to_m"]
        mf.append(B["id"]); dead.add(B["id"]); x = B["id"]
    bsort(A); A["merged_from"] = A.get("merged_from", []) + mf; A["w118"] = "stitched"
S["objects"] = objs = [o for o in objs if o["id"] not in dead]

for o in objs:
    if not kind(o): continue
    B = o["boxes"]; new = []
    for b0, b1 in zip(B[:-1], B[1:]):
        g = b1["frame"] - b0["frame"]
        spd = float(np.linalg.norm((np.array(b1["center"]) - np.array(b0["center"]))[:2]) * MPU) / max(1e-3, T.get(b1["frame"], 0) - T.get(b0["frame"], 0))
        if 1 < g <= a.gmax + 1 and spd <= (2.5 if kind(o) == "p" else 15.0):
            y0, y1 = yaw(b0["R"]), yaw(b1["R"]); dy = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
            for k in range(1, g):
                w = k / g; f = b0["frame"] + k
                c = (np.array(b0["center"]) * (1 - w) + np.array(b1["center"]) * w).tolist()
                new.append(dict(frame=f, center=c, size=list(b0["size"] if w < 0.5 else b1["size"]), R=Rz(y0 + w * dy), interp=True))
                P = o.get("poses")
                if isinstance(P, dict):
                    src = b0 if w < 0.5 else b1; pj = P.get(str(src["frame"]))
                    if pj is not None and str(f) not in P:
                        dc = np.array(c) - np.array(src["center"]); P[str(f)] = (np.array(pj) + dc).tolist()
    if new:
        o["boxes"] = sorted(B + new, key=lambda b: b["frame"]); log["filled"][o["id"]] = len(new); o["w118_filled"] = len(new)
    if not (kind(o) == "p" and seated(o)):
        m = np.median(np.array([b["size"] for b in o["boxes"]]), 0)
        if np.any(np.abs(np.array([b["size"] for b in o["boxes"]]) - m) > 1e-9 * (1 + np.abs(m))):
            for b in o["boxes"]:
                b["size"] = m.tolist()
            log["sized"].append(o["id"])
json.dump(S, open(a.out, "w"))
summ = dict(links=len(log["links"]), filled_tracks=len(log["filled"]), filled_boxes=sum(log["filled"].values()), sized=len(log["sized"]),
            tracks_before=len(tr), tracks_after=len([o for o in objs if kind(o)]))
print(json.dumps(summ))
if a.log: json.dump(dict(summary=summ, **log), open(a.log, "w"), indent=0)
