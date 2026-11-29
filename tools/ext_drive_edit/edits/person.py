"""Pedestrian edits on a v2p renderer scene (<W>/scene/<key>/ctl/<key>/scene_cam.json). Writes <W>/edit/<key>/{orig,del,move,add}.json + plan.json.
  window: 49 frames from start s (the p2v input window); s chosen so that the deleted person is NOT in the real first frame (checked with the
  dataset's own 3D boxes in <W>/data/<key>/gt_boxes.json, matched to the v2p track) but is clearly visible later in the window.
  del  : remove that person (track) from the scene.
  move : another person on the sidewalk ahead turns at frame s+6 and crosses the road in front of the ego car (perpendicular to the ego heading).
  add  : a new person (typical size of the scene's people) walks across the road from the other side, entering after frame s+8.
Fixed ids written into the scenes: added person "added_ped_1119", scene tag "_edit_ext_1119" (= edit name); kept for byte-identical outputs.
usage: python edits/person.py <W> <key>"""
import sys, json, os, math, copy
import numpy as np
W, key = sys.argv[1:3]; NF = 49
sc = json.load(open(f"{W}/scene/{key}/ctl/{key}/scene_cam.json")); n = len(sc["frames"])
gt = json.load(open(f"{W}/data/{key}/gt_boxes.json"))
C2W = np.array([f["c2w"] for f in sc["frames"]]); K = np.array(sc["frames"][0]["K"]); IW, IH = sc["width"], sc["height"]
P = C2W[:, :3, 3]; FW = C2W[:, :3, 2].copy(); FW[:, 2] = 0; FW /= np.linalg.norm(FW, axis=1, keepdims=True); UP = np.array([0, 0, 1.0]); LF = np.cross(UP, FW)
def proj(f, X):
    w2c = np.linalg.inv(C2W[f]); x = w2c[:3, :3] @ X + w2c[:3, 3]
    if x[2] < 1: return None, x[2]
    u, v = K[0, 0] * x[0] / x[2] + K[0, 2], K[1, 1] * x[1] / x[2] + K[1, 2]
    return ((u, v) if (0 <= u < IW and 0 <= v < IH) else None), x[2]
peds = [o for o in sc["objects"] if o["category"] == "pedestrian"]
PEDGT = {"Pedestrian", "PEDESTRIAN", "Pedestrian with Object"}
gtf = {}
for g in gt:
    if g["label"] in PEDGT: gtf.setdefault(g["frame"], []).append(g)
def vis_frames(o, lo, hi, dmax=30):
    r = []
    for b in o["boxes"]:
        if lo <= b["frame"] < hi:
            uv, z = proj(b["frame"], np.array(b["center"]))
            if uv and z < dmax: r.append((b["frame"], z))
    return r
def gt_id(o):
    ids = {}
    for b in o["boxes"][::3]:
        c = np.array(b["center"])
        for g in gtf.get(b["frame"], []):
            if np.linalg.norm(np.array(g["center"][:2]) - c[:2]) < 1.5: ids[g["id"]] = ids.get(g["id"], 0) + 1
    return max(ids, key=ids.get) if ids else None
def gt_visible_at(gid, f, dmax=60):
    for g in gtf.get(f, []):
        if g["id"] == gid:
            uv, z = proj(f, np.array(g["center"])); return bool(uv) and z < dmax
    return False
gids = {o["id"]: gt_id(o) for o in peds}
best = None
for s in range(0, n - NF + 1):
    for o in peds:
        v = vis_frames(o, s + 4, s + NF)
        if len(v) < 12: continue
        g = gids[o["id"]]
        if g is None: continue
        if gt_visible_at(g, s) or gt_visible_at(g, s + 1): continue
        if any(b["frame"] in (s, s + 1) and proj(b["frame"], np.array(b["center"]))[0] for b in o["boxes"]): continue
        sc_ = len(v) / (1 + (np.median([z for _, z in v]) / 8) ** 2)
        if best is None or sc_ > best[0]: best = (sc_, s, o["id"], len(v), float(np.median([z for _, z in v])))
fallback = best is None
if fallback:   # nobody enters after a possible start: delete the closest well-visible person, start 0 (person is in the first frame)
    s = 0; o = max(peds, key=lambda o: len(vis_frames(o, 0, NF)) / (1 + (np.median([z for _, z in vis_frames(o, 0, NF)] or [99]) / 10)))
    best = (0, 0, o["id"], len(vis_frames(o, 0, NF)), float(np.median([z for _, z in vis_frames(o, 0, NF)] or [99])))
_, s, did, nv, dz = best
plan = dict(key=key, start=s, nf=NF, delete=dict(id=did, gt_id=gids.get(did), visible_frames=nv, median_depth_m=dz, in_first_frame=fallback))
def ego_local(f, X):
    d = X[:2] - P[f, :2]; return float(d @ FW[f, :2]), float(d @ LF[f, :2])
# ground z near the ego: median bottom of people boxes
zb = np.median([b["center"][2] - b["size"][2] / 2 for o in peds for b in o["boxes"]]); PH = float(np.median([o["boxes"][0]["size"][2] for o in peds]))
sz = [0.6, 0.45, PH]
def rotz(y): c, s_ = math.cos(y), math.sin(y); return [[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]
# move: a person 14-40 m ahead at frame s+6, on the side (|lateral| 3-12 m), visible
eg_speed = float(np.linalg.norm(P[min(n - 1, s + NF - 1), :2] - P[s, :2]) / ((NF - 1) / 10.0))
plan["ego_speed_mps"] = eg_speed
Dc = float(np.clip(eg_speed * 1.6, 9, 16))       # the crossing person is in the ego lane when the ego is Dc metres away
def cross_path(X0, f_from, C, side, fc, v_lo=1.4, v_hi=3.5, far=5.5):
    """boxes from f_from: wait at X0, then walk straight through C (reached at frame fc) to the far side (C - side*far), then stand"""
    Q = C - side * LF[fc] * far; Q[2] = C[2]; d1 = np.linalg.norm((C - X0)[:2]); v = float(np.clip(d1 / max((fc - f_from) / 10.0, 0.1), v_lo, v_hi))
    t_go = fc - d1 / v * 10.0; L = np.linalg.norm((Q - X0)[:2]); dirv = (Q - X0) / max(L, 1e-6); yaw = math.atan2(dirv[1], dirv[0]); out = []
    for f in range(f_from, n):
        dist = float(np.clip((f - t_go) / 10.0 * v, 0, L)); X = X0 + dirv * dist
        out.append(dict(frame=f, center=X.tolist(), size=None, R=rotz(yaw)))
    return out, v, int(round(t_go))
edits = {"orig": copy.deepcopy(sc)}
d = copy.deepcopy(sc); d["objects"] = [o for o in d["objects"] if o["id"] != did]; edits["del"] = d
fc = min(n - 1, s + 30); C = P[fc] + FW[fc] * Dc; C[2] = zb + PH / 2; fs = s + 6; cand = []
for o in peds:
    if o["id"] == did: continue
    b = [x for x in o["boxes"] if x["frame"] == fs]
    if not b: continue
    X = np.array(b[0]["center"]); lon = float((X[:2] - P[fc, :2]) @ FW[fc, :2]); lat = float((X[:2] - P[fc, :2]) @ LF[fc, :2])
    if abs(lon - Dc) < 14 and 2.5 <= abs(lat) <= 12 and proj(fs, X)[0]: cand.append((abs(lon - Dc) + 0.5 * abs(lat), o, lon, lat, X))
if cand:
    cand.sort(key=lambda x: x[0]); _, mo, lon, lat, X0 = cand[0]; side = float(np.sign(lat))
    m = copy.deepcopy(sc); mo2 = [o for o in m["objects"] if o["id"] == mo["id"]][0]; b0 = [x for x in mo2["boxes"] if x["frame"] == fs][0]
    Cm = C.copy(); Cm[2] = X0[2]; nb, v, tgo = cross_path(X0, fs + 1, Cm, side, fc)
    for x in nb: x["size"] = b0["size"]
    mo2["boxes"] = [x for x in mo2["boxes"] if x["frame"] <= fs] + nb; edits["move"] = m
    plan["move"] = dict(id=mo["id"], from_frame=fs, starts_walking=tgo, in_ego_lane_frame=fc, ego_distance_then_m=Dc, lon_at_fc_m=lon, lateral_m=lat, speed_mps=v,
                        note="leaves its own track, walks across the road in front of the ego car and stops on the far side")
    side_a = -side
else:
    side_a = 1.0
fa = min(n - 1, s + 40); Ca = P[fa] + FW[fa] * Dc; Ca[2] = zb + PH / 2; A0 = Ca + side_a * LF[fa] * 6.5; A0[2] = Ca[2]
nb, va, tga = cross_path(A0, max(s, fa - 45), Ca, side_a, fa, 1.4, 2.6)
for x in nb: x["size"] = sz
a = copy.deepcopy(sc); a["objects"].append(dict(id="added_ped_1119", category="pedestrian", kind="dynamic", boxes=nb)); edits["add"] = a
plan["add"] = dict(appears_frame=max(s, fa - 45), starts_walking=tga, in_ego_lane_frame=fa, ego_distance_then_m=Dc, start_lateral_m=float(side_a * 6.5), speed_mps=va, height_m=PH)
os.makedirs(f"{W}/edit/{key}", exist_ok=True)
for k_, v_ in edits.items():
    v_["_edit_ext_1119"] = k_; json.dump(v_, open(f"{W}/edit/{key}/{k_}.json", "w"))
json.dump(plan, open(f"{W}/edit/{key}/plan.json", "w"), indent=1); print("EDIT_OK", json.dumps(plan))
