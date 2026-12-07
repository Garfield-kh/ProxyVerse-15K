

import sys, os, json, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nymlib import WK
key = sys.argv[1]; S = f"{WK}/segs/{key}"
cm = json.load(open(f"{S}/cameras.json")); seg = json.load(open(f"{S}/seg.json")); st = json.load(open(f"{S}/structure.json"))
W, H = cm["width"], cm["height"]; N = len(cm["frames"])
fz = float(st["info"]["floor_z"]); SOLE = 0.04
PHf = f"{S}/humans_phmr/humans_prompthmr_incam.json"
out = dict(key=key, version="nym_humans v2 (in-camera PHMR, key frames, observer GT head translation)", humans=[], dropped=[], floor_z=fz)
if not os.path.exists(PHf):
    json.dump(out, open(f"{S}/humans.json", "w"), indent=1); print(key, "no phmr output -> no humans"); sys.exit(0)
PH = json.load(open(PHf))
stj = json.load(open(f"{S}/obj_work/sam_tracks.json")); stz = np.load(f"{S}/obj_work/sam_tracks.npz")["m"]
ppi = [i for i, p in enumerate(stj["prompts"]) if p["text"] == "person"]
tvi = [i for i, p in enumerate(stj["prompts"]) if p["text"] in ("television", "tv", "monitor", "laptop")]

def mask(j):
    return np.unpackbits(stz[j])[:H * W].reshape(H, W).astype(bool)

tv = {}
for j, (pi, oid, f, pb) in enumerate(stj["items"]):
    if pi in tvi:
        m = mask(j); tv[f] = tv[f] | m if f in tv else m
tid = {}; wearer = {}; onscreen = {}; pmask = {}
for j, (pi, oid, f, pb) in enumerate(stj["items"]):
    if pi not in ppi:
        continue
    q = tid.setdefault((pi, oid), len(tid) + 1)
    m = mask(j)
    if m.sum() < 30:
        continue
    ys = np.nonzero(m.any(1))[0]; xs = np.nonzero(m.any(0))[0]
    pmask.setdefault(f, []).append(m)
    wearer.setdefault(q, []).append(bool(ys.max() >= H - 3 and ys.min() > 0.45 * H and (xs.max() - xs.min()) >= 0.18 * W))
    onscreen.setdefault(q, []).append(bool(f in tv and (m & tv[f]).sum() >= 0.5 * m.sum()))
obs = None
if os.path.exists(f"{WK}/raw/{seg['seq']}/observer_head.npz"):
    z = np.load(f"{WK}/raw/{seg['seq']}/observer_head.npz"); obs = (z["t"], z["p"], z["R"])

TS = json.load(open(f"{WK}/raw/{seg['seq']}/tsync.json")) if os.path.exists(f"{WK}/raw/{seg['seq']}/tsync.json") else {}
DT_OBS = float(TS.get("obs_dt", 0.0)); DT_PT2 = float(TS.get("pt2_dt", 0.0))
Ks = [np.array(f["K"]) for f in cm["frames"]]; Cs = [np.array(f["c2w"]) for f in cm["frames"]]
FEET = (7, 8, 10, 11)

def proj(Xw, f):
    Xc = (Xw - Cs[f][:3, 3]) @ Cs[f][:3, :3]
    if Xc[2] < 0.1:
        return None
    u = Ks[f][0, 0] * Xc[0] / Xc[2] + Ks[f][0, 2]; v = Ks[f][1, 1] * Xc[1] / Xc[2] + Ks[f][1, 2]
    return np.array([u, v]) if (0 <= u < W and 0 <= v < H) else None

def in_img(Xw, f):
    return proj(Xw, f) is not None

def obs_head(f):
    t = cm["frames"][f]["t_device_s"] + DT_OBS; i = int(np.clip(np.searchsorted(obs[0], t), 1, len(obs[0]) - 1))
    p = np.array([np.interp(t, obs[0], obs[1][:, k]) for k in range(3)]); R = obs[2][i]
    fwd = R[:, 2].copy(); fwd[2] = 0; n = np.linalg.norm(fwd)
    return p - 0.08 * fwd / n if n > 1e-6 else p

pieces = []
for p in PH["persons"]:
    fr_ = sorted([r for r in p["frames"] if r.get("prompt_src", "key") == "key"], key=lambda r: r["f"]); cur = []
    for r in fr_:
        if False:
            pieces.append(dict(p, frames=cur)); cur = []
        cur.append(r)
    if cur:
        pieces.append(dict(p, frames=cur))
hid = 0
for p in pieces:
    q = int(p["id"]); fr = sorted([r for r in p["frames"] if r.get("prompt_src", "key") == "key"], key=lambda r: r["f"])
    wf = wearer.get(q, []); sf = onscreen.get(q, [])
    if wf and np.mean(wf) >= 0.5:
        out["dropped"].append(dict(track=q, reason=f"wearer's own limbs ({np.mean(wf):.2f} of masks wide, bottom border, top below 45 %)")); continue
    if sf and np.mean(sf) >= 0.5:
        out["dropped"].append(dict(track=q, reason=f"person on a screen ({np.mean(sf):.2f} of masks inside a television/monitor mask)")); continue
    if len(fr) < 3:
        out["dropped"].append(dict(track=q, reason="< 3 frames")); continue
    J = {r["f"]: np.array(r["joints_world"], float) for r in fr}
    src = "floor"; nboth = hits = 0
    if obs is not None:
        for f, Jf in J.items():
            a = proj(Jf[15], f); b = proj(obs_head(f), f)
            if a is not None and b is not None:
                close = np.linalg.norm(obs_head(f) - Cs[f][:3, 3]) < 1.0
                nboth += 1; hits += int(np.linalg.norm(a - b) < (0.2 if close else 0.12) * W)
        if (nboth >= 3 and hits >= 0.4 * nboth) or (len(J) <= 6 and hits >= 1):
            src = "observer_gt_head"
    fis = sorted(J); rec = []
    if src == "observer_gt_head":
        alpha = 1.0; al = []; dzs = np.zeros(len(fis))
        Jn = {f: J[f] + (obs_head(f) - J[f][15]) for f in fis}
    else:
        al = []
        for f, Jf in J.items():
            C = Cs[f][:3, 3]; lo = Jf[list(FEET)]; k = int(np.argmin(lo[:, 2]))
            if not in_img(lo[k], f):
                continue
            den = lo[k, 2] - C[2]
            if den < -0.3:
                al.append((fz + SOLE - C[2]) / den)
        alpha = float(np.clip(np.median(al), 0.6, 1.6)) if al else 1.0
        if al and not (0.7 < float(np.median(al)) < 1.3):
            out["dropped"].append(dict(track=q, reason=f"floor scale {float(np.median(al)):.2f} implausible (hands / curtain / picture)")); continue
        if not al:
            src = "none (alpha 1)"
        Jn = {}; dz = []
        for f in fis:
            C = Cs[f][:3, 3]; Jn[f] = C + alpha * (J[f] - C); dz.append(fz + SOLE - Jn[f][list(FEET), 2].min())
        dz = np.array(dz)

        keep = np.abs(dz) <= 0.5
        if (~keep).any() and keep.sum() >= 3:
            out["dropped"].append(dict(track=q, frames_dropped=[int(f) for f, k_ in zip(fis, keep) if not k_], reason="feet > 0.5 m off the floor"))
            fis = [f for f, k_ in zip(fis, keep) if k_]; dz = dz[keep]
        dzs = np.array([np.median(dz[max(0, i - 2):i + 3]) for i in range(len(dz))]); dzs = np.clip(dzs, -0.3, 0.3)
    for i, f in enumerate(fis):
        Jf = Jn[f].copy(); Jf[:, 2] += dzs[i]
        zlo = Jf[:, 2].min() - 0.05; zhi = Jf[15, 2] + 0.12
        hips = Jf[2] - Jf[1]; fwd = np.cross([0, 0, 1.0], hips); yaw = math.atan2(fwd[1], fwd[0]) if np.linalg.norm(fwd) > 1e-9 else 0.0
        rec.append((f, Jf, zlo, zhi, yaw))
    hz = float(np.median([r[3] - r[2] for r in rec]))
    boxes, poses = [], {}
    for f, Jf, zlo, zhi, yaw in rec:
        c, s_ = math.cos(yaw), math.sin(yaw); cxy = Jf[:, :2].mean(0)
        boxes.append({"frame": int(f), "center": [float(cxy[0]), float(cxy[1]), float(zlo + hz / 2)], "size": [0.5, 0.5, hz],
                      "R": [[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]})
        poses[str(f)] = np.round(Jf, 4).tolist()
    hm = float(np.median([np.ptp(np.array(v)[:, 2]) for v in poses.values()]) + 0.17)
    isobs = src == "observer_gt_head"
    o = {"id": f"smpl_nym_p{hid}", "category": "person", "kind": "human", "boxes": boxes, "poses": poses, "pose_units_to_m": 1.0,
         "label_id": q, "person_h_m": round(hm, 3), "h_src": "PromptHMR-Vid in-camera joints" + (" translated to observer GT head" if isobs else " x camera-ray alpha"),
         "src": f"PromptHMR (nym_phmr.py) on SAM3 person track {q}, GT MPS cameras",
         "pose_src": "PRHMR-Vid in-camera body x GT MPS camera (keyframes with a SAM mask only), SMPL 24 joints",
         "yaw_src": "hips", "provenance": ("estimated pose, position from observer MPS head trajectory (GT)" if isobs else "estimated, floor anchored"),
         "layer": "dynamic", "r2_layer": "human", "is_observer": isobs,
         "anchor": dict(src=src, alpha=round(alpha, 3), n_alpha_frames=len(al), obs_2d_hits=[hits, nboth], dz_med_abs_m=round(float(np.median(np.abs(dzs))), 3)),
         "name": ("observer (GT head) " if isobs else "入镜的人 ") + str(hid)}
    o["_head2d"] = {f: proj(np.array(poses[str(f)])[15], f) for f in fis}
    out["humans"].append(o); hid += 1

def drop_frames(o, fs):
    fs = set(fs); o["boxes"] = [b for b in o["boxes"] if b["frame"] not in fs]
    for f in fs:
        o["poses"].pop(str(f), None); o["_head2d"].pop(f, None)

hs = out["humans"]; ob_ = sorted([h for h in hs if h["is_observer"]], key=lambda h: -len(h["boxes"]))
if len(ob_) > 1:
    m = ob_[0]
    for h in ob_[1:]:
        for b in h["boxes"]:
            if str(b["frame"]) not in m["poses"]:
                m["boxes"].append(b); m["poses"][str(b["frame"])] = h["poses"][str(b["frame"])]; m["_head2d"][b["frame"]] = h["_head2d"][b["frame"]]
        m["src"] += f" + track {h['label_id']}"
    m["boxes"].sort(key=lambda b: b["frame"]); hs = [h for h in hs if not h["is_observer"] or h is m]
    out["dropped"].append(dict(merged_observer_tracks=[h["label_id"] for h in ob_]))

gtp = None; P2 = f"{WK}/raw/{seg['seq']}/pt2_body.npz"
if os.path.exists(P2):
    z2 = np.load(P2); boxes, poses, heads = [], {}, {}
    for f in range(N):
        t = cm["frames"][f]["t_device_s"] + DT_PT2
        if not (z2["t"][0] < t < z2["t"][-1]):
            continue
        i = int(np.clip(np.searchsorted(z2["t"], t), 1, len(z2["t"]) - 1)); w_ = (t - z2["t"][i - 1]) / (z2["t"][i] - z2["t"][i - 1])
        Jf = (1 - w_) * z2["J"][i - 1].astype(float) + w_ * z2["J"][i].astype(float)
        Xc = (Jf - Cs[f][:3, 3]) @ Cs[f][:3, :3]; okz = (Xc[:, 2] > 0.3) & (Xc[:, 2] < 12)
        u = Ks[f][0, 0] * Xc[:, 0] / np.maximum(Xc[:, 2], 1e-3) + Ks[f][0, 2]; v = Ks[f][1, 1] * Xc[:, 1] / np.maximum(Xc[:, 2], 1e-3) + Ks[f][1, 2]
        inn = okz & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if inn.sum() < 6:
            continue
        x0, x1 = int(max(0, u[okz].min())), int(min(W - 1, u[okz].max())); y0, y1 = int(max(0, v[okz].min())), int(min(H - 1, v[okz].max()))
        ba_ = (x1 - x0 + 1) * (y1 - y0 + 1)
        if x1 <= x0 or y1 <= y0 or not any(m[y0:y1 + 1, x0:x1 + 1].sum() >= max(0.5 * m.sum(), 0.15 * ba_) for m in pmask.get(f, [])):
            continue
        zlo = Jf[:, 2].min() - 0.05; zhi = Jf[15, 2] + 0.12
        hips = Jf[2] - Jf[1]; fwd = np.cross([0, 0, 1.0], hips); yaw = math.atan2(fwd[1], fwd[0])
        c, s_ = math.cos(yaw), math.sin(yaw); cxy = Jf[:, :2].mean(0)
        boxes.append({"frame": f, "center": [float(cxy[0]), float(cxy[1]), float((zlo + zhi) / 2)], "size": [0.5, 0.5, float(zhi - zlo)],
                      "R": [[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]})
        poses[str(f)] = np.round(Jf, 4).tolist(); heads[f] = proj(Jf[15], f)
    if boxes:
        a2 = json.load(open(f"{WK}/raw/{seg['seq']}/pt2_align.json"))
        gtp = {"id": "gt_nym_pt2", "category": "person", "kind": "human", "boxes": boxes, "poses": poses, "pose_units_to_m": 1.0,
               "person_h_m": round(float(np.median([np.ptp(np.array(v)[:, 2]) for v in poses.values()]) + 0.17), 3),
               "src": f"Nymeria second participant {a2['pt2_seq']} (clock shift {DT_PT2:+.2f} s from image evidence): XSens body_motion xdata.npz (23 segments -> SMPL-24), time by head-speed "
                      f"cross-correlation (r={a2['speed_corr']:.2f}), drift-locked to her Aria MPS head (residual median {a2['drift_corr']['head_res_after_median_m']:.3f} m)",
               "pose_src": "XSens mocap GROUND TRUTH", "provenance": "GROUND TRUTH (XSens body + Aria MPS head)", "layer": "dynamic", "r2_layer": "human",
               "is_observer": False, "is_gt": True, "name": "second participant (GT body)", "_head2d": heads}
if gtp:
    for h in [x for x in hs if not x["is_observer"]]:
        both = [f for f, a in h["_head2d"].items() if a is not None and gtp["_head2d"].get(f) is not None]
        bad = [f for f in both if np.linalg.norm(h["_head2d"][f] - gtp["_head2d"][f]) < 0.12 * W]
        if both and len(bad) >= 0.3 * len(both):
            bad = list(h["_head2d"].keys())
        if bad:
            drop_frames(h, bad); out["dropped"].append(dict(track=h["label_id"], frames_dropped=len(bad), reason="second participant = XSens GT body"))
nob = sorted([h for h in hs if not h["is_observer"]], key=lambda h: -len(h["boxes"]))
def obs_match(a, f):
    b = proj(obs_head(f), f)
    if a is None or b is None:
        return False
    close = np.linalg.norm(obs_head(f) - Cs[f][:3, 3]) < 1.0
    return np.linalg.norm(a - b) < (0.2 if close else 0.12) * W

omain = next((h for h in hs if h["is_observer"]), None)
for h in nob:
    if obs is not None:
        bad = [f for f, a in h["_head2d"].items() if obs_match(a, f)]
        if bad:
            fs_ = sorted(h["_head2d"]); runs = [[fs_[0]]]
            for f in fs_[1:]:
                (runs[-1].append(f) if f - runs[-1][-1] <= 3 else runs.append([f]))
            bad = sorted(set(bad) | {f for r in runs if len(r) <= 6 and set(r) & set(bad) for f in r})
        if bad:

            if omain is None:
                omain = {k_: v_ for k_, v_ in h.items() if k_ not in ("boxes", "poses", "_head2d", "anchor")}
                omain.update(boxes=[], poses={}, _head2d={}, is_observer=True, label_id=h["label_id"], anchor=dict(src="observer_gt_head (frames re-assigned)"),
                             provenance="estimated pose, position from observer MPS head trajectory (GT)",
                             h_src="PromptHMR-Vid in-camera joints translated to observer GT head", src=h["src"])
                hs.append(omain)
            for f in bad:
                Jf = np.array(h["poses"][str(f)]); Jf = Jf + (obs_head(f) - Jf[15])
                bx = next(b_ for b_ in h["boxes"] if b_["frame"] == f); bx = dict(bx); bx["center"] = [float(Jf[:, 0].mean()), float(Jf[:, 1].mean()), float(Jf[:, 2].min() - 0.05 + bx["size"][2] / 2)]
                if str(f) not in omain["poses"]:
                    omain["poses"][str(f)] = np.round(Jf, 4).tolist(); omain["boxes"].append(bx); omain["_head2d"][f] = proj(Jf[15], f)
            omain["boxes"].sort(key=lambda b_: b_["frame"])
            drop_frames(h, bad); out["dropped"].append(dict(track=h["label_id"], frames_moved_to_observer=len(bad), reason="observer seen by this track (GT head)"))
for i, h in enumerate(nob):
    for g in nob[:i]:
        bad = [f for f, a in h["_head2d"].items() if a is not None and g["_head2d"].get(f) is not None and np.linalg.norm(a - g["_head2d"][f]) < 0.08 * W]
        if bad:
            drop_frames(h, bad); out["dropped"].append(dict(track=h["label_id"], frames_dropped=len(bad), reason=f"same person as track {g['label_id']}"))

nob = [h for h in hs if not h["is_observer"] and len(h["boxes"]) > 0]
par = list(range(len(nob)))
def root(i):
    while par[i] != i:
        i = par[i]
    return i
for i in range(len(nob)):
    for j in range(i):
        sh = [f for f, a in nob[i]["_head2d"].items() if a is not None and nob[j]["_head2d"].get(f) is not None and np.linalg.norm(a - nob[j]["_head2d"][f]) < 0.15 * W]
        if sh:
            par[root(i)] = root(j)
groups = {}
for i, h in enumerate(nob):
    groups.setdefault(root(i), []).append(h)
merged = []
for g in groups.values():
    g.sort(key=lambda h: -len(h["boxes"])); m = g[0]
    for h in g[1:]:
        for b_ in h["boxes"]:
            if str(b_["frame"]) not in m["poses"]:
                m["boxes"].append(b_); m["poses"][str(b_["frame"])] = h["poses"][str(b_["frame"])]; m["_head2d"][b_["frame"]] = h["_head2d"].get(b_["frame"])
        m["src"] += f" + track {h['label_id']}"
    if len(g) > 1:
        out["dropped"].append(dict(merged_tracks=[h["label_id"] for h in g], reason="same person (heads coincide on shared frames)"))
    m["boxes"].sort(key=lambda b_: b_["frame"])
    fs = [b_["frame"] for b_ in m["boxes"]]; runs = [[fs[0]]] if fs else []
    for f in fs[1:]:
        (runs[-1].append(f) if f - runs[-1][-1] <= 3 else runs.append([f]))
    bad = [f for r in runs if len(r) < 3 for f in r]
    if bad:
        drop_frames(m, bad); out["dropped"].append(dict(track=m["label_id"], frames_dropped=bad, reason="isolated run < 3 frames"))
    merged.append(m)
hs = [h for h in hs if h["is_observer"]] + merged
hs = [h for h in hs if h["is_observer"] or len(h["boxes"]) >= 3]
if gtp:
    hs = [gtp] + hs
for i, h in enumerate(hs):
    h.pop("_head2d")
    if h.get("is_gt"):
        continue
    h["id"] = f"smpl_nym_p{i}"; h["name"] = ("observer (GT head) " if h["is_observer"] else "入镜的人 ") + str(i)
out["humans"] = hs
json.dump(out, open(f"{S}/humans.json", "w"), indent=1)
print(key, "humans", len(out["humans"]), [(h["id"], len(h["boxes"]), h.get("anchor")) for h in out["humans"]], "dropped", out["dropped"], flush=True)
