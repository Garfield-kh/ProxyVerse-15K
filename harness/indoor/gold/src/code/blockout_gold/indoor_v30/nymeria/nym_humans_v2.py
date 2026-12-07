

import sys, os, json, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nymlib import WK
WK = os.environ.get('WK_ROOT', WK)
key = sys.argv[1]; S = f"{WK}/segs/{key}"
cm = json.load(open(f"{S}/cameras.json")); seg = json.load(open(f"{S}/seg.json")); st = json.load(open(f"{S}/structure.json"))
W, H = cm["width"], cm["height"]; N = len(cm["frames"])

TB = os.environ.get("H_TB", "1") != "0" and os.path.exists(f"{S}/kf_src.json"); H_OUT = os.environ.get("H_OUT", "humans_v2.json")
_T = [i / 5 for i in json.load(open(f"{S}/kf_src.json"))["idx"]] if TB else None
def few(fs, n):

    if not TB: return len(fs) < n
    fs = sorted(int(f) for f in fs); return len(fs) < 2 or _T[fs[-1]] - _T[fs[0]] < (n - 1) / 5
def shortrun(fs, n):

    if not TB: return len(fs) <= n
    fs = sorted(int(f) for f in fs); return len(fs) < 2 or _T[fs[-1]] - _T[fs[0]] <= (n - 1) / 5
fz = float(st["info"]["floor_z"]); SOLE = 0.04
PHD = os.environ.get("H_PHD", f"{S}/humans_phmr_v2"); OUTF = os.environ.get("H_OUTF", f"{S}/{H_OUT}")
NEWH = os.environ.get("H_NEW", "1") != "0" and os.path.exists(f"{S}/kf_src.json") and os.path.exists(f"{PHD}/ph_cfg.json") and os.path.exists(os.environ.get("DET_ROOT", (__import__('os').environ['V2B_PROJ'] + "/data/indoor_v30/gold/_work_hum_v30")) + f"/{key}/det2d.npz")
_E = lambda k, n, o: os.environ.get(k, n if NEWH else o)
MERGE = _E("H_MERGE", "mask", "old"); WEAR = _E("H_WEAR", "frame", "old")
PHf = f"{PHD}/humans_prompthmr_incam.json"
out = dict(key=key, version="nym_humans v3 (fixed PHMR v2 run: ViTPose frame fix + detector prompts; in-camera PHMR, observer GT head translation, smoothing)", humans=[], dropped=[], floor_z=fz)
if not os.path.exists(PHf):
    json.dump(out, open(OUTF, "w"), indent=1); print(key, "no phmr output -> no humans"); sys.exit(0)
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
tid = {}; wearer = {}; onscreen = {}; pmask = {}; TM = {}; WF = {}; SF = {}; HE = {}
for j, (pi, oid, f, pb) in enumerate(stj["items"]):
    if pi not in ppi:
        continue
    q = tid.setdefault((pi, oid), len(tid) + 1)
    m = mask(j)
    if m.sum() < 30:
        continue
    ys = np.nonzero(m.any(1))[0]; xs = np.nonzero(m.any(0))[0]
    pmask.setdefault(f, []).append(m); TM[(q, f)] = m[::4, ::4].copy()
    wearer.setdefault(q, []).append(bool(ys.max() >= H - 3 and ys.min() > 0.45 * H and (xs.max() - xs.min()) >= 0.18 * W)); WF[(q, f)] = wearer[q][-1]
    onscreen.setdefault(q, []).append(bool(f in tv and (m & tv[f]).sum() >= 0.5 * m.sum())); SF[(q, f)] = onscreen[q][-1]
EXf = f"{PHD}/extra_tracks.npz"
if os.path.exists(EXf):
    ez = np.load(EXf)
    for (q, f), pk in zip(ez["items"], ez["m"]):
        q, f = int(q), int(f); m = np.unpackbits(pk)[:H * W].reshape(H, W).astype(bool)
        if m.sum() < 30:
            continue
        ys = np.nonzero(m.any(1))[0]; xs = np.nonzero(m.any(0))[0]
        pmask.setdefault(f, []).append(m); TM[(q, f)] = m[::4, ::4].copy()
        wearer.setdefault(q, []).append(bool(ys.max() >= H - 3 and ys.min() > 0.45 * H and (xs.max() - xs.min()) >= 0.18 * W)); WF[(q, f)] = wearer[q][-1]
        onscreen.setdefault(q, []).append(bool(f in tv and (m & tv[f]).sum() >= 0.5 * m.sum())); SF[(q, f)] = onscreen[q][-1]
obs = None
if os.path.exists(f"{WK}/raw/{seg['seq']}/observer_head.npz") and not os.environ.get("H_NOOBS"):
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

if WEAR == "frame":
    import pickle as _pk
    for t_ in _pk.load(open(f"{PHD}/{key}.pkl", "rb"))["tracks"]:
        kp_ = np.asarray(t_["kp2d"])
        for f_, k_ in zip(np.asarray(t_["frames"]).tolist(), kp_):
            HE[(int(t_["id"]), int(f_))] = bool((k_[[0, 15, 16, 17, 18], 2] >= .6).sum() >= 2)
FLOOR = _E("H_FLOOR", "det", "old"); DS = {}; H_FIT = float(_E("H_FIT", .5, 0)); H_SUP = float(_E("H_SUP", .2, 0))
if FLOOR == "det" or H_SUP > 0:
    _dz = np.load(os.environ.get("DET_ROOT", (__import__('os').environ['V2B_PROJ'] + "/data/indoor_v30/gold/_work_hum_v30")) + f"/{key}/det2d.npz")
    _db = {}
    for f_, b_, s_, k_ in zip(_dz["f"], _dz["box"], _dz["score"], _dz["kps"]):
        if s_ >= float(_E("H_DS", .93, .8)) and k_[:, 2].mean() >= float(_E("H_DK", .1, 0)) and b_[3] - b_[1] >= 40: _db.setdefault(int(f_), []).append((b_ / 4).astype(int))
    for (q_, f_), m_ in TM.items():
        for b_ in _db.get(f_, []):
            x0, y0, x1, y1 = max(b_[0], 0), max(b_[1], 0), b_[2] + 1, b_[3] + 1; a_ = m_[y0:y1, x0:x1].sum()
            if a_ >= .25 * max((x1 - x0) * (y1 - y0), 1) and a_ >= .5 * max(m_.sum(), 1): DS[(q_, f_)] = True; break
H_XDET = bool(_E("H_XDET", "1", "")); XA = float(os.environ.get("H_XA", .5)); XK = float(os.environ.get("H_XK", .1)); XB = {}
if H_XDET:
    for f_, b_, s_, k_ in zip(_dz["f"], _dz["box"], _dz["score"], _dz["kps"]):
        XB.setdefault(int(f_), []).append(((b_ / 4).astype(int), (b_[2] - b_[0]) * (b_[3] - b_[1]) / (W * H) < XA and k_[:, 2].mean() >= XK))
def xok(q_, f_):
    m_ = TM.get((q_, f_))
    if m_ is None: return False
    best = None; bv = 0
    for b_, good in XB.get(f_, []):
        v_ = m_[max(b_[1], 0):b_[3] + 1, max(b_[0], 0):b_[2] + 1].sum()
        if v_ > bv: bv = v_; best = good
    return bool(best)
GAP_S = float(_E("H_GAP", 30, 2.0)); _TT = (lambda f: _T[f]) if TB else (lambda f: f / 5.0)
H_WSELF = bool(_E("H_WSELF", "1", ""))
def selfbody(J_, f_):

    J_ = np.array(J_); c_ = Cs[f_][:3, 3]; return bool(np.linalg.norm(J_[0, :2] - c_[:2]) < .55 and J_[15, 2] - c_[2] < -.35)
pieces = []
for p in PH["persons"]:
    fr_ = sorted([r for r in p["frames"] if r.get("prompt_src", "key") == "key"], key=lambda r: r["f"]); cur = []
    for r in fr_:
        if False:
            pieces.append(dict(p, frames=cur)); cur = []
        cur.append(r)
    if cur and WEAR == "frame":
        run = [cur[0]]
        for r in cur[1:]:
            if _TT(r["f"]) - _TT(run[-1]["f"]) > GAP_S:
                pieces.append(dict(p, frames=run)); run = []
            run.append(r)
        pieces.append(dict(p, frames=run))
    elif cur:
        pieces.append(dict(p, frames=cur))
hid = 0
for p in pieces:
    q = int(p["id"]); fr = sorted([r for r in p["frames"] if r.get("prompt_src", "key") == "key"], key=lambda r: r["f"])
    wf = wearer.get(q, []); sf = onscreen.get(q, [])
    if H_FIT > 0:
        def _fit(r):
            m_ = TM.get((q, r["f"]))
            if m_ is None: return 1.0
            c_ = Cs[r["f"]]; X_ = (np.array(r["joints_world"]) - c_[:3, 3]) @ c_[:3, :3]; X_ = X_[X_[:, 2] > .05]
            if len(X_) < 12: return 1.0
            K_ = Ks[r["f"]]; u_ = (K_[0, 0] * X_[:, 0] / X_[:, 2] + K_[0, 2]) / 4; v_ = (K_[1, 1] * X_[:, 1] / X_[:, 2] + K_[1, 2]) / 4; o_ = (u_ >= 0) & (u_ < W / 4) & (v_ >= 0) & (v_ < H / 4)
            if o_.sum() < 8: return 1.0
            import cv2 as _c2
            md_ = _c2.dilate(m_.astype(np.uint8), np.ones((5, 5), np.uint8)); return float(md_[v_[o_].astype(int).clip(0, md_.shape[0] - 1), u_[o_].astype(int).clip(0, md_.shape[1] - 1)].mean())
        bad_ = [r["f"] for r in fr if _fit(r) < H_FIT]
        if bad_: out["dropped"].append(dict(track=q, frames_dropped=bad_, reason="skeleton off its own mask")); fr = [r for r in fr if r["f"] not in set(bad_)]
    if H_XDET and fr and q >= 1000:
        bad_ = [r["f"] for r in fr if not xok(q, r["f"])]
        if bad_: out["dropped"].append(dict(track=q, frames_dropped=bad_, reason="detector-only frame without a person-shaped box")); ss_ = set(bad_); fr = [r for r in fr if r["f"] not in ss_]
    if H_SUP > 0 and fr and q < 1000:
        runs_ = [[fr[0]]]
        for r in fr[1:]:
            (runs_[-1].append(r) if _TT(r["f"]) - _TT(runs_[-1][-1]["f"]) <= 3.0 else runs_.append([r]))
        for rn_ in runs_:
            if np.mean([DS.get((q, r["f"]), False) for r in rn_]) < H_SUP:
                out["dropped"].append(dict(track=q, frames_dropped=[r["f"] for r in rn_], reason="no detector support")); ss_ = {r["f"] for r in rn_}; fr = [r for r in fr if r["f"] not in ss_]
    if not fr:
        continue
    if WEAR == "frame":
        fl_ = [r["f"] for r in fr]
        if fl_ and np.mean([SF.get((q, f), False) for f in fl_]) >= .5:
            out["dropped"].append(dict(track=q, frames_dropped=fl_, reason="person on a screen (piece)")); continue
        r_of = {r["f"]: r for r in fr}
        bad_ = [f for f in fl_ if WF.get((q, f), False) and not HE.get((q, f), False) and (not DS.get((q, f), False) or (H_WSELF and selfbody(r_of[f]["joints_world"], f)))]
        if bad_:
            out["dropped"].append(dict(track=q, frames_dropped=bad_, reason="wearer's own limbs (frame)")); fr = [r for r in fr if r["f"] not in set(bad_)]; p = dict(p, frames=fr)
        wf = []; sf = []
    if wf and np.mean(wf) >= 0.5:
        out["dropped"].append(dict(track=q, reason=f"wearer's own limbs ({np.mean(wf):.2f} of masks wide, bottom border, top below 45 %)")); continue
    if sf and np.mean(sf) >= 0.5:
        out["dropped"].append(dict(track=q, reason=f"person on a screen ({np.mean(sf):.2f} of masks inside a television/monitor mask)")); continue
    if (few([r["f"] for r in fr], 3) if q < 1000 else len(fr) < 3):
        out["dropped"].append(dict(track=q, frames_dropped=[r["f"] for r in fr], reason="< 3 frames") if WEAR == "frame" else dict(track=q, reason="< 3 frames")); continue
    J = {r["f"]: np.array(r["joints_world"], float) for r in fr}
    src = "floor"; nboth = hits = 0
    if obs is not None:
        for f, Jf in J.items():
            a = proj(Jf[15], f); b = proj(obs_head(f), f)
            if a is not None and b is not None:
                close = np.linalg.norm(obs_head(f) - Cs[f][:3, 3]) < 1.0
                nboth += 1; hits += int(np.linalg.norm(a - b) < (0.2 if close else 0.12) * W)
        if (nboth >= 3 and hits >= 0.4 * nboth) or (shortrun(list(J), 6) and hits >= 1):
            src = "observer_gt_head"
        else:

            nb_ = hb_ = 0
            for f, Jf in J.items():
                c_ = proj(obs_head(f) - np.array([0, 0, 0.45]), f)
                if c_ is None:
                    continue
                uv_ = [proj(x, f) for x in Jf]; uv_ = np.array([u for u in uv_ if u is not None])
                if len(uv_) < 4:
                    continue
                lo_, hi_ = uv_.min(0), uv_.max(0); pad = 0.2 * (hi_ - lo_); nb_ += 1
                hb_ += int(np.all(c_ >= lo_ - pad) and np.all(c_ <= hi_ + pad))
            if nb_ >= 2 and hb_ >= 0.5 * nb_:
                src = "observer_gt_head"; hits, nboth = hb_, nb_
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
        conf_ = FLOOR == "det" and np.mean([DS.get((q, r["f"]), False) for r in fr]) >= .5
        if al and not (0.7 < float(np.median(al)) < 1.3) and not conf_:
            out["dropped"].append(dict(track=q, frames_dropped=[r["f"] for r in fr], reason=f"floor scale {float(np.median(al)):.2f} implausible (hands / curtain / picture)") if WEAR == "frame" else dict(track=q, reason=f"floor scale {float(np.median(al)):.2f} implausible (hands / curtain / picture)")); continue
        if not al:
            src = "none (alpha 1)"
        Jn = {}; dz = []
        for f in fis:
            C = Cs[f][:3, 3]; Jn[f] = C + alpha * (J[f] - C); dz.append(fz + SOLE - Jn[f][list(FEET), 2].min())
        dz = np.array(dz)

        keep = np.abs(dz) <= 0.5
        if conf_: keep = np.ones(len(dz), bool)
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

def miou(a, b, f):

    x, y = TM.get((a, f)), TM.get((b, f))
    return None if x is None or y is None else float((x & y).sum()) / max(float((x | y).sum()), 1.0)

def sameframe(a, b, f):

    if MERGE == "old": return True
    v = miou(a, b, f)
    return v is None or v >= 0.3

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
if os.path.exists(P2) and not os.environ.get("H_NOPT2"):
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
            bad = sorted(set(bad) | {f for r in runs if shortrun(r, 6) and set(r) & set(bad) for f in r})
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
        bad = [f for f, a in h["_head2d"].items() if a is not None and g["_head2d"].get(f) is not None and np.linalg.norm(a - g["_head2d"][f]) < 0.08 * W and sameframe(h["label_id"], g["label_id"], f)]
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
        if MERGE == "mask":
            co = [f for f in nob[i]["_head2d"] if f in nob[j]["_head2d"]]; iv = [miou(nob[i]["label_id"], nob[j]["label_id"], f) for f in co]; iv = [v for v in iv if v is not None]
            sh = sh if not iv else ([1] if np.mean(np.array(iv) >= 0.3) >= 0.5 else [])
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
    bad = [f for r in runs if (few(r, 3) if int(m.get("label_id", 0)) < 1000 else len(r) < 3) for f in r]
    if bad:
        drop_frames(m, bad); out["dropped"].append(dict(track=m["label_id"], frames_dropped=bad, reason="isolated run < 3 frames"))
    merged.append(m)
hs = [h for h in hs if h["is_observer"]] + merged
hs = [h for h in hs if h["is_observer"] or (not few([b_["frame"] for b_ in h["boxes"]], 3) if int(h.get("label_id", 0)) < 1000 else len(h["boxes"]) >= 3)]
if gtp:
    hs = [gtp] + hs

SFX = f"{WK}/struct/{key}/structure_fix.json"; WSEG = []
if os.path.exists(SFX) and not os.environ.get("H_NOSFX"):
    for o in json.load(open(SFX))["objects"]:
        if o["category"] != "wall":
            continue
        for p_ in o["parts"]:
            R_ = np.array(p_["R"]); c_ = np.array(p_["center"]); s_ = p_["size"]
            if s_[1] < 1.5:
                continue
            t_ = R_[:2, 0]; WSEG.append((c_[:2] - t_ * s_[0] / 2, c_[:2] + t_ * s_[0] / 2, c_[2] - s_[1] / 2, c_[2] + s_[1] / 2))

def behind_wall(C, X):
    a = C[:2]; b = X[:2]
    for p0, p1, z0, z1 in WSEG:
        d1 = b - a; d2 = p1 - p0; den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-9:
            continue
        w_ = p0 - a; u = (w_[0] * d2[1] - w_[1] * d2[0]) / den; v = (w_[0] * d1[1] - w_[1] * d1[0]) / den
        if 0.02 < u and u * np.linalg.norm(d1) < np.linalg.norm(d1) - 0.3 and 0 <= v <= 1:
            zc_ = C[2] + u * (X[2] - C[2])
            if z0 <= zc_ <= z1:
                return True
    return False

for h in hs:
    if h.get("is_gt") or h["is_observer"] or not WSEG:
        continue
    bad = [int(f) for f, J_ in h["poses"].items() if behind_wall(Cs[int(f)][:3, 3], np.array(J_)[0])]
    near = [int(f) for f, J_ in h["poses"].items() if np.linalg.norm(np.array(J_)[0][:2] - Cs[int(f)][:3, 3][:2]) < 0.45]
    if near:
        drop_frames(h, near); out["dropped"].append(dict(track=h["label_id"], frames_dropped=near, reason="pelvis < 0.45 m from the camera (wearer own legs / lap)"))
        bad = [f for f in bad if f not in near]
    if bad:
        drop_frames(h, bad); out["dropped"].append(dict(track=h["label_id"], frames_dropped=bad, reason="behind a GT-shell wall from the camera (mirror / glass reflection)"))

import glob as _gl, cv2 as _cv
PK = f"{__import__('os').environ['V2B_PROJ']}/data/indoor_v30/gold/_pkgs/{key}"; DF = {}
for d_ in (f"{PK}/materials/sensor_depth", f"{PK}/referee/sensor_depth"):
    for f_ in _gl.glob(f"{d_}/*.png"):
        DF[int(os.path.basename(f_)[:5])] = f_
for h in hs:
    if h.get("is_gt") or h["is_observer"]:
        continue
    bad = []
    for f, J_ in h["poses"].items():
        f = int(f)
        if f not in DF:
            continue
        J_ = np.array(J_); C_ = Cs[f]; dz_ = []
        Dm = _cv.imread(DF[f], _cv.IMREAD_UNCHANGED).astype(np.float32) * 0.001
        for j in (3, 6, 9, 12):
            uv = proj(J_[j], f)
            if uv is None:
                continue
            dp = float(((J_[j] - C_[:3, 3]) @ C_[:3, :3])[2]); u, v = int(uv[0]), int(uv[1])
            win = Dm[max(0, v - 6):v + 7, max(0, u - 6):u + 7]; win = win[win > 0]
            if len(win) >= 3:
                dz_.append(float(np.median(win)) - dp)
        if len(dz_) >= 2 and np.median(dz_) < -0.4:
            bad.append(f)
    if bad:
        drop_frames(h, bad); out["dropped"].append(dict(track=h["label_id"], frames_dropped=bad, reason="GT depth >= 0.4 m in front of the torso (reflection / poster)"))

_minf = lambda h: 8 if int(h.get("label_id", 0)) >= 1000 else 4
_lowf = lambda h: few([b_["frame"] for b_ in h["boxes"]], 4) if int(h.get("label_id", 0)) < 1000 else len(h["boxes"]) < 8
for h in [h for h in hs if not h.get("is_gt") and not h["is_observer"] and _lowf(h)]:
    out["dropped"].append(dict(track=h["label_id"], reason=f"only {len(h['boxes'])} frames left (< {_minf(h)})"))
hs = [h for h in hs if h.get("is_gt") or h["is_observer"] or not _lowf(h)]

from scipy.ndimage import gaussian_filter1d as _g1, median_filter as _m1
for h in hs:
    if h.get("is_gt"):
        continue
    fs = sorted(int(f) for f in h["poses"]); runs = [[fs[0]]] if fs else []
    for f in fs[1:]:
        (runs[-1].append(f) if f - runs[-1][-1] <= 2 else runs.append([f]))
    for r in runs:
        if len(r) < 3:
            continue
        A = np.array([h["poses"][str(f)] for f in r], float)
        if h["is_observer"]:
            hd = A[:, 15:16].copy(); A = hd + _g1(_m1(A - hd, size=(3, 1, 1), mode="nearest"), 1.0, axis=0, mode="nearest")
        else:
            A = _g1(_m1(A, size=(3, 1, 1), mode="nearest"), 1.0, axis=0, mode="nearest")
        for f, Jf in zip(r, A):
            h["poses"][str(f)] = np.round(Jf, 4).tolist()
            b = next(b_ for b_ in h["boxes"] if b_["frame"] == f); hz_ = b["size"][2]
            b["center"] = [float(Jf[:, 0].mean()), float(Jf[:, 1].mean()), float(Jf[:, 2].min() - 0.05 + hz_ / 2)]
    h["src"] = h.get("src", "").replace("(nym_phmr.py)", "(nym_phmr_v2.py: ViTPose frame fix)")
for i, h in enumerate(hs):
    h.pop("_head2d")
    if h.get("is_gt"):
        continue
    h["id"] = f"smpl_nym_p{i}"; h["name"] = ("observer (GT head) " if h["is_observer"] else "入镜的人 ") + str(i)
out["humans"] = hs
if NEWH: out["person_cfg"] = "kf_v34"
json.dump(out, open(OUTF, "w"), indent=1)
print(key, "humans", len(out["humans"]), [(h["id"], len(h["boxes"]), h.get("anchor")) for h in out["humans"]], "dropped", out["dropped"], flush=True)
